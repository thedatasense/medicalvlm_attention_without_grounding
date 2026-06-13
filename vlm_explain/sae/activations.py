"""Activation capture and SAE metrics for MedGemma 4B.

Provides utilities to extract hidden activations from MedGemma and
compute reconstruction metrics with SAEs.
"""

from typing import Any, Callable, Dict, Iterator, List, Optional, Tuple, Union

import torch
import torch.nn.functional as F
from PIL import Image

# Image soft token ID for MedGemma
IMAGE_SOFT_TOKEN_ID = 262144

# System instruction matching PSFEvaluator
SYSTEM_INSTRUCTION = """You are a medical imaging expert analyzing chest X-rays.
Answer questions accurately and concisely based on the image.

For yes/no questions: Start your response with "Yes" or "No", then provide a brief explanation.
For descriptive questions: Provide a direct, specific answer focusing on the key finding.

Be consistent in your terminology and format."""


class ActivationCapturer:
    """Capture hidden activations from MedGemma for SAE analysis.

    Supports extracting activations from specific layers and hookpoints,
    with optional filtering by token type (text, image, or all).
    """

    def __init__(
        self,
        model,
        processor,
        device: Union[str, torch.device] = "cuda",
        dtype: torch.dtype = torch.bfloat16,
    ):
        """Initialize with loaded MedGemma model and processor.

        Args:
            model: Loaded MedGemma model (AutoModelForImageTextToText)
            processor: Loaded processor (AutoProcessor)
            device: Target device
            dtype: Computation dtype
        """
        self.model = model
        self.processor = processor
        self.device = device
        self.dtype = dtype

        # Discover model structure
        self._language_model = None
        self._layers = None
        self._num_layers = None
        self._setup_model_access()

        # Hook state
        self._hooks = []
        self._activation_cache = {}

    def _setup_model_access(self):
        """Discover language model layers following explainer.py pattern."""
        model_to_access = self.model

        # Walk model structure: model -> model.model -> language_model
        if hasattr(model_to_access, "model"):
            model_to_access = model_to_access.model
        if hasattr(model_to_access, "language_model"):
            model_to_access = model_to_access.language_model
        if hasattr(model_to_access, "model"):
            model_to_access = model_to_access.model

        self._language_model = model_to_access

        # Find layers
        if hasattr(model_to_access, "layers"):
            self._layers = model_to_access.layers
            self._num_layers = len(self._layers)
        elif hasattr(model_to_access, "decoder") and hasattr(model_to_access.decoder, "layers"):
            self._layers = model_to_access.decoder.layers
            self._num_layers = len(self._layers)
        else:
            raise ValueError("Could not find decoder layers in model structure")

    def prepare_inputs(
        self,
        image: Union[str, Image.Image],
        question: str,
    ) -> Dict[str, torch.Tensor]:
        """Prepare inputs exactly like PSFEvaluator.

        Uses the same chat template format to ensure tokenization matches PSF runs.

        Args:
            image: PIL Image or path to image
            question: Question text

        Returns:
            Dict with input_ids, attention_mask, pixel_values
        """
        if isinstance(image, str):
            image = Image.open(image).convert("RGB")

        # Build messages in PSFEvaluator format
        messages = [
            {"role": "system", "content": SYSTEM_INSTRUCTION},
            {
                "role": "user",
                "content": [
                    {"type": "image", "image": image},
                    {"type": "text", "text": question},
                ],
            },
        ]

        # Apply chat template
        prompt = self.processor.apply_chat_template(messages, add_generation_prompt=True)

        # Process inputs
        inputs = self.processor(text=prompt, images=image, return_tensors="pt")

        # Move to device
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(self.device)
                if v.dtype.is_floating_point:
                    inputs[k] = inputs[k].to(self.dtype)

        # Store image for later reference
        inputs["_image"] = image
        inputs["_question"] = question

        return inputs

    def find_image_span(
        self,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor] = None,
    ) -> Tuple[int, int, int]:
        """Find image token positions using token ID 262144.

        Follows the pattern from explainer.py:366-383.

        Args:
            input_ids: Input token IDs [batch, seq] or [seq]
            pixel_values: Optional pixel values to compute expected K_img

        Returns:
            Tuple of (start_idx, end_idx, k_img) where input_ids[start:end] are image tokens

        Raises:
            AssertionError: If token count doesn't match expected K_img
        """
        if input_ids.ndim > 1:
            input_ids = input_ids[0]

        # Find image token positions
        image_positions = (input_ids == IMAGE_SOFT_TOKEN_ID).nonzero(as_tuple=True)[0]

        if len(image_positions) == 0:
            raise ValueError("No image tokens found in input_ids")

        start = image_positions[0].item()
        end = image_positions[-1].item() + 1
        actual_count = len(image_positions)

        # Compute expected K_img if pixel_values provided
        if pixel_values is not None:
            if pixel_values.ndim == 4:
                _, _, H, W = pixel_values.shape
            else:
                H, W = 896, 896  # MedGemma default

            # SigLIP parameters for MedGemma
            patch_size = 14
            pooling = 4
            gH = (H // patch_size) // pooling
            gW = (W // patch_size) // pooling
            expected_k_img = gH * gW

            assert actual_count == expected_k_img, (
                f"Image token mismatch! Expected K_img={expected_k_img} but found {actual_count}. "
                f"Grid: ({gH}, {gW}), Image: ({H}, {W})"
            )

        return start, end, actual_count

    def _clear_hooks(self):
        """Remove all registered hooks."""
        for hook in self._hooks:
            hook.remove()
        self._hooks = []
        self._activation_cache = {}

    def _make_hook(self, name: str):
        """Create a forward hook that captures activations."""
        def hook(module, input, output):
            # Handle different output formats
            if isinstance(output, tuple):
                # Most modules return (hidden_states, ...) or just hidden_states
                self._activation_cache[name] = output[0].detach()
            else:
                self._activation_cache[name] = output.detach()
        return hook

    def extract_activations(
        self,
        inputs: Dict[str, torch.Tensor],
        layer: int,
        hookpoint: str = "resid_post",
        token_mode: str = "text_only",
    ) -> torch.Tensor:
        """Extract hidden activations for a specific layer.

        Args:
            inputs: Prepared model inputs from prepare_inputs()
            layer: Layer index (0-indexed)
            hookpoint: "resid_post" (residual stream after layer),
                       "mlp" (MLP output), or "att" (attention output)
            token_mode: "text_only", "image_only", or "all_tokens"

        Returns:
            Activations tensor [1, num_tokens, d_model] filtered by token_mode
        """
        if layer < 0 or layer >= self._num_layers:
            raise ValueError(f"layer must be in [0, {self._num_layers}), got {layer}")

        valid_hookpoints = ["resid_post", "mlp", "att"]
        if hookpoint not in valid_hookpoints:
            raise ValueError(f"hookpoint must be one of {valid_hookpoints}, got {hookpoint}")

        valid_token_modes = ["text_only", "image_only", "all_tokens"]
        if token_mode not in valid_token_modes:
            raise ValueError(f"token_mode must be one of {valid_token_modes}, got {token_mode}")

        # Prepare model inputs (exclude private keys)
        model_inputs = {
            k: v for k, v in inputs.items()
            if not k.startswith("_") and isinstance(v, torch.Tensor)
        }

        # Strategy 1: Use output_hidden_states for resid_post (simplest)
        if hookpoint == "resid_post":
            activations = self._extract_via_hidden_states(model_inputs, layer)
        else:
            # Strategy 2: Use forward hooks for specific hookpoints
            activations = self._extract_via_hooks(model_inputs, layer, hookpoint)

        # Apply token filtering
        input_ids = inputs["input_ids"]
        pixel_values = inputs.get("pixel_values")
        activations = self._filter_by_token_mode(activations, input_ids, pixel_values, token_mode)

        return activations

    def _extract_via_hidden_states(
        self,
        model_inputs: Dict[str, torch.Tensor],
        layer: int,
    ) -> torch.Tensor:
        """Extract residual stream via output_hidden_states."""
        self.model.eval()

        with torch.no_grad():
            outputs = self.model(
                **model_inputs,
                output_hidden_states=True,
                use_cache=False,
                return_dict=True,
            )

        # hidden_states is tuple of (embedding, layer_0, layer_1, ..., layer_n)
        # So layer i activations are at index i+1
        hidden_states = outputs.hidden_states
        activations = hidden_states[layer + 1]

        return activations

    def _extract_via_hooks(
        self,
        model_inputs: Dict[str, torch.Tensor],
        layer: int,
        hookpoint: str,
    ) -> torch.Tensor:
        """Extract activations via forward hooks."""
        self._clear_hooks()

        # Find the target module
        target_layer = self._layers[layer]

        if hookpoint == "mlp":
            target_module = target_layer.mlp
        elif hookpoint == "att":
            target_module = target_layer.self_attn
        else:
            target_module = target_layer

        # Register hook
        hook = target_module.register_forward_hook(self._make_hook(f"layer_{layer}_{hookpoint}"))
        self._hooks.append(hook)

        # Forward pass
        self.model.eval()
        with torch.no_grad():
            self.model(
                **model_inputs,
                use_cache=False,
                return_dict=True,
            )

        # Get cached activations
        activations = self._activation_cache.get(f"layer_{layer}_{hookpoint}")

        self._clear_hooks()

        if activations is None:
            raise RuntimeError(f"Failed to capture activations for {hookpoint} at layer {layer}")

        return activations

    def _filter_by_token_mode(
        self,
        activations: torch.Tensor,
        input_ids: torch.Tensor,
        pixel_values: Optional[torch.Tensor],
        token_mode: str,
    ) -> torch.Tensor:
        """Filter activations based on token mode."""
        if token_mode == "all_tokens":
            return activations

        # Find image span
        start, end, k_img = self.find_image_span(input_ids, pixel_values)

        if token_mode == "image_only":
            return activations[:, start:end, :]
        elif token_mode == "text_only":
            # Concatenate text before and after image tokens
            text_before = activations[:, :start, :]
            text_after = activations[:, end:, :]
            return torch.cat([text_before, text_after], dim=1)

        return activations


def compute_sae_metrics(
    activations: torch.Tensor,
    sae,
) -> Dict[str, Any]:
    """Compute SAE reconstruction metrics.

    Args:
        activations: Input activations [batch, seq, d_model]
        sae: SAE model with forward(x) -> (x_hat, features)

    Returns:
        Dict with JSON-serializable metrics:
        - l2_loss_per_token: Per-token L2 reconstruction loss
        - l2_loss_mean: Mean L2 loss
        - fvu: Fraction of Variance Unexplained
        - l0_per_token: Per-token L0 sparsity (nonzero feature count)
        - l0_mean: Mean L0 sparsity
        - num_tokens: Number of tokens analyzed
        - d_model: Model hidden dimension
        - d_sae: SAE feature dimension
    """
    # Ensure activations are on same device as SAE
    device = next(sae.parameters()).device
    activations = activations.to(device)

    # Forward pass through SAE
    with torch.no_grad():
        x_hat, features = sae(activations)

    # L2 reconstruction loss per token
    # ||x - x_hat||_2^2 for each token
    residual = activations - x_hat
    l2_per_token = (residual ** 2).sum(dim=-1)  # [batch, seq]

    # Flatten if batched
    if l2_per_token.ndim > 1:
        l2_per_token = l2_per_token.flatten()

    l2_mean = l2_per_token.mean().item()

    # FVU = var(residual) / var(original)
    var_residual = residual.var().item()
    var_original = activations.var().item()
    fvu = var_residual / max(var_original, 1e-10)

    # L0 sparsity: count of nonzero features per token
    l0_per_token = (features != 0).sum(dim=-1)  # [batch, seq]
    if l0_per_token.ndim > 1:
        l0_per_token = l0_per_token.flatten()

    l0_mean = l0_per_token.float().mean().item()

    return {
        "l2_loss_per_token": l2_per_token.cpu().tolist(),
        "l2_loss_mean": l2_mean,
        "fvu": fvu,
        "l0_per_token": l0_per_token.cpu().tolist(),
        "l0_mean": l0_mean,
        "num_tokens": int(l2_per_token.numel()),
        "d_model": int(activations.shape[-1]),
        "d_sae": int(features.shape[-1]),
    }


def run_sae_on_batch(
    pairs: List[Dict[str, Any]],
    layers: List[int],
    capturer: ActivationCapturer,
    sae_loader: Callable[[int], Any],
    token_mode: str = "text_only",
) -> Iterator[Dict[str, Any]]:
    """Run SAE analysis on a batch of image-question pairs.

    For each pair, extracts activations for both the original question and its
    paraphrase at each specified layer, computes SAE reconstruction metrics,
    and computes feature deltas between original and paraphrase.

    Args:
        pairs: List of dicts with keys: image (PIL Image or path), question (str),
            paraphrase (str), and optionally question_id, ground_truth
        layers: List of layer indices to analyze
        capturer: Initialized ActivationCapturer
        sae_loader: Function that returns SAE for a given layer
        token_mode: Which tokens to analyze ("text_only", "image_only", "all_tokens")

    Yields:
        Dict per pair+layer with keys:
        - pair_idx: Index of the pair in the input list
        - question_id: From pair dict if present
        - ground_truth: From pair dict if present
        - question: Original question text
        - paraphrase: Paraphrase text
        - layer: Layer index
        - token_mode: Token mode used
        - original_metrics: SAE metrics dict for original question
        - paraphrase_metrics: SAE metrics dict for paraphrase
        - feature_deltas: Feature delta dict between original and paraphrase
    """
    from tqdm import tqdm

    # Cache SAEs per layer to avoid reloading
    sae_cache: Dict[int, Any] = {}

    total = len(pairs) * len(layers)
    pbar = tqdm(total=total, desc="SAE batch analysis")

    for pair_idx, pair in enumerate(pairs):
        image = pair["image"]
        question = pair["question"]
        paraphrase = pair["paraphrase"]

        # Prepare inputs for original and paraphrase
        inputs_orig = capturer.prepare_inputs(image, question)
        inputs_para = capturer.prepare_inputs(image, paraphrase)

        for layer in layers:
            # Load or retrieve cached SAE
            if layer not in sae_cache:
                sae_cache[layer] = sae_loader(layer)
            sae = sae_cache[layer]

            # Extract activations for both prompts
            acts_orig = capturer.extract_activations(
                inputs_orig, layer, hookpoint="resid_post", token_mode=token_mode
            )
            acts_para = capturer.extract_activations(
                inputs_para, layer, hookpoint="resid_post", token_mode=token_mode
            )

            # Compute SAE metrics for both
            metrics_orig = compute_sae_metrics(acts_orig, sae)
            metrics_para = compute_sae_metrics(acts_para, sae)

            # Run SAE forward pass to get features for delta computation
            device = next(sae.parameters()).device
            with torch.no_grad():
                _, features_orig = sae(acts_orig.to(device))
                _, features_para = sae(acts_para.to(device))

            # Compute feature deltas between original and paraphrase
            deltas = compute_feature_deltas(features_orig, features_para)

            result = {
                "pair_idx": pair_idx,
                "question": question,
                "paraphrase": paraphrase,
                "layer": layer,
                "token_mode": token_mode,
                "original_metrics": metrics_orig,
                "paraphrase_metrics": metrics_para,
                "feature_deltas": deltas,
            }

            # Include optional fields from the pair dict
            if "question_id" in pair:
                result["question_id"] = pair["question_id"]
            if "ground_truth" in pair:
                result["ground_truth"] = pair["ground_truth"]

            pbar.update(1)
            yield result

    pbar.close()


def test_reconstruction_preserves_behavior(
    capturer: ActivationCapturer,
    sae,
    inputs: Dict[str, torch.Tensor],
    layer: int,
    answer_tokens: Optional[List[int]] = None,
    top_k: int = 5,
) -> Dict[str, Any]:
    """Test whether SAE reconstruction preserves model behavior.

    Compares logits from:
    1. Normal forward pass
    2. Forward pass with activations replaced by SAE reconstruction at specified layer

    Args:
        capturer: Initialized ActivationCapturer
        sae: Loaded SAE for the specified layer
        inputs: Prepared model inputs
        layer: Layer index to patch
        answer_tokens: Optional list of token IDs to track (e.g., yes/no tokens)
        top_k: Number of top tokens to compare

    Returns:
        Dict with:
        - top_k_original: Top K tokens from normal forward
        - top_k_patched: Top K tokens from patched forward
        - top_k_match: Whether top-1 token matches
        - answer_logit_diff: Dict of logit differences for answer tokens
        - kl_divergence: KL divergence between output distributions
    """
    model = capturer.model
    processor = capturer.processor

    # Prepare model inputs
    model_inputs = {
        k: v for k, v in inputs.items()
        if not k.startswith("_") and isinstance(v, torch.Tensor)
    }

    # Get normal logits
    model.eval()
    with torch.no_grad():
        normal_outputs = model(
            **model_inputs,
            output_hidden_states=True,
            use_cache=False,
            return_dict=True,
        )
        normal_logits = normal_outputs.logits[0, -1, :]  # Last token position

    # Get hidden states at the target layer
    hidden_states = normal_outputs.hidden_states[layer + 1]  # +1 because index 0 is embeddings

    # Apply SAE reconstruction
    with torch.no_grad():
        reconstructed, _ = sae(hidden_states)

    # Now we need to do a patched forward pass
    # This requires hooking the model to replace activations
    patched_hidden = [None]

    def patch_hook(module, input, output):
        # Replace output with reconstructed activations
        if isinstance(output, tuple):
            return (reconstructed,) + output[1:]
        return reconstructed

    # Find the target layer module
    target_layer = capturer._layers[layer]

    # Register hook
    hook = target_layer.register_forward_hook(patch_hook)

    try:
        with torch.no_grad():
            patched_outputs = model(
                **model_inputs,
                use_cache=False,
                return_dict=True,
            )
            patched_logits = patched_outputs.logits[0, -1, :]
    finally:
        hook.remove()

    # Compare results
    normal_probs = F.softmax(normal_logits, dim=-1)
    patched_probs = F.softmax(patched_logits, dim=-1)

    # Top K tokens
    top_k_normal = torch.topk(normal_logits, top_k)
    top_k_patched = torch.topk(patched_logits, top_k)

    # Decode tokens
    top_k_original_tokens = [
        (processor.decode([idx.item()]), normal_logits[idx].item())
        for idx in top_k_normal.indices
    ]
    top_k_patched_tokens = [
        (processor.decode([idx.item()]), patched_logits[idx].item())
        for idx in top_k_patched.indices
    ]

    # Check if top-1 matches
    top_1_match = top_k_normal.indices[0].item() == top_k_patched.indices[0].item()

    # KL divergence (patched || normal)
    kl_div = F.kl_div(
        patched_probs.log(), normal_probs, reduction="sum"
    ).item()

    # Answer token logit differences
    answer_logit_diff = {}
    if answer_tokens:
        for token_id in answer_tokens:
            token_str = processor.decode([token_id])
            diff = patched_logits[token_id].item() - normal_logits[token_id].item()
            answer_logit_diff[token_str] = {
                "token_id": token_id,
                "normal_logit": normal_logits[token_id].item(),
                "patched_logit": patched_logits[token_id].item(),
                "diff": diff,
            }

    return {
        "layer": layer,
        "top_k_original": top_k_original_tokens,
        "top_k_patched": top_k_patched_tokens,
        "top_1_match": top_1_match,
        "answer_logit_diff": answer_logit_diff,
        "kl_divergence": kl_div,
    }


def compute_feature_deltas(
    features_a: torch.Tensor,
    features_b: torch.Tensor,
    top_k: int = 50,
) -> Dict[str, Any]:
    """Compute feature-level differences between two SAE encodings.

    For PSF analysis: use features_a = original prompt, features_b = paraphrase prompt.
    Analyzes which features change most between the two.

    Args:
        features_a: SAE features for prompt A [1, seq_a, d_sae]
        features_b: SAE features for prompt B [1, seq_b, d_sae]
        top_k: Number of top features to return

    Returns:
        Dict with:
        - top_k_features: List of (feature_idx, mean_delta, direction) for top changing features
        - last_token_deltas: Feature deltas at last token position
        - mean_deltas: Mean feature deltas across all tokens
        - active_in_a_only: Features active in A but not B
        - active_in_b_only: Features active in B but not A
    """
    # Get last token features (most relevant for next-token prediction)
    last_a = features_a[0, -1, :]  # [d_sae]
    last_b = features_b[0, -1, :]

    # Compute delta at last position
    last_delta = last_b - last_a

    # Top K features by absolute delta at last position
    abs_delta = last_delta.abs()
    top_k_indices = torch.topk(abs_delta, min(top_k, len(abs_delta))).indices

    top_k_features = []
    for idx in top_k_indices:
        idx = idx.item()
        delta = last_delta[idx].item()
        direction = "increased" if delta > 0 else "decreased"
        top_k_features.append({
            "feature_idx": idx,
            "delta": delta,
            "direction": direction,
            "value_a": last_a[idx].item(),
            "value_b": last_b[idx].item(),
        })

    # Mean features across all tokens
    mean_a = features_a.mean(dim=1).squeeze()  # [d_sae]
    mean_b = features_b.mean(dim=1).squeeze()
    mean_delta = mean_b - mean_a

    # Features active in one but not the other
    active_a = (features_a[0, -1, :] != 0)
    active_b = (features_b[0, -1, :] != 0)

    active_in_a_only = (active_a & ~active_b).nonzero(as_tuple=True)[0].tolist()
    active_in_b_only = (~active_a & active_b).nonzero(as_tuple=True)[0].tolist()

    return {
        "top_k_features": top_k_features,
        "last_token_delta_l1": last_delta.abs().sum().item(),
        "last_token_delta_l2": last_delta.norm().item(),
        "mean_delta_l1": mean_delta.abs().sum().item(),
        "num_active_a_only": len(active_in_a_only),
        "num_active_b_only": len(active_in_b_only),
        "active_in_a_only": active_in_a_only[:20],  # Limit for readability
        "active_in_b_only": active_in_b_only[:20],
    }
