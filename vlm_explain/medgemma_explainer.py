"""
MedGemma Explainer for Visual Explainability.

Implements DEX-AR and Grad-ECLIP style attribution for MedGemma models.
Supports google/medgemma-4b-it and google/medgemma-27b-it.

Key implementation details for MedGemma:
- Uses teacher forcing (not free generation) for attribution
- Keeps sequences short to avoid sliding window attention issues
- Uses eager attention to expose attention weights
- 256 image tokens from 4096 SigLIP patches (16x16 compression)
"""

import torch
import torch.nn.functional as F
import numpy as np
from PIL import Image
from typing import Optional, Dict, List, Tuple, Union, Callable
from contextlib import contextmanager
from dataclasses import dataclass
import warnings

from vlm_explain.explainer import VLMExplainer


@dataclass
class AttributionResult:
    """Result from attribution methods."""
    heatmap: np.ndarray  # 2D heatmap at image resolution
    raw_scores: np.ndarray  # Raw 256-token scores before upsampling
    patch_scores: Optional[np.ndarray]  # 4096 patch scores if available
    metadata: Dict


class MedGemmaExplainer(VLMExplainer):
    """VLM Explainer for MedGemma models.

    MedGemma architecture:
    - SigLIP vision encoder: 896x896 -> 64x64 patches (patch_size=14)
    - Multi-modal projector: 4096 patches -> 256 tokens (4x4 compression)
    - Gemma 3 decoder with sliding window attention

    Special tokens:
    - BOI (begin of image): marks start of image tokens
    - EOI (end of image): marks end of image tokens
    - Image soft token ID: 262144
    """

    # MedGemma special token IDs
    IMAGE_SOFT_TOKEN_ID = 262144
    BOI_TOKEN_ID = 255999  # <start_of_image>
    EOI_TOKEN_ID = 256000  # <end_of_image>

    def __init__(self, model, processor, device=None, dtype=None):
        """Initialize MedGemma explainer.

        Args:
            model: MedGemma model (AutoModelForImageTextToText)
            processor: AutoProcessor for MedGemma
            device: Device to use
            dtype: Data type (default: bfloat16)
        """
        super().__init__(model, processor, device, dtype or torch.bfloat16)

        # MedGemma specific parameters
        self.patch_size = 14
        self.pooling_factor = 4
        self.num_image_tokens = 256  # After compression
        self.num_patches = 4096  # Before compression (64x64)
        self.image_token_id = self.IMAGE_SOFT_TOKEN_ID

        # MedGemma/SigLIP requires flipping attention maps to align with image
        self._flip_attention = True

        # Hooks for gradient-based attribution
        self._attn_probs_cache = {}
        self._attn_grad_hooks = []
        self._resampler_cache = {}

    # =========================================================================
    # Core Input Preparation
    # =========================================================================

    def prepare_inputs(self, image: Union[str, Image.Image], prompt: str,
                       add_instruction: bool = True) -> dict:
        """Prepare inputs for MedGemma with short prompt for attribution.

        IMPORTANT: Keep prompts short to avoid sliding window attention issues.
        Put the question right after the image.
        """
        if isinstance(image, str):
            image = Image.open(image).convert('RGB')

        # Format for MedGemma with proper chat template
        messages = [
            {
                "role": "user",
                "content": [
                    {"type": "image"},
                    {"type": "text", "text": prompt}
                ]
            }
        ]

        # Get text template
        text = self.processor.tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        )

        # Process inputs
        inputs = self.processor(
            text=text,
            images=image,
            return_tensors="pt"
        )

        # Move to device and convert to proper dtype
        for k, v in inputs.items():
            if isinstance(v, torch.Tensor):
                inputs[k] = v.to(self.device)
                if v.dtype.is_floating_point:
                    inputs[k] = inputs[k].to(self.dtype)

        # Store metadata
        inputs['_image'] = image
        inputs['_prompt'] = prompt
        inputs['_input_len'] = inputs['input_ids'].shape[1]

        return inputs

    def find_visual_positions(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Find visual token positions by locating BOI and EOI tokens.

        Do not assume the 256 tokens are at the start. Find them from input_ids
        by locating BOI and EOI, or by matching the special image token id.

        Returns:
            Boolean mask of shape [seq_len] where True = visual position
        """
        if input_ids.ndim > 1:
            input_ids = input_ids[0]

        seq_len = input_ids.shape[0]
        ids = input_ids.tolist()

        # Method 1: Find by BOI/EOI tokens
        try:
            boi_idx = ids.index(self.BOI_TOKEN_ID)
            eoi_idx = ids.index(self.EOI_TOKEN_ID)
            visual_start = boi_idx + 1
            visual_end = eoi_idx
        except ValueError:
            # Method 2: Find by image soft token ID
            image_positions = (input_ids == self.IMAGE_SOFT_TOKEN_ID).nonzero(as_tuple=True)[0]
            if len(image_positions) > 0:
                visual_start = image_positions[0].item()
                visual_end = image_positions[-1].item() + 1
            else:
                # Fallback: assume first 256 positions
                visual_start = 0
                visual_end = min(self.num_image_tokens, seq_len)

        # Create boolean mask
        is_visual = torch.zeros(seq_len, dtype=torch.bool, device=input_ids.device)
        is_visual[visual_start:visual_end] = True

        return is_visual

    def find_image_span(self, inputs: dict) -> Tuple[int, int, Tuple[int, int]]:
        """Find image token span for MedGemma.

        MedGemma uses SigLIP with:
        - Patch size: 14x14
        - Pooling: 4x4 average pooling
        - For 896x896: 64x64 patches -> 16x16 pooled = 256 tokens
        """
        # Get image dimensions from pixel_values
        if 'pixel_values' in inputs:
            B, C, H, W = inputs['pixel_values'].shape
        elif '_image' in inputs:
            img = inputs['_image']
            if isinstance(img, Image.Image):
                W, H = img.size
            else:
                H, W = img.shape[:2]
        else:
            H, W = 896, 896  # MedGemma default

        # Compute grid dimensions
        Gh = H // self.patch_size  # Patch grid height (64 for 896)
        Gw = W // self.patch_size  # Patch grid width (64 for 896)

        # After average pooling (4x4)
        gH = Gh // self.pooling_factor  # 16 for 896
        gW = Gw // self.pooling_factor  # 16 for 896
        K_img = gH * gW  # 256 for 896x896

        # Find image token positions
        if 'input_ids' in inputs:
            input_ids = inputs['input_ids'][0] if inputs['input_ids'].ndim > 1 else inputs['input_ids']
            is_visual = self.find_visual_positions(input_ids)
            visual_positions = is_visual.nonzero(as_tuple=True)[0]

            if len(visual_positions) > 0:
                start = visual_positions[0].item()
                end = visual_positions[-1].item() + 1
                actual_tokens = end - start

                # Adjust grid if needed
                if actual_tokens != K_img:
                    K_img = actual_tokens
                    gH = gW = int(np.sqrt(K_img))
                    if gH * gW != K_img:
                        # Non-square, find factors
                        for i in range(int(np.sqrt(K_img)), 0, -1):
                            if K_img % i == 0:
                                gH, gW = i, K_img // i
                                break

                return (start, end, (gH, gW))

        # Fallback
        return (0, K_img, (gH, gW))

    # =========================================================================
    # Teacher Forcing Score Computation
    # =========================================================================

    def score_next_token_logit(
        self,
        inputs: dict,
        token_id: int,
        output_attentions: bool = True
    ) -> Tuple[torch.Tensor, dict]:
        """Score the logit for a specific token using teacher forcing.

        Use teacher forcing, not free generation. If you want attribution for
        the word "right", you want the gradient of the "right" logit at the
        exact step where it is predicted.

        Args:
            inputs: Model inputs
            token_id: Token ID to score (e.g., tokenizer.encode(" right")[0])
            output_attentions: Whether to return attention weights

        Returns:
            (logit_scalar, outputs_dict)
        """
        model_inputs = {k: v for k, v in inputs.items()
                       if not k.startswith('_') and k != 'generated_ids'}

        # Ensure proper dtype
        for k, v in model_inputs.items():
            if isinstance(v, torch.Tensor) and v.dtype.is_floating_point:
                model_inputs[k] = v.to(self.dtype)

        with self._set_attn_impl("eager"):
            out = self.model(
                **model_inputs,
                use_cache=False,
                output_attentions=output_attentions,
                return_dict=True
            )

        # Get logit for target token at last position
        logit = out.logits[0, -1, token_id]

        return logit, {
            'logits': out.logits,
            'attentions': out.attentions if output_attentions else None
        }

    def logprob_of_token(self, inputs: dict, token_id: int) -> float:
        """Compute log-probability of a specific token (no grad)."""
        with torch.inference_mode():
            logit, _ = self.score_next_token_logit(inputs, token_id, output_attentions=False)
            model_inputs = {k: v for k, v in inputs.items()
                           if not k.startswith('_') and k != 'generated_ids'}
            for k, v in model_inputs.items():
                if isinstance(v, torch.Tensor) and v.dtype.is_floating_point:
                    model_inputs[k] = v.to(self.dtype)

            with self._set_attn_impl("sdpa"):
                out = self.model(**model_inputs, use_cache=False, return_dict=True)
            log_probs = F.log_softmax(out.logits[0, -1], dim=-1)
            return log_probs[token_id].item()

    # =========================================================================
    # DEX-AR Style Attribution
    # =========================================================================

    def dexar_attribution(
        self,
        inputs: dict,
        target_token_id: int,
        layers: Optional[List[int]] = None,
        apply_relu: bool = True
    ) -> AttributionResult:
        """DEX-AR style attribution on MedGemma's Gemma 3 decoder.

        Computes gradient of target token logit with respect to self-attention maps,
        then focuses on the last query row and visual token columns.

        Key formulas (from DEX-AR paper):
        1. Gradients: ∇A_{l,t} = ∂logit / ∂A_{l,t}, extract last row and visual columns
        2. Head weight: w = ReLU(max_j(∇A_vis[i,j]) - max_j(∇A_text[i,j]))
        3. Heatmap: E(t) = Σ_l Σ_i w_{l,t,i} * ∇A_{l,t,-1,v}[i,:]

        Args:
            inputs: Model inputs from prepare_inputs
            target_token_id: Token ID to explain (e.g., " right" token)
            layers: Layer indices to use (None = all)
            apply_relu: Apply ReLU to keep only positive attribution

        Returns:
            AttributionResult with heatmap and metadata
        """
        # Find visual positions
        input_ids = inputs['input_ids']
        is_visual = self.find_visual_positions(input_ids)
        is_text = ~is_visual
        visual_pos = is_visual.nonzero(as_tuple=True)[0]
        text_pos = is_text.nonzero(as_tuple=True)[0]
        num_visual = len(visual_pos)

        # Get grid dimensions
        i0, i1, (gH, gW) = self.find_image_span(inputs)

        # Setup hooks to capture attention probabilities and retain grad
        self._setup_attn_grad_hooks()

        try:
            # Forward pass with gradient tracking
            model_inputs = {k: v for k, v in inputs.items()
                           if not k.startswith('_') and k != 'generated_ids'}

            for k, v in model_inputs.items():
                if isinstance(v, torch.Tensor) and v.dtype.is_floating_point:
                    model_inputs[k] = v.to(self.dtype)

            # Enable gradients
            self.model.eval()
            with torch.enable_grad():
                with self._set_attn_impl("eager"):
                    out = self.model(
                        **model_inputs,
                        use_cache=False,
                        output_attentions=True,
                        return_dict=True
                    )

                # Get target logit
                target_logit = out.logits[0, -1, target_token_id]

                # Backward pass
                target_logit.backward(retain_graph=False)

            # Collect gradients from cached attention probs
            num_layers = len(self._attn_probs_cache)
            if layers is None:
                layers = list(range(num_layers))

            # Aggregate scores across layers
            scores = torch.zeros(num_visual, device=self.device, dtype=torch.float32)

            for layer_idx in layers:
                if layer_idx not in self._attn_probs_cache:
                    continue

                A = self._attn_probs_cache[layer_idx]  # [B, H, Q, K]
                if A.grad is None:
                    continue

                G = A.grad[0]  # [H, Q, K]

                # Get last query row (current step)
                G_last = G[:, -1, :]  # [H, K]

                # Split into visual and text positions
                G_vis = G_last[:, visual_pos]  # [H, num_visual]
                G_txt = G_last[:, text_pos] if len(text_pos) > 0 else torch.zeros(G_last.shape[0], 1, device=G_last.device)

                # Compute head weights using DEX-AR max strategy
                S_img = G_vis.max(dim=1).values  # [H]
                S_txt = G_txt.max(dim=1).values  # [H]
                w = F.relu(S_img - S_txt)  # [H]

                # Aggregate to visual token scores
                if apply_relu:
                    layer_score = (w[:, None] * F.relu(G_vis)).sum(dim=0)  # [num_visual]
                else:
                    layer_score = (w[:, None] * G_vis).sum(dim=0)

                scores = scores + layer_score.float()

        finally:
            self._clear_attn_grad_hooks()

        # Normalize scores
        scores = scores.detach().cpu().numpy()
        if scores.max() > scores.min():
            scores = (scores - scores.min()) / (scores.max() - scores.min())

        # Reshape to grid
        raw_scores = scores.copy()
        scores = scores.reshape(gH, gW)

        # Flip for SigLIP alignment
        if self._flip_attention:
            scores = np.flipud(scores).copy()

        # Resize to image dimensions
        image = inputs.get('_image')
        if image is not None:
            target_size = image.size[::-1] if isinstance(image, Image.Image) else image.shape[:2]
            heatmap = self._resize_map(scores, target_size)
        else:
            heatmap = scores

        return AttributionResult(
            heatmap=heatmap,
            raw_scores=raw_scores,
            patch_scores=None,
            metadata={
                'method': 'dexar',
                'num_visual_tokens': num_visual,
                'grid_size': (gH, gW),
                'layers_used': layers,
                'target_token_id': target_token_id
            }
        )

    def _setup_attn_grad_hooks(self):
        """Setup hooks to capture attention probabilities and their gradients."""
        self._clear_attn_grad_hooks()
        self._attn_probs_cache = {}

        def make_hook(layer_idx):
            def hook(module, input, output):
                # Find attention probabilities in output
                # After softmax, store and call retain_grad()
                if isinstance(output, tuple) and len(output) >= 2:
                    attn_probs = output[1]
                    if attn_probs is not None and isinstance(attn_probs, torch.Tensor):
                        attn_probs.retain_grad()
                        self._attn_probs_cache[layer_idx] = attn_probs
            return hook

        # Find language model layers
        model_to_hook = self.model
        if hasattr(self.model, 'language_model'):
            model_to_hook = self.model.language_model
        if hasattr(model_to_hook, 'model'):
            model_to_hook = model_to_hook.model

        layers = None
        if hasattr(model_to_hook, 'layers'):
            layers = model_to_hook.layers

        if layers is not None:
            for idx, layer in enumerate(layers):
                if hasattr(layer, 'self_attn'):
                    hook = layer.self_attn.register_forward_hook(make_hook(idx))
                    self._attn_grad_hooks.append(hook)

    def _clear_attn_grad_hooks(self):
        """Clear attention gradient hooks."""
        for hook in self._attn_grad_hooks:
            hook.remove()
        self._attn_grad_hooks = []
        self._attn_probs_cache = {}

    # =========================================================================
    # Grad-ECLIP Style Attribution
    # =========================================================================

    def grad_eclip_attribution(
        self,
        inputs: dict,
        target_token_id: int,
        use_loosened_attention: bool = True
    ) -> AttributionResult:
        """Grad-ECLIP style attribution at the multi-modal projector.

        The most useful place in MedGemma is the module that turns SigLIP patch
        tokens into the 256 LLM image tokens. This is the bottleneck that decides
        what spatial info survives into the LLM.

        Grad-ECLIP uses:
        - Channel importance from gradients
        - Spatial importance from "loosened attention map" (0-1 norm instead of softmax)
        - Values in the attention layer as the feature map

        Args:
            inputs: Model inputs
            target_token_id: Token to explain
            use_loosened_attention: Use 0-1 norm instead of softmax for spatial weights

        Returns:
            AttributionResult with patch-level heatmap
        """
        # Get grid dimensions
        i0, i1, (gH, gW) = self.find_image_span(inputs)

        # Setup hook for resampler/projector
        self._setup_resampler_hooks()

        try:
            # Forward pass
            model_inputs = {k: v for k, v in inputs.items()
                           if not k.startswith('_') and k != 'generated_ids'}

            for k, v in model_inputs.items():
                if isinstance(v, torch.Tensor) and v.dtype.is_floating_point:
                    model_inputs[k] = v.to(self.dtype)

            self.model.eval()
            with torch.enable_grad():
                with self._set_attn_impl("eager"):
                    out = self.model(
                        **model_inputs,
                        use_cache=False,
                        output_attentions=True,
                        return_dict=True
                    )

                target_logit = out.logits[0, -1, target_token_id]

                # Get projector output and compute gradients
                if 'projector_output' in self._resampler_cache:
                    proj_out = self._resampler_cache['projector_output']
                    proj_out.retain_grad()
                    target_logit.backward(retain_graph=False)

                    # Channel importance: mean of gradient over spatial dimensions
                    if proj_out.grad is not None:
                        grad = proj_out.grad[0]  # [Q, D] where Q=256
                        w_c = grad.mean(dim=0)  # [D] channel weights

                        # Spatial importance with loosened attention
                        # Use gradient norm per query position
                        s_q = grad.norm(dim=-1)  # [Q]

                        # Value features
                        v = proj_out[0].detach()  # [Q, D]

                        # Compute scores: H[q] = ReLU(s[q] * Σ_c w_c * v[q,c])
                        scores = F.relu(s_q * (w_c * v).sum(dim=-1))  # [Q]
                        scores = scores.detach().float().cpu().numpy()
                    else:
                        scores = np.ones(gH * gW) / (gH * gW)
                else:
                    # Fallback to attention-based method
                    scores = self._compute_attention_scores(inputs, target_token_id)

        finally:
            self._clear_resampler_hooks()

        # Normalize
        if scores.max() > scores.min():
            scores = (scores - scores.min()) / (scores.max() - scores.min())

        raw_scores = scores.copy()
        scores = scores.reshape(gH, gW)

        if self._flip_attention:
            scores = np.flipud(scores).copy()

        # Resize to image
        image = inputs.get('_image')
        if image is not None:
            target_size = image.size[::-1] if isinstance(image, Image.Image) else image.shape[:2]
            heatmap = self._resize_map(scores, target_size)
        else:
            heatmap = scores

        return AttributionResult(
            heatmap=heatmap,
            raw_scores=raw_scores,
            patch_scores=None,
            metadata={
                'method': 'grad_eclip',
                'grid_size': (gH, gW),
                'target_token_id': target_token_id
            }
        )

    def _setup_resampler_hooks(self):
        """Setup hooks for the multi-modal projector/resampler."""
        self._resampler_cache = {}

        def hook(module, input, output):
            if isinstance(output, torch.Tensor):
                self._resampler_cache['projector_output'] = output
            elif isinstance(output, tuple) and len(output) > 0:
                self._resampler_cache['projector_output'] = output[0]

        # Find the projector module
        if hasattr(self.model, 'multi_modal_projector'):
            hook_handle = self.model.multi_modal_projector.register_forward_hook(hook)
            self._resampler_hooks = [hook_handle]
        else:
            self._resampler_hooks = []

    def _clear_resampler_hooks(self):
        """Clear resampler hooks."""
        if hasattr(self, '_resampler_hooks'):
            for hook in self._resampler_hooks:
                hook.remove()
        self._resampler_hooks = []
        self._resampler_cache = {}

    def _compute_attention_scores(self, inputs: dict, target_token_id: int) -> np.ndarray:
        """Fallback: compute attention-based scores."""
        i0, i1, (gH, gW) = self.find_image_span(inputs)
        K_img = i1 - i0

        # Use raw attention map
        result = self.raw_attn_map(inputs, target_t=-1, layers=[-1, -2, -3, -4])
        if 'heatmap' in result:
            heatmap = result['heatmap']
            if heatmap.shape[0] != gH or heatmap.shape[1] != gW:
                heatmap = self._resize_map(heatmap, (gH, gW))
            return heatmap.flatten()
        return np.ones(K_img) / K_img

    # =========================================================================
    # Perturbation Tests for Verification
    # =========================================================================

    # =========================================================================
    # Margin-Based Occlusion Test for Grounding Verification
    # =========================================================================

    def compute_margin_score(
        self,
        inputs: dict,
        target_text: str,
        alt_text: str
    ) -> float:
        """Compute margin score: logit(target) - logit(alt).

        Uses margin to cancel generic bias. Computes logits at the step that
        predicts the first answer token (prompt forward pass, logits[:, -1, :]).

        Args:
            inputs: Model inputs from prepare_inputs
            target_text: Target token text (e.g., "Right")
            alt_text: Alternative token text (e.g., "Left")

        Returns:
            Margin score (float)
        """
        # Get token IDs (add space prefix for proper tokenization)
        target_id = self.get_token_id(" " + target_text)
        alt_id = self.get_token_id(" " + alt_text)

        # Forward pass on prompt only (no generation)
        model_inputs = {k: v for k, v in inputs.items()
                       if not k.startswith('_') and k != 'generated_ids'}

        for k, v in model_inputs.items():
            if isinstance(v, torch.Tensor) and v.dtype.is_floating_point:
                model_inputs[k] = v.to(self.dtype)

        with torch.inference_mode():
            with self._set_attn_impl("sdpa"):
                out = self.model(**model_inputs, use_cache=False, return_dict=True)

        # Logits at last position predict next token
        logits = out.logits[0, -1]  # [vocab_size]

        margin = (logits[target_id] - logits[alt_id]).float().cpu().item()
        return margin

    def soft_half_masks(
        self,
        width: int,
        height: int,
        side: str,
        blur_radius: int = 15
    ) -> np.ndarray:
        """Create soft half-plane masks for left/right occlusion.

        Args:
            width: Image width
            height: Image height
            side: "left" or "right"
            blur_radius: Gaussian blur radius for soft edges

        Returns:
            Alpha mask [H, W] in range [0, 1]
        """
        from PIL import ImageFilter

        # Create binary mask
        mask = np.zeros((height, width), dtype=np.uint8)
        mid = width // 2

        if side == "left":
            mask[:, :mid] = 255
        else:
            mask[:, mid:] = 255

        # Apply Gaussian blur for soft edges
        mask_pil = Image.fromarray(mask, mode="L")
        mask_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=blur_radius))
        alpha = np.array(mask_pil).astype(np.float32) / 255.0

        return alpha

    def make_blur_fill(self, image_pil: Image.Image, blur_radius: int = 25) -> Image.Image:
        """Create blurred version of image for fill."""
        from PIL import ImageFilter
        return image_pil.filter(ImageFilter.GaussianBlur(radius=blur_radius))

    def apply_soft_occlusion(
        self,
        image_pil: Image.Image,
        alpha: np.ndarray,
        fill_pil: Image.Image
    ) -> Image.Image:
        """Apply soft occlusion using alpha blending.

        Formula: occluded = image * (1 - alpha) + fill * alpha

        Args:
            image_pil: Original image
            alpha: Soft mask [H, W] in range [0, 1]
            fill_pil: Fill image (usually blurred original)

        Returns:
            Occluded image
        """
        img = np.array(image_pil).astype(np.float32)
        fill = np.array(fill_pil).astype(np.float32)

        # Handle grayscale
        if img.ndim == 2:
            img = img[:, :, None]
            fill = fill[:, :, None]

        alpha3 = alpha[:, :, None]
        out = img * (1.0 - alpha3) + fill * alpha3
        out = np.clip(out, 0, 255).astype(np.uint8)

        if out.shape[2] == 1:
            out = out[:, :, 0]

        return Image.fromarray(out)

    def occlusion_test_halves(
        self,
        image_pil: Image.Image,
        prompt: str,
        target: str = "Right",
        alt: str = "Left",
        blur_radius: int = 15
    ) -> Dict:
        """Half-plane occlusion test for laterality grounding.

        Tests whether the model is grounded by comparing score drops when
        occluding left vs right halves of the image.

        For target "Right":
        - Grounded behavior: drop_right > drop_left
        - Shortcut/not grounded: drop_right ~ drop_left, or both near zero

        Args:
            image_pil: Input image
            prompt: Question prompt
            target: Target token (e.g., "Right")
            alt: Alternative token (e.g., "Left")
            blur_radius: Blur radius for soft masks

        Returns:
            Dict with scores, drops, and occluded images
        """
        w, h = image_pil.size

        # Create blurred fill
        fill = self.make_blur_fill(image_pil)

        # Baseline score
        inputs = self.prepare_inputs(image_pil, prompt)
        s0 = self.compute_margin_score(inputs, target, alt)

        # Occlude left half
        alpha_L = self.soft_half_masks(w, h, "left", blur_radius)
        img_L = self.apply_soft_occlusion(image_pil, alpha_L, fill)
        inputs_L = self.prepare_inputs(img_L, prompt)
        sL = self.compute_margin_score(inputs_L, target, alt)

        # Occlude right half
        alpha_R = self.soft_half_masks(w, h, "right", blur_radius)
        img_R = self.apply_soft_occlusion(image_pil, alpha_R, fill)
        inputs_R = self.prepare_inputs(img_R, prompt)
        sR = self.compute_margin_score(inputs_R, target, alt)

        # Compute drops
        drop_L = s0 - sL
        drop_R = s0 - sR

        return {
            'score_original': s0,
            'score_occlude_left': sL,
            'score_occlude_right': sR,
            'drop_left': drop_L,
            'drop_right': drop_R,
            'drop_ratio': drop_R / (drop_L + 1e-8) if drop_L != 0 else float('inf'),
            'grounded': drop_R > drop_L if target == "Right" else drop_L > drop_R,
            'occluded_left_image': img_L,
            'occluded_right_image': img_R,
        }

    def occlusion_test_masks(
        self,
        image_pil: Image.Image,
        prompt: str,
        right_mask: np.ndarray,
        left_mask: np.ndarray,
        target: str = "Right",
        alt: str = "Left",
        blur_radius: int = 15
    ) -> Dict:
        """Lung mask occlusion test for true laterality grounding.

        Uses actual lung segmentation masks instead of half-planes.

        Args:
            image_pil: Input image
            prompt: Question prompt
            right_mask: Binary mask for right lung [H, W]
            left_mask: Binary mask for left lung [H, W]
            target: Target token (e.g., "Right")
            alt: Alternative token (e.g., "Left")
            blur_radius: Blur radius for soft mask edges

        Returns:
            Dict with scores, drops, and occluded images
        """
        from scipy.ndimage import gaussian_filter

        w, h = image_pil.size

        # Create blurred fill
        fill = self.make_blur_fill(image_pil)

        # Baseline score
        inputs = self.prepare_inputs(image_pil, prompt)
        s0 = self.compute_margin_score(inputs, target, alt)

        # Soft left lung mask
        alpha_L = gaussian_filter(left_mask.astype(np.float32), sigma=blur_radius)
        alpha_L = alpha_L / (alpha_L.max() + 1e-8)  # Normalize to [0, 1]
        img_L = self.apply_soft_occlusion(image_pil, alpha_L, fill)
        inputs_L = self.prepare_inputs(img_L, prompt)
        sL = self.compute_margin_score(inputs_L, target, alt)

        # Soft right lung mask
        alpha_R = gaussian_filter(right_mask.astype(np.float32), sigma=blur_radius)
        alpha_R = alpha_R / (alpha_R.max() + 1e-8)
        img_R = self.apply_soft_occlusion(image_pil, alpha_R, fill)
        inputs_R = self.prepare_inputs(img_R, prompt)
        sR = self.compute_margin_score(inputs_R, target, alt)

        # Compute drops
        drop_L = s0 - sL
        drop_R = s0 - sR

        return {
            'score_original': s0,
            'score_occlude_left': sL,
            'score_occlude_right': sR,
            'drop_left': drop_L,
            'drop_right': drop_R,
            'drop_ratio': drop_R / (drop_L + 1e-8) if drop_L != 0 else float('inf'),
            'grounded': drop_R > drop_L if target == "Right" else drop_L > drop_R,
            'occluded_left_image': img_L,
            'occluded_right_image': img_R,
        }

    def occlusion_control_background(
        self,
        image_pil: Image.Image,
        prompt: str,
        target: str,
        alt: str,
        mask_area_fraction: float = 0.25,
        position: str = "center"
    ) -> Dict:
        """Control: background occlusion of equal area.

        If drop is similar to lung drops, score is sensitive to generic
        corruption, not lung evidence.

        Args:
            image_pil: Input image
            prompt: Question prompt
            target: Target token
            alt: Alternative token
            mask_area_fraction: Fraction of image to occlude
            position: Where to place mask ("center", "top", "bottom")

        Returns:
            Dict with control occlusion results
        """
        w, h = image_pil.size

        # Create rectangular mask in background region
        mask_h = int(h * np.sqrt(mask_area_fraction))
        mask_w = int(w * np.sqrt(mask_area_fraction))

        if position == "center":
            y0 = (h - mask_h) // 2
            x0 = (w - mask_w) // 2
        elif position == "top":
            y0 = 0
            x0 = (w - mask_w) // 2
        else:  # bottom
            y0 = h - mask_h
            x0 = (w - mask_w) // 2

        mask = np.zeros((h, w), dtype=np.float32)
        mask[y0:y0+mask_h, x0:x0+mask_w] = 1.0

        # Soft edges
        from scipy.ndimage import gaussian_filter
        alpha = gaussian_filter(mask, sigma=10)
        alpha = alpha / (alpha.max() + 1e-8)

        # Apply occlusion
        fill = self.make_blur_fill(image_pil)
        img_occ = self.apply_soft_occlusion(image_pil, alpha, fill)

        # Score
        inputs = self.prepare_inputs(image_pil, prompt)
        s0 = self.compute_margin_score(inputs, target, alt)

        inputs_occ = self.prepare_inputs(img_occ, prompt)
        s_occ = self.compute_margin_score(inputs_occ, target, alt)

        return {
            'score_original': s0,
            'score_occluded': s_occ,
            'drop': s0 - s_occ,
            'occluded_image': img_occ,
            'mask_area_fraction': mask_area_fraction
        }

    def occlusion_control_corners(
        self,
        image_pil: Image.Image,
        prompt: str,
        target: str,
        alt: str,
        corner_fraction: float = 0.1
    ) -> Dict:
        """Control: laterality marker occlusion (corners).

        Many X-rays have laterality markers in corners. If score collapses
        when corners are masked, model may be reading markers not anatomy.

        Args:
            image_pil: Input image
            prompt: Question prompt
            target: Target token
            alt: Alternative token
            corner_fraction: Fraction of each dimension for corner size

        Returns:
            Dict with corner occlusion results
        """
        w, h = image_pil.size
        corner_h = int(h * corner_fraction)
        corner_w = int(w * corner_fraction)

        # Create mask for all four corners
        mask = np.zeros((h, w), dtype=np.float32)
        mask[:corner_h, :corner_w] = 1.0  # Top-left
        mask[:corner_h, -corner_w:] = 1.0  # Top-right
        mask[-corner_h:, :corner_w] = 1.0  # Bottom-left
        mask[-corner_h:, -corner_w:] = 1.0  # Bottom-right

        # Soft edges
        from scipy.ndimage import gaussian_filter
        alpha = gaussian_filter(mask, sigma=5)
        alpha = alpha / (alpha.max() + 1e-8)

        # Apply occlusion
        fill = self.make_blur_fill(image_pil)
        img_occ = self.apply_soft_occlusion(image_pil, alpha, fill)

        # Score
        inputs = self.prepare_inputs(image_pil, prompt)
        s0 = self.compute_margin_score(inputs, target, alt)

        inputs_occ = self.prepare_inputs(img_occ, prompt)
        s_occ = self.compute_margin_score(inputs_occ, target, alt)

        return {
            'score_original': s0,
            'score_occluded': s_occ,
            'drop': s0 - s_occ,
            'drop_fraction': (s0 - s_occ) / (abs(s0) + 1e-8),
            'occluded_image': img_occ,
            'marker_reading_likely': abs(s0 - s_occ) > abs(s0) * 0.5
        }

    # Legacy method for backward compatibility
    def occlusion_test(
        self,
        inputs: dict,
        target_token_id: int,
        right_lung_mask: np.ndarray,
        left_lung_mask: np.ndarray,
        occlusion_mode: str = "blur"
    ) -> Dict:
        """Legacy occlusion test. Use occlusion_test_masks for new code."""
        image = inputs.get('_image')
        prompt = inputs.get('_prompt', '')

        # Get token text from ID
        target_text = self.processor.tokenizer.decode([target_token_id]).strip()

        return self.occlusion_test_masks(
            image_pil=image,
            prompt=prompt,
            right_mask=right_lung_mask,
            left_mask=left_lung_mask,
            target=target_text,
            alt="Left" if "right" in target_text.lower() else "Right"
        )

    def _occlude_with_mask(
        self,
        image: np.ndarray,
        mask: np.ndarray,
        mode: str = "blur"
    ) -> np.ndarray:
        """Occlude image region without creating sharp edges.

        Args:
            image: RGB image [H, W, 3]
            mask: Binary mask [H, W], 1 = occlude
            mode: "blur", "mean", or "zero"

        Returns:
            Occluded image
        """
        from scipy.ndimage import gaussian_filter

        x = image.copy().astype(np.float32)
        mask = mask.astype(bool)

        if mode == "blur":
            # Gaussian blur in mask region
            blurred = gaussian_filter(x, sigma=(20, 20, 0))
            x[mask] = blurred[mask]
        elif mode == "mean":
            # Replace with mean intensity
            mean_val = x.mean(axis=(0, 1))
            x[mask] = mean_val
        elif mode == "zero":
            x[mask] = 0

        return x.astype(np.uint8)

    def deletion_insertion_curves(
        self,
        inputs: dict,
        heatmap: np.ndarray,
        target_token_id: int,
        steps: int = 20
    ) -> Dict:
        """Deletion and insertion curves using heatmap for faithfulness evaluation.

        Deletion: Replace important patches first, track score drop.
        Insertion: Start from blurred, add important patches first, track score rise.

        A faithful heatmap should cause fast drop on deletion and fast rise on insertion.

        Args:
            inputs: Model inputs
            heatmap: Attribution heatmap [H, W] or [gH, gW]
            target_token_id: Token to score
            steps: Number of masking steps

        Returns:
            Dict with curves and AUCs
        """
        image = inputs.get('_image')
        if image is None:
            raise ValueError("Input must contain '_image'")

        if isinstance(image, Image.Image):
            image_np = np.array(image)
            H, W = image.size[1], image.size[0]
        else:
            image_np = image.copy()
            H, W = image_np.shape[:2]

        # Work at patch granularity (64x64 for 896x896)
        patch_H = H // self.patch_size
        patch_W = W // self.patch_size

        # Resize heatmap to patch grid
        if heatmap.shape != (patch_H, patch_W):
            heatmap_patches = self._resize_map(heatmap, (patch_H, patch_W))
        else:
            heatmap_patches = heatmap

        # Flatten and rank by importance
        scores_flat = heatmap_patches.flatten()
        ranking = np.argsort(-scores_flat)  # High to low
        n_patches = len(ranking)

        prompt = inputs.get('_prompt', '')

        # Baseline scores
        s_orig = self.logprob_of_token(inputs, target_token_id)

        # Create blurred baseline
        from scipy.ndimage import gaussian_filter
        blurred = gaussian_filter(image_np.astype(np.float32), sigma=(20, 20, 0))
        blurred = blurred.astype(np.uint8)
        inputs_blur = self.prepare_inputs(Image.fromarray(blurred), prompt)
        s_blur = self.logprob_of_token(inputs_blur, target_token_id)

        # Deletion curve
        del_scores = [s_orig]
        for step in range(1, steps + 1):
            k = int(np.floor(step / steps * n_patches))
            mask = self._ranking_to_patch_mask(ranking[:k], patch_H, patch_W)
            mask_full = self._upsample_patch_mask(mask, H, W)
            occluded = self._occlude_with_mask(image_np, mask_full, mode="blur")
            inputs_occ = self.prepare_inputs(Image.fromarray(occluded), prompt)
            del_scores.append(self.logprob_of_token(inputs_occ, target_token_id))

        # Insertion curve
        ins_scores = [s_blur]
        for step in range(1, steps + 1):
            k = int(np.floor(step / steps * n_patches))
            mask = self._ranking_to_patch_mask(ranking[:k], patch_H, patch_W)
            mask_full = self._upsample_patch_mask(mask, H, W)
            # Insert original patches into blurred
            inserted = blurred.copy()
            inserted[mask_full] = image_np[mask_full]
            inputs_ins = self.prepare_inputs(Image.fromarray(inserted), prompt)
            ins_scores.append(self.logprob_of_token(inputs_ins, target_token_id))

        # Normalize curves
        del_curve = np.array(del_scores)
        ins_curve = np.array(ins_scores)

        # AUC computation
        x = np.linspace(0, 1, steps + 1)
        del_auc = np.trapz(del_curve, x) / (del_curve.max() - del_curve.min() + 1e-8)
        ins_auc = np.trapz(ins_curve, x) / (ins_curve.max() - ins_curve.min() + 1e-8)

        return {
            'deletion_curve': del_scores,
            'insertion_curve': ins_scores,
            'deletion_auc': del_auc,
            'insertion_auc': ins_auc,
            'baseline_orig': s_orig,
            'baseline_blur': s_blur
        }

    def _ranking_to_patch_mask(self, indices: np.ndarray, H: int, W: int) -> np.ndarray:
        """Convert flat indices to 2D patch mask."""
        mask = np.zeros(H * W, dtype=bool)
        mask[indices] = True
        return mask.reshape(H, W)

    def _upsample_patch_mask(self, patch_mask: np.ndarray, target_H: int, target_W: int) -> np.ndarray:
        """Upsample patch mask to full image resolution."""
        patch_H, patch_W = patch_mask.shape
        scale_H = target_H // patch_H
        scale_W = target_W // patch_W
        return np.repeat(np.repeat(patch_mask, scale_H, axis=0), scale_W, axis=1)

    def laterality_score(
        self,
        heatmap: np.ndarray,
        right_lung_mask: np.ndarray,
        left_lung_mask: np.ndarray
    ) -> Dict:
        """Compute laterality score from heatmap.

        energy_right = H[right_lung_mask].sum()
        energy_left = H[left_lung_mask].sum()

        Args:
            heatmap: Attribution heatmap [H, W]
            right_lung_mask: Binary mask for right lung
            left_lung_mask: Binary mask for left lung

        Returns:
            Dict with energy values and ratio
        """
        # Ensure masks match heatmap size
        if heatmap.shape != right_lung_mask.shape:
            right_lung_mask = self._resize_map(right_lung_mask.astype(float), heatmap.shape) > 0.5
            left_lung_mask = self._resize_map(left_lung_mask.astype(float), heatmap.shape) > 0.5

        energy_right = heatmap[right_lung_mask].sum()
        energy_left = heatmap[left_lung_mask].sum()

        eps = 1e-8
        ratio = energy_right / (energy_left + eps)

        return {
            'energy_right': float(energy_right),
            'energy_left': float(energy_left),
            'ratio': float(ratio),
            'right_dominant': ratio > 1.0
        }

    # =========================================================================
    # Raw Attention Map (Override for MedGemma)
    # =========================================================================

    def raw_attn_map(
        self,
        inputs: dict,
        target_t: int = -1,
        layers: Optional[List[int]] = None,
        agg_head: str = "mean"
    ) -> Dict:
        """Compute raw attention map for MedGemma.

        Override base class to use proper MedGemma forward pass.

        Args:
            inputs: Model inputs
            target_t: Target token position (-1 for last)
            layers: Layer indices to use (None = last 4)
            agg_head: Head aggregation method ("mean" or "entropy")

        Returns:
            Dict with heatmap and metadata
        """
        self._setup_hooks()

        try:
            # Forward pass with hooks capturing attention
            model_inputs = {k: v for k, v in inputs.items()
                          if not k.startswith('_') and k != 'generated_ids'}

            for k, v in model_inputs.items():
                if isinstance(v, torch.Tensor) and v.dtype.is_floating_point:
                    model_inputs[k] = v.to(self.dtype)

            with torch.inference_mode():
                with self._set_attn_impl("eager"):
                    _ = self.model(**model_inputs, output_attentions=True)

            # Get grid dimensions
            i0, i1, (gH, gW) = self.find_image_span(inputs)
            K_img = i1 - i0

            # Get which layers to use
            total_layers = len(self.attn_records)
            if layers is None:
                selected_layers = list(range(max(0, total_layers - 4), total_layers))
            else:
                selected_layers = []
                for l in layers:
                    if l < 0:
                        l = total_layers + l
                    if 0 <= l < total_layers:
                        selected_layers.append(l)

            # Aggregate attention across layers
            scores = np.zeros(K_img)

            for layer_idx in selected_layers:
                if layer_idx not in self.attn_records:
                    continue

                A_l = self.attn_records[layer_idx]  # [B, H, Q, K]
                if A_l.ndim == 3:
                    A_l = A_l.unsqueeze(1)

                B, H, Q, K = A_l.shape

                # Handle target position
                if target_t < 0:
                    target_t = Q + target_t
                if target_t >= Q:
                    target_t = Q - 1

                # Extract attention to image tokens
                attn_slice = A_l[0, :, target_t, i0:i1].float().cpu().numpy()  # [H, K_img]

                # Aggregate heads
                if agg_head == "mean":
                    layer_scores = attn_slice.mean(axis=0)
                elif agg_head == "entropy":
                    # Weight by inverse entropy
                    eps = 1e-10
                    entropy = -np.sum(attn_slice * np.log(attn_slice + eps), axis=1)
                    weights = 1.0 / (entropy + eps)
                    weights = weights / weights.sum()
                    layer_scores = np.sum(attn_slice * weights[:, None], axis=0)
                else:
                    layer_scores = attn_slice.mean(axis=0)

                scores += layer_scores

            # Normalize
            if scores.max() > scores.min():
                scores = (scores - scores.min()) / (scores.max() - scores.min())

            # Reshape to grid
            raw_scores = scores.copy()
            scores = scores.reshape(gH, gW)

            # Flip for SigLIP alignment
            if self._flip_attention:
                scores = np.flipud(scores).copy()

            # Resize to image
            image = inputs.get('_image')
            if image is not None:
                target_size = image.size[::-1] if isinstance(image, Image.Image) else image.shape[:2]
                heatmap = self._resize_map(scores, target_size)
            else:
                heatmap = scores

            return {
                'heatmap': heatmap,
                'raw_heatmap': raw_scores,
                'grid_size': (gH, gW),
                'layers_used': selected_layers
            }

        finally:
            self._clear_hooks()

    # =========================================================================
    # Backward Compatibility
    # =========================================================================

    def compute_grad_attention(
        self,
        inputs: dict,
        target_token_idx: Optional[int] = None,
        layers: Optional[List[int]] = None,
        use_loosened_attention: bool = True
    ) -> Dict:
        """Backward compatible wrapper for DEX-AR attribution.

        Use dexar_attribution() for new code.
        """
        # Get target token
        if target_token_idx is None:
            if 'generated_ids' not in inputs:
                gen_output = self.generate(inputs, max_new_tokens=50)
                inputs['generated_ids'] = gen_output['generated_ids']
            target_token_idx = inputs['generated_ids'].shape[-1] - 1

        target_token_id = inputs['generated_ids'][0, target_token_idx].item()

        result = self.dexar_attribution(inputs, target_token_id, layers=layers)

        return {
            'heatmap': result.heatmap,
            'raw_heatmap': result.raw_scores,
            'metadata': result.metadata
        }

    # =========================================================================
    # Helper Methods
    # =========================================================================

    def _setup_hooks(self):
        """Setup attention hooks for MedGemma."""
        self._clear_hooks()

        def make_attn_hook(layer_idx):
            def hook(module, input, output):
                if hasattr(output, 'attentions') and output.attentions is not None:
                    attn_probs = output.attentions
                elif isinstance(output, tuple):
                    for item in output:
                        if isinstance(item, torch.Tensor) and item.ndim == 4:
                            attn_probs = item
                            break
                    else:
                        attn_probs = None
                else:
                    attn_probs = None

                if attn_probs is not None:
                    if isinstance(attn_probs, tuple):
                        attn_probs = attn_probs[0]
                    self.attn_records[layer_idx] = attn_probs.detach().float().cpu()
            return hook

        model_to_hook = self.model
        if hasattr(self.model, 'language_model'):
            model_to_hook = self.model.language_model
        if hasattr(model_to_hook, 'model'):
            model_to_hook = model_to_hook.model

        layers = None
        if hasattr(model_to_hook, 'layers'):
            layers = model_to_hook.layers
        elif hasattr(model_to_hook, 'decoder') and hasattr(model_to_hook.decoder, 'layers'):
            layers = model_to_hook.decoder.layers

        if layers is not None:
            for idx, layer in enumerate(layers):
                if hasattr(layer, 'self_attn'):
                    hook = layer.self_attn.register_forward_hook(make_attn_hook(idx))
                    self.hooks.append(hook)

    @contextmanager
    def _set_attn_impl(self, mode: str):
        """Context manager for attention implementation mode."""
        cfg = getattr(self.model, 'config', None)
        prev = getattr(cfg, '_attn_implementation', None) if cfg is not None else None
        if cfg is not None:
            try:
                cfg._attn_implementation = mode
            except Exception:
                pass
        try:
            yield
        finally:
            if cfg is not None and prev is not None:
                try:
                    cfg._attn_implementation = prev
                except Exception:
                    pass

    def generate(self, inputs: dict, max_new_tokens: int = 64, **kwargs) -> dict:
        """Generate with MedGemma."""
        self.attn_records = {}

        gen_kwargs = {
            'max_new_tokens': max_new_tokens,
            'output_attentions': kwargs.get('output_attentions', True),
            'return_dict_in_generate': kwargs.get('return_dict_in_generate', True),
            'use_cache': True,
            'do_sample': False,
        }
        gen_kwargs.update(kwargs)

        model_inputs = {k: v for k, v in inputs.items()
                       if not k.startswith('_') and k != 'generated_ids'}

        with torch.inference_mode():
            outputs = self.model.generate(**model_inputs, **gen_kwargs)

        return {
            'generated_ids': outputs.sequences if hasattr(outputs, 'sequences') else outputs,
            'outputs': outputs
        }

    def _score_margin_step1(self, pixel_values: torch.Tensor, input_ids: torch.Tensor,
                             attention_mask: torch.Tensor, yes_id: int, no_id: int) -> torch.Tensor:
        """Compute decision margin for yes/no questions."""
        B = pixel_values.shape[0]
        if input_ids.shape[0] != B:
            input_ids = input_ids.expand(B, -1)
        if attention_mask is not None and attention_mask.shape[0] != B:
            attention_mask = attention_mask.expand(B, -1)

        self.model.eval()
        device_type = pixel_values.device.type
        with torch.autocast(device_type=device_type, enabled=True), torch.inference_mode():
            with self._set_attn_impl("sdpa"):
                out = self.model(
                    pixel_values=pixel_values,
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                    output_attentions=False,
                    return_dict=True,
                )
            logits = out.logits[:, -1, :]
            return logits[:, yes_id] - logits[:, no_id]

    def decode_tokens(self, token_ids: torch.Tensor) -> str:
        """Decode token IDs to text."""
        return self.processor.tokenizer.decode(token_ids, skip_special_tokens=True)

    def get_yes_no_tokens(self) -> Tuple[int, int]:
        """Get token IDs for 'Yes' and 'No'."""
        yes_ids = self.processor.tokenizer.encode("Yes", add_special_tokens=False)
        no_ids = self.processor.tokenizer.encode("No", add_special_tokens=False)
        return yes_ids[0] if yes_ids else 3763, no_ids[0] if no_ids else 1307

    def get_token_id(self, text: str) -> int:
        """Get token ID for a text string (e.g., ' right', ' left')."""
        ids = self.processor.tokenizer.encode(text, add_special_tokens=False)
        return ids[0] if ids else 0


def load_medgemma_explainer(
    model_name: str = "google/medgemma-4b-it",
    device: str = "cuda",
    dtype: torch.dtype = torch.bfloat16
) -> MedGemmaExplainer:
    """Load MedGemma model and create explainer.

    Loads with eager attention to enable attention output capture
    and gradient-based attribution.

    Args:
        model_name: Model identifier
        device: Device to use
        dtype: Data type

    Returns:
        MedGemmaExplainer instance
    """
    from transformers import AutoProcessor, AutoModelForImageTextToText

    print(f"Loading MedGemma: {model_name}")
    print(f"  Device: {device}, Dtype: {dtype}")

    processor = AutoProcessor.from_pretrained(model_name)

    # Use eager attention to enable attention output capture
    # This is required for DEX-AR and Grad-ECLIP attribution
    model = AutoModelForImageTextToText.from_pretrained(
        model_name,
        torch_dtype=dtype,
        device_map=device if device == "cuda" else None,
        attn_implementation="eager",  # Required for gradient-based attribution
    )

    if device == "cpu":
        model = model.to(device)

    model.eval()

    return MedGemmaExplainer(model, processor, device, dtype)
