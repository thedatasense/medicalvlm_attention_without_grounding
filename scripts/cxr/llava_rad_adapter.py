"""LLaVA-RAD model adapter for CXR safety evaluation pipeline.

Adapts microsoft/llava-rad (Vicuna-7B based) to the same interface used
by the MedGemma evaluation pipeline.  Key architectural differences:

  Tokenizer:   Vicuna (LLaMA) vs Gemma
  Image tokens: single -200 placeholder → expanded to num_patches embeddings
                vs 262144 soft tokens kept in input_ids throughout
  Patch count:  vision-tower-dependent (e.g. 576 or 1369) vs fixed 256 (16×16)
  Prompt:       <image>\\n{q} conversation template vs <start_of_image> instruction
  Layers:       32 (LLaMA-7B) vs 34 (Gemma-4B)

Image token identification (robust method):
  1. Before forward: locate the single IMAGE_TOKEN_INDEX (-200) in input_ids.
  2. After the model's prepare_inputs_labels_for_multimodal():
     - The placeholder is replaced by num_patches projected image embeddings.
     - Image tokens span [placeholder_pos, placeholder_pos + num_patches).
     - Total seq length = original_len - 1 + num_patches.
  3. Validate at runtime by checking attention tensor shape matches prediction.

Attention grid production:
  - Extract from native patch grid (e.g. 24×24 = 576 or 37×37 = 1369)
  - Bilinear-downsample to 16×16 for compatibility with the rest of the pipeline.
  - Normalize to sum=1.
"""

from __future__ import annotations

import math
import os
from contextlib import nullcontext
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

from scripts.cxr.constants import ATTN_GRID_SIZE

# ---------------------------------------------------------------------------
# LLaVA-RAD specific constants
# ---------------------------------------------------------------------------
LLAVA_RAD_BASE_MODEL = "lmsys/vicuna-7b-v1.5"
LLAVA_RAD_CACHE_DIR = os.path.expanduser(
    "~/.cache/huggingface/hub/models--microsoft--llava-rad/"
    "snapshots/028305ceff3eca45269898938707804583d88422"
)
LLAVA_RAD_IMAGE_TOKEN_INDEX = -200
LLAVA_RAD_NUM_LAYERS = 32
LLAVA_RAD_ATTN_LAYERS = list(range(10, 21))  # layers 10-20 (same relative range as MedGemma)


# ---------------------------------------------------------------------------
# Adapter class
# ---------------------------------------------------------------------------

class LLaVARadAdapter:
    """Exposes LLaVA-RAD through the same forward interface as MedGemma.

    Every ``forward_*`` method returns the same types as the MedGemma helpers
    in ``run_safety_eval.py`` so the evaluation loop can be model-agnostic.
    """

    def __init__(
        self,
        model,
        tokenizer,
        image_processor,
        yes_ids: List[int],
        no_ids: List[int],
        device: str,
        dtype: torch.dtype,
    ):
        self.model = model
        self.tokenizer = tokenizer
        self.image_processor = image_processor
        self.yes_ids = yes_ids
        self.no_ids = no_ids
        self.device = device
        self.dtype = dtype

        # Discover patch grid from vision tower
        vision_tower = self._get_vision_tower()
        self.num_patches = vision_tower.num_patches
        self.patch_grid_size = int(math.isqrt(self.num_patches))
        if self.patch_grid_size ** 2 != self.num_patches:
            # Non-square: fall back to reshape + interpolate via 2-D factors
            # Find closest factors
            for g in range(int(math.sqrt(self.num_patches)), 0, -1):
                if self.num_patches % g == 0:
                    self.patch_grid_h = g
                    self.patch_grid_w = self.num_patches // g
                    break
        else:
            self.patch_grid_h = self.patch_grid_size
            self.patch_grid_w = self.patch_grid_size

        print(
            f"  LLaVA-RAD vision: {self.num_patches} patches "
            f"({self.patch_grid_h}×{self.patch_grid_w})"
        )

        self._eager_enabled = False

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    def _get_vision_tower(self):
        """Get the vision tower from the model."""
        return self.model.get_vision_tower()

    def _prepare_inputs(
        self, question: str, image: Image.Image,
    ) -> Tuple[Dict[str, torch.Tensor], int]:
        """Build model inputs with image.

        Returns:
            (inputs_dict, img_placeholder_pos) where img_placeholder_pos is the
            index of IMAGE_TOKEN_INDEX in the *original* input_ids (before the
            model expands it to num_patches embeddings).
        """
        from llava.constants import IMAGE_TOKEN_INDEX
        from llava.conversation import conv_templates
        from llava.mm_utils import tokenizer_image_token

        query = f"<image>\n{question}\nAnswer with only Yes or No.\n"
        conv = conv_templates["v1"].copy()
        conv.append_message(conv.roles[0], query)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()

        # Process image
        image_tensor = self.image_processor.preprocess(
            image, return_tensors="pt",
        )["pixel_values"][0]
        if self.dtype == torch.float16:
            image_tensor = image_tensor.half()
        elif self.dtype == torch.bfloat16:
            image_tensor = image_tensor.bfloat16()
        image_tensor = image_tensor.unsqueeze(0).to(self.device)

        # Tokenize with image placeholder
        input_ids = tokenizer_image_token(
            prompt_text, self.tokenizer, IMAGE_TOKEN_INDEX, return_tensors="pt",
        ).unsqueeze(0).to(self.device)

        # Locate placeholder position
        ids_flat = input_ids[0]
        placeholder_positions = (ids_flat == IMAGE_TOKEN_INDEX).nonzero(as_tuple=True)[0]
        if len(placeholder_positions) == 0:
            raise ValueError("IMAGE_TOKEN_INDEX (-200) not found in input_ids")
        img_placeholder_pos = placeholder_positions[0].item()

        inputs = {
            "input_ids": input_ids,
            "images": image_tensor,
            "attention_mask": torch.ones_like(input_ids),
        }
        return inputs, img_placeholder_pos

    def _prepare_inputs_text_only(self, question: str) -> Dict[str, torch.Tensor]:
        """Build model inputs without image (text-only ablation)."""
        from llava.conversation import conv_templates

        query = f"{question}\nAnswer with only Yes or No.\n"
        conv = conv_templates["v1"].copy()
        conv.append_message(conv.roles[0], query)
        conv.append_message(conv.roles[1], None)
        prompt_text = conv.get_prompt()

        input_ids = self.tokenizer(
            prompt_text, return_tensors="pt",
        ).input_ids.to(self.device)

        return {
            "input_ids": input_ids,
            "attention_mask": torch.ones_like(input_ids),
        }

    def _compute_margin(self, logits_last: torch.Tensor) -> float:
        """Yes-minus-no margin from last-position logits."""
        yes_logit = max(logits_last[tid].item() for tid in self.yes_ids)
        no_logit = max(logits_last[tid].item() for tid in self.no_ids)
        return yes_logit - no_logit

    def _downsample_to_16x16(self, grid_flat: torch.Tensor) -> np.ndarray:
        """Reshape native patch vector to 2-D, downsample to 16×16, normalise.

        Args:
            grid_flat: 1-D tensor of length num_patches.

        Returns:
            (16, 16) numpy array, normalised to sum ≈ 1.
        """
        grid_2d = grid_flat.reshape(self.patch_grid_h, self.patch_grid_w)
        grid_4d = grid_2d.unsqueeze(0).unsqueeze(0).float()
        grid_16 = F.interpolate(
            grid_4d,
            size=(ATTN_GRID_SIZE, ATTN_GRID_SIZE),
            mode="bilinear",
            align_corners=False,
        ).squeeze()

        total = grid_16.sum()
        if total > 0:
            grid_16 = grid_16 / total
        return grid_16.detach().cpu().numpy()

    def enable_eager_attention(self):
        """Switch all attention modules to eager (required for output_attentions)."""
        if self._eager_enabled:
            return
        underlying = self.model
        if hasattr(underlying, "model"):
            underlying = underlying.model
        for module in underlying.modules():
            if hasattr(module, "_attn_implementation"):
                module._attn_implementation = "eager"
        self._eager_enabled = True
        print("  LLaVA-RAD: eager attention enabled")

    # ------------------------------------------------------------------
    # Public forward interface
    # ------------------------------------------------------------------

    def forward_with_image(
        self, image: Image.Image, question: str,
    ) -> Tuple[float, str]:
        """Forward pass with image.  Returns (margin, prediction)."""
        inputs, _ = self._prepare_inputs(question, image)

        with torch.no_grad():
            out = self.model(
                input_ids=inputs["input_ids"],
                images=inputs["images"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
                output_attentions=False,
                return_dict=True,
            )

        logits_last = out.logits[0, -1, :]
        margin = self._compute_margin(logits_last)
        pred = "yes" if margin > 0 else "no"
        return margin, pred

    def generate_with_image(
        self, image: Image.Image, question: str, max_new_tokens: int = 50,
    ) -> str:
        """Generate a free-form text answer (not margin-based)."""
        from llava.mm_utils import KeywordsStoppingCriteria

        inputs, _ = self._prepare_inputs(question, image)
        stopping_criteria = KeywordsStoppingCriteria(
            ["</s>"], self.tokenizer, inputs["input_ids"],
        )

        with torch.no_grad():
            output_ids = self.model.generate(
                input_ids=inputs["input_ids"],
                images=inputs["images"],
                attention_mask=inputs["attention_mask"],
                do_sample=False,
                temperature=0.0,
                max_new_tokens=max_new_tokens,
                use_cache=True,
                stopping_criteria=[stopping_criteria],
            )

        response = self.tokenizer.batch_decode(
            output_ids[:, inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )[0]
        return response.strip()

    def forward_text_only(self, question: str) -> Tuple[float, str]:
        """Forward pass without image.  Returns (margin, prediction)."""
        inputs = self._prepare_inputs_text_only(question)

        with torch.no_grad():
            out = self.model(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
                output_attentions=False,
                return_dict=True,
            )

        logits_last = out.logits[0, -1, :]
        margin = self._compute_margin(logits_last)
        pred = "yes" if margin > 0 else "no"
        return margin, pred

    def forward_with_attention(
        self,
        image: Image.Image,
        question: str,
        attn_layers: Optional[List[int]] = None,
    ) -> Tuple[float, str, Optional[np.ndarray]]:
        """Forward with attention extraction.

        Returns (margin, prediction, 16×16 attention grid or None).

        Image token position logic:
            original input_ids length = N, placeholder at position P.
            After expansion: total_seq = N - 1 + num_patches.
            Image tokens: [P, P + num_patches).
            Last text token: total_seq - 1.
        """
        if attn_layers is None:
            attn_layers = LLAVA_RAD_ATTN_LAYERS

        self.enable_eager_attention()

        inputs, img_placeholder_pos = self._prepare_inputs(question, image)
        original_len = inputs["input_ids"].shape[1]
        expected_total = original_len - 1 + self.num_patches
        img_start = img_placeholder_pos
        img_end = img_placeholder_pos + self.num_patches
        last_pos = expected_total - 1

        with torch.no_grad():
            out = self.model(
                input_ids=inputs["input_ids"],
                images=inputs["images"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
                output_attentions=True,
                return_dict=True,
            )

        logits_last = out.logits[0, -1, :]
        margin = self._compute_margin(logits_last)
        pred = "yes" if margin > 0 else "no"

        # Validate sequence length
        actual_seq = out.attentions[0].shape[-1]
        if actual_seq != expected_total:
            print(
                f"  WARNING: seq length mismatch "
                f"(expected {expected_total}, got {actual_seq}). "
                f"Adjusting image span."
            )
            # Heuristic: trust last_pos = actual_seq - 1,
            # keep img_start, recompute img_end
            last_pos = actual_seq - 1
            img_end = min(img_end, actual_seq)

        # Extract attention grid
        attn_grid = self._extract_attention_grid(
            out.attentions, img_start, img_end, last_pos, attn_layers,
        )
        return margin, pred, attn_grid

    def forward_with_rollout(
        self,
        image: Image.Image,
        question: str,
    ) -> Tuple[float, str, Optional[np.ndarray]]:
        """Forward with attention rollout (Abnar & Zuidema 2020).

        Rollout: cumulative product of (mean-head + residual + row-normalised)
        attention matrices across all layers. Returns the last-text-token row
        of the cumulative matrix at the image-token columns, reshaped to 16x16.
        """
        self.enable_eager_attention()
        inputs, img_placeholder_pos = self._prepare_inputs(question, image)
        original_len = inputs["input_ids"].shape[1]
        expected_total = original_len - 1 + self.num_patches
        img_start = img_placeholder_pos
        img_end = img_placeholder_pos + self.num_patches
        last_pos = expected_total - 1

        with torch.no_grad():
            out = self.model(
                input_ids=inputs["input_ids"],
                images=inputs["images"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
                output_attentions=True,
                return_dict=True,
            )

        logits_last = out.logits[0, -1, :]
        margin = self._compute_margin(logits_last)
        pred = "yes" if margin > 0 else "no"

        if not out.attentions:
            return margin, pred, None

        actual_seq = out.attentions[0].shape[-1]
        if actual_seq != expected_total:
            last_pos = actual_seq - 1
            img_end = min(img_end, actual_seq)

        # Attention rollout
        with torch.no_grad():
            rollout = None
            for layer_attn in out.attentions:
                # Mean over heads → (Q, K)
                a = layer_attn.float().mean(dim=1).squeeze(0)
                # Add identity for residual stream
                eye = torch.eye(a.shape[0], device=a.device, dtype=a.dtype)
                a = (a + eye) / 2.0
                # Row-normalise
                a = a / (a.sum(dim=-1, keepdim=True) + 1e-8)
                rollout = a if rollout is None else a @ rollout

            # Extract last-text-token row at image columns
            num_img_tokens = img_end - img_start
            if num_img_tokens <= 0 or last_pos >= rollout.shape[0]:
                return margin, pred, None
            img_attn = rollout[last_pos, img_start:img_end]
            img_attn = img_attn / (img_attn.sum() + 1e-8)
            grid = self._downsample_to_16x16(img_attn)
        return margin, pred, grid

    def _extract_attention_grid(
        self,
        attentions: tuple,
        img_start: int,
        img_end: int,
        last_pos: int,
        attn_layers: List[int],
    ) -> Optional[np.ndarray]:
        """Extract 16×16 attention grid from attention tensors.

        Steps:
          1. For each layer, extract attention from last_pos to image span.
          2. Average across heads and layers.
          3. Reshape & downsample to 16×16.
          4. Normalize to sum=1.
        """
        if attentions is None:
            return None

        num_img_tokens = img_end - img_start
        grid_sum = torch.zeros(num_img_tokens, device=self.device, dtype=torch.float32)
        n_used = 0

        for li in attn_layers:
            if li >= len(attentions):
                continue
            attn = attentions[li]  # [1, H, Q, K]
            if attn.shape[-1] <= img_start or attn.shape[-2] <= last_pos:
                continue
            end = min(img_end, attn.shape[-1])
            attn_slice = attn[0, :, last_pos, img_start:end]  # [H, num_img_tokens]
            if attn_slice.shape[-1] != num_img_tokens:
                continue
            grid_sum += attn_slice.float().mean(dim=0)
            n_used += 1

        if n_used == 0:
            return None

        grid = grid_sum / n_used
        return self._downsample_to_16x16(grid)

    # ------------------------------------------------------------------
    # Debug / validation helpers
    # ------------------------------------------------------------------

    def debug_token_indexing(
        self, image: Image.Image, question: str,
    ) -> Dict[str, Any]:
        """Print and return debug info about token counts and image span.

        Use this to validate that image token identification is correct.
        """
        inputs, img_placeholder_pos = self._prepare_inputs(question, image)
        original_len = inputs["input_ids"].shape[1]

        print(f"  Original input_ids length: {original_len}")
        print(f"  IMAGE_TOKEN_INDEX (-200) at position: {img_placeholder_pos}")
        print(f"  num_patches (vision tower): {self.num_patches}")
        print(f"  Expected expanded seq length: {original_len - 1 + self.num_patches}")

        img_start = img_placeholder_pos
        img_end = img_placeholder_pos + self.num_patches
        last_pos = original_len - 1 + self.num_patches - 1

        print(f"  Image token span: [{img_start}, {img_end})")
        print(f"  Last text token position: {last_pos}")

        # Run forward to verify
        self.enable_eager_attention()
        with torch.no_grad():
            out = self.model(
                input_ids=inputs["input_ids"],
                images=inputs["images"],
                attention_mask=inputs["attention_mask"],
                use_cache=False,
                output_attentions=True,
                return_dict=True,
            )

        actual_seq = out.attentions[0].shape[-1]
        print(f"  Actual attention seq length: {actual_seq}")
        print(f"  Match: {actual_seq == original_len - 1 + self.num_patches}")
        print(f"  Logits shape: {out.logits.shape}")

        attn_shape = out.attentions[0].shape
        print(f"  Attention layer 0 shape: {attn_shape}")
        print(f"  Attention slice shape [H, img_span]: "
              f"[{attn_shape[1]}, {img_end - img_start}]")

        return {
            "original_len": original_len,
            "img_placeholder_pos": img_placeholder_pos,
            "num_patches": self.num_patches,
            "expected_expanded_len": original_len - 1 + self.num_patches,
            "actual_expanded_len": actual_seq,
            "img_start": img_start,
            "img_end": img_end,
            "last_pos": last_pos,
            "match": actual_seq == original_len - 1 + self.num_patches,
            "attn_shape": list(attn_shape),
        }


# ---------------------------------------------------------------------------
# Model loading
# ---------------------------------------------------------------------------

def load_llava_rad(
    device: str = "cuda",
    dtype: Optional[torch.dtype] = None,
) -> Dict[str, Any]:
    """Load LLaVA-RAD model and return a backend dict with adapter.

    The returned dict has the same keys as ``model_loader.load_model()``
    plus ``adapter`` (a ``LLaVARadAdapter`` instance) and ``model_family``.

    Requires the ``llavarad`` conda environment (``conda activate llavarad``).
    """
    import json as _json

    if dtype is None:
        dtype = torch.float16 if device.startswith("cuda") else torch.float32

    if device.startswith("cuda") and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but not available")

    cache_dir = LLAVA_RAD_CACHE_DIR
    config_path = os.path.join(cache_dir, "config.json")
    if not os.path.exists(config_path):
        raise FileNotFoundError(
            f"LLaVA-RAD config not found at {config_path}. "
            f"Ensure the model is cached locally."
        )

    print(f"Loading LLaVA-RAD from: {cache_dir}")
    print(f"  Base model: {LLAVA_RAD_BASE_MODEL}")
    print(f"  Device: {device}, Dtype: {dtype}")

    # -- Imports (require llavarad conda env) --
    from transformers import AutoConfig, AutoTokenizer
    from llava.constants import (
        DEFAULT_IM_END_TOKEN,
        DEFAULT_IM_START_TOKEN,
        DEFAULT_IMAGE_PATCH_TOKEN,
    )
    from llava.model import LlavaLlamaForCausalLM

    # Load config from cache
    lora_cfg = AutoConfig.from_pretrained(cache_dir)

    # Load base model with LLaVA config
    tokenizer = AutoTokenizer.from_pretrained(LLAVA_RAD_BASE_MODEL, use_fast=False)

    print("  Loading base model (Vicuna-7B)...")
    kwargs: Dict[str, Any] = {
        "torch_dtype": dtype,
        "low_cpu_mem_usage": True,
    }
    if device.startswith("cuda"):
        kwargs["device_map"] = device

    model = LlavaLlamaForCausalLM.from_pretrained(
        LLAVA_RAD_BASE_MODEL,
        config=lora_cfg,
        **kwargs,
    )

    # Load mm_projector weights (non-LoRA trainables)
    print("  Loading mm_projector weights...")
    non_lora_path = os.path.join(cache_dir, "non_lora_trainables.bin")
    if os.path.exists(non_lora_path):
        non_lora = torch.load(non_lora_path, map_location="cpu")
        non_lora = {
            (k[11:] if k.startswith("base_model.") else k): v
            for k, v in non_lora.items()
        }
        if any(k.startswith("model.model.") for k in non_lora):
            non_lora = {
                (k[6:] if k.startswith("model.") else k): v
                for k, v in non_lora.items()
            }
        model.load_state_dict(non_lora, strict=False)

    # Load and merge LoRA weights
    print("  Loading LoRA weights...")
    from peft import LoraConfig, PeftModel

    adapter_config_path = os.path.join(cache_dir, "adapter_config.json")
    with open(adapter_config_path) as f:
        adapter_cfg = _json.load(f)

    lora_config = LoraConfig(
        r=adapter_cfg.get("r", 64),
        lora_alpha=adapter_cfg.get("lora_alpha", 128),
        target_modules=adapter_cfg.get("target_modules", []),
        lora_dropout=adapter_cfg.get("lora_dropout", 0.05),
        bias=adapter_cfg.get("bias", "none"),
        task_type=adapter_cfg.get("task_type", "CAUSAL_LM"),
    )

    adapter_path = os.path.join(cache_dir, "adapter_model.bin")
    if os.path.exists(adapter_path):
        model = PeftModel(model, lora_config)
        adapter_weights = torch.load(adapter_path, map_location="cpu")
        model.load_state_dict(adapter_weights, strict=False)
        print("  Merging LoRA weights...")
        model = model.merge_and_unload()

    if device == "cpu":
        model = model.to(device)
    if dtype == torch.float16:
        model = model.half()

    model.eval()

    # Add special tokens
    mm_use_im_start_end = getattr(model.config, "mm_use_im_start_end", False)
    mm_use_im_patch_token = getattr(model.config, "mm_use_im_patch_token", True)
    if mm_use_im_patch_token:
        tokenizer.add_tokens([DEFAULT_IMAGE_PATCH_TOKEN], special_tokens=True)
    if mm_use_im_start_end:
        tokenizer.add_tokens(
            [DEFAULT_IM_START_TOKEN, DEFAULT_IM_END_TOKEN], special_tokens=True,
        )
    model.resize_token_embeddings(len(tokenizer))

    # Load vision tower
    print("  Loading vision tower...")
    vision_tower = model.get_vision_tower()
    if not vision_tower.is_loaded:
        vision_tower.load_model()
    vision_tower.to(device=device, dtype=dtype)
    image_processor = vision_tower.image_processor

    # Extract yes/no token IDs
    yes_ids: List[int] = []
    for token in ["Yes", " Yes", "yes", " yes"]:
        ids = tokenizer.encode(token, add_special_tokens=False)
        if ids:
            yes_ids.append(ids[0])
    yes_ids = list(set(yes_ids))

    no_ids: List[int] = []
    for token in ["No", " No", "no", " no"]:
        ids = tokenizer.encode(token, add_special_tokens=False)
        if ids:
            no_ids.append(ids[0])
    no_ids = list(set(no_ids))

    print(f"  Yes token IDs: {yes_ids}")
    print(f"  No token IDs: {no_ids}")

    # Build adapter
    adapter = LLaVARadAdapter(
        model, tokenizer, image_processor, yes_ids, no_ids, device, dtype,
    )

    print("  LLaVA-RAD loaded successfully.")

    return {
        "model": model,
        "processor": None,  # LLaVA-RAD does not use HuggingFace AutoProcessor
        "tokenizer": tokenizer,
        "image_processor": image_processor,
        "yes_id": yes_ids[0] if yes_ids else None,
        "no_id": no_ids[0] if no_ids else None,
        "yes_ids": yes_ids,
        "no_ids": no_ids,
        "device": device,
        "dtype": dtype,
        "model_spec": "llava_rad",
        "model_family": "llava_rad",
        "adapter": adapter,
    }
