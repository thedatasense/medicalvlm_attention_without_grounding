"""Unified saliency map computation for CXR grounding evaluation.

Provides three methods via a single interface:
  - raw_attention_mean:  last-text-token → image-token attention (existing method)
  - attention_rollout:   rollout product with residual connections across layers
  - grad_token_attrib:   gradient × activation on projected vision token embeddings

All methods produce a 16×16 grid (normalised to sum=1) and a 224×224 upsampled map.

Usage:
    from scripts.cxr.saliency import get_saliency_map
    result = get_saliency_map(model, inputs, "attention_rollout")
    grid = result.grid_16x16   # (16, 16) numpy
    hmap = result.map_224x224  # (224, 224) numpy
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

from scripts.cxr.constants import (
    ATTN_GRID_SIZE,
    ATTN_LAYERS,
    CANONICAL_NO_ID,
    CANONICAL_YES_ID,
    IMAGE_SOFT_TOKEN_ID,
    IMAGE_TOKEN_COUNT,
)


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class SaliencyResult:
    """Unified output from any saliency method."""
    grid_16x16: np.ndarray           # (16, 16), normalised sum ≈ 1
    map_224x224: np.ndarray          # (224, 224), bilinear upsampled
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------

def _find_image_token_span(
    input_ids: torch.Tensor,
) -> Tuple[int, int, int]:
    """Locate image tokens and the last text token position.

    Returns:
        (img_start, img_end, last_text_pos)
    Raises ValueError when exactly IMAGE_TOKEN_COUNT image tokens are not found.
    """
    ids = input_ids[0] if input_ids.ndim > 1 else input_ids
    image_positions = (ids == IMAGE_SOFT_TOKEN_ID).nonzero(as_tuple=True)[0]
    if len(image_positions) != IMAGE_TOKEN_COUNT:
        raise ValueError(
            f"Expected {IMAGE_TOKEN_COUNT} image tokens, found {len(image_positions)}"
        )
    img_start = image_positions[0].item()
    img_end = image_positions[-1].item() + 1
    last_pos = ids.shape[0] - 1
    return img_start, img_end, last_pos


def _normalize_grid(grid: torch.Tensor, flip_vertical: bool = False) -> np.ndarray:
    """Normalise a flat-256 or 16×16 tensor to sum=1 and return (16,16) numpy.

    Args:
        grid: Raw attention/attribution scores (flat-256 or 16x16).
        flip_vertical: If True, apply np.flipud to correct for inverted
            vertical axis.  Default False because empirical CheXlocalize
            evaluation shows correct localisation without flip
            (grad_token_attrib pointing-game = 44 % vs 2 % random).
            The vlm_explain/ codebase applies flipud for SigLIP, but
            standard ViT raster order (top-left first) appears to hold
            for MedGemma's 256-token grid.
    """
    g = grid.float()
    if g.numel() == IMAGE_TOKEN_COUNT and g.ndim == 1:
        g = g.reshape(ATTN_GRID_SIZE, ATTN_GRID_SIZE)
    total = g.sum()
    if total > 0:
        g = g / total
    arr = g.detach().cpu().numpy()
    if flip_vertical:
        arr = np.flipud(arr).copy()
    return arr


def _upsample_to_224(grid_16x16: np.ndarray) -> np.ndarray:
    """Bilinear upsample (16,16) numpy → (224,224) numpy."""
    t = torch.from_numpy(grid_16x16).float().unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
    return up.squeeze().numpy()


def _get_underlying_model(model):
    """Unwrap a PEFT model to reach the raw HuggingFace model.

    Base model:  model is AutoModelForImageTextToText
    LoRA model:  model.base_model.model is AutoModelForImageTextToText
    """
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


# ---------------------------------------------------------------------------
# Method 1: raw_attention_mean  (refactored from inline code)
# ---------------------------------------------------------------------------

def _raw_attention_mean(
    model, inputs: Dict[str, torch.Tensor], config: dict, device: torch.device,
) -> Optional[SaliencyResult]:
    """Average attention from last text token to image tokens across heads/layers."""
    layer_list: List[int] = config.get("layers", ATTN_LAYERS)
    flip_vertical: bool = config.get("flip_vertical", False)

    with torch.no_grad():
        out = model(
            **inputs,
            output_attentions=True,
            use_cache=False,
            return_dict=True,
        )

    img_start, img_end, last_pos = _find_image_token_span(inputs["input_ids"])

    grid_sum = torch.zeros(IMAGE_TOKEN_COUNT, device=device, dtype=torch.float32)
    n_used = 0
    for li in layer_list:
        if li >= len(out.attentions):
            continue
        attn = out.attentions[li]                     # [1, H, Q, K]
        attn_to_img = attn[0, :, last_pos, img_start:img_end]  # [H, 256]
        grid_sum += attn_to_img.float().mean(dim=0)
        n_used += 1

    if n_used == 0:
        return None

    grid = grid_sum / n_used
    grid_16 = _normalize_grid(grid, flip_vertical=flip_vertical)
    map_224 = _upsample_to_224(grid_16)

    # Store logits in metadata so callers can extract margin without re-running
    logits_last = out.logits[0, -1, :].detach().cpu()
    return SaliencyResult(
        grid_16x16=grid_16,
        map_224x224=map_224,
        metadata={
            "method": "raw_attention_mean",
            "layers": layer_list,
            "n_layers": n_used,
            "logits_last": logits_last,
        },
    )


# ---------------------------------------------------------------------------
# Method 2: attention_rollout
# ---------------------------------------------------------------------------

def _attention_rollout(
    model, inputs: Dict[str, torch.Tensor], config: dict, device: torch.device,
) -> Optional[SaliencyResult]:
    """Attention rollout with residual connections.

    For each layer l in [start_layer, end_layer]:
        A_l = mean-over-heads attention matrix
        R_l = 0.5 * I + 0.5 * A_l   (residual)
        R_l = row-normalise(R_l)
    rollout = R_{end} @ R_{end-1} @ ... @ R_{start}

    Extract rollout[last_text_pos, img_start:img_end] → 16×16.
    """
    start_layer: int = config.get("start_layer", 0)
    end_layer: int = config.get("end_layer", 33)
    flip_vertical: bool = config.get("flip_vertical", False)

    with torch.no_grad():
        out = model(
            **inputs,
            output_attentions=True,
            use_cache=False,
            return_dict=True,
        )

    attentions = out.attentions
    num_layers = len(attentions)
    end_layer = min(end_layer, num_layers - 1)

    img_start, img_end, last_pos = _find_image_token_span(inputs["input_ids"])
    seq_len = attentions[0].shape[-1]  # key dim

    # Initialise rollout as identity
    rollout = torch.eye(seq_len, device=device, dtype=torch.float32)

    for li in range(start_layer, end_layer + 1):
        if li >= num_layers:
            break
        # Mean across heads → [seq, seq]
        A = attentions[li][0].float().mean(dim=0)
        # Residual connection
        I = torch.eye(seq_len, device=device, dtype=torch.float32)
        R = 0.5 * I + 0.5 * A
        # Row-normalise
        R = R / R.sum(dim=-1, keepdim=True).clamp(min=1e-12)
        # Accumulate (left-multiply so later layers are applied on top)
        rollout = R @ rollout

    scores = rollout[last_pos, img_start:img_end]  # [256]
    grid_16 = _normalize_grid(scores, flip_vertical=flip_vertical)
    map_224 = _upsample_to_224(grid_16)

    logits_last = out.logits[0, -1, :].detach().cpu()
    return SaliencyResult(
        grid_16x16=grid_16,
        map_224x224=map_224,
        metadata={
            "method": "attention_rollout",
            "start_layer": start_layer,
            "end_layer": min(end_layer, num_layers - 1),
            "seq_len": seq_len,
            "logits_last": logits_last,
        },
    )


# ---------------------------------------------------------------------------
# Method 3: grad_token_attrib
# ---------------------------------------------------------------------------

def _grad_token_attrib(
    model, inputs: Dict[str, torch.Tensor], config: dict, device: torch.device,
) -> Optional[SaliencyResult]:
    """Gradient × activation attribution on projected vision-token embeddings.

    m = logit_yes − logit_no
    Hook the multi_modal_projector output to capture the 256 vision-token
    embeddings.  Back-propagate m.  Token importance per token =
    Σ_hidden |grad ⊙ activation|.
    """
    flip_vertical: bool = config.get("flip_vertical", False)

    underlying = _get_underlying_model(model)
    if not hasattr(underlying, "multi_modal_projector"):
        raise RuntimeError(
            "Model has no multi_modal_projector attribute; "
            "grad_token_attrib requires a model with a vision projector."
        )

    projector = underlying.multi_modal_projector

    # -- Temporarily enable gradients on projector params (PEFT freezes them) --
    projector_params = list(projector.parameters())
    orig_requires_grad = [p.requires_grad for p in projector_params]
    for p in projector_params:
        p.requires_grad_(True)

    # -- Hook to capture projector output --
    captured: Dict[str, torch.Tensor] = {}

    def _proj_hook(module, inp, out):
        tensor = out[0] if isinstance(out, tuple) else out
        captured["proj_out"] = tensor

    handle = projector.register_forward_hook(_proj_hook)

    result: Optional[SaliencyResult] = None
    try:
        model.eval()

        with torch.enable_grad():
            out = model(
                **inputs,
                output_attentions=False,
                use_cache=False,
                return_dict=True,
            )

            if "proj_out" not in captured:
                return None

            proj_out = captured["proj_out"]   # [1, 256, hidden_dim]
            proj_out.retain_grad()

            logits_last = out.logits[0, -1, :]
            yes_logit = logits_last[CANONICAL_YES_ID]
            no_logit = logits_last[CANONICAL_NO_ID]
            margin = yes_logit - no_logit
            margin.backward(retain_graph=False)

        if proj_out.grad is None:
            return None

        # Token importance: Σ_hidden |grad ⊙ activation|
        grad = proj_out.grad[0].float()          # [256, hidden]
        act = proj_out[0].detach().float()        # [256, hidden]
        importance = (grad * act).abs().sum(dim=-1)  # [256]

        grad_norm = float(grad.norm().item())

        grid_16 = _normalize_grid(importance, flip_vertical=flip_vertical)
        map_224 = _upsample_to_224(grid_16)

        result = SaliencyResult(
            grid_16x16=grid_16,
            map_224x224=map_224,
            metadata={
                "method": "grad_token_attrib",
                "grad_norm": grad_norm,
                "margin": float(margin.item()),
                "logits_last": logits_last.detach().cpu(),
            },
        )
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
        # Restore original requires_grad state
        for p, rg in zip(projector_params, orig_requires_grad):
            p.requires_grad_(rg)

    return result


# ---------------------------------------------------------------------------
# Dispatcher
# ---------------------------------------------------------------------------

def _winsor_cam_wrapper(
    model, inputs: Dict[str, torch.Tensor], config: dict, device: torch.device,
) -> Optional[SaliencyResult]:
    """Winsor-CAM: multi-layer Grad-CAM with Winsorized importance weighting."""
    from vlm_explain.winsor_cam import winsor_cam_saliency
    return winsor_cam_saliency(model, inputs, config, device)


def _vanilla_gradcam_siglip_wrapper(
    model, inputs: Dict[str, torch.Tensor], config: dict, device: torch.device,
) -> Optional[SaliencyResult]:
    """Vanilla Grad-CAM on the SigLIP vision encoder's last layer.

    Single-layer reduction of Winsor-CAM: vision_layers=[last] and percentile=100
    (no Winsorisation, so importance weighting is identity). Provides the
    standard Grad-CAM comparison method.
    """
    from vlm_explain.winsor_cam import winsor_cam_saliency
    cfg = dict(config or {})
    cfg["vision_layers"] = cfg.get("vision_layers") or [-1]
    cfg["percentile"] = 100.0
    cfg["agg"] = "mean"
    # Resolve -1 to actual last layer if needed (winsor_cam handles negatives by filtering)
    return winsor_cam_saliency(model, inputs, cfg, device)


def _integrated_gradients(
    model, inputs: Dict[str, torch.Tensor], config: dict, device: torch.device,
) -> Optional[SaliencyResult]:
    """Integrated gradients on the projected vision-token embeddings.

    Standard IG (Sundararajan et al. 2017) over the 256 vision tokens with a
    zero baseline. We hook the multi_modal_projector output and, for each
    Riemann step alpha in {1/K, ..., 1}, replace it with alpha * proj_out so
    the LM sees a scaled set of vision embeddings, then accumulate the gradient
    of the Yes-minus-No margin w.r.t. the scaled embeddings. Token importance =
    Sum_hidden | (proj_out - baseline) * mean_alpha(grad) |.
    """
    steps: int = int(config.get("ig_steps", 24))
    flip_vertical: bool = config.get("flip_vertical", False)

    underlying = _get_underlying_model(model)
    if not hasattr(underlying, "multi_modal_projector"):
        raise RuntimeError(
            "Model has no multi_modal_projector attribute; "
            "integrated_gradients requires a model with a vision projector."
        )
    projector = underlying.multi_modal_projector

    projector_params = list(projector.parameters())
    orig_requires_grad = [p.requires_grad for p in projector_params]
    for p in projector_params:
        p.requires_grad_(True)

    state: Dict[str, Any] = {"alpha": 1.0}

    def _scale_hook(module, inp, out):
        tensor = out[0] if isinstance(out, tuple) else out
        scaled = state["alpha"] * tensor          # baseline = 0
        scaled.retain_grad()
        state["scaled"] = scaled
        state["real"] = tensor.detach()
        if isinstance(out, tuple):
            return (scaled,) + tuple(out[1:])
        return scaled

    handle = projector.register_forward_hook(_scale_hook)
    result: Optional[SaliencyResult] = None
    try:
        model.eval()
        grads_accum = None
        last_margin = None
        for k in range(1, steps + 1):
            state["alpha"] = float(k) / steps
            model.zero_grad(set_to_none=True)
            with torch.enable_grad():
                out = model(**inputs, output_attentions=False, use_cache=False, return_dict=True)
                logits_last = out.logits[0, -1, :]
                margin = logits_last[CANONICAL_YES_ID] - logits_last[CANONICAL_NO_ID]
                margin.backward(retain_graph=False)
            scaled = state.get("scaled")
            if scaled is None or scaled.grad is None:
                return None
            g = scaled.grad[0].float()            # [256, hidden]
            grads_accum = g if grads_accum is None else grads_accum + g
            last_margin = float(margin.item())
            logits_keep = logits_last.detach().cpu()

        avg_grad = grads_accum / steps            # mean gradient along the path
        real = state["real"][0].float()           # proj_out (baseline = 0)
        ig = (real * avg_grad)                    # [256, hidden]; (real - 0) * avg_grad
        importance = ig.abs().sum(dim=-1)         # [256]

        grid_16 = _normalize_grid(importance, flip_vertical=flip_vertical)
        map_224 = _upsample_to_224(grid_16)
        result = SaliencyResult(
            grid_16x16=grid_16,
            map_224x224=map_224,
            metadata={
                "method": "integrated_gradients",
                "ig_steps": steps,
                "margin": last_margin,
                "logits_last": logits_keep,
            },
        )
    finally:
        handle.remove()
        model.zero_grad(set_to_none=True)
        for p, rg in zip(projector_params, orig_requires_grad):
            p.requires_grad_(rg)

    return result


_METHODS = {
    "raw_attention_mean": _raw_attention_mean,
    "attention_rollout": _attention_rollout,
    "grad_token_attrib": _grad_token_attrib,
    "winsor_cam": _winsor_cam_wrapper,
    "vanilla_gradcam_siglip": _vanilla_gradcam_siglip_wrapper,
    "integrated_gradients": _integrated_gradients,
}


def get_saliency_map(
    model,
    inputs: Dict[str, torch.Tensor],
    method_name: str,
    method_config: Optional[Dict[str, Any]] = None,
    device: Optional[torch.device] = None,
) -> Optional[SaliencyResult]:
    """Compute a saliency map using the specified method.

    Args:
        model: HuggingFace model (base or PEFT-wrapped).
        inputs: Dict of input tensors (from processor, already on device).
        method_name: One of "raw_attention_mean", "attention_rollout",
                     "grad_token_attrib".
        method_config: Optional per-method config overrides.
        device: Torch device.  Inferred from model if not given.

    Returns:
        SaliencyResult with grid_16x16, map_224x224, and metadata.
        None if computation fails.
    """
    fn = _METHODS.get(method_name)
    if fn is None:
        raise ValueError(
            f"Unknown saliency method: {method_name!r}. "
            f"Available: {sorted(_METHODS)}"
        )
    if device is None:
        device = next(model.parameters()).device
    return fn(model, inputs, method_config or {}, device)
