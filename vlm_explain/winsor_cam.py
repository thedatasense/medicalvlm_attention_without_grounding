"""Winsor-CAM adapted for Vision-Language Models.

Implements the Winsor-CAM algorithm (Wall et al., IEEE TPAMI 2026) adapted
for MedGemma's SigLIP vision encoder.  Instead of CNN convolutional layers,
we treat each ViT encoder layer as producing a spatial feature map by
reshaping the patch tokens to a 2-D grid.

Algorithm (6 steps from the paper, adapted for ViT):
  1. Grad-CAM per vision encoder layer
  2. Spatial alignment (all layers share the same grid, so this is identity)
  3. Per-layer importance score aggregation (mean or max)
  4. Winsorization of importance scores at percentile p
  5. Min-max normalisation to [L, H]
  6. Weighted linear combination of per-layer heatmaps

Reference:
  Wall, C., Wang, L., Rizk, R., & Santosh, K. C. (2026).
  Winsor-CAM: Human-Tunable Visual Explanations from Deep Networks
  via Layer-Wise Winsorization. IEEE TPAMI.
  DOI: 10.1109/TPAMI.2026.3668075
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


# ---------------------------------------------------------------------------
# Result container
# ---------------------------------------------------------------------------

@dataclass
class WinsorCAMResult:
    """Output from Winsor-CAM computation."""
    heatmap: np.ndarray                         # (grid_h, grid_w), normalised [0, 1]
    heatmap_upsampled: Optional[np.ndarray]     # (H, W), bilinear upsampled
    per_layer_importance: np.ndarray             # (n_layers,), raw Gamma^c
    per_layer_importance_winsorised: np.ndarray  # (n_layers,), after steps 4-5
    per_layer_heatmaps: Optional[np.ndarray]    # (n_layers, grid_h, grid_w) if requested
    metadata: Dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Core algorithm
# ---------------------------------------------------------------------------

def winsor_cam(
    model,
    inputs: Dict[str, torch.Tensor],
    target_token_id: int,
    percentile: float = 80.0,
    agg: str = "mean",
    L: float = 0.1,
    H: float = 1.0,
    upsample_size: Optional[Tuple[int, int]] = (224, 224),
    return_per_layer: bool = False,
    vision_layers: Optional[List[int]] = None,
) -> WinsorCAMResult:
    """Compute Winsor-CAM saliency map for a VLM with SigLIP vision encoder.

    Args:
        model: HuggingFace MedGemma model (base or PEFT-wrapped).
        inputs: Dict of input tensors (input_ids, attention_mask, pixel_values).
        target_token_id: Token ID to explain (e.g., yes/no token).
        percentile: Winsorization percentile p (0-100). Lower p emphasises
            early-layer features; higher p retains deeper-layer abstractions.
        agg: Importance aggregation method, "mean" or "max" (Eqs. 5-6).
        L: Lower bound for normalised importance (default 0.1).
        H: Upper bound for normalised importance (default 1.0).
        upsample_size: Target (H, W) for upsampled heatmap, or None to skip.
        return_per_layer: If True, include per-layer Grad-CAM maps in result.
        vision_layers: Specific vision encoder layers to use (0-indexed).
            None = all layers.

    Returns:
        WinsorCAMResult with heatmap and diagnostics.
    """
    underlying = _unwrap_model(model)
    vision_model = _get_vision_model(underlying)
    encoder_layers = vision_model.encoder.layers
    n_layers = len(encoder_layers)

    if vision_layers is None:
        vision_layers = list(range(n_layers))
    else:
        # Resolve negative indices (Python-list semantics), then filter
        resolved = [(l + n_layers) if l < 0 else l for l in vision_layers]
        vision_layers = [l for l in resolved if 0 <= l < n_layers]

    # --- Step 1: Grad-CAM per vision encoder layer ---
    # Register hooks to capture activations
    activations: Dict[int, torch.Tensor] = {}
    hooks = []

    for layer_idx in vision_layers:
        def make_hook(idx):
            def hook_fn(module, inp, out):
                # SigLIP encoder layer output: (hidden_states, ...)
                h = out[0] if isinstance(out, tuple) else out
                activations[idx] = h  # [batch, n_patches, d_model]
            return hook_fn
        h = encoder_layers[layer_idx].register_forward_hook(make_hook(layer_idx))
        hooks.append(h)

    # Prepare inputs (exclude private keys)
    model_inputs = {
        k: v for k, v in inputs.items()
        if not k.startswith("_") and isinstance(v, torch.Tensor)
    }

    # Enable gradients on vision encoder parameters temporarily
    vision_params = list(vision_model.parameters())
    orig_requires_grad = [p.requires_grad for p in vision_params]
    for p in vision_params:
        p.requires_grad_(True)

    try:
        model.eval()
        with torch.enable_grad():
            out = model(
                **model_inputs,
                output_attentions=False,
                use_cache=False,
                return_dict=True,
            )

            # Target logit
            target_logit = out.logits[0, -1, target_token_id]

            # Backward to get gradients at each hooked layer
            # Retain graph so all layer grads are computed
            for idx in vision_layers:
                if idx in activations:
                    activations[idx].retain_grad()

            target_logit.backward(retain_graph=False)

        # Determine spatial grid dimensions from pixel_values
        grid_h, grid_w = _infer_patch_grid(inputs.get("pixel_values"))

        # Compute per-layer Grad-CAM maps and importance scores
        n_used = len(vision_layers)
        layer_gradcams = []  # List of (grid_h, grid_w) tensors
        raw_importance = []  # Scalar per layer

        device = target_logit.device
        for layer_idx in vision_layers:
            act = activations.get(layer_idx)
            if act is None or act.grad is None:
                # Layer didn't receive gradient — skip
                layer_gradcams.append(torch.zeros(grid_h, grid_w, device=device))
                raw_importance.append(0.0)
                continue

            # act: [1, n_patches, d_model], act.grad: same shape
            a = act[0].detach()          # [n_patches, d_model]
            g = act.grad[0].detach()     # [n_patches, d_model]

            # Eq. 2: filter weights via global average pooling of gradients
            # alpha_k = (1/Z) * sum_{u,v} G_{k}(u,v)
            alpha = g.mean(dim=0)  # [d_model]

            # Eq. 3: per-layer Grad-CAM = ReLU(sum_k alpha_k * A_k(u,v))
            # Reshape activations to spatial grid
            a_spatial = a[:grid_h * grid_w].reshape(grid_h, grid_w, -1)  # [H, W, d]
            cam = F.relu((a_spatial * alpha).sum(dim=-1))  # [H, W]
            layer_gradcams.append(cam)

            # Eq. 5/6: per-layer importance score
            if agg == "mean":
                gamma = F.relu(alpha.mean()).item()
            elif agg == "max":
                gamma = F.relu(alpha.max()).item()
            else:
                raise ValueError(f"agg must be 'mean' or 'max', got {agg!r}")
            raw_importance.append(gamma)

    finally:
        # Clean up hooks
        for h in hooks:
            h.remove()
        model.zero_grad(set_to_none=True)
        # Restore requires_grad
        for p, rg in zip(vision_params, orig_requires_grad):
            p.requires_grad_(rg)

    raw_importance = np.array(raw_importance, dtype=np.float64)

    # --- Step 4: Winsorization ---
    # Get positive importance scores
    positive_mask = raw_importance > 0
    gamma_positive = raw_importance[positive_mask]

    if len(gamma_positive) == 0:
        # All layers have zero importance — return zero heatmap
        zero_hm = np.zeros((grid_h, grid_w), dtype=np.float32)
        return WinsorCAMResult(
            heatmap=zero_hm,
            heatmap_upsampled=_upsample(zero_hm, upsample_size),
            per_layer_importance=raw_importance.astype(np.float32),
            per_layer_importance_winsorised=np.zeros_like(raw_importance, dtype=np.float32),
            per_layer_heatmaps=None,
            metadata={"percentile": percentile, "agg": agg, "n_layers": n_used,
                       "all_zero": True},
        )

    # Eq. 7: upper Winsorization threshold
    T = np.percentile(gamma_positive, percentile)

    # Eq. 8: clip positive scores
    gamma_win = np.where(
        raw_importance > 0,
        np.minimum(raw_importance, T),
        0.0,
    )

    # --- Step 5: Min-max normalisation to [L, H] ---
    gamma_win_pos = gamma_win[gamma_win > 0]
    eps = 1e-6
    if len(gamma_win_pos) > 0:
        x_min = gamma_win_pos.min()
        x_max = gamma_win_pos.max()
    else:
        x_min, x_max = 0.0, 1.0

    # Eq. 9
    gamma_norm = np.where(
        gamma_win > 0,
        L + (gamma_win - x_min) / (max(x_max - x_min, eps)) * (H - L),
        0.0,
    )

    # --- Step 6: Final heatmap = weighted sum of per-layer Grad-CAMs ---
    # Stack layer Grad-CAMs
    layer_cams_np = np.stack(
        [cam.float().cpu().numpy() for cam in layer_gradcams], axis=0
    )  # [n_layers, grid_h, grid_w]

    # Eq. 10: W_WinsorCAM(u,v) = sum_i gamma_norm_i * W_i(u,v)
    weights = gamma_norm[:, None, None]  # [n_layers, 1, 1]
    heatmap = (weights * layer_cams_np).sum(axis=0)  # [grid_h, grid_w]

    # Normalise to [0, 1] for visualisation
    hm_min, hm_max = heatmap.min(), heatmap.max()
    if hm_max > hm_min:
        heatmap = (heatmap - hm_min) / (hm_max - hm_min)
    heatmap = heatmap.astype(np.float32)

    return WinsorCAMResult(
        heatmap=heatmap,
        heatmap_upsampled=_upsample(heatmap, upsample_size),
        per_layer_importance=raw_importance.astype(np.float32),
        per_layer_importance_winsorised=gamma_norm.astype(np.float32),
        per_layer_heatmaps=layer_cams_np.astype(np.float32) if return_per_layer else None,
        metadata={
            "percentile": percentile,
            "agg": agg,
            "L": L,
            "H": H,
            "n_layers": n_used,
            "vision_layers": vision_layers,
            "winsor_threshold_T": float(T),
            "target_token_id": target_token_id,
            "grid_size": (grid_h, grid_w),
        },
    )


# ---------------------------------------------------------------------------
# Integration with saliency.py dispatcher
# ---------------------------------------------------------------------------

def winsor_cam_saliency(
    model,
    inputs: Dict[str, torch.Tensor],
    config: dict,
    device: torch.device,
):
    """Adapter for scripts/cxr/saliency.py dispatcher.

    Config keys:
        percentile (float): Winsorization percentile, default 80.
        agg (str): "mean" or "max", default "mean".
        target_token_id (int): Token to explain. If not set, uses
            margin (yes - no) via CANONICAL_YES_ID.
        flip_vertical (bool): Whether to flip the grid vertically.
    """
    from scripts.cxr.constants import CANONICAL_YES_ID

    percentile = config.get("percentile", 80.0)
    agg_method = config.get("agg", "mean")
    target_id = config.get("target_token_id", CANONICAL_YES_ID)
    flip_vertical = config.get("flip_vertical", False)
    vision_layers = config.get("vision_layers", None)

    result = winsor_cam(
        model=model,
        inputs=inputs,
        target_token_id=target_id,
        percentile=percentile,
        agg=agg_method,
        vision_layers=vision_layers,
    )

    grid = result.heatmap  # (grid_h, grid_w), normalised [0, 1]

    # Re-normalise to sum=1 for consistency with other saliency methods
    if grid.sum() > 0:
        grid = grid / grid.sum()

    if flip_vertical:
        grid = np.flipud(grid).copy()

    # Upsample to 224x224
    t = torch.from_numpy(grid).float().unsqueeze(0).unsqueeze(0)
    map_224 = F.interpolate(t, size=(224, 224), mode="bilinear", align_corners=False)
    map_224 = map_224.squeeze().numpy()

    # Return in the SaliencyResult format (import here to avoid circular)
    from scripts.cxr.saliency import SaliencyResult
    return SaliencyResult(
        grid_16x16=grid,
        map_224x224=map_224,
        metadata={
            "method": "winsor_cam",
            "percentile": percentile,
            "agg": agg_method,
            "n_layers": result.metadata.get("n_layers"),
            "winsor_threshold_T": result.metadata.get("winsor_threshold_T"),
            "all_zero": result.metadata.get("all_zero", False),
            "per_layer_importance": result.per_layer_importance.tolist(),
        },
    )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _unwrap_model(model):
    """Unwrap PEFT model to reach the raw HuggingFace model."""
    if hasattr(model, "base_model") and hasattr(model.base_model, "model"):
        return model.base_model.model
    return model


def _get_vision_model(model):
    """Extract the SigLIP vision model from MedGemma.

    MedGemma structure:
        model.vision_tower -> SiglipVisionModel
            .embeddings -> SiglipVisionEmbeddings
            .encoder -> SiglipEncoder
                .layers -> nn.ModuleList of SiglipEncoderLayer (27 layers)
            .post_layernorm
    """
    # MedGemma: model.vision_tower.vision_model.encoder.layers
    for attr in ("vision_tower", "vision_model"):
        vt = getattr(model, attr, None)
        if vt is None and hasattr(model, "model"):
            vt = getattr(model.model, attr, None)
        if vt is None:
            continue
        # vision_tower wraps vision_model internally
        if hasattr(vt, "vision_model"):
            return vt.vision_model
        # direct vision_model with encoder
        if hasattr(vt, "encoder"):
            return vt
    raise AttributeError(
        "Cannot find vision encoder in model hierarchy. "
        "Expected MedGemma (AutoModelForImageTextToText) with SigLIP vision encoder."
    )


def _infer_patch_grid(
    pixel_values: Optional[torch.Tensor],
    patch_size: int = 14,
) -> Tuple[int, int]:
    """Infer the SigLIP patch grid dimensions from pixel_values.

    Returns (grid_h, grid_w) — the raw patch grid BEFORE multi-modal projector
    pooling. For standard 896x896 input this is (64, 64).
    """
    if pixel_values is not None and pixel_values.ndim >= 3:
        if pixel_values.ndim == 4:
            _, _, pH, pW = pixel_values.shape
        else:
            pH, pW = 896, 896
        return pH // patch_size, pW // patch_size
    return 64, 64  # MedGemma default


def _upsample(
    heatmap: np.ndarray,
    target_size: Optional[Tuple[int, int]],
) -> Optional[np.ndarray]:
    """Bilinear upsample a 2-D heatmap."""
    if target_size is None:
        return None
    t = torch.from_numpy(heatmap).float().unsqueeze(0).unsqueeze(0)
    up = F.interpolate(t, size=target_size, mode="bilinear", align_corners=False)
    return up.squeeze().numpy()
