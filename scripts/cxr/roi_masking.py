"""ROI-only and background-only image creation for spatial grounding ablations.

Bbox coordinates are normalized [0, 1] from the PadChest flip bank CSV.
Uses alpha-blending with Gaussian soft edges for clean masking.
"""

from typing import List, Tuple

import numpy as np
from PIL import Image, ImageFilter


def _build_bbox_mask(
    h: int, w: int, bbox_xyxy: List[List[float]]
) -> np.ndarray:
    """Build a binary mask where bbox region is 1, rest is 0.

    Args:
        h: Image height in pixels.
        w: Image width in pixels.
        bbox_xyxy: List of [x1, y1, x2, y2] in normalized [0, 1] coords.

    Returns:
        np.ndarray of shape [h, w] with float32 values in {0, 1}.
    """
    mask = np.zeros((h, w), dtype=np.float32)
    for box in bbox_xyxy:
        x1, y1, x2, y2 = box
        c1 = max(0, int(x1 * w))
        r1 = max(0, int(y1 * h))
        c2 = min(w, int(x2 * w) + 1)
        r2 = min(h, int(y2 * h) + 1)
        mask[r1:r2, c1:c2] = 1.0
    return mask


def _soften_mask(mask: np.ndarray, blur_radius: int = 5) -> np.ndarray:
    """Apply Gaussian blur to soften mask edges."""
    mask_uint8 = (mask * 255).astype(np.uint8)
    mask_pil = Image.fromarray(mask_uint8, mode="L")
    mask_pil = mask_pil.filter(ImageFilter.GaussianBlur(radius=blur_radius))
    return np.array(mask_pil).astype(np.float32) / 255.0


def _apply_alpha_blend(
    image: Image.Image,
    alpha: np.ndarray,
    fill_color: tuple = (0, 0, 0),
) -> Image.Image:
    """Alpha-blend image with a solid fill color.

    Formula: out = image * alpha + fill * (1 - alpha)

    Args:
        image: Original PIL image.
        alpha: Mask [H, W] in [0, 1] where 1 = keep original.
        fill_color: RGB tuple for masked-out regions.
    """
    img = np.array(image).astype(np.float32)
    fill = np.full_like(img, fill_color, dtype=np.float32)
    alpha3 = alpha[:, :, None]
    out = img * alpha3 + fill * (1.0 - alpha3)
    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def mask_roi_only(
    image: Image.Image,
    bbox_xyxy: List[List[float]],
    fill: str = "black",
    blur_radius: int = 5,
) -> Image.Image:
    """Keep only the bbox region, mask everything outside to fill color.

    Args:
        image: PIL RGB image.
        bbox_xyxy: Normalized [0,1] bounding boxes.
        fill: Fill color for masked region ("black").
        blur_radius: Gaussian blur radius for soft edges.

    Returns:
        PIL Image with only ROI visible.
    """
    w, h = image.size
    mask = _build_bbox_mask(h, w, bbox_xyxy)
    mask = _soften_mask(mask, blur_radius)
    fill_color = (0, 0, 0) if fill == "black" else (128, 128, 128)
    return _apply_alpha_blend(image, mask, fill_color)


def mask_background_only(
    image: Image.Image,
    bbox_xyxy: List[List[float]],
    fill: str = "black",
    blur_radius: int = 5,
) -> Image.Image:
    """Mask the bbox region, keep everything outside.

    Args:
        image: PIL RGB image.
        bbox_xyxy: Normalized [0,1] bounding boxes.
        fill: Fill color for masked region ("black").
        blur_radius: Gaussian blur radius for soft edges.

    Returns:
        PIL Image with ROI masked out.
    """
    w, h = image.size
    mask = _build_bbox_mask(h, w, bbox_xyxy)
    mask = _soften_mask(mask, blur_radius)
    # Invert: keep background (1 - mask), mask the ROI
    inv_mask = 1.0 - mask
    fill_color = (0, 0, 0) if fill == "black" else (128, 128, 128)
    return _apply_alpha_blend(image, inv_mask, fill_color)


def mask_shifted_roi(
    image: Image.Image,
    bbox_xyxy: List[List[float]],
    shift_fraction: float = 0.3,
    fill: str = "black",
    blur_radius: int = 5,
) -> Image.Image:
    """Create ROI-only image with the bbox shifted by shift_fraction of its size.

    Used for gate 3 validation: shifted box should have lower grounding
    than the true box.

    Args:
        image: PIL RGB image.
        bbox_xyxy: Normalized [0,1] bounding boxes.
        shift_fraction: Fraction of bbox width/height to shift right and down.
        fill: Fill color.
        blur_radius: Gaussian blur radius.

    Returns:
        PIL Image with shifted ROI visible.
    """
    shifted_boxes = []
    for box in bbox_xyxy:
        x1, y1, x2, y2 = box
        bw = x2 - x1
        bh = y2 - y1
        dx = bw * shift_fraction
        dy = bh * shift_fraction
        shifted_boxes.append([
            min(1.0, x1 + dx),
            min(1.0, y1 + dy),
            min(1.0, x2 + dx),
            min(1.0, y2 + dy),
        ])
    return mask_roi_only(image, shifted_boxes, fill=fill, blur_radius=blur_radius)


# ---------------------------------------------------------------------------
# Patch-level and ROI-delete masking for counterfactual evaluation
# ---------------------------------------------------------------------------


def build_patch_mask(
    patch_row: int,
    patch_col: int,
    grid_size: int = 16,
    image_size: int = 896,
    blur_radius: int = 3,
) -> np.ndarray:
    """Build a soft alpha mask that occludes a single patch cell.

    Args:
        patch_row: Row index (0-based) of the patch to occlude.
        patch_col: Column index (0-based) of the patch to occlude.
        grid_size: Number of patches per side (16 → 256 patches total).
        image_size: Image dimension in pixels (assumed square).
        blur_radius: Gaussian blur radius for soft edges.

    Returns:
        np.ndarray of shape [image_size, image_size], float32.
        1 = keep original pixel, 0 = occlude.
    """
    cell = image_size // grid_size  # 56 for 896/16
    mask = np.ones((image_size, image_size), dtype=np.float32)
    r1 = patch_row * cell
    r2 = r1 + cell
    c1 = patch_col * cell
    c2 = c1 + cell
    mask[r1:r2, c1:c2] = 0.0
    # Soften edges (invert → soften → invert keeps 0=occlude convention)
    mask = _soften_mask(mask, blur_radius)
    return mask


def mask_roi_delete(
    image: Image.Image,
    bbox_xyxy: List[List[float]],
    blur_radius: int = 5,
    fill_blur_radius: int = 20,
) -> Image.Image:
    """Replace bbox region with a heavily blurred version of the original image.

    Unlike mask_background_only (black fill), this preserves image statistics
    while removing diagnostic content, providing a more realistic perturbation.

    Args:
        image: PIL RGB image.
        bbox_xyxy: Normalized [0,1] bounding boxes.
        blur_radius: Gaussian blur radius for soft mask edges.
        fill_blur_radius: Gaussian blur radius for the fill content.

    Returns:
        PIL Image with ROI replaced by blurred content.
    """
    w, h = image.size
    mask = _build_bbox_mask(h, w, bbox_xyxy)
    mask = _soften_mask(mask, blur_radius)

    # Create heavily blurred version as fill
    blurred = image.filter(ImageFilter.GaussianBlur(radius=fill_blur_radius))

    # Alpha-blend: keep original outside ROI, use blurred inside ROI
    # mask=1 in ROI → we want blurred there, so use inverted mask for original
    img_arr = np.array(image).astype(np.float32)
    blur_arr = np.array(blurred).astype(np.float32)
    alpha3 = mask[:, :, None]
    # Where mask=1 (ROI): use blurred. Where mask=0 (outside): use original.
    out = img_arr * (1.0 - alpha3) + blur_arr * alpha3
    out = np.clip(out, 0, 255).astype(np.uint8)
    return Image.fromarray(out)


def precompute_patch_masks(
    grid_size: int = 16,
    image_size: int = 896,
    blur_radius: int = 3,
) -> List[Tuple[int, int, np.ndarray]]:
    """Precompute all patch occlusion masks for the grid.

    Args:
        grid_size: Number of patches per side.
        image_size: Image dimension in pixels.
        blur_radius: Gaussian blur radius for soft edges.

    Returns:
        List of (row, col, alpha_mask) tuples, length grid_size^2.
    """
    masks = []
    for r in range(grid_size):
        for c in range(grid_size):
            m = build_patch_mask(r, c, grid_size, image_size, blur_radius)
            masks.append((r, c, m))
    return masks
