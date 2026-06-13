#!/usr/bin/env python3
"""DenseNet-CXR Grad-CAM localization baseline for the heatmap-faithfulness paper.

Computes pixel-level grounding metrics for a TorchXRayVision DenseNet121
(CheXpert-pretrained) classifier with Grad-CAM saliency, providing a
purpose-built CXR classifier reference point alongside the four VLM
attribution methods. Saliency is the gradient of the queried-pathology class
logit with respect to the final dense block's feature maps, normalised to [0, 1].

The baseline is matched-findings only: a CheXlocalize sample is included
only if its pathology maps to a TorchXRayVision class label.

Usage:
    python scripts/cxr/run_densenet_baseline.py \\
        --dataset chexlocalize --split val \\
        --output-dir results/cxr/densenet_baseline
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
import torchxrayvision as xrv
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cxr.constants import set_all_seeds
from scripts.cxr.data_loaders import decode_rle_mask, load_chexlocalize
from scripts.cxr.metrics import (
    bootstrap_ci,
    compute_all_pixel_metrics,
    paired_permutation_test,
)


# CheXlocalize pathology -> torchxrayvision densenet121-res224-chex label
PATHOLOGY_MAP: Dict[str, str] = {
    "Enlarged Cardiomediastinum": "Enlarged Cardiomediastinum",
    "Cardiomegaly": "Cardiomegaly",
    "Lung Lesion": "Lung Lesion",
    "Airspace Opacity": "Lung Opacity",
    "Edema": "Edema",
    "Consolidation": "Consolidation",
    "Atelectasis": "Atelectasis",
    "Pneumothorax": "Pneumothorax",
    "Pleural Effusion": "Effusion",
    # "Support Devices" — not in CheXpert vocabulary, skipped (matched-findings only)
}


def load_densenet(device: str = "cuda", weights: str = "densenet121-res224-chex") -> xrv.models.DenseNet:
    model = xrv.models.DenseNet(weights=weights)
    model = model.to(device).eval()
    return model


def preprocess_image(image_path: str, target_size: int = 224) -> torch.Tensor:
    """Load PIL image, normalise to TorchXRayVision range, resize to (target, target)."""
    image = Image.open(image_path).convert("L")
    img = np.asarray(image, dtype=np.float32)
    # xrv normalisation: 0..255 -> -1024..1024
    img = xrv.datasets.normalize(img, 255)
    img = np.expand_dims(img, axis=0)  # (1, H, W)
    img_t = torch.from_numpy(img).float().unsqueeze(0)  # (1, 1, H, W)
    img_t = F.interpolate(
        img_t, size=(target_size, target_size), mode="bilinear", align_corners=False,
    )
    return img_t


def grad_cam(
    model: xrv.models.DenseNet,
    image: torch.Tensor,
    class_idx: int,
    device: str = "cuda",
) -> np.ndarray:
    """Compute Grad-CAM for the given class index against DenseNet's final dense block.

    Uses torch.autograd.grad rather than backward hooks so it works cleanly with
    DenseNet's BatchNorm layers (full_backward_hook + view-modifying ops in BN
    raises an error).
    """
    image = image.to(device).requires_grad_(True)
    captured: List[torch.Tensor] = []

    target_layer = model.features.norm5  # final BatchNorm before classifier

    def fwd_hook(_m, _inp, out):
        captured.append(out)

    fh = target_layer.register_forward_hook(fwd_hook)
    try:
        output = model(image)  # (1, n_classes)
        score = output[0, class_idx]
        act = captured[0]  # (1, C, h, w)
        grad = torch.autograd.grad(score, act, retain_graph=False)[0]  # (1, C, h, w)

        weights = grad.mean(dim=(2, 3), keepdim=True)  # (1, C, 1, 1)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))  # (1, 1, h, w)
        cam_np = cam.squeeze().detach().cpu().numpy().astype(np.float32)
    finally:
        fh.remove()

    if cam_np.max() > cam_np.min():
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
    else:
        cam_np = np.zeros_like(cam_np)
    return cam_np


def resize_to_target(saliency: np.ndarray, size: int = 224) -> np.ndarray:
    """Bilinear upsample saliency to (size, size)."""
    t = torch.from_numpy(saliency).float().unsqueeze(0).unsqueeze(0)
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return t.squeeze().numpy()


def resize_mask(mask: np.ndarray, size: int = 224) -> np.ndarray:
    """Nearest-neighbor resize a binary mask to (size, size), matching chexlocalize_eval."""
    mask_img = Image.fromarray((mask * 255).astype(np.uint8))
    mask_resized = mask_img.resize((size, size), Image.NEAREST)
    return (np.array(mask_resized) > 127).astype(np.uint8)


def make_shuffled_baseline(saliencies: List[np.ndarray], seed: int = 42) -> List[np.ndarray]:
    """Permute saliency maps across samples (query-mask mismatch control)."""
    rng = np.random.RandomState(seed)
    perm = rng.permutation(len(saliencies))
    return [saliencies[i] for i in perm]


def main():
    parser = argparse.ArgumentParser(
        description="DenseNet-CXR Grad-CAM localization baseline (CheXlocalize)",
    )
    parser.add_argument("--dataset-root", default="${DATA_ROOT}/CheXlocalize")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "cxr" / "densenet_baseline"),
    )
    parser.add_argument(
        "--weights",
        default="densenet121-res224-chex",
        help="TorchXRayVision DenseNet weight tag (e.g. densenet121-res224-chex, densenet121-res224-nih, densenet121-res224-all)",
    )
    args = parser.parse_args()

    set_all_seeds(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.weights} on {device}...")
    model = load_densenet(device, weights=args.weights)
    print(f"  Pathologies: {list(model.pathologies)}")

    print(f"\nLoading CheXlocalize {args.split} split from {args.dataset_root}...")
    samples = load_chexlocalize(
        args.dataset_root, args.split,
        max_samples=args.max_samples, seed=args.seed,
        require_positive_mask=True,
    )
    print(f"  Total samples: {len(samples)}")

    matched = [s for s in samples if s["pathology"] in PATHOLOGY_MAP]
    print(f"  Matched-findings only (TorchXRayVision-mappable): {len(matched)}")

    per_sample_records: List[Dict[str, Any]] = []
    saliencies: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    pathologies: List[str] = []

    for sample in tqdm(matched, desc="DenseNet Grad-CAM"):
        xrv_label = PATHOLOGY_MAP[sample["pathology"]]
        if xrv_label not in model.pathologies:
            continue
        class_idx = list(model.pathologies).index(xrv_label)

        try:
            image_t = preprocess_image(sample["image_path"], target_size=224)
        except Exception as e:
            print(f"  Skip {sample['sample_id']} ({e})")
            continue

        try:
            cam = grad_cam(model, image_t, class_idx, device=device)
        except Exception as e:
            print(f"  Grad-CAM failed for {sample['sample_id']} ({e})")
            continue

        try:
            mask_full = decode_rle_mask(sample["mask_rle"])
        except Exception as e:
            print(f"  Mask decode failed for {sample['sample_id']} ({e})")
            continue

        if mask_full.sum() == 0:
            continue

        # Match chexlocalize_eval: resize both to 224x224 for metrics
        saliency = resize_to_target(cam, size=224)
        mask = resize_mask(mask_full, size=224)
        if mask.sum() == 0:
            continue

        per_sample_records.append({
            "sample_id": sample["sample_id"],
            "pathology": sample["pathology"],
            "xrv_label": xrv_label,
            "class_idx": class_idx,
            "mask_area_pixels": int(mask.sum()),
            "mask_area_fraction": float(mask.sum() / mask.size),
        })
        saliencies.append(saliency)
        masks.append(mask)
        pathologies.append(sample["pathology"])

    n = len(saliencies)
    print(f"\n{n} samples processed for matched findings")

    # True saliency metrics
    true_metrics = [compute_all_pixel_metrics(s, m) for s, m in zip(saliencies, masks)]
    # Shuffled-mask control (query-mask mismatch)
    shuffled_saliencies = make_shuffled_baseline(saliencies, seed=args.seed)
    shuffled_metrics = [
        compute_all_pixel_metrics(ss, m) for ss, m in zip(shuffled_saliencies, masks)
    ]

    # Aggregate per-pathology
    pathology_to_idx: Dict[str, List[int]] = {}
    for i, p in enumerate(pathologies):
        pathology_to_idx.setdefault(p, []).append(i)

    metric_names = ["pointing_game_hit", "amim", "pixel_ap", "iou_at_05", "iou_at_10", "iou_at_20"]
    summary: Dict[str, Any] = {
        "config": vars(args),
        "n_samples": n,
        "matched_pathologies": sorted(pathology_to_idx.keys()),
        "pathologies": {},
        "overall": {},
    }

    for pathology, idxs in pathology_to_idx.items():
        agg: Dict[str, Any] = {"n": len(idxs)}
        for metric in metric_names:
            true_vals = [true_metrics[i][metric] for i in idxs]
            shuf_vals = [shuffled_metrics[i][metric] for i in idxs]
            mean_t, lo_t, hi_t = bootstrap_ci(true_vals, n_boot=2000, seed=args.seed)
            mean_s, lo_s, hi_s = bootstrap_ci(shuf_vals, n_boot=2000, seed=args.seed)
            p_value = paired_permutation_test(true_vals, shuf_vals, n_permutations=10000, seed=args.seed)
            agg[f"true_{metric}"] = {"mean": mean_t, "ci_lo": lo_t, "ci_hi": hi_t}
            agg[f"shuffled_{metric}"] = {"mean": mean_s, "ci_lo": lo_s, "ci_hi": hi_s}
            agg[f"{metric}_p_true_vs_shuffled"] = p_value
        summary["pathologies"][pathology] = agg

    overall: Dict[str, Any] = {"n": n}
    for metric in metric_names:
        true_vals = [tm[metric] for tm in true_metrics]
        shuf_vals = [sm[metric] for sm in shuffled_metrics]
        mean_t, lo_t, hi_t = bootstrap_ci(true_vals, n_boot=2000, seed=args.seed)
        mean_s, lo_s, hi_s = bootstrap_ci(shuf_vals, n_boot=2000, seed=args.seed)
        p_value = paired_permutation_test(true_vals, shuf_vals, n_permutations=10000, seed=args.seed)
        overall[f"true_{metric}"] = {"mean": mean_t, "ci_lo": lo_t, "ci_hi": hi_t}
        overall[f"shuffled_{metric}"] = {"mean": mean_s, "ci_lo": lo_s, "ci_hi": hi_s}
        overall[f"{metric}_p_true_vs_shuffled"] = p_value
    summary["overall"] = overall

    with open(output_dir / "per_sample.jsonl", "w") as f:
        for r in per_sample_records:
            f.write(json.dumps(r) + "\n")
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"\nResults saved to {output_dir}")
    print(f"\nOverall metrics across {n} matched-finding samples:")
    for metric in ["pointing_game_hit", "amim", "pixel_ap"]:
        t = overall[f"true_{metric}"]
        s = overall[f"shuffled_{metric}"]
        p = overall[f"{metric}_p_true_vs_shuffled"]
        print(f"  {metric:25s}: true={t['mean']:.3f} [{t['ci_lo']:.3f},{t['ci_hi']:.3f}]  "
              f"shuffled={s['mean']:.3f}  p={p:.4f}")


if __name__ == "__main__":
    main()
