#!/usr/bin/env python3
"""DenseNet-CXR Grad-CAM deletion/insertion AUC.

Standard XAI fidelity test: order the 16x16 = 256 image patches by saliency,
then progressively delete (replace with mean) or insert (add back from blank
mean image) the top-k patches. Track the predicted probability of the queried
pathology class. Lower deletion AUC and higher insertion AUC mean the saliency
identifies causally important patches. Compares to random patch ordering as a
control.

Run on CheXlocalize matched-finding samples (same set as run_densenet_baseline.py).

Usage:
    python scripts/cxr/run_densenet_deletion_insertion.py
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
from scripts.cxr.data_loaders import load_chexlocalize
from scripts.cxr.metrics import bootstrap_ci, paired_permutation_test
from scripts.cxr.run_densenet_baseline import (
    PATHOLOGY_MAP, grad_cam, load_densenet, preprocess_image, resize_to_target,
)


GRID_SIZE = 16
IMAGE_SIZE = 224
PATCH_PIXELS = IMAGE_SIZE // GRID_SIZE  # 14
N_STEPS = 20  # 256/20 ≈ 13 patches per step


def predict_probability(model, image: torch.Tensor, class_idx: int, device: str) -> float:
    """Forward through DenseNet and return sigmoid probability for class_idx."""
    image = image.to(device)
    with torch.no_grad():
        logits = model(image)  # (1, n_classes)
        prob = torch.sigmoid(logits[0, class_idx]).item()
    return prob


def patch_indices(grid_size: int = GRID_SIZE) -> List[tuple]:
    """List of (row, col) for each patch in row-major order."""
    return [(r, c) for r in range(grid_size) for c in range(grid_size)]


def apply_patch_mask(image: torch.Tensor, patch_idxs: List[int], fill_value: float) -> torch.Tensor:
    """Replace specified patches in image with fill_value."""
    out = image.clone()
    for p in patch_idxs:
        r, c = p // GRID_SIZE, p % GRID_SIZE
        r0, r1 = r * PATCH_PIXELS, (r + 1) * PATCH_PIXELS
        c0, c1 = c * PATCH_PIXELS, (c + 1) * PATCH_PIXELS
        out[..., r0:r1, c0:c1] = fill_value
    return out


def deletion_curve(model, image: torch.Tensor, saliency_flat: np.ndarray, class_idx: int, device: str, fill_value: float):
    """Sort patches descending by saliency_flat; delete top-k progressively."""
    n_patches = GRID_SIZE * GRID_SIZE
    order = np.argsort(saliency_flat)[::-1]  # high → low
    chunks = np.array_split(np.arange(n_patches), N_STEPS)

    deleted: List[int] = []
    probs = [predict_probability(model, image, class_idx, device)]
    for step in range(N_STEPS):
        # Take next chunk of top-saliency patches
        chunk_size = len(chunks[step])
        new_to_delete = order[len(deleted):len(deleted) + chunk_size].tolist()
        deleted.extend(new_to_delete)
        masked = apply_patch_mask(image, deleted, fill_value)
        probs.append(predict_probability(model, masked, class_idx, device))
    return np.array(probs)  # length N_STEPS+1


def insertion_curve(model, image: torch.Tensor, saliency_flat: np.ndarray, class_idx: int, device: str, fill_value: float):
    """Start from all-fill_value image; insert top-k patches progressively."""
    n_patches = GRID_SIZE * GRID_SIZE
    order = np.argsort(saliency_flat)[::-1]
    chunks = np.array_split(np.arange(n_patches), N_STEPS)

    blank = torch.full_like(image, fill_value)
    inserted: List[int] = []
    probs = [predict_probability(model, blank, class_idx, device)]
    cur = blank.clone()
    for step in range(N_STEPS):
        chunk_size = len(chunks[step])
        new_to_insert = order[len(inserted):len(inserted) + chunk_size].tolist()
        for p in new_to_insert:
            r, c = p // GRID_SIZE, p % GRID_SIZE
            r0, r1 = r * PATCH_PIXELS, (r + 1) * PATCH_PIXELS
            c0, c1 = c * PATCH_PIXELS, (c + 1) * PATCH_PIXELS
            cur[..., r0:r1, c0:c1] = image[..., r0:r1, c0:c1]
        inserted.extend(new_to_insert)
        probs.append(predict_probability(model, cur, class_idx, device))
    return np.array(probs)


def auc_curve(probs: np.ndarray) -> float:
    """Trapezoidal AUC over [0, 1] x-axis."""
    x = np.linspace(0, 1, len(probs))
    return float(np.trapezoid(probs, x))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--dataset-root", default="${DATA_ROOT}/CheXlocalize")
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--output-dir",
                        default=str(PROJECT_ROOT / "results" / "cxr" / "densenet_baseline" / "deletion_insertion"))
    args = parser.parse_args()

    set_all_seeds(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    print("Loading densenet121-res224-chex...")
    model = load_densenet(device)

    print("Loading CheXlocalize samples...")
    samples = load_chexlocalize(args.dataset_root, args.split,
                                max_samples=args.max_samples, seed=args.seed,
                                require_positive_mask=True)
    matched = [s for s in samples if s["pathology"] in PATHOLOGY_MAP]
    print(f"  Matched-findings: {len(matched)}")

    rng = np.random.RandomState(args.seed)
    per_sample: List[Dict[str, Any]] = []

    for sample in tqdm(matched, desc="DenseNet del/ins"):
        xrv_label = PATHOLOGY_MAP[sample["pathology"]]
        if xrv_label not in model.pathologies:
            continue
        class_idx = list(model.pathologies).index(xrv_label)

        try:
            image = preprocess_image(sample["image_path"], target_size=IMAGE_SIZE)
        except Exception:
            continue

        # Mean fill value matches xrv's normalised input range
        fill_value = float(image.mean().item())

        # Compute Grad-CAM saliency (7x7, upsampled to 16x16)
        try:
            cam = grad_cam(model, image, class_idx, device=device)
        except Exception:
            continue
        sal_16 = resize_to_target(cam, size=GRID_SIZE).flatten()

        # Random control ordering
        n_patches = GRID_SIZE * GRID_SIZE
        random_sal = rng.permutation(n_patches).astype(np.float32)

        # Compute curves
        del_sal = deletion_curve(model, image, sal_16, class_idx, device, fill_value)
        del_rand = deletion_curve(model, image, random_sal, class_idx, device, fill_value)
        ins_sal = insertion_curve(model, image, sal_16, class_idx, device, fill_value)
        ins_rand = insertion_curve(model, image, random_sal, class_idx, device, fill_value)

        per_sample.append({
            "sample_id": sample["sample_id"],
            "pathology": sample["pathology"],
            "auc_del_sal": auc_curve(del_sal),
            "auc_del_rand": auc_curve(del_rand),
            "auc_ins_sal": auc_curve(ins_sal),
            "auc_ins_rand": auc_curve(ins_rand),
            "init_prob": float(del_sal[0]),
            "del_sal_curve": del_sal.tolist(),
            "del_rand_curve": del_rand.tolist(),
            "ins_sal_curve": ins_sal.tolist(),
            "ins_rand_curve": ins_rand.tolist(),
        })

    n = len(per_sample)
    print(f"\n{n} samples processed.")
    if n == 0:
        return

    # Aggregate
    del_sal = np.array([r["auc_del_sal"] for r in per_sample])
    del_rand = np.array([r["auc_del_rand"] for r in per_sample])
    ins_sal = np.array([r["auc_ins_sal"] for r in per_sample])
    ins_rand = np.array([r["auc_ins_rand"] for r in per_sample])

    # Lower deletion AUC = better, Higher insertion AUC = better.
    # Combined score: insertion - deletion (positive = saliency works)
    score_sal = ins_sal - del_sal
    score_rand = ins_rand - del_rand

    summary: Dict[str, Any] = {
        "n_samples": n,
        "config": vars(args),
        "auc_del_sal": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(del_sal.tolist(), n_boot=2000, seed=args.seed))),
        "auc_del_rand": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(del_rand.tolist(), n_boot=2000, seed=args.seed))),
        "auc_ins_sal": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(ins_sal.tolist(), n_boot=2000, seed=args.seed))),
        "auc_ins_rand": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(ins_rand.tolist(), n_boot=2000, seed=args.seed))),
        "ins_minus_del_sal": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(score_sal.tolist(), n_boot=2000, seed=args.seed))),
        "ins_minus_del_rand": dict(zip(["mean", "ci_lo", "ci_hi"], bootstrap_ci(score_rand.tolist(), n_boot=2000, seed=args.seed))),
        "p_del_sal_vs_rand": paired_permutation_test(del_sal.tolist(), del_rand.tolist(), n_permutations=10000, seed=args.seed),
        "p_ins_sal_vs_rand": paired_permutation_test(ins_sal.tolist(), ins_rand.tolist(), n_permutations=10000, seed=args.seed),
    }

    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)
    # Don't dump full per-sample curves to save space
    with open(out_dir / "per_sample.jsonl", "w") as f:
        for r in per_sample:
            r2 = {k: v for k, v in r.items() if not k.endswith("_curve")}
            f.write(json.dumps(r2) + "\n")

    # Mean curves for plotting later
    mean_curves = {
        "del_sal": np.mean([r["del_sal_curve"] for r in per_sample], axis=0).tolist(),
        "del_rand": np.mean([r["del_rand_curve"] for r in per_sample], axis=0).tolist(),
        "ins_sal": np.mean([r["ins_sal_curve"] for r in per_sample], axis=0).tolist(),
        "ins_rand": np.mean([r["ins_rand_curve"] for r in per_sample], axis=0).tolist(),
    }
    with open(out_dir / "mean_curves.json", "w") as f:
        json.dump(mean_curves, f, indent=2)

    print(f"\nResults saved to {out_dir}")
    print(f"\nDeletion AUC (lower is better — top-saliency patches matter):")
    print(f"  Grad-CAM: {summary['auc_del_sal']['mean']:.3f} [{summary['auc_del_sal']['ci_lo']:.3f},{summary['auc_del_sal']['ci_hi']:.3f}]")
    print(f"  Random:   {summary['auc_del_rand']['mean']:.3f} [{summary['auc_del_rand']['ci_lo']:.3f},{summary['auc_del_rand']['ci_hi']:.3f}]")
    print(f"  Δ paired permutation p = {summary['p_del_sal_vs_rand']:.4f}")
    print(f"\nInsertion AUC (higher is better — top-saliency patches restore prob):")
    print(f"  Grad-CAM: {summary['auc_ins_sal']['mean']:.3f} [{summary['auc_ins_sal']['ci_lo']:.3f},{summary['auc_ins_sal']['ci_hi']:.3f}]")
    print(f"  Random:   {summary['auc_ins_rand']['mean']:.3f} [{summary['auc_ins_rand']['ci_lo']:.3f},{summary['auc_ins_rand']['ci_hi']:.3f}]")
    print(f"  Δ paired permutation p = {summary['p_ins_sal_vs_rand']:.4f}")


if __name__ == "__main__":
    main()
