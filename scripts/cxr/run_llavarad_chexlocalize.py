#!/usr/bin/env python3
"""LLaVA-RAD CheXlocalize attention-grounding evaluation.

Computes raw-attention saliency from LLaVA-RAD (Vicuna-7B + BiomedCLIP-CXR)
on CheXlocalize pixel masks, mirroring the metrics used in
run_chexlocalize_eval.py for the MedGemma family. The 16×16 attention grid
is produced by the existing LLaVA-RAD adapter (downsampled from the native
patch grid). Saliency is extracted at the same relative depth used for
MedGemma (layers 10-20 → adapter default `LLAVA_RAD_ATTN_LAYERS`).

Run with the llavarad conda environment:
    /path/to/conda/envs/llavarad/bin/python \\
        scripts/cxr/run_llavarad_chexlocalize.py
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
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cxr.constants import set_all_seeds
from scripts.cxr.data_loaders import decode_rle_mask, load_chexlocalize
from scripts.cxr.llava_rad_adapter import load_llava_rad
from scripts.cxr.metrics import (
    bootstrap_ci,
    compute_all_pixel_metrics,
    paired_permutation_test,
)


METRIC_NAMES = ["pointing_game_hit", "amim", "pixel_ap", "iou_at_05", "iou_at_10", "iou_at_20"]
DISPLAY_SIZE = 224


def upsample_grid(grid: np.ndarray, size: int = DISPLAY_SIZE) -> np.ndarray:
    t = torch.from_numpy(grid).float().unsqueeze(0).unsqueeze(0)
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return t.squeeze().numpy()


def resize_mask(mask: np.ndarray, size: int = DISPLAY_SIZE) -> np.ndarray:
    img = Image.fromarray((mask * 255).astype(np.uint8))
    return (np.array(img.resize((size, size), Image.NEAREST)) > 127).astype(np.uint8)


def make_question(pathology: str) -> str:
    return f"Is there {pathology.lower()}?"


def main():
    parser = argparse.ArgumentParser(description="LLaVA-RAD CheXlocalize attention baseline")
    parser.add_argument("--dataset-root", default="${DATA_ROOT}/CheXlocalize")
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--method", default="raw_attention",
                        choices=["raw_attention", "attention_rollout"])
    parser.add_argument(
        "--output-dir",
        default=None,
    )
    args = parser.parse_args()
    if args.output_dir is None:
        args.output_dir = str(PROJECT_ROOT / "results" / "cxr" / "chexlocalize" / "llava_rad_val" / args.method)

    set_all_seeds(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading LLaVA-RAD...")
    backend = load_llava_rad(device=args.device, dtype=torch.float16)
    adapter = backend["adapter"]

    print(f"\nLoading CheXlocalize {args.split} split...")
    samples = load_chexlocalize(
        args.dataset_root, args.split,
        max_samples=args.max_samples, seed=args.seed,
        require_positive_mask=True,
    )
    print(f"  Total samples: {len(samples)}")

    saliencies: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    pathologies: List[str] = []
    per_sample: List[Dict[str, Any]] = []

    for sample in tqdm(samples, desc="LLaVA-RAD"):
        try:
            image = Image.open(sample["image_path"]).convert("RGB")
        except Exception as e:
            print(f"  Skip {sample['sample_id']}: {e}")
            continue

        question = make_question(sample["pathology"])
        try:
            if args.method == "attention_rollout":
                margin, pred, grid_16 = adapter.forward_with_rollout(image, question)
            else:
                margin, pred, grid_16 = adapter.forward_with_attention(image, question)
        except Exception as e:
            print(f"  Failed {sample['sample_id']}: {e}")
            continue
        if grid_16 is None:
            continue

        try:
            mask_full = decode_rle_mask(sample["mask_rle"])
        except Exception:
            continue
        if mask_full.sum() == 0:
            continue

        saliency = upsample_grid(grid_16, size=DISPLAY_SIZE)
        if saliency.max() > saliency.min():
            saliency = (saliency - saliency.min()) / (saliency.max() - saliency.min())
        mask = resize_mask(mask_full, size=DISPLAY_SIZE)
        if mask.sum() == 0:
            continue

        saliencies.append(saliency)
        masks.append(mask)
        pathologies.append(sample["pathology"])
        per_sample.append({
            "sample_id": sample["sample_id"],
            "pathology": sample["pathology"],
            "margin": float(margin),
            "prediction": pred,
        })

        torch.cuda.empty_cache()

    n = len(saliencies)
    print(f"\n{n} samples processed.")
    if n == 0:
        return

    true_metrics = [compute_all_pixel_metrics(s, m) for s, m in zip(saliencies, masks)]
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(n)
    shuffled_metrics = [
        compute_all_pixel_metrics(saliencies[perm[i]], masks[i]) for i in range(n)
    ]

    pathology_to_idx: Dict[str, List[int]] = {}
    for i, p in enumerate(pathologies):
        pathology_to_idx.setdefault(p, []).append(i)

    summary: Dict[str, Any] = {
        "config": vars(args),
        "n_samples": n,
        "model": "llava_rad",
        "image_size": DISPLAY_SIZE,
        "grid_size": 16,
        "pathologies": {},
        "overall": {},
    }

    for pathology, idxs in pathology_to_idx.items():
        agg: Dict[str, Any] = {"n": len(idxs)}
        for m in METRIC_NAMES:
            tv = [true_metrics[i][m] for i in idxs]
            sv = [shuffled_metrics[i][m] for i in idxs]
            mean_t, lo_t, hi_t = bootstrap_ci(tv, n_boot=2000, seed=args.seed)
            mean_s, lo_s, hi_s = bootstrap_ci(sv, n_boot=2000, seed=args.seed)
            p = paired_permutation_test(tv, sv, n_permutations=10000, seed=args.seed)
            agg[f"true_{m}"] = {"mean": mean_t, "ci_lo": lo_t, "ci_hi": hi_t}
            agg[f"shuffled_{m}"] = {"mean": mean_s, "ci_lo": lo_s, "ci_hi": hi_s}
            agg[f"{m}_p_true_vs_shuffled"] = p
        summary["pathologies"][pathology] = agg

    overall: Dict[str, Any] = {"n": n}
    for m in METRIC_NAMES:
        tv = [tm[m] for tm in true_metrics]
        sv = [sm[m] for sm in shuffled_metrics]
        mean_t, lo_t, hi_t = bootstrap_ci(tv, n_boot=2000, seed=args.seed)
        mean_s, lo_s, hi_s = bootstrap_ci(sv, n_boot=2000, seed=args.seed)
        p = paired_permutation_test(tv, sv, n_permutations=10000, seed=args.seed)
        overall[f"true_{m}"] = {"mean": mean_t, "ci_lo": lo_t, "ci_hi": hi_t}
        overall[f"shuffled_{m}"] = {"mean": mean_s, "ci_lo": lo_s, "ci_hi": hi_s}
        overall[f"{m}_p_true_vs_shuffled"] = p
    summary["overall"] = overall

    with open(output_dir / "per_sample.jsonl", "w") as f:
        for r in per_sample:
            f.write(json.dumps(r) + "\n")
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"\nResults: {output_dir}")
    print(f"\nOverall metrics across {n} samples:")
    for m in ["pointing_game_hit", "amim", "pixel_ap"]:
        t = overall[f"true_{m}"]
        s = overall[f"shuffled_{m}"]
        p = overall[f"{m}_p_true_vs_shuffled"]
        print(f"  {m:25s}: true={t['mean']:.3f} [{t['ci_lo']:.3f},{t['ci_hi']:.3f}]  "
              f"shuffled={s['mean']:.3f}  p={p:.4f}")


if __name__ == "__main__":
    main()
