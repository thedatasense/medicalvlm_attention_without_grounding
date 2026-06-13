#!/usr/bin/env python3
"""Per-method vs causal-occlusion comparison.

For a given MedGemma variant, this script reuses the patch-occlusion causal maps
already cached at ``results/cxr/counterfactuals/{model}/patch_occlusion/causal_maps/``
(method-agnostic) and computes per-sample Spearman ρ, L1 distance, and AMiM
between the causal map and saliency from each of the four attribution methods
(raw attention, attention rollout, gradient-attention product, Winsor-CAM).

The result tells us whether the saliency-vs-causal mismatch reported in the
counterfactual table is specific to raw attention or holds for all four
attribution methods. It directly answers the reviewer concern about
"outdated attribution method".

Usage:
    python scripts/cxr/run_method_vs_occlusion.py --model base
    python scripts/cxr/run_method_vs_occlusion.py --model targeted_lora
    python scripts/cxr/run_method_vs_occlusion.py --model full_lora
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cxr.constants import (
    ATTN_GRID_SIZE, build_prompt, set_all_seeds,
)
from scripts.cxr.data_loaders import load_padchest_flipbank
from scripts.cxr.metrics import attention_mass_in_mask, bootstrap_ci
from scripts.cxr.model_loader import load_model
from scripts.cxr.saliency import get_saliency_map


METHODS = ["raw_attention_mean", "attention_rollout", "grad_token_attrib", "winsor_cam"]


def bbox_mask_16(bbox_xyxy: List, size: int = ATTN_GRID_SIZE) -> np.ndarray:
    """Build a (size, size) binary bbox mask in normalized coords."""
    m = np.zeros((size, size), dtype=np.float32)
    if not bbox_xyxy:
        return m
    for box in bbox_xyxy:
        x1, y1, x2, y2 = box
        c1 = max(0, int(x1 * size))
        r1 = max(0, int(y1 * size))
        c2 = min(size, int(x2 * size) + 1)
        r2 = min(size, int(y2 * size) + 1)
        m[r1:r2, c1:c2] = 1.0
    return m


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True, choices=["base", "targeted_lora", "full_lora"])
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--methods", default=None,
                        help="Comma-separated subset/override of saliency methods "
                             "(default: the module METHODS list).")
    args = parser.parse_args()

    global METHODS
    if args.methods:
        METHODS = [m.strip() for m in args.methods.split(",") if m.strip()]
        print(f"  Method override: {METHODS}")

    set_all_seeds(args.seed)

    causal_dir = PROJECT_ROOT / "results" / "cxr" / "counterfactuals" / args.model / "patch_occlusion" / "causal_maps"
    if not causal_dir.exists():
        print(f"No causal maps at {causal_dir}; run patch occlusion first.")
        sys.exit(1)

    out_dir = Path(args.output_dir) if args.output_dir else (
        PROJECT_ROOT / "results" / "cxr" / "method_vs_occlusion" / args.model
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading PadChest flipbank...")
    samples = load_padchest_flipbank(filter_has_bbox=True)
    sample_by_qid = {s["question_id"]: s for s in samples}

    cached_qids = sorted(p.stem.replace("_causal_16x16", "") for p in causal_dir.glob("*_causal_16x16.npy"))
    if args.max_samples:
        cached_qids = cached_qids[: args.max_samples]
    print(f"  Cached causal maps: {len(cached_qids)}")

    print(f"Loading model: {args.model}")
    backend = load_model(args.model, device="cuda", dtype=torch.bfloat16)
    model = backend["model"]
    processor = backend["processor"]
    device = backend["device"]

    # Force eager attention so output_attentions=True is supported by raw_attn / rollout
    try:
        model.set_attn_implementation("eager")
        print("  Set attention implementation to eager.")
    except Exception:
        pass

    import torch.nn.functional as F

    # Per-method per-sample results
    per_sample: List[Dict[str, Any]] = []

    for qid in tqdm(cached_qids, desc=f"{args.model}"):
        if qid not in sample_by_qid:
            continue
        sample = sample_by_qid[qid]
        causal_path = causal_dir / f"{qid}_causal_16x16.npy"
        causal = np.load(causal_path).astype(np.float32)
        if causal.shape != (ATTN_GRID_SIZE, ATTN_GRID_SIZE):
            continue
        # Causal: positive value = removing the patch hurts the prediction
        # We want to compare the SHAPE of the saliency map to the causal-importance map.
        # Sign convention from the existing pipeline: causal_map is mean shift in margin
        # under occlusion (negative shift means occluding hurts the "yes" answer; we
        # want |shift| as causal importance).
        causal_abs = np.abs(causal)

        # Build bbox mask for AMiM comparison
        bbox = sample.get("bbox_xyxy")
        bbox_m = bbox_mask_16(bbox)

        try:
            image = Image.open(sample["image_path"]).convert("RGB")
        except Exception:
            continue

        prompt = build_prompt(sample["original_question"])
        inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)

        sample_record = {"question_id": qid}
        for method in METHODS:
            try:
                result = get_saliency_map(model, inputs, method, device=device)
                grid = result.grid_16x16.astype(np.float32)
            except Exception as e:
                sample_record[method] = {"error": str(e)}
                continue

            # Downsample if needed (Winsor-CAM returns native vision-encoder grid e.g. 64x64)
            if grid.shape != (ATTN_GRID_SIZE, ATTN_GRID_SIZE):
                t = torch.from_numpy(grid).float().unsqueeze(0).unsqueeze(0)
                t = F.interpolate(t, size=(ATTN_GRID_SIZE, ATTN_GRID_SIZE), mode="bilinear", align_corners=False)
                grid = t.squeeze().numpy()

            # Spearman ρ between flat saliency and flat causal-abs
            try:
                rho, _ = spearmanr(grid.flatten(), causal_abs.flatten())
            except Exception:
                rho = float("nan")
            # L1 distance after sum-1 normalisation
            g_norm = grid / max(grid.sum(), 1e-8)
            c_norm = causal_abs / max(causal_abs.sum(), 1e-8)
            l1 = float(np.abs(g_norm - c_norm).sum())
            # AMiM (saliency-side) and AMiM (causal-side)
            sal_amim = float(attention_mass_in_mask(grid, bbox_m)) if bbox is not None else None
            causal_amim = float(attention_mass_in_mask(causal_abs, bbox_m)) if bbox is not None else None
            sample_record[method] = {
                "rho": float(rho) if not np.isnan(rho) else None,
                "l1": l1,
                "sal_amim": sal_amim,
                "causal_amim": causal_amim,
            }
        per_sample.append(sample_record)

    # Save per-sample
    with open(out_dir / "per_sample.jsonl", "w") as f:
        for r in per_sample:
            f.write(json.dumps(r) + "\n")

    # Aggregate per method
    summary: Dict[str, Any] = {"model": args.model, "n_samples": len(per_sample), "methods": {}}
    for method in METHODS:
        rhos = [r[method]["rho"] for r in per_sample if method in r and r[method].get("rho") is not None]
        l1s = [r[method]["l1"] for r in per_sample if method in r and "l1" in r[method]]
        sal_amim = [r[method]["sal_amim"] for r in per_sample if method in r and r[method].get("sal_amim") is not None]
        causal_amim = [r[method]["causal_amim"] for r in per_sample if method in r and r[method].get("causal_amim") is not None]

        if not rhos:
            summary["methods"][method] = {"n": 0}
            continue
        m_rho, lo_rho, hi_rho = bootstrap_ci(rhos, n_boot=2000, seed=args.seed)
        m_l1, lo_l1, hi_l1 = bootstrap_ci(l1s, n_boot=2000, seed=args.seed)
        m_sal, _, _ = bootstrap_ci(sal_amim, n_boot=2000, seed=args.seed) if sal_amim else (0,0,0)
        m_cau, _, _ = bootstrap_ci(causal_amim, n_boot=2000, seed=args.seed) if causal_amim else (0,0,0)
        summary["methods"][method] = {
            "n": len(rhos),
            "rho": {"mean": m_rho, "ci_lo": lo_rho, "ci_hi": hi_rho},
            "l1": {"mean": m_l1, "ci_lo": lo_l1, "ci_hi": hi_l1},
            "saliency_amim": m_sal,
            "causal_amim": m_cau,
            "amim_diff": m_cau - m_sal,
        }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"\nResults: {out_dir}")
    print(f"\n{'Method':<22}{'n':>5}{'ρ (95% CI)':>22}{'L1':>9}{'sal AMiM':>11}{'caus AMiM':>11}{'AMiM Δ':>10}")
    for method in METHODS:
        m = summary["methods"][method]
        if not m.get("n"): continue
        r = m["rho"]
        l = m["l1"]
        print(f"  {method:<22}{m['n']:>5}{r['mean']:+8.3f}\\,[{r['ci_lo']:+.2f},{r['ci_hi']:+.2f}]"
              f"{l['mean']:>9.3f}{m['saliency_amim']:>11.3f}{m['causal_amim']:>11.3f}{m['amim_diff']:+10.3f}")


if __name__ == "__main__":
    main()
