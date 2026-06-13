#!/usr/bin/env python3
"""LLaVA-RAD patch occlusion on PadChest for causal-vs-attention comparison.

Mirrors run_counterfactuals.py --mode patch_occlusion for the MedGemma family,
but uses the LLaVA-RAD adapter (Vicuna-7B + BiomedCLIP-CXR). Image is resized
to 224x224 (LLaVA-RAD's BiomedCLIP input) before 16x16 patch occlusion --
patches therefore correspond to 14x14-pixel regions, downsampled into the
adapter's native 16x16 saliency grid (already produced by forward_with_attention).

Run with the llavarad conda env:
    /path/to/conda/envs/llavarad/bin/python \\
        scripts/cxr/run_llavarad_patch_occlusion.py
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
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cxr.constants import ATTN_GRID_SIZE, set_all_seeds
from scripts.cxr.data_loaders import load_padchest_flipbank
from scripts.cxr.llava_rad_adapter import load_llava_rad
from scripts.cxr.metrics import (
    attention_mass_in_mask,
    bootstrap_ci,
    paired_permutation_test,
    saliency_l1,
    saliency_spearman,
)
from scripts.cxr.roi_masking import _apply_alpha_blend, precompute_patch_masks

INPUT_SIZE = 224
GRID = ATTN_GRID_SIZE  # 16
FILL = (128, 128, 128)


def build_bbox_mask_16(bbox_xyxy_list, img_size=INPUT_SIZE):
    mask = np.zeros((GRID, GRID), dtype=np.uint8)
    cell = img_size / GRID
    for bb in bbox_xyxy_list:
        x1, y1, x2, y2 = bb
        c1 = int(np.floor(x1 / cell)); c2 = int(np.ceil(x2 / cell))
        r1 = int(np.floor(y1 / cell)); r2 = int(np.ceil(y2 / cell))
        c1, c2 = max(0, c1), min(GRID, c2)
        r1, r2 = max(0, r1), min(GRID, r2)
        mask[r1:r2, c1:c2] = 1
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    if args.output_dir is None:
        args.output_dir = str(PROJECT_ROOT / "results" / "cxr" / "counterfactuals" / "llava_rad" / "patch_occlusion")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    set_all_seeds(args.seed)

    print("Loading LLaVA-RAD...")
    backend = load_llava_rad(device=args.device, dtype=torch.float16)
    adapter = backend["adapter"]

    print("Loading PadChest bbox samples...")
    samples = load_padchest_flipbank(filter_has_bbox=True)
    if args.max_samples:
        samples = samples[: args.max_samples]
    print(f"  Total: {len(samples)}")

    jsonl_path = out_dir / "per_case.jsonl"
    if not args.resume and jsonl_path.exists():
        jsonl_path.unlink()

    done_ids = set()
    if args.resume and jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            try:
                done_ids.add(json.loads(line).get("question_id"))
            except Exception:
                continue

    pending = [s for s in samples if s["question_id"] not in done_ids]
    print(f"  Pending: {len(pending)}  Done: {len(done_ids)}")

    patch_masks = precompute_patch_masks(grid_size=GRID, image_size=INPUT_SIZE)
    print(f"  Precomputed {len(patch_masks)} patch masks")

    for s in tqdm(pending, desc="LLaVA-RAD patch occlusion"):
        qid = s["question_id"]
        try:
            image = Image.open(s["image_path"]).convert("RGB")
        except Exception as e:
            print(f"  Skip {qid}: {e}")
            continue
        image_in = image.resize((INPUT_SIZE, INPUT_SIZE), Image.LANCZOS)
        question = s["original_question"]

        try:
            orig_margin, orig_pred, attn_grid = adapter.forward_with_attention(image_in, question)
        except Exception as e:
            print(f"  Skip {qid}: {e}")
            continue
        if attn_grid is None:
            continue

        causal_map = np.zeros((GRID, GRID), dtype=np.float32)
        ok = True
        for r, c, alpha_mask in patch_masks:
            occ_img = _apply_alpha_blend(image_in, alpha_mask, fill_color=FILL)
            try:
                occ_margin, _ = adapter.forward_with_image(occ_img, question)
            except Exception:
                ok = False
                break
            causal_map[r, c] = orig_margin - occ_margin
        if not ok:
            continue

        # full-image occlusion sanity
        full_gray = Image.new("RGB", image_in.size, FILL)
        full_margin, _ = adapter.forward_with_image(full_gray, question)
        full_delta = orig_margin - full_margin

        causal_pos = np.maximum(causal_map, 0)
        causal_sum = causal_pos.sum()
        causal_norm = causal_pos / causal_sum if causal_sum > 0 else causal_pos

        spr = saliency_spearman(causal_norm, attn_grid)
        l1 = saliency_l1(causal_norm, attn_grid)

        bbox = s.get("bbox_xyxy")
        c_amim = a_amim = a_diff = None
        if bbox:
            bb_mask = build_bbox_mask_16(bbox, img_size=INPUT_SIZE)
            c_amim = float(attention_mass_in_mask(causal_norm, bb_mask))
            a_amim = float(attention_mass_in_mask(attn_grid, bb_mask))
            a_diff = c_amim - a_amim

        rec = {
            "question_id": qid,
            "ground_truth": s.get("ground_truth", ""),
            "finding_label": s.get("finding_label", ""),
            "orig_margin": float(orig_margin),
            "orig_pred": orig_pred,
            "full_occlusion_delta": float(full_delta),
            "causal_map_max_delta": float(causal_map.max()),
            "causal_map_mean_delta": float(causal_map.mean()),
            "saliency_method": "raw_attention",
            "spearman_causal_vs_attn": float(spr),
            "l1_causal_vs_attn": float(l1),
            "causal_amim": c_amim,
            "attn_amim": a_amim,
            "amim_diff": a_diff,
        }
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    # ------------------------------------------------------------------
    # Aggregate summary
    # ------------------------------------------------------------------
    rows = [json.loads(l) for l in jsonl_path.read_text().splitlines()]
    n = len(rows)
    if n == 0:
        print("No rows; exiting.")
        return
    bbox_rows = [r for r in rows if r["amim_diff"] is not None]
    print(f"Aggregating over {n} rows ({len(bbox_rows)} with bbox)...")

    def agg(arr):
        m, lo, hi = bootstrap_ci(arr, n_boot=2000, seed=args.seed)
        return {"mean": float(m), "ci_lo": float(lo), "ci_hi": float(hi)}

    summary = {
        "model": "llava_rad",
        "dataset": "padchest",
        "n_samples": n,
        "n_with_bbox": len(bbox_rows),
        "saliency_method": "raw_attention",
        "spearman_causal_vs_attn": agg([r["spearman_causal_vs_attn"] for r in rows]),
        "l1_causal_vs_attn": agg([r["l1_causal_vs_attn"] for r in rows]),
        "full_occlusion_delta": agg([r["full_occlusion_delta"] for r in rows]),
        "causal_map_max_delta": agg([r["causal_map_max_delta"] for r in rows]),
    }
    if bbox_rows:
        summary["causal_amim"] = agg([r["causal_amim"] for r in bbox_rows])
        summary["attn_amim"] = agg([r["attn_amim"] for r in bbox_rows])
        summary["amim_diff"] = agg([r["amim_diff"] for r in bbox_rows])
        c = [r["causal_amim"] for r in bbox_rows]
        a = [r["attn_amim"] for r in bbox_rows]
        summary["amim_diff_paired_perm_p"] = float(
            paired_permutation_test(c, a, n_permutations=10000, seed=args.seed)
        )
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_dir/'summary.json'}")
    s = summary["spearman_causal_vs_attn"]
    print(f"Spearman rho = {s['mean']:.4f}  [{s['ci_lo']:.4f}, {s['ci_hi']:.4f}]")
    if "amim_diff" in summary:
        d = summary["amim_diff"]
        print(f"AMiM diff   = {d['mean']:.4f}  [{d['ci_lo']:.4f}, {d['ci_hi']:.4f}]  p={summary['amim_diff_paired_perm_p']:.4g}")


if __name__ == "__main__":
    main()
