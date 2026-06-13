#!/usr/bin/env python3
"""Occlusion-fill robustness ablation.

Runs patch occlusion on a PadChest bbox subset using three fill modes
(gray / per-image-mean / Gaussian-blur) and compares Spearman rho between
raw-attention saliency and the resulting causal-importance map. Stability
of rho across fill choices supports that the negative cross-family result
is not driven by an artefact of mean/gray fill.

Single-model (Base MedGemma) baseline, small n to keep cost bounded.
"""
from __future__ import annotations

import argparse, json, sys
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
from PIL import Image, ImageFilter
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cxr.constants import ATTN_GRID_SIZE, set_all_seeds, CANONICAL_YES_ID, CANONICAL_NO_ID
from scripts.cxr.data_loaders import load_padchest_flipbank
from scripts.cxr.model_loader import load_model
from scripts.cxr.saliency import get_saliency_map
from scripts.cxr.metrics import bootstrap_ci, saliency_spearman
from scripts.cxr.roi_masking import precompute_patch_masks, _apply_alpha_blend

GRID = ATTN_GRID_SIZE  # 16
IMAGE_SIZE = 896


def fill_gray(image, alpha_mask):
    return _apply_alpha_blend(image, alpha_mask, fill_color=(128, 128, 128))


def fill_mean(image, alpha_mask):
    arr = np.array(image)
    mean = arr.reshape(-1, arr.shape[-1]).mean(axis=0).astype(np.uint8)
    return _apply_alpha_blend(image, alpha_mask, fill_color=tuple(int(c) for c in mean))


def fill_blur(image, alpha_mask):
    blurred = image.filter(ImageFilter.GaussianBlur(radius=20))
    # alpha-blend with blurred version: where alpha=1 use blurred, else original
    arr_orig = np.array(image).astype(np.float32)
    arr_blur = np.array(blurred).astype(np.float32)
    a = alpha_mask.astype(np.float32)[..., None]  # (H, W, 1)
    arr = arr_orig * (1.0 - a) + arr_blur * a
    return Image.fromarray(arr.clip(0, 255).astype(np.uint8))


FILL_FNS = {"gray": fill_gray, "mean": fill_mean, "blur": fill_blur}


def build_prompt(question: str) -> str:
    return f"<start_of_image>{question}"


def compute_margin(model, processor, image, question, device):
    prompt = build_prompt(question)
    inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs, use_cache=False)
    logits = out.logits[0, -1, :].float()
    return float(logits[CANONICAL_YES_ID] - logits[CANONICAL_NO_ID])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="base", choices=["base", "targeted_lora", "full_lora"])
    ap.add_argument("--max-samples", type=int, default=50,
                    help="small subset to keep ablation cost bounded")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()
    if args.output_dir is None:
        args.output_dir = str(PROJECT_ROOT / "results" / "cxr" / "fill_ablation" / args.model)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(args.seed)

    print(f"Loading {args.model}...")
    backend = load_model(args.model, device=args.device)
    model = backend["model"]; processor = backend["processor"]
    try:
        model.set_attn_implementation("eager")
    except Exception:
        for m in model.modules():
            if hasattr(m, "_attn_implementation"): m._attn_implementation = "eager"

    samples = load_padchest_flipbank(filter_has_bbox=True)
    if args.max_samples:
        samples = samples[: args.max_samples]
    print(f"  Samples: {len(samples)}")

    patch_masks = precompute_patch_masks(grid_size=GRID, image_size=IMAGE_SIZE)
    fills = ["gray", "mean", "blur"]
    per_sample: List[Dict] = []

    for s in tqdm(samples, desc=f"fill ablation"):
        qid = s["question_id"]
        try:
            image_full = Image.open(s["image_path"]).convert("RGB")
        except Exception as e:
            print(f"  Skip {qid}: {e}"); continue
        image = image_full.resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
        question = s["original_question"]

        # attention saliency
        prompt = build_prompt(question)
        inputs = processor(text=prompt, images=image, return_tensors="pt").to(args.device)
        try:
            sal = get_saliency_map(model, inputs, "raw_attention_mean", device=args.device)
        except Exception as e:
            print(f"  Skip sal {qid}: {e}"); continue
        if sal is None or sal.grid_16x16 is None: continue
        attn = sal.grid_16x16.astype(np.float32)

        orig_margin = compute_margin(model, processor, image, question, args.device)
        rec = {"question_id": qid, "orig_margin": orig_margin}
        for fmode in fills:
            fn = FILL_FNS[fmode]
            causal = np.zeros((GRID, GRID), dtype=np.float32)
            for r, c, alpha_mask in patch_masks:
                im_occ = fn(image, alpha_mask)
                m_occ = compute_margin(model, processor, im_occ, question, args.device)
                causal[r, c] = orig_margin - m_occ
            cp = np.maximum(causal, 0); cs = cp.sum()
            cn = cp / cs if cs > 0 else cp
            rec[f"spearman_{fmode}"] = float(saliency_spearman(cn, attn))
        per_sample.append(rec)
        torch.cuda.empty_cache()

    n = len(per_sample)
    if n == 0:
        print("No rows"); return

    summary = {"model": args.model, "n_samples": n, "fill_modes": fills, "per_fill": {}}
    for fmode in fills:
        rhos = [r[f"spearman_{fmode}"] for r in per_sample]
        m, lo, hi = bootstrap_ci(rhos, n_boot=2000, seed=args.seed)
        summary["per_fill"][fmode] = {"mean_rho": float(m), "ci_lo": float(lo), "ci_hi": float(hi), "n": n}

    with open(out_dir / "per_case.jsonl", "w") as f:
        for r in per_sample: f.write(json.dumps(r) + "\n")
    with open(out_dir / "summary.json", "w") as f: json.dump(summary, f, indent=2)
    print(f"\n{out_dir/'summary.json'}")
    for fmode in fills:
        d = summary["per_fill"][fmode]
        print(f"  {fmode:5s}: rho = {d['mean_rho']:+.4f}  CI [{d['ci_lo']:+.4f}, {d['ci_hi']:+.4f}]  (n={n})")


if __name__ == "__main__":
    main()
