#!/usr/bin/env python3
"""RISE attribution for MedGemma, grid-aligned to the 16x16 vision-token grid.

RISE (Petsiuk et al., BMVC 2018) is a model-agnostic, perturbation-based
saliency method. For each sample we draw N random binary masks on the 16x16
patch grid (each cell kept with probability p), upsample each mask to the
896x896 image, multiply it in, and score the masked image by the model's
P(Yes). The RISE saliency at patch (r,c) is the mask-probability-normalised
average score over masks that keep that patch:

    S[r,c] = (1 / (N * p)) * sum_i  score_i * M_i[r,c]

Because the grid matches the patch-occlusion causal map and the radiologist
bbox grid, we compare RISE saliency directly to:
  - the cached patch-occlusion causal-importance map (Spearman rho), and
  - the radiologist bounding-box mask (attribution mass in mask).

This reuses the cached causal maps at
results/cxr/counterfactuals/{model}/patch_occlusion/causal_maps/ so no
re-occlusion is needed. All masked versions of one image share an identical
token sequence length (same prompt, 256 image tokens), so a batch of masked
images needs no padding.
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
    ATTN_GRID_SIZE, build_prompt, margin_from_logits, set_all_seeds,
)
from scripts.cxr.data_loaders import load_padchest_flipbank
from scripts.cxr.metrics import attention_mass_in_mask, bootstrap_ci
from scripts.cxr.model_loader import load_model

IMG = 896


def bbox_mask_16(bbox_xyxy, size: int = ATTN_GRID_SIZE) -> np.ndarray:
    mask = np.zeros((size, size), dtype=np.float32)
    if not bbox_xyxy:
        return mask
    for box in bbox_xyxy:
        x1, y1, x2, y2 = box
        c1 = max(0, int(x1 * size)); r1 = max(0, int(y1 * size))
        c2 = min(size, int(x2 * size) + 1); r2 = min(size, int(y2 * size) + 1)
        mask[r1:r2, c1:c2] = 1.0
    return mask


def rise_saliency(model, processor, device, image_896: Image.Image, question: str,
                  n_masks: int, p_keep: float, batch: int, rng: np.random.Generator) -> np.ndarray:
    """Return a 16x16 RISE saliency grid (normalised, sum-1)."""
    prompt = build_prompt(question)
    img_arr = np.asarray(image_896.convert("RGB")).astype(np.float32)  # (896,896,3)
    grid = ATTN_GRID_SIZE
    cell = IMG // grid  # 56
    dev = torch.device(device) if isinstance(device, str) else device

    # Draw all masks up front: (N, 16, 16)
    masks = (rng.random((n_masks, grid, grid)) < p_keep).astype(np.float32)

    sal = np.zeros((grid, grid), dtype=np.float64)
    from contextlib import nullcontext
    amp_ctx = (torch.amp.autocast("cuda", dtype=torch.bfloat16)
               if dev.type == "cuda" else nullcontext())

    i = 0
    while i < n_masks:
        chunk = masks[i:i + batch]
        imgs = []
        for m in chunk:
            up = np.kron(m, np.ones((cell, cell), dtype=np.float32))  # (896,896)
            masked = (img_arr * up[:, :, None]).astype(np.uint8)
            imgs.append(Image.fromarray(masked))
        texts = [prompt] * len(imgs)
        inputs = processor(text=texts, images=[[im] for im in imgs], return_tensors="pt", padding=True)
        inputs = {k: v.to(device) for k, v in inputs.items()}
        with torch.no_grad(), amp_ctx:
            out = model(**inputs, use_cache=False)
        logits_last = out.logits[:, -1, :].float()
        for j in range(len(imgs)):
            margin = float(margin_from_logits(logits_last[j]))
            p_yes = 1.0 / (1.0 + np.exp(-margin))
            sal += p_yes * chunk[j]
        i += batch

    sal /= (n_masks * p_keep)
    s = sal.sum()
    return (sal / s if s > 0 else sal).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["base", "targeted_lora", "full_lora"])
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--n-masks", type=int, default=320)
    ap.add_argument("--p-keep", type=float, default=0.5)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    set_all_seeds(args.seed)
    rng = np.random.default_rng(args.seed)

    causal_dir = PROJECT_ROOT / "results" / "cxr" / "counterfactuals" / args.model / "patch_occlusion" / "causal_maps"
    if not causal_dir.exists():
        print(f"No causal maps at {causal_dir}; run patch occlusion first.")
        sys.exit(1)

    out_dir = Path(args.output_dir) if args.output_dir else (
        PROJECT_ROOT / "results" / "cxr" / "rise" / args.model)
    out_dir.mkdir(parents=True, exist_ok=True)

    samples = load_padchest_flipbank(filter_has_bbox=True)
    sample_by_qid = {s["question_id"]: s for s in samples}
    cached_qids = sorted(p.stem.replace("_causal_16x16", "") for p in causal_dir.glob("*_causal_16x16.npy"))
    cached_qids = [q for q in cached_qids if q in sample_by_qid][: args.max_samples]
    print(f"  RISE on {len(cached_qids)} samples, N={args.n_masks}, p={args.p_keep}, batch={args.batch}")

    backend = load_model(args.model, device="cuda", dtype=torch.bfloat16)
    model, processor, device = backend["model"], backend["processor"], backend["device"]

    per_sample: List[Dict[str, Any]] = []
    jsonl_path = out_dir / "per_sample.jsonl"
    if jsonl_path.exists():
        jsonl_path.unlink()

    for qid in tqdm(cached_qids, desc=f"RISE {args.model}"):
        sample = sample_by_qid[qid]
        causal = np.load(causal_dir / f"{qid}_causal_16x16.npy").astype(np.float32)
        if causal.shape != (ATTN_GRID_SIZE, ATTN_GRID_SIZE):
            continue
        causal_abs = np.abs(causal)
        try:
            image = Image.open(sample["image_path"]).convert("RGB").resize((IMG, IMG), Image.LANCZOS)
        except Exception:
            continue
        sal = rise_saliency(model, processor, device, image, sample["original_question"],
                            args.n_masks, args.p_keep, args.batch, rng)
        try:
            rho, _ = spearmanr(sal.flatten(), causal_abs.flatten())
        except Exception:
            rho = float("nan")
        bbox = sample.get("bbox_xyxy")
        bm = bbox_mask_16(bbox)
        sal_amim = float(attention_mass_in_mask(sal, bm)) if bbox else None
        causal_amim = float(attention_mass_in_mask(causal_abs, bm)) if bbox else None
        rec = {
            "question_id": qid,
            "rho_rise_vs_causal": float(rho) if not np.isnan(rho) else None,
            "rise_amim": sal_amim,
            "causal_amim": causal_amim,
            "amim_diff": (causal_amim - sal_amim) if (sal_amim is not None and causal_amim is not None) else None,
        }
        per_sample.append(rec)
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(rec) + "\n")

    rhos = [r["rho_rise_vs_causal"] for r in per_sample if r["rho_rise_vs_causal"] is not None]
    rise_amim = [r["rise_amim"] for r in per_sample if r["rise_amim"] is not None]
    caus_amim = [r["causal_amim"] for r in per_sample if r["causal_amim"] is not None]

    def agg(a):
        if not a:
            return None
        m, lo, hi = bootstrap_ci(a, n_boot=2000, seed=args.seed)
        return {"mean": float(m), "ci_lo": float(lo), "ci_hi": float(hi), "n": len(a)}

    summary = {
        "model": args.model, "method": "rise", "dataset": "padchest",
        "n_samples": len(per_sample), "n_masks": args.n_masks, "p_keep": args.p_keep,
        "rho_rise_vs_causal": agg(rhos),
        "rise_amim": agg(rise_amim),
        "causal_amim": agg(caus_amim),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    r = summary["rho_rise_vs_causal"]
    if r:
        print(f"\nRISE vs causal Spearman rho = {r['mean']:.4f} [{r['ci_lo']:.4f}, {r['ci_hi']:.4f}] (n={r['n']})")
    print(f"Wrote {out_dir/'summary.json'}")


if __name__ == "__main__":
    main()
