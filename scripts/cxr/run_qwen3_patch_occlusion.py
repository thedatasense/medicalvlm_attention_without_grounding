#!/usr/bin/env python3
"""Qwen3-VL-8B-Instruct patch occlusion on PadChest.

Cross-family causal-vs-attention probe analogous to run_counterfactuals.py
--mode patch_occlusion for MedGemma. Qwen3-VL has an 8x8 image-token grid at
224x224 input (28x28 patches), so we occlude 64 patches per sample. Saliency
is raw attention from last text position to image tokens, averaged over
heads and layers 10-25.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cxr.constants import set_all_seeds
from scripts.cxr.data_loaders import load_padchest_flipbank
from scripts.cxr.metrics import (
    attention_mass_in_mask,
    bootstrap_ci,
    paired_permutation_test,
    saliency_l1,
    saliency_spearman,
)
from scripts.cxr.run_qwen3_baseline import (
    QWEN3_MODEL, IMAGE_RESIZE, GRID_SIZE,
    build_inputs, extract_attention_grid, load_qwen3, make_question,
)

PATCH_PX = IMAGE_RESIZE // GRID_SIZE  # 28
FILL = (128, 128, 128)


def occlude_patch(image: Image.Image, row: int, col: int) -> Image.Image:
    im = image.copy()
    d = ImageDraw.Draw(im)
    x1 = col * PATCH_PX; y1 = row * PATCH_PX
    x2 = x1 + PATCH_PX; y2 = y1 + PATCH_PX
    d.rectangle((x1, y1, x2 - 1, y2 - 1), fill=FILL)
    return im


def yes_no_margin(model, processor, tokenizer, image: Image.Image, question: str, device: str) -> float:
    yes_ids = tokenizer.encode("yes", add_special_tokens=False) + tokenizer.encode(" yes", add_special_tokens=False) + tokenizer.encode("Yes", add_special_tokens=False) + tokenizer.encode(" Yes", add_special_tokens=False)
    no_ids  = tokenizer.encode("no",  add_special_tokens=False) + tokenizer.encode(" no",  add_special_tokens=False) + tokenizer.encode("No",  add_special_tokens=False) + tokenizer.encode(" No",  add_special_tokens=False)
    yes_ids = list({i for i in yes_ids if i is not None})
    no_ids  = list({i for i in no_ids  if i is not None})

    inputs = build_inputs(processor, image, question, device)
    with torch.no_grad():
        out = model(**inputs, output_attentions=False, use_cache=False)
    last_logits = out.logits[0, -1, :].float()
    yes_l = last_logits[yes_ids].max().item() if yes_ids else 0.0
    no_l  = last_logits[no_ids].max().item()  if no_ids  else 0.0
    del out
    return float(yes_l - no_l)


def yes_no_margin_with_attn(model, processor, tokenizer, image: Image.Image, question: str, device: str, img_token_id: int, layer_range=(10, 25)):
    inputs = build_inputs(processor, image, question, device)
    img_positions = (inputs.input_ids[0] == img_token_id).nonzero(as_tuple=True)[0].tolist()
    with torch.no_grad():
        out = model(**inputs, output_attentions=True, use_cache=False)
    last_logits = out.logits[0, -1, :].float()
    yes_ids = list({i for i in (tokenizer.encode("yes", add_special_tokens=False)
                                + tokenizer.encode(" yes", add_special_tokens=False)
                                + tokenizer.encode("Yes", add_special_tokens=False)
                                + tokenizer.encode(" Yes", add_special_tokens=False)) if i is not None})
    no_ids  = list({i for i in (tokenizer.encode("no", add_special_tokens=False)
                                + tokenizer.encode(" no", add_special_tokens=False)
                                + tokenizer.encode("No", add_special_tokens=False)
                                + tokenizer.encode(" No", add_special_tokens=False)) if i is not None})
    yes_l = last_logits[yes_ids].max().item() if yes_ids else 0.0
    no_l  = last_logits[no_ids].max().item()  if no_ids  else 0.0
    grid = extract_attention_grid(out.attentions, img_positions, layer_range=layer_range, grid_size=GRID_SIZE)
    del out
    return float(yes_l - no_l), grid


def build_bbox_mask(bbox_xyxy_list, grid=GRID_SIZE, img_size=IMAGE_RESIZE):
    mask = np.zeros((grid, grid), dtype=np.uint8)
    cell = img_size / grid
    for bb in bbox_xyxy_list:
        x1, y1, x2, y2 = bb
        c1 = int(np.floor(x1 / cell)); c2 = int(np.ceil(x2 / cell))
        r1 = int(np.floor(y1 / cell)); r2 = int(np.ceil(y2 / cell))
        c1, c2 = max(0, c1), min(grid, c2)
        r1, r2 = max(0, r1), min(grid, r2)
        mask[r1:r2, c1:c2] = 1
    return mask


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", default=str(PROJECT_ROOT / "results" / "cxr" / "counterfactuals" / "qwen3_vl_8b" / "patch_occlusion"))
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(args.seed)

    print(f"Loading {QWEN3_MODEL}...")
    model, processor, img_token_id = load_qwen3(args.device)
    tokenizer = processor.tokenizer

    samples = load_padchest_flipbank(filter_has_bbox=True)
    if args.max_samples:
        samples = samples[: args.max_samples]
    print(f"  Total samples: {len(samples)}")

    jsonl_path = out_dir / "per_case.jsonl"
    if not args.resume and jsonl_path.exists():
        jsonl_path.unlink()

    done_ids = set()
    if args.resume and jsonl_path.exists():
        for line in jsonl_path.read_text().splitlines():
            try: done_ids.add(json.loads(line).get("question_id"))
            except Exception: continue

    pending = [s for s in samples if s["question_id"] not in done_ids]
    print(f"  Pending: {len(pending)}  Done: {len(done_ids)}")

    for s in tqdm(pending, desc="Qwen3-VL patch occlusion"):
        qid = s["question_id"]
        try:
            image = Image.open(s["image_path"]).convert("RGB").resize((IMAGE_RESIZE, IMAGE_RESIZE), Image.LANCZOS)
        except Exception as e:
            print(f"  Skip {qid}: {e}")
            continue
        question = s["original_question"]

        try:
            orig_margin, attn_grid = yes_no_margin_with_attn(
                model, processor, tokenizer, image, question, args.device, img_token_id,
            )
        except Exception as e:
            print(f"  Failed {qid}: {e}")
            torch.cuda.empty_cache()
            continue

        # 8x8 = 64 patch occlusions
        causal = np.zeros((GRID_SIZE, GRID_SIZE), dtype=np.float32)
        ok = True
        for r in range(GRID_SIZE):
            for c in range(GRID_SIZE):
                occ = occlude_patch(image, r, c)
                try:
                    m_occ = yes_no_margin(model, processor, tokenizer, occ, question, args.device)
                except Exception:
                    ok = False; break
                causal[r, c] = orig_margin - m_occ
            if not ok: break
        if not ok:
            torch.cuda.empty_cache(); continue

        # full-image occlusion sanity
        full_gray = Image.new("RGB", image.size, FILL)
        try:
            full_margin = yes_no_margin(model, processor, tokenizer, full_gray, question, args.device)
        except Exception:
            full_margin = np.nan
        full_delta = orig_margin - full_margin if not np.isnan(full_margin) else np.nan

        cp = np.maximum(causal, 0)
        cs = cp.sum()
        cn = cp / cs if cs > 0 else cp

        spr = saliency_spearman(cn, attn_grid)
        l1 = saliency_l1(cn, attn_grid)

        c_amim = a_amim = a_diff = None
        bbox = s.get("bbox_xyxy")
        if bbox:
            bb_mask = build_bbox_mask(bbox)
            c_amim = float(attention_mass_in_mask(cn, bb_mask))
            a_amim = float(attention_mass_in_mask(attn_grid, bb_mask))
            a_diff = c_amim - a_amim

        rec = {
            "question_id": qid,
            "ground_truth": s.get("ground_truth", ""),
            "finding_label": s.get("finding_label", ""),
            "orig_margin": float(orig_margin),
            "full_occlusion_delta": float(full_delta) if not np.isnan(full_delta) else None,
            "causal_map_max_delta": float(causal.max()),
            "spearman_causal_vs_attn": float(spr),
            "l1_causal_vs_attn": float(l1),
            "causal_amim": c_amim,
            "attn_amim": a_amim,
            "amim_diff": a_diff,
        }
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    rows = [json.loads(l) for l in jsonl_path.read_text().splitlines()]
    n = len(rows)
    if n == 0:
        print("No rows; exiting.")
        return
    bbox_rows = [r for r in rows if r["amim_diff"] is not None]

    def agg(arr):
        a = [x for x in arr if x is not None and not np.isnan(x)]
        m, lo, hi = bootstrap_ci(a, n_boot=2000, seed=args.seed)
        return {"mean": float(m), "ci_lo": float(lo), "ci_hi": float(hi)}

    summary = {
        "model": "qwen3_vl_8b",
        "dataset": "padchest",
        "n_samples": n,
        "n_with_bbox": len(bbox_rows),
        "saliency_method": "raw_attention",
        "grid_size": GRID_SIZE,
        "image_size": IMAGE_RESIZE,
        "spearman_causal_vs_attn": agg([r["spearman_causal_vs_attn"] for r in rows]),
        "l1_causal_vs_attn": agg([r["l1_causal_vs_attn"] for r in rows]),
        "causal_map_max_delta": agg([r["causal_map_max_delta"] for r in rows]),
    }
    if bbox_rows:
        summary["causal_amim"] = agg([r["causal_amim"] for r in bbox_rows])
        summary["attn_amim"] = agg([r["attn_amim"] for r in bbox_rows])
        summary["amim_diff"] = agg([r["amim_diff"] for r in bbox_rows])
        summary["amim_diff_paired_perm_p"] = float(
            paired_permutation_test(
                [r["causal_amim"] for r in bbox_rows],
                [r["attn_amim"] for r in bbox_rows],
                n_permutations=10000, seed=args.seed,
            )
        )
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_dir/'summary.json'}")
    s = summary["spearman_causal_vs_attn"]
    print(f"Spearman rho = {s['mean']:.4f}  [{s['ci_lo']:.4f}, {s['ci_hi']:.4f}]")


if __name__ == "__main__":
    main()
