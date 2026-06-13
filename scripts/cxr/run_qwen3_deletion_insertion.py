#!/usr/bin/env python3
"""Qwen3-VL-8B insertion/deletion AUC, 8x8 patch grid at 224x224 input."""
from __future__ import annotations

import argparse, json, math, sys
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cxr.constants import set_all_seeds
from scripts.cxr.data_loaders import load_padchest_flipbank
from scripts.cxr.metrics import bootstrap_ci, paired_permutation_test
from scripts.cxr.run_qwen3_baseline import (
    QWEN3_MODEL, IMAGE_RESIZE, GRID_SIZE, build_inputs,
    extract_attention_grid, load_qwen3,
)
from scripts.cxr.run_qwen3_patch_occlusion import (
    yes_no_margin, yes_no_margin_with_attn,
)

GRID = GRID_SIZE  # 8
PATCH_PX = IMAGE_RESIZE // GRID  # 28
N_STEPS = 20
FILL = (128, 128, 128)


def yes_prob(margin: float) -> float:
    return 1.0 / (1.0 + math.exp(-margin))


def apply_patches(image: Image.Image, patch_idxs: List[int]) -> Image.Image:
    im = image.copy()
    d = ImageDraw.Draw(im)
    for p in patch_idxs:
        r, c = p // GRID, p % GRID
        x1, y1 = c * PATCH_PX, r * PATCH_PX
        d.rectangle((x1, y1, x1 + PATCH_PX - 1, y1 + PATCH_PX - 1), fill=FILL)
    return im


def insert_patches(base: Image.Image, original: Image.Image, patch_idxs: List[int]) -> Image.Image:
    base_arr = np.array(base.copy())
    orig_arr = np.array(original)
    for p in patch_idxs:
        r, c = p // GRID, p % GRID
        x1, y1 = c * PATCH_PX, r * PATCH_PX
        base_arr[y1:y1 + PATCH_PX, x1:x1 + PATCH_PX] = orig_arr[y1:y1 + PATCH_PX, x1:x1 + PATCH_PX]
    return Image.fromarray(base_arr)


def auc(probs: List[float]) -> float:
    xs = np.linspace(0.0, 1.0, len(probs))
    return float(np.trapezoid(probs, xs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", default=str(PROJECT_ROOT / "results" / "cxr" / "deletion_insertion" / "qwen3_vl_8b" / "raw_attention"))
    args = ap.parse_args()
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(args.seed)
    rng = np.random.RandomState(args.seed)

    print("Loading Qwen3-VL...")
    model, processor, img_token_id = load_qwen3(args.device)
    tokenizer = processor.tokenizer

    samples = load_padchest_flipbank(filter_has_bbox=True)
    if args.max_samples:
        samples = samples[: args.max_samples]
    print(f"  Samples: {len(samples)}")

    jsonl_path = out_dir / "per_case.jsonl"
    if jsonl_path.exists():
        jsonl_path.unlink()
    aucs = {"del_sal": [], "del_rand": [], "ins_sal": [], "ins_rand": []}

    for s in tqdm(samples, desc="Qwen3 ins/del"):
        qid = s["question_id"]
        try:
            image = Image.open(s["image_path"]).convert("RGB").resize((IMAGE_RESIZE, IMAGE_RESIZE), Image.LANCZOS)
        except Exception as e:
            print(f"  Skip {qid}: {e}"); continue
        question = s["original_question"]

        try:
            orig_margin, attn_grid = yes_no_margin_with_attn(model, processor, tokenizer, image, question, args.device, img_token_id)
        except Exception as e:
            print(f"  Skip attn {qid}: {e}"); torch.cuda.empty_cache(); continue

        flat = attn_grid.flatten()
        n_p = GRID * GRID
        sal_order = np.argsort(flat)[::-1]
        rand_order = rng.permutation(n_p)
        chunks = np.array_split(np.arange(n_p), N_STEPS)
        full_gray = Image.new("RGB", image.size, FILL)

        try:
            p0 = yes_prob(orig_margin)
            p_blank = yes_prob(yes_no_margin(model, processor, tokenizer, full_gray, question, args.device))

            def del_curve(order):
                deleted = []
                probs = [p0]
                for ch in chunks:
                    deleted.extend([int(order[i]) for i in ch])
                    im = apply_patches(image, deleted)
                    probs.append(yes_prob(yes_no_margin(model, processor, tokenizer, im, question, args.device)))
                return probs

            def ins_curve(order):
                inserted = []
                probs = [p_blank]
                for ch in chunks:
                    inserted.extend([int(order[i]) for i in ch])
                    im = insert_patches(full_gray, image, inserted)
                    probs.append(yes_prob(yes_no_margin(model, processor, tokenizer, im, question, args.device)))
                return probs

            del_sal = del_curve(sal_order); del_rand = del_curve(rand_order)
            ins_sal = ins_curve(sal_order); ins_rand = ins_curve(rand_order)
        except Exception as e:
            print(f"  Failed {qid}: {e}"); torch.cuda.empty_cache(); continue

        rec = {
            "question_id": qid,
            "del_sal_auc": auc(del_sal), "del_rand_auc": auc(del_rand),
            "ins_sal_auc": auc(ins_sal), "ins_rand_auc": auc(ins_rand),
        }
        for k in aucs:
            aucs[k].append(rec[f"{k}_auc"])
        with open(jsonl_path, "a") as f:
            f.write(json.dumps(rec) + "\n")
        torch.cuda.empty_cache()

    n = len(aucs["del_sal"])
    if n == 0:
        print("No rows; exit"); return

    def agg(arr):
        m, lo, hi = bootstrap_ci(arr, n_boot=2000, seed=args.seed)
        return {"mean": float(m), "ci_lo": float(lo), "ci_hi": float(hi)}

    summary = {
        "model": "qwen3_vl_8b", "saliency_method": "raw_attention", "n_samples": n, "grid_size": GRID,
        "deletion_sal_auc": agg(aucs["del_sal"]),
        "deletion_rand_auc": agg(aucs["del_rand"]),
        "insertion_sal_auc": agg(aucs["ins_sal"]),
        "insertion_rand_auc": agg(aucs["ins_rand"]),
        "deletion_p": float(paired_permutation_test(aucs["del_sal"], aucs["del_rand"], n_permutations=10000, seed=args.seed)),
        "insertion_p": float(paired_permutation_test(aucs["ins_sal"], aucs["ins_rand"], n_permutations=10000, seed=args.seed)),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\n{out_dir/'summary.json'}")
    print(f"  Del  sal={summary['deletion_sal_auc']['mean']:.3f}  rand={summary['deletion_rand_auc']['mean']:.3f}  p={summary['deletion_p']:.4g}")
    print(f"  Ins  sal={summary['insertion_sal_auc']['mean']:.3f}  rand={summary['insertion_rand_auc']['mean']:.3f}  p={summary['insertion_p']:.4g}")


if __name__ == "__main__":
    main()
