#!/usr/bin/env python3
"""LLaVA-RAD insertion/deletion AUC analogue to run_vlm_deletion_insertion.py.

Saliency = raw-attention 16x16 grid (LLaVA-RAD adapter's native saliency).
PadChest bbox samples; 16x16 patch grid at 224x224 input (14x14 px per patch).
"""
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

from scripts.cxr.constants import ATTN_GRID_SIZE, set_all_seeds
from scripts.cxr.data_loaders import load_padchest_flipbank
from scripts.cxr.llava_rad_adapter import load_llava_rad
from scripts.cxr.metrics import bootstrap_ci, paired_permutation_test

GRID = ATTN_GRID_SIZE  # 16
IMAGE_SIZE = 224
PATCH_PX = IMAGE_SIZE // GRID  # 14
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
    fn = getattr(np, "trapezoid", None) or np.trapz
    return float(fn(probs, xs))


def evaluate(adapter, image: Image.Image, question: str, saliency: np.ndarray, rng) -> dict:
    flat = saliency.flatten()
    n = GRID * GRID
    sal_order = np.argsort(flat)[::-1]
    rand_order = rng.permutation(n)
    chunks = np.array_split(np.arange(n), N_STEPS)
    full_gray = Image.new("RGB", image.size, FILL)
    p0 = yes_prob(adapter.forward_with_image(image, question)[0])
    p_blank = yes_prob(adapter.forward_with_image(full_gray, question)[0])

    def del_curve(order):
        deleted = []
        probs = [p0]
        for ch in chunks:
            deleted.extend([int(order[i]) for i in ch])
            im = apply_patches(image, deleted)
            probs.append(yes_prob(adapter.forward_with_image(im, question)[0]))
        return probs

    def ins_curve(order):
        inserted = []
        probs = [p_blank]
        for ch in chunks:
            inserted.extend([int(order[i]) for i in ch])
            im = insert_patches(full_gray, image, inserted)
            probs.append(yes_prob(adapter.forward_with_image(im, question)[0]))
        return probs

    return {
        "del_sal_auc": auc(del_curve(sal_order)),
        "del_rand_auc": auc(del_curve(rand_order)),
        "ins_sal_auc": auc(ins_curve(sal_order)),
        "ins_rand_auc": auc(ins_curve(rand_order)),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", default=str(PROJECT_ROOT / "results" / "cxr" / "deletion_insertion" / "llava_rad" / "raw_attention"))
    args = ap.parse_args()
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)
    set_all_seeds(args.seed)
    rng = np.random.RandomState(args.seed)

    print("Loading LLaVA-RAD...")
    backend = load_llava_rad(device=args.device, dtype=torch.float16)
    adapter = backend["adapter"]

    samples = load_padchest_flipbank(filter_has_bbox=True)
    if args.max_samples:
        samples = samples[: args.max_samples]
    print(f"  Samples: {len(samples)}")

    jsonl_path = out_dir / "per_case.jsonl"
    if jsonl_path.exists():
        jsonl_path.unlink()
    aucs = {"del_sal": [], "del_rand": [], "ins_sal": [], "ins_rand": []}

    for s in tqdm(samples, desc="LLaVA-RAD ins/del"):
        qid = s["question_id"]
        try:
            image = Image.open(s["image_path"]).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
        except Exception as e:
            print(f"  Skip {qid}: {e}"); continue
        question = s["original_question"]
        try:
            _, _, attn_grid = adapter.forward_with_attention(image, question)
        except Exception as e:
            print(f"  Skip attn {qid}: {e}"); continue
        if attn_grid is None:
            continue
        try:
            r = evaluate(adapter, image, question, attn_grid, rng)
        except Exception as e:
            print(f"  Failed {qid}: {e}"); torch.cuda.empty_cache(); continue
        rec = {"question_id": qid, **r}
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
        "model": "llava_rad", "saliency_method": "raw_attention", "n_samples": n,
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
