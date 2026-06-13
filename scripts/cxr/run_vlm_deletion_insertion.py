#!/usr/bin/env python3
"""VLM deletion/insertion AUC, analogous to DenseNet deletion/insertion fidelity.

Order the 16x16 image patches by raw-attention saliency, then either progressively
mean-fill the top-k patches (deletion) or progressively add them back to a fully
gray-filled image (insertion). Track the yes-vs-no margin (passed through sigmoid
to obtain a [0,1] yes-probability) after each step. Compute the area under the
deletion and insertion curves and compare to random patch ordering.

This is the VLM analog of run_densenet_deletion_insertion.py — answers reviewer
item #6 ("cannot be defined cleanly").
"""
from __future__ import annotations

import argparse
import json
import sys
import math
from pathlib import Path
from typing import List

import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cxr.constants import set_all_seeds, ATTN_GRID_SIZE
from scripts.cxr.data_loaders import load_padchest_flipbank
from scripts.cxr.model_loader import load_model
from scripts.cxr.saliency import get_saliency_map
from scripts.cxr.metrics import bootstrap_ci, paired_permutation_test

GRID = ATTN_GRID_SIZE  # 16
IMAGE_SIZE = 896
PATCH_PX = IMAGE_SIZE // GRID  # 56
N_STEPS = 20  # ~13 patches per step
FILL = (128, 128, 128)


def yes_prob_from_margin(margin: float) -> float:
    return 1.0 / (1.0 + math.exp(-margin))


def build_prompt(question: str) -> str:
    return f"<start_of_image>{question}"


def compute_margin(model, processor, image: Image.Image, question: str, device: str) -> float:
    from scripts.cxr.constants import CANONICAL_YES_ID, CANONICAL_NO_ID
    prompt = build_prompt(question)
    inputs = processor(text=prompt, images=image, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model(**inputs, use_cache=False)
    logits = out.logits[0, -1, :].float()
    return float(logits[CANONICAL_YES_ID].item() - logits[CANONICAL_NO_ID].item())


def apply_patches(image: Image.Image, patch_idxs: List[int]) -> Image.Image:
    """Mean-fill the listed patches (row-major over 16x16)."""
    im = image.copy()
    d = ImageDraw.Draw(im)
    for p in patch_idxs:
        r, c = p // GRID, p % GRID
        x1, y1 = c * PATCH_PX, r * PATCH_PX
        d.rectangle((x1, y1, x1 + PATCH_PX - 1, y1 + PATCH_PX - 1), fill=FILL)
    return im


def insert_patches(base: Image.Image, original: Image.Image, patch_idxs: List[int]) -> Image.Image:
    """Copy listed patches FROM the original onto a (mean-filled) base."""
    im = base.copy()
    orig_arr = np.array(original)
    base_arr = np.array(im)
    for p in patch_idxs:
        r, c = p // GRID, p % GRID
        x1, y1 = c * PATCH_PX, r * PATCH_PX
        base_arr[y1:y1 + PATCH_PX, x1:x1 + PATCH_PX] = orig_arr[y1:y1 + PATCH_PX, x1:x1 + PATCH_PX]
    return Image.fromarray(base_arr)


def auc_under_curve(probs: List[float]) -> float:
    """Mean over [0,1] coverage axis with trapezoidal rule."""
    xs = np.linspace(0.0, 1.0, len(probs))
    return float(np.trapezoid(probs, xs))


def evaluate_one_sample(model, processor, image: Image.Image, question: str, saliency: np.ndarray, device: str, rng: np.random.RandomState) -> dict:
    """Returns deletion/insertion AUC for both saliency ordering and random ordering."""
    saliency_flat = saliency.flatten()
    n_patches = GRID * GRID
    sal_order = np.argsort(saliency_flat)[::-1]  # high → low
    rand_order = rng.permutation(n_patches)

    chunks = np.array_split(np.arange(n_patches), N_STEPS)
    full_gray = Image.new("RGB", image.size, FILL)
    p0 = yes_prob_from_margin(compute_margin(model, processor, image, question, device))
    p_blank = yes_prob_from_margin(compute_margin(model, processor, full_gray, question, device))

    def del_curve(order):
        deleted: List[int] = []
        probs = [p0]
        for chunk in chunks:
            deleted.extend([int(order[i]) for i in chunk])
            im_del = apply_patches(image, deleted)
            probs.append(yes_prob_from_margin(compute_margin(model, processor, im_del, question, device)))
        return probs

    def ins_curve(order):
        inserted: List[int] = []
        probs = [p_blank]
        for chunk in chunks:
            inserted.extend([int(order[i]) for i in chunk])
            im_ins = insert_patches(full_gray, image, inserted)
            probs.append(yes_prob_from_margin(compute_margin(model, processor, im_ins, question, device)))
        return probs

    return {
        "del_sal": del_curve(sal_order),
        "del_rand": del_curve(rand_order),
        "ins_sal": ins_curve(sal_order),
        "ins_rand": ins_curve(rand_order),
        "p0": p0,
        "p_blank": p_blank,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["base", "targeted_lora", "full_lora"], required=True)
    ap.add_argument("--saliency-method", default="raw_attention_mean",
                    choices=["raw_attention_mean", "grad_token_attrib", "attention_rollout", "winsor_cam"])
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--output-dir", default=None)
    args = ap.parse_args()

    if args.output_dir is None:
        args.output_dir = str(PROJECT_ROOT / "results" / "cxr" / "deletion_insertion" / args.model / args.saliency_method)
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    set_all_seeds(args.seed)
    rng = np.random.RandomState(args.seed)

    print(f"Loading {args.model}...")
    backend = load_model(args.model, device=args.device)
    model = backend["model"]; processor = backend["processor"]
    # Enable eager attention for saliency extraction (raw attention needs it)
    try:
        model.set_attn_implementation("eager")
    except Exception:
        for module in model.modules():
            if hasattr(module, "_attn_implementation"):
                module._attn_implementation = "eager"

    samples = load_padchest_flipbank(filter_has_bbox=True)
    if args.max_samples:
        samples = samples[: args.max_samples]
    print(f"  Samples: {len(samples)}")

    jsonl_path = out_dir / "per_case.jsonl"
    if jsonl_path.exists():
        jsonl_path.unlink()

    aucs = {"del_sal": [], "del_rand": [], "ins_sal": [], "ins_rand": []}

    for s in tqdm(samples, desc=f"{args.model}/{args.saliency_method}"):
        qid = s["question_id"]
        try:
            image = Image.open(s["image_path"]).convert("RGB").resize((IMAGE_SIZE, IMAGE_SIZE), Image.LANCZOS)
        except Exception as e:
            print(f"  Skip {qid}: {e}"); continue
        question = s["original_question"]

        prompt = build_prompt(question)
        inputs = processor(text=prompt, images=image, return_tensors="pt").to(args.device)
        try:
            sal = get_saliency_map(model, inputs, args.saliency_method, device=args.device)
        except Exception as e:
            print(f"  Saliency failed {qid}: {e}"); continue
        if sal is None or sal.grid_16x16 is None:
            continue
        saliency = sal.grid_16x16.astype(np.float32)

        try:
            r = evaluate_one_sample(model, processor, image, question, saliency, args.device, rng)
        except torch.cuda.OutOfMemoryError:
            print(f"  OOM {qid}, skip"); torch.cuda.empty_cache(); continue
        except Exception as e:
            print(f"  Failed {qid}: {e}"); continue

        rec = {
            "question_id": qid,
            "p0": r["p0"], "p_blank": r["p_blank"],
            "del_sal_auc": auc_under_curve(r["del_sal"]),
            "del_rand_auc": auc_under_curve(r["del_rand"]),
            "ins_sal_auc": auc_under_curve(r["ins_sal"]),
            "ins_rand_auc": auc_under_curve(r["ins_rand"]),
            "del_sal_curve": r["del_sal"], "del_rand_curve": r["del_rand"],
            "ins_sal_curve": r["ins_sal"], "ins_rand_curve": r["ins_rand"],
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
        "model": args.model,
        "saliency_method": args.saliency_method,
        "n_samples": n,
        "n_steps": N_STEPS,
        "grid_size": GRID,
        "deletion_sal_auc": agg(aucs["del_sal"]),
        "deletion_rand_auc": agg(aucs["del_rand"]),
        "insertion_sal_auc": agg(aucs["ins_sal"]),
        "insertion_rand_auc": agg(aucs["ins_rand"]),
        "deletion_p": float(paired_permutation_test(aucs["del_sal"], aucs["del_rand"], n_permutations=10000, seed=args.seed)),
        "insertion_p": float(paired_permutation_test(aucs["ins_sal"], aucs["ins_rand"], n_permutations=10000, seed=args.seed)),
    }
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(f"\nWrote {out_dir/'summary.json'}")
    print(f"  Deletion AUC  sal={summary['deletion_sal_auc']['mean']:.3f}  rand={summary['deletion_rand_auc']['mean']:.3f}  p={summary['deletion_p']:.4g}")
    print(f"  Insertion AUC sal={summary['insertion_sal_auc']['mean']:.3f}  rand={summary['insertion_rand_auc']['mean']:.3f}  p={summary['insertion_p']:.4g}")


if __name__ == "__main__":
    main()
