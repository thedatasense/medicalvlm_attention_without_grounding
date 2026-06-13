#!/usr/bin/env python3
"""Causal grounding score: test whether the model's answer depends on the bbox region.

B1: bbox_causal_effect = orig_margin - bg_only_margin (from existing JSONL, no GPU)
B2: random_region_causal_effect = orig_margin - margin_with_random_region_ablated (GPU)

For B2, we ablate a random same-size region elsewhere in the image (not overlapping
the true bbox) and measure the margin change. If true bbox causal effect > random
region causal effect, the model genuinely depends on the finding location.

Usage:
    # B1 only (no GPU)
    python scripts/cxr/run_causal_grounding.py --model base --b1-only

    # B2 (GPU needed)
    python scripts/cxr/run_causal_grounding.py --model base --device cuda

    # Generate report from existing results
    python scripts/cxr/run_causal_grounding.py --model base --report-only
"""

import argparse
import json
import math
import random
import sys
import time
from contextlib import nullcontext
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

import numpy as np
import torch
from PIL import Image
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.cxr.constants import (
    RESULTS_BASE,
    build_prompt,
    margin_from_logits,
    prediction_from_margin,
)
from scripts.cxr.model_loader import load_model
from scripts.cxr.roi_masking import _build_bbox_mask, _soften_mask, _apply_alpha_blend


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_device(model):
    return next(model.parameters()).device


def _forward_with_image(model, processor, image, question, device):
    """Standard forward pass with image. Returns (margin, pred)."""
    prompt = build_prompt(question)
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    amp_ctx = (
        torch.amp.autocast("cuda", dtype=torch.bfloat16)
        if device.type == "cuda" else nullcontext()
    )
    with torch.no_grad(), amp_ctx:
        out = model(**inputs, use_cache=False)

    logits_last = out.logits[0, -1, :]
    margin = margin_from_logits(logits_last)
    return margin, prediction_from_margin(margin)


def _boxes_overlap(box_a, box_b):
    """Check if two [x1,y1,x2,y2] boxes overlap."""
    return not (box_a[2] <= box_b[0] or box_a[0] >= box_b[2] or
                box_a[3] <= box_b[1] or box_a[1] >= box_b[3])


def _generate_random_nonoverlapping_box(bbox_xyxy, rng, max_attempts=100):
    """Generate a random box of the same size that does NOT overlap the true box."""
    ref = bbox_xyxy[0]
    bw = ref[2] - ref[0]
    bh = ref[3] - ref[1]

    for _ in range(max_attempts):
        x1 = rng.uniform(0, max(0.001, 1.0 - bw))
        y1 = rng.uniform(0, max(0.001, 1.0 - bh))
        candidate = [x1, y1, min(1.0, x1 + bw), min(1.0, y1 + bh)]
        if not any(_boxes_overlap(candidate, tb) for tb in bbox_xyxy):
            return [candidate]

    # Fallback
    x1 = rng.uniform(0, max(0.001, 1.0 - bw))
    y1 = rng.uniform(0, max(0.001, 1.0 - bh))
    return [[x1, y1, min(1.0, x1 + bw), min(1.0, y1 + bh)]]


def mask_region_ablation(image: Image.Image, bbox_xyxy, blur_radius=5):
    """Ablate (black out) the specified region in the image."""
    w, h = image.size
    mask = _build_bbox_mask(h, w, bbox_xyxy)
    mask = _soften_mask(mask, blur_radius)
    # Invert: keep everything EXCEPT the region
    inv_mask = 1.0 - mask
    return _apply_alpha_blend(image, inv_mask, fill_color=(0, 0, 0))


# ---------------------------------------------------------------------------
# JSONL I/O and resume
# ---------------------------------------------------------------------------

def _load_completed_ids(jsonl_path: Path) -> Tuple[Set[str], List[Dict]]:
    completed = set()
    records = []
    if jsonl_path.exists():
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    completed.add(rec["question_id"])
                    records.append(rec)
    return completed, records


def _append_jsonl(path: Path, record: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


def load_eval_records(model_name: str):
    """Load existing evaluation JSONL for a model."""
    path = RESULTS_BASE / model_name / "padchest.jsonl"
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


# ---------------------------------------------------------------------------
# B1: Bbox causal effect from existing data (no GPU)
# ---------------------------------------------------------------------------

def run_b1_from_jsonl(model_name, out_dir):
    """Compute bbox_causal_effect = orig_margin - bg_only_margin from existing JSONL."""
    records = load_eval_records(model_name)
    bbox_records = [r for r in records if r.get("bg_only_margin") is not None]
    print(f"  B1: {len(bbox_records)} bbox records for {model_name}")

    results = []
    for r in bbox_records:
        orig_margin = r["orig_margin"]
        bg_margin = r["bg_only_margin"]
        causal_effect = orig_margin - bg_margin

        # Determine flip status
        has_flip = any(p.get("flipped", False) for p in r.get("paraphrases", []))

        results.append({
            "question_id": r["question_id"],
            "orig_margin": orig_margin,
            "bg_only_margin": bg_margin,
            "bbox_causal_effect": round(causal_effect, 4),
            "has_flip": has_flip,
            "ground_truth": r.get("ground_truth", ""),
            "orig_pred": r.get("orig_pred", ""),
        })

    # Save B1 results
    b1_path = out_dir / f"{model_name}_b1_bbox_causal.jsonl"
    b1_path.parent.mkdir(parents=True, exist_ok=True)
    with open(b1_path, "w") as f:
        for rec in results:
            f.write(json.dumps(rec) + "\n")
    print(f"  B1 saved to {b1_path}")
    return results


# ---------------------------------------------------------------------------
# B2: Random region causal effect (GPU needed)
# ---------------------------------------------------------------------------

def run_b2_random_region(model, processor, device, model_name, out_dir, resume,
                          n_random=5, seed=42):
    """Compute random_region_causal_effect = orig_margin - margin(random ablated)."""
    rng = random.Random(seed)

    # Load existing eval records to get question info
    eval_records = load_eval_records(model_name)
    eval_by_qid = {r["question_id"]: r for r in eval_records}

    # Load PadChest data for image paths and bboxes
    from scripts.cxr.data_loaders import load_padchest_flipbank
    samples = load_padchest_flipbank()
    bbox_samples = [s for s in samples if s.get("has_bbox") and s.get("bbox_xyxy")]
    # Only keep samples that are in the eval records
    bbox_samples = [s for s in bbox_samples if s["question_id"] in eval_by_qid]

    output_path = out_dir / f"{model_name}_b2_random_causal.jsonl"
    completed_ids, _ = _load_completed_ids(output_path) if resume else (set(), [])
    if not resume and output_path.exists():
        output_path.unlink()

    pending = [s for s in bbox_samples if s["question_id"] not in completed_ids]
    print(f"\n  B2 random region: {len(pending)} pending, {len(completed_ids)} done")

    if not pending:
        print("  All done, skipping.")
        return

    for s in tqdm(pending, desc="B2 random region"):
        try:
            image = Image.open(s["image_path"]).convert("RGB")
        except Exception as e:
            print(f"  Skip {s['question_id']}: {e}")
            continue

        eval_rec = eval_by_qid[s["question_id"]]
        orig_margin = eval_rec["orig_margin"]

        # Generate n_random non-overlapping random regions and ablate each
        random_margins = []
        for _ in range(n_random):
            rand_box = _generate_random_nonoverlapping_box(s["bbox_xyxy"], rng)
            ablated_img = mask_region_ablation(image, rand_box)
            rand_margin, _ = _forward_with_image(
                model, processor, ablated_img, s["original_question"], device
            )
            random_margins.append(round(rand_margin, 4))

        mean_random_margin = sum(random_margins) / len(random_margins)
        random_causal_effect = orig_margin - mean_random_margin

        has_flip = any(p.get("flipped", False) for p in eval_rec.get("paraphrases", []))

        record = {
            "question_id": s["question_id"],
            "orig_margin": orig_margin,
            "random_margins": random_margins,
            "random_margin_mean": round(mean_random_margin, 4),
            "random_causal_effect": round(random_causal_effect, 4),
            "has_flip": has_flip,
        }
        _append_jsonl(output_path, record)


# ---------------------------------------------------------------------------
# Report generation
# ---------------------------------------------------------------------------

def bootstrap_ci(values, n_boot=2000, ci=0.95, seed=42):
    """Compute bootstrap confidence interval for the mean."""
    if not values:
        return 0.0, 0.0, 0.0
    arr = np.array(values)
    rng = np.random.default_rng(seed)
    boot_means = np.array([
        rng.choice(arr, size=len(arr), replace=True).mean()
        for _ in range(n_boot)
    ])
    alpha = (1 - ci) / 2
    lo = float(np.quantile(boot_means, alpha))
    hi = float(np.quantile(boot_means, 1 - alpha))
    return float(arr.mean()), lo, hi


def generate_report(out_dir: Path):
    """Generate causal grounding report from B1 and B2 results."""
    report = {}

    for model_name in ["base", "targeted_lora", "full_lora"]:
        b1_path = out_dir / f"{model_name}_b1_bbox_causal.jsonl"
        b2_path = out_dir / f"{model_name}_b2_random_causal.jsonl"

        if not b1_path.exists():
            continue

        b1_records = []
        with open(b1_path) as f:
            for line in f:
                if line.strip():
                    b1_records.append(json.loads(line))

        b2_records = []
        if b2_path.exists():
            with open(b2_path) as f:
                for line in f:
                    if line.strip():
                        b2_records.append(json.loads(line))
        b2_by_qid = {r["question_id"]: r for r in b2_records}

        # B1: bbox causal effect
        bbox_effects = [r["bbox_causal_effect"] for r in b1_records]
        flip_effects = [r["bbox_causal_effect"] for r in b1_records if r["has_flip"]]
        noflip_effects = [r["bbox_causal_effect"] for r in b1_records if not r["has_flip"]]

        model_report = {
            "n_b1": len(b1_records),
            "bbox_causal_effect": {
                "all": bootstrap_ci(bbox_effects),
                "flip": bootstrap_ci(flip_effects),
                "no_flip": bootstrap_ci(noflip_effects),
                "n_flip": len(flip_effects),
                "n_no_flip": len(noflip_effects),
            },
        }

        # B2: random region causal effect
        if b2_records:
            random_effects = [r["random_causal_effect"] for r in b2_records]
            # Merge with B1 for causal grounding score
            merged = []
            for r in b1_records:
                if r["question_id"] in b2_by_qid:
                    b2r = b2_by_qid[r["question_id"]]
                    merged.append({
                        "bbox_ce": r["bbox_causal_effect"],
                        "random_ce": b2r["random_causal_effect"],
                        "has_flip": r["has_flip"],
                    })

            causal_scores = [m["bbox_ce"] - m["random_ce"] for m in merged]
            flip_scores = [m["bbox_ce"] - m["random_ce"] for m in merged if m["has_flip"]]
            noflip_scores = [m["bbox_ce"] - m["random_ce"] for m in merged if not m["has_flip"]]

            random_flip = [r["random_causal_effect"] for r in b2_records
                           if b2_by_qid.get(r["question_id"], {}).get("has_flip", False)]
            random_noflip = [r["random_causal_effect"] for r in b2_records
                              if not b2_by_qid.get(r["question_id"], {}).get("has_flip", False)]

            # Use b2_records' has_flip field directly
            random_flip = [r["random_causal_effect"] for r in b2_records if r.get("has_flip")]
            random_noflip = [r["random_causal_effect"] for r in b2_records if not r.get("has_flip")]

            model_report["n_b2"] = len(b2_records)
            model_report["random_causal_effect"] = {
                "all": bootstrap_ci(random_effects),
                "flip": bootstrap_ci(random_flip),
                "no_flip": bootstrap_ci(random_noflip),
            }
            model_report["causal_grounding_score"] = {
                "all": bootstrap_ci(causal_scores),
                "flip": bootstrap_ci(flip_scores),
                "no_flip": bootstrap_ci(noflip_scores),
                "n_merged": len(merged),
            }

        report[model_name] = model_report

    report_path = out_dir / "causal_grounding_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Report saved to {report_path}")
    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Causal grounding score (Task B)")
    parser.add_argument("--model", required=True, choices=["base", "targeted_lora", "full_lora"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--b1-only", action="store_true",
                        help="Only run B1 (no GPU needed)")
    parser.add_argument("--report-only", action="store_true",
                        help="Only generate report from existing results")
    parser.add_argument("--n-random", type=int, default=5,
                        help="Number of random regions per sample for B2")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = RESULTS_BASE / "causal_grounding"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        print("Generating report from existing results...")
        report = generate_report(out_dir)
        if report:
            print("\n--- Causal Grounding Report ---")
            print(json.dumps(report, indent=2))
        return

    start_time = time.time()

    # B1: from existing JSONL (no GPU)
    print("\n" + "=" * 60)
    print(f"B1: Bbox Causal Effect ({args.model})")
    print("=" * 60)
    run_b1_from_jsonl(args.model, out_dir)

    if args.b1_only:
        print("\nB1 only mode. Done.")
        generate_report(out_dir)
        return

    # B2: random region causal effect (GPU needed)
    print("\n" + "=" * 60)
    print(f"B2: Random Region Causal Effect ({args.model})")
    print("=" * 60)
    print(f"\nLoading model: {args.model}")
    backend = load_model(args.model, device=args.device)
    model = backend["model"]
    processor = backend["processor"]
    device = _get_device(model)

    run_b2_random_region(
        model, processor, device, args.model, out_dir,
        resume=args.resume,
        n_random=args.n_random,
        seed=args.seed,
    )

    elapsed = time.time() - start_time
    print(f"\nTotal time: {elapsed / 60:.1f} min")

    # Generate report
    print("\n" + "=" * 60)
    print("Generating report...")
    print("=" * 60)
    generate_report(out_dir)


if __name__ == "__main__":
    main()
