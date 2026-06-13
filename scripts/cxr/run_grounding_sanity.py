#!/usr/bin/env python3
"""Grounding sanity suite: additional controls for the 'attention at chance' finding.

A1: For each PadChest bbox sample across all 3 models, compute attention overlap for:
    - True box (from _forward_with_attention)
    - 5 shifted boxes (30% shift in random direction)
    - 5 random far boxes (non-overlapping with true, same size)
    - 5 random sized boxes (sampled from empirical bbox size distribution)

A2: Layer sweep (base model only): recompute attention grids using different
    layer groups and compare true vs shifted coverage.

GPU required: attention grids are NOT stored in JSONL, so we need to rerun
_forward_with_attention() for each sample.

Usage:
    python scripts/cxr/run_grounding_sanity.py --model base --device cuda
    python scripts/cxr/run_grounding_sanity.py --model base --device cuda --resume
    python scripts/cxr/run_grounding_sanity.py --model base --device cuda --layer-sweep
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
    ATTN_GRID_SIZE,
    ATTN_LAYERS,
    DEFAULT_SALIENCY_METHODS,
    IMAGE_SOFT_TOKEN_ID,
    IMAGE_TOKEN_COUNT,
    RESULTS_BASE,
    build_prompt,
    margin_from_logits,
    prediction_from_margin,
)
from scripts.cxr.data_loaders import load_padchest_flipbank
from scripts.cxr.model_loader import load_model
from scripts.cxr.saliency import get_saliency_map


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _get_device(model):
    return next(model.parameters()).device


def _forward_with_saliency(model, processor, image, question, device, method,
                            method_config=None):
    """Forward pass with saliency computation via unified interface.

    Returns (margin, pred, attn_grid_16x16_tensor) — attn_grid is a torch
    tensor on *device* for compatibility with _compute_bbox_overlap.
    """
    prompt = build_prompt(question)
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    result = get_saliency_map(model, inputs, method, method_config, device)
    if result is None:
        return None, None, None

    # Extract margin from metadata (avoids a second forward pass)
    logits_last = result.metadata.get("logits_last")
    if logits_last is not None:
        margin = margin_from_logits(logits_last)
    else:
        # Fallback: quick no-grad forward for logits only
        with torch.no_grad():
            out = model(**inputs, output_attentions=False, use_cache=False, return_dict=True)
        margin = margin_from_logits(out.logits[0, -1, :])

    pred = prediction_from_margin(margin)
    attn_grid = torch.from_numpy(result.grid_16x16).to(device)
    return margin, pred, attn_grid


def _extract_attention_grid(attentions, input_ids, device, layer_list=None):
    """Extract 16x16 attention grid from last text token to image tokens.

    Kept for backward compatibility with layer sweep (A2) which needs to
    re-extract grids from pre-computed attentions using different layer lists.
    """
    if attentions is None:
        return None

    if layer_list is None:
        layer_list = ATTN_LAYERS

    ids = input_ids[0] if input_ids.ndim > 1 else input_ids
    image_mask = ids == IMAGE_SOFT_TOKEN_ID
    image_positions = image_mask.nonzero(as_tuple=True)[0]

    if len(image_positions) != IMAGE_TOKEN_COUNT:
        return None

    img_start = image_positions[0].item()
    img_end = image_positions[-1].item() + 1
    last_pos = ids.shape[0] - 1

    grid_sum = torch.zeros(IMAGE_TOKEN_COUNT, device=device, dtype=torch.float32)
    num_layers_used = 0

    for layer_idx in layer_list:
        if layer_idx >= len(attentions):
            continue
        attn = attentions[layer_idx]
        attn_to_img = attn[0, :, last_pos, img_start:img_end]
        attn_avg = attn_to_img.float().mean(dim=0)
        grid_sum += attn_avg
        num_layers_used += 1

    if num_layers_used == 0:
        return None

    grid = grid_sum / num_layers_used
    grid_total = grid.sum()
    if grid_total > 0:
        grid = grid / grid_total

    return grid.reshape(ATTN_GRID_SIZE, ATTN_GRID_SIZE)


def _forward_with_all_attentions(model, processor, image, question, device):
    """Forward pass returning raw attentions (for layer sweep reuse).

    Returns (margin, pred, attentions_tuple, input_ids).
    """
    prompt = build_prompt(question)
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    with torch.no_grad():
        out = model(
            **inputs,
            output_attentions=True,
            use_cache=False,
            return_dict=True,
        )

    logits_last = out.logits[0, -1, :]
    margin = margin_from_logits(logits_last)
    pred = prediction_from_margin(margin)
    return margin, pred, out.attentions, inputs["input_ids"]


def _compute_bbox_overlap(attn_grid, bbox_xyxy, device, upsample_size=224):
    """Compute coverage and precision of attention vs bbox."""
    grid_4d = attn_grid.unsqueeze(0).unsqueeze(0).float()
    upsampled = torch.nn.functional.interpolate(
        grid_4d, size=(upsample_size, upsample_size), mode="bilinear", align_corners=False
    ).squeeze()

    threshold = torch.quantile(upsampled.flatten(), 0.9)
    mask_a = upsampled >= threshold

    mask_b = torch.zeros(upsample_size, upsample_size, dtype=torch.bool, device=device)
    for box in bbox_xyxy:
        x1, y1, x2, y2 = box
        c1 = max(0, int(x1 * upsample_size))
        r1 = max(0, int(y1 * upsample_size))
        c2 = min(upsample_size, int(x2 * upsample_size) + 1)
        r2 = min(upsample_size, int(y2 * upsample_size) + 1)
        mask_b[r1:r2, c1:c2] = True

    intersection = (mask_a & mask_b).sum().item()
    area_a = mask_a.sum().item()
    area_b = mask_b.sum().item()

    return {
        "coverage": intersection / area_b if area_b > 0 else 0.0,
        "precision": intersection / area_a if area_a > 0 else 0.0,
    }


# ---------------------------------------------------------------------------
# Random box generation
# ---------------------------------------------------------------------------

def _generate_shifted_boxes(bbox_xyxy, rng, n=5, shift_frac=0.3):
    """Generate n shifted bounding boxes (random direction, 30% shift)."""
    results = []
    for _ in range(n):
        angle = rng.uniform(0, 2 * math.pi)
        shifted = []
        for box in bbox_xyxy:
            x1, y1, x2, y2 = box
            bw, bh = x2 - x1, y2 - y1
            dx = bw * shift_frac * math.cos(angle)
            dy = bh * shift_frac * math.sin(angle)
            shifted.append([
                max(0.0, min(1.0, x1 + dx)),
                max(0.0, min(1.0, y1 + dy)),
                max(0.0, min(1.0, x2 + dx)),
                max(0.0, min(1.0, y2 + dy)),
            ])
        results.append(shifted)
    return results


def _boxes_overlap(box_a, box_b):
    """Check if two [x1,y1,x2,y2] boxes overlap."""
    return not (box_a[2] <= box_b[0] or box_a[0] >= box_b[2] or
                box_a[3] <= box_b[1] or box_a[1] >= box_b[3])


def _generate_random_far_boxes(bbox_xyxy, rng, n=5, max_attempts=100):
    """Generate n random boxes of the same size that do NOT overlap the true box."""
    results = []
    # Use the first bbox for size reference
    ref = bbox_xyxy[0]
    bw = ref[2] - ref[0]
    bh = ref[3] - ref[1]

    for _ in range(n):
        for _ in range(max_attempts):
            x1 = rng.uniform(0, max(0.001, 1.0 - bw))
            y1 = rng.uniform(0, max(0.001, 1.0 - bh))
            candidate = [x1, y1, min(1.0, x1 + bw), min(1.0, y1 + bh)]
            # Check no overlap with any true box
            if not any(_boxes_overlap(candidate, tb) for tb in bbox_xyxy):
                results.append([candidate])
                break
        else:
            # Fallback: just place it somewhere random even if overlapping
            x1 = rng.uniform(0, max(0.001, 1.0 - bw))
            y1 = rng.uniform(0, max(0.001, 1.0 - bh))
            results.append([[x1, y1, min(1.0, x1 + bw), min(1.0, y1 + bh)]])

    return results


def _generate_random_sized_boxes(all_bbox_sizes, rng, n=5):
    """Generate n random boxes with size sampled from empirical distribution."""
    results = []
    for _ in range(n):
        # Sample a random size from the empirical distribution
        bw, bh = rng.choice(all_bbox_sizes)
        x1 = rng.uniform(0, max(0.001, 1.0 - bw))
        y1 = rng.uniform(0, max(0.001, 1.0 - bh))
        results.append([[x1, y1, min(1.0, x1 + bw), min(1.0, y1 + bh)]])
    return results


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


# ---------------------------------------------------------------------------
# A1: Bbox control conditions
# ---------------------------------------------------------------------------

def run_bbox_controls(model, processor, device, samples, output_path, resume,
                      method="raw_attention_mean", seed=42):
    """Run A1: true, shifted, random-far, random-sized box comparisons."""
    rng = random.Random(seed)

    # Compute empirical bbox size distribution
    all_bbox_sizes = []
    for s in samples:
        if s.get("bbox_xyxy"):
            for box in s["bbox_xyxy"]:
                bw = box[2] - box[0]
                bh = box[3] - box[1]
                if bw > 0 and bh > 0:
                    all_bbox_sizes.append((bw, bh))

    completed_ids, _ = _load_completed_ids(output_path) if resume else (set(), [])
    if not resume and output_path.exists():
        output_path.unlink()

    pending = [s for s in samples if s["question_id"] not in completed_ids
               and s.get("has_bbox") and s.get("bbox_xyxy")]
    print(f"\n  A1 bbox controls ({method}): {len(pending)} pending, {len(completed_ids)} done")

    if not pending:
        print("  All done, skipping.")
        return

    for s in tqdm(pending, desc=f"A1 bbox ({method})"):
        try:
            image = Image.open(s["image_path"]).convert("RGB")
        except Exception as e:
            print(f"  Skip {s['question_id']}: {e}")
            continue

        # Get saliency grid via unified interface
        _, _, attn_grid = _forward_with_saliency(
            model, processor, image, s["original_question"], device, method
        )
        if attn_grid is None:
            continue

        # True box
        true_ov = _compute_bbox_overlap(attn_grid, s["bbox_xyxy"], device)

        # Shifted boxes
        shifted_boxes_list = _generate_shifted_boxes(s["bbox_xyxy"], rng)
        shifted_covs = []
        shifted_precs = []
        for sb in shifted_boxes_list:
            ov = _compute_bbox_overlap(attn_grid, sb, device)
            shifted_covs.append(ov["coverage"])
            shifted_precs.append(ov["precision"])

        # Random far boxes
        far_boxes_list = _generate_random_far_boxes(s["bbox_xyxy"], rng)
        far_covs = []
        far_precs = []
        for fb in far_boxes_list:
            ov = _compute_bbox_overlap(attn_grid, fb, device)
            far_covs.append(ov["coverage"])
            far_precs.append(ov["precision"])

        # Random sized boxes
        rsized_boxes_list = _generate_random_sized_boxes(all_bbox_sizes, rng)
        rsized_covs = []
        rsized_precs = []
        for rb in rsized_boxes_list:
            ov = _compute_bbox_overlap(attn_grid, rb, device)
            rsized_covs.append(ov["coverage"])
            rsized_precs.append(ov["precision"])

        record = {
            "question_id": s["question_id"],
            "saliency_method": method,
            "true_coverage": round(true_ov["coverage"], 6),
            "true_precision": round(true_ov["precision"], 6),
            "shifted_coverages": [round(v, 6) for v in shifted_covs],
            "shifted_precisions": [round(v, 6) for v in shifted_precs],
            "shifted_coverage_mean": round(sum(shifted_covs) / len(shifted_covs), 6),
            "shifted_precision_mean": round(sum(shifted_precs) / len(shifted_precs), 6),
            "far_coverages": [round(v, 6) for v in far_covs],
            "far_precisions": [round(v, 6) for v in far_precs],
            "far_coverage_mean": round(sum(far_covs) / len(far_covs), 6),
            "far_precision_mean": round(sum(far_precs) / len(far_precs), 6),
            "rsized_coverages": [round(v, 6) for v in rsized_covs],
            "rsized_precisions": [round(v, 6) for v in rsized_precs],
            "rsized_coverage_mean": round(sum(rsized_covs) / len(rsized_covs), 6),
            "rsized_precision_mean": round(sum(rsized_precs) / len(rsized_precs), 6),
        }
        _append_jsonl(output_path, record)


# ---------------------------------------------------------------------------
# A2: Layer sweep (base model only)
# ---------------------------------------------------------------------------

LAYER_GROUPS = {
    "early_2_8": list(range(2, 9)),
    "mid_10_16": list(range(10, 17)),
    "late_18_26": list(range(18, 27)),
    "default_10_20": list(range(10, 21)),
    "layer_10": [10],
    "layer_14": [14],
    "layer_17": [17],
    "layer_20": [20],
    "layer_24": [24],
}


def run_layer_sweep(model, processor, device, samples, output_path, resume, seed=42):
    """Run A2: layer sweep on base model, comparing true vs shifted coverage per layer group."""
    rng = random.Random(seed)

    completed_ids, _ = _load_completed_ids(output_path) if resume else (set(), [])
    if not resume and output_path.exists():
        output_path.unlink()

    pending = [s for s in samples if s["question_id"] not in completed_ids
               and s.get("has_bbox") and s.get("bbox_xyxy")]
    print(f"\n  A2 layer sweep: {len(pending)} pending, {len(completed_ids)} done")

    if not pending:
        print("  All done, skipping.")
        return

    for s in tqdm(pending, desc="A2 layer sweep"):
        try:
            image = Image.open(s["image_path"]).convert("RGB")
        except Exception as e:
            print(f"  Skip {s['question_id']}: {e}")
            continue

        # Run forward once, capture all attentions
        _, _, attentions, input_ids = _forward_with_all_attentions(
            model, processor, image, s["original_question"], device
        )
        if attentions is None:
            continue

        # Generate shifted boxes for this sample
        shifted_boxes_list = _generate_shifted_boxes(s["bbox_xyxy"], rng, n=5)

        record = {"question_id": s["question_id"]}

        for group_name, layer_list in LAYER_GROUPS.items():
            attn_grid = _extract_attention_grid(attentions, input_ids, device, layer_list)
            if attn_grid is None:
                record[f"{group_name}_true_coverage"] = None
                record[f"{group_name}_shifted_coverage"] = None
                continue

            true_ov = _compute_bbox_overlap(attn_grid, s["bbox_xyxy"], device)
            shifted_covs = []
            for sb in shifted_boxes_list:
                ov = _compute_bbox_overlap(attn_grid, sb, device)
                shifted_covs.append(ov["coverage"])

            record[f"{group_name}_true_coverage"] = round(true_ov["coverage"], 6)
            record[f"{group_name}_shifted_coverage"] = round(
                sum(shifted_covs) / len(shifted_covs), 6
            )

        _append_jsonl(output_path, record)


# ---------------------------------------------------------------------------
# Summary / report generation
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


def generate_report(out_dir: Path, methods=None):
    """Read grounding sanity JSONL files and generate summary JSON."""
    if methods is None:
        methods = ["raw_attention_mean"]
    report = {}

    # A1: Bbox controls (per model × per method)
    for model_name in ["base", "targeted_lora", "full_lora"]:
        for method in methods:
            jsonl_path = out_dir / f"{model_name}_{method}_bbox_controls.jsonl"
            # Also try legacy naming (no method suffix)
            if not jsonl_path.exists() and method == "raw_attention_mean":
                jsonl_path = out_dir / f"{model_name}_bbox_controls.jsonl"
            if not jsonl_path.exists():
                continue
            records = []
            with open(jsonl_path) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        records.append(json.loads(line))

            if not records:
                continue

            true_covs = [r["true_coverage"] for r in records]
            true_precs = [r["true_precision"] for r in records]
            shifted_covs = [r["shifted_coverage_mean"] for r in records]
            shifted_precs = [r["shifted_precision_mean"] for r in records]
            far_covs = [r["far_coverage_mean"] for r in records]
            far_precs = [r["far_precision_mean"] for r in records]
            rsized_covs = [r["rsized_coverage_mean"] for r in records]
            rsized_precs = [r["rsized_precision_mean"] for r in records]

            model_report = {
                "n": len(records),
                "saliency_method": method,
                "true_box": {
                    "coverage": bootstrap_ci(true_covs),
                    "precision": bootstrap_ci(true_precs),
                },
                "shifted": {
                    "coverage": bootstrap_ci(shifted_covs),
                    "precision": bootstrap_ci(shifted_precs),
                },
                "random_far": {
                    "coverage": bootstrap_ci(far_covs),
                    "precision": bootstrap_ci(far_precs),
                },
                "random_sized": {
                    "coverage": bootstrap_ci(rsized_covs),
                    "precision": bootstrap_ci(rsized_precs),
                },
            }
            report[f"bbox_controls_{model_name}_{method}"] = model_report

    # A2: Layer sweep
    jsonl_path = out_dir / "base_layer_sweep.jsonl"
    if jsonl_path.exists():
        records = []
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    records.append(json.loads(line))

        if records:
            layer_report = {"n": len(records)}
            for group_name in LAYER_GROUPS:
                true_key = f"{group_name}_true_coverage"
                shifted_key = f"{group_name}_shifted_coverage"
                true_vals = [r[true_key] for r in records if r.get(true_key) is not None]
                shifted_vals = [r[shifted_key] for r in records if r.get(shifted_key) is not None]
                if true_vals and shifted_vals:
                    t_mean, t_lo, t_hi = bootstrap_ci(true_vals)
                    s_mean, s_lo, s_hi = bootstrap_ci(shifted_vals)
                    layer_report[group_name] = {
                        "true_coverage": (t_mean, t_lo, t_hi),
                        "shifted_coverage": (s_mean, s_lo, s_hi),
                        "true_gt_shifted": t_mean > s_mean,
                    }
            report["layer_sweep"] = layer_report

    # Save report
    report_path = out_dir / "grounding_sanity_report.json"
    with open(report_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Report saved to {report_path}")
    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Grounding sanity suite (Task A)")
    parser.add_argument("--model", required=True, choices=["base", "targeted_lora", "full_lora"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--methods", nargs="+", default=["raw_attention_mean"],
                        choices=DEFAULT_SALIENCY_METHODS,
                        help="Saliency methods to evaluate (default: raw_attention_mean)")
    parser.add_argument("--layer-sweep", action="store_true",
                        help="Run layer sweep (A2, base model only)")
    parser.add_argument("--report-only", action="store_true",
                        help="Only generate report from existing JSONL (no GPU)")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--max-samples", type=int, default=None)
    args = parser.parse_args()

    out_dir = RESULTS_BASE / "grounding_sanity"
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.report_only:
        print("Generating report from existing results...")
        report = generate_report(out_dir, methods=args.methods)
        if report:
            print("\n--- Grounding Sanity Report ---")
            print(json.dumps(report, indent=2))
        return

    start_time = time.time()

    # Load data
    print("Loading PadChest data...")
    samples = load_padchest_flipbank()
    bbox_samples = [s for s in samples if s.get("has_bbox") and s.get("bbox_xyxy")]
    if args.max_samples and args.max_samples < len(bbox_samples):
        rng = random.Random(args.seed)
        bbox_samples = rng.sample(bbox_samples, args.max_samples)
    print(f"  PadChest bbox samples: {len(bbox_samples)}")

    # Load model
    print(f"\nLoading model: {args.model}")
    backend = load_model(args.model, device=args.device)
    model = backend["model"]
    processor = backend["processor"]
    device = _get_device(model)

    # Enable eager attention (needed for attention-based methods;
    # harmless for grad_token_attrib)
    print("Switching to eager attention...")
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")
    elif hasattr(model, "base_model"):
        model.base_model.set_attn_implementation("eager")

    # A1: Bbox controls — run for each saliency method
    for method in args.methods:
        print("\n" + "=" * 60)
        print(f"A1: Bbox Controls ({args.model}, {method})")
        print("=" * 60)
        run_bbox_controls(
            model, processor, device, bbox_samples,
            output_path=out_dir / f"{args.model}_{method}_bbox_controls.jsonl",
            resume=args.resume,
            method=method,
            seed=args.seed,
        )

    # A2: Layer sweep (base model only, attention-only — not per-method)
    if args.layer_sweep:
        if args.model != "base":
            print("\nWARNING: Layer sweep is only for base model. Skipping.")
        else:
            print("\n" + "=" * 60)
            print("A2: Layer Sweep (base model)")
            print("=" * 60)
            run_layer_sweep(
                model, processor, device, bbox_samples,
                output_path=out_dir / "base_layer_sweep.jsonl",
                resume=args.resume,
                seed=args.seed,
            )

    elapsed = time.time() - start_time
    print(f"\nTotal time: {elapsed / 60:.1f} min")

    # Generate report
    print("\n" + "=" * 60)
    print("Generating report...")
    print("=" * 60)
    generate_report(out_dir, methods=args.methods)


if __name__ == "__main__":
    main()
