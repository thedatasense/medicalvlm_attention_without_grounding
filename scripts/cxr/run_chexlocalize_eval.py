#!/usr/bin/env python3
"""CheXlocalize pixel mask grounding evaluation.

Computes pixel-level grounding metrics (pointing game, pixel AP, AMiM, IoU)
for MedGemma attention maps against radiologist segmentation masks from the
CheXlocalize dataset.

Includes controlled baselines (shuffled masks, random masks) and paired
permutation tests with bootstrap CIs.

Usage:
    # Smoke test (5 samples)
    python scripts/cxr/run_chexlocalize_eval.py scripts/cxr/configs/chexlocalize_smoke.json

    # Full run
    python scripts/cxr/run_chexlocalize_eval.py scripts/cxr/configs/chexlocalize_base.json
"""

import argparse
import json
import sys
import time
from collections import defaultdict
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
    IMAGE_TOKEN_COUNT,
    RESULTS_BASE,
    build_prompt,
    build_run_provenance,
    margin_from_logits,
    set_all_seeds,
)
from scripts.cxr.saliency import get_saliency_map
from scripts.cxr.data_loaders import (
    CHEXLOCALIZE_PATHOLOGIES,
    decode_rle_mask,
    load_chexlocalize,
)
from scripts.cxr.metrics import (
    attention_mass_in_mask,
    bootstrap_ci,
    bootstrap_mean_diff_ci,
    compute_all_pixel_metrics,
    paired_permutation_test,
    validate_pixel_metrics,
)
from scripts.cxr.model_loader import load_model


# ---------------------------------------------------------------------------
# Saliency computation with caching (uses unified saliency module)
# ---------------------------------------------------------------------------

def _saliency_cache_path(cache_dir: Path, sample_id: str, method: str) -> Path:
    """Path for a cached saliency map (.npy)."""
    safe_id = sample_id.replace("/", "_").replace(" ", "_")
    return cache_dir / f"{safe_id}__{method}.npy"


def _get_or_compute_saliency(
    sample: Dict[str, Any],
    model,
    processor,
    device: torch.device,
    method: str,
    cache_dir: Path,
    resolution: int = 224,
) -> Optional[np.ndarray]:
    """Return saliency map from cache or compute it.

    Returns:
        2-D numpy array of shape (resolution, resolution), or None on failure.
    """
    cache_path = _saliency_cache_path(cache_dir, sample["sample_id"], method)
    if cache_path.exists():
        sal = np.load(cache_path)
        if sal.shape == (resolution, resolution):
            return sal

    try:
        image = Image.open(sample["image_path"]).convert("RGB")
    except Exception as e:
        print(f"  Skip {sample['sample_id']}: cannot open image: {e}")
        return None

    # Build question from pathology name
    question = f"Is there {sample['pathology'].lower()} in this image?"
    prompt = build_prompt(question)
    inputs = processor(text=prompt, images=image, return_tensors="pt")
    inputs = {k: v.to(device) for k, v in inputs.items()}

    result = get_saliency_map(model, inputs, method, device=device)
    if result is None:
        return None

    saliency = result.map_224x224

    # Ensure non-negative
    saliency = np.maximum(saliency, 0.0)

    # Cache to disk
    cache_dir.mkdir(parents=True, exist_ok=True)
    np.save(cache_path, saliency)
    return saliency


# ---------------------------------------------------------------------------
# Mask preparation at evaluation resolution
# ---------------------------------------------------------------------------

def _resize_mask(mask: np.ndarray, size: int = 224) -> np.ndarray:
    """Resize a binary mask to (size, size) using nearest-neighbor."""
    from PIL import Image as PILImage
    mask_img = PILImage.fromarray(mask * 255, mode="L")
    mask_resized = mask_img.resize((size, size), PILImage.NEAREST)
    return (np.array(mask_resized) > 127).astype(np.uint8)


# ---------------------------------------------------------------------------
# Controlled baselines
# ---------------------------------------------------------------------------

def _derangement(n: int, rng: np.random.Generator, max_attempts: int = 1000) -> List[int]:
    """Generate a derangement (permutation with no fixed points) of range(n).

    Falls back to simple shuffle if n < 2 or max_attempts exhausted.
    """
    if n < 2:
        return list(range(n))
    for _ in range(max_attempts):
        perm = list(range(n))
        rng.shuffle(perm)
        if all(perm[i] != i for i in range(n)):
            return perm
    # Fallback: just shift by 1
    return [(i + 1) % n for i in range(n)]


def _generate_shuffled_masks(
    samples: List[Dict[str, Any]],
    seed: int = 42,
) -> Dict[str, np.ndarray]:
    """Shuffled-mask baseline: derangement of masks within each pathology.

    Uses a derangement (no fixed points) to guarantee every sample gets
    a different mask, strengthening the shuffled control.

    Returns:
        Dict mapping sample_id -> shuffled mask (at original resolution).
    """
    rng = np.random.default_rng(seed)

    # Group samples by pathology
    by_pathology: Dict[str, List[Dict]] = defaultdict(list)
    for s in samples:
        by_pathology[s["pathology"]].append(s)

    shuffled = {}
    for pathology, path_samples in by_pathology.items():
        masks = [decode_rle_mask(s["mask_rle"]) for s in path_samples]
        indices = _derangement(len(masks), rng)
        for i, s in enumerate(path_samples):
            shuffled[s["sample_id"]] = masks[indices[i]]

    return shuffled


def _generate_random_mask(
    target_area: int, h: int, w: int, rng: np.random.Generator,
) -> np.ndarray:
    """Generate a random rectangular mask with approximately target_area pixels.

    Places a rectangle of matched area at a random position.
    """
    # Pick random aspect ratio between 0.5 and 2.0
    aspect = rng.uniform(0.5, 2.0)
    rect_h = int(np.sqrt(target_area / aspect))
    rect_w = int(target_area / max(rect_h, 1))
    rect_h = max(1, min(rect_h, h))
    rect_w = max(1, min(rect_w, w))

    r0 = rng.integers(0, max(1, h - rect_h))
    c0 = rng.integers(0, max(1, w - rect_w))

    mask = np.zeros((h, w), dtype=np.uint8)
    mask[r0:r0 + rect_h, c0:c0 + rect_w] = 1
    return mask


# ---------------------------------------------------------------------------
# Debug overlay for smoke test
# ---------------------------------------------------------------------------

def _save_debug_overlay(
    image_path: str,
    saliency: np.ndarray,
    mask: np.ndarray,
    output_path: Path,
    pathology: str,
):
    """Save a debug overlay: image + mask contour + saliency heatmap."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    try:
        img = Image.open(image_path).convert("RGB").resize((224, 224))
    except Exception:
        return

    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    # Panel 1: image with mask contour
    axes[0].imshow(img)
    axes[0].contour(mask, levels=[0.5], colors="lime", linewidths=1.5)
    axes[0].set_title(f"Image + GT mask\n({pathology})")
    axes[0].axis("off")

    # Panel 2: saliency heatmap
    axes[1].imshow(saliency, cmap="hot", interpolation="nearest")
    axes[1].contour(mask, levels=[0.5], colors="cyan", linewidths=1.5)
    axes[1].set_title("Attention saliency + mask")
    axes[1].axis("off")

    # Panel 3: overlay
    axes[2].imshow(img, alpha=0.5)
    axes[2].imshow(saliency, cmap="hot", alpha=0.5, interpolation="nearest")
    axes[2].contour(mask, levels=[0.5], colors="lime", linewidths=1.5)
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


# ---------------------------------------------------------------------------
# JSONL I/O
# ---------------------------------------------------------------------------

def _load_completed_ids(jsonl_path: Path) -> Set[str]:
    completed = set()
    if jsonl_path.exists():
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    rec = json.loads(line)
                    completed.add(rec["sample_id"])
    return completed


def _append_jsonl(path: Path, record: Dict):
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record) + "\n")


# ---------------------------------------------------------------------------
# Main evaluation loop
# ---------------------------------------------------------------------------

def _run_single_method(
    method: str,
    model,
    processor,
    device: torch.device,
    samples: List[Dict[str, Any]],
    output_dir: Path,
    model_name: str,
    split: str,
    seed: int,
    n_boot: int,
    n_perm: int,
    is_smoke: bool,
    resolution: int = 224,
) -> Optional[Dict[str, Any]]:
    """Run CheXlocalize evaluation for a single saliency method.

    Returns summary dict or None.
    """
    run_dir = output_dir / f"{model_name}_{split}" / method
    run_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = run_dir / "saliency_cache"
    jsonl_path = run_dir / "per_sample.jsonl"
    debug_dir = run_dir / "debug_overlays"

    # Check for completed samples (resume support)
    completed_ids = _load_completed_ids(jsonl_path)
    pending = [s for s in samples if s["sample_id"] not in completed_ids]
    print(f"\n  [{method}] {len(completed_ids)} already done, {len(pending)} pending")

    # Generate shuffled masks for baselines
    shuffled_masks = _generate_shuffled_masks(samples, seed=seed)
    rng_random = np.random.default_rng(seed + 1)

    # Main evaluation loop
    print(f"  [{method}] Running evaluation...")
    for i, sample in enumerate(tqdm(pending, desc=f"CheXlocalize ({method})")):
        saliency = _get_or_compute_saliency(
            sample, model, processor, device, method, cache_dir, resolution
        )
        if saliency is None:
            continue

        assert saliency.shape == (resolution, resolution), (
            f"Saliency shape mismatch: {saliency.shape}"
        )
        assert not np.any(np.isnan(saliency)), "NaN in saliency map"

        mask_full = decode_rle_mask(sample["mask_rle"])
        mask = _resize_mask(mask_full, resolution)
        assert mask.shape == (resolution, resolution), (
            f"Mask shape mismatch: {mask.shape}"
        )

        true_metrics = compute_all_pixel_metrics(saliency, mask)

        shuffled_full = shuffled_masks[sample["sample_id"]]
        shuffled_resized = _resize_mask(shuffled_full, resolution)
        shuffled_metrics = compute_all_pixel_metrics(saliency, shuffled_resized)

        target_area = int(mask.sum())
        random_mask = _generate_random_mask(target_area, resolution, resolution, rng_random)
        random_metrics = compute_all_pixel_metrics(saliency, random_mask)

        # Random-map baseline: random pixel values against true mask
        random_map = rng_random.random((resolution, resolution)).astype(np.float32)
        random_map_metrics = compute_all_pixel_metrics(random_map, mask)

        # Uniform-map baseline: constant saliency against true mask
        uniform_map = np.ones((resolution, resolution), dtype=np.float32)
        uniform_map_metrics = compute_all_pixel_metrics(uniform_map, mask)

        record = {
            "sample_id": sample["sample_id"],
            "image_key": sample["image_key"],
            "pathology": sample["pathology"],
            "mask_area_pixels": int(mask.sum()),
            "mask_area_fraction": float(mask.sum() / mask.size),
            "true": true_metrics,
            "shuffled": shuffled_metrics,
            "random": random_metrics,
            "random_map": random_map_metrics,
            "uniform_map": uniform_map_metrics,
        }
        _append_jsonl(jsonl_path, record)

        if is_smoke:
            overlay_path = debug_dir / f"{sample['sample_id'].replace(' ', '_')}.png"
            _save_debug_overlay(
                sample["image_path"], saliency, mask, overlay_path, sample["pathology"]
            )

    # -----------------------------------------------------------------------
    # Generate summary statistics
    # -----------------------------------------------------------------------
    print(f"  [{method}] Generating summary...")

    all_records = []
    if jsonl_path.exists():
        with open(jsonl_path) as f:
            for line in f:
                line = line.strip()
                if line:
                    all_records.append(json.loads(line))

    if not all_records:
        print(f"  [{method}] No records. Skipping summary.")
        return None

    print(f"  [{method}] Total records: {len(all_records)}")

    config_for_summary = {
        "model": model_name,
        "split": split,
        "saliency_method": method,
        "n_bootstrap": n_boot,
        "n_permutations": n_perm,
        "provenance": build_run_provenance(seed),
    }

    summary: Dict[str, Any] = {
        "config": config_for_summary,
        "n_samples": len(all_records),
        "pathologies": {},
        "overall": {},
        "warnings": [],
    }

    metric_keys = ["pointing_game_hit", "pixel_ap", "amim", "iou_at_05", "iou_at_10", "iou_at_20"]

    by_pathology: Dict[str, List[Dict]] = defaultdict(list)
    for r in all_records:
        by_pathology[r["pathology"]].append(r)

    for pathology in CHEXLOCALIZE_PATHOLOGIES:
        recs = by_pathology.get(pathology, [])
        if not recs:
            continue

        path_summary: Dict[str, Any] = {"n": len(recs)}

        baseline_keys = ["true", "shuffled", "random", "random_map", "uniform_map"]
        for mk in metric_keys:
            for bk in baseline_keys:
                vals = [r[bk][mk] for r in recs
                        if bk in r and not np.isnan(r[bk].get(mk, float("nan")))]
                if vals:
                    mean, lo, hi = bootstrap_ci(vals, n_boot=n_boot, seed=seed)
                    path_summary[f"{bk}_{mk}"] = {"mean": round(mean, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6)}

        true_amim = [r["true"]["amim"] for r in recs]
        shuf_amim = [r["shuffled"]["amim"] for r in recs]
        if len(true_amim) == len(shuf_amim) and len(true_amim) >= 2:
            p_val = paired_permutation_test(true_amim, shuf_amim, n_permutations=n_perm, seed=seed)
            diff_mean, diff_lo, diff_hi = bootstrap_mean_diff_ci(
                true_amim, shuf_amim, n_boot=n_boot, seed=seed
            )
            path_summary["amim_vs_shuffled"] = {
                "p_value": round(p_val, 6),
                "mean_diff": round(diff_mean, 6),
                "ci_lo": round(diff_lo, 6),
                "ci_hi": round(diff_hi, 6),
            }

        for mk in metric_keys:
            true_key = f"true_{mk}"
            for ctrl_name in ["random", "random_map", "uniform_map"]:
                ctrl_key = f"{ctrl_name}_{mk}"
                if true_key in path_summary and ctrl_key in path_summary:
                    if path_summary[true_key]["mean"] < path_summary[ctrl_key]["mean"]:
                        warning = (
                            f"WARNING: {pathology} true saliency underperforms "
                            f"{ctrl_name} on {mk}: "
                            f"{path_summary[true_key]['mean']:.4f} < "
                            f"{path_summary[ctrl_key]['mean']:.4f}"
                        )
                        print(f"  {warning}")
                        summary["warnings"].append(warning)

        summary["pathologies"][pathology] = path_summary

    # Overall
    overall: Dict[str, Any] = {"n": len(all_records)}
    baseline_keys_overall = ["true", "shuffled", "random", "random_map", "uniform_map"]
    for mk in metric_keys:
        for bk in baseline_keys_overall:
            vals = [r[bk][mk] for r in all_records
                    if bk in r and not np.isnan(r[bk].get(mk, float("nan")))]
            if vals:
                mean, lo, hi = bootstrap_ci(vals, n_boot=n_boot, seed=seed)
                overall[f"{bk}_{mk}"] = {"mean": round(mean, 6), "ci_lo": round(lo, 6), "ci_hi": round(hi, 6)}

    all_true_amim = [r["true"]["amim"] for r in all_records]
    all_shuf_amim = [r["shuffled"]["amim"] for r in all_records]
    if len(all_true_amim) == len(all_shuf_amim) and len(all_true_amim) >= 2:
        p_val = paired_permutation_test(all_true_amim, all_shuf_amim, n_permutations=n_perm, seed=seed)
        diff_mean, diff_lo, diff_hi = bootstrap_mean_diff_ci(
            all_true_amim, all_shuf_amim, n_boot=n_boot, seed=seed
        )
        overall["amim_vs_shuffled"] = {
            "p_value": round(p_val, 6),
            "mean_diff": round(diff_mean, 6),
            "ci_lo": round(diff_lo, 6),
            "ci_hi": round(diff_hi, 6),
        }

    summary["overall"] = overall

    sanity_passed = True
    if all_records:
        shuf_pg = np.mean([r["shuffled"]["pointing_game_hit"] for r in all_records])
        rand_pg = np.mean([r["random"]["pointing_game_hit"] for r in all_records])
        true_amim_mean = np.mean([r["true"]["amim"] for r in all_records])
        shuf_amim_mean = np.mean([r["shuffled"]["amim"] for r in all_records])

        # Check random-map and uniform-map baselines if present
        rmap_amim_vals = [r["random_map"]["amim"] for r in all_records if "random_map" in r]
        umap_amim_vals = [r["uniform_map"]["amim"] for r in all_records if "uniform_map" in r]
        rmap_amim_mean = float(np.mean(rmap_amim_vals)) if rmap_amim_vals else None
        umap_amim_mean = float(np.mean(umap_amim_vals)) if umap_amim_vals else None

        summary["validation"] = {
            "shuffled_pointing_game": round(float(shuf_pg), 4),
            "random_pointing_game": round(float(rand_pg), 4),
            "true_amim_mean": round(float(true_amim_mean), 4),
            "shuffled_amim_mean": round(float(shuf_amim_mean), 4),
            "shuffled_amim_lower_than_true": bool(shuf_amim_mean < true_amim_mean),
        }
        if rmap_amim_mean is not None:
            summary["validation"]["random_map_amim_mean"] = round(rmap_amim_mean, 4)
        if umap_amim_mean is not None:
            summary["validation"]["uniform_map_amim_mean"] = round(umap_amim_mean, 4)

        if not (shuf_amim_mean < true_amim_mean):
            msg = "SANITY FAIL: shuffled AMiM is not lower than true AMiM"
            print(f"  {msg}")
            summary["warnings"].append(msg)
            sanity_passed = False

        if rmap_amim_mean is not None and true_amim_mean < rmap_amim_mean:
            msg = "SANITY FAIL: true AMiM is lower than random-map AMiM"
            print(f"  {msg}")
            summary["warnings"].append(msg)
            sanity_passed = False

    summary["sanity_passed"] = sanity_passed

    summary_path = run_dir / "summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"  [{method}] Summary saved to {summary_path}")

    # Print key results
    print(f"\n  [{method}] KEY RESULTS")
    if "overall" in summary and summary["overall"]:
        ov = summary["overall"]
        for mk in metric_keys:
            parts = []
            for bk in ["true", "shuffled", "random", "random_map", "uniform_map"]:
                bk_key = f"{bk}_{mk}"
                if bk_key in ov:
                    parts.append(f"{bk}={ov[bk_key]['mean']:.4f}")
            if parts:
                print(f"    {mk:25s}: {', '.join(parts)}")

        if "amim_vs_shuffled" in ov:
            avs = ov["amim_vs_shuffled"]
            print(f"\n    AMiM true vs shuffled:")
            print(f"      mean diff = {avs['mean_diff']:.4f} "
                  f"[{avs['ci_lo']:.4f}, {avs['ci_hi']:.4f}]")
            print(f"      p-value   = {avs['p_value']:.4f}")

    if summary.get("warnings"):
        print(f"\n    WARNINGS ({len(summary['warnings'])}):")
        for w in summary["warnings"]:
            print(f"      - {w}")

    return summary


def run_evaluation(config: Dict[str, Any]):
    """Run CheXlocalize grounding evaluation from config dict."""
    start_time = time.time()

    dataset_root = config["dataset_root"]
    split = config.get("split", "val")
    model_name = config["model"]
    output_dir = Path(config["output_dir"])
    max_samples = config.get("max_samples")
    seed = config.get("seed", 42)
    device_str = config.get("device", "cuda")
    n_boot = config.get("n_bootstrap", 2000)
    n_perm = config.get("n_permutations", 10000)
    resolution = 224
    is_smoke = max_samples is not None and max_samples <= 10

    set_all_seeds(seed)

    # Parse saliency methods (backward-compatible with singular key)
    methods = config.get("saliency_methods")
    if methods is None:
        legacy = config.get("saliency_method", "raw_attention_mean")
        # Map old name "attention" to new canonical name
        if legacy == "attention":
            legacy = "raw_attention_mean"
        methods = [legacy]

    # Validate pixel metric implementations
    print("Validating pixel metric implementations...")
    validate_pixel_metrics()

    # Load data
    print(f"\nLoading CheXlocalize ({split}) from {dataset_root}...")
    samples = load_chexlocalize(
        dataset_root=dataset_root,
        split=split,
        max_samples=max_samples,
        seed=seed,
        require_positive_mask=True,
    )
    print(f"  Loaded {len(samples)} samples with positive masks")

    if not samples:
        print("No samples loaded. Exiting.")
        return

    # Print pathology distribution
    path_counts = defaultdict(int)
    for s in samples:
        path_counts[s["pathology"]] += 1
    print("  Pathology distribution:")
    for p in CHEXLOCALIZE_PATHOLOGIES:
        if path_counts[p] > 0:
            print(f"    {p}: {path_counts[p]}")

    # Load model
    print(f"\nLoading model: {model_name}")
    backend = load_model(model_name, device=device_str)
    model = backend["model"]
    processor = backend["processor"]
    dev = next(model.parameters()).device

    # Enable eager attention (needed for raw_attention_mean and attention_rollout;
    # harmless for grad_token_attrib which passes output_attentions=False)
    print("Switching to eager attention...")
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")
    elif hasattr(model, "base_model"):
        model.base_model.set_attn_implementation("eager")

    # Run each saliency method
    all_summaries = {}
    any_sanity_failure = False
    for method in methods:
        print("\n" + "=" * 70)
        print(f"SALIENCY METHOD: {method}")
        print("=" * 70)
        summary = _run_single_method(
            method=method,
            model=model,
            processor=processor,
            device=dev,
            samples=samples,
            output_dir=output_dir,
            model_name=model_name,
            split=split,
            seed=seed,
            n_boot=n_boot,
            n_perm=n_perm,
            is_smoke=is_smoke,
            resolution=resolution,
        )
        if summary is not None:
            all_summaries[method] = summary
            if not summary.get("sanity_passed", True):
                any_sanity_failure = True
                print(f"\n  SANITY FAILURE for method: {method}")

    elapsed = time.time() - start_time
    print(f"\nTotal time ({len(methods)} methods): {elapsed / 60:.1f} min")

    if any_sanity_failure:
        print("\nERROR: One or more saliency methods failed sanity checks.")
        print("Review warnings in summary.json before using these results.")
        sys.exit(1)

    return all_summaries


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(
        description="CheXlocalize pixel mask grounding evaluation"
    )
    parser.add_argument(
        "config",
        help="Path to JSON config file",
    )
    args = parser.parse_args()

    config_path = Path(args.config)
    if not config_path.exists():
        print(f"Config file not found: {config_path}")
        sys.exit(1)

    with open(config_path) as f:
        config = json.load(f)

    print(f"Config: {json.dumps(config, indent=2)}")
    run_evaluation(config)


if __name__ == "__main__":
    main()
