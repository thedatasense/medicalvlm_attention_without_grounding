#!/usr/bin/env python3
"""Adebayo-inspired sanity checks for saliency methods.

A. Parameter Randomisation Test (grad_token_attrib only):
   Randomise the vision projection layer weights and compare saliency maps
   to originals via Spearman rank correlation.  A method that genuinely
   depends on model parameters should decorrelate (rho -> 0).

B. Saliency Shuffling Test (all methods):
   Permute saliency maps across samples and confirm that bbox grounding
   coverage drops significantly.

Usage:
    python scripts/cxr/run_saliency_sanity.py --model base --device cuda
    python scripts/cxr/run_saliency_sanity.py --model base --test param_rand
    python scripts/cxr/run_saliency_sanity.py --model base --test saliency_shuffle
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch
from PIL import Image
from scipy.stats import spearmanr
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.cxr.constants import (
    DEFAULT_SALIENCY_METHODS,
    RESULTS_BASE,
    build_prompt,
)
from scripts.cxr.data_loaders import load_padchest_flipbank
from scripts.cxr.metrics import bootstrap_ci, paired_permutation_test
from scripts.cxr.model_loader import load_model
from scripts.cxr.saliency import SaliencyResult, _get_underlying_model, get_saliency_map


# ---------------------------------------------------------------------------
# Shared bbox overlap (simplified from run_grounding_sanity.py)
# ---------------------------------------------------------------------------

def _bbox_coverage(saliency_grid: np.ndarray, bbox_xyxy: list, size: int = 224) -> float:
    """Compute fraction of bbox covered by top-10% attention."""
    t = torch.from_numpy(saliency_grid).float().unsqueeze(0).unsqueeze(0)
    up = torch.nn.functional.interpolate(t, size=(size, size), mode="bilinear",
                                         align_corners=False).squeeze().numpy()
    threshold = np.quantile(up.ravel(), 0.9)
    mask_a = up >= threshold

    mask_b = np.zeros((size, size), dtype=bool)
    for box in bbox_xyxy:
        x1, y1, x2, y2 = box
        c1 = max(0, int(x1 * size))
        r1 = max(0, int(y1 * size))
        c2 = min(size, int(x2 * size) + 1)
        r2 = min(size, int(y2 * size) + 1)
        mask_b[r1:r2, c1:c2] = True

    area_b = mask_b.sum()
    if area_b == 0:
        return 0.0
    intersection = (mask_a & mask_b).sum()
    return float(intersection / area_b)


# ---------------------------------------------------------------------------
# A. Parameter Randomisation Test
# ---------------------------------------------------------------------------

def run_parameter_randomisation(
    model, processor, device, samples, output_dir: Path,
    n_samples: int = 20, seed: int = 42,
) -> Dict:
    """Randomise vision projector weights and measure saliency decorrelation.

    Returns dict with per-sample Spearman rho and summary statistics.
    """
    print(f"\n{'=' * 60}")
    print("A. Parameter Randomisation Test (grad_token_attrib)")
    print(f"{'=' * 60}")

    underlying = _get_underlying_model(model)
    projector = underlying.multi_modal_projector

    rng = random.Random(seed)
    subset = rng.sample(samples, min(n_samples, len(samples)))

    # Step 1: Compute saliency with original weights
    print(f"  Computing original saliency for {len(subset)} samples...")
    original_maps = []
    valid_samples = []
    for s in tqdm(subset, desc="Original"):
        try:
            image = Image.open(s["image_path"]).convert("RGB")
        except Exception:
            continue
        prompt = build_prompt(s["original_question"])
        inputs = processor(text=prompt, images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        result = get_saliency_map(model, inputs, "grad_token_attrib", device=device)
        if result is not None:
            original_maps.append(result.grid_16x16.ravel())
            valid_samples.append(s)

    print(f"  Got {len(original_maps)} valid original maps")

    # Step 2: Save and randomise projector weights
    print("  Randomising projector weights...")
    original_state = {k: v.clone() for k, v in projector.state_dict().items()}

    with torch.no_grad():
        for param in projector.parameters():
            if param.ndim >= 2:
                torch.nn.init.xavier_uniform_(param)
            else:
                torch.nn.init.zeros_(param)

    # Step 3: Compute saliency with randomised weights
    print("  Computing randomised saliency...")
    randomised_maps = []
    for s in tqdm(valid_samples, desc="Randomised"):
        image = Image.open(s["image_path"]).convert("RGB")
        prompt = build_prompt(s["original_question"])
        inputs = processor(text=prompt, images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        result = get_saliency_map(model, inputs, "grad_token_attrib", device=device)
        if result is not None:
            randomised_maps.append(result.grid_16x16.ravel())
        else:
            randomised_maps.append(np.zeros(256))

    # Step 4: Restore original weights
    print("  Restoring original weights...")
    projector.load_state_dict(original_state)

    # Step 5: Compute per-sample Spearman correlation
    rhos = []
    for orig, rand in zip(original_maps, randomised_maps):
        if np.std(orig) < 1e-12 or np.std(rand) < 1e-12:
            rhos.append(0.0)
        else:
            rho, _ = spearmanr(orig, rand)
            rhos.append(float(rho))

    mean_rho, lo, hi = bootstrap_ci(rhos, n_boot=2000, seed=seed)

    report = {
        "test": "parameter_randomisation",
        "method": "grad_token_attrib",
        "n_samples": len(rhos),
        "per_sample_rho": [round(r, 4) for r in rhos],
        "mean_rho": round(mean_rho, 4),
        "ci_lo": round(lo, 4),
        "ci_hi": round(hi, 4),
        "pass": abs(mean_rho) < 0.3,  # decorrelated = pass
    }

    print(f"\n  Mean Spearman rho: {mean_rho:.4f} [{lo:.4f}, {hi:.4f}]")
    print(f"  PASS: {report['pass']}  (|rho| < 0.3 means method is param-sensitive)")

    output_path = output_dir / "param_randomisation.json"
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"  Saved to {output_path}")

    return report


# ---------------------------------------------------------------------------
# B. Saliency Shuffling Test
# ---------------------------------------------------------------------------

def run_saliency_shuffle(
    model, processor, device, samples, output_dir: Path,
    methods: Optional[List[str]] = None, n_samples: int = 50, seed: int = 42,
) -> Dict:
    """Permute saliency maps across samples and confirm grounding drops.

    Returns dict with per-method coverage comparison.
    """
    if methods is None:
        methods = DEFAULT_SALIENCY_METHODS

    print(f"\n{'=' * 60}")
    print("B. Saliency Shuffling Test")
    print(f"{'=' * 60}")

    rng = random.Random(seed)
    subset = rng.sample(samples, min(n_samples, len(samples)))

    report: Dict = {"test": "saliency_shuffle", "methods": {}}

    for method in methods:
        print(f"\n  Method: {method}")

        # Compute saliency for all samples
        grids = []
        valid = []
        for s in tqdm(subset, desc=f"Compute ({method})"):
            try:
                image = Image.open(s["image_path"]).convert("RGB")
            except Exception:
                continue
            prompt = build_prompt(s["original_question"])
            inputs = processor(text=prompt, images=image, return_tensors="pt")
            inputs = {k: v.to(device) for k, v in inputs.items()}

            result = get_saliency_map(model, inputs, method, device=device)
            if result is not None:
                grids.append(result.grid_16x16)
                valid.append(s)

        if len(grids) < 5:
            print(f"    Skipping: only {len(grids)} valid samples")
            continue

        # True coverage
        true_covs = []
        for grid, s in zip(grids, valid):
            cov = _bbox_coverage(grid, s["bbox_xyxy"])
            true_covs.append(cov)

        # Shuffle: circular shift by random offset
        np_rng = np.random.default_rng(seed)
        shift = np_rng.integers(1, len(grids))
        shuffled_grids = grids[shift:] + grids[:shift]

        shuffled_covs = []
        for grid, s in zip(shuffled_grids, valid):
            cov = _bbox_coverage(grid, s["bbox_xyxy"])
            shuffled_covs.append(cov)

        true_mean, true_lo, true_hi = bootstrap_ci(true_covs, seed=seed)
        shuf_mean, shuf_lo, shuf_hi = bootstrap_ci(shuffled_covs, seed=seed)
        p_val = paired_permutation_test(true_covs, shuffled_covs, seed=seed)

        method_report = {
            "n_samples": len(grids),
            "true_coverage": {"mean": round(true_mean, 4), "ci_lo": round(true_lo, 4),
                              "ci_hi": round(true_hi, 4)},
            "shuffled_coverage": {"mean": round(shuf_mean, 4), "ci_lo": round(shuf_lo, 4),
                                  "ci_hi": round(shuf_hi, 4)},
            "p_value": round(p_val, 6),
            "pass": true_mean > shuf_mean,
        }
        report["methods"][method] = method_report

        print(f"    True coverage:     {true_mean:.4f} [{true_lo:.4f}, {true_hi:.4f}]")
        print(f"    Shuffled coverage: {shuf_mean:.4f} [{shuf_lo:.4f}, {shuf_hi:.4f}]")
        print(f"    p-value: {p_val:.6f}")
        print(f"    PASS: {method_report['pass']}  (true > shuffled)")

    output_path = output_dir / "saliency_shuffle.json"
    with open(output_path, "w") as f:
        json.dump(report, f, indent=2)
    print(f"\n  Saved to {output_path}")

    return report


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="Saliency sanity checks (Adebayo-inspired)")
    parser.add_argument("--model", default="base", choices=["base", "targeted_lora", "full_lora"])
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--test", default="all", choices=["all", "param_rand", "saliency_shuffle"])
    parser.add_argument("--methods", nargs="+", default=DEFAULT_SALIENCY_METHODS,
                        help="Saliency methods for shuffle test")
    parser.add_argument("--n-param-rand", type=int, default=20,
                        help="Number of samples for parameter randomisation test")
    parser.add_argument("--n-shuffle", type=int, default=50,
                        help="Number of samples for saliency shuffle test")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    out_dir = RESULTS_BASE / "saliency_sanity"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading PadChest data...")
    samples = load_padchest_flipbank()
    bbox_samples = [s for s in samples if s.get("has_bbox") and s.get("bbox_xyxy")]
    print(f"  PadChest bbox samples: {len(bbox_samples)}")

    # Load model
    print(f"\nLoading model: {args.model}")
    backend = load_model(args.model, device=args.device)
    model = backend["model"]
    processor = backend["processor"]
    device = next(model.parameters()).device

    # Enable eager attention
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")
    elif hasattr(model, "base_model"):
        model.base_model.set_attn_implementation("eager")

    # A. Parameter randomisation
    if args.test in ("all", "param_rand"):
        run_parameter_randomisation(
            model, processor, device, bbox_samples, out_dir,
            n_samples=args.n_param_rand, seed=args.seed,
        )

    # B. Saliency shuffling
    if args.test in ("all", "saliency_shuffle"):
        run_saliency_shuffle(
            model, processor, device, bbox_samples, out_dir,
            methods=args.methods, n_samples=args.n_shuffle, seed=args.seed,
        )

    print("\nDone.")


if __name__ == "__main__":
    main()
