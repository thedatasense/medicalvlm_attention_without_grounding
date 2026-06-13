#!/usr/bin/env python3
"""Smoke test: verify all three saliency methods produce valid outputs.

Loads 3 PadChest bbox samples, computes all saliency methods, and checks:
  - Output shapes: grid is (16,16), map is (224,224)
  - Normalisation: grid.sum() ~= 1.0
  - Non-zero: grid.max() > 0
  - For grad_token_attrib: metadata["grad_norm"] > 0
  - Saves 3-panel overlay per method per sample for visual inspection

Usage:
    python scripts/cxr/run_saliency_smoke.py
    python scripts/cxr/run_saliency_smoke.py --device cuda:1
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.cxr.constants import (
    DEFAULT_SALIENCY_METHODS,
    RESULTS_BASE,
    build_prompt,
)
from scripts.cxr.data_loaders import load_padchest_flipbank
from scripts.cxr.model_loader import load_model
from scripts.cxr.saliency import get_saliency_map


def _save_overlay(image: Image.Image, saliency_224: np.ndarray, output_path: Path,
                  title: str = ""):
    """Save a 3-panel overlay: image, saliency, overlay."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    img_resized = image.resize((224, 224))
    fig, axes = plt.subplots(1, 3, figsize=(15, 5))

    axes[0].imshow(img_resized)
    axes[0].set_title("Image")
    axes[0].axis("off")

    axes[1].imshow(saliency_224, cmap="hot", interpolation="nearest")
    axes[1].set_title("Saliency")
    axes[1].axis("off")

    axes[2].imshow(img_resized, alpha=0.5)
    axes[2].imshow(saliency_224, cmap="hot", alpha=0.5, interpolation="nearest")
    axes[2].set_title("Overlay")
    axes[2].axis("off")

    if title:
        fig.suptitle(title, fontsize=11)
    fig.tight_layout()
    output_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output_path, dpi=100, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description="Saliency smoke test")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--n-samples", type=int, default=3)
    args = parser.parse_args()

    out_dir = RESULTS_BASE / "saliency_smoke"
    out_dir.mkdir(parents=True, exist_ok=True)

    # Load data
    print("Loading PadChest data...")
    samples = load_padchest_flipbank()
    bbox_samples = [s for s in samples if s.get("has_bbox") and s.get("bbox_xyxy")]
    bbox_samples = bbox_samples[:args.n_samples]
    print(f"  Using {len(bbox_samples)} samples")

    # Load base model
    print("\nLoading base model...")
    backend = load_model("base", device=args.device)
    model = backend["model"]
    processor = backend["processor"]
    device = next(model.parameters()).device

    # Enable eager attention
    if hasattr(model, "set_attn_implementation"):
        model.set_attn_implementation("eager")

    methods = DEFAULT_SALIENCY_METHODS
    n_pass = 0
    n_total = 0

    for si, sample in enumerate(bbox_samples):
        qid = sample["question_id"]
        print(f"\nSample {si + 1}/{len(bbox_samples)}: {qid}")

        try:
            image = Image.open(sample["image_path"]).convert("RGB")
        except Exception as e:
            print(f"  SKIP: cannot open image: {e}")
            continue

        prompt = build_prompt(sample["original_question"])
        inputs = processor(text=prompt, images=image, return_tensors="pt")
        inputs = {k: v.to(device) for k, v in inputs.items()}

        for method in methods:
            n_total += 1
            label = f"  [{method}]"
            try:
                result = get_saliency_map(model, inputs, method, device=device)

                assert result is not None, "get_saliency_map returned None"

                # Shape checks
                assert result.grid_16x16.shape == (16, 16), (
                    f"grid shape = {result.grid_16x16.shape}"
                )
                assert result.map_224x224.shape == (224, 224), (
                    f"map shape = {result.map_224x224.shape}"
                )

                # Normalisation check
                grid_sum = float(result.grid_16x16.sum())
                assert abs(grid_sum - 1.0) < 1e-3, (
                    f"grid sum = {grid_sum:.6f}, expected ~1.0"
                )

                # Non-zero check
                assert result.grid_16x16.max() > 0, "grid is all zeros"

                # Grad-specific check
                if method == "grad_token_attrib":
                    gn = result.metadata.get("grad_norm", 0)
                    assert gn > 0, f"grad_norm = {gn}"
                    margin = result.metadata.get("margin", None)
                    print(f"{label} PASS  grid_sum={grid_sum:.4f}  "
                          f"grad_norm={gn:.4e}  margin={margin:.4f}")
                else:
                    print(f"{label} PASS  grid_sum={grid_sum:.4f}  "
                          f"max={result.grid_16x16.max():.4f}")

                # Save overlay
                safe_qid = qid.replace("/", "_").replace(" ", "_")[:60]
                overlay_path = out_dir / f"{safe_qid}_{method}.png"
                _save_overlay(image, result.map_224x224, overlay_path,
                              title=f"{method} | {sample['original_question'][:60]}")

                n_pass += 1

            except Exception as e:
                print(f"{label} FAIL  {e}")

    print(f"\n{'=' * 60}")
    print(f"SMOKE TEST: {n_pass}/{n_total} checks passed")
    if n_pass == n_total:
        print("ALL PASSED")
    else:
        print(f"FAILURES: {n_total - n_pass}")
        sys.exit(1)
    print(f"Overlays saved to {out_dir}")


if __name__ == "__main__":
    main()
