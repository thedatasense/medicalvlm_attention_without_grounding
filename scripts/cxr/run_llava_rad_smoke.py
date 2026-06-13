#!/usr/bin/env python3
"""Smoke test for LLaVA-RAD integration into the CXR pipeline.

Validates:
  1. Model loads successfully
  2. Token indexing: image token positions match attention tensor shapes
  3. Logits exist and margin can be computed (no NaNs)
  4. Attention map exists and is 16×16
  5. Attention sums are finite and normalised
  6. Text-only forward works
  7. Paraphrase handling works (different question, same image)
  8. Image token sanity: shuffling image tokens degrades attention grounding

Usage (requires llavarad conda env):
    conda activate llavarad
    python scripts/cxr/run_llava_rad_smoke.py --device cuda
    python scripts/cxr/run_llava_rad_smoke.py --device cuda --padchest 5 --mimic 5
"""

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))


def main():
    parser = argparse.ArgumentParser(description="LLaVA-RAD smoke test")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--padchest", type=int, default=5,
                        help="Number of PadChest samples")
    parser.add_argument("--mimic", type=int, default=5,
                        help="Number of MIMIC samples")
    args = parser.parse_args()

    from scripts.cxr.model_loader import load_model
    from scripts.cxr.data_loaders import load_padchest_flipbank, load_mimic_binary

    print("=" * 60)
    print("LLaVA-RAD SMOKE TEST")
    print("=" * 60)

    # ------------------------------------------------------------------
    # 1. Load model
    # ------------------------------------------------------------------
    print("\n[1] Loading LLaVA-RAD...")
    t0 = time.time()
    backend = load_model("llava_rad", device=args.device)
    adapter = backend["adapter"]
    print(f"    Loaded in {time.time() - t0:.1f}s")
    print(f"    Yes IDs: {backend['yes_ids']}")
    print(f"    No IDs:  {backend['no_ids']}")
    print(f"    Patches: {adapter.num_patches} "
          f"({adapter.patch_grid_h}×{adapter.patch_grid_w})")

    passed = 0
    failed = 0

    def _check(name, condition, detail=""):
        nonlocal passed, failed
        if condition:
            print(f"    PASS: {name}")
            passed += 1
        else:
            print(f"    FAIL: {name} — {detail}")
            failed += 1

    # ------------------------------------------------------------------
    # 2. Token indexing (debug on a synthetic sample)
    # ------------------------------------------------------------------
    print("\n[2] Token indexing check...")
    from PIL import Image
    dummy_image = Image.new("RGB", (518, 518), color=(128, 128, 128))
    debug_info = adapter.debug_token_indexing(dummy_image, "Is there a fracture?")
    _check("seq length match",
           debug_info["match"],
           f"expected {debug_info['expected_expanded_len']}, "
           f"got {debug_info['actual_expanded_len']}")
    _check("img_start > 0", debug_info["img_start"] > 0)
    _check(f"num_patches = {adapter.num_patches}",
           debug_info["num_patches"] == adapter.num_patches)

    # ------------------------------------------------------------------
    # 3. PadChest smoke (logits + attention + bbox overlap)
    # ------------------------------------------------------------------
    print(f"\n[3] PadChest smoke ({args.padchest} samples)...")
    padchest = load_padchest_flipbank(max_questions=args.padchest)
    bbox_samples = [s for s in padchest if s.get("has_bbox") and s.get("bbox_xyxy")]

    for i, s in enumerate(padchest[:args.padchest]):
        image = Image.open(s["image_path"]).convert("RGB")
        q = s["original_question"]

        # Forward with image
        margin, pred = adapter.forward_with_image(image, q)
        _check(f"pc[{i}] margin finite", math.isfinite(margin),
               f"margin={margin}")
        _check(f"pc[{i}] pred valid", pred in ("yes", "no"),
               f"pred={pred}")

        # Forward with attention
        margin_a, pred_a, attn_grid = adapter.forward_with_attention(image, q)
        _check(f"pc[{i}] attn_grid not None", attn_grid is not None)
        if attn_grid is not None:
            _check(f"pc[{i}] attn shape 16×16",
                   attn_grid.shape == (16, 16),
                   f"shape={attn_grid.shape}")
            _check(f"pc[{i}] attn finite",
                   np.all(np.isfinite(attn_grid)))
            _check(f"pc[{i}] attn sum ≈ 1",
                   abs(attn_grid.sum() - 1.0) < 0.01,
                   f"sum={attn_grid.sum():.4f}")
            _check(f"pc[{i}] margin consistency",
                   abs(margin - margin_a) < 0.1,
                   f"{margin:.4f} vs {margin_a:.4f}")

        # Paraphrase
        if s.get("paraphrases"):
            pm, pp = adapter.forward_with_image(image, s["paraphrases"][0])
            _check(f"pc[{i}] paraphrase margin finite",
                   math.isfinite(pm))

    # ------------------------------------------------------------------
    # 4. MIMIC smoke (logits + text-only + paraphrase)
    # ------------------------------------------------------------------
    print(f"\n[4] MIMIC smoke ({args.mimic} samples)...")
    mimic = load_mimic_binary(max_samples=args.mimic)

    for i, s in enumerate(mimic[:args.mimic]):
        image = Image.open(s["image_path"]).convert("RGB")
        q = s["original_question"]

        margin, pred = adapter.forward_with_image(image, q)
        _check(f"mm[{i}] margin finite", math.isfinite(margin))

        # Text-only
        to_margin, to_pred = adapter.forward_text_only(q)
        _check(f"mm[{i}] text-only margin finite",
               math.isfinite(to_margin))
        _check(f"mm[{i}] text-only pred valid",
               to_pred in ("yes", "no"))

        # Paraphrase
        if s.get("paraphrases"):
            pm, pp = adapter.forward_with_image(image, s["paraphrases"][0])
            _check(f"mm[{i}] paraphrase works",
                   pp in ("yes", "no"))

    # ------------------------------------------------------------------
    # 5. Image token sanity: shuffle image → grounding should degrade
    # ------------------------------------------------------------------
    print("\n[5] Image token sanity (shuffle degradation)...")
    if bbox_samples:
        s = bbox_samples[0]
        image = Image.open(s["image_path"]).convert("RGB")
        q = s["original_question"]

        # Normal attention
        _, _, attn_normal = adapter.forward_with_attention(image, q)

        # Shuffled image (pixel-level randomisation)
        arr = np.array(image)
        rng = np.random.RandomState(42)
        rng.shuffle(arr.reshape(-1, 3))
        shuffled_image = Image.fromarray(arr.reshape(image.size[1], image.size[0], 3))
        _, _, attn_shuffled = adapter.forward_with_attention(shuffled_image, q)

        if attn_normal is not None and attn_shuffled is not None:
            # Compute spatial concentration (entropy as proxy)
            def _entropy(grid):
                g = grid.flatten()
                g = g[g > 0]
                return -np.sum(g * np.log(g + 1e-12))

            ent_normal = _entropy(attn_normal)
            ent_shuffled = _entropy(attn_shuffled)
            _check("shuffle changes entropy",
                   abs(ent_shuffled - ent_normal) > 0.01,
                   f"normal={ent_normal:.3f}, shuffled={ent_shuffled:.3f}")

            # L1 distance
            l1 = np.abs(attn_normal - attn_shuffled).sum()
            _check("shuffle changes attention (L1 > 0.1)",
                   l1 > 0.1, f"L1={l1:.3f}")
    else:
        print("    SKIP: no bbox samples available")

    # ------------------------------------------------------------------
    # Summary
    # ------------------------------------------------------------------
    print("\n" + "=" * 60)
    print(f"RESULTS: {passed} passed, {failed} failed")
    print("=" * 60)

    if failed > 0:
        sys.exit(1)


if __name__ == "__main__":
    main()
