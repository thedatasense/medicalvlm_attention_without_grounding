#!/usr/bin/env python3
"""Qwen3-VL-8B-Instruct attention-grounding baseline on CheXlocalize.

Cross-family probe for the heatmap-faithfulness paper. Computes raw-attention
saliency from Qwen3-VL on a fixed 224x224 input grid (8x8 image-token layout)
and evaluates against radiologist pixel masks with shuffled-mask controls.
Mirrors the metrics used in run_chexlocalize_eval.py for the MedGemma family.

Usage:
    python scripts/cxr/run_qwen3_baseline.py \\
        --output-dir results/cxr/chexlocalize/qwen3vl_8b_val
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Dict, List

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from tqdm import tqdm
from transformers import AutoModelForImageTextToText, AutoProcessor

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cxr.constants import set_all_seeds
from scripts.cxr.data_loaders import decode_rle_mask, load_chexlocalize
from scripts.cxr.metrics import (
    bootstrap_ci,
    compute_all_pixel_metrics,
    paired_permutation_test,
)


QWEN3_MODEL = "Qwen/Qwen3-VL-8B-Instruct"
IMAGE_TOKEN_NAME = "<|image_pad|>"
IMAGE_RESIZE = 224  # forces 8x8 visual token grid (224/28 = 8)
GRID_SIZE = 8


def load_qwen3(device: str = "cuda"):
    model = AutoModelForImageTextToText.from_pretrained(
        QWEN3_MODEL, dtype=torch.bfloat16, device_map=device,
        attn_implementation="eager", trust_remote_code=True,
    ).eval()
    processor = AutoProcessor.from_pretrained(QWEN3_MODEL, trust_remote_code=True)
    img_token_id = processor.tokenizer.convert_tokens_to_ids(IMAGE_TOKEN_NAME)
    return model, processor, img_token_id


def build_inputs(processor, image: Image.Image, question: str, device: str):
    image_resized = image.resize((IMAGE_RESIZE, IMAGE_RESIZE))
    messages = [
        {"role": "user", "content": [
            {"type": "image", "image": image_resized},
            {"type": "text", "text": question},
        ]},
    ]
    inputs = processor.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True,
        return_tensors="pt", return_dict=True,
    ).to(device)
    return inputs


def extract_attention_grid(
    attentions: List[torch.Tensor],
    image_token_positions: List[int],
    layer_range: tuple = (10, 25),
    grid_size: int = GRID_SIZE,
) -> np.ndarray:
    """Mean attention from last (text) token to image tokens, averaged over heads
    and the specified layer range, reshaped to (grid_size, grid_size)."""
    if not image_token_positions:
        return np.zeros((grid_size, grid_size), dtype=np.float32)
    last_pos = attentions[0].shape[-1] - 1  # last query position
    img_idx = torch.tensor(image_token_positions, device=attentions[0].device)

    layer_lo, layer_hi = layer_range
    selected = attentions[layer_lo:layer_hi]  # list of (1, heads, seq, seq)
    # Average attention from last query position over heads and layers
    attn_to_image = []
    for layer_attn in selected:
        # (1, heads, seq, seq) -> attn at last query position to image positions
        a = layer_attn[0, :, last_pos, :].float()  # (heads, seq)
        a_img = a[:, img_idx].mean(dim=0)  # (n_img,)
        attn_to_image.append(a_img)
    avg = torch.stack(attn_to_image).mean(dim=0)  # (n_img,)
    # Normalize to sum=1
    if avg.sum() > 0:
        avg = avg / avg.sum()

    n_img = avg.numel()
    side = int(round(n_img ** 0.5))
    if side * side != n_img:
        # Pad to the next square
        pad = side * side - n_img
        if pad < 0:
            side += 1
            pad = side * side - n_img
        avg = F.pad(avg, (0, pad), value=0.0)
    grid = avg.reshape(side, side).cpu().numpy().astype(np.float32)
    return grid


def upsample_grid(grid: np.ndarray, size: int = 224) -> np.ndarray:
    t = torch.from_numpy(grid).float().unsqueeze(0).unsqueeze(0)
    t = F.interpolate(t, size=(size, size), mode="bilinear", align_corners=False)
    return t.squeeze().numpy()


def resize_mask(mask: np.ndarray, size: int = 224) -> np.ndarray:
    img = Image.fromarray((mask * 255).astype(np.uint8))
    return (np.array(img.resize((size, size), Image.NEAREST)) > 127).astype(np.uint8)


def make_question(pathology: str) -> str:
    return f"Is there {pathology.lower()}? Answer yes or no."


def main():
    parser = argparse.ArgumentParser(description="Qwen3-VL CheXlocalize attention baseline")
    parser.add_argument("--dataset-root", default="${DATA_ROOT}/CheXlocalize")
    parser.add_argument("--split", default="val")
    parser.add_argument("--max-samples", type=int, default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--layer-lo", type=int, default=10)
    parser.add_argument("--layer-hi", type=int, default=25)
    parser.add_argument(
        "--output-dir",
        default=str(PROJECT_ROOT / "results" / "cxr" / "chexlocalize" / "qwen3vl_8b_val"),
    )
    args = parser.parse_args()

    set_all_seeds(args.seed)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {QWEN3_MODEL}...")
    model, processor, img_token_id = load_qwen3(args.device)
    print(f"  Image token id: {img_token_id}")

    print(f"\nLoading CheXlocalize {args.split} split...")
    samples = load_chexlocalize(
        args.dataset_root, args.split,
        max_samples=args.max_samples, seed=args.seed,
        require_positive_mask=True,
    )
    print(f"  Total samples: {len(samples)}")

    saliencies: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    pathologies: List[str] = []
    per_sample: List[Dict[str, Any]] = []

    for sample in tqdm(samples, desc="Qwen3-VL"):
        try:
            image = Image.open(sample["image_path"]).convert("RGB")
        except Exception as e:
            print(f"  Skip {sample['sample_id']}: {e}")
            continue

        question = make_question(sample["pathology"])
        inputs = build_inputs(processor, image, question, args.device)
        img_positions = (inputs.input_ids[0] == img_token_id).nonzero(as_tuple=True)[0].tolist()
        if len(img_positions) == 0:
            continue

        try:
            with torch.no_grad():
                out = model(**inputs, output_attentions=True, use_cache=False)
            grid = extract_attention_grid(
                out.attentions, img_positions,
                layer_range=(args.layer_lo, args.layer_hi),
                grid_size=GRID_SIZE,
            )
        except torch.cuda.OutOfMemoryError as e:
            print(f"  OOM on {sample['sample_id']}, skipping")
            torch.cuda.empty_cache()
            continue
        except Exception as e:
            print(f"  Failed {sample['sample_id']}: {e}")
            continue

        try:
            mask_full = decode_rle_mask(sample["mask_rle"])
        except Exception:
            continue
        if mask_full.sum() == 0:
            continue

        saliency = upsample_grid(grid, size=IMAGE_RESIZE)
        mask = resize_mask(mask_full, size=IMAGE_RESIZE)
        if mask.sum() == 0:
            continue

        saliencies.append(saliency)
        masks.append(mask)
        pathologies.append(sample["pathology"])
        per_sample.append({
            "sample_id": sample["sample_id"],
            "pathology": sample["pathology"],
            "n_image_tokens": len(img_positions),
        })

        # Free attention tensors
        del out
        torch.cuda.empty_cache()

    n = len(saliencies)
    print(f"\n{n} samples processed.")
    if n == 0:
        print("No samples — exiting.")
        return

    # Compute metrics: true vs shuffled (query-mask mismatch)
    true_metrics = [compute_all_pixel_metrics(s, m) for s, m in zip(saliencies, masks)]
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(n)
    shuffled_metrics = [
        compute_all_pixel_metrics(saliencies[perm[i]], masks[i]) for i in range(n)
    ]

    metric_names = ["pointing_game_hit", "amim", "pixel_ap", "iou_at_05", "iou_at_10", "iou_at_20"]

    pathology_to_idx: Dict[str, List[int]] = {}
    for i, p in enumerate(pathologies):
        pathology_to_idx.setdefault(p, []).append(i)

    summary: Dict[str, Any] = {
        "config": vars(args),
        "n_samples": n,
        "model": QWEN3_MODEL,
        "image_size": IMAGE_RESIZE,
        "grid_size": GRID_SIZE,
        "layer_range": [args.layer_lo, args.layer_hi],
        "pathologies": {},
        "overall": {},
    }

    for pathology, idxs in pathology_to_idx.items():
        agg: Dict[str, Any] = {"n": len(idxs)}
        for m in metric_names:
            tv = [true_metrics[i][m] for i in idxs]
            sv = [shuffled_metrics[i][m] for i in idxs]
            mean_t, lo_t, hi_t = bootstrap_ci(tv, n_boot=2000, seed=args.seed)
            mean_s, lo_s, hi_s = bootstrap_ci(sv, n_boot=2000, seed=args.seed)
            p = paired_permutation_test(tv, sv, n_permutations=10000, seed=args.seed)
            agg[f"true_{m}"] = {"mean": mean_t, "ci_lo": lo_t, "ci_hi": hi_t}
            agg[f"shuffled_{m}"] = {"mean": mean_s, "ci_lo": lo_s, "ci_hi": hi_s}
            agg[f"{m}_p_true_vs_shuffled"] = p
        summary["pathologies"][pathology] = agg

    overall: Dict[str, Any] = {"n": n}
    for m in metric_names:
        tv = [tm[m] for tm in true_metrics]
        sv = [sm[m] for sm in shuffled_metrics]
        mean_t, lo_t, hi_t = bootstrap_ci(tv, n_boot=2000, seed=args.seed)
        mean_s, lo_s, hi_s = bootstrap_ci(sv, n_boot=2000, seed=args.seed)
        p = paired_permutation_test(tv, sv, n_permutations=10000, seed=args.seed)
        overall[f"true_{m}"] = {"mean": mean_t, "ci_lo": lo_t, "ci_hi": hi_t}
        overall[f"shuffled_{m}"] = {"mean": mean_s, "ci_lo": lo_s, "ci_hi": hi_s}
        overall[f"{m}_p_true_vs_shuffled"] = p
    summary["overall"] = overall

    with open(output_dir / "per_sample.jsonl", "w") as f:
        for r in per_sample:
            f.write(json.dumps(r) + "\n")
    with open(output_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"\nResults saved to {output_dir}")
    print(f"\nOverall metrics across {n} samples:")
    for m in ["pointing_game_hit", "amim", "pixel_ap"]:
        t = overall[f"true_{m}"]
        s = overall[f"shuffled_{m}"]
        p = overall[f"{m}_p_true_vs_shuffled"]
        print(f"  {m:25s}: true={t['mean']:.3f} [{t['ci_lo']:.3f},{t['ci_hi']:.3f}]  "
              f"shuffled={s['mean']:.3f}  p={p:.4f}")


if __name__ == "__main__":
    main()
