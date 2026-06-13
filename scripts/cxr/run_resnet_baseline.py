#!/usr/bin/env python3
"""ResNet50-CXR Grad-CAM localization baseline (second CXR classifier).

Second vision-only positive control (different architecture than the DenseNet
baseline). Uses TorchXRayVision's resnet50-res512-all weights, trained on a
multi-dataset CXR mix (NIH ChestX-ray14, CheXpert, MIMIC, PadChest, VinDR-CXR,
etc.). Different architecture (ResNet50, residual conv) and different training
mix than DenseNet121-res224-chex.

Same CheXlocalize evaluation protocol (matched pathologies, true vs shuffled
saliency).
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
import torchxrayvision as xrv
from PIL import Image
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cxr.constants import set_all_seeds
from scripts.cxr.data_loaders import decode_rle_mask, load_chexlocalize
from scripts.cxr.metrics import (
    bootstrap_ci,
    compute_all_pixel_metrics,
    paired_permutation_test,
)
from scripts.cxr.run_densenet_baseline import (
    PATHOLOGY_MAP, preprocess_image, resize_to_target, resize_mask,
)

TARGET_SIZE = 512  # ResNet50 was trained at 512


def load_resnet(device: str = "cuda", weights: str = "resnet50-res512-all") -> xrv.models.ResNet:
    model = xrv.models.ResNet(weights=weights)
    return model.to(device).eval()


def grad_cam_resnet(model, image: torch.Tensor, class_idx: int, device: str) -> np.ndarray:
    """Grad-CAM against ResNet50's last residual block (layer4)."""
    image = image.to(device).requires_grad_(True)
    captured: List[torch.Tensor] = []
    target_layer = model.model.layer4  # ResNet50 last residual block

    def fwd_hook(_m, _inp, out):
        captured.append(out)

    fh = target_layer.register_forward_hook(fwd_hook)
    try:
        output = model(image)
        score = output[0, class_idx]
        act = captured[0]
        grad = torch.autograd.grad(score, act, retain_graph=False)[0]
        weights = grad.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * act).sum(dim=1, keepdim=True))
        cam_np = cam.squeeze().detach().cpu().numpy().astype(np.float32)
    finally:
        fh.remove()
    if cam_np.max() > cam_np.min():
        cam_np = (cam_np - cam_np.min()) / (cam_np.max() - cam_np.min())
    else:
        cam_np = np.zeros_like(cam_np)
    return cam_np


METRIC_NAMES = ["pointing_game_hit", "amim", "pixel_ap", "iou_at_05", "iou_at_10", "iou_at_20"]


def main():
    ap = argparse.ArgumentParser(description="ResNet50-CXR Grad-CAM CheXlocalize baseline")
    ap.add_argument("--dataset-root", default="${DATA_ROOT}/CheXlocalize")
    ap.add_argument("--split", default="val")
    ap.add_argument("--max-samples", type=int, default=None)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--weights", default="resnet50-res512-all")
    ap.add_argument("--output-dir", default=str(PROJECT_ROOT / "results" / "cxr" / "resnet_baseline"))
    args = ap.parse_args()

    set_all_seeds(args.seed)
    device = args.device if torch.cuda.is_available() else "cpu"
    out_dir = Path(args.output_dir); out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading {args.weights}...")
    model = load_resnet(device, weights=args.weights)
    print(f"  Pathologies: {list(model.pathologies)}")
    pathology_to_idx: Dict[str, int] = {p: i for i, p in enumerate(model.pathologies) if p}

    samples = load_chexlocalize(args.dataset_root, args.split, max_samples=args.max_samples, seed=args.seed, require_positive_mask=True)
    print(f"  Total samples: {len(samples)}")
    matched = [s for s in samples if s["pathology"] in PATHOLOGY_MAP and PATHOLOGY_MAP[s["pathology"]] in pathology_to_idx]
    print(f"  Matched-findings: {len(matched)}")

    saliencies: List[np.ndarray] = []
    masks: List[np.ndarray] = []
    pathologies: List[str] = []
    per_sample: List[Dict[str, Any]] = []

    for sample in tqdm(matched, desc="ResNet Grad-CAM"):
        try:
            image = preprocess_image(sample["image_path"], target_size=TARGET_SIZE)
        except Exception as e:
            print(f"  Skip {sample['sample_id']}: {e}"); continue

        chex_label = PATHOLOGY_MAP[sample["pathology"]]
        class_idx = pathology_to_idx[chex_label]
        try:
            cam = grad_cam_resnet(model, image, class_idx, device)
        except Exception as e:
            print(f"  Failed {sample['sample_id']}: {e}"); continue

        try:
            mask_full = decode_rle_mask(sample["mask_rle"])
        except Exception:
            continue
        if mask_full.sum() == 0:
            continue
        sal = resize_to_target(cam, size=224)
        m = resize_mask(mask_full, size=224)
        if m.sum() == 0:
            continue

        saliencies.append(sal); masks.append(m); pathologies.append(sample["pathology"])
        per_sample.append({"sample_id": sample["sample_id"], "pathology": sample["pathology"]})

    n = len(saliencies)
    print(f"\n{n} samples processed.")
    if n == 0:
        return

    true_metrics = [compute_all_pixel_metrics(s, m) for s, m in zip(saliencies, masks)]
    rng = np.random.RandomState(args.seed)
    perm = rng.permutation(n)
    shuffled_metrics = [compute_all_pixel_metrics(saliencies[perm[i]], masks[i]) for i in range(n)]

    pathology_to_idxs: Dict[str, List[int]] = {}
    for i, p in enumerate(pathologies):
        pathology_to_idxs.setdefault(p, []).append(i)

    summary: Dict[str, Any] = {
        "config": vars(args), "n_samples": n, "model": "resnet50-res512-all",
        "input_size": TARGET_SIZE, "pathologies": {}, "overall": {},
    }
    for pathology, idxs in pathology_to_idxs.items():
        agg = {"n": len(idxs)}
        for k in METRIC_NAMES:
            tv = [true_metrics[i][k] for i in idxs]
            sv = [shuffled_metrics[i][k] for i in idxs]
            mt, lt, ht = bootstrap_ci(tv, n_boot=2000, seed=args.seed)
            ms, ls, hs = bootstrap_ci(sv, n_boot=2000, seed=args.seed)
            p = paired_permutation_test(tv, sv, n_permutations=10000, seed=args.seed)
            agg[f"true_{k}"] = {"mean": mt, "ci_lo": lt, "ci_hi": ht}
            agg[f"shuffled_{k}"] = {"mean": ms, "ci_lo": ls, "ci_hi": hs}
            agg[f"{k}_p_true_vs_shuffled"] = p
        summary["pathologies"][pathology] = agg

    overall = {"n": n}
    for k in METRIC_NAMES:
        tv = [tm[k] for tm in true_metrics]
        sv = [sm[k] for sm in shuffled_metrics]
        mt, lt, ht = bootstrap_ci(tv, n_boot=2000, seed=args.seed)
        ms, ls, hs = bootstrap_ci(sv, n_boot=2000, seed=args.seed)
        p = paired_permutation_test(tv, sv, n_permutations=10000, seed=args.seed)
        overall[f"true_{k}"] = {"mean": mt, "ci_lo": lt, "ci_hi": ht}
        overall[f"shuffled_{k}"] = {"mean": ms, "ci_lo": ls, "ci_hi": hs}
        overall[f"{k}_p_true_vs_shuffled"] = p
    summary["overall"] = overall

    with open(out_dir / "per_sample.jsonl", "w") as f:
        for r in per_sample:
            f.write(json.dumps(r) + "\n")
    with open(out_dir / "summary.json", "w") as f:
        json.dump(summary, f, indent=2, default=float)

    print(f"\nWrote {out_dir/'summary.json'}")
    for k in ["pointing_game_hit", "amim", "pixel_ap"]:
        t = overall[f"true_{k}"]; s = overall[f"shuffled_{k}"]
        p = overall[f"{k}_p_true_vs_shuffled"]
        print(f"  {k:25s}: true={t['mean']:.3f} [{t['ci_lo']:.3f},{t['ci_hi']:.3f}]  shuffled={s['mean']:.3f}  p={p:.4f}")


if __name__ == "__main__":
    main()
