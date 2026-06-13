#!/usr/bin/env python3
"""CheXagent-2-3b ROI causal-grounding probe (margin-only, no attention needed).

CheXagent is a CXR-specialist VLM whose custom architecture does not expose
cross-modal attention cleanly, so instead of the attention-vs-causal analysis we
ask the sharper causal question directly: does occluding the radiologist box
change CheXagent's Yes/No margin more than occluding a random same-size region?
If the model's decision is grounded in the annotated anatomy, the pathology-region
occlusion should hurt more than a random-region occlusion.

Per PadChest bbox sample we run four forward passes (original, bbox-occluded,
random-region-occluded, full-gray) and report the margin-based causal grounding
score  g = (m_orig - m_bbox) - (m_orig - m_rand) = m_rand - m_bbox  (positive
means the box is more causally important than a random region). This parallels
the margin-based grounding score reported for MedGemma.

Run with the chexagent conda env (transformers==4.40.0):
  CUDA_VISIBLE_DEVICES=k /path/to/conda/envs/chexagent/bin/python \
      scripts/cxr/run_chexagent_roi_grounding.py --max-samples 200
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cxr.data_loaders import load_padchest_flipbank

MODEL_PATH = "StanfordAIMI/CheXagent-2-3b"
YES_ID, NO_ID = 5297, 2949   # single-token "Yes" / "No" for CheXagent tokenizer
IMG = 512
FILL = (128, 128, 128)


def occlude_region(image: Image.Image, box_px, mode="gray"):
    im = image.copy()
    if mode == "blur":
        from PIL import ImageFilter
        x1, y1, x2, y2 = [int(v) for v in box_px]
        x1 = max(0, x1); y1 = max(0, y1); x2 = min(im.width, x2); y2 = min(im.height, y2)
        if x2 > x1 and y2 > y1:
            region = im.crop((x1, y1, x2, y2)).filter(ImageFilter.GaussianBlur(20))
            im.paste(region, (x1, y1))
    else:
        d = ImageDraw.Draw(im)
        d.rectangle(box_px, fill=FILL)
    return im


def full_baseline(image: Image.Image, mode="gray"):
    if mode == "blur":
        from PIL import ImageFilter
        return image.filter(ImageFilter.GaussianBlur(20))
    return Image.new("RGB", image.size, FILL)


def random_nonoverlapping_box(bw, bh, rng, max_try=100):
    for _ in range(max_try):
        x1 = rng.integers(0, IMG - bw); y1 = rng.integers(0, IMG - bh)
        cand = (x1, y1, x1 + bw, y1 + bh)
        yield cand


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--max-samples", type=int, default=200)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--dataset", default="padchest", choices=["padchest", "vindr"])
    ap.add_argument("--fill", default="gray", choices=["gray", "blur"])
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    if args.out is None:
        tag = args.dataset + ("" if args.fill == "gray" else f"_{args.fill}")
        args.out = str(PROJECT_ROOT / "results" / "cxr" / f"chexagent_roi_{tag}")

    rng = np.random.default_rng(args.seed)
    out_dir = Path(args.out); out_dir.mkdir(parents=True, exist_ok=True)

    from transformers import AutoModelForCausalLM, AutoTokenizer
    print("Loading CheXagent-2-3b (fp32)...")
    tok = AutoTokenizer.from_pretrained(MODEL_PATH, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_PATH, torch_dtype=torch.float32, device_map="cuda", trust_remote_code=True).eval()

    tmp = tempfile.NamedTemporaryFile(suffix=".png", delete=False); tmp_path = tmp.name; tmp.close()

    def margin(image: Image.Image, question: str) -> float:
        image.save(tmp_path)
        query = tok.from_list_format([{"image": tmp_path}, {"text": question}])
        inp = tok(query, return_tensors="pt")
        inp = {k: v.to(model.device) for k, v in inp.items()}
        with torch.no_grad():
            out = model(**inp, use_cache=False)
        lg = out.logits[0, -1, :].float()
        return float(lg[YES_ID] - lg[NO_ID])

    if args.dataset == "vindr":
        from scripts.cxr.data_loaders import load_vindr_flipbank
        samples = load_vindr_flipbank(filter_has_bbox=True, presence_only=True)
    else:
        samples = load_padchest_flipbank(filter_has_bbox=True)
    samples = [s for s in samples if s.get("bbox_xyxy")][: args.max_samples]
    print(f"  {len(samples)} bbox samples ({args.dataset}, fill={args.fill})")

    rows = []
    jsonl = out_dir / "per_case.jsonl"
    if jsonl.exists():
        jsonl.unlink()
    for s in tqdm(samples, desc="CheXagent ROI"):
        try:
            image = Image.open(s["image_path"]).convert("RGB").resize((IMG, IMG), Image.LANCZOS)
        except Exception:
            continue
        q = s["original_question"]
        # union bbox in pixels
        xs1 = min(b[0] for b in s["bbox_xyxy"]); ys1 = min(b[1] for b in s["bbox_xyxy"])
        xs2 = max(b[2] for b in s["bbox_xyxy"]); ys2 = max(b[3] for b in s["bbox_xyxy"])
        bx = (int(xs1 * IMG), int(ys1 * IMG), int(xs2 * IMG), int(ys2 * IMG))
        bw = max(1, bx[2] - bx[0]); bh = max(1, bx[3] - bx[1])
        if bw >= IMG or bh >= IMG:
            continue
        rbox = next(random_nonoverlapping_box(bw, bh, rng))

        try:
            m_orig = margin(image, q)
            m_bbox = margin(occlude_region(image, bx, args.fill), q)
            m_rand = margin(occlude_region(image, rbox, args.fill), q)
            m_full = margin(full_baseline(image, args.fill), q)
        except Exception as e:
            print(f"  skip {s['question_id']}: {e}")
            continue

        rec = {
            "question_id": s["question_id"],
            "finding_label": s.get("finding_label", ""),
            "m_orig": m_orig, "m_bbox": m_bbox, "m_rand": m_rand, "m_full": m_full,
            "delta_bbox": m_orig - m_bbox,         # how much occluding the box hurts
            "delta_rand": m_orig - m_rand,         # how much occluding a random region hurts
            "grounding_score": (m_rand - m_bbox),  # >0 => box more causally important than random
            "full_delta": m_orig - m_full,         # image-use sanity
        }
        rows.append(rec)
        with open(jsonl, "a") as f:
            f.write(json.dumps(rec) + "\n")

    os.unlink(tmp_path)

    def boot(a, B=2000, seed=42):
        a = np.array([x for x in a if x is not None and not np.isnan(x)])
        rng2 = np.random.default_rng(seed)
        bs = [np.mean(rng2.choice(a, len(a))) for _ in range(B)]
        return float(a.mean()), float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))

    g = boot([r["grounding_score"] for r in rows])
    db = boot([r["delta_bbox"] for r in rows])
    dr = boot([r["delta_rand"] for r in rows])
    fd = boot([abs(r["full_delta"]) for r in rows])
    summary = {
        "model": "chexagent_2_3b", "dataset": args.dataset, "fill": args.fill, "n": len(rows),
        "grounding_score": {"mean": g[0], "ci_lo": g[1], "ci_hi": g[2]},
        "delta_bbox": {"mean": db[0], "ci_lo": db[1], "ci_hi": db[2]},
        "delta_rand": {"mean": dr[0], "ci_lo": dr[1], "ci_hi": dr[2]},
        "mean_abs_full_delta": {"mean": fd[0], "ci_lo": fd[1], "ci_hi": fd[2]},
    }
    (out_dir / "summary.json").write_text(json.dumps(summary, indent=2))
    print(f"\nCheXagent ROI grounding (n={len(rows)}):")
    print(f"  grounding score (m_rand - m_bbox) = {g[0]:+.3f} [{g[1]:+.3f}, {g[2]:+.3f}]")
    print(f"  delta_bbox={db[0]:.3f}  delta_rand={dr[0]:.3f}  mean|full_delta|={fd[0]:.3f}")
    print(f"Wrote {out_dir/'summary.json'}")


if __name__ == "__main__":
    main()
