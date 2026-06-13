#!/usr/bin/env python3
"""Statistical hardening for the heatmap-faithfulness paper.

For each (model, method, metric) tuple, computes:
  - Per-pathology paired permutation p-value (true vs shuffled)
  - Holm-Bonferroni corrected p-value across pathologies
  - Paired Cohen's d effect size: d = mean(true - shuffled) / sd(true - shuffled)

Inputs: per_sample.jsonl files under results/cxr/chexlocalize/{model}_val/{method}/
plus DenseNet baseline + Qwen3-VL baselines.

Outputs:
  - results/cxr/stat_hardening.json: full structured results
  - results/cxr/tables/stat_hardening_summary.tex: LaTeX summary
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Dict, List, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from scripts.cxr.metrics import paired_permutation_test


METHODS = ["raw_attention_mean", "attention_rollout", "grad_token_attrib", "winsor_cam"]
MODELS = ["base", "targeted_lora", "full_lora", "targeted_lora_12k", "full_lora_12k"]
METRICS = ["pointing_game_hit", "amim", "pixel_ap", "iou_at_05", "iou_at_10", "iou_at_20"]


def load_per_sample(path: Path) -> List[Dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in open(path)]


def cohens_d_paired(diffs: np.ndarray) -> float:
    diffs = np.asarray(diffs, dtype=np.float64)
    if len(diffs) < 2:
        return 0.0
    sd = diffs.std(ddof=1)
    return float(diffs.mean() / sd) if sd > 0 else 0.0


def holm_correct(p_values: List[float]) -> List[float]:
    """Holm-Bonferroni step-down adjustment. Returns adjusted p-values."""
    n = len(p_values)
    if n == 0:
        return []
    order = np.argsort(p_values)
    adjusted = np.zeros(n, dtype=np.float64)
    running_max = 0.0
    for i, idx in enumerate(order):
        adj = p_values[idx] * (n - i)
        running_max = max(running_max, adj)
        adjusted[idx] = min(running_max, 1.0)
    return adjusted.tolist()


def harden_method(records: List[Dict[str, Any]], control_key: str = "shuffled") -> Dict[str, Any]:
    """Group records by pathology and compute per-pathology + corrected stats per metric."""
    by_path: Dict[str, List[Dict[str, Any]]] = {}
    for r in records:
        by_path.setdefault(r["pathology"], []).append(r)

    out: Dict[str, Any] = {"n": len(records), "n_pathologies": len(by_path), "pathologies": {}, "overall": {}}

    raw_p_by_metric: Dict[str, List[Tuple[str, float, float]]] = {m: [] for m in METRICS}

    for path, recs in by_path.items():
        path_summary = {"n": len(recs)}
        for m in METRICS:
            true_vals = np.array([r["true"][m] for r in recs])
            ctrl_vals = np.array([r[control_key][m] for r in recs])
            diffs = true_vals - ctrl_vals
            try:
                p = paired_permutation_test(true_vals.tolist(), ctrl_vals.tolist(), n_permutations=10000, seed=42)
            except Exception:
                p = float("nan")
            d = cohens_d_paired(diffs)
            path_summary[m] = {
                "true_mean": float(true_vals.mean()),
                "ctrl_mean": float(ctrl_vals.mean()),
                "diff_mean": float(diffs.mean()),
                "p_raw": p,
                "cohens_d_paired": d,
            }
            raw_p_by_metric[m].append((path, p, d))
        out["pathologies"][path] = path_summary

    # Holm correction per metric
    for m in METRICS:
        items = raw_p_by_metric[m]
        ps = [x[1] for x in items]
        adj = holm_correct(ps)
        for (path, _p, _d), p_adj in zip(items, adj):
            out["pathologies"][path][m]["p_holm"] = p_adj
            out["pathologies"][path][m]["holm_significant"] = p_adj < 0.05

    # Overall Cohen's d (pooled)
    for m in METRICS:
        true_pool = np.array([r["true"][m] for r in records])
        ctrl_pool = np.array([r[control_key][m] for r in records])
        diffs = true_pool - ctrl_pool
        out["overall"][m] = {
            "true_mean": float(true_pool.mean()),
            "ctrl_mean": float(ctrl_pool.mean()),
            "diff_mean": float(diffs.mean()),
            "cohens_d_paired": cohens_d_paired(diffs),
            "n_significant_pathologies": int(sum(
                out["pathologies"][p][m]["holm_significant"] for p in out["pathologies"]
            )),
        }
    return out


def main():
    output_dir = PROJECT_ROOT / "results" / "cxr"
    table_dir = output_dir / "tables"
    table_dir.mkdir(parents=True, exist_ok=True)

    summary: Dict[str, Any] = {}

    # MedGemma family × 4 attribution methods
    for model in MODELS:
        for method in METHODS:
            path = output_dir / "chexlocalize" / f"{model}_val" / method / "per_sample.jsonl"
            recs = load_per_sample(path)
            if not recs:
                continue
            key = f"{model}/{method}"
            print(f"  {key}: {len(recs)} samples")
            summary[key] = harden_method(recs, control_key="shuffled")

    # Qwen3-VL
    qwen_path = output_dir / "chexlocalize" / "qwen3vl_8b_val" / "per_sample.jsonl"
    qwen_recs = load_per_sample(qwen_path)
    if qwen_recs:
        # Qwen3 records have a different layout; check format
        print(f"  qwen3vl_8b: {len(qwen_recs)} samples (note: limited per-sample metric storage)")

    # DenseNet
    dn_path = output_dir / "densenet_baseline" / "per_sample.jsonl"
    dn_recs = load_per_sample(dn_path)
    if dn_recs:
        print(f"  densenet: {len(dn_recs)} samples (note: stores only sample IDs and pathologies)")

    # Save full JSON
    out_json = output_dir / "stat_hardening.json"
    with open(out_json, "w") as f:
        json.dump(summary, f, indent=2, default=float)
    print(f"\nSaved: {out_json}")

    # LaTeX summary table: for each (model, method) report n_significant_pathologies and pooled Cohen's d
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Statistical hardening of the attribution-method comparison: pooled Cohen's $d$ on paired (true $-$ shuffled) differences and number of CheXlocalize pathologies for which true saliency exceeds shuffled at Holm-Bonferroni-corrected $\alpha{=}0.05$ (out of 10 pathologies tested per metric). $d{<}0.2$: negligible; $0.2{\leq}d{<}0.5$: small; $d{\geq}0.5$: medium or larger.}",
        r"\label{tab:stat_hardening}",
        r"{\footnotesize",
        r"\begin{tabular}{@{}llcccccc@{}}",
        r"\toprule",
        r"& & \multicolumn{2}{c}{Pointing game} & \multicolumn{2}{c}{AMiM} & \multicolumn{2}{c}{Pixel-AP} \\",
        r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
        r"Model & Method & $d$ & $k$/10 & $d$ & $k$/10 & $d$ & $k$/10 \\",
        r"\midrule",
    ]
    for model in ["base", "targeted_lora", "full_lora", "targeted_lora_12k", "full_lora_12k"]:
        for method in METHODS:
            key = f"{model}/{method}"
            if key not in summary:
                continue
            ov = summary[key]["overall"]
            row = f"{model.replace('_', '-')} & {method.replace('_', ' ')} "
            for met in ["pointing_game_hit", "amim", "pixel_ap"]:
                d = ov[met]["cohens_d_paired"]
                k = ov[met]["n_significant_pathologies"]
                row += f"& {d:+.2f} & {k} "
            row += r"\\"
            lines.append(row)
    lines += [
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ]
    out_tex = table_dir / "stat_hardening.tex"
    with open(out_tex, "w") as f:
        f.write("\n".join(lines))
    print(f"Saved: {out_tex}")

    # Print compact summary
    print("\n=== Compact summary (pooled Cohen's d, k/10 Holm-significant pathologies) ===")
    print(f"{'Model':<18}{'Method':<24}{'PG d':>8}{'PG k':>5}{'AMiM d':>9}{'AMiM k':>7}{'AP d':>8}{'AP k':>5}")
    for key, s in summary.items():
        ov = s["overall"]
        pg = ov["pointing_game_hit"]
        am = ov["amim"]
        ap = ov["pixel_ap"]
        model, method = key.split("/")
        print(f"{model:<18}{method:<24}{pg['cohens_d_paired']:+8.2f}{pg['n_significant_pathologies']:>5}"
              f"{am['cohens_d_paired']:+9.2f}{am['n_significant_pathologies']:>7}"
              f"{ap['cohens_d_paired']:+8.2f}{ap['n_significant_pathologies']:>5}")


if __name__ == "__main__":
    main()
