#!/usr/bin/env python3
"""Generate LaTeX tables for CXR paper from evaluation JSONL results.

Table 1: Model | Dataset | Pairwise Flip | Q-level Flip | Accuracy |
         Text-Only Agree | Swap Sensitivity
Table 2: Model | Flip Status | Coverage | Precision (PadChest bbox only)
Table 3: Deployment safety gate results
Table 4: Grounding sanity suite (Task A)
Table 5: Causal grounding score (Task B)

Reads from results/cxr/{base,targeted_lora,full_lora}/{mimic,padchest}.jsonl
         results/cxr/grounding_sanity/grounding_sanity_report.json
         results/cxr/causal_grounding/causal_grounding_report.json
Outputs to results/cxr/tables/table{1-5}.tex
"""

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.cxr.constants import MODEL_SPECS, RESULTS_BASE
from scripts.cxr.metrics import (
    accuracy,
    coverage_by_flip_status,
    pairwise_flip_rate,
    question_level_flip_rate,
    swap_sensitivity,
    text_only_agreement,
)

MODELS = ["base", "targeted_lora", "full_lora"]
MODEL_LABELS = {k: v["label"] for k, v in MODEL_SPECS.items()}
DATASETS = ["mimic", "padchest"]
DATASET_LABELS = {"mimic": "MIMIC", "padchest": "PadChest"}


def load_records(model: str, dataset: str):
    path = RESULTS_BASE / model / f"{dataset}.jsonl"
    if not path.exists():
        return []
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def pct(v: float) -> str:
    """Format as percentage string."""
    return f"{v * 100:.1f}\\%"


def table1(out_dir: Path):
    """Table 1: Main comparison metrics."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Safety evaluation across models and datasets. "
        r"Lower flip rates and higher swap sensitivity indicate more robust, "
        r"image-reliant models.}",
        r"\label{tab:main_results}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Model & Dataset & Pairwise Flip & Q-level Flip & Accuracy & "
        r"Text-Only Agree & Swap Sens. \\",
        r"\midrule",
    ]

    for mi, m in enumerate(MODELS):
        for di, ds in enumerate(DATASETS):
            recs = load_records(m, ds)
            if not recs:
                pfr = qlf = acc = toa = ss = "--"
            else:
                pfr = pct(pairwise_flip_rate(recs))
                qlf = pct(question_level_flip_rate(recs))
                acc = pct(accuracy(recs))
                toa = pct(text_only_agreement(recs))
                ss = pct(swap_sensitivity(recs))

            model_cell = MODEL_LABELS[m] if di == 0 else ""
            lines.append(
                f"{model_cell} & {DATASET_LABELS[ds]} & {pfr} & {qlf} & "
                f"{acc} & {toa} & {ss} \\\\"
            )
        if mi < len(MODELS) - 1:
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])

    tex = "\n".join(lines)
    out_path = out_dir / "table1.tex"
    with open(out_path, "w") as f:
        f.write(tex)
    print(f"  Saved {out_path}")
    return tex


def table2(out_dir: Path):
    """Table 2: Grounding by flip status (PadChest bbox only)."""
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Attention grounding by flip status (PadChest, bbox subset). "
        r"Coverage and precision measure overlap between high-attention regions "
        r"and ground-truth bounding boxes.}",
        r"\label{tab:grounding}",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Model & Flip Status & Coverage & Precision & $N$ \\",
        r"\midrule",
    ]

    for mi, m in enumerate(MODELS):
        recs = load_records(m, "padchest")
        if not recs:
            for status in ["No Flip", "Flip"]:
                model_cell = MODEL_LABELS[m] if status == "No Flip" else ""
                lines.append(f"{model_cell} & {status} & -- & -- & -- \\\\")
        else:
            cbs = coverage_by_flip_status(recs)
            for si, (key, label) in enumerate([("no_flip", "No Flip"), ("flip", "Flip")]):
                model_cell = MODEL_LABELS[m] if si == 0 else ""
                d = cbs[key]
                if d["n"] > 0:
                    cov = f"{d['coverage']:.3f}"
                    prec = f"{d['precision']:.3f}"
                    n = str(d["n"])
                else:
                    cov = prec = n = "--"
                lines.append(f"{model_cell} & {label} & {cov} & {prec} & {n} \\\\")
        if mi < len(MODELS) - 1:
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}",
        r"\end{table}",
    ])

    tex = "\n".join(lines)
    out_path = out_dir / "table2.tex"
    with open(out_path, "w") as f:
        f.write(tex)
    print(f"  Saved {out_path}")
    return tex


def table3(out_dir: Path):
    """Table 3: Deployment safety gate results."""
    gate_path = RESULTS_BASE / "deployment_gate.json"
    if not gate_path.exists():
        print(f"  Skipping table 3: {gate_path} not found (run run_deployment_gate.py first)")
        return None

    with open(gate_path) as f:
        summaries = json.load(f)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Deployment safety gate. Cases are admitted only when "
        r"paraphrases agree and the model shows image reliance (swap sensitivity or "
        r"ROI sensitivity). Gating raises accuracy and eliminates nearly all flips, "
        r"while abstaining disproportionately catches wrong answers.}",
        r"\label{tab:deployment_gate}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccccc}",
        r"\toprule",
        r"Model & Dataset & Gated In & Acc (gated) & Acc (all) & "
        r"Flip (gated) & \% Wrong Out \\",
        r"\midrule",
    ]

    prev_model = None
    for s in summaries:
        model_cell = MODEL_LABELS.get(s["model"], s["model"])
        if model_cell == prev_model:
            model_cell = ""
        else:
            if prev_model is not None:
                lines.append(r"\midrule")
            prev_model = model_cell

        ds_label = DATASET_LABELS.get(s["dataset"], s["dataset"])
        lines.append(
            f"{model_cell} & {ds_label} & "
            f"{pct(s['frac_gated_in'])} & "
            f"{pct(s['accuracy_gated_in'])} & "
            f"{pct(s['accuracy_all'])} & "
            f"{pct(s['flip_rate_gated_in'])} & "
            f"{pct(s['wrong_in_gated_out'])} \\\\"
        )

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])

    tex = "\n".join(lines)
    out_path = out_dir / "table3.tex"
    with open(out_path, "w") as f:
        f.write(tex)
    print(f"  Saved {out_path}")
    return tex


def _fmt_ci(ci_tuple):
    """Format a (mean, lo, hi) tuple as 'mean (lo-hi)'."""
    if ci_tuple is None or (isinstance(ci_tuple, (list, tuple)) and len(ci_tuple) < 3):
        return "--"
    mean, lo, hi = ci_tuple
    return f"{mean:.3f} ({lo:.3f}--{hi:.3f})"


def table4(out_dir: Path):
    """Table 4: Grounding sanity suite — bbox controls + layer sweep."""
    report_path = RESULTS_BASE / "grounding_sanity" / "grounding_sanity_report.json"
    if not report_path.exists():
        print(f"  Skipping table 4: {report_path} not found")
        return None

    with open(report_path) as f:
        report = json.load(f)

    # ---- Table 4a: Bbox controls per model ----
    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Grounding sanity: attention overlap with true bounding box vs "
        r"control conditions (95\% bootstrap CI). True box coverage is not "
        r"significantly higher than any control, confirming attention grounding "
        r"is at chance.}",
        r"\label{tab:grounding_sanity}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccl}",
        r"\toprule",
        r"Model & Condition & Coverage (95\% CI) & Precision (95\% CI) & $N$ \\",
        r"\midrule",
    ]

    conditions = [
        ("true_box", "True box"),
        ("shifted", "Shifted (30\\%)"),
        ("random_far", "Random far"),
        ("random_sized", "Random sized"),
    ]

    for mi, model_name in enumerate(MODELS):
        # Try new key format (with method suffix) first, fall back to legacy
        key = f"bbox_controls_{model_name}_raw_attention_mean"
        if key not in report:
            key = f"bbox_controls_{model_name}"
        if key not in report:
            continue
        data = report[key]
        n = data.get("n", "--")

        for ci_idx, (cond_key, cond_label) in enumerate(conditions):
            model_cell = MODEL_LABELS[model_name] if ci_idx == 0 else ""
            cov_ci = _fmt_ci(data.get(cond_key, {}).get("coverage"))
            prec_ci = _fmt_ci(data.get(cond_key, {}).get("precision"))
            n_str = str(n) if ci_idx == 0 else ""
            lines.append(f"{model_cell} & {cond_label} & {cov_ci} & {prec_ci} & {n_str} \\\\")
        if mi < len(MODELS) - 1:
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])

    tex = "\n".join(lines)
    out_path = out_dir / "table4a.tex"
    with open(out_path, "w") as f:
        f.write(tex)
    print(f"  Saved {out_path}")

    # ---- Table 4b: Layer sweep ----
    if "layer_sweep" in report:
        ls = report["layer_sweep"]
        lines_b = [
            r"\begin{table}[t]",
            r"\centering",
            r"\caption{Layer sweep: attention overlap with true vs shifted bounding box "
            r"across different layer groups (base model, 95\% bootstrap CI). "
            r"No layer group shows true coverage reliably above shifted.}",
            r"\label{tab:layer_sweep}",
            r"\begin{tabular}{lccc}",
            r"\toprule",
            r"Layer Group & True Cov. (95\% CI) & Shifted Cov. (95\% CI) & True $>$ Shifted? \\",
            r"\midrule",
        ]

        group_labels = {
            "default_10_20": "10--20 (default)",
            "early_2_8": "2--8 (early)",
            "mid_10_16": "10--16 (mid)",
            "late_18_26": "18--26 (late)",
            "layer_10": "Layer 10",
            "layer_14": "Layer 14",
            "layer_17": "Layer 17",
            "layer_20": "Layer 20",
            "layer_24": "Layer 24",
        }
        display_order = [
            "default_10_20", "early_2_8", "mid_10_16", "late_18_26",
            "layer_10", "layer_14", "layer_17", "layer_20", "layer_24",
        ]

        for gname in display_order:
            if gname not in ls:
                continue
            gdata = ls[gname]
            label = group_labels.get(gname, gname)
            true_ci = _fmt_ci(gdata.get("true_coverage"))
            shifted_ci = _fmt_ci(gdata.get("shifted_coverage"))
            verdict = "Yes" if gdata.get("true_gt_shifted", False) else "No"
            lines_b.append(f"{label} & {true_ci} & {shifted_ci} & {verdict} \\\\")

        lines_b.extend([
            r"\bottomrule",
            r"\end{tabular}",
            r"\end{table}",
        ])

        tex_b = "\n".join(lines_b)
        out_path_b = out_dir / "table4b.tex"
        with open(out_path_b, "w") as f:
            f.write(tex_b)
        print(f"  Saved {out_path_b}")
        return tex + "\n\n" + tex_b

    return tex


def table5(out_dir: Path):
    """Table 5: Causal grounding score."""
    report_path = RESULTS_BASE / "causal_grounding" / "causal_grounding_report.json"
    if not report_path.exists():
        print(f"  Skipping table 5: {report_path} not found")
        return None

    with open(report_path) as f:
        report = json.load(f)

    lines = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Causal grounding: margin change when ablating the finding region "
        r"(bbox) vs a random same-size region. A positive causal grounding score "
        r"indicates the model depends more on the true finding location than random "
        r"regions. Stratified by flip status with 95\% bootstrap CI.}",
        r"\label{tab:causal_grounding}",
        r"\resizebox{\textwidth}{!}{%",
        r"\begin{tabular}{llccc}",
        r"\toprule",
        r"Model & Stratum & Bbox CE (95\% CI) & Random CE (95\% CI) & "
        r"Causal Score (95\% CI) \\",
        r"\midrule",
    ]

    for mi, model_name in enumerate(MODELS):
        if model_name not in report:
            continue
        data = report[model_name]

        strata = [("All", "all"), ("No Flip", "no_flip"), ("Flip", "flip")]
        for si, (label, key) in enumerate(strata):
            model_cell = MODEL_LABELS[model_name] if si == 0 else ""

            bbox_ce = _fmt_ci(data.get("bbox_causal_effect", {}).get(key))
            random_ce = "--"
            causal_score = "--"
            if "random_causal_effect" in data:
                random_ce = _fmt_ci(data["random_causal_effect"].get(key))
            if "causal_grounding_score" in data:
                causal_score = _fmt_ci(data["causal_grounding_score"].get(key))

            lines.append(
                f"{model_cell} & {label} & {bbox_ce} & {random_ce} & {causal_score} \\\\"
            )

        if mi < len(MODELS) - 1:
            lines.append(r"\midrule")

    lines.extend([
        r"\bottomrule",
        r"\end{tabular}}",
        r"\end{table}",
    ])

    tex = "\n".join(lines)
    out_path = out_dir / "table5.tex"
    with open(out_path, "w") as f:
        f.write(tex)
    print(f"  Saved {out_path}")
    return tex


def main():
    out_dir = RESULTS_BASE / "tables"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Generating tables to {out_dir}")

    t1 = table1(out_dir)
    t2 = table2(out_dir)
    t3 = table3(out_dir)
    t4 = table4(out_dir)
    t5 = table5(out_dir)

    print("\n--- Table 1 ---")
    print(t1)
    print("\n--- Table 2 ---")
    print(t2)
    if t3:
        print("\n--- Table 3 ---")
        print(t3)
    if t4:
        print("\n--- Table 4 ---")
        print(t4)
    if t5:
        print("\n--- Table 5 ---")
        print(t5)
    print("\nAll tables generated.")


if __name__ == "__main__":
    main()
