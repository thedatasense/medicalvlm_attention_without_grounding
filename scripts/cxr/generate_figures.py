#!/usr/bin/env python3
"""Generate PDF figures for CXR paper from evaluation JSONL results.

Fig 1: Scatter — flip rate vs text-only agreement (MIMIC, PadChest panels)
Fig 2: Grouped bar — accuracy under original/ROI-only/background-only per model
Fig 3: Box plots — coverage and precision, stratified by flip/non-flip per model
Fig 4: Bar chart — swap sensitivity per model + relationship to flip rate
Fig 5: Risk-coverage curve — error rate vs coverage under varying gate stringency

Reads from results/cxr/{base,targeted_lora,full_lora}/{mimic,padchest}.jsonl
Outputs to results/cxr/figures/fig{1-5}.pdf
"""

import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from scripts.cxr.constants import MODEL_SPECS, RESULTS_BASE
from scripts.cxr.metrics import (
    accuracy,
    accuracy_bg_only,
    accuracy_roi_only,
    compute_risk_coverage,
    coverage_by_flip_status,
    pairwise_flip_rate,
    swap_sensitivity,
    text_only_agreement,
)

MODELS = ["base", "targeted_lora", "full_lora"]
MODEL_LABELS = {k: v["label"] for k, v in MODEL_SPECS.items()}
MODEL_COLORS = {"base": "#1f77b4", "targeted_lora": "#ff7f0e", "full_lora": "#2ca02c"}
DATASETS = ["mimic", "padchest"]
DATASET_LABELS = {"mimic": "MIMIC", "padchest": "PadChest"}


def load_records(model: str, dataset: str):
    """Load JSONL records for a model/dataset pair."""
    path = RESULTS_BASE / model / f"{dataset}.jsonl"
    if not path.exists():
        print(f"  Warning: {path} not found, skipping")
        return []
    records = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def fig1_scatter_flip_vs_textagree(out_dir: Path):
    """Fig 1: Scatter — x=flip rate, y=text-only agreement, 3 points per panel."""
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5), sharey=True)

    for ax, ds in zip(axes, DATASETS):
        for m in MODELS:
            recs = load_records(m, ds)
            if not recs:
                continue
            fr = pairwise_flip_rate(recs)
            ta = text_only_agreement(recs)
            ax.scatter(fr, ta, s=120, c=MODEL_COLORS[m], label=MODEL_LABELS[m],
                       edgecolors="black", linewidths=0.5, zorder=3)
        ax.set_xlabel("Pairwise Flip Rate")
        ax.set_title(DATASET_LABELS[ds])
        ax.set_xlim(-0.02, None)
        ax.set_ylim(-0.02, 1.05)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Text-Only Agreement")
    axes[0].legend(loc="best", fontsize=9)
    fig.suptitle("Flip Rate vs Text-Only Agreement", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "fig1.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig1.pdf")


def fig2_accuracy_bar(out_dir: Path):
    """Fig 2: Grouped bar — accuracy under original/ROI-only/bg-only per model."""
    conditions = ["Original", "ROI-only", "BG-only"]
    x = np.arange(len(MODELS))
    width = 0.25

    fig, ax = plt.subplots(figsize=(8, 5))

    for ci, (cond, acc_fn) in enumerate(zip(conditions, [accuracy, accuracy_roi_only, accuracy_bg_only])):
        vals = []
        for m in MODELS:
            recs = load_records(m, "padchest")
            vals.append(acc_fn(recs) if recs else 0.0)
        bars = ax.bar(x + ci * width, vals, width, label=cond, zorder=3)
        for bar, v in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8)

    ax.set_xticks(x + width)
    ax.set_xticklabels([MODEL_LABELS[m] for m in MODELS])
    ax.set_ylabel("Accuracy")
    ax.set_ylim(0, 1.15)
    ax.set_title("Accuracy: Original vs ROI-only vs Background-only (PadChest)")
    ax.legend(loc="upper right")
    ax.grid(True, alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(out_dir / "fig2.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig2.pdf")


def fig3_grounding_boxplots(out_dir: Path):
    """Fig 3: Box plots — coverage and precision, stratified by flip/non-flip."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for ax, metric_key, title in zip(
        axes,
        ["attn_coverage_orig", "attn_precision_orig"],
        ["Attention Coverage", "Attention Precision"],
    ):
        positions = []
        data = []
        labels = []
        pos = 0

        for m in MODELS:
            recs = load_records(m, "padchest")
            if not recs:
                continue

            # Split by flip status
            flip_vals = []
            noflip_vals = []
            for r in recs:
                v = r.get(metric_key)
                if v is None:
                    continue
                has_flip = any(p.get("flipped", False) for p in r.get("paraphrases", []))
                if has_flip:
                    flip_vals.append(v)
                else:
                    noflip_vals.append(v)

            if noflip_vals:
                data.append(noflip_vals)
                positions.append(pos)
                labels.append(f"{MODEL_LABELS[m]}\nNo Flip")
                pos += 1
            if flip_vals:
                data.append(flip_vals)
                positions.append(pos)
                labels.append(f"{MODEL_LABELS[m]}\nFlip")
                pos += 1
            pos += 0.5  # gap between models

        if data:
            bp = ax.boxplot(data, positions=positions, widths=0.6, patch_artist=True)
            colors = []
            ci = 0
            for m in MODELS:
                recs = load_records(m, "padchest")
                if not recs:
                    continue
                # Two boxes per model (no-flip, flip)
                n_boxes = sum(1 for r in recs if r.get(metric_key) is not None)
                if n_boxes > 0:
                    colors.extend([MODEL_COLORS[m]] * 2)
                    ci += 2
            for patch, color in zip(bp["boxes"], colors[:len(bp["boxes"])]):
                patch.set_facecolor(color)
                patch.set_alpha(0.5)
            ax.set_xticks(positions)
            ax.set_xticklabels(labels, fontsize=8)

        ax.set_ylabel(title)
        ax.set_title(title)
        ax.grid(True, alpha=0.3, axis="y")

    fig.suptitle("Grounding by Flip Status (PadChest bbox)", fontsize=13)
    fig.tight_layout()
    fig.savefig(out_dir / "fig3.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig3.pdf")


def fig4_swap_sensitivity(out_dir: Path):
    """Fig 4: Bar chart — swap sensitivity per model + flip rate overlay."""
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax2 = ax1.twinx()

    x = np.arange(len(MODELS))
    width = 0.35

    swap_vals = []
    flip_vals = []
    for m in MODELS:
        # Average across datasets
        ss_all, fr_all = [], []
        for ds in DATASETS:
            recs = load_records(m, ds)
            if recs:
                ss_all.append(swap_sensitivity(recs))
                fr_all.append(pairwise_flip_rate(recs))
        swap_vals.append(np.mean(ss_all) if ss_all else 0.0)
        flip_vals.append(np.mean(fr_all) if fr_all else 0.0)

    bars1 = ax1.bar(x - width / 2, swap_vals, width, color="#1f77b4", label="Swap Sensitivity", zorder=3)
    bars2 = ax2.bar(x + width / 2, flip_vals, width, color="#ff7f0e", label="Flip Rate", zorder=3)

    ax1.set_xticks(x)
    ax1.set_xticklabels([MODEL_LABELS[m] for m in MODELS])
    ax1.set_ylabel("Swap Sensitivity", color="#1f77b4")
    ax2.set_ylabel("Pairwise Flip Rate", color="#ff7f0e")
    ax1.set_ylim(0, 1.1)
    ax2.set_ylim(0, max(flip_vals) * 1.3 if flip_vals else 1.0)
    ax1.set_title("Swap Sensitivity vs Flip Rate (avg across datasets)")
    ax1.grid(True, alpha=0.3, axis="y")

    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper right")

    fig.tight_layout()
    fig.savefig(out_dir / "fig4.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig4.pdf")


def fig5_risk_coverage(out_dir: Path):
    """Fig 5: Risk-coverage curve — error rate vs coverage under varying gate stringency.

    Design:
    - Three base-model curves: margin-only (dashed), para-only (dotted),
      para+swap (solid black) — distinct line styles, grayscale
    - Per-model summary: open marker = no gate, filled star = full gate
      (full gate adds ROI on PadChest, which is the most stringent config)
    - Colorblind-safe colors (Wong 2011): blue, orange, reddish-purple
    - Legend below figure as compact horizontal strip
    - n= annotation on Targeted LoRA MIMIC full gate (error increases due
      to small admitted sample)
    """
    from matplotlib.lines import Line2D

    margin_thresholds = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0]
    paraphrase_ks = [0, 1, 2, 4]  # 0=no check, 4=all must agree

    # Colorblind-safe (Wong, Nature Methods 2011)
    CB_BLUE = "#0072B2"
    CB_ORANGE = "#E69F00"
    CB_PURPLE = "#CC79A7"
    model_cb = {"base": CB_BLUE, "targeted_lora": CB_ORANGE, "full_lora": CB_PURPLE}
    model_ng_marker = {"base": "o", "targeted_lora": "s", "full_lora": "D"}

    def pareto_frontier(points):
        """Lower-envelope Pareto frontier: as coverage decreases, error decreases.

        Returns non-dominated (coverage, error) pairs sorted by coverage,
        where no other point achieves >= coverage with <= error.
        """
        if not points:
            return []
        # Sort by coverage descending
        pts = sorted(points, key=lambda p: (-p[0], p[1]))
        frontier = [pts[0]]
        min_err = pts[0][1]
        for cov, err in pts[1:]:
            if err < min_err - 1e-9:
                frontier.append((cov, err))
                min_err = err
        frontier.sort()  # ascending coverage for plotting
        return frontier

    fig, axes = plt.subplots(1, 2, figsize=(12, 5.2), sharey=True)

    for ax, ds in zip(axes, DATASETS):
        recs_base = load_records("base", ds)
        if recs_base:
            # --- Curve 1: Confidence-only (sweep τ, no paraphrase check) ---
            margin_pts = []
            for mt in margin_thresholds:
                r = compute_risk_coverage(recs_base, paraphrase_k=0,
                                          margin_threshold=mt)
                if r["n_gated_in"] > 0:
                    margin_pts.append((r["coverage"], r["error_rate"]))
            if margin_pts:
                frontier_m = pareto_frontier(margin_pts)
                mc, me = zip(*frontier_m)
                ax.plot(mc, me, '--', marker='s', markersize=4, color='#888888',
                        linewidth=1.5, zorder=3)

            # --- Curve 2: Paraphrase-only (sweep K, no margin/swap) ---
            para_pts = []
            for pk in paraphrase_ks:
                r = compute_risk_coverage(recs_base, paraphrase_k=pk,
                                          margin_threshold=0.0)
                if r["n_gated_in"] > 0:
                    para_pts.append((r["coverage"], r["error_rate"]))
            if para_pts:
                frontier_p = pareto_frontier(para_pts)
                pc, pe = zip(*frontier_p)
                ax.plot(pc, pe, ':', marker='^', markersize=5, color='#888888',
                        linewidth=1.5, zorder=3)

            # --- Curve 3: Para + swap (sweep K × τ, require_swap=True, no ROI)
            #     Pareto frontier avoids zigzag from non-dominated combos. ---
            combined_pts = []
            for pk in paraphrase_ks:
                for mt in margin_thresholds:
                    r = compute_risk_coverage(
                        recs_base, paraphrase_k=max(pk, 1),
                        require_swap=True, require_roi=False,
                        margin_threshold=mt,
                    )
                    if r["n_gated_in"] > 0:
                        combined_pts.append(
                            (r["coverage"], r["error_rate"]))
            if combined_pts:
                frontier_c = pareto_frontier(combined_pts)
                cc, ce = zip(*frontier_c)
                ax.plot(cc, ce, '-', marker='D', markersize=4, color='black',
                        linewidth=2.0, zorder=4)

        # ---- Per-model summary markers ----
        for mi, m in enumerate(MODELS):
            recs = load_records(m, ds)
            if not recs:
                continue
            no_gate = compute_risk_coverage(recs, paraphrase_k=0,
                                            margin_threshold=0.0)
            full_gate = compute_risk_coverage(
                recs, paraphrase_k=2, require_swap=True,
                require_roi=(ds == "padchest"), margin_threshold=0.0,
            )

            # Slight x-jitter to separate overlapping no-gate markers
            x_jit = (mi - 1) * 0.012

            # No-gate marker (open shape)
            ax.scatter(
                [no_gate["coverage"] + x_jit], [no_gate["error_rate"]],
                marker=model_ng_marker[m], s=80, facecolors='none',
                edgecolors=model_cb[m], linewidths=2.0, zorder=6,
            )

            # Full-gate marker (filled star)
            if full_gate["n_gated_in"] > 0:
                ax.scatter(
                    [full_gate["coverage"]], [full_gate["error_rate"]],
                    marker='*', s=180, c=model_cb[m],
                    edgecolors='black', linewidths=0.5, zorder=6,
                )
                # Targeted LoRA MIMIC anomaly: full gate error > no gate
                if (m == "targeted_lora" and ds == "mimic"
                        and full_gate["error_rate"] > no_gate["error_rate"]):
                    ax.annotate(
                        f'$n$={full_gate["n_gated_in"]}',
                        xy=(full_gate["coverage"], full_gate["error_rate"]),
                        xytext=(full_gate["coverage"] + 0.12,
                                full_gate["error_rate"] + 0.06),
                        fontsize=7, color=model_cb[m],
                        arrowprops=dict(arrowstyle='->', color=model_cb[m],
                                        lw=0.8),
                    )

        ax.set_xlabel("Coverage (fraction answered)", fontsize=11)
        ax.set_title(DATASET_LABELS[ds], fontsize=13, fontweight='bold')
        ax.set_xlim(-0.04, 1.06)
        ax.set_ylim(-0.02, 0.68)
        ax.grid(True, alpha=0.3)

    axes[0].set_ylabel("Error Rate", fontsize=11)

    # ---- Legend: horizontal strip below figure ----
    legend_elements = [
        Line2D([0], [0], linestyle='--', marker='s', color='#888888',
               markersize=4, linewidth=1.5, label='Confidence-only'),
        Line2D([0], [0], linestyle=':', marker='^', color='#888888',
               markersize=5, linewidth=1.5, label='Paraphrase-only'),
        Line2D([0], [0], linestyle='-', marker='D', color='black',
               markersize=4, linewidth=2.0, label='Para + swap'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='none',
               markeredgecolor=CB_BLUE, markersize=8, markeredgewidth=2,
               linestyle='None', label='Base'),
        Line2D([0], [0], marker='s', color='w', markerfacecolor='none',
               markeredgecolor=CB_ORANGE, markersize=7, markeredgewidth=2,
               linestyle='None', label='Targeted LoRA'),
        Line2D([0], [0], marker='D', color='w', markerfacecolor='none',
               markeredgecolor=CB_PURPLE, markersize=7, markeredgewidth=2,
               linestyle='None', label='Full LoRA'),
        Line2D([0], [0], marker='o', color='w', markerfacecolor='none',
               markeredgecolor='#555555', markersize=7, markeredgewidth=1.5,
               linestyle='None', label='No gate'),
        Line2D([0], [0], marker='*', color='w', markerfacecolor='#555555',
               markeredgecolor='black', markersize=10, markeredgewidth=0.5,
               linestyle='None', label='Full gate'),
    ]
    fig.legend(handles=legend_elements, loc='lower center', fontsize=8,
               ncol=4, framealpha=0.95, edgecolor='#cccccc',
               handletextpad=0.4, columnspacing=1.0,
               bbox_to_anchor=(0.5, -0.01))

    fig.tight_layout(rect=[0, 0.09, 1, 1])

    # ---- Save risk-coverage sweep data to JSON for reproducibility ----
    rc_dir = RESULTS_BASE / "risk_coverage"
    rc_dir.mkdir(parents=True, exist_ok=True)

    rc_data = {}
    for ds in DATASETS:
        rc_data[ds] = {}
        for m in MODELS:
            recs = load_records(m, ds)
            if not recs:
                continue
            sweep_results = []
            for pk in paraphrase_ks:
                for mt in margin_thresholds:
                    for rs in [False, True]:
                        for rr in [False, True]:
                            if rr and ds == "mimic":
                                continue
                            result = compute_risk_coverage(
                                recs, paraphrase_k=pk, require_swap=rs,
                                require_roi=rr, margin_threshold=mt,
                            )
                            sweep_results.append({
                                "paraphrase_k": pk,
                                "margin_threshold": mt,
                                "require_swap": rs,
                                "require_roi": rr,
                                **result,
                            })
            rc_data[ds][m] = sweep_results

    with open(rc_dir / "risk_coverage_sweep.json", "w") as f:
        json.dump(rc_data, f, indent=2)
    print(f"  Saved risk-coverage data to {rc_dir / 'risk_coverage_sweep.json'}")

    fig.savefig(out_dir / "fig5_risk_coverage.pdf", bbox_inches="tight", dpi=300)
    plt.close(fig)
    print("  Saved fig5_risk_coverage.pdf")


def fig6_visual_gating_rc(out_dir: Path):
    """Fig 6: Risk-coverage curves for visual entropy gating ablation.

    Reads visual_gating_*.json from results/cxr/visual_gating/ and
    plots RC curves for all 6 gates (A-F) per model/dataset.
    Also generates a bar chart comparing AURC across gates.
    """
    vg_dir = RESULTS_BASE / "visual_gating"
    if not vg_dir.exists():
        print("  Skipping fig6: no visual_gating results found")
        return

    GATE_NAMES = {
        "A": "No gate",
        "B": "Confidence",
        "C": "Paraphrase",
        "D": "Counterfactual",
        "E": "Entropy",
        "F": "Combined",
    }
    GATE_COLORS = {
        "A": "#888888",
        "B": "#1f77b4",
        "C": "#ff7f0e",
        "D": "#2ca02c",
        "E": "#d62728",
        "F": "#9467bd",
    }
    GATE_STYLES = {
        "A": "-",
        "B": "--",
        "C": ":",
        "D": "-.",
        "E": "--",
        "F": "-",
    }

    # Find all visual gating result files (non-smoke)
    result_files = sorted(vg_dir.glob("visual_gating_*_*.json"))
    result_files = [f for f in result_files if "_smoke" not in f.name]

    if not result_files:
        print("  Skipping fig6: no visual_gating result files found")
        return

    # Determine layout: one column per dataset, one row per model
    datasets_found = set()
    models_found = set()
    results = {}
    for fp in result_files:
        with open(fp) as f:
            data = json.load(f)
        key = (data["model"], data["dataset"])
        results[key] = data
        datasets_found.add(data["dataset"])
        models_found.add(data["model"])

    datasets_found = sorted(datasets_found)
    models_found = sorted(models_found)

    # --- RC curves (one panel per model/dataset) ---
    n_panels = len(results)
    if n_panels == 0:
        return

    n_cols = len(datasets_found) if len(datasets_found) > 1 else 1
    n_rows = len(models_found) if len(models_found) > 1 else 1
    fig, axes = plt.subplots(
        n_rows, n_cols,
        figsize=(7 * n_cols, 5.5 * n_rows),
        squeeze=False,
    )

    for ri, model in enumerate(models_found):
        for ci, dataset in enumerate(datasets_found):
            ax = axes[ri][ci]
            key = (model, dataset)
            if key not in results:
                ax.set_visible(False)
                continue

            data = results[key]
            gates = data.get("gates", {})

            for g in ["A", "B", "C", "D", "E", "F"]:
                if g not in gates:
                    continue
                rc = gates[g].get("rc_curve", [])
                if not rc:
                    continue
                covs = [p[0] for p in rc]
                risks = [p[1] for p in rc]
                aurc = gates[g].get("aurc", 0)
                label = f"{g}: {GATE_NAMES[g]} ({aurc:.3f})"
                ax.plot(
                    covs, risks,
                    color=GATE_COLORS[g],
                    linestyle=GATE_STYLES[g],
                    linewidth=2,
                    label=label,
                )

            ax.set_xlabel("Coverage", fontsize=11)
            ax.set_ylabel("Selective Risk", fontsize=11)
            ml = MODEL_LABELS.get(model, model)
            dl = DATASET_LABELS.get(dataset, dataset)
            ax.set_title(f"{ml} / {dl}", fontsize=12)
            ax.set_xlim(0, 1.02)
            ax.set_ylim(-0.01, None)
            ax.legend(fontsize=8, loc="upper left")
            ax.grid(True, alpha=0.3)

    fig.suptitle("Risk-Coverage Curves: Gate Ablation", fontsize=14)
    fig.tight_layout()
    fig.savefig(out_dir / "fig6_visual_gating_rc.pdf", bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig6_visual_gating_rc.pdf")

    # --- AURC bar chart (one panel per dataset, grouped by gate, bars per model) ---
    n_ds = len(datasets_found)
    fig2, axes2 = plt.subplots(1, n_ds, figsize=(7 * n_ds, 5), squeeze=False)
    gate_list = ["A", "B", "C", "D", "E", "F"]
    x = np.arange(len(gate_list))
    width = 0.8 / max(len(models_found), 1)

    for di, dataset in enumerate(datasets_found):
        ax2 = axes2[0][di]
        for mi, model in enumerate(models_found):
            aurcs = []
            ci_los = []
            ci_his = []
            for g in gate_list:
                key = (model, dataset)
                if key in results and g in results[key].get("gates", {}):
                    aurc = results[key]["gates"][g]["aurc"]
                    ci = results[key]["gates"][g].get("aurc_ci", [aurc, aurc])
                    aurcs.append(aurc)
                    ci_los.append(aurc - ci[0])
                    ci_his.append(ci[1] - aurc)
                else:
                    aurcs.append(0)
                    ci_los.append(0)
                    ci_his.append(0)

            offset = (mi - len(models_found) / 2 + 0.5) * width
            ax2.bar(
                x + offset, aurcs, width,
                yerr=[ci_los, ci_his],
                label=MODEL_LABELS.get(model, model),
                color=MODEL_COLORS.get(model, "#333333"),
                capsize=3, zorder=3,
            )

        ax2.set_xticks(x)
        ax2.set_xticklabels(
            [f"{g}\n{GATE_NAMES[g]}" for g in gate_list], fontsize=9,
        )
        ax2.set_ylabel("AURC (lower is better)", fontsize=11)
        dl = DATASET_LABELS.get(dataset, dataset)
        ax2.set_title(f"AURC Comparison — {dl}", fontsize=13)
        ax2.legend(fontsize=9)
        ax2.grid(True, alpha=0.3, axis="y")

    fig2.tight_layout()
    fig2.savefig(out_dir / "fig6_aurc_comparison.pdf", bbox_inches="tight")
    plt.close(fig2)
    print("  Saved fig6_aurc_comparison.pdf")


def main():
    out_dir = RESULTS_BASE / "figures"
    out_dir.mkdir(parents=True, exist_ok=True)
    print(f"Generating figures to {out_dir}")

    fig1_scatter_flip_vs_textagree(out_dir)
    fig2_accuracy_bar(out_dir)
    fig3_grounding_boxplots(out_dir)
    fig4_swap_sensitivity(out_dir)
    fig5_risk_coverage(out_dir)
    fig6_visual_gating_rc(out_dir)

    print("\nAll figures generated.")


if __name__ == "__main__":
    main()
