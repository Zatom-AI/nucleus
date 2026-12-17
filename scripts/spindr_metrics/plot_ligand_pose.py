#!/usr/bin/env python3
"""Render the complete SPINDR sweep, including protein-aligned ligand pose RMSD."""

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("MPLCONFIGDIR", str(args.output / ".matplotlib"))
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    from matplotlib.colors import ListedColormap

    with (args.results / "checkpoint_metrics.csv").open() as f:
        cohorts = list(csv.DictReader(f))
    audit = json.loads((args.results / "ligand_pose_audit.json").read_text())
    if audit["smoke_test"] or not cohorts or len(cohorts) != audit["cohorts"]:
        raise ValueError("Plot requires a complete, audited input cohort table")
    steps = sorted({int(r["optimizer_step"]) for r in cohorts})
    series = sorted(
        {(r["model"], r["method"]) for r in cohorts},
        key=lambda x: (x[0], x[1] != "LigandMPNN"),
    )
    colors = {"RFD3": "#C66A27", "Zatom-2": "#246DB1"}
    styles = {"LigandMPNN": ("-", "o"), "Direct": ("--", "s")}
    lookup = {(r["model"], r["method"], int(r["optimizer_step"])): r for r in cohorts}
    if len(lookup) != len(cohorts):
        raise ValueError("Duplicate cohort identities")
    plt.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 11,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.titleweight": "bold",
            "savefig.dpi": 190,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )

    def curve(ax, key, title, ylabel):
        for model, method in series:
            y = [
                float(lookup[model, method, s][key])
                if lookup.get((model, method, s), {}).get(key)
                else np.nan
                for s in steps
            ]
            line, mark = styles[method]
            ax.plot(
                np.array(steps) / 1000,
                y,
                color=colors.get(
                    model, f"C{sorted({m for m,a in series}).index(model)}"
                ),
                linestyle=line,
                marker=mark,
                markersize=5,
                linewidth=2,
                label=f"{model} · {method}",
            )
        ax.set(
            title=title,
            ylabel=ylabel,
            xlabel="Optimizer updates (thousands)",
            xlim=(steps[0] / 1000 - 1.5, steps[-1] / 1000 + 1.5),
        )
        ax.set_xticks(np.array(steps) / 1000)
        ax.grid(axis="y", color="#DFE4E9", linewidth=0.75)
        ax.set_axisbelow(True)
        ax.set_ylim(bottom=0)
        ax.title.set_fontsize(12)

    metrics = [
        (
            "designability_lt_1_5A_pct",
            "Protein designability: scRMSD < 1.5 Å",
            "Backbones (%)",
        ),
        (
            "designability_lt_2_0A_pct",
            "Secondary threshold: scRMSD < 2 Å",
            "Backbones (%)",
        ),
        (
            "mean_min_scrmsd_A",
            "Mean protein scRMSD after cofolding ↓",
            f"Cα RMSD (Å) · best of {audit.get("ligandmpnn_sequences_per_backbone", 8)} / direct 1",
        ),
        (
            "mean_native_global_iptm",
            "Native global cofold ipTM ↑",
            "Mean over all candidate cofolds",
        ),
        (
            "mean_ipsae2_A_to_L",
            "Protein A → ligand L ipSAE2 ↑",
            "Mean over all candidates · d₀ = 2 Å",
        ),
        (
            "mean_ligand_pose_rmsd_at_best_protein_A",
            "Ligand pose: protein-best candidate ↓",
            "Mean heavy-atom RMSD (Å)",
        ),
        (
            "mean_all_candidate_ligand_pose_rmsd_A",
            "Ligand pose: all candidates ↓",
            "Mean heavy-atom RMSD (Å)",
        ),
        (
            "mean_min_ligand_pose_rmsd_A",
            "Ligand pose: ligand-best candidate ↓",
            f"Mean minimum RMSD (Å) · best of {audit.get("ligandmpnn_sequences_per_backbone", 8)} / direct 1",
        ),
    ]
    fig, axes = plt.subplots(3, 3, figsize=(17, 13.2))
    for ax, settings in zip(axes.flat, metrics):
        curve(ax, *settings)
    ax = axes[2, 2]
    counts = np.array(
        [
            [
                int(lookup.get((m, a, s), {}).get("ligand_pose_defined_candidates", -1))
                for s in steps
            ]
            for m, a in series
        ]
    )
    expected = np.array(
        [
            [
                int(lookup.get((m, a, s), {}).get("ligand_pose_expected_candidates", 0))
                for s in steps
            ]
            for m, a in series
        ]
    )
    ax.imshow(
        (counts == expected).astype(int),
        cmap=ListedColormap(["#EABF77", "#28557D"]),
        vmin=0,
        vmax=1,
        aspect="auto",
    )
    for i in range(len(series)):
        for j in range(len(steps)):
            ax.text(
                j,
                i,
                str(counts[i, j]) if counts[i, j] >= 0 else "—",
                ha="center",
                va="center",
                fontsize=9,
                color="white" if counts[i, j] == expected[i, j] else "#4D5661",
            )
    ax.set_xticks(range(len(steps)), [f"{s/1000:g}" for s in steps])
    ax.set_yticks(range(len(series)), [f"{m}\n{a}" for m, a in series], fontsize=9)
    ax.set(
        title="Completion: scored ligand cofolds",
        xlabel="Optimizer updates (thousands)",
    )
    ax.title.set_fontsize(12)
    ax.tick_params(axis="both", length=0)
    fig.suptitle(
        "SPINDR · protein and ligand-pose checkpoint progression",
        y=0.982,
        fontsize=18,
        fontweight="bold",
    )
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="upper center",
        bbox_to_anchor=(0.5, 0.95),
        ncol=4,
        frameon=False,
        fontsize=11,
    )
    captions = [
        f"Each cohort: {audit.get('expected_backbones_per_cohort',96)} paired backbones. Holo cofolds; missing checkpoint/method combinations are unavailable, never zero.",
        f"Protein metrics: best of {audit.get('ligandmpnn_sequences_per_backbone',8)} LigandMPNN / direct 1. Interface metrics: all-candidate means. Protocol is recorded in source evaluations.",
        "Ligand pose: heavy-atom RMSD to the generated ligand after protein Cα alignment; chemistry-aware atom matching, no ligand realignment.",
        "Protein-best and ligand-best may select different candidates; ligand-best alone does not require a correctly recovered protein backbone.",
        f"Ligand scores: {audit['scores'].get('ok',0):,} / {audit['candidates']:,}; {len(cohorts)} method-checkpoint cohorts. No pLDDT gate. Equal updates do not imply equal sample exposure.",
    ]
    for y, line in zip([0.092, 0.074, 0.056, 0.038, 0.020], captions):
        fig.text(0.5, y, line, ha="center", fontsize=10)
    fig.tight_layout(rect=(0, 0.12, 1, 0.92), h_pad=2.4, w_pad=2.2)
    for ext in ["png", "pdf", "svg"]:
        tmp = args.output / f"checkpoint_sweep.tmp.{ext}"
        fig.savefig(tmp, format=ext)
        tmp.replace(args.output / f"checkpoint_sweep.{ext}")
    plt.close(fig)
    report = {
        "checkpoint_metrics_sha256": hashlib.sha256(
            (args.results / "checkpoint_metrics.csv").read_bytes()
        ).hexdigest(),
        "ligand_pose_audit_sha256": hashlib.sha256(
            (args.results / "ligand_pose_audit.json").read_bytes()
        ).hexdigest(),
        "plot_code_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "cohorts": len(cohorts),
        "ligand_pose_scores": int(counts[counts >= 0].sum()),
        "metrics": [x[0] for x in metrics],
        "new_oracle_calls": 0,
    }
    (args.output / "ligand_pose_plot_audit.json").write_text(
        json.dumps(report, indent=2) + "\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
