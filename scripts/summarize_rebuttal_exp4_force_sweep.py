#!/usr/bin/env python3
"""Summarize the 5-target repeated force sweep on 50 fixed OMol25 graphs & 50 OMat24 compositions."""

from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from zatom2.generation_evaluation import _average_ranks, _pearson, compute_force_consistency_metrics

ROOT = Path(__file__).resolve().parents[1]
OUT_DIR = ROOT / "logs/analysis/rebuttal_exp4_force_sweep"
TARGETS = (0.05, 0.25, 1.0, 2.5, 5.0)


def summarize_domain(domain: str, eval_dir: Path) -> dict[str, Any]:
    csv_path = eval_dir / "uma_force_consistency.csv"
    metrics_path = eval_dir / "metrics.json"
    if not csv_path.exists() or not metrics_path.exists():
        raise FileNotFoundError(f"Missing outputs in {eval_dir}")

    base_metrics = json.loads(metrics_path.read_text())
    rows = []
    with csv_path.open() as handle:
        reader = csv.DictReader(handle)
        for row in reader:
            target_id = row["target_id"]
            base_target_id = target_id.rsplit("_force_", 1)[0]
            cond_force = float(row["conditioning_mean_force_norm_eV_per_angstrom"])
            uma_force_str = row["uma_mean_force_norm_eV_per_angstrom"]
            uma_max_str = row["uma_force_max_eV_per_angstrom"]
            uma_rms_str = row["uma_force_rms_eV_per_angstrom"]
            uma_energy_str = row["uma_energy_per_atom_eV"]
            scored = uma_force_str not in ("", None, "None")
            rows.append(
                {
                    "sample_index": int(row["sample_index"]),
                    "target_id": target_id,
                    "base_target_id": base_target_id,
                    "target_force": round(cond_force, 4),
                    "scored": scored,
                    "uma_mean_force": float(uma_force_str) if scored else None,
                    "uma_max_force": float(uma_max_str) if scored else None,
                    "uma_rms_force": float(uma_rms_str) if scored else None,
                    "uma_energy_per_atom": float(uma_energy_str) if scored else None,
                }
            )

    by_target: dict[float, list[dict[str, Any]]] = defaultdict(list)
    by_base_graph: dict[str, dict[float, dict[str, Any]]] = defaultdict(dict)
    for r in rows:
        by_target[r["target_force"]].append(r)
        by_base_graph[r["base_target_id"]][r["target_force"]] = r

    per_target_summary = {}
    for t in TARGETS:
        t_rows = by_target[round(t, 4)]
        scored_rows = [r for r in t_rows if r["scored"]]
        mean_forces = np.array([r["uma_mean_force"] for r in scored_rows], dtype=np.float64)
        max_forces = np.array([r["uma_max_force"] for r in scored_rows], dtype=np.float64)
        rms_forces = np.array([r["uma_rms_force"] for r in scored_rows], dtype=np.float64)
        per_target_summary[f"{t:.2f}"] = {
            "target_force_eV_per_angstrom": t,
            "num_attempted": len(t_rows),
            "num_scored": len(scored_rows),
            "uma_scored_rate": len(scored_rows) / len(t_rows) if t_rows else 0.0,
            "uma_mean_force_mean": float(mean_forces.mean()) if len(mean_forces) else None,
            "uma_mean_force_median": float(np.median(mean_forces)) if len(mean_forces) else None,
            "uma_mean_force_q25": float(np.quantile(mean_forces, 0.25)) if len(mean_forces) else None,
            "uma_mean_force_q75": float(np.quantile(mean_forces, 0.75)) if len(mean_forces) else None,
            "uma_force_max_mean": float(max_forces.mean()) if len(max_forces) else None,
            "uma_force_max_median": float(np.median(max_forces)) if len(max_forces) else None,
            "uma_force_rms_mean": float(rms_forces.mean()) if len(rms_forces) else None,
            "uma_force_rms_median": float(np.median(rms_forces)) if len(rms_forces) else None,
        }

    # Within-graph / within-composition monotonicity across the 5 force targets
    within_spearmans = []
    within_pearsons = []
    pairwise_concordant = 0
    pairwise_total = 0
    high_vs_low_ratios = []
    high_gt_low_count = 0
    complete_graphs = 0

    for base_id, t_map in sorted(by_base_graph.items()):
        avail = [
            (t, t_map[round(t, 4)]["uma_mean_force"])
            for t in TARGETS
            if round(t, 4) in t_map and t_map[round(t, 4)]["scored"]
        ]
        if len(avail) == len(TARGETS):
            complete_graphs += 1
        if len(avail) >= 2:
            xs = np.array([a[0] for a in avail], dtype=np.float64)
            ys = np.array([a[1] for a in avail], dtype=np.float64)
            sp = _pearson(_average_ranks(xs), _average_ranks(ys))
            pe = _pearson(xs, ys)
            if sp is not None:
                within_spearmans.append(sp)
            if pe is not None:
                within_pearsons.append(pe)
            for i in range(len(avail)):
                for j in range(i + 1, len(avail)):
                    pairwise_total += 1
                    if avail[j][1] > avail[i][1]:
                        pairwise_concordant += 1
        if (
            round(0.05, 4) in t_map
            and round(5.0, 4) in t_map
            and t_map[round(0.05, 4)]["scored"]
            and t_map[round(5.0, 4)]["scored"]
        ):
            f_low = t_map[round(0.05, 4)]["uma_mean_force"]
            f_high = t_map[round(5.0, 4)]["uma_mean_force"]
            if f_low > 0:
                high_vs_low_ratios.append(f_high / f_low)
            if f_high > f_low:
                high_gt_low_count += 1

    pooled_targets = [r["target_force"] for r in rows if r["scored"]]
    pooled_preds = [r["uma_mean_force"] for r in rows if r["scored"]]
    pooled_consistency = compute_force_consistency_metrics(
        pooled_targets,
        pooled_preds,
        cutoff=1.0,
        auroc_cutoffs=(0.5, 0.75, 1.0, 2.0),
    )

    return {
        "domain": domain,
        "num_fixed_targets": len(by_base_graph),
        "num_total_samples": len(rows),
        "num_scored_samples": sum(1 for r in rows if r["scored"]),
        "overall_uma_scored_rate": sum(1 for r in rows if r["scored"]) / len(rows) if rows else 0.0,
        "complete_5_of_5_scored_targets": complete_graphs,
        "per_target": per_target_summary,
        "within_target_monotonicity": {
            "num_evaluated_graphs": len(within_spearmans),
            "within_graph_spearman_mean": float(np.mean(within_spearmans)) if within_spearmans else None,
            "within_graph_spearman_median": float(np.median(within_spearmans)) if within_spearmans else None,
            "within_graph_pearson_mean": float(np.mean(within_pearsons)) if within_pearsons else None,
            "within_graph_pearson_median": float(np.median(within_pearsons)) if within_pearsons else None,
            "positive_spearman_count": int(sum(s > 0 for s in within_spearmans)),
            "positive_spearman_rate": float(np.mean([s > 0 for s in within_spearmans])) if within_spearmans else None,
            "pairwise_ordering_concordance": pairwise_concordant / pairwise_total if pairwise_total else None,
            "pairwise_concordant_pairs": pairwise_concordant,
            "pairwise_total_pairs": pairwise_total,
            "target_5p0_gt_0p05_count": high_gt_low_count,
            "target_5p0_over_0p05_ratio_median": float(np.median(high_vs_low_ratios)) if high_vs_low_ratios else None,
            "target_5p0_over_0p05_ratio_mean": float(np.mean(high_vs_low_ratios)) if high_vs_low_ratios else None,
        },
        "pooled_force_consistency": pooled_consistency,
        "generation_metrics": base_metrics.get("generation", {}),
        "structure_prediction_metrics": base_metrics.get("structure_prediction", {}),
    }


def main() -> None:
    summary = {}
    for domain in ("omol25", "omat24"):
        eval_dir = OUT_DIR / f"zatom2_l_{domain}_sweep"
        if eval_dir.exists():
            summary[domain] = summarize_domain(domain, eval_dir)
    out_path = OUT_DIR / "force_sweep_summary.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"Wrote {out_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
