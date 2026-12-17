#!/usr/bin/env python3
"""Summarize and orchestrate evaluations for Zatom-2 (V) 10-epoch rebuttal continuations.

Provides subcommands for:
1. ``summarize-table9``: Extract Table 9 structure-prediction metrics (both guided
   CFG=2 and unguided CFG=off) and Appendix E.1 outlier diagnostics across
   intermediate (+2, +5) and final (+10) continuation checkpoints.
2. ``select-scope-checkpoint``: Apply the frozen Table 3/11 96-backbone sweep
   selection rule (maximum designability, ties broken by lower mean nearest-train
   TM-score, then earlier step).
3. ``run-scope-3seed``: Build and execute 3-seed (42, 43, 44) ID (1,027) and OOD
   (1,024) SCOPe-2k evaluation contracts using ``repeat_table3_sampling.py``.
4. ``summarize-scope-3seed``: Aggregate 3-seed mean +/- sample std (ddof=1)
   metrics matching Table 3, Table 11, and Table 12.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import fcntl
import json
import math
import os
import re
import signal
import sys
import threading
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
PERLMUTTER_DIR = REPO_ROOT / "scripts" / "perlmutter"
SCRIPTS_DIR = REPO_ROOT / "scripts"
for _dir in (SCRIPTS_DIR, PERLMUTTER_DIR):
    if str(_dir) not in sys.path:
        sys.path.insert(0, str(_dir))

TABLE9_REFERENCE = {
    "Zatom-2 (IV) [80ep, 10/1/1]": {
        "omat24_cfg2": {
            "match_rate": 0.446,
            "median_norm_rms_dist": 0.225,
            "median_mean_force_norm": 2.765,
            "target_median_ae": 1.703,
        },
        "omat24_nocfg": {
            "target_median_ae": 1.21,
            "target_mae": 8.9903,
            "pct_gt_10": 0.152,
        },
        "omol25_cfg2": {
            "mean_rmsd": 1.708,
            "median_rmsd": 1.675,
            "mean_force_norm": 2.138,
            "target_mae": 0.787,
            "auroc": 0.787,
        },
    },
    "Zatom-2 (V) [80ep, 0.25/0.05/0.05]": {
        "omat24_cfg2": {
            "match_rate": 0.294,
            "median_norm_rms_dist": 0.349,
            "median_mean_force_norm": 32.458,
            "target_median_ae": 30.553,
        },
        "omat24_nocfg": {
            "target_median_ae": 1.09,
            "target_mae": 16.3534,
            "pct_gt_10": 0.126,
            "count_gt_100": 26,
            "share_gt_100": 0.741,
        },
        "omol25_cfg2": {
            "mean_rmsd": 1.762,
            "median_rmsd": 1.729,
            "mean_force_norm": 1.953,
            "target_mae": 0.637,
            "auroc": 0.801,
        },
    },
    "Zatom-2 (VI) [270M, 80ep, 0.25/0.05/0.05]": {
        "omat24_cfg2": {
            "match_rate": 0.460,
            "median_norm_rms_dist": 0.321,
            "median_mean_force_norm": 18.867,
            "target_median_ae": 17.380,
        },
        "omol25_cfg2": {
            "mean_rmsd": 1.723,
            "median_rmsd": 1.743,
            "mean_force_norm": 1.211,
            "target_mae": 1.214,
            "auroc": 0.818,
        },
    },
}


def _safe_float(value: Any) -> float | None:
    """Parse a finite float or return ``None``."""
    if value in (None, ""):
        return None
    try:
        parsed = float(value)
    except (TypeError, ValueError):
        return None
    return parsed if math.isfinite(parsed) else None


def extract_omat24_eval_metrics(eval_dir: Path) -> dict[str, Any] | None:
    """Extract Table 9 and Appendix E.1 OMat24 metrics from an evaluation folder.

    Args:
        eval_dir: Directory produced by ``zatom2.cli evaluate-generation``.

    Returns:
        Parsed dictionary of structure-prediction and force-outlier metrics, or
        ``None`` if ``metrics.json`` is not present.
    """
    metrics_path = eval_dir / "metrics.json"
    if not metrics_path.is_file():
        return None
    metrics = json.loads(metrics_path.read_text())
    sp = metrics.get("structure_prediction", {})
    fc = metrics.get("force_consistency", {})
    uma = metrics.get("uma", {})

    result: dict[str, Any] = {
        "eval_dir": str(eval_dir),
        "num_samples": metrics.get("evaluation", {}).get("num_samples"),
        "match_rate": _safe_float(sp.get("material_match_rate_top1")),
        "median_norm_rms_dist": _safe_float(
            sp.get("material_normalized_rms_dist_median_top1")
        ),
        "mean_norm_rms_dist": _safe_float(
            sp.get("material_normalized_rms_dist_mean_top1")
        ),
        "mean_force_norm": _safe_float(uma.get("uma_mean_force_norm_mean")),
        "force_max_mean": _safe_float(uma.get("uma_force_max_mean")),
        "force_max_median": _safe_float(uma.get("uma_force_max_median")),
        "uma_scored_rate": _safe_float(uma.get("uma_scored_rate")),
        "target_mae": _safe_float(fc.get("mae_eV_per_angstrom")),
        "auroc": _safe_float(fc.get("auroc")),
        "spearman": _safe_float(fc.get("spearman")),
    }

    csv_path = eval_dir / "uma_force_consistency.csv"
    if csv_path.is_file():
        with csv_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        uma_norms = [
            v
            for row in rows
            if (v := _safe_float(row.get("uma_mean_force_norm_eV_per_angstrom")))
            is not None
        ]
        abs_errors = [
            v
            for row in rows
            if (v := _safe_float(row.get("absolute_error_eV_per_angstrom"))) is not None
        ]
        if uma_norms:
            result["median_mean_force_norm"] = float(np.median(uma_norms))
        if abs_errors:
            arr = np.asarray(abs_errors, dtype=np.float64)
            total_err = float(np.sum(arr))
            gt_10 = arr > 10.0
            gt_100 = arr > 100.0
            result["target_median_ae"] = float(np.median(arr))
            result["num_paired"] = int(arr.size)
            result["count_gt_10"] = int(np.sum(gt_10))
            result["pct_gt_10"] = float(np.mean(gt_10))
            result["count_gt_100"] = int(np.sum(gt_100))
            result["pct_gt_100"] = float(np.mean(gt_100))
            result["share_gt_100"] = (
                float(np.sum(arr[gt_100]) / total_err) if total_err > 0.0 else 0.0
            )
    return result


def extract_omol25_eval_metrics(eval_dir: Path) -> dict[str, Any] | None:
    """Extract Table 9 OMol25 structure-prediction metrics from an evaluation folder.

    Args:
        eval_dir: Directory produced by ``zatom2.cli evaluate-generation``.

    Returns:
        Parsed dictionary of OMol25 structure-prediction metrics, or ``None`` if
        ``metrics.json`` is not present.
    """
    metrics_path = eval_dir / "metrics.json"
    if not metrics_path.is_file():
        return None
    metrics = json.loads(metrics_path.read_text())
    sp = metrics.get("structure_prediction", {})
    fc = metrics.get("force_consistency", {})
    uma = metrics.get("uma", {})
    gen = metrics.get("generation", {})

    result: dict[str, Any] = {
        "eval_dir": str(eval_dir),
        "num_samples": metrics.get("evaluation", {}).get("num_samples"),
        "mean_rmsd": _safe_float(sp.get("molecule_best_rmsd_mean_top1")),
        "median_rmsd": _safe_float(sp.get("molecule_best_rmsd_median_top1")),
        "mean_force_norm": _safe_float(uma.get("uma_mean_force_norm_mean")),
        "force_max_mean": _safe_float(uma.get("uma_force_max_mean")),
        "force_max_median": _safe_float(uma.get("uma_force_max_median")),
        "uma_scored_rate": _safe_float(uma.get("uma_scored_rate")),
        "target_mae": _safe_float(fc.get("mae_eV_per_angstrom")),
        "auroc": _safe_float(fc.get("auroc")),
        "valid_rate": _safe_float(gen.get("valid_rate")),
        "posebusters_rate": _safe_float(gen.get("posebusters_rate")),
    }
    csv_path = eval_dir / "uma_force_consistency.csv"
    if csv_path.is_file():
        with csv_path.open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        uma_norms = [
            v
            for row in rows
            if (v := _safe_float(row.get("uma_mean_force_norm_eV_per_angstrom")))
            is not None
        ]
        abs_errors = [
            v
            for row in rows
            if (v := _safe_float(row.get("absolute_error_eV_per_angstrom"))) is not None
        ]
        if uma_norms:
            result["median_mean_force_norm"] = float(np.median(uma_norms))
        if abs_errors:
            result["target_median_ae"] = float(np.median(abs_errors))
    return result


def extract_generation_eval_metrics(eval_dir: Path) -> dict[str, Any] | None:
    """Extract Table 1 unconditional generation metrics when present."""
    metrics_path = eval_dir / "metrics.json"
    if not metrics_path.is_file():
        return None
    metrics = json.loads(metrics_path.read_text())
    return {
        "eval_dir": str(eval_dir),
        "generation": metrics.get("generation", {}),
        "force_consistency": metrics.get("force_consistency", {}),
        "uma": metrics.get("uma", {}),
    }


def _fmt(val: float | None, digits: int = 3) -> str:
    """Format an optional float with fixed decimal places."""
    if val is None or not math.isfinite(val):
        return "--"
    return f"{val:.{digits}f}"


def summarize_table9_directory(eval_root: Path) -> dict[str, Any]:
    """Summarize all checkpoint subdirectories under ``eval_root``.

    Args:
        eval_root: Root directory containing ``epoch-XXXX`` evaluation folders.

    Returns:
        Summary payload written to JSON and Markdown.
    """
    eval_root.mkdir(parents=True, exist_ok=True)
    checkpoints: dict[str, Any] = {}
    for child in sorted(eval_root.iterdir()):
        if not child.is_dir():
            continue
        omat_cfg2 = extract_omat24_eval_metrics(child / "omat24_sp_cfg2")
        omat_nocfg = extract_omat24_eval_metrics(child / "omat24_sp_nocfg")
        omol_cfg2 = extract_omol25_eval_metrics(child / "omol25_sp_cfg2")
        omol_gen = extract_generation_eval_metrics(child / "omol25_gen_cfg2")
        omat_gen = extract_generation_eval_metrics(child / "omat24_gen_cfg2")
        if any(
            x is not None
            for x in (omat_cfg2, omat_nocfg, omol_cfg2, omol_gen, omat_gen)
        ):
            checkpoints[child.name] = {
                "omat24_cfg2": omat_cfg2,
                "omat24_nocfg": omat_nocfg,
                "omol25_cfg2": omol_cfg2,
                "omol25_gen_cfg2": omol_gen,
                "omat24_gen_cfg2": omat_gen,
            }

    payload = {
        "eval_root": str(eval_root),
        "reference": TABLE9_REFERENCE,
        "checkpoints": checkpoints,
    }
    json_out = eval_root / "table9_continuation_summary.json"
    json_out.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")

    lines = [
        f"# Table 9 & Appendix E.1 Continuation Summary (`{eval_root.name}`)",
        "",
        "## OMat24 Structure Prediction (500 Targets)",
        "",
        "| Checkpoint / Model | Setting | Match ↑ | Med. Norm. RMS ↓ | Med. ||F|| ↓ | Target Med. AE ↓ | Target MAE ↓ | >10 eV/Å (%) | >100 eV/Å (# / % err) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        "| Zatom-2 (IV) [ref] | CFG=2 | 0.446 | 0.225 | 2.765 | 1.703 | -- | -- | -- |",
        "| Zatom-2 (V) [ref] | CFG=2 | 0.294 | 0.349 | 32.458 | 30.553 | -- | -- | -- |",
        "| Zatom-2 (VI) [ref] | CFG=2 | 0.460 | 0.321 | 18.867 | 17.380 | -- | -- | -- |",
        "| Zatom-2 (IV) [ref] | No CFG | -- | -- | -- | 1.210 | 8.990 | 15.2% | -- |",
        "| Zatom-2 (V) [ref] | No CFG | -- | -- | -- | 1.090 | 16.353 | 12.6% | 26 (74.1%) |",
    ]
    for ckpt_name, entry in checkpoints.items():
        for setting_key, setting_label in (
            ("omat24_cfg2", "CFG=2"),
            ("omat24_nocfg", "No CFG"),
        ):
            m = entry.get(setting_key)
            if not m:
                continue
            pct10 = (
                f"{100.0 * m['pct_gt_10']:.1f}%"
                if m.get("pct_gt_10") is not None
                else "--"
            )
            gt100 = (
                f"{m['count_gt_100']} ({100.0 * m['share_gt_100']:.1f}%)"
                if m.get("count_gt_100") is not None
                and m.get("share_gt_100") is not None
                else "--"
            )
            lines.append(
                f"| **{ckpt_name}** | {setting_label} | "
                f"{_fmt(m.get('match_rate'))} | "
                f"{_fmt(m.get('median_norm_rms_dist'))} | "
                f"{_fmt(m.get('median_mean_force_norm'))} | "
                f"{_fmt(m.get('target_median_ae'))} | "
                f"{_fmt(m.get('target_mae'))} | "
                f"{pct10} | {gt100} |"
            )

    lines.extend(
        [
            "",
            "## OMol25 Structure Prediction (500 Targets, CFG=2)",
            "",
            "| Checkpoint / Model | Mean RMSD ↓ | Med. RMSD ↓ | Mean ||F|| ↓ | Target MAE ↓ | AUROC ↑ |",
            "| :--- | :---: | :---: | :---: | :---: | :---: |",
            "| Zatom-2 (IV) [ref] | 1.708 | 1.675 | 2.138 | 0.787 | 0.787 |",
            "| Zatom-2 (V) [ref] | 1.762 | 1.729 | 1.953 | 0.637 | 0.801 |",
            "| Zatom-2 (VI) [ref] | 1.723 | 1.743 | 1.211 | 1.214 | 0.818 |",
        ]
    )
    for ckpt_name, entry in checkpoints.items():
        m = entry.get("omol25_cfg2")
        if not m:
            continue
        lines.append(
            f"| **{ckpt_name}** | "
            f"{_fmt(m.get('mean_rmsd'))} | "
            f"{_fmt(m.get('median_rmsd'))} | "
            f"{_fmt(m.get('mean_force_norm'))} | "
            f"{_fmt(m.get('target_mae'))} | "
            f"{_fmt(m.get('auroc'))} |"
        )

    md_out = eval_root / "table9_continuation_summary.md"
    md_out.write_text("\n".join(lines) + "\n")
    return payload


def _parse_step_for_tiebreak(row: dict[str, str]) -> int:
    """Extract numeric step or epoch index for deterministic tie-breaking."""
    for key in ("ckpt_path", "checkpoint", "step_name", "row_id", "step"):
        text = str(row.get(key) or "")
        match = re.search(r"step-(\d+)", text)
        if match:
            return int(match.group(1))
        match_epoch = re.search(r"epoch-(\d+)", text)
        if match_epoch:
            return 10_000_000 + int(match_epoch.group(1))
    step_text = str(row.get("step") or "").strip()
    if step_text.isdigit():
        return int(step_text)
    return 99_999_999


def select_best_scope_checkpoint(
    sweep_summary_csv: Path,
    paper_metrics_csv: Path | None = None,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Select the winning SCOPe-2k checkpoint from a 96-backbone validation sweep.

    Follows the exact rule frozen in ``logs/analysis/scope_best_20260919/manifest.json``:
    maximum designability (<1.5 A best-of-8 scRMSD), ties resolved by lower mean
    nearest-training TM-score, then earlier training step.

    Args:
        sweep_summary_csv: ``summary.csv`` produced by the 96-backbone sweep script.
        paper_metrics_csv: Optional ``paper_metrics.csv`` from ``run_scope_paper_metrics.sh``
            providing ``mean_nearest_train_tm`` for tie-breaking.
        output_json: Optional file path to persist the selected checkpoint metadata.

    Returns:
        Dictionary containing ``checkpoint``, ``step``, ``designability``,
        ``mean_nearest_train_tm``, and ranked candidates.
    """
    with sweep_summary_csv.open(newline="") as handle:
        sweep_rows = list(csv.DictReader(handle))

    tm_by_output_root: dict[str, float] = {}
    tm_by_ckpt: dict[str, float] = {}
    if paper_metrics_csv is not None and paper_metrics_csv.is_file():
        with paper_metrics_csv.open(newline="") as handle:
            for row in csv.DictReader(handle):
                tm_val = _safe_float(row.get("mean_nearest_train_tm"))
                if tm_val is None:
                    continue
                if row.get("output_root"):
                    tm_by_output_root[str(Path(row["output_root"]).resolve())] = tm_val
                if row.get("checkpoint"):
                    tm_by_ckpt[str(Path(row["checkpoint"]).resolve())] = tm_val

    candidates: list[dict[str, Any]] = []
    for row in sweep_rows:
        complete = str(row.get("complete", "")).strip().lower() in {"1", "true", "yes"}
        n_backbones = int(_safe_float(row.get("n_backbones")) or 0)
        designability = _safe_float(row.get("designability"))
        ckpt_str = str(row.get("checkpoint") or row.get("ckpt_path") or "").strip()
        if not complete or n_backbones <= 0 or designability is None or not ckpt_str:
            continue
        ckpt_resolved = str(Path(ckpt_str).resolve())
        out_root = (
            str(Path(row["output_root"]).resolve()) if row.get("output_root") else ""
        )
        mean_tm = tm_by_output_root.get(out_root, tm_by_ckpt.get(ckpt_resolved, 1.0))
        step_order = _parse_step_for_tiebreak(row)
        candidates.append(
            {
                "checkpoint": ckpt_resolved,
                "checkpoint_name": Path(ckpt_resolved).name,
                "step_order": step_order,
                "n_backbones": n_backbones,
                "designability": designability,
                "mean_nearest_train_tm": mean_tm,
                "mean_min_scrmsd": _safe_float(row.get("mean_min_scRMSD")),
                "output_root": out_root,
            }
        )

    if not candidates:
        raise ValueError(f"No completed sweep checkpoints found in {sweep_summary_csv}")

    # Sort best-first: highest designability, lowest mean_nearest_train_tm, earliest step.
    candidates.sort(
        key=lambda c: (
            -round(c["designability"], 8),
            round(c["mean_nearest_train_tm"], 8),
            c["step_order"],
        )
    )
    winner = candidates[0]
    selection = {
        "selection_rule": (
            "Maximum sweep designability; ties resolved by lower mean "
            "nearest-training TM, then earlier step."
        ),
        "selected": winner,
        "candidates": candidates,
    }
    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(selection, indent=2) + "\n")
    return selection


def build_scope_3seed_runs(
    *,
    checkpoint: Path,
    model_key: str,
    output_root: Path,
    account: str = "",
    seeds: tuple[int, ...] = (42, 43, 44),
    cohorts: tuple[str, ...] = ("id", "ood"),
    assets_dir: Path | None = None,
    atomworks_data_dir: Path | None = None,
    venv_dir: Path | None = None,
    zevals_venv_dir: Path | None = None,
    time_limit: str = "04:00:00",
) -> list[dict[str, Any]]:
    """Build ``repeat_table3_sampling.py`` run contracts for an arbitrary checkpoint."""
    import repeat_table3_sampling as rts

    ckpt = checkpoint.resolve()
    if not ckpt.is_file() or not os.access(ckpt, os.R_OK):
        raise ValueError(f"Missing readable checkpoint: {ckpt}")
    stat = ckpt.stat()

    resolved_assets_dir = assets_dir or Path(
        os.environ.get("SCOPE_ARTIFACTS_DIR", str(REPO_ROOT / "artifacts/scope"))
    )
    resolved_atomworks_dir = atomworks_data_dir or Path(
        os.environ.get("ATOMWORKS_DATA_PATH", str(REPO_ROOT / "data/atomworks"))
    )
    ns = argparse.Namespace(
        assets_dir=resolved_assets_dir,
        atomworks_data_dir=resolved_atomworks_dir,
        ccd_mirror_dir=resolved_atomworks_dir / "ccd",
        venv=(venv_dir or (REPO_ROOT / ".venv")),
        zevals_venv=(zevals_venv_dir or (REPO_ROOT / ".venv_scope_paper_eval")),
        account=account,
        time=time_limit,
    )
    common = rts.environment(ns)
    # Match November 2026 worker concurrency for fast TM-align/MMseqs aggregation.
    common["PAIR_WORKERS"] = "32"
    common["MMSEQS_THREADS"] = "32"
    common["TMALIGN_CHUNK_SIZE"] = "16"

    sources = {name: rts.file_hash(REPO_ROOT / name) for name in rts.SOURCE_FILES}
    runs: list[dict[str, Any]] = []
    for seed in seeds:
        for cohort in cohorts:
            lengths, repeats = rts.COHORTS[cohort]
            tag = f"{model_key}_{cohort}_samplingseed{seed}"
            root = output_root.resolve() / tag
            env = {
                **common,
                "SAMPLING_SEED": str(seed),
                "RUN_NAME": model_key,
                "GENERATION_PACKAGE": "zatom2",
                "OBJECTIVE": "flow_matching",
                "GENERATION_MODULE": "zatom2.cli",
                "CKPT_PATH": str(ckpt),
                "RUN_TAG": tag,
                "OUTPUT_ROOT": str(root),
                "MPLCONFIGDIR": str(root / ".mplconfig"),
                "LENGTHS": ",".join(map(str, lengths)),
                "SAMPLES_PER_LENGTH": str(repeats),
                "N_GENERATIONS": str(len(lengths) * repeats),
                "ALLOW_OOD_FIXED_LENGTHS": str(int(cohort != "id")),
            }
            runs.append(
                {
                    "version": 1,
                    "model": model_key,
                    "cohort": cohort,
                    "sampling_seed": seed,
                    "environment": env,
                    "checkpoint_size": stat.st_size,
                    "checkpoint_mtime_ns": stat.st_mtime_ns,
                    "source_sha256": sources,
                }
            )
    return runs


def _backbone_length(backbone_entry: dict[str, Any]) -> int:
    """Resolve residue length from explicit `length` field or `len<N>` sample name."""
    if "length" in backbone_entry and backbone_entry["length"] is not None:
        return int(backbone_entry["length"])
    sample_name = str(
        backbone_entry.get("sample") or backbone_entry.get("backbone_pdb") or ""
    )
    match = re.search(r"(?:^|_)len(\d+)(?:_|$|\.)", sample_name)
    if match:
        return int(match.group(1))
    raise KeyError(
        f"Cannot resolve residue length from backbone entry: {backbone_entry!r}"
    )


def summarize_scope_3seed_results(
    *,
    model_key: str,
    repeats_root: Path,
    summary_out_dir: Path,
    seeds: tuple[int, ...] = (42, 43, 44),
    cohorts: tuple[str, ...] = ("id", "ood"),
) -> dict[str, Any]:
    """Aggregate 3-seed SCOPe-2k Table 3/11/12 metrics with sample std (ddof=1)."""
    summary_out_dir.mkdir(parents=True, exist_ok=True)
    aggregated: dict[str, Any] = {
        "model_key": model_key,
        "repeats_root": str(repeats_root),
        "seeds": list(seeds),
        "cohorts": {},
    }

    for cohort in cohorts:
        per_seed: list[dict[str, Any]] = []
        for seed in seeds:
            tag = f"{model_key}_{cohort}_samplingseed{seed}"
            cohort_root = repeats_root / tag
            adv_csv = cohort_root / "paper_metrics" / "advanced_metrics_summary.csv"
            if not adv_csv.is_file():
                continue
            with adv_csv.open(newline="") as handle:
                rows = list(csv.DictReader(handle))
            if not rows:
                continue
            row = rows[0]
            seed_entry: dict[str, Any] = {
                "seed": seed,
                "designability_pct": 100.0 * float(row["designability_best_of_8_rate"]),
                "per_sequence_success_pct": 100.0
                * float(row["designability_per_sequence_success_rate"]),
                "diversity_clusters": float(
                    row["diversity_best_of_8_n_clusters_at_0_5"]
                ),
                "novelty_tm_geo_pct": 100.0
                * float(row["novelty_best_of_8_novel_rate_max_tm_geo_lt_0_5"]),
                "novelty_tm_avg_pct": 100.0
                * float(row["novelty_best_of_8_novel_rate_max_tm_avg_lt_0_5"]),
                "novelty_tm_query_pct": 100.0
                * float(row["novelty_best_of_8_novel_rate_max_tm_lt_0_5"]),
            }

            details_path = cohort_root / "self_consistency_details.json"
            if details_path.is_file():
                details = json.loads(details_path.read_text())
                backbones = details.get("per_backbone", [])
                if backbones:
                    strict_1a = [
                        1.0 if float(b["min_scRMSD"]) < 1.0 else 0.0 for b in backbones
                    ]
                    seed_entry["designability_lt_1p0_pct"] = 100.0 * float(
                        np.mean(strict_1a)
                    )
                    lo_range, hi_range = (
                        ((50, 88), (89, 128))
                        if cohort == "id"
                        else ((129, 192), (193, 256))
                    )
                    for bin_label, (lo, hi) in (
                        (f"{lo_range[0]}_{lo_range[1]}", lo_range),
                        (f"{hi_range[0]}_{hi_range[1]}", hi_range),
                    ):
                        in_bin = [
                            1.0 if float(b["min_scRMSD"]) < 1.5 else 0.0
                            for b in backbones
                            if lo <= _backbone_length(b) <= hi
                        ]
                        if in_bin:
                            seed_entry[f"designability_bin_{bin_label}_pct"] = (
                                100.0 * float(np.mean(in_bin))
                            )
            per_seed.append(seed_entry)

        metric_keys = sorted(
            {k for entry in per_seed for k in entry.keys() if k != "seed"}
        )
        stats: dict[str, Any] = {}
        for key in metric_keys:
            vals = [float(entry[key]) for entry in per_seed if key in entry]
            stats[key] = {
                "mean": float(np.mean(vals)) if vals else None,
                "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
                "n_seeds": len(vals),
                "values": vals,
            }
        aggregated["cohorts"][cohort] = {"per_seed": per_seed, "stats": stats}

    json_path = summary_out_dir / "scope_3seed_summary.json"
    json_path.write_text(json.dumps(aggregated, indent=2, sort_keys=True) + "\n")

    md_lines = [
        f"# SCOPe-2k 3-Seed Transfer Summary (`{model_key}`)",
        "",
        "| Cohort | Designability (%) ↑ | Per-seq. success (%) ↑ | Diversity (#clusters) ↑ | Novelty (%, TM_geo) ↑ | Novelty (%, TM_avg) ↑ | <1.0 Å (%) ↑ |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for cohort in cohorts:
        st = aggregated["cohorts"].get(cohort, {}).get("stats", {})
        if not st:
            continue

        def _ms(k: str, digits: int = 2) -> str:
            item = st.get(k)
            if not item or item.get("mean") is None:
                return "--"
            return f"{item['mean']:.{digits}f} ± {item['std']:.{digits}f}"

        md_lines.append(
            f"| **{cohort.upper()}** | "
            f"{_ms('designability_pct', 2)} | "
            f"{_ms('per_sequence_success_pct', 2)} | "
            f"{_ms('diversity_clusters', 1)} | "
            f"{_ms('novelty_tm_geo_pct', 2)} | "
            f"{_ms('novelty_tm_avg_pct', 2)} | "
            f"{_ms('designability_lt_1p0_pct', 1)} |"
        )

    md_path = summary_out_dir / "scope_3seed_summary.md"
    md_path.write_text("\n".join(md_lines) + "\n")
    return aggregated


def _cmd_summarize_table9(args: argparse.Namespace) -> None:
    payload = summarize_table9_directory(args.eval_root)
    print(
        f"Wrote Table 9 summary ({len(payload['checkpoints'])} checkpoint(s)) to "
        f"{args.eval_root / 'table9_continuation_summary.md'}"
    )


def _cmd_select_scope_checkpoint(args: argparse.Namespace) -> None:
    selection = select_best_scope_checkpoint(
        sweep_summary_csv=args.sweep_summary_csv,
        paper_metrics_csv=args.paper_metrics_csv,
        output_json=args.output_json,
    )
    print(selection["selected"]["checkpoint"])


def _cmd_run_scope_3seed(args: argparse.Namespace) -> None:
    import repeat_table3_sampling as rts

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    cohorts = tuple(c.strip() for c in args.cohorts.split(",") if c.strip())
    runs = build_scope_3seed_runs(
        checkpoint=args.checkpoint,
        model_key=args.model_key,
        output_root=args.output_root,
        account=args.account,
        seeds=seeds,
        cohorts=cohorts,
        time_limit=args.time,
    )
    rts.preflight(runs)
    for run in runs:
        env = run["environment"]
        print(f"{env['RUN_TAG']}: {env['N_GENERATIONS']} backbones; {env['CKPT_PATH']}")
    if args.dry_run:
        print("Preflight passed. Dry run: no files written or jobs submitted.")
        return

    args.output_root.mkdir(parents=True, exist_ok=True)
    lock_path = args.output_root / f".launcher.{args.model_key}.lock"
    with lock_path.open("w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        stop = threading.Event()

        def _interrupted(signum: int, frame: Any) -> None:
            del signum, frame
            stop.set()

        old_handlers = {
            sig: signal.signal(sig, _interrupted)
            for sig in (signal.SIGINT, signal.SIGTERM)
        }
        try:
            with concurrent.futures.ThreadPoolExecutor(
                max_workers=args.max_jobs
            ) as pool:
                futures = [
                    pool.submit(rts.execute_run, run, args.max_attempts, stop)
                    for run in runs
                ]
                for future in concurrent.futures.as_completed(futures):
                    try:
                        future.result()
                    except BaseException:
                        stop.set()
                        raise
            if stop.is_set():
                raise SystemExit("Stopped; rerun the same command to resume.")
        finally:
            for sig, handler in old_handlers.items():
                signal.signal(sig, handler)

    summarize_scope_3seed_results(
        model_key=args.model_key,
        repeats_root=args.output_root,
        summary_out_dir=args.summary_out_dir,
        seeds=seeds,
        cohorts=cohorts,
    )
    print(f"Completed 3-seed SCOPe evaluation -> {args.summary_out_dir}")


def _cmd_summarize_scope_3seed(args: argparse.Namespace) -> None:
    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip())
    cohorts = tuple(c.strip() for c in args.cohorts.split(",") if c.strip())
    summarize_scope_3seed_results(
        model_key=args.model_key,
        repeats_root=args.repeats_root,
        summary_out_dir=args.summary_out_dir,
        seeds=seeds,
        cohorts=cohorts,
    )
    print(
        f"Wrote 3-seed SCOPe summary to {args.summary_out_dir / 'scope_3seed_summary.md'}"
    )


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_t9 = sub.add_parser("summarize-table9")
    p_t9.add_argument("--eval-root", type=Path, required=True)
    p_t9.set_defaults(func=_cmd_summarize_table9)

    p_sel = sub.add_parser("select-scope-checkpoint")
    p_sel.add_argument("--sweep-summary-csv", type=Path, required=True)
    p_sel.add_argument("--paper-metrics-csv", type=Path, default=None)
    p_sel.add_argument("--output-json", type=Path, default=None)
    p_sel.set_defaults(func=_cmd_select_scope_checkpoint)

    p_run = sub.add_parser("run-scope-3seed")
    p_run.add_argument("--checkpoint", type=Path, required=True)
    p_run.add_argument("--model-key", required=True)
    p_run.add_argument(
        "--output-root",
        type=Path,
        default=REPO_ROOT / "logs" / "table3_inference_repeats",
    )
    p_run.add_argument("--summary-out-dir", type=Path, required=True)
    p_run.add_argument("--account", default="m4790")
    p_run.add_argument("--seeds", default="42,43,44")
    p_run.add_argument("--cohorts", default="id,ood")
    p_run.add_argument("--max-jobs", type=int, default=1)
    p_run.add_argument("--max-attempts", type=int, default=120)
    p_run.add_argument("--time", default="04:00:00")
    p_run.add_argument("--dry-run", action="store_true")
    p_run.set_defaults(func=_cmd_run_scope_3seed)

    p_sum = sub.add_parser("summarize-scope-3seed")
    p_sum.add_argument("--model-key", required=True)
    p_sum.add_argument(
        "--repeats-root",
        type=Path,
        default=REPO_ROOT / "logs" / "table3_inference_repeats",
    )
    p_sum.add_argument("--summary-out-dir", type=Path, required=True)
    p_sum.add_argument("--seeds", default="42,43,44")
    p_sum.add_argument("--cohorts", default="id,ood")
    p_sum.set_defaults(func=_cmd_summarize_scope_3seed)

    return parser


def main(argv: list[str] | None = None) -> None:
    """CLI entry point."""
    parser = build_parser()
    args = parser.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
