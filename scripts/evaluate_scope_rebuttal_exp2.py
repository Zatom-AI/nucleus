#!/usr/bin/env python3
"""Experiment 2 Rebuttal Analysis (Reviewer 9Hmr W2/Q3):
1. Equal-Count Subsampled Cluster Diversity (M = 500 designable structures per model,
   100 bootstrap draws without replacement across 3 seeds) from cached all-to-all
   TM-align matrices (`tmalign_tm_matrix.csv`), plus normalized cluster fraction
   (#clusters / #designable) and overall cluster yield (#clusters / #attempted).
2. Length-Bin Breakdown of Designability and Per-Sequence Success across
   in-distribution (50-88, 89-128) and OOD length-extrapolation (129-192, 193-256)
   bins across 3 seeds.
3. Sensitivity to scRMSD thresholds (< 1.0, < 1.5, < 2.0 A) and ESMFold2 pLDDT
   gating (ungated vs. pLDDT > 70 / > 75 / > 80), including native SCOPe-2k
   training-domain base-rate calibration.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import json
import os
import re
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCOPE_ARTIFACTS_DIR = Path(
    os.environ.get("SCOPE_ARTIFACTS_DIR", str(REPO_ROOT / "artifacts/scope"))
)
OUT_DIR_DEFAULT = (
    REPO_ROOT / "logs/analysis/rebuttal_exp2_novelty_diversity_sensitivity"
)

MODELS = ["rfd3", "scratch", "joint_no_fc", "joint_fc", "joint_properties_fc"]
ALL_MODELS = MODELS + [
    "s_scratch",
    "s_i_uncond_no_fc",
    "s_ii_uncond_fc",
    "s_iii_joint_fc",
]
MODEL_LABELS = {
    "rfd3": "RFdiffusion3",
    "scratch": "Scratch",
    "joint_no_fc": "Zatom-2 (IV w/o FC)",
    "joint_fc": "Zatom-2 (IV)",
    "joint_properties_fc": "Zatom-2 (V)",
    "s_scratch": "Zatom-2-S (Scratch)",
    "s_i_uncond_no_fc": "Zatom-2-S (I)",
    "s_ii_uncond_fc": "Zatom-2-S (II)",
    "s_iii_joint_fc": "Zatom-2-S (III)",
}
SEEDS = [42, 43, 44]
COHORTS = ["id", "ood"]


def get_cohort_root(model: str, cohort: str, seed: int) -> Path:
    """Resolve the self-consistency evaluation root directory for (model, cohort, seed)."""
    repeats_cand = (
        REPO_ROOT
        / f"logs/table3_inference_repeats/{model}_{cohort}_samplingseed{seed}"
    )
    if repeats_cand.is_dir():
        return repeats_cand
    if seed == 42:
        if cohort == "id":
            if model == "rfd3":
                return (
                    SCOPE_ARTIFACTS_DIR
                    / "self_consistency/paper_table4/scope_best_rfd3_n1027/"
                    "rfd3_step00030000_esmfold2_n1027"
                )
            return REPO_ROOT / "logs/analysis/scope_best_20260919" / model
        elif cohort == "ood":
            if model == "rfd3":
                return (
                    SCOPE_ARTIFACTS_DIR
                    / "self_consistency/length_extrapolation/"
                    "rfd3_step-00030000_esmfold2_n1024_len129_256"
                )
            return (
                REPO_ROOT / "logs/analysis/scope_length_extrapolation_20260919" / model
            )
    raise ValueError(f"Unsupported (model={model}, cohort={cohort}, seed={seed})")


def get_tm_matrix_path(model: str, cohort: str, seed: int) -> Path:
    """Resolve the cached all-to-all TM-align matrix path for (model, cohort, seed)."""
    root = get_cohort_root(model, cohort, seed)
    candidates: list[Path] = []
    row_id = f"{model}_{cohort}_samplingseed{seed}"
    candidates.append(
        root
        / "paper_metrics"
        / row_id
        / "structural_diversity/all_backbones/tmalign_tm_matrix.csv"
    )
    if seed == 42:
        if cohort == "id":
            candidates.extend(
                [
                    root / "diversity/tmalign_tm_matrix.csv",
                    SCOPE_ARTIFACTS_DIR
                    / f"table3/advanced_novelty_diversity_sc1p5_20260924/table3a_{model}/"
                    "structural_diversity/all_backbones/tmalign_tm_matrix.csv",
                    SCOPE_ARTIFACTS_DIR
                    / f"table3/advanced_novelty_diversity_20260924/table3a_{model}/"
                    "structural_diversity/all_backbones/tmalign_tm_matrix.csv",
                    root
                    / "paper_metrics"
                    / root.name
                    / "structural_diversity/all_backbones/tmalign_tm_matrix.csv",
                ]
            )
        elif cohort == "ood":
            candidates.extend(
                [
                    root / "diversity/129-256/tmalign_tm_matrix.csv",
                    root / "diversity/tmalign_tm_matrix.csv",
                    SCOPE_ARTIFACTS_DIR
                    / f"table3/advanced_novelty_diversity_sc1p5_20260924/table3b_primary_{model}/"
                    "structural_diversity/all_backbones/tmalign_tm_matrix.csv",
                    SCOPE_ARTIFACTS_DIR
                    / f"table3/advanced_novelty_diversity_20260924/table3b_primary_{model}/"
                    "structural_diversity/all_backbones/tmalign_tm_matrix.csv",
                    root
                    / "paper_metrics"
                    / root.name
                    / "structural_diversity/all_backbones/tmalign_tm_matrix.csv",
                ]
            )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Could not find tmalign_tm_matrix.csv for ({model}, {cohort}, {seed}). "
        f"Checked: {[str(c) for c in candidates]}"
    )


def sample_length(sample_name: str, fallback_seq: str = "") -> int:
    """Extract residue length from sample name or fallback sequence."""
    m = re.search(r"(?:^|_)len(\d+)(?:_|$)", sample_name)
    if m:
        return int(m.group(1))
    if fallback_seq:
        return len(fallback_seq.strip())
    raise ValueError(f"Cannot determine length for sample {sample_name}")


def parse_cif_ca_plddt(cif_path_str: str) -> float:
    """Parse mean C-alpha pLDDT (_atom_site.B_iso_or_equiv) from an ESMFold2 CIF file."""
    total = 0.0
    count = 0
    b_col = 12
    atom_col = 2
    col_idx = 0
    with open(cif_path_str, "r", errors="replace") as handle:
        for line in handle:
            if line.startswith("ATOM "):
                if " CA " not in line:
                    continue
                parts = line.split()
                if len(parts) > max(atom_col, b_col) and parts[atom_col] == "CA":
                    total += float(parts[b_col])
                    count += 1
            elif line.startswith("_atom_site."):
                key = line.strip()
                if key == "_atom_site.label_atom_id":
                    atom_col = col_idx
                elif key == "_atom_site.B_iso_or_equiv":
                    b_col = col_idx
                col_idx += 1
            elif line.startswith("loop_"):
                col_idx = 0
    return total / count if count > 0 else float("nan")


def _parse_cif_batch(paths: list[str]) -> list[float]:
    return [parse_cif_ca_plddt(p) for p in paths]


def load_or_compute_plddt_map(
    cohort_id: str,
    root: Path,
    per_refold: list[dict[str, Any]],
    cache_dir: Path,
    max_workers: int = 32,
) -> dict[str, float]:
    """Return mapping from '{sample}::{seq_idx}' to mean CA pLDDT, caching to disk."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cache_file = cache_dir / f"{cohort_id}_plddt.json"
    if cache_file.is_file():
        cached = json.loads(cache_file.read_text())
        if len(cached) >= len(per_refold):
            return cached

    keys: list[str] = []
    cif_paths: list[str] = []
    for ref in per_refold:
        sample = str(ref["sample"])
        seq_idx = int(ref["sequence_index"])
        key = f"{sample}::{seq_idx}"
        pred_path = Path(str(ref.get("prediction_pdb", "")))
        if not pred_path.is_file():
            shard = str(ref.get("shard", "shard_00"))
            pred_path = (
                root
                / "shards"
                / shard
                / "zevals/designability"
                / sample
                / "structures"
                / f"seq_{seq_idx}.cif"
            )
        if not pred_path.is_file():
            raise FileNotFoundError(f"Missing refold CIF for {key}: {pred_path}")
        keys.append(key)
        cif_paths.append(str(pred_path))

    chunk_size = 256
    batches = [
        cif_paths[i : i + chunk_size] for i in range(0, len(cif_paths), chunk_size)
    ]
    values: list[float] = []
    with concurrent.futures.ProcessPoolExecutor(max_workers=max_workers) as pool:
        for batch_vals in pool.map(_parse_cif_batch, batches):
            values.extend(batch_vals)

    plddt_map = {k: float(v) for k, v in zip(keys, values)}
    cache_file.write_text(json.dumps(plddt_map, sort_keys=True) + "\n")
    return plddt_map


def complete_linkage_merge_tms_fast(sym_tm: np.ndarray) -> np.ndarray:
    """Bit-for-bit equivalent NumPy acceleration of zevals.proteins.diversity._complete_linkage_merge_tms."""
    n_total = sym_tm.shape[0]
    if n_total <= 1:
        return np.array([], dtype=float)
    D = 1.0 - np.asarray(sym_tm, dtype=float)
    tril_i, tril_j = np.tril_indices(n_total, k=0)
    D[tril_i, tril_j] = np.inf
    merge_distances = np.empty(n_total - 1, dtype=float)
    for step in range(n_total - 1):
        k = D.shape[0]
        flat_idx = int(np.argmin(D))
        r, c = divmod(flat_idx, k)
        merge_distances[step] = D[r, c]
        if k == 2:
            break
        d_r = np.minimum(D[r, :], D[:, r])
        d_c = np.minimum(D[c, :], D[:, c])
        new_d = np.maximum(d_r, d_c)
        keep = np.ones(k, dtype=bool)
        keep[r] = False
        keep[c] = False
        D_kept = D[np.ix_(keep, keep)]
        new_d_kept = new_d[keep]
        D_next = np.full((k - 1, k - 1), np.inf, dtype=float)
        D_next[:-1, :-1] = D_kept
        D_next[:-1, -1] = new_d_kept
        D = D_next
    return 1.0 - merge_distances


def cluster_metrics_from_submatrix(sub: np.ndarray) -> tuple[int, float]:
    """Compute complete-linkage cluster count at TM >= 0.5 and diversity AUC."""
    n = sub.shape[0]
    if n == 0:
        return 0, float("nan")
    if n == 1:
        return 1, 1.0
    merges = complete_linkage_merge_tms_fast(sub)
    c_05 = int(n - np.count_nonzero(merges >= 0.5))
    thresholds = np.linspace(0.0, 1.0, 101)
    counts = np.asarray(
        [int(n - np.count_nonzero(merges >= float(t))) for t in thresholds], dtype=float
    )
    fractions = counts / float(n)
    auc = float(
        np.trapezoid(fractions, thresholds)
        if hasattr(np, "trapezoid")
        else np.trapz(fractions, thresholds)
    )
    return c_05, auc


def _evaluate_diversity_cohort(args: tuple[str, str, int, int]) -> dict[str, Any]:
    """Worker function to compute full and equal-count subsampled diversity for one cohort."""
    model, cohort, seed, n_boot = args
    t0 = time.time()
    root = get_cohort_root(model, cohort, seed)
    tm_path = get_tm_matrix_path(model, cohort, seed)
    details_path = root / "self_consistency_details.json"
    details = json.loads(details_path.read_text())

    lo, hi = (50, 128) if cohort == "id" else (129, 256)
    entries = []
    for b in details.get("per_backbone", []):
        s = str(b["sample"])
        l = sample_length(s)
        if lo <= l <= hi:
            entries.append(b)

    with tm_path.open(newline="") as handle:
        rows = list(csv.reader(handle))
    row_ids = [r[0] for r in rows[1:]]
    stems_tm = [r.split("_", 2)[2] if r.startswith("sample_") else r for r in row_ids]
    stem_to_tm_idx = {st: idx for idx, st in enumerate(stems_tm)}

    mat_raw = np.asarray([[float(v) for v in r[1:]] for r in rows[1:]], dtype=float)
    perm = []
    for b in entries:
        stem = Path(str(b.get("backbone_pdb", b["sample"]))).stem
        if stem not in stem_to_tm_idx:
            raise KeyError(f"Stem {stem} not found in {tm_path}")
        perm.append(stem_to_tm_idx[stem])

    if len(perm) != mat_raw.shape[0]:
        raise ValueError(
            f"Length mismatch for ({model}, {cohort}, {seed}): "
            f"{len(perm)} entries vs {mat_raw.shape}"
        )

    mat = mat_raw[np.ix_(perm, perm)]
    n_total = len(entries)
    des_idx = np.asarray(
        [i for i, b in enumerate(entries) if float(b["min_scRMSD"]) < 1.5], dtype=int
    )
    n_des = int(des_idx.size)

    # 1. All-backbone diversity
    c_all_backbones, auc_all_backbones = cluster_metrics_from_submatrix(mat)

    # 2. All-designable diversity
    sub_des = mat[np.ix_(des_idx, des_idx)]
    c_all_des, auc_all_des = cluster_metrics_from_submatrix(sub_des)

    # 3. Equal-count subsampled diversity on designable backbones
    subsample_sizes = [500, 800] if cohort == "id" else [500, 535]
    sub_results: dict[str, Any] = {}
    for m_sub in subsample_sizes:
        if n_des < m_sub:
            raise ValueError(
                f"Model {model} ({cohort}, seed {seed}) has only {n_des} < {m_sub} designable backbones"
            )
        draw_clusters = []
        draw_aucs = []
        for draw_idx in range(n_boot):
            rng = np.random.default_rng(1_000_000 * m_sub + 10_000 * seed + draw_idx)
            chosen = np.sort(rng.choice(n_des, size=m_sub, replace=False))
            sub_m = sub_des[np.ix_(chosen, chosen)]
            c_m, auc_m = cluster_metrics_from_submatrix(sub_m)
            draw_clusters.append(float(c_m))
            draw_aucs.append(float(auc_m))
        sub_results[f"M{m_sub}"] = {
            "m": m_sub,
            "n_draws": n_boot,
            "clusters_mean": float(np.mean(draw_clusters)),
            "clusters_boot_std": float(np.std(draw_clusters, ddof=1)),
            "cluster_fraction_mean": float(np.mean(draw_clusters) / m_sub),
            "auc_mean": float(np.mean(draw_aucs)),
            "auc_boot_std": float(np.std(draw_aucs, ddof=1)),
        }

    elapsed = time.time() - t0
    print(
        f"[Diversity] {model:20s} {cohort:3s} seed={seed}: "
        f"n_des={n_des}/{n_total}, C_all={c_all_des}, "
        f"C_sub500={sub_results['M500']['clusters_mean']:.2f} "
        f"(frac={sub_results['M500']['cluster_fraction_mean']*100:.1f}%) "
        f"[{elapsed:.1f}s]",
        flush=True,
    )
    return {
        "model": model,
        "cohort": cohort,
        "seed": seed,
        "n_total": n_total,
        "n_designable": n_des,
        "designability_rate": float(n_des / n_total),
        "clusters_all_backbones": c_all_backbones,
        "cluster_fraction_all_backbones": float(c_all_backbones / n_total),
        "auc_all_backbones": auc_all_backbones,
        "clusters_all_designable": c_all_des,
        "cluster_fraction_designable": float(c_all_des / n_des),
        "cluster_yield_over_total": float(c_all_des / n_total),
        "auc_all_designable": auc_all_des,
        "subsampled": sub_results,
        "tm_matrix_path": str(tm_path),
    }


def evaluate_cohort_sensitivity_and_bins(
    cohort_id: str,
    model: str,
    cohort: str,
    seed: int,
    root: Path,
    lo: int,
    hi: int,
    bins: list[tuple[str, int, int]],
    cache_dir: Path,
    max_workers: int = 32,
) -> dict[str, Any]:
    """Compute length-bin stratification and scRMSD/pLDDT sensitivity for one cohort."""
    details = json.loads((root / "self_consistency_details.json").read_text())
    per_refold_all = details.get("per_refold", [])

    # Filter backbones and refolds to [lo, hi]
    sample_lengths: dict[str, int] = {}
    backbones = []
    for b in details.get("per_backbone", []):
        s = str(b["sample"])
        # For native SCOPe-2k domains, sample_length comes from the sequence length
        if cohort == "scope2k_train":
            continue
        l = sample_length(s)
        if lo <= l <= hi:
            sample_lengths[s] = l
            backbones.append(b)

    if cohort == "scope2k_train":
        for ref in per_refold_all:
            s = str(ref["sample"])
            if s not in sample_lengths:
                sample_lengths[s] = len(str(ref["sequence"]).strip())
        for b in details.get("per_backbone", []):
            s = str(b["sample"])
            l = sample_lengths[s]
            if lo <= l <= hi:
                backbones.append(b)

    selected_samples = {str(b["sample"]) for b in backbones}
    per_refold = [r for r in per_refold_all if str(r["sample"]) in selected_samples]

    plddt_map = load_or_compute_plddt_map(
        cohort_id=cohort_id,
        root=root,
        per_refold=per_refold,
        cache_dir=cache_dir,
        max_workers=max_workers,
    )

    refolds_by_sample: dict[str, list[dict[str, Any]]] = {}
    all_plddts: list[float] = []
    for r in per_refold:
        s = str(r["sample"])
        seq_idx = int(r["sequence_index"])
        plddt = float(plddt_map[f"{s}::{seq_idx}"])
        rmsd = float(r["scRMSD"])
        sctm = float(r["scTM"])
        all_plddts.append(plddt)
        refolds_by_sample.setdefault(s, []).append(
            {
                "sequence_index": seq_idx,
                "scRMSD": rmsd,
                "scTM": sctm,
                "pLDDT": plddt,
            }
        )

    best_rmsd_plddts: list[float] = []
    max_plddts: list[float] = []
    min_rmsds: list[float] = []
    for b in backbones:
        s = str(b["sample"])
        refs = refolds_by_sample[s]
        best_ref = min(refs, key=lambda x: x["scRMSD"])
        best_rmsd_plddts.append(best_ref["pLDDT"])
        max_plddts.append(max(x["pLDDT"] for x in refs))
        min_rmsds.append(best_ref["scRMSD"])

    # 1. Threshold & pLDDT sensitivity
    thresholds = [1.0, 1.5, 2.0]
    plddt_gates: list[float | None] = [None, 70.0, 75.0, 80.0]
    sensitivity: dict[str, Any] = {}
    n_bb = len(backbones)
    n_ref = len(per_refold)

    for tau in thresholds:
        for gate in plddt_gates:
            gate_tag = "ungated" if gate is None else f"plddt_gt_{int(gate)}"
            key = f"rmsd_lt_{tau:.1f}_{gate_tag}"
            bb_pass_any = 0
            bb_pass_best_rmsd_ref = 0
            seq_pass = 0
            for b in backbones:
                s = str(b["sample"])
                refs = refolds_by_sample[s]
                if gate is None:
                    passing = [x for x in refs if x["scRMSD"] < tau]
                else:
                    passing = [
                        x for x in refs if x["scRMSD"] < tau and x["pLDDT"] > gate
                    ]
                seq_pass += len(passing)
                if passing:
                    bb_pass_any += 1
                best_ref = min(refs, key=lambda x: x["scRMSD"])
                if best_ref["scRMSD"] < tau and (
                    gate is None or best_ref["pLDDT"] > gate
                ):
                    bb_pass_best_rmsd_ref += 1

            sensitivity[key] = {
                "scrmsd_threshold": tau,
                "plddt_gate": gate,
                "n_backbones": n_bb,
                "n_refolds": n_ref,
                "best_of_8_count": bb_pass_any,
                "best_of_8_pct": 100.0 * bb_pass_any / n_bb,
                "best_rmsd_ref_gated_count": bb_pass_best_rmsd_ref,
                "best_rmsd_ref_gated_pct": 100.0 * bb_pass_best_rmsd_ref / n_bb,
                "per_seq_count": seq_pass,
                "per_seq_pct": 100.0 * seq_pass / n_ref,
            }

    # 2. Length-bin stratification
    bin_metrics: dict[str, Any] = {}
    for bin_name, b_lo, b_hi in bins:
        bin_bbs = [
            b for b in backbones if b_lo <= sample_lengths[str(b["sample"])] <= b_hi
        ]
        nb = len(bin_bbs)
        nr = nb * 8
        if nb == 0:
            continue
        des_1p5 = 0
        seq_1p5 = 0
        des_1p5_plddt70 = 0
        seq_1p5_plddt70 = 0
        des_2p0 = 0
        des_1p0 = 0
        bin_min_rmsds = []
        bin_best_plddts = []
        bin_all_plddts = []
        for b in bin_bbs:
            s = str(b["sample"])
            refs = refolds_by_sample[s]
            best_ref = min(refs, key=lambda x: x["scRMSD"])
            bin_min_rmsds.append(best_ref["scRMSD"])
            bin_best_plddts.append(best_ref["pLDDT"])
            bin_all_plddts.extend(x["pLDDT"] for x in refs)

            p15 = [x for x in refs if x["scRMSD"] < 1.5]
            p15_70 = [x for x in refs if x["scRMSD"] < 1.5 and x["pLDDT"] > 70.0]
            seq_1p5 += len(p15)
            seq_1p5_plddt70 += len(p15_70)
            if p15:
                des_1p5 += 1
            if p15_70:
                des_1p5_plddt70 += 1
            if any(x["scRMSD"] < 2.0 for x in refs):
                des_2p0 += 1
            if any(x["scRMSD"] < 1.0 for x in refs):
                des_1p0 += 1

        bin_metrics[bin_name] = {
            "bin_range": [b_lo, b_hi],
            "n_backbones": nb,
            "n_refolds": nr,
            "designability_1p5_pct": 100.0 * des_1p5 / nb,
            "per_seq_1p5_pct": 100.0 * seq_1p5 / nr,
            "designability_1p5_plddt70_pct": 100.0 * des_1p5_plddt70 / nb,
            "per_seq_1p5_plddt70_pct": 100.0 * seq_1p5_plddt70 / nr,
            "designability_1p0_pct": 100.0 * des_1p0 / nb,
            "designability_2p0_pct": 100.0 * des_2p0 / nb,
            "mean_min_scRMSD": float(np.mean(bin_min_rmsds)),
            "median_min_scRMSD": float(np.median(bin_min_rmsds)),
            "mean_best_ref_pLDDT": float(np.mean(bin_best_plddts)),
            "mean_all_ref_pLDDT": float(np.mean(bin_all_plddts)),
        }

    print(
        f"[Sensitivity/Bins] {cohort_id:38s}: "
        f"des<1.5={sensitivity['rmsd_lt_1.5_ungated']['best_of_8_pct']:.2f}%, "
        f"des<1.5&pLDDT>70={sensitivity['rmsd_lt_1.5_plddt_gt_70']['best_of_8_pct']:.2f}%, "
        f"mean_best_pLDDT={np.mean(best_rmsd_plddts):.2f}",
        flush=True,
    )
    return {
        "cohort_id": cohort_id,
        "model": model,
        "cohort": cohort,
        "seed": seed,
        "n_backbones": n_bb,
        "n_refolds": n_ref,
        "mean_all_ref_pLDDT": float(np.mean(all_plddts)),
        "median_all_ref_pLDDT": float(np.median(all_plddts)),
        "mean_best_rmsd_ref_pLDDT": float(np.mean(best_rmsd_plddts)),
        "median_best_rmsd_ref_pLDDT": float(np.median(best_rmsd_plddts)),
        "mean_max_ref_pLDDT": float(np.mean(max_plddts)),
        "mean_min_scRMSD": float(np.mean(min_rmsds)),
        "median_min_scRMSD": float(np.median(min_rmsds)),
        "sensitivity": sensitivity,
        "length_bins": bin_metrics,
    }


def aggregate_three_seeds(per_seed_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate metrics across 3 seeds (42, 43, 44) with sample std (ddof=1)."""

    def _ms(vals: list[float]) -> dict[str, Any]:
        return {
            "mean": float(np.mean(vals)),
            "std": float(np.std(vals, ddof=1)) if len(vals) > 1 else 0.0,
            "per_seed": {
                str(r["seed"]): float(v) for r, v in zip(per_seed_records, vals)
            },
        }

    out: dict[str, Any] = {}
    if "clusters_all_designable" in per_seed_records[0]:
        for k in [
            "n_designable",
            "designability_rate",
            "clusters_all_backbones",
            "cluster_fraction_all_backbones",
            "auc_all_backbones",
            "clusters_all_designable",
            "cluster_fraction_designable",
            "cluster_yield_over_total",
            "auc_all_designable",
        ]:
            out[k] = _ms([float(r[k]) for r in per_seed_records])
        out["subsampled"] = {}
        for m_key in per_seed_records[0]["subsampled"]:
            out["subsampled"][m_key] = {
                "m": per_seed_records[0]["subsampled"][m_key]["m"],
                "clusters": _ms(
                    [
                        float(r["subsampled"][m_key]["clusters_mean"])
                        for r in per_seed_records
                    ]
                ),
                "cluster_fraction_pct": _ms(
                    [
                        100.0 * float(r["subsampled"][m_key]["cluster_fraction_mean"])
                        for r in per_seed_records
                    ]
                ),
                "auc": _ms(
                    [
                        float(r["subsampled"][m_key]["auc_mean"])
                        for r in per_seed_records
                    ]
                ),
                "mean_within_seed_boot_std": float(
                    np.mean(
                        [
                            float(r["subsampled"][m_key]["clusters_boot_std"])
                            for r in per_seed_records
                        ]
                    )
                ),
            }

    if "sensitivity" in per_seed_records[0]:
        for k in [
            "mean_all_ref_pLDDT",
            "median_all_ref_pLDDT",
            "mean_best_rmsd_ref_pLDDT",
            "median_best_rmsd_ref_pLDDT",
            "mean_max_ref_pLDDT",
            "mean_min_scRMSD",
            "median_min_scRMSD",
        ]:
            out[k] = _ms([float(r[k]) for r in per_seed_records])

        out["sensitivity"] = {}
        for sens_key in per_seed_records[0]["sensitivity"]:
            out["sensitivity"][sens_key] = {}
            for metric_k in [
                "best_of_8_pct",
                "best_rmsd_ref_gated_pct",
                "per_seq_pct",
                "best_of_8_count",
                "per_seq_count",
            ]:
                out["sensitivity"][sens_key][metric_k] = _ms(
                    [
                        float(r["sensitivity"][sens_key][metric_k])
                        for r in per_seed_records
                    ]
                )

        out["length_bins"] = {}
        for bin_key in per_seed_records[0]["length_bins"]:
            out["length_bins"][bin_key] = {
                "n_backbones": per_seed_records[0]["length_bins"][bin_key][
                    "n_backbones"
                ],
                "n_refolds": per_seed_records[0]["length_bins"][bin_key]["n_refolds"],
            }
            for metric_k in [
                "designability_1p5_pct",
                "per_seq_1p5_pct",
                "designability_1p5_plddt70_pct",
                "per_seq_1p5_plddt70_pct",
                "designability_1p0_pct",
                "designability_2p0_pct",
                "mean_min_scRMSD",
                "median_min_scRMSD",
                "mean_best_ref_pLDDT",
                "mean_all_ref_pLDDT",
            ]:
                out["length_bins"][bin_key][metric_k] = _ms(
                    [
                        float(r["length_bins"][bin_key][metric_k])
                        for r in per_seed_records
                    ]
                )
    return out


def format_ms(ms: dict[str, Any], decimals: int = 1) -> str:
    return f"{ms['mean']:.{decimals}f} ± {ms['std']:.{decimals}f}"


def write_markdown_summary(summary: dict[str, Any], out_path: Path) -> None:
    lines: list[str] = []
    lines.append(
        "# Rebuttal Experiment 2: Equal-Count Subsampled Cluster Diversity, Length-Bin Stratification & Threshold/pLDDT Sensitivity\n"
    )

    # Section 1: Equal-Count Subsampled Cluster Diversity
    lines.append(
        "## 1. Equal-Count Subsampled Cluster Diversity (3-Seed Mean ± Std, 100 Bootstrap Draws/Seed)\n"
    )
    for cohort, cohort_title, m_extra in [
        ("id", "In-Distribution (50–128 residues, n = 1,027)", "M800"),
        ("ood", "Length Extrapolation (129–256 residues, n = 1,024)", "M535"),
    ]:
        lines.append(f"### {cohort_title}\n")
        lines.append(
            f"| Model | Designable ($N_{{\\text{{des}}}}$) | Raw Clusters ($C_{{\\text{{all}}}}$) | "
            f"Subsampled Clusters ($M=500$) | Subsampled Frac ($M=500$, %) | "
            f"Subsampled Clusters (${m_extra}$) | Norm. Cluster Frac ($C_{{\\text{{all}}}}/N_{{\\text{{des}}}}$, %) | "
            f"Cluster Yield ($C_{{\\text{{all}}}}/N_{{\\text{{total}}}}$, %) | All-Backbone Clusters ($N_{{\\text{{total}}}}$) |"
        )
        lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
        for m in summary["protocol"]["models"]:
            d = summary["diversity"][cohort][m]
            n_des_str = format_ms(d["n_designable"], 1)
            c_all_str = format_ms(d["clusters_all_designable"], 1)
            c_500_str = format_ms(d["subsampled"]["M500"]["clusters"], 1)
            f_500_str = format_ms(d["subsampled"]["M500"]["cluster_fraction_pct"], 1)
            c_ext_str = format_ms(d["subsampled"][m_extra]["clusters"], 1)
            f_des_ms = {
                "mean": 100.0 * d["cluster_fraction_designable"]["mean"],
                "std": 100.0 * d["cluster_fraction_designable"]["std"],
            }
            f_tot_ms = {
                "mean": 100.0 * d["cluster_yield_over_total"]["mean"],
                "std": 100.0 * d["cluster_yield_over_total"]["std"],
            }
            c_all_bb_str = format_ms(d["clusters_all_backbones"], 1)
            lines.append(
                f"| {MODEL_LABELS[m]} | {n_des_str} | {c_all_str} | "
                f"**{c_500_str}** | {f_500_str}% | {c_ext_str} | "
                f"{format_ms(f_des_ms, 1)}% | {format_ms(f_tot_ms, 1)}% | {c_all_bb_str} |"
            )
        lines.append("")

    # Section 2: Length-Bin Breakdown
    lines.append(
        "## 2. Length-Bin Breakdown of Designability & Per-Sequence Success (scRMSD < 1.5 Å, 3-Seed Mean ± Std)\n"
    )
    lines.append(
        "| Model | ID 50–88 Des. (%) | ID 50–88 Seq. (%) | ID 89–128 Des. (%) | ID 89–128 Seq. (%) | "
        "OOD 129–192 Des. (%) | OOD 129–192 Seq. (%) | OOD 193–256 Des. (%) | OOD 193–256 Seq. (%) |"
    )
    lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for m in summary["protocol"]["models"]:
        b_id = summary["sensitivity_and_bins"]["id"][m]["length_bins"]
        b_ood = summary["sensitivity_and_bins"]["ood"][m]["length_bins"]
        lines.append(
            f"| {MODEL_LABELS[m]} | "
            f"{format_ms(b_id['50_88']['designability_1p5_pct'], 1)} | "
            f"{format_ms(b_id['50_88']['per_seq_1p5_pct'], 1)} | "
            f"{format_ms(b_id['89_128']['designability_1p5_pct'], 1)} | "
            f"{format_ms(b_id['89_128']['per_seq_1p5_pct'], 1)} | "
            f"{format_ms(b_ood['129_192']['designability_1p5_pct'], 1)} | "
            f"{format_ms(b_ood['129_192']['per_seq_1p5_pct'], 1)} | "
            f"{format_ms(b_ood['193_256']['designability_1p5_pct'], 1)} | "
            f"{format_ms(b_ood['193_256']['per_seq_1p5_pct'], 1)} |"
        )
    lines.append("")

    # Section 3: Threshold & pLDDT Sensitivity
    lines.append(
        "## 3. scRMSD Threshold & pLDDT > 70 Gate Sensitivity (3-Seed Mean ± Std)\n"
    )
    for cohort, cohort_title in [
        ("id", "In-Distribution (50–128 residues)"),
        ("ood", "Length Extrapolation (129–256 residues)"),
    ]:
        lines.append(f"### {cohort_title}\n")
        lines.append(
            "| Model | <1.0 Å Des. (%) | <1.0 Å & pLDDT>70 (%) | "
            "<1.5 Å Des. (%) | <1.5 Å & pLDDT>70 (%) | <1.5 Å Seq. (%) | <1.5 Å & pLDDT>70 Seq. (%) | "
            "<2.0 Å Des. (%) | <2.0 Å & pLDDT>70 (%) | Mean Best-Ref pLDDT |"
        )
        lines.append(
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"
        )
        for m in summary["protocol"]["models"]:
            sb = summary["sensitivity_and_bins"][cohort][m]
            s = sb["sensitivity"]
            lines.append(
                f"| {MODEL_LABELS[m]} | "
                f"{format_ms(s['rmsd_lt_1.0_ungated']['best_of_8_pct'], 1)} | "
                f"{format_ms(s['rmsd_lt_1.0_plddt_gt_70']['best_of_8_pct'], 1)} | "
                f"{format_ms(s['rmsd_lt_1.5_ungated']['best_of_8_pct'], 1)} | "
                f"{format_ms(s['rmsd_lt_1.5_plddt_gt_70']['best_of_8_pct'], 1)} | "
                f"{format_ms(s['rmsd_lt_1.5_ungated']['per_seq_pct'], 1)} | "
                f"{format_ms(s['rmsd_lt_1.5_plddt_gt_70']['per_seq_pct'], 1)} | "
                f"{format_ms(s['rmsd_lt_2.0_ungated']['best_of_8_pct'], 1)} | "
                f"{format_ms(s['rmsd_lt_2.0_plddt_gt_70']['best_of_8_pct'], 1)} | "
                f"{format_ms(sb['mean_best_rmsd_ref_pLDDT'], 1)} |"
            )
        lines.append("")

    # Section 4: Native SCOPe-2k Base Rate Calibration
    nat = summary["scope2k_native_train"]
    s_nat = nat["sensitivity"]
    lines.append(
        "## 4. Native SCOPe-2k Experimental Training Set Base-Rate Calibration (n = 2,000 domains)\n"
    )
    lines.append(
        f"- **<1.0 Å Designability**: {s_nat['rmsd_lt_1.0_ungated']['best_of_8_pct']:.2f}% "
        f"(with pLDDT > 70: {s_nat['rmsd_lt_1.0_plddt_gt_70']['best_of_8_pct']:.2f}%)\n"
        f"- **<1.5 Å Designability (canonical)**: {s_nat['rmsd_lt_1.5_ungated']['best_of_8_pct']:.2f}% "
        f"(with pLDDT > 70: {s_nat['rmsd_lt_1.5_plddt_gt_70']['best_of_8_pct']:.2f}%; "
        f"per-sequence success: {s_nat['rmsd_lt_1.5_ungated']['per_seq_pct']:.2f}%, "
        f"with pLDDT > 70: {s_nat['rmsd_lt_1.5_plddt_gt_70']['per_seq_pct']:.2f}%)\n"
        f"- **<2.0 Å Designability**: {s_nat['rmsd_lt_2.0_ungated']['best_of_8_pct']:.2f}% "
        f"(with pLDDT > 70: {s_nat['rmsd_lt_2.0_plddt_gt_70']['best_of_8_pct']:.2f}%)\n"
        f"- **Mean / Median Best-of-8 scRMSD**: {nat['mean_min_scRMSD']:.2f} Å / {nat['median_min_scRMSD']:.2f} Å\n"
        f"- **Mean / Median Best-Refold pLDDT**: {nat['mean_best_rmsd_ref_pLDDT']:.2f} / {nat['median_best_rmsd_ref_pLDDT']:.2f}\n"
    )
    out_path.write_text("\n".join(lines) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=OUT_DIR_DEFAULT)
    parser.add_argument("--n-boot", type=int, default=100)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument(
        "--models",
        nargs="+",
        choices=ALL_MODELS,
        default=MODELS,
    )
    args = parser.parse_args()
    active_models: list[str] = args.models

    out_dir: Path = args.output_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = out_dir / "cache_plddt"

    # 1. Run Equal-Count Subsampled Cluster Diversity across all cohorts in parallel
    print("=== Part A: Equal-Count Subsampled Cluster Diversity ===", flush=True)
    div_tasks = [
        (model, cohort, seed, args.n_boot)
        for cohort in COHORTS
        for model in active_models
        for seed in SEEDS
    ]
    div_results_raw: list[dict[str, Any]] = []
    with concurrent.futures.ProcessPoolExecutor(
        max_workers=min(args.workers, len(div_tasks))
    ) as pool:
        for res in pool.map(_evaluate_diversity_cohort, div_tasks):
            div_results_raw.append(res)

    diversity_summary: dict[str, dict[str, Any]] = {"id": {}, "ood": {}}
    for cohort in COHORTS:
        for model in active_models:
            recs = [
                r
                for r in div_results_raw
                if r["cohort"] == cohort and r["model"] == model
            ]
            recs.sort(key=lambda x: x["seed"])
            diversity_summary[cohort][model] = aggregate_three_seeds(recs)

    # 2. Run Length-Bin Breakdown & Threshold/pLDDT Sensitivity across all cohorts + native SCOPe-2k
    print(
        "\n=== Part B: Length-Bin Breakdown & Threshold/pLDDT Sensitivity ===",
        flush=True,
    )
    sens_results_raw: list[dict[str, Any]] = []
    for cohort in COHORTS:
        lo, hi = (50, 128) if cohort == "id" else (129, 256)
        bins = (
            [("50_88", 50, 88), ("89_128", 89, 128)]
            if cohort == "id"
            else [("129_192", 129, 192), ("193_256", 193, 256)]
        )
        for model in active_models:
            for seed in SEEDS:
                root = get_cohort_root(model, cohort, seed)
                cohort_id = f"{model}_{cohort}_seed{seed}"
                res = evaluate_cohort_sensitivity_and_bins(
                    cohort_id=cohort_id,
                    model=model,
                    cohort=cohort,
                    seed=seed,
                    root=root,
                    lo=lo,
                    hi=hi,
                    bins=bins,
                    cache_dir=cache_dir,
                    max_workers=args.workers,
                )
                sens_results_raw.append(res)

    sens_summary: dict[str, dict[str, Any]] = {"id": {}, "ood": {}}
    for cohort in COHORTS:
        for model in active_models:
            recs = [
                r
                for r in sens_results_raw
                if r["cohort"] == cohort and r["model"] == model
            ]
            recs.sort(key=lambda x: x["seed"])
            sens_summary[cohort][model] = aggregate_three_seeds(recs)

    # Native SCOPe-2k training set calibration
    native_root = REPO_ROOT / "logs/analysis/scope2k_training_designability_20260919"
    native_res = evaluate_cohort_sensitivity_and_bins(
        cohort_id="scope2k_native_train_2000",
        model="scope2k_native",
        cohort="scope2k_train",
        seed=0,
        root=native_root,
        lo=20,
        hi=128,
        bins=[
            ("20_49", 20, 49),
            ("50_88", 50, 88),
            ("89_128", 89, 128),
            ("50_128", 50, 128),
        ],
        cache_dir=cache_dir,
        max_workers=args.workers,
    )

    full_payload = {
        "protocol": {
            "bootstrap_draws_per_seed": args.n_boot,
            "seeds": SEEDS,
            "models": active_models,
            "id_length_range": [50, 128],
            "id_length_bins": [[50, 88], [89, 128]],
            "ood_length_range": [129, 256],
            "ood_length_bins": [[129, 192], [193, 256]],
            "scrmsd_thresholds_A": [1.0, 1.5, 2.0],
            "plddt_gates": [None, 70.0, 75.0, 80.0],
        },
        "diversity": diversity_summary,
        "sensitivity_and_bins": sens_summary,
        "scope2k_native_train": native_res,
        "per_seed_diversity": div_results_raw,
        "per_seed_sensitivity_and_bins": sens_results_raw,
    }

    json_out = out_dir / "rebuttal_exp2_metrics.json"
    json_out.write_text(json.dumps(full_payload, indent=2, sort_keys=True) + "\n")
    md_out = out_dir / "rebuttal_exp2_summary.md"
    write_markdown_summary(full_payload, md_out)
    print(
        f"\nSaved JSON metrics to {json_out} and Markdown summary to {md_out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
