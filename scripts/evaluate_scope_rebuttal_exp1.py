#!/usr/bin/env python3
"""Experiment 1 Rebuttal Analysis: All-Atom Stereochemistry, UMA-S-1p2 Energy/Force,
Native Sequence-Head Refolding (OOD), and Independent Second Folding Oracle (ESMFold v1).
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import glob
import gzip
import hashlib
import json
import math
import os
import re
import statistics
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
SCOPE_ARTIFACTS_DIR = Path(
    os.environ.get("SCOPE_ARTIFACTS_DIR", str(REPO_ROOT / "artifacts/scope"))
)
OUT_DIR_DEFAULT = REPO_ROOT / "logs/analysis/rebuttal_exp1_stereochem_energy"

MODELS = ["rfd3", "scratch", "joint_no_fc", "joint_fc", "joint_properties_fc"]
MODEL_LABELS = {
    "rfd3": "RFdiffusion3",
    "scratch": "Scratch",
    "joint_no_fc": "Zatom-2 (IV w/o FC)",
    "joint_fc": "Zatom-2 (IV)",
    "joint_properties_fc": "Zatom-2 (V)",
}

# Standard Engh & Huber (1991) protein covalent bond lengths (mean, sigma) in Angstroms
BONDS_EH = {
    ("N", "CA"): (1.458, 0.019),
    ("CA", "C"): (1.525, 0.021),
    ("C", "O"): (1.231, 0.020),
    ("CA", "CB"): (1.530, 0.020),
    ("C", "N_next"): (1.329, 0.014),
}

# Standard Engh & Huber (1991) protein covalent bond angles (mean, sigma) in degrees
ANGLES_EH = {
    ("N", "CA", "C"): (111.2, 2.8),
    ("CA", "C", "O"): (120.8, 1.7),
    ("N", "CA", "CB"): (110.5, 1.7),
    ("C", "CA", "CB"): (110.1, 1.9),
    ("CA", "C", "N_next"): (116.2, 2.0),
    ("O", "C", "N_next"): (123.0, 1.6),
    ("C_prev", "N", "CA"): (121.7, 1.8),
}

# UMA-S-1p2 omol isolated atom reference energies (eV) from iso_atom_elem_refs.yaml
OMOL_ELEM_REFS = {
    "H": -13.445584057373376,
    "C": -1029.854128936652,
    "N": -1485.5420268052571,
    "O": -2042.9785186843171,
    "S": -10832.622363522705,
    "SE": -65344.29463090149,
}

AA3_TO_1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C",
    "GLN": "Q", "GLU": "E", "GLY": "G", "HIS": "H", "ILE": "I",
    "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P",
    "SER": "S", "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V",
    "MSE": "M",
}


def get_cohort_root(model: str, cohort: str, seed: int) -> Path:
    """Resolve the evaluation root directory for a (model, cohort, seed) tuple."""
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
            return REPO_ROOT / "logs/analysis/scope_length_extrapolation_20260919" / model
    elif seed in (43, 44):
        return REPO_ROOT / f"logs/table3_inference_repeats/{model}_{cohort}_samplingseed{seed}"
    raise ValueError(f"Unsupported (model={model}, cohort={cohort}, seed={seed})")


def list_primary_samples(model: str, cohort: str, seed: int) -> list[dict[str, Any]]:
    """List all primary sample CIFs, JSON sidecars, and PDB backbones for (model, cohort, seed)."""
    root = get_cohort_root(model, cohort, seed)
    cif_files = sorted(glob.glob(str(root / "shards/shard_*/generated/*_model_0.cif.gz")))
    samples = []
    for cif_str in cif_files:
        bn = os.path.basename(cif_str)
        if "len384" in bn or "len512" in bn or "pilot_" in bn:
            continue
        cif_path = Path(cif_str)
        sample_id = bn[: -len(".cif.gz")]
        json_path = cif_path.with_name(f"{sample_id}.json")
        shard_dir = cif_path.parent.parent
        pdb_path = shard_dir / "backbones" / f"{sample_id}.pdb"
        fasta_path = shard_dir / "zevals" / "designability" / sample_id / "designed.fasta"
        m = re.search(r"len(\d+)", sample_id)
        length = int(m.group(1)) if m else 0
        samples.append(
            {
                "model": model,
                "cohort": cohort,
                "seed": seed,
                "sample": sample_id,
                "length": length,
                "cif_path": str(cif_path),
                "json_path": str(json_path),
                "pdb_path": str(pdb_path),
                "fasta_path": str(fasta_path),
            }
        )
    return samples


def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2 + (a[2] - b[2]) ** 2)


def _angle_deg(
    a: tuple[float, float, float],
    b: tuple[float, float, float],
    c: tuple[float, float, float],
) -> float:
    ux, uy, uz = a[0] - b[0], a[1] - b[1], a[2] - b[2]
    vx, vy, vz = c[0] - b[0], c[1] - b[1], c[2] - b[2]
    nu = math.sqrt(ux * ux + uy * uy + uz * uz)
    nv = math.sqrt(vx * vx + vy * vy + vz * vz)
    if nu < 1e-8 or nv < 1e-8:
        return 0.0
    cos_t = max(-1.0, min(1.0, (ux * vx + uy * vy + uz * vz) / (nu * nv)))
    return math.degrees(math.acos(cos_t))


def _dihedral_deg(
    p0: tuple[float, float, float],
    p1: tuple[float, float, float],
    p2: tuple[float, float, float],
    p3: tuple[float, float, float],
) -> float:
    b0 = [p0[i] - p1[i] for i in range(3)]
    b1 = [p2[i] - p1[i] for i in range(3)]
    b2 = [p3[i] - p2[i] for i in range(3)]
    n1 = math.sqrt(sum(x * x for x in b1))
    if n1 < 1e-8:
        return 0.0
    b1 = [x / n1 for x in b1]
    dot01 = sum(b0[i] * b1[i] for i in range(3))
    dot21 = sum(b2[i] * b1[i] for i in range(3))
    v = [b0[i] - dot01 * b1[i] for i in range(3)]
    w = [b2[i] - dot21 * b1[i] for i in range(3)]
    x = sum(v[i] * w[i] for i in range(3))
    m = [
        b1[1] * v[2] - b1[2] * v[1],
        b1[2] * v[0] - b1[0] * v[2],
        b1[0] * v[1] - b1[1] * v[0],
    ]
    y = sum(m[i] * w[i] for i in range(3))
    return math.degrees(math.atan2(y, x))


def _is_rama_favored_or_allowed(phi: float, psi: float, res_name: str) -> tuple[bool, bool]:
    """Return (is_favored, is_allowed) for backbone (phi, psi) in degrees."""
    if res_name == "GLY":
        # Glycine is symmetric and permissive
        fav = (
            (-180 <= phi <= -35 and -180 <= psi <= 180)
            or (35 <= phi <= 180 and -180 <= psi <= 180)
        )
        allow = fav or (-180 <= phi <= 180 and -180 <= psi <= 180)
        return fav, allow
    # Standard right-handed alpha, beta, and left-handed alpha core regions
    in_alpha = (-160.0 <= phi <= -35.0) and (-75.0 <= psi <= 45.0)
    in_beta = (-180.0 <= phi <= -40.0) and (85.0 <= psi <= 180.0 or -180.0 <= psi <= -155.0)
    in_l_alpha = (35.0 <= phi <= 105.0) and (-20.0 <= psi <= 85.0)
    favored = in_alpha or in_beta or in_l_alpha
    if favored:
        return True, True
    allow_alpha = (-180.0 <= phi <= -20.0) and (-95.0 <= psi <= 65.0)
    allow_beta = (-180.0 <= phi <= -25.0) and (65.0 <= psi <= 180.0 or -180.0 <= psi <= -135.0)
    allow_l = (20.0 <= phi <= 130.0) and (-45.0 <= psi <= 110.0)
    allowed = allow_alpha or allow_beta or allow_l
    return False, allowed


def parse_residues_from_cif(cif_path: str) -> list[dict[str, Any]]:
    residues: dict[int, dict[str, Any]] = {}
    with gzip.open(cif_path, "rt") as f:
        for line in f:
            if not line.startswith("ATOM "):
                continue
            parts = line.split()
            atom_name = parts[2]
            res_name = parts[4]
            seq_id = int(parts[7])
            x, y, z = float(parts[18]), float(parts[19]), float(parts[20])
            residues.setdefault(seq_id, {"res": res_name, "atoms": {}})[
                "atoms"
            ][atom_name] = (x, y, z)
    return [residues[k] for k in sorted(residues)]


def parse_residues_from_pdb(pdb_path: str) -> list[dict[str, Any]]:
    residues: dict[tuple[str, int, str], dict[str, Any]] = {}
    order = []
    with open(pdb_path, "rt") as f:
        for line in f:
            if not line.startswith("ATOM  "):
                continue
            atom_name = line[12:16].strip()
            alt_loc = line[16].strip()
            if alt_loc not in ("", "A", "1"):
                continue
            res_name = line[17:20].strip()
            chain_id = line[21].strip()
            res_seq = int(line[22:26].strip())
            ins_code = line[26].strip()
            key = (chain_id, res_seq, ins_code)
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
            if key not in residues:
                residues[key] = {"res": res_name, "atoms": {}}
                order.append(key)
            if atom_name not in residues[key]["atoms"]:
                residues[key]["atoms"][atom_name] = (x, y, z)
    return [residues[k] for k in order]


def compute_geometry_metrics(res_list: list[dict[str, Any]]) -> dict[str, float]:
    z2_bonds = []
    abs_bonds = []
    outlier_bonds = 0
    z2_angles = []
    abs_angles = []
    omega_devs = []
    planar_peptides = 0
    rama_fav = 0
    rama_allow = 0
    rama_total = 0

    for i, r in enumerate(res_list):
        at = r["atoms"]
        res_name = r["res"]
        # Bonds
        for (a1, a2), (mu, sig) in BONDS_EH.items():
            if a2 == "N_next":
                if i + 1 < len(res_list) and "C" in at and "N" in res_list[i + 1]["atoms"]:
                    d = _dist(at["C"], res_list[i + 1]["atoms"]["N"])
                    if d < 2.5:
                        mu_c = 1.341 if res_list[i + 1]["res"] == "PRO" else mu
                        sig_c = 0.016 if res_list[i + 1]["res"] == "PRO" else sig
                        z = (d - mu_c) / sig_c
                        z2_bonds.append(z * z)
                        abs_bonds.append(abs(d - mu_c))
                        if abs(z) > 4.0:
                            outlier_bonds += 1
            elif a1 in at and a2 in at:
                d = _dist(at[a1], at[a2])
                z = (d - mu) / sig
                z2_bonds.append(z * z)
                abs_bonds.append(abs(d - mu))
                if abs(z) > 4.0:
                    outlier_bonds += 1

        # Angles
        for (a1, a2, a3), (mu, sig) in ANGLES_EH.items():
            p1 = (
                at.get(a1)
                if a1 != "C_prev"
                else (res_list[i - 1]["atoms"].get("C") if i > 0 else None)
            )
            p2 = at.get(a2)
            p3 = (
                at.get(a3)
                if a3 != "N_next"
                else (res_list[i + 1]["atoms"].get("N") if i + 1 < len(res_list) else None)
            )
            if p1 and p2 and p3:
                if (a1 == "C_prev" and _dist(p1, p2) > 2.5) or (
                    a3 == "N_next" and _dist(p2, p3) > 2.5
                ):
                    continue
                if a1 == "N" and a2 == "CA" and a3 == "C":
                    if res_name == "GLY":
                        mu, sig = 112.5, 2.9
                    elif res_name == "PRO":
                        mu, sig = 111.8, 2.5
                ang = _angle_deg(p1, p2, p3)
                z = (ang - mu) / sig
                z2_angles.append(z * z)
                abs_angles.append(abs(ang - mu))

        # Omega planarity
        if i + 1 < len(res_list):
            at_next = res_list[i + 1]["atoms"]
            if all(k in at for k in ("CA", "C")) and all(k in at_next for k in ("N", "CA")):
                if _dist(at["C"], at_next["N"]) < 2.5:
                    om = abs(_dihedral_deg(at["CA"], at["C"], at_next["N"], at_next["CA"]))
                    dev = min(abs(om - 180.0), abs(om - 0.0))
                    omega_devs.append(dev)
                    if dev < 15.0:
                        planar_peptides += 1

        # Ramachandran phi/psi
        if 0 < i < len(res_list) - 1:
            at_prev = res_list[i - 1]["atoms"]
            at_next = res_list[i + 1]["atoms"]
            if (
                "C" in at_prev
                and all(k in at for k in ("N", "CA", "C"))
                and "N" in at_next
                and _dist(at_prev["C"], at["N"]) < 2.5
                and _dist(at["C"], at_next["N"]) < 2.5
            ):
                phi = _dihedral_deg(at_prev["C"], at["N"], at["CA"], at["C"])
                psi = _dihedral_deg(at["N"], at["CA"], at["C"], at_next["N"])
                fav, allow = _is_rama_favored_or_allowed(phi, psi, res_name)
                rama_total += 1
                if fav:
                    rama_fav += 1
                if allow:
                    rama_allow += 1

    return {
        "bond_rmsz": math.sqrt(statistics.mean(z2_bonds)) if z2_bonds else float("nan"),
        "bond_mae_angstrom": statistics.mean(abs_bonds) if abs_bonds else float("nan"),
        "bond_outlier_pct": (outlier_bonds / len(z2_bonds) * 100.0) if z2_bonds else 0.0,
        "angle_rmsz": math.sqrt(statistics.mean(z2_angles)) if z2_angles else float("nan"),
        "angle_mae_deg": statistics.mean(abs_angles) if abs_angles else float("nan"),
        "omega_dev_deg": statistics.mean(omega_devs) if omega_devs else float("nan"),
        "planar_peptide_pct": (planar_peptides / len(omega_devs) * 100.0) if omega_devs else 100.0,
        "rama_favored_pct": (rama_fav / rama_total * 100.0) if rama_total else float("nan"),
        "rama_outlier_pct": ((rama_total - rama_allow) / rama_total * 100.0) if rama_total else float("nan"),
    }


def _eval_single_stereochem(item: dict[str, Any]) -> dict[str, Any]:
    res_list = parse_residues_from_cif(item["cif_path"])
    geom = compute_geometry_metrics(res_list)
    with open(item["json_path"], "rt") as f:
        meta = json.load(f)["metrics"]
    num_res = int(meta["num_residues"])
    cl_bb = int(meta["n_clashing.interresidue_clashes_w_backbone"])
    cl_sc = int(meta["n_clashing.interresidue_clashes_w_sidechain"])
    n_cb = int(meta["n_chainbreaks"])
    max_ca_dev = float(meta["max_ca_deviation"])
    return {
        "model": item["model"],
        "cohort": item["cohort"],
        "seed": item["seed"],
        "sample": item["sample"],
        "length": num_res,
        "n_chainbreaks": n_cb,
        "has_chainbreak": 1 if n_cb > 0 else 0,
        "max_ca_deviation": max_ca_dev,
        "clashes_bb": cl_bb,
        "clashes_bb_per_100res": cl_bb / num_res * 100.0,
        "clash_free_bb": 100.0 if cl_bb == 0 else 0.0,
        "clashes_all_atom": cl_sc,
        "clashes_all_atom_per_100res": cl_sc / num_res * 100.0,
        "clash_free_all_atom": 100.0 if cl_sc == 0 else 0.0,
        **geom,
    }


def _eval_native_pdb(pdb_path: str) -> dict[str, Any]:
    res_list = parse_residues_from_pdb(pdb_path)
    geom = compute_geometry_metrics(res_list)
    return {
        "sample": os.path.basename(pdb_path),
        "length": len(res_list),
        **geom,
    }


def run_stereochem(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_json = out_dir / "stereochemistry_all_seeds_summary.json"
    native_pdbs = sorted(glob.glob(str(REPO_ROOT / "data/scope/rungs/seed0/pdb_2000/*.pdb")))

    if out_json.exists():
        existing = json.loads(out_json.read_text())
        if existing.get("aggregated_3seed") and not existing.get("native_scope2k") and native_pdbs:
            print(f"[stereochem] Updating native_scope2k ({len(native_pdbs)} structures) in existing {out_json}...", flush=True)
            with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
                native_records = list(ex.map(_eval_native_pdb, native_pdbs, chunksize=64))
            for k in [
                "bond_rmsz",
                "bond_mae_angstrom",
                "bond_outlier_pct",
                "angle_rmsz",
                "angle_mae_deg",
                "omega_dev_deg",
                "planar_peptide_pct",
                "rama_favored_pct",
                "rama_outlier_pct",
            ]:
                vals = [r[k] for r in native_records if not math.isnan(r[k])]
                existing["native_scope2k"][k] = float(np.mean(vals))
            out_json.write_text(json.dumps(existing, indent=2) + "\n")
            print(f"[stereochem] Updated native_scope2k in {out_json}", flush=True)
            return

    all_items = []
    for seed in [42, 43, 44]:
        for cohort in ["id", "ood"]:
            for model in MODELS:
                items = list_primary_samples(model, cohort, seed)
                all_items.extend(items)
    print(f"[stereochem] Evaluating {len(all_items)} generated structures across 5 models x 3 seeds x 2 cohorts...", flush=True)
    t0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
        records = list(ex.map(_eval_single_stereochem, all_items, chunksize=64))
    print(f"[stereochem] Evaluated {len(records)} generated structures in {time.time() - t0:.1f}s", flush=True)

    # Also evaluate native SCOPe-2k PDBs
    native_records = []
    if native_pdbs:
        with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers) as ex:
            native_records = list(ex.map(_eval_native_pdb, native_pdbs, chunksize=64))
        print(f"[stereochem] Evaluated {len(native_records)} native SCOPe-2k structures", flush=True)

    metric_keys = [
        "bond_rmsz",
        "bond_mae_angstrom",
        "bond_outlier_pct",
        "angle_rmsz",
        "angle_mae_deg",
        "omega_dev_deg",
        "planar_peptide_pct",
        "rama_favored_pct",
        "rama_outlier_pct",
        "clashes_all_atom",
        "clashes_all_atom_per_100res",
        "clash_free_all_atom",
        "clashes_bb",
        "clashes_bb_per_100res",
        "clash_free_bb",
        "has_chainbreak",
        "max_ca_deviation",
    ]

    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        grouped[(r["cohort"], r["model"], r["seed"])].append(r)

    summary: dict[str, Any] = {"per_seed": {}, "aggregated_3seed": {}, "native_scope2k": {}}
    if native_records:
        for k in [
            "bond_rmsz",
            "bond_mae_angstrom",
            "bond_outlier_pct",
            "angle_rmsz",
            "angle_mae_deg",
            "omega_dev_deg",
            "planar_peptide_pct",
            "rama_favored_pct",
            "rama_outlier_pct",
        ]:
            vals = [r[k] for r in native_records if not math.isnan(r[k])]
            summary["native_scope2k"][k] = float(np.mean(vals))

    for cohort in ["id", "ood"]:
        summary["per_seed"][cohort] = {}
        summary["aggregated_3seed"][cohort] = {}
        for model in MODELS:
            summary["per_seed"][cohort][model] = {}
            seed_means: dict[str, list[float]] = defaultdict(list)
            for seed in [42, 43, 44]:
                rows = grouped[(cohort, model, seed)]
                s_dict: dict[str, float] = {"n": len(rows)}
                for k in metric_keys:
                    vals = [r[k] for r in rows if not math.isnan(r[k])]
                    mean_v = float(np.mean(vals)) * (100.0 if k == "has_chainbreak" else 1.0)
                    s_dict[k] = mean_v
                    seed_means[k].append(mean_v)
                summary["per_seed"][cohort][model][str(seed)] = s_dict
            agg_dict: dict[str, Any] = {"label": MODEL_LABELS[model]}
            for k, svals in seed_means.items():
                agg_dict[f"{k}_mean"] = float(np.mean(svals))
                agg_dict[f"{k}_std"] = float(np.std(svals, ddof=1)) if len(svals) > 1 else 0.0
            summary["aggregated_3seed"][cohort][model] = agg_dict

    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[stereochem] Wrote {out_json}", flush=True)


def _prepare_protonated_ase(item: dict[str, Any]) -> dict[str, Any]:
    """Run hydride protonation and hydrogen relaxation on CPU and return arrays for UMA."""
    import biotite.structure as struc
    import biotite.structure.io.pdbx as pdbx
    import biotite.structure.io.pdb as pdb
    import hydride

    t0 = time.time()
    try:
        if item.get("cif_path"):
            with gzip.open(item["cif_path"], "rt") as f:
                cif_file = pdbx.CIFFile.read(f)
            atoms = pdbx.get_structure(cif_file, model=1)
        else:
            pdb_file = pdb.PDBFile.read(item["pdb_path"])
            atoms = pdb.get_structure(pdb_file, model=1)
            atoms = atoms[struc.filter_canonical_amino_acids(atoms)]
            atoms = atoms[atoms.element != "H"]

        atoms.bonds = struc.connect_via_residue_names(atoms)
        charges = hydride.estimate_amino_acid_charges(atoms, ph=7.0)
        atoms.set_annotation("charge", charges)
        atoms_h, mask = hydride.add_hydrogen(atoms)
        atoms_h.coord = hydride.relax_hydrogen(atoms_h, iterations=100)
        total_charge = int(np.sum(charges))
        elements = [str(el).upper() for el in atoms_h.element]
        coords = np.asarray(atoms_h.coord, dtype=np.float64)
        if not np.all(np.isfinite(coords)):
            raise ValueError("Non-finite coordinates after hydride")
        return {
            **item,
            "ok": True,
            "elements": elements,
            "coords": coords,
            "heavy_mask": np.asarray(mask, dtype=bool),
            "total_charge": total_charge,
            "n_heavy": int(np.sum(mask)),
            "n_atoms_total": len(elements),
            "prep_seconds": time.time() - t0,
        }
    except Exception as exc:
        return {
            **item,
            "ok": False,
            "error": f"{type(exc).__name__}: {exc}",
        }


def select_stratified_subset(samples: list[dict[str, Any]], n_target: int) -> list[dict[str, Any]]:
    """Deterministically select n_target length-stratified samples."""
    by_len: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for s in sorted(samples, key=lambda x: x["sample"]):
        by_len[s["length"]].append(s)
    lengths = sorted(by_len.keys())
    selected = []
    idx = 0
    while len(selected) < n_target:
        added_any = False
        for L in lengths:
            if idx < len(by_len[L]):
                selected.append(by_len[L][idx])
                added_any = True
                if len(selected) >= n_target:
                    break
        if not added_any:
            break
        idx += 1
    return selected


def run_uma_worker(args: argparse.Namespace) -> None:
    from ase import Atoms
    from zevals.atomistic.uma.model import UMAModel

    out_dir = Path(args.out_dir) / "uma_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_jsonl = out_dir / f"uma_rank{args.rank:02d}_of_{args.world_size:02d}.jsonl"

    done_keys = set()
    for sf in sorted(glob.glob(str(out_dir / "uma_rank*.jsonl"))):
        for line in Path(sf).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done_keys.add((row["cohort"], row["model"], row["seed"], row["sample"]))

    tasks = []
    for seed in [42, 43, 44]:
        for cohort in ["id", "ood"]:
            for model in MODELS:
                samples = list_primary_samples(model, cohort, seed)
                sub = select_stratified_subset(samples, args.samples_per_seed)
                for s in sub:
                    key = (s["cohort"], s["model"], s["seed"], s["sample"])
                    if key not in done_keys:
                        tasks.append(s)

    # Also add 200 length-stratified native SCOPe-2k domains under seed=42, cohort="id", model="native_scope2k"
    native_pdbs = sorted(glob.glob(str(REPO_ROOT / "data/scope/rungs/seed0/pdb_2000/*.pdb")))
    native_items = []
    for p in native_pdbs[:200]:
        sample_id = Path(p).stem
        key = ("id", "native_scope2k", 42, sample_id)
        if key not in done_keys:
            native_items.append(
                {
                    "model": "native_scope2k",
                    "cohort": "id",
                    "seed": 42,
                    "sample": sample_id,
                    "length": 0,
                    "cif_path": "",
                    "pdb_path": p,
                }
            )
    tasks.extend(native_items)

    my_tasks = [t for i, t in enumerate(tasks) if i % args.world_size == args.rank]
    print(f"[UMA rank {args.rank}/{args.world_size}] {len(my_tasks)} structures to score", flush=True)
    if not my_tasks:
        return

    t_prep0 = time.time()
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.cpu_workers) as pool:
        prepped_tasks = list(pool.map(_prepare_protonated_ase, my_tasks, chunksize=8))
    print(
        f"[UMA rank {args.rank}] Protonated & relaxed {len(prepped_tasks)} structures on CPU in {time.time() - t_prep0:.1f}s",
        flush=True,
    )

    uma = UMAModel(checkpoint="uma-s-1p2", task="omol", device="cuda")

    with open(shard_jsonl, "a") as fout:
        for i, prep in enumerate(prepped_tasks):
            if not prep["ok"]:
                rec = {
                    "model": prep["model"],
                    "cohort": prep["cohort"],
                    "seed": prep["seed"],
                    "sample": prep["sample"],
                    "ok": False,
                    "error": prep["error"],
                }
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                continue

            t_gpu = time.time()
            try:
                ase_atoms = Atoms(
                    symbols=prep["elements"],
                    positions=prep["coords"],
                    pbc=False,
                )
                ase_atoms.info["charge"] = prep["total_charge"]
                ase_atoms.info["spin"] = 1
                out = uma.predict(ase_atoms)
                e_total = float(out["energy"][0].item())
                e_ref = sum(OMOL_ELEM_REFS.get(el, 0.0) for el in prep["elements"])
                e_bind = e_total - e_ref
                forces = out["forces"].cpu().numpy()
                f_all = np.linalg.norm(forces, axis=-1)
                f_heavy = f_all[prep["heavy_mask"]]
                n_res = prep["length"] if prep["length"] > 0 else max(1, prep["n_heavy"] // 7)

                # Trimmed mean (95% percentile trim) and clipped mean (at 10 eV/A)
                p95_heavy = float(np.percentile(f_heavy, 95))
                trimmed_heavy = f_heavy[f_heavy <= p95_heavy]
                clipped_heavy = np.minimum(f_heavy, 10.0)
                clipped_all = np.minimum(f_all, 10.0)

                rec = {
                    "model": prep["model"],
                    "cohort": prep["cohort"],
                    "seed": prep["seed"],
                    "sample": prep["sample"],
                    "ok": True,
                    "length": n_res,
                    "n_heavy": prep["n_heavy"],
                    "n_atoms_total": prep["n_atoms_total"],
                    "total_charge": prep["total_charge"],
                    "e_total_ev": e_total,
                    "e_bind_ev": e_bind,
                    "e_bind_per_atom_ev": e_bind / prep["n_atoms_total"],
                    "e_bind_per_heavy_ev": e_bind / prep["n_heavy"],
                    "e_bind_per_res_ev": e_bind / n_res,
                    "mean_force_all_ev_a": float(np.mean(f_all)),
                    "median_force_all_ev_a": float(np.median(f_all)),
                    "clipped_mean_force_all_ev_a": float(np.mean(clipped_all)),
                    "mean_force_heavy_ev_a": float(np.mean(f_heavy)),
                    "median_force_heavy_ev_a": float(np.median(f_heavy)),
                    "trimmed95_mean_force_heavy_ev_a": float(np.mean(trimmed_heavy)),
                    "clipped10_mean_force_heavy_ev_a": float(np.mean(clipped_heavy)),
                    "p95_force_heavy_ev_a": p95_heavy,
                    "max_force_heavy_ev_a": float(np.max(f_heavy)),
                    "frac_heavy_below_2_ev_a": float(np.mean(f_heavy < 2.0) * 100.0),
                    "no_extreme_spike_10_ev_a": 100.0 if float(np.max(f_heavy)) < 10.0 else 0.0,
                    "gpu_seconds": time.time() - t_gpu,
                }
            except Exception as exc:
                rec = {
                    "model": prep["model"],
                    "cohort": prep["cohort"],
                    "seed": prep["seed"],
                    "sample": prep["sample"],
                    "ok": False,
                    "error": f"{type(exc).__name__}: {exc}",
                }
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            if (i + 1) % 25 == 0 or (i + 1) == len(prepped_tasks):
                print(f"[UMA rank {args.rank}] {i + 1}/{len(prepped_tasks)} done", flush=True)


def summarize_uma(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)
    shard_files = sorted(glob.glob(str(out_dir / "uma_shards/uma_rank*.jsonl")))
    rows_by_key = {}
    for sf in shard_files:
        for line in Path(sf).read_text().splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r.get("ok"):
                rows_by_key[(r["cohort"], r["model"], r["seed"], r["sample"])] = r

    grouped: dict[tuple[str, str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in rows_by_key.values():
        grouped[(r["cohort"], r["model"], int(r["seed"]))].append(r)

    uma_keys = [
        "e_bind_per_atom_ev",
        "e_bind_per_heavy_ev",
        "e_bind_per_res_ev",
        "mean_force_all_ev_a",
        "median_force_all_ev_a",
        "clipped_mean_force_all_ev_a",
        "mean_force_heavy_ev_a",
        "median_force_heavy_ev_a",
        "trimmed95_mean_force_heavy_ev_a",
        "clipped10_mean_force_heavy_ev_a",
        "p95_force_heavy_ev_a",
        "frac_heavy_below_2_ev_a",
        "no_extreme_spike_10_ev_a",
    ]

    summary: dict[str, Any] = {"per_seed": {}, "aggregated_3seed": {}, "native_scope2k": {}}
    native_rows = grouped.get(("id", "native_scope2k", 42), [])
    if native_rows:
        summary["native_scope2k"] = {"n": len(native_rows)}
        for k in uma_keys:
            summary["native_scope2k"][k] = float(np.mean([r[k] for r in native_rows]))

    for cohort in ["id", "ood"]:
        summary["per_seed"][cohort] = {}
        summary["aggregated_3seed"][cohort] = {}
        for model in MODELS:
            summary["per_seed"][cohort][model] = {}
            seed_means: dict[str, list[float]] = defaultdict(list)
            for seed in [42, 43, 44]:
                rows = grouped.get((cohort, model, seed), [])
                if not rows:
                    continue
                s_dict: dict[str, float] = {"n": len(rows)}
                for k in uma_keys:
                    mv = float(np.mean([r[k] for r in rows]))
                    s_dict[k] = mv
                    seed_means[k].append(mv)
                summary["per_seed"][cohort][model][str(seed)] = s_dict
            agg_dict: dict[str, Any] = {"label": MODEL_LABELS[model]}
            for k, svals in seed_means.items():
                agg_dict[f"{k}_mean"] = float(np.mean(svals))
                agg_dict[f"{k}_std"] = float(np.std(svals, ddof=1)) if len(svals) > 1 else 0.0
            summary["aggregated_3seed"][cohort][model] = agg_dict

    out_json = out_dir / "uma_energy_force_summary.json"
    out_json.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[UMA] Wrote {out_json}", flush=True)


def extract_cif_sequence(cif_path: str) -> str:
    res_list = parse_residues_from_cif(cif_path)
    return "".join(AA3_TO_1.get(r["res"], "X") for r in res_list)


def _compute_tm_score(ref_pdb: Path, pred_pdb: Path, atom: str = "CA") -> float:
    from collect_zevals_self_consistency import _tm_score
    from zevals.proteins.designability import _atom_coords

    tm = _tm_score(ref_pdb, pred_pdb, "TMalign", 30.0)
    if tm is not None and math.isfinite(tm):
        return float(tm)

    mobile = _atom_coords(pred_pdb, atom)
    target = _atom_coords(ref_pdb, atom)
    if (
        mobile.ndim != 2
        or target.ndim != 2
        or mobile.shape != target.shape
        or mobile.shape[0] == 0
        or not np.isfinite(mobile).all()
        or not np.isfinite(target).all()
    ):
        return float("nan")
    L = mobile.shape[0]
    p = mobile - mobile.mean(axis=0)
    q = target - target.mean(axis=0)
    H = p.T @ q
    U, _, Vt = np.linalg.svd(H)
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1.0, 1.0, d]) @ U.T
    p_aligned = p @ R.T
    di2 = ((p_aligned - q) ** 2).sum(axis=-1)
    d0 = max(0.5, 1.24 * ((max(L, 16) - 15.0) ** (1.0 / 3.0)) - 1.8)
    return float(np.mean(1.0 / (1.0 + di2 / (d0 * d0))))


def run_direct_ood_worker(args: argparse.Namespace) -> None:
    from zevals.oracles.structure_predictors.esmfold2 import ESMFold2Predictor
    from zevals.proteins.designability import _atom_rmsd, _write_fasta

    out_dir = Path(args.out_dir) / "direct_sequences_ood"
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_jsonl = out_dir / f"direct_ood_rank{args.rank:02d}_of_{args.world_size:02d}.jsonl"

    done_keys = set()
    for sf in sorted(glob.glob(str(out_dir / "direct_ood_rank*.jsonl"))):
        for line in Path(sf).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done_keys.add((row["model"], row["seed"], row["sample"]))

    tasks = []
    # Evaluate Seed 42 OOD (256 length-stratified backbones = 2 per integer length 129-256)
    for model in ["scratch", "joint_no_fc", "joint_fc", "joint_properties_fc"]:
        samples = list_primary_samples(model, "ood", 42)
        sub = select_stratified_subset(samples, args.samples_per_model)
        for s in sub:
            if (s["model"], s["seed"], s["sample"]) not in done_keys:
                tasks.append(s)

    my_tasks = [t for i, t in enumerate(tasks) if i % args.world_size == args.rank]
    print(f"[Direct OOD rank {args.rank}/{args.world_size}] {len(my_tasks)} sequences to refold with ESMFold2", flush=True)
    if not my_tasks:
        return

    predictor = ESMFold2Predictor(
        model_name=args.esmfold2_model,
        device="cuda",
        num_loops=3,
        num_sampling_steps=50,
        num_samples=1,
        seed=0,
    )

    tmp_dir = out_dir / f"tmp_rank{args.rank:02d}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with open(shard_jsonl, "a") as fout:
        for i, item in enumerate(my_tasks):
            t0 = time.time()
            seq = extract_cif_sequence(item["cif_path"])
            fasta_path = tmp_dir / "direct_input.fasta"
            _write_fasta(fasta_path, [seq])
            pred = predictor.predict(fasta_path, tmp_dir)[0]
            rmsd = float(_atom_rmsd(Path(item["pdb_path"]), pred.pdb_path, atom="CA"))
            tm = float(_compute_tm_score(Path(item["pdb_path"]), pred.pdb_path, atom="CA"))
            rec = {
                "model": item["model"],
                "seed": item["seed"],
                "sample": item["sample"],
                "length": item["length"],
                "sequence": seq,
                "scRMSD": rmsd,
                "scTM": tm,
                "plddt": float(pred.plddt) if pred.plddt is not None else float("nan"),
                "ptm": float(pred.ptm) if pred.ptm is not None else float("nan"),
                "designable_1p5": rmsd < 1.5,
                "designable_2p0": rmsd < 2.0,
                "designable_tm0p5": tm >= 0.5,
                "seconds": time.time() - t0,
            }
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            try:
                pred.pdb_path.unlink(missing_ok=True)
            except Exception:
                pass
            if (i + 1) % 20 == 0 or (i + 1) == len(my_tasks):
                print(f"[Direct OOD rank {args.rank}] {i + 1}/{len(my_tasks)} done", flush=True)


def parse_fasta_sequences(fasta_path: str) -> list[str]:
    seqs = []
    curr = []
    with open(fasta_path, "rt") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            if line.startswith(">"):
                if curr:
                    seqs.append("".join(curr))
                    curr = []
            else:
                curr.append(line)
        if curr:
            seqs.append("".join(curr))
    return seqs


def run_esmfold_v1_worker(args: argparse.Namespace) -> None:
    from zevals.oracles.structure_predictors.esmfold import ESMFoldPredictor
    from zevals.proteins.designability import _atom_rmsd

    out_dir = Path(args.out_dir) / "esmfold_v1_shards"
    out_dir.mkdir(parents=True, exist_ok=True)
    shard_jsonl = out_dir / f"esmfold_v1_rank{args.rank:02d}_of_{args.world_size:02d}.jsonl"

    done_keys = set()
    for sf in sorted(glob.glob(str(out_dir / "esmfold_v1_rank*.jsonl"))):
        for line in Path(sf).read_text().splitlines():
            if line.strip():
                row = json.loads(line)
                done_keys.add((row["cohort"], row["model"], row["seed"], row["sample"]))

    tasks = []
    for cohort in ["id", "ood"]:
        for model in MODELS:
            samples = list_primary_samples(model, cohort, 42)
            sub = select_stratified_subset(samples, args.samples_per_cohort)
            for s in sub:
                if (s["cohort"], s["model"], s["seed"], s["sample"]) not in done_keys:
                    tasks.append(s)

    my_tasks = [t for i, t in enumerate(tasks) if i % args.world_size == args.rank]
    print(f"[ESMFold-v1 rank {args.rank}/{args.world_size}] {len(my_tasks)} backbones to evaluate", flush=True)
    if not my_tasks:
        return

    predictor = ESMFoldPredictor(
        model_name=args.esmfold_v1_model,
        device="cuda",
        chunk_size=None,
        batch_size=8,
    )

    tmp_dir = out_dir / f"tmp_rank{args.rank:02d}"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    with open(shard_jsonl, "a") as fout:
        for i, item in enumerate(my_tasks):
            t0 = time.time()
            seqs = parse_fasta_sequences(item["fasta_path"])
            preds = predictor.predict(Path(item["fasta_path"]), tmp_dir)
            rmsds = []
            tms = []
            plddts = []
            for p in preds:
                rmsd = float(_atom_rmsd(Path(item["pdb_path"]), p.pdb_path, atom="CA"))
                tm = float(_compute_tm_score(Path(item["pdb_path"]), p.pdb_path, atom="CA"))
                rmsds.append(rmsd)
                tms.append(tm)
                if p.plddt is not None:
                    plddts.append(float(p.plddt))
                try:
                    p.pdb_path.unlink(missing_ok=True)
                except Exception:
                    pass
            best_idx = int(np.argmin(rmsds))
            rec = {
                "cohort": item["cohort"],
                "model": item["model"],
                "seed": item["seed"],
                "sample": item["sample"],
                "length": item["length"],
                "n_sequences": len(seqs),
                "min_scRMSD": float(min(rmsds)),
                "mean_scRMSD": float(np.mean(rmsds)),
                "max_scTM": float(max(tms)),
                "best_rmsd_scTM": float(tms[best_idx]),
                "mean_plddt": float(np.mean(plddts)) if plddts else float("nan"),
                "designable_best8_1p5": float(min(rmsds)) < 1.5,
                "designable_best8_2p0": float(min(rmsds)) < 2.0,
                "single_seq_success_1p5": float(np.mean([r < 1.5 for r in rmsds]) * 100.0),
                "single_seq_success_2p0": float(np.mean([r < 2.0 for r in rmsds]) * 100.0),
                "seconds": time.time() - t0,
            }
            fout.write(json.dumps(rec) + "\n")
            fout.flush()
            if (i + 1) % 10 == 0 or (i + 1) == len(my_tasks):
                print(f"[ESMFold-v1 rank {args.rank}] {i + 1}/{len(my_tasks)} done", flush=True)


def summarize_oracles(args: argparse.Namespace) -> None:
    out_dir = Path(args.out_dir)

    # 1. Direct sequence summary (ID from cached 1,027 + OOD from direct_sequences_ood)
    id_direct_path = REPO_ROOT / "logs/analysis/scope_best_20260919/direct_sequences/results.json"
    direct_summary: dict[str, Any] = {"id_50_128": {}, "ood_129_256": {}}
    if id_direct_path.exists():
        id_data = json.loads(id_direct_path.read_text())
        for m_name, m_entry in id_data.get("models", {}).items():
            direct_summary["id_50_128"][m_name] = m_entry

    ood_files = sorted(glob.glob(str(out_dir / "direct_sequences_ood/direct_ood_rank*.jsonl")))
    ood_rows = defaultdict(list)
    for f in ood_files:
        for line in Path(f).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                ood_rows[r["model"]].append(r)
    for model, rows in ood_rows.items():
        # Deduplicate by sample
        by_s = {r["sample"]: r for r in rows}
        urows = list(by_s.values())
        direct_summary["ood_129_256"][model] = {
            "n": len(urows),
            "designability_1p5_pct": float(np.mean([r["designable_1p5"] for r in urows]) * 100.0),
            "designability_2p0_pct": float(np.mean([r["designable_2p0"] for r in urows]) * 100.0),
            "foldable_tm0p5_pct": float(np.mean([r["designable_tm0p5"] for r in urows]) * 100.0),
            "mean_scRMSD": float(np.mean([r["scRMSD"] for r in urows])),
            "median_scRMSD": float(np.median([r["scRMSD"] for r in urows])),
            "mean_scTM": float(np.mean([r["scTM"] for r in urows])),
            "mean_plddt": float(np.mean([r["plddt"] for r in urows])),
        }

    # 2. ESMFold v1 summary
    v1_files = sorted(glob.glob(str(out_dir / "esmfold_v1_shards/esmfold_v1_rank*.jsonl")))
    v1_grouped = defaultdict(dict)
    for f in v1_files:
        for line in Path(f).read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                v1_grouped[(r["cohort"], r["model"])][r["sample"]] = r

    esmfold_v1_summary: dict[str, Any] = {"id": {}, "ood": {}, "concordance": {}}
    for cohort in ["id", "ood"]:
        all_v1_min: list[float] = []
        all_v2_min: list[float] = []
        agree_1p5 = 0
        agree_2p0 = 0
        total_paired = 0
        for model in MODELS:
            urows = list(v1_grouped.get((cohort, model), {}).values())
            if not urows:
                continue
            root = get_cohort_root(model, cohort, 42)
            pbm_path = root / "per_backbone_metrics.csv"
            details_path = root / "self_consistency_details.json"
            v2_by_sample: dict[str, float] = {}
            if pbm_path.exists():
                with open(pbm_path, "rt") as f:
                    for row in csv.DictReader(f):
                        sid = row.get("sample") or row.get("sample_id")
                        if sid and "min_scRMSD" in row:
                            v2_by_sample[sid] = float(row["min_scRMSD"])
            elif details_path.exists():
                details = json.loads(details_path.read_text())
                for bb in details.get("per_backbone", []):
                    sid = str(bb.get("sample", ""))
                    if sid and bb.get("min_scRMSD") is not None:
                        v2_by_sample[sid] = float(bb["min_scRMSD"])
            v1_m: list[float] = []
            v2_m: list[float] = []
            both_1p5 = 0
            both_2p0 = 0
            for r in urows:
                sid = r["sample"]
                if sid in v2_by_sample:
                    m1 = float(r["min_scRMSD"])
                    m2 = v2_by_sample[sid]
                    v1_m.append(m1)
                    v2_m.append(m2)
                    all_v1_min.append(m1)
                    all_v2_min.append(m2)
                    both_1p5 += int(m1 < 1.5 and m2 < 1.5)
                    both_2p0 += int(m1 < 2.0 and m2 < 2.0)
                    agree_1p5 += int((m1 < 1.5) == (m2 < 1.5))
                    agree_2p0 += int((m1 < 2.0) == (m2 < 2.0))
                    total_paired += 1
            r_corr = float(np.corrcoef(v1_m, v2_m)[0, 1]) if len(v1_m) > 1 else float("nan")
            esmfold_v1_summary[cohort][model] = {
                "label": MODEL_LABELS[model],
                "n_backbones": len(urows),
                "designability_1p0_pct": float(np.mean([r["min_scRMSD"] < 1.0 for r in urows]) * 100.0),
                "designability_1p25_pct": float(np.mean([r["min_scRMSD"] < 1.25 for r in urows]) * 100.0),
                "designability_1p5_pct": float(np.mean([r["designable_best8_1p5"] for r in urows]) * 100.0),
                "designability_2p0_pct": float(np.mean([r["designable_best8_2p0"] for r in urows]) * 100.0),
                "consensus_v1_v2_1p5_pct": float(both_1p5 / len(v1_m) * 100.0) if v1_m else float("nan"),
                "consensus_v1_v2_2p0_pct": float(both_2p0 / len(v1_m) * 100.0) if v1_m else float("nan"),
                "single_seq_1p5_pct": float(np.mean([r["single_seq_success_1p5"] for r in urows])),
                "single_seq_2p0_pct": float(np.mean([r["single_seq_success_2p0"] for r in urows])),
                "mean_min_scRMSD": float(np.mean([r["min_scRMSD"] for r in urows])),
                "median_min_scRMSD": float(np.median([r["min_scRMSD"] for r in urows])),
                "mean_max_scTM": float(np.mean([r["max_scTM"] for r in urows])),
                "mean_plddt": float(np.mean([r["mean_plddt"] for r in urows])),
                "pearson_r_vs_esmfold2": r_corr,
            }
        if total_paired > 1:
            esmfold_v1_summary["concordance"][cohort] = {
                "n_backbones": total_paired,
                "agreement_1p5_pct": float(agree_1p5 / total_paired * 100.0),
                "agreement_2p0_pct": float(agree_2p0 / total_paired * 100.0),
                "pearson_r_min_scRMSD": float(np.corrcoef(all_v1_min, all_v2_min)[0, 1]),
            }

    (out_dir / "direct_sequences_summary.json").write_text(json.dumps(direct_summary, indent=2) + "\n")
    (out_dir / "esmfold_v1_summary.json").write_text(json.dumps(esmfold_v1_summary, indent=2) + "\n")
    print(f"[Oracles] Wrote direct_sequences_summary.json and esmfold_v1_summary.json", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_stereo = sub.add_parser("stereochem")
    p_stereo.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    p_stereo.add_argument("--workers", type=int, default=32)

    p_uma = sub.add_parser("uma")
    p_uma.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    p_uma.add_argument("--rank", type=int, default=0)
    p_uma.add_argument("--world-size", type=int, default=4)
    p_uma.add_argument("--samples-per-seed", type=int, default=160)
    p_uma.add_argument("--cpu-workers", type=int, default=8)

    p_uma_sum = sub.add_parser("summarize-uma")
    p_uma_sum.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))

    p_dood = sub.add_parser("direct-ood")
    p_dood.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    p_dood.add_argument("--rank", type=int, default=0)
    p_dood.add_argument("--world-size", type=int, default=4)
    p_dood.add_argument("--samples-per-model", type=int, default=256)
    p_dood.add_argument(
        "--esmfold2-model",
        default=str(REPO_ROOT / "logs/analysis/scope2k_training_designability_20260919/model"),
    )

    p_v1_pre = sub.add_parser("precache-esmfold-v1")
    p_v1_pre.add_argument("--esmfold-v1-model", default="facebook/esmfold_v1")

    p_v1 = sub.add_parser("esmfold-v1")
    p_v1.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))
    p_v1.add_argument("--rank", type=int, default=0)
    p_v1.add_argument("--world-size", type=int, default=4)
    p_v1.add_argument("--samples-per-cohort", type=int, default=100)
    p_v1.add_argument(
        "--esmfold-v1-model",
        default="facebook/esmfold_v1",
    )

    p_osum = sub.add_parser("summarize-oracles")
    p_osum.add_argument("--out-dir", default=str(OUT_DIR_DEFAULT))

    args = parser.parse_args()
    if args.cmd == "stereochem":
        run_stereochem(args)
    elif args.cmd == "uma":
        run_uma_worker(args)
    elif args.cmd == "summarize-uma":
        summarize_uma(args)
    elif args.cmd == "direct-ood":
        run_direct_ood_worker(args)
    elif args.cmd == "precache-esmfold-v1":
        from transformers import AutoTokenizer, EsmForProteinFolding

        AutoTokenizer.from_pretrained(args.esmfold_v1_model)
        EsmForProteinFolding.from_pretrained(args.esmfold_v1_model, low_cpu_mem_usage=True)
        print("Pre-cached facebook/esmfold_v1 successfully", flush=True)
    elif args.cmd == "esmfold-v1":
        run_esmfold_v1_worker(args)
    elif args.cmd == "summarize-oracles":
        summarize_oracles(args)


if __name__ == "__main__":
    main()
