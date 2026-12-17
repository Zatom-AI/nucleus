#!/usr/bin/env python3
"""Generate, score, and aggregate SPINDR ligand-conditioned protein binder benchmarks.

Subcommands:
  - ``generate``: Seeded, shardable, resumable motif-scaffolding generation using
    ``zatom2`` in ``.venv``.
  - ``score``: Shardable, resumable per-sample evaluation in ``.venv-spindr-eval``
    combining PoseBusters intermolecular clash checks, LigandMPNN (8 sequences at
    T=0.1), holo ESMFold2-Fast refolding with the cognate ligand SMILES, Kabsch
    C-alpha scRMSD, and directional protein->ligand ipSAE2 (d0=2.0 A).
  - ``aggregate``: Computes the 6 Appendix E headline metrics across all scored
    samples (Designability, Per-sequence success, TM-align complete-linkage
    Diversity, batched TM-align Novelty vs. SPINDR-train, PoseBusters clash score,
    and ipSAE2) and writes ``summary.json``, ``per_sample.csv``, and
    ``per_refold.csv``.
  - ``aggregate-sweep``: Compares multiple checkpoint evaluations under a sweep
    directory and writes ``sweep_summary.csv`` and ``best_checkpoint.json``.
"""

from __future__ import annotations

import argparse
import csv
import getpass
import gzip
import hashlib
import importlib
import json
import math
import os
import random
import shutil
import subprocess
import tempfile
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any, Iterable

import numpy as np

CANONICAL_RESNAMES = frozenset(
    {
        "ALA",
        "ARG",
        "ASN",
        "ASP",
        "CYS",
        "GLN",
        "GLU",
        "GLY",
        "HIS",
        "ILE",
        "LEU",
        "LYS",
        "MET",
        "PHE",
        "PRO",
        "SER",
        "THR",
        "TRP",
        "TYR",
        "VAL",
    }
)

PB_DOCK_BINARY_COLUMNS = (
    "mol_pred_loaded",
    "mol_cond_loaded",
    "sanitization",
    "inchi_convertible",
    "all_atoms_connected",
    "no_radicals",
    "bond_lengths",
    "bond_angles",
    "internal_steric_clash",
    "aromatic_ring_flatness",
    "non-aromatic_ring_non-flatness",
    "double_bond_flatness",
    "internal_energy",
    "protein-ligand_maximum_distance",
    "minimum_distance_to_protein",
    "minimum_distance_to_organic_cofactors",
    "minimum_distance_to_inorganic_cofactors",
    "minimum_distance_to_waters",
    "volume_overlap_with_protein",
    "volume_overlap_with_organic_cofactors",
    "volume_overlap_with_inorganic_cofactors",
    "volume_overlap_with_waters",
)


def sample_seed(seed: int, sample_key: str, stage: str = "spindr-generation-v1") -> int:
    """Derive a deterministic positive int32 RNG seed (RDKit/NumPy/PyTorch safe)."""
    payload = json.dumps([stage, int(seed), str(sample_key)]).encode("utf-8")
    return 1 + (
        int.from_bytes(hashlib.sha256(payload).digest()[:4], "big") % 2_147_483_646
    )


def seed_rng(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch RNGs deterministically."""
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def write_json_atomic(path: Path, payload: Any) -> None:
    """Atomically write JSON without NaN/Inf literals."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    tmp_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    )
    tmp_path.replace(path)


def file_sha256(path: Path) -> str:
    """Compute SHA-256 hex digest of a file."""
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def kabsch_superpose(
    mobile: np.ndarray, target: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
    """Rigidly superpose ``mobile`` [N, 3] onto ``target`` [N, 3] via Kabsch SVD.

    Args:
        mobile: Mobile point cloud of shape ``[N, 3]``.
        target: Reference point cloud of shape ``[N, 3]``.

    Returns:
        Tuple ``(aligned, rotation, translation, rmsd)`` where
        ``aligned = mobile @ rotation.T + translation``.
    """
    mob = np.asarray(mobile, dtype=np.float64)
    tgt = np.asarray(target, dtype=np.float64)
    if (
        mob.ndim != 2
        or tgt.ndim != 2
        or mob.shape != tgt.shape
        or mob.shape[1] != 3
        or mob.shape[0] == 0
        or not np.isfinite(mob).all()
        or not np.isfinite(tgt).all()
    ):
        raise ValueError(
            f"Invalid point sets for Kabsch alignment: {mob.shape} vs {tgt.shape}"
        )

    if mob.shape[0] == 1:
        rot = np.eye(3, dtype=np.float64)
        trans = tgt[0] - mob[0]
        return tgt.copy(), rot, trans, 0.0

    mob_mean = mob.mean(axis=0)
    tgt_mean = tgt.mean(axis=0)
    p = mob - mob_mean
    q = tgt - tgt_mean
    cov = p.T @ q
    u, _, vt = np.linalg.svd(cov)
    det_sign = 1.0 if np.linalg.det(vt.T @ u.T) >= 0.0 else -1.0
    rot = vt.T @ np.diag([1.0, 1.0, det_sign]) @ u.T
    trans = tgt_mean - mob_mean @ rot.T
    aligned = mob @ rot.T + trans
    rmsd = float(np.sqrt(np.mean(np.sum((aligned - tgt) ** 2, axis=-1))))
    return aligned, rot, trans, rmsd


def read_biotite_cif_structure(cif_path: Path):
    """Load model 1 from a ``.cif`` or ``.cif.gz`` file as a Biotite ``AtomArray``."""
    import biotite.structure.io.pdbx as pdbx

    if cif_path.name.endswith(".cif.gz"):
        with gzip.open(cif_path, "rt") as handle:
            cif_file = pdbx.CIFFile.read(handle)
    else:
        cif_file = pdbx.CIFFile.read(str(cif_path))
    return pdbx.get_structure(cif_file, model=1)


def _format_pdb_atom_name(atom_name: str, element: str) -> str:
    name = atom_name.strip()
    elem = element.strip().upper()
    if len(name) >= 4:
        return name[:4]
    if len(elem) == 2 and name.upper().startswith(elem):
        return f"{name:<4s}"
    return f" {name:<3s}"


def _format_pdb_line(
    record_type: str,
    serial: int,
    atom_name: str,
    res_name: str,
    chain_id: str,
    res_seq: int,
    coord: np.ndarray,
    element: str,
    occupancy: float = 1.0,
    b_factor: float = 20.0,
) -> str:
    elem = (element.strip().upper() or atom_name.strip()[:1].upper())[:2]
    aname_col = _format_pdb_atom_name(atom_name, elem)
    rname_col = (res_name.strip().upper() or "UNK")[:3]
    chain_col = (chain_id.strip() or "A")[:1]
    x, y, z = float(coord[0]), float(coord[1]), float(coord[2])
    return (
        f"{record_type:<6s}{serial % 100000:5d} {aname_col}"
        f" {rname_col:>3s} {chain_col:1s}{res_seq % 10000:4d}    "
        f"{x:8.3f}{y:8.3f}{z:8.3f}{occupancy:6.2f}{b_factor:6.2f}"
        f"          {elem:>2s}"
    )


def extract_generated_complex_artifacts(
    generated_cif_path: Path,
    reference_ligand_sdf: Path,
    out_dir: Path,
    *,
    ligand_res_name: str = "LA0",
) -> dict[str, Any]:
    """Extract ``protein.pdb``, ``complex.pdb``, and rigid-aligned ``ligand.sdf``.

    The ligand is conditioned as a fixed motif during generation, while the entire
    complex sits in an arbitrary SE(3) frame after motif centering/augmentation.
    We align the sanitized reference crystal SDF onto the generated ligand motif
    heavy atoms via Kabsch SVD so bond orders, formal charges, and crystal internal
    geometry are preserved exactly in the generated pocket frame.

    Args:
        generated_cif_path: Generated ``.cif`` or ``.cif.gz`` complex path.
        reference_ligand_sdf: Reference heavy-atom ``.sdf`` from SPINDR preprocessing.
        out_dir: Output directory for ``protein.pdb``, ``complex.pdb``, ``ligand.sdf``.
        ligand_res_name: 3-letter ligand residue code (default ``"LA0"``).

    Returns:
        Dictionary of artifact paths and geometric sanity metrics.
    """
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    out_dir.mkdir(parents=True, exist_ok=True)
    arr = read_biotite_cif_structure(generated_cif_path)

    elem_upper = np.array([str(e).strip().upper() for e in arr.element])
    non_h_mask = (elem_upper != "H") & (elem_upper != "D")
    arr = arr[non_h_mask]
    elem_upper = elem_upper[non_h_mask]

    lig_mask = np.array(
        [str(r).strip() == ligand_res_name for r in arr.res_name], dtype=bool
    )
    prot_mask = ~lig_mask
    prot_arr = arr[prot_mask]
    lig_arr = arr[lig_mask]

    if len(prot_arr) == 0:
        raise ValueError(f"No generated protein atoms found in {generated_cif_path}")
    if len(lig_arr) == 0:
        raise ValueError(
            f"No ligand motif atoms (res_name={ligand_res_name!r}) found in {generated_cif_path}"
        )

    suppl = Chem.SDMolSupplier(str(reference_ligand_sdf), removeHs=True, sanitize=True)
    ref_mol = next((m for m in suppl if m is not None), None)
    if ref_mol is None or ref_mol.GetNumConformers() < 1:
        raise ValueError(f"Invalid reference ligand SDF: {reference_ligand_sdf}")

    n_lig = ref_mol.GetNumAtoms()
    if len(lig_arr) != n_lig:
        raise ValueError(
            f"Ligand atom count mismatch in {generated_cif_path}: "
            f"generated={len(lig_arr)} vs reference_sdf={n_lig}"
        )

    ref_coords = np.asarray(ref_mol.GetConformer().GetPositions(), dtype=np.float64)
    elem_counts: dict[str, int] = {}
    expected_names: list[str] = []
    for atom in ref_mol.GetAtoms():
        sym = atom.GetSymbol()
        idx = elem_counts.get(sym, 0) + 1
        elem_counts[sym] = idx
        expected_names.append(f"{sym}{idx}")

    lig_name_to_idx = {
        str(name).strip(): idx for idx, name in enumerate(lig_arr.atom_name)
    }
    if all(name in lig_name_to_idx for name in expected_names):
        gen_lig_coords = np.asarray(
            [lig_arr.coord[lig_name_to_idx[name]] for name in expected_names],
            dtype=np.float64,
        )
    else:
        gen_lig_coords = np.asarray(lig_arr.coord, dtype=np.float64)

    aligned_lig_coords, _, _, motif_rmsd = kabsch_superpose(ref_coords, gen_lig_coords)

    aligned_mol = Chem.Mol(ref_mol)
    conf = aligned_mol.GetConformer()
    for idx in range(n_lig):
        x, y, z = aligned_lig_coords[idx]
        conf.SetAtomPosition(idx, Point3D(float(x), float(y), float(z)))

    ligand_sdf_path = out_dir / "ligand.sdf"
    writer = Chem.SDWriter(str(ligand_sdf_path))
    writer.write(aligned_mol)
    writer.close()

    # Renumber protein residues sequentially 1..L while preserving atom order.
    prot_lines: list[str] = []
    serial = 1
    res_seq = 0
    prev_res_key: tuple[str, int, str] | None = None
    ins_codes = (
        prot_arr.ins_code
        if "ins_code" in prot_arr.get_annotation_categories()
        else np.full(len(prot_arr), "", dtype="U1")
    )
    ca_count = 0
    for idx in range(len(prot_arr)):
        res_key = (
            str(prot_arr.chain_id[idx]),
            int(prot_arr.res_id[idx]),
            str(ins_codes[idx]),
        )
        if res_key != prev_res_key:
            res_seq += 1
            prev_res_key = res_key
        raw_rname = str(prot_arr.res_name[idx]).strip().upper()
        rname = raw_rname if raw_rname in CANONICAL_RESNAMES else "ALA"
        aname = str(prot_arr.atom_name[idx]).strip()
        if aname == "CA":
            ca_count += 1
        elem = str(prot_arr.element[idx]).strip().upper()
        prot_lines.append(
            _format_pdb_line(
                "ATOM",
                serial=serial,
                atom_name=aname,
                res_name=rname,
                chain_id="A",
                res_seq=res_seq,
                coord=prot_arr.coord[idx],
                element=elem,
                occupancy=1.0,
                b_factor=20.0,
            )
        )
        serial += 1

    protein_pdb_path = out_dir / "protein.pdb"
    protein_pdb_path.write_text("\n".join([*prot_lines, "TER", "END"]) + "\n")

    lig_lines: list[str] = []
    for idx, atom in enumerate(aligned_mol.GetAtoms()):
        elem = atom.GetSymbol().upper()
        aname = expected_names[idx]
        lig_lines.append(
            _format_pdb_line(
                "HETATM",
                serial=serial,
                atom_name=aname,
                res_name=ligand_res_name,
                chain_id="L",
                res_seq=1,
                coord=aligned_lig_coords[idx],
                element=elem,
                occupancy=1.0,
                b_factor=20.0,
            )
        )
        serial += 1

    complex_pdb_path = out_dir / "complex.pdb"
    complex_pdb_path.write_text(
        "\n".join([*prot_lines, "TER", *lig_lines, "END"]) + "\n"
    )

    prot_coords = np.asarray(prot_arr.coord, dtype=np.float64)
    dists = np.linalg.norm(
        prot_coords[:, None, :] - aligned_lig_coords[None, :, :], axis=-1
    )
    min_dist = float(np.min(dists))
    n_clashes_lt_2a = int(np.sum(dists < 2.0))

    return {
        "protein_pdb": str(protein_pdb_path),
        "complex_pdb": str(complex_pdb_path),
        "ligand_sdf": str(ligand_sdf_path),
        "n_protein_atoms": int(len(prot_arr)),
        "n_ca_atoms": int(ca_count),
        "n_ligand_atoms": int(n_lig),
        "ligand_motif_rmsd_A": float(motif_rmsd),
        "min_prot_lig_dist_A": min_dist,
        "n_heavy_clashes_lt_2A": n_clashes_lt_2a,
    }


def _clean_scalar(val: Any) -> Any:
    if val is None:
        return None
    if isinstance(val, (bool, np.bool_)):
        return bool(val)
    if isinstance(val, (int, np.integer)):
        return int(val)
    if isinstance(val, (float, np.floating)):
        fval = float(val)
        return fval if math.isfinite(fval) else None
    return val


def run_posebusters_clash_validation(
    buster: Any,
    ligand_sdf: Path,
    protein_pdb: Path,
) -> dict[str, Any]:
    """Run PoseBusters ``dock`` suite on ``(ligand_sdf, protein_pdb)``."""
    import pandas as pd

    df = buster.bust(
        mol_pred=str(ligand_sdf),
        mol_cond=str(protein_pdb),
        full_report=True,
    )
    if df.empty:
        raise RuntimeError(f"PoseBusters returned empty DataFrame for {ligand_sdf}")
    row = df.iloc[0]

    def _bool_col(col: str, default: bool = False) -> bool:
        if col not in row or pd.isna(row[col]):
            return default
        return bool(row[col])

    def _num_col(col: str) -> float | None:
        if col not in row or pd.isna(row[col]):
            return None
        fval = float(row[col])
        return fval if math.isfinite(fval) else None

    passes_all_dock = all(
        bool(row[col])
        for col in PB_DOCK_BINARY_COLUMNS
        if col in row and pd.notna(row[col])
    )
    clash_free = _bool_col("minimum_distance_to_protein")
    vol_clash_free = _bool_col("volume_overlap_with_protein")
    pocket_contact = _bool_col("protein-ligand_maximum_distance")
    n_clashes = _num_col("num_pairwise_clashes_protein")

    return {
        "pb_minimum_distance_to_protein": clash_free,
        "pb_volume_overlap_with_protein": vol_clash_free,
        "pb_both_clash_free": bool(clash_free and vol_clash_free),
        "pb_pocket_contact_le_5A": pocket_contact,
        "pb_passes_all_dock_checks": bool(passes_all_dock),
        "pb_num_pairwise_clashes_protein": int(n_clashes)
        if n_clashes is not None
        else None,
        "pb_smallest_distance_protein_A": _num_col("smallest_distance_protein"),
        "pb_volume_overlap_protein": _num_col("volume_overlap_protein"),
    }


def extract_chain_ca_coords(structure_path: Path, chain_id: str = "A") -> np.ndarray:
    """Extract ordered C-alpha coordinates for ``chain_id`` from ``.pdb`` or ``.cif``."""
    if structure_path.suffix == ".cif" or structure_path.name.endswith(".cif.gz"):
        arr = read_biotite_cif_structure(structure_path)
        mask = (
            (np.array([str(c).strip() for c in arr.chain_id]) == chain_id)
            & (np.array([str(a).strip() for a in arr.atom_name]) == "CA")
            & (~arr.hetero)
        )
        return np.asarray(arr.coord[mask], dtype=np.float64)

    coords: list[list[float]] = []
    seen_residues: set[tuple[str, str]] = set()
    for line in structure_path.read_text().splitlines():
        if not line.startswith("ATOM  "):
            continue
        aname = line[12:16].strip()
        if aname != "CA":
            continue
        chid = line[21:22].strip() or "A"
        if chid != chain_id:
            continue
        altloc = line[16:17].strip()
        if altloc not in {"", "A", "1"}:
            continue
        res_key = (chid, line[22:27])
        if res_key in seen_residues:
            continue
        seen_residues.add(res_key)
        coords.append([float(line[30:38]), float(line[38:46]), float(line[46:54])])
    return np.asarray(coords, dtype=np.float64)


def compute_ca_scrmsd(
    ref_pdb: Path, pred_structure: Path, chain_id: str = "A"
) -> float | None:
    """Compute Kabsch C-alpha scRMSD between generated ``ref_pdb`` and ``pred_structure``."""
    ref_ca = extract_chain_ca_coords(ref_pdb, chain_id=chain_id)
    pred_ca = extract_chain_ca_coords(pred_structure, chain_id=chain_id)
    n = min(len(ref_ca), len(pred_ca))
    if n == 0 or len(ref_ca) != len(pred_ca):
        return None
    try:
        _, _, _, rmsd = kabsch_superpose(pred_ca[:n], ref_ca[:n])
    except ValueError:
        return None
    return float(rmsd) if math.isfinite(rmsd) else None


def extract_pair_ipsae2(
    ipsae2_dict: dict[str, Any] | None,
    chain1: str = "A",
    chain2: str = "L",
) -> dict[str, Any]:
    """Extract directional ipSAE2 row for unordered pair ``{chain1, chain2}``."""
    if not ipsae2_dict:
        return {
            "ipsae2": None,
            "ipsae2_12": None,
            "ipsae2_21": None,
            "status": "missing",
        }
    for row in ipsae2_dict.get("pairs", []):
        if {row.get("chn1"), row.get("chn2")} == {chain1, chain2}:
            return {
                "chn1": row.get("chn1"),
                "chn2": row.get("chn2"),
                "ipsae2": _clean_scalar(row.get("ipsae2")),
                "ipsae2_12": _clean_scalar(row.get("ipsae2_12")),
                "ipsae2_21": _clean_scalar(row.get("ipsae2_21")),
                "ipsae2_source": row.get("ipsae2_source"),
                "status": row.get("status", "ok"),
            }
    return {
        "ipsae2": None,
        "ipsae2_12": None,
        "ipsae2_21": None,
        "status": "pair_not_found",
    }


def _rewrite_input_spec_path(
    spec: dict[str, Any], spindr_data_dir: Path | None
) -> dict[str, Any]:
    rewritten = dict(spec)
    raw_input = str(rewritten.get("input", ""))
    if spindr_data_dir is not None and raw_input.startswith("data/spindr/"):
        rel = raw_input[len("data/spindr/") :]
        rewritten["input"] = str((spindr_data_dir / rel).resolve())
    return rewritten


def _resolve_spindr_data_dir(explicit: Path | None, repo_root: Path) -> Path:
    if explicit is not None and explicit.is_dir() and os.access(explicit, os.R_OK):
        return explicit.resolve()
    env_dir = os.environ.get("SPINDR_DATA_DIR")
    scratch = os.environ.get("SCRATCH") or os.environ.get("PSCRATCH")
    candidates = [
        Path(env_dir) if env_dir else None,
        repo_root / "data" / "spindr",
        repo_root / "data" / "spindr" / "processed_le384",
        Path(scratch) / "Data" / "spindr" / "processed_le384" if scratch else None,
    ]
    for cand in candidates:
        if cand is not None and cand.is_dir() and os.access(cand, os.R_OK):
            return cand.resolve()
    raise FileNotFoundError("Could not locate processed SPINDR dataset directory.")


def cmd_generate(args: argparse.Namespace) -> None:
    """Run deterministic, shardable motif-scaffolding generation."""
    os.environ["PYTHON_DOTENV_DISABLED"] = "1"
    ccd_val = os.environ.get("CCD_MIRROR_PATH", "")
    if not ccd_val or not Path(ccd_val).is_dir():
        atomworks_base = os.environ.get("ATOMWORKS_DATA_PATH", "")
        ccd_candidates = [
            Path(atomworks_base) / "ccd" if atomworks_base else None,
            Path(atomworks_base) / "frozen_pdb_copies" / "2025_07_15" / "ccd"
            if atomworks_base
            else None,
            repo_root / "data" / "atomworks" / "ccd",
        ]
        for cand in ccd_candidates:
            if cand is not None and cand.is_dir():
                os.environ["CCD_MIRROR_PATH"] = str(cand)
                break
    ccd_val = os.environ.get("CCD_MIRROR_PATH", "")
    if not ccd_val or not Path(ccd_val).is_dir():
        raise ValueError(f"Missing readable CCD_MIRROR_PATH: {ccd_val!r}")

    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError(
            f"Invalid shard configuration: shard_index={args.shard_index}, num_shards={args.num_shards}"
        )

    import torch
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf

    repo_root = Path(__file__).resolve().parents[1]
    spindr_data_dir = _resolve_spindr_data_dir(args.spindr_data_dir, repo_root)
    torch.set_num_threads(int(os.environ.get("OMP_NUM_THREADS", "4")))

    output_dir = args.output.resolve()
    output_dir.mkdir(parents=True, exist_ok=True)
    tmp_dir = output_dir / ".tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        raise FileNotFoundError(f"Missing model checkpoint: {checkpoint}")

    raw_specs: dict[str, dict[str, Any]] = json.loads(args.inputs.read_text())
    ordered_items = sorted(raw_specs.items())
    if args.max_samples is not None:
        ordered_items = ordered_items[: args.max_samples]
    shard_items = [
        item
        for idx, item in enumerate(ordered_items)
        if idx % args.num_shards == args.shard_index
    ]

    contract = {
        "version": 1,
        "package": args.package,
        "checkpoint": str(checkpoint),
        "checkpoint_size": checkpoint.stat().st_size,
        "inputs_sha256": file_sha256(args.inputs),
        "sampling_seed": args.seed,
        "num_timesteps": args.num_timesteps,
        "step_scale": args.step_scale,
        "gamma_0": args.gamma_0,
        "center_option": args.center_option,
        "max_samples": args.max_samples,
    }
    shard_contract = output_dir / f"sampling_contract_shard{args.shard_index:04d}.json"
    if shard_contract.exists():
        if json.loads(shard_contract.read_text()) != contract:
            raise ValueError(f"Sampling contract mismatch on resume: {shard_contract}")
    else:
        write_json_atomic(shard_contract, contract)

    if not shard_items:
        print(
            f"[generate] Shard {args.shard_index}/{args.num_shards} has 0 items; exiting."
        )
        return

    # Check if all items in this shard are already completed before loading GPU weights.
    pending_items: list[tuple[str, dict[str, Any]]] = []
    for sample_key, canonical_spec in shard_items:
        derived_seed = sample_seed(args.seed, sample_key)
        stem = f"inputs_{sample_key}_0_model_0"
        marker = output_dir / f"{stem}.complete.json"
        identity = {
            "sampling_seed": args.seed,
            "seed": derived_seed,
            "input": canonical_spec,
        }
        if marker.is_file():
            saved = json.loads(marker.read_text())
            cif_file = output_dir / saved["cif"]
            if (
                all(saved.get(k) == v for k, v in identity.items())
                and cif_file.is_file()
                and file_sha256(cif_file) == saved["sha256"]
            ):
                continue
            raise ValueError(f"Corrupted or mismatched completion marker: {marker}")
        pending_items.append((sample_key, canonical_spec))

    if not pending_items:
        print(
            f"[generate] Shard {args.shard_index}/{args.num_shards}: all {len(shard_items)} "
            "samples already complete."
        )
        return

    module = importlib.import_module(f"{args.package}.run_inference")
    with initialize_config_dir(
        config_dir=str(repo_root / "models" / args.package / "configs"),
        version_base="1.3",
    ):
        cfg = compose(config_name="inference")

    one_input_path = tmp_dir / f"seeded_input_shard{args.shard_index:04d}.json"
    first_key, first_spec = pending_items[0]
    write_json_atomic(
        one_input_path,
        {first_key: _rewrite_input_spec_path(first_spec, spindr_data_dir)},
    )

    cfg = OmegaConf.merge(
        cfg,
        {
            "ckpt_path": str(checkpoint),
            "inputs": str(one_input_path),
            "out_dir": str(output_dir),
            "seed": args.seed,
            "global_prefix": "inputs_",
            "diffusion_batch_size": 1,
            "n_batches": 1,
            "prevalidate_inputs": True,
            "dump_trajectories": False,
            "save_cifs": True,
            "inference_sampler": {
                "center_option": args.center_option,
                "num_timesteps": args.num_timesteps,
                "step_scale": args.step_scale,
                "gamma_0": args.gamma_0,
            },
        },
    )
    engine = module.build_inference_engine(cfg)
    engine.initialize()

    for idx, (sample_key, canonical_spec) in enumerate(pending_items, start=1):
        derived_seed = sample_seed(args.seed, sample_key)
        stem = f"inputs_{sample_key}_0_model_0"
        marker = output_dir / f"{stem}.complete.json"
        identity = {
            "sampling_seed": args.seed,
            "seed": derived_seed,
            "input": canonical_spec,
        }
        seed_rng(derived_seed)
        engine.seed = derived_seed
        engine.skip_existing = False
        runtime_spec = _rewrite_input_spec_path(canonical_spec, spindr_data_dir)
        write_json_atomic(one_input_path, {sample_key: runtime_spec})
        engine.run(inputs=str(one_input_path), n_batches=1, out_dir=str(output_dir))
        cifs = [
            p
            for p in (output_dir / f"{stem}.cif.gz", output_dir / f"{stem}.cif")
            if p.is_file() and p.stat().st_size > 0
        ]
        if not cifs:
            raise RuntimeError(f"Inference produced no non-empty CIF for {stem}")
        chosen_cif = cifs[0]
        write_json_atomic(
            marker,
            {
                **identity,
                "cif": chosen_cif.name,
                "sha256": file_sha256(chosen_cif),
            },
        )
        print(
            f"[generate shard {args.shard_index}/{args.num_shards}] "
            f"({idx}/{len(pending_items)}) Generated {sample_key} -> {chosen_cif.name}",
            flush=True,
        )


def _find_generated_cif(generated_dir: Path, sample_key: str) -> Path:
    stem = f"inputs_{sample_key}_0_model_0"
    for suffix in (".cif.gz", ".cif"):
        cand = generated_dir / f"{stem}{suffix}"
        if cand.is_file() and cand.stat().st_size > 0:
            return cand
    raise FileNotFoundError(
        f"Missing generated CIF for {sample_key!r} under {generated_dir} (expected {stem}.cif[.gz])"
    )


def cmd_score(args: argparse.Namespace) -> None:
    """Run shardable, resumable PoseBusters + LigandMPNN + holo ESMFold2 + ipSAE2 scoring."""
    os.environ.setdefault("ESMFOLD2_SVD_RETRY", "1")
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise ValueError(
            f"Invalid shard configuration: shard_index={args.shard_index}, num_shards={args.num_shards}"
        )

    repo_root = Path(__file__).resolve().parents[1]
    spindr_data_dir = _resolve_spindr_data_dir(args.spindr_data_dir, repo_root)
    eval_dir = args.eval_dir.resolve()
    per_sample_dir = eval_dir / "per_sample"
    work_root = eval_dir / "work"
    per_sample_dir.mkdir(parents=True, exist_ok=True)
    work_root.mkdir(parents=True, exist_ok=True)

    manifest_entries: list[dict[str, Any]] = json.loads(args.manifest.read_text())
    if args.max_samples is not None:
        manifest_entries = manifest_entries[: args.max_samples]
    shard_entries = [
        entry
        for idx, entry in enumerate(manifest_entries)
        if idx % args.num_shards == args.shard_index
    ]

    pending_entries = [
        entry
        for entry in shard_entries
        if not (per_sample_dir / f"{entry['sample_key']}.json").is_file()
    ]
    if not pending_entries:
        print(
            f"[score] Shard {args.shard_index}/{args.num_shards}: all {len(shard_entries)} "
            "samples already scored."
        )
        return

    user_cache_base = (
        Path(
            os.environ.get("SCRATCH")
            or os.environ.get("PSCRATCH")
            or tempfile.gettempdir()
        )
        / f"spindr_eval_cache_{getpass.getuser()}"
    )
    xdg_cache = Path(os.environ.get("XDG_CACHE_HOME", str(user_cache_base / "xdg")))
    mpl_cache = Path(
        os.environ.get("MPLCONFIGDIR", str(user_cache_base / "matplotlib"))
    )
    xdg_cache.mkdir(parents=True, exist_ok=True)
    mpl_cache.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault("XDG_CACHE_HOME", str(xdg_cache))
    os.environ.setdefault("MPLCONFIGDIR", str(mpl_cache))

    bundle_dir = Path(
        os.environ.get(
            "BUNDLE_DIR", str(Path(__file__).resolve().parents[1] / "artifacts/scope")
        )
    )
    if bundle_dir.is_dir():
        cache_root = bundle_dir / ".cache_zevals"
        hf_home = Path(os.environ.get("HF_HOME", str(cache_root / "huggingface")))
        hf_hub = Path(os.environ.get("HF_HUB_CACHE", str(hf_home / "hub")))
        os.environ.setdefault("HF_HOME", str(hf_home))
        os.environ.setdefault("HF_HUB_CACHE", str(hf_hub))
        os.environ.setdefault("HF_HUB_OFFLINE", "1")
        os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

        default_ccd_pkl = (
            hf_hub
            / "models--biohub--ESMFold2/snapshots/8fc3ff471022fdce52c77030685eb775de0c00a3/ccd.pkl"
        )
        if (
            not os.environ.get("ESMCFOLD_CCD_PATH")
            or not Path(os.environ["ESMCFOLD_CCD_PATH"]).is_file()
        ) and default_ccd_pkl.is_file():
            os.environ["ESMCFOLD_CCD_PATH"] = str(default_ccd_pkl)

        default_stem_dir = (
            hf_hub
            / "models--biohub--ESMC-6B/snapshots/45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a"
        )
        if (
            not os.environ.get("ESMFOLD2_STEM_MODEL_NAME")
            or not Path(os.environ["ESMFOLD2_STEM_MODEL_NAME"]).is_dir()
        ) and default_stem_dir.is_dir():
            os.environ["ESMFOLD2_STEM_MODEL_NAME"] = str(default_stem_dir)
            os.environ.setdefault("ESMFOLD2_USE_COMPAT_CONFIG", "1")

    os.environ.setdefault("ESMFOLD2_SVD_RETRY", "1")

    esmfold2_model_name = args.esmfold2_model
    if esmfold2_model_name == "biohub/ESMFold2-Fast":
        env_model = os.environ.get("ESMFOLD_MODEL_NAME", "")
        local_fast = (
            bundle_dir
            / "hf_models/biohub_ESMFold2-Fast-c6c7958d63f5f2f1f0fed0bb9462316f8ccceea6"
        )
        if env_model and Path(env_model).is_dir():
            esmfold2_model_name = env_model
            os.environ.setdefault("ESMFOLD2_USE_COMPAT_CONFIG", "1")
        elif local_fast.is_dir():
            esmfold2_model_name = str(local_fast)
            os.environ.setdefault("ESMFOLD2_USE_COMPAT_CONFIG", "1")

    from esm.models.esmfold2 import LigandInput, ProteinInput, StructurePredictionInput
    from posebusters import PoseBusters
    from zevals.oracles.inverse_folders.ligand_mpnn import LigandMPNNFolder
    from zevals.oracles.structure_predictors.esmfold2 import ESMFold2Predictor

    ckpt_path = args.ligandmpnn_checkpoint
    if ckpt_path is None:
        env_ckpt = os.environ.get("LIGANDMPNN_CHECKPOINT")
        if env_ckpt and Path(env_ckpt).is_file():
            ckpt_path = Path(env_ckpt)

    buster = PoseBusters(config="dock", top_n=None)
    inverse_folder = LigandMPNNFolder(
        checkpoint_path=str(ckpt_path) if ckpt_path is not None else None,
        num_sequences=args.num_sequences,
        temperature=args.mpnn_temperature,
        device=args.device,
    )
    predictor = ESMFold2Predictor(
        model_name=esmfold2_model_name,
        num_loops=args.num_loops,
        num_sampling_steps=args.esmfold2_steps,
        num_samples=1,
        seed=args.seed,
        device=args.device,
        score_ipsae2=True,
        ipsae2_all_pairs=True,
    )

    for idx, entry in enumerate(pending_entries, start=1):
        sample_key = str(entry["sample_key"])
        gen_cif = _find_generated_cif(args.generated_dir.resolve(), sample_key)
        ref_ligand_sdf = spindr_data_dir / str(entry["ligand_sdf"])
        if not ref_ligand_sdf.is_file():
            raise FileNotFoundError(f"Missing reference ligand SDF: {ref_ligand_sdf}")

        sample_work = work_root / sample_key
        if sample_work.exists():
            shutil.rmtree(sample_work)
        sample_work.mkdir(parents=True, exist_ok=True)

        extracted = extract_generated_complex_artifacts(
            gen_cif,
            ref_ligand_sdf,
            sample_work,
            ligand_res_name=str(entry.get("ligand_res_name", "LA0")),
        )
        protein_pdb = Path(extracted["protein_pdb"])
        complex_pdb = Path(extracted["complex_pdb"])
        ligand_sdf = Path(extracted["ligand_sdf"])

        pb_metrics = run_posebusters_clash_validation(buster, ligand_sdf, protein_pdb)

        mpnn_seed = sample_seed(args.seed, sample_key, stage="spindr-ligandmpnn-v1")
        seed_rng(mpnn_seed)
        inv_res = inverse_folder.design(complex_pdb, sample_work / "ligand_mpnn")

        smiles = str(entry["smiles"])
        refold_dir = sample_work / "esmfold2_holo"
        refold_records: list[dict[str, Any]] = []
        for seq_idx, (seq, mpnn_score) in enumerate(
            zip(inv_res.sequences, inv_res.scores)
        ):
            fold_seed = sample_seed(
                args.seed, f"{sample_key}:seq_{seq_idx}", stage="spindr-esmfold2-v1"
            )
            predictor.seed = fold_seed
            spi = StructurePredictionInput(
                sequences=[
                    ProteinInput(id="A", sequence=seq),
                    LigandInput(id="L", smiles=smiles),
                ]
            )
            preds = predictor.predict_complex(
                spi,
                refold_dir,
                name=f"seq_{seq_idx:02d}",
            )
            pred = preds[0]
            scrmsd = compute_ca_scrmsd(protein_pdb, pred.structure_path, chain_id="A")
            pair_ipsae2 = extract_pair_ipsae2(pred.extra.get("ipsae2"), "A", "L")
            refold_records.append(
                {
                    "seq_index": seq_idx,
                    "sequence": seq,
                    "ligand_mpnn_nll": _clean_scalar(mpnn_score),
                    "scrmsd_A": _clean_scalar(scrmsd),
                    "plddt": _clean_scalar(pred.plddt),
                    "ptm": _clean_scalar(pred.ptm),
                    "iptm": _clean_scalar(pred.iptm),
                    "ipsae2": pair_ipsae2["ipsae2"],
                    "ipsae2_A_to_L": pair_ipsae2["ipsae2_12"],
                    "ipsae2_L_to_A": pair_ipsae2["ipsae2_21"],
                    "ipsae2_status": pair_ipsae2["status"],
                    "refold_cif": str(pred.structure_path),
                }
            )
            if not args.keep_refold_cifs:
                for p in (
                    pred.structure_path,
                    pred.structure_path.with_suffix(".pae.json.gz"),
                    pred.structure_path.with_suffix(".ipsae2.json"),
                ):
                    p.unlink(missing_ok=True)

        valid_scrmsds = [
            (rec["scrmsd_A"], rec)
            for rec in refold_records
            if rec["scrmsd_A"] is not None
        ]
        if valid_scrmsds:
            best_scrmsd, best_rec = min(valid_scrmsds, key=lambda item: item[0])
            n_lt_1_5 = sum(1 for val, _ in valid_scrmsds if val < 1.5)
            n_lt_2_0 = sum(1 for val, _ in valid_scrmsds if val < 2.0)
        else:
            best_scrmsd, best_rec = None, None
            n_lt_1_5, n_lt_2_0 = 0, 0

        ipsae2_vals = [
            float(rec["ipsae2"]) for rec in refold_records if rec["ipsae2"] is not None
        ]
        n_seqs = len(refold_records)
        sample_summary = {
            "sample_key": sample_key,
            "target_example_id": entry["target_example_id"],
            "pdb_id": entry["pdb_id"],
            "smiles": smiles,
            "protein_length": int(entry["protein_length"]),
            "ligand_num_atoms": int(entry["ligand_num_atoms"]),
            "num_tokens": int(entry["num_tokens"]),
            "generated_cif": str(gen_cif),
            **extracted,
            **pb_metrics,
            "num_context_atoms_mpnn": int(inv_res.extra.get("num_context_atoms", 0)),
            "num_sequences": n_seqs,
            "min_scrmsd_A": _clean_scalar(best_scrmsd),
            "designable_lt_1_5A": bool(best_scrmsd is not None and best_scrmsd < 1.5),
            "designable_lt_2_0A": bool(best_scrmsd is not None and best_scrmsd < 2.0),
            "n_sequences_lt_1_5A": int(n_lt_1_5),
            "n_sequences_lt_2_0A": int(n_lt_2_0),
            "per_seq_success_lt_1_5A": float(n_lt_1_5 / n_seqs) if n_seqs else 0.0,
            "per_seq_success_lt_2_0A": float(n_lt_2_0 / n_seqs) if n_seqs else 0.0,
            "best_scrmsd_plddt": best_rec["plddt"] if best_rec is not None else None,
            "best_scrmsd_ptm": best_rec["ptm"] if best_rec is not None else None,
            "best_scrmsd_iptm": best_rec["iptm"] if best_rec is not None else None,
            "ipsae2_at_best_scrmsd": best_rec["ipsae2"]
            if best_rec is not None
            else None,
            "max_ipsae2": _clean_scalar(max(ipsae2_vals)) if ipsae2_vals else None,
            "mean_ipsae2": _clean_scalar(float(np.mean(ipsae2_vals)))
            if ipsae2_vals
            else None,
            "refolds": refold_records,
        }
        write_json_atomic(per_sample_dir / f"{sample_key}.json", sample_summary)
        print(
            f"[score shard {args.shard_index}/{args.num_shards}] "
            f"({idx}/{len(pending_entries)}) {sample_key}: "
            f"min_scRMSD={best_scrmsd if best_scrmsd is not None else float('nan'):.3f}A "
            f"PB_clash_free={pb_metrics['pb_minimum_distance_to_protein']} "
            f"ipSAE2={sample_summary['ipsae2_at_best_scrmsd']}",
            flush=True,
        )


def _parse_tmalign_outfmt2(text: str) -> Iterable[tuple[str, str, float, float]]:
    for line in text.splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split("\t")
        if len(parts) < 4:
            parts = line.split()
        if len(parts) < 4:
            continue
        try:
            yield (
                Path(parts[0]).stem,
                Path(parts[1]).stem,
                float(parts[2]),
                float(parts[3]),
            )
        except (TypeError, ValueError):
            continue


def _run_dir_tmalign_chunk(
    tmalign_bin: str,
    query_dir: Path,
    query_list: Path,
    target_dir: Path,
    target_list: Path,
    output_tsv: Path,
) -> None:
    tmp_path = output_tsv.with_suffix(".tmp")
    cmd = [
        tmalign_bin,
        "-dir1",
        f"{query_dir}/",
        str(query_list),
        "-dir2",
        f"{target_dir}/",
        str(target_list),
        "-outfmt",
        "2",
    ]
    completed = subprocess.run(
        cmd,
        text=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        check=False,
    )
    if completed.returncode != 0:
        raise RuntimeError(
            f"TMalign failed ({completed.returncode}): {completed.stderr[-2000:]}"
        )
    tmp_path.write_text(completed.stdout)
    tmp_path.replace(output_tsv)


def compute_batched_tmalign_novelty(
    designable_records: list[dict[str, Any]],
    target_dir: Path,
    target_list_file: Path | None,
    output_dir: Path,
    *,
    tmalign_bin: str = "TMalign",
    chunk_size: int = 8,
    target_chunk_size: int = 3000,
    n_workers: int = 16,
) -> dict[str, Any]:
    """Compute exact batched TM-align novelty against SPINDR training backbones."""
    output_dir.mkdir(parents=True, exist_ok=True)
    if not designable_records:
        return {
            "n_designable": 0,
            "novel_count_tm_query_lt_0_5": 0,
            "novelty_tm_query_lt_0_5_pct": 0.0,
            "novel_count_tm_geo_lt_0_5": 0,
            "novelty_tm_geo_lt_0_5_pct": 0.0,
            "mean_max_tm_query": None,
            "mean_max_tm_geo": None,
            "per_sample": {},
        }

    if target_list_file is not None and target_list_file.is_file():
        target_names = [
            Path(ln.strip()).name
            for ln in target_list_file.read_text().splitlines()
            if ln.strip()
        ]
    else:
        target_names = sorted(p.name for p in target_dir.glob("*.pdb"))
    if not target_names:
        raise ValueError(f"No TM-align reference targets found in {target_dir}")

    staged_queries = output_dir / "queries"
    shutil.rmtree(staged_queries, ignore_errors=True)
    staged_queries.mkdir(parents=True, exist_ok=True)

    query_id_to_sample: dict[str, str] = {}
    query_filenames: list[str] = []
    for idx, rec in enumerate(designable_records):
        qid = f"q_{idx:05d}"
        fname = f"{qid}.pdb"
        dst = staged_queries / fname
        dst.symlink_to(Path(rec["protein_pdb"]).resolve())
        query_id_to_sample[qid] = str(rec["sample_key"])
        query_filenames.append(fname)

    chunk_dir = output_dir / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    t_chunks: list[tuple[int, Path]] = []
    t_step = max(1, target_chunk_size)
    for t_start in range(0, len(target_names), t_step):
        t_idx = t_start // t_step
        t_slice = target_names[t_start : t_start + t_step]
        t_list = chunk_dir / f"targets_{t_idx:04d}.txt"
        t_list.write_text("\n".join(t_slice) + "\n")
        t_chunks.append((t_idx, t_list))

    chunks: list[tuple[str, list[str], Path, Path, Path]] = []
    for start in range(0, len(query_filenames), chunk_size):
        q_idx = start // chunk_size
        q_slice = query_filenames[start : start + chunk_size]
        q_list = chunk_dir / f"queries_{q_idx:04d}.txt"
        q_list.write_text("\n".join(q_slice) + "\n")
        for t_idx, t_list in t_chunks:
            tag = f"q{q_idx:04d}_t{t_idx:04d}"
            out_tsv = chunk_dir / f"results_{tag}.tsv"
            chunks.append((tag, q_slice, q_list, t_list, out_tsv))

    pending = [c for c in chunks if not c[4].is_file() or c[4].stat().st_size == 0]
    if pending:
        with ThreadPoolExecutor(max_workers=min(n_workers, len(pending))) as pool:
            futs = {
                pool.submit(
                    _run_dir_tmalign_chunk,
                    tmalign_bin,
                    staged_queries,
                    q_list,
                    target_dir,
                    t_list,
                    out_tsv,
                ): tag
                for tag, _, q_list, t_list, out_tsv in pending
            }
            for fut in as_completed(futs):
                fut.result()

    per_sample: dict[str, dict[str, Any]] = {}
    for _, q_slice, _, _, out_tsv in chunks:
        valid_qids = {Path(name).stem for name in q_slice}
        for qid, tid, tm_q, tm_t in _parse_tmalign_outfmt2(out_tsv.read_text()):
            if qid not in valid_qids:
                continue
            skey = query_id_to_sample[qid]
            tm_geo = math.sqrt(max(0.0, tm_q) * max(0.0, tm_t))
            cur = per_sample.setdefault(
                skey,
                {
                    "max_tm_query": -1.0,
                    "closest_target_tm_query": None,
                    "max_tm_geo": -1.0,
                    "closest_target_tm_geo": None,
                },
            )
            if tm_q > cur["max_tm_query"]:
                cur["max_tm_query"] = float(tm_q)
                cur["closest_target_tm_query"] = tid
            if tm_geo > cur["max_tm_geo"]:
                cur["max_tm_geo"] = float(tm_geo)
                cur["closest_target_tm_geo"] = tid

    tm_q_vals = [
        v["max_tm_query"] for v in per_sample.values() if v["max_tm_query"] >= 0.0
    ]
    tm_g_vals = [v["max_tm_geo"] for v in per_sample.values() if v["max_tm_geo"] >= 0.0]
    n_des = len(tm_q_vals)
    novel_q = sum(1 for val in tm_q_vals if val < 0.5)
    novel_g = sum(1 for val in tm_g_vals if val < 0.5)
    return {
        "n_designable": n_des,
        "novel_count_tm_query_lt_0_5": int(novel_q),
        "novelty_tm_query_lt_0_5_pct": float(100.0 * novel_q / n_des) if n_des else 0.0,
        "novel_count_tm_geo_lt_0_5": int(novel_g),
        "novelty_tm_geo_lt_0_5_pct": float(100.0 * novel_g / n_des) if n_des else 0.0,
        "mean_max_tm_query": float(np.mean(tm_q_vals)) if tm_q_vals else None,
        "mean_max_tm_geo": float(np.mean(tm_g_vals)) if tm_g_vals else None,
        "per_sample": per_sample,
    }


def _resolve_tmalign_binary(explicit: str | None) -> str:
    if explicit:
        return explicit
    on_path = shutil.which("TMalign")
    if on_path:
        return on_path
    bundle_dir = Path(
        os.environ.get(
            "BUNDLE_DIR", str(Path(__file__).resolve().parents[1] / "artifacts/scope")
        )
    )
    bundled = bundle_dir / "zevals_tools/bin/TMalign"
    if bundled.is_file():
        return str(bundled)
    raise FileNotFoundError(
        "Could not locate TMalign binary on PATH or under BUNDLE_DIR/zevals_tools/bin."
    )


def _resolve_or_materialize_tmalign_targets(
    spindr_data_dir: Path,
    eval_dir: Path,
) -> tuple[Path, Path | None]:
    """Resolve read-only TM-align training targets or build a writable local cache."""
    shared_dir = spindr_data_dir / "tmalign_train_targets"
    shared_list = spindr_data_dir / "tmalign_train_target_list.txt"
    if shared_dir.is_dir() and any(shared_dir.glob("*.pdb")):
        return shared_dir, shared_list if shared_list.is_file() else None

    cache_root = eval_dir / "_tmalign_train_targets_cache"
    cache_dir = cache_root / "tmalign_train_targets"
    cache_list = cache_root / "tmalign_train_target_list.txt"
    if cache_dir.is_dir() and cache_list.is_file() and any(cache_dir.glob("*.pdb")):
        return cache_dir, cache_list

    train_csv = spindr_data_dir / "train.csv"
    cif_base = spindr_data_dir / "cifs"
    if not train_csv.is_file() or not cif_base.is_dir():
        return shared_dir, shared_list if shared_list.is_file() else None

    cache_dir.mkdir(parents=True, exist_ok=True)
    target_names: list[str] = []
    with train_csv.open(newline="") as handle:
        for row in csv.DictReader(handle):
            example_id = str(row["example_id"]).strip()
            rel_path = str(row["path"]).strip()
            cif_path = cif_base / (
                rel_path if rel_path.endswith(".cif") else f"{rel_path}.cif"
            )
            ca_coords = extract_chain_ca_coords(cif_path, chain_id="A")
            pdb_name = f"{example_id}.pdb"
            pdb_lines = [
                _format_pdb_line(
                    "ATOM",
                    serial=idx + 1,
                    atom_name="CA",
                    res_name="GLY",
                    chain_id="A",
                    res_seq=idx + 1,
                    coord=coord,
                    element="C",
                )
                for idx, coord in enumerate(ca_coords)
            ]
            (cache_dir / pdb_name).write_text(
                "\n".join([*pdb_lines, "TER", "END"]) + "\n"
            )
            target_names.append(pdb_name)
    cache_list.write_text("\n".join(target_names) + "\n")
    return cache_dir, cache_list


def aggregate_eval_directory(
    eval_dir: Path,
    *,
    spindr_data_dir: Path,
    tmalign_bin: str,
    tmalign_workers: int = 16,
    tmalign_chunk_size: int = 8,
    expected_samples: int | None = None,
) -> dict[str, Any]:
    """Aggregate all per-sample JSONs in ``eval_dir`` into headline metrics + CSVs."""
    from zevals.proteins.diversity import compute_tmalign_complete_linkage_diversity

    per_sample_dir = eval_dir / "per_sample"
    sample_files = sorted(per_sample_dir.glob("*.json"))
    if not sample_files:
        raise FileNotFoundError(f"No scored sample JSONs found in {per_sample_dir}")
    if expected_samples is not None and len(sample_files) != expected_samples:
        raise ValueError(
            f"Expected {expected_samples} scored samples in {per_sample_dir}, found {len(sample_files)}"
        )

    records = [json.loads(p.read_text()) for p in sample_files]
    records.sort(key=lambda r: str(r["sample_key"]))
    n_total = len(records)

    designable_records = [r for r in records if r.get("designable_lt_1_5A")]
    designable_pdbs = [Path(r["protein_pdb"]) for r in designable_records]

    div_dir = eval_dir / "diversity_tmalign"
    div_metrics = compute_tmalign_complete_linkage_diversity(
        backbone_pdbs=designable_pdbs,
        output_dir=div_dir,
        tmalign_bin=tmalign_bin,
        symmetrize="min",
        chunk_size=tmalign_chunk_size,
        n_workers=max(1, tmalign_workers),
    )

    if designable_records:
        target_dir, target_list = _resolve_or_materialize_tmalign_targets(
            spindr_data_dir, eval_dir
        )
    else:
        target_dir = spindr_data_dir / "tmalign_train_targets"
        target_list = None
    nov_metrics = compute_batched_tmalign_novelty(
        designable_records=designable_records,
        target_dir=target_dir,
        target_list_file=target_list,
        output_dir=eval_dir / "novelty_tmalign",
        tmalign_bin=tmalign_bin,
        chunk_size=tmalign_chunk_size,
        n_workers=max(1, tmalign_workers),
    )
    nov_by_sample = nov_metrics.pop("per_sample", {})

    n_des_1_5 = len(designable_records)
    n_des_2_0 = sum(1 for r in records if r.get("designable_lt_2_0A"))
    per_seq_1_5 = float(np.mean([float(r["per_seq_success_lt_1_5A"]) for r in records]))
    per_seq_2_0 = float(np.mean([float(r["per_seq_success_lt_2_0A"]) for r in records]))

    min_scrmsds = [
        float(r["min_scrmsd_A"]) for r in records if r["min_scrmsd_A"] is not None
    ]
    pb_clash_free = [bool(r["pb_minimum_distance_to_protein"]) for r in records]
    pb_vol_free = [bool(r["pb_volume_overlap_with_protein"]) for r in records]
    pb_both_free = [bool(r["pb_both_clash_free"]) for r in records]
    pb_all_dock = [bool(r["pb_passes_all_dock_checks"]) for r in records]
    pb_n_clashes = [
        int(r["pb_num_pairwise_clashes_protein"])
        for r in records
        if r.get("pb_num_pairwise_clashes_protein") is not None
    ]

    ipsae2_best_scrmsd = [
        float(r["ipsae2_at_best_scrmsd"])
        for r in records
        if r.get("ipsae2_at_best_scrmsd") is not None
    ]
    ipsae2_max = [
        float(r["max_ipsae2"]) for r in records if r.get("max_ipsae2") is not None
    ]
    ipsae2_all_refolds = [
        float(ref["ipsae2"])
        for r in records
        for ref in r.get("refolds", [])
        if ref.get("ipsae2") is not None
    ]
    ipsae2_designable = [
        float(r["ipsae2_at_best_scrmsd"])
        for r in designable_records
        if r.get("ipsae2_at_best_scrmsd") is not None
    ]

    summary = {
        "n_samples": n_total,
        "n_designable_lt_1_5A": n_des_1_5,
        "n_designable_lt_2_0A": n_des_2_0,
        "headline_metrics": {
            "designability_pct": round(100.0 * n_des_1_5 / n_total, 4),
            "per_sequence_success_pct": round(100.0 * per_seq_1_5, 4),
            "diversity_clusters": int(round(div_metrics["tmalign_n_clusters_at_0.5"])),
            "novelty_pct": round(float(nov_metrics["novelty_tm_query_lt_0_5_pct"]), 4),
            "posebusters_clash_free_pct": round(
                100.0 * float(np.mean(pb_clash_free)), 4
            ),
            "ipsae2": (
                round(float(np.mean(ipsae2_best_scrmsd)), 4)
                if ipsae2_best_scrmsd
                else None
            ),
        },
        "protein_quality": {
            "designability_lt_1_5A_pct": 100.0 * n_des_1_5 / n_total,
            "designability_lt_2_0A_pct": 100.0 * n_des_2_0 / n_total,
            "per_sequence_success_lt_1_5A_pct": 100.0 * per_seq_1_5,
            "per_sequence_success_lt_2_0A_pct": 100.0 * per_seq_2_0,
            "mean_min_scrmsd_A": float(np.mean(min_scrmsds)) if min_scrmsds else None,
            "median_min_scrmsd_A": float(np.median(min_scrmsds))
            if min_scrmsds
            else None,
            "diversity_tmalign_n_clusters_at_0_5": int(
                round(div_metrics["tmalign_n_clusters_at_0.5"])
            ),
            "diversity_tmalign_cluster_fraction_at_0_5": _clean_scalar(
                div_metrics["tmalign_cluster_fraction_at_0.5"]
            ),
            "diversity_tmalign_auc": _clean_scalar(
                div_metrics["tmalign_diversity_auc"]
            ),
            **nov_metrics,
        },
        "interaction_quality": {
            "posebusters_clash_free_pct": 100.0 * float(np.mean(pb_clash_free)),
            "posebusters_clash_rate_pct": 100.0 * (1.0 - float(np.mean(pb_clash_free))),
            "posebusters_volume_clash_free_pct": 100.0 * float(np.mean(pb_vol_free)),
            "posebusters_both_clash_free_pct": 100.0 * float(np.mean(pb_both_free)),
            "posebusters_all_dock_checks_pct": 100.0 * float(np.mean(pb_all_dock)),
            "posebusters_mean_pairwise_clashes": (
                float(np.mean(pb_n_clashes)) if pb_n_clashes else None
            ),
            "ipsae2_mean_at_best_scrmsd": (
                float(np.mean(ipsae2_best_scrmsd)) if ipsae2_best_scrmsd else None
            ),
            "ipsae2_median_at_best_scrmsd": (
                float(np.median(ipsae2_best_scrmsd)) if ipsae2_best_scrmsd else None
            ),
            "ipsae2_mean_max_of_8": float(np.mean(ipsae2_max)) if ipsae2_max else None,
            "ipsae2_mean_all_refolds": (
                float(np.mean(ipsae2_all_refolds)) if ipsae2_all_refolds else None
            ),
            "ipsae2_mean_designable_lt_1_5A": (
                float(np.mean(ipsae2_designable)) if ipsae2_designable else None
            ),
        },
    }
    write_json_atomic(eval_dir / "summary.json", summary)

    sample_rows: list[dict[str, Any]] = []
    refold_rows: list[dict[str, Any]] = []
    for rec in records:
        skey = str(rec["sample_key"])
        nov_info = nov_by_sample.get(skey, {})
        row_copy = {k: v for k, v in rec.items() if k != "refolds"}
        row_copy["max_tm_query_train"] = _clean_scalar(nov_info.get("max_tm_query"))
        row_copy["max_tm_geo_train"] = _clean_scalar(nov_info.get("max_tm_geo"))
        row_copy["closest_train_target_tm_query"] = nov_info.get(
            "closest_target_tm_query"
        )
        sample_rows.append(row_copy)
        for ref in rec.get("refolds", []):
            refold_rows.append({"sample_key": skey, **ref})

    if sample_rows:
        with (eval_dir / "per_sample.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(sample_rows[0].keys()))
            writer.writeheader()
            writer.writerows(sample_rows)
    if refold_rows:
        with (eval_dir / "per_refold.csv").open("w", newline="") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(refold_rows[0].keys()))
            writer.writeheader()
            writer.writerows(refold_rows)

    return summary


def cmd_aggregate(args: argparse.Namespace) -> None:
    """CLI handler for single-checkpoint aggregation."""
    repo_root = Path(__file__).resolve().parents[1]
    spindr_data_dir = _resolve_spindr_data_dir(args.spindr_data_dir, repo_root)
    tmalign_bin = _resolve_tmalign_binary(args.tmalign_bin)
    summary = aggregate_eval_directory(
        args.eval_dir.resolve(),
        spindr_data_dir=spindr_data_dir,
        tmalign_bin=tmalign_bin,
        tmalign_workers=args.tmalign_workers,
        tmalign_chunk_size=args.tmalign_chunk_size,
        expected_samples=args.expected_samples,
    )
    print(json.dumps(summary["headline_metrics"], indent=2))


def _minmax_normalize(values: list[float]) -> list[float]:
    """Min-max normalize values across a checkpoint sweep into ``[0, 1]``."""
    if not values:
        return []
    lo = min(values)
    hi = max(values)
    if hi > lo:
        return [(v - lo) / (hi - lo) for v in values]
    fill = 1.0 if hi > 0.0 else 0.0
    return [fill for _ in values]


def cmd_aggregate_sweep(args: argparse.Namespace) -> None:
    """Compare all checkpoint ``summary.json`` files under a sweep root.

    Checkpoints are ranked by an equal-weight min-max normalized composite of
    validation ``designability_pct``, ``diversity_clusters``, and ``novelty_pct``
    (``equal_weight_score``), with ties broken by ``designability_pct``,
    ``per_sequence_success_pct``, ``posebusters_clash_free_pct``, and ``ipsae2``.
    """
    sweep_dir = args.sweep_dir.resolve()
    rows: list[dict[str, Any]] = []
    for summary_path in sorted(sweep_dir.glob("*/summary.json")):
        ckpt_tag = summary_path.parent.name
        data = json.loads(summary_path.read_text())
        hm = data["headline_metrics"]
        rows.append(
            {
                "checkpoint": ckpt_tag,
                "n_samples": data["n_samples"],
                "equal_weight_score": 0.0,
                "designability_pct": hm["designability_pct"],
                "per_sequence_success_pct": hm["per_sequence_success_pct"],
                "diversity_clusters": hm["diversity_clusters"],
                "novelty_pct": hm["novelty_pct"],
                "posebusters_clash_free_pct": hm["posebusters_clash_free_pct"],
                "ipsae2": hm["ipsae2"],
            }
        )
    if not rows:
        raise FileNotFoundError(f"No */summary.json files found under {sweep_dir}")

    des_norm = _minmax_normalize([float(r["designability_pct"] or 0.0) for r in rows])
    div_norm = _minmax_normalize([float(r["diversity_clusters"] or 0.0) for r in rows])
    nov_norm = _minmax_normalize([float(r["novelty_pct"] or 0.0) for r in rows])
    exact_scores: dict[str, float] = {}
    for row, d_n, c_n, n_n in zip(rows, des_norm, div_norm, nov_norm, strict=True):
        score = (d_n + c_n + n_n) / 3.0
        exact_scores[str(row["checkpoint"])] = score
        row["equal_weight_score"] = round(score, 6)

    rows.sort(
        key=lambda r: (
            round(exact_scores[str(r["checkpoint"])], 12),
            float(r["designability_pct"] or 0.0),
            float(r["per_sequence_success_pct"] or 0.0),
            float(r["posebusters_clash_free_pct"] or 0.0),
            float(r["ipsae2"] or 0.0),
        ),
        reverse=True,
    )
    with (sweep_dir / "sweep_summary.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    write_json_atomic(sweep_dir / "best_checkpoint.json", rows[0])
    print(json.dumps({"best": rows[0], "num_checkpoints": len(rows)}, indent=2))


def build_parser() -> argparse.ArgumentParser:
    """Construct CLI argument parser."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="subcommand", required=True)

    p_gen = sub.add_parser("generate", help="Run seeded motif-scaffolding generation.")
    p_gen.add_argument("--package", choices=["zatom2"], default="zatom2")
    p_gen.add_argument("--checkpoint", type=Path, required=True)
    p_gen.add_argument("--inputs", type=Path, required=True)
    p_gen.add_argument("--output", type=Path, required=True)
    p_gen.add_argument("--spindr-data-dir", type=Path, default=None)
    p_gen.add_argument("--seed", type=int, default=42)
    p_gen.add_argument("--num-timesteps", type=int, default=200)
    p_gen.add_argument("--step-scale", type=float, default=1.5)
    p_gen.add_argument("--gamma-0", type=float, default=0.6)
    p_gen.add_argument(
        "--center-option", choices=["motif", "all", "diffuse"], default="motif"
    )
    p_gen.add_argument("--shard-index", type=int, default=0)
    p_gen.add_argument("--num-shards", type=int, default=1)
    p_gen.add_argument("--max-samples", type=int, default=None)
    p_gen.set_defaults(func=cmd_generate)

    p_score = sub.add_parser("score", help="Score generated CIFs with all oracles.")
    p_score.add_argument("--generated-dir", type=Path, required=True)
    p_score.add_argument("--manifest", type=Path, required=True)
    p_score.add_argument("--eval-dir", type=Path, required=True)
    p_score.add_argument("--spindr-data-dir", type=Path, default=None)
    p_score.add_argument("--ligandmpnn-checkpoint", type=Path, default=None)
    p_score.add_argument("--num-sequences", type=int, default=8)
    p_score.add_argument("--mpnn-temperature", type=float, default=0.1)
    p_score.add_argument("--esmfold2-model", type=str, default="biohub/ESMFold2-Fast")
    p_score.add_argument("--num-loops", type=int, default=3)
    p_score.add_argument("--esmfold2-steps", type=int, default=50)
    p_score.add_argument("--seed", type=int, default=42)
    p_score.add_argument("--device", type=str, default=None)
    p_score.add_argument("--shard-index", type=int, default=0)
    p_score.add_argument("--num-shards", type=int, default=1)
    p_score.add_argument("--max-samples", type=int, default=None)
    p_score.add_argument("--keep-refold-cifs", action="store_true")
    p_score.set_defaults(func=cmd_score)

    p_agg = sub.add_parser("aggregate", help="Aggregate per-sample JSONs + TM-align.")
    p_agg.add_argument("--eval-dir", type=Path, required=True)
    p_agg.add_argument("--spindr-data-dir", type=Path, default=None)
    p_agg.add_argument("--tmalign-bin", type=str, default=None)
    p_agg.add_argument("--tmalign-workers", type=int, default=16)
    p_agg.add_argument("--tmalign-chunk-size", type=int, default=8)
    p_agg.add_argument("--expected-samples", type=int, default=None)
    p_agg.set_defaults(func=cmd_aggregate)

    p_swp = sub.add_parser("aggregate-sweep", help="Rank checkpoints in a sweep root.")
    p_swp.add_argument("--sweep-dir", type=Path, required=True)
    p_swp.set_defaults(func=cmd_aggregate_sweep)

    return parser


def main() -> None:
    parser = build_parser()
    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
