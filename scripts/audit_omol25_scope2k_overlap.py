#!/usr/bin/env python3
"""Audit OMol25-4M biomolecular & SPICE subsets vs. SCOPe-2k homology/overlap.

Addresses Reviewer 9Hmr (W1/Q1) for the Zatom-2 ICLR 2027 rebuttal:
1. Scans all 3,986,754 structures across the 80 OMol25-4M `.aselmdb` shards.
2. Quantifies atom-count, heavy-atom-count, and estimated residue-count distributions
   across all OMol25-4M subsets (`data_id`) and all `biomolecules` & `spice`
   subcategories.
3. Extracts source PDB/BioLiP/interface/core/NAKB identifiers from `biomolecules`
   and `spice` entries and cross-references them against the 2,000 SCOPe-2k training
   domains (`data/scope/rungs/seed0/scope_2000.csv`, plus seed1, seed2, and scope_4000).
4. Inspects 3D atomic connectivity (peptide bonds and contiguous backbone segments)
   of overlapping OMol25 entries and representative subcategory samples to verify
   that OMol25 entries are small cropped pocket/interface cutouts (<= 350 atoms
   including H, discontinuous fragments) tokenized as `atom1` elements without
   `atom14` residue frames.
5. Re-evaluates 3-seed ID and OOD protein backbone generation (Designability %,
   Per-sequence success %, and Novelty %) across all 5 models after excluding
   any generated backbones homologous to / matching overlapping SCOPe PDBs,
   superfamilies, or folds.
"""

from __future__ import annotations

import csv
import json
import math
import multiprocessing as mp
import os
import re
import subprocess
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
from fairchem.core.datasets.ase_datasets import AseDBDataset

REPO_ROOT = Path(__file__).resolve().parents[1]
OMOL25_DIR = Path(
    os.environ.get("OMOL25_DATA_DIR", str(REPO_ROOT / "data/omol25/raw/train_4M"))
)
SCOPE_ARTIFACTS_DIR = Path(
    os.environ.get("SCOPE_ARTIFACTS_DIR", str(REPO_ROOT / "artifacts/scope"))
)
SCOPE2K_SEED0_CSV = REPO_ROOT / "data/scope/rungs/seed0/scope_2000.csv"
SCOPE2K_SEED1_CSV = REPO_ROOT / "data/scope/rungs/seed1/scope_2000.csv"
SCOPE2K_SEED2_CSV = REPO_ROOT / "data/scope/rungs/seed2/scope_2000.csv"
SCOPE4K_SEED0_CSV = REPO_ROOT / "data/scope/rungs/seed0/scope_4000.csv"
SCOPE2K_PDB_DIR = REPO_ROOT / "data/scope/rungs/seed0/pdb_2000"
OUT_DIR = REPO_ROOT / "logs/analysis/rebuttal_exp3_omol25_scope_overlap"

SEED42_ID_ROOT = REPO_ROOT / "logs/analysis/scope_best_20260919"
SEED42_OOD_ROOT = REPO_ROOT / "logs/analysis/scope_length_extrapolation_20260919"
SEED42_RFD3_ID_ROOT = (
    SCOPE_ARTIFACTS_DIR
    / "self_consistency/paper_table4/scope_best_rfd3_n1027/"
    "rfd3_step00030000_esmfold2_n1027"
)
SEED42_RFD3_OOD_ROOT = (
    SCOPE_ARTIFACTS_DIR
    / "self_consistency/length_extrapolation/"
    "rfd3_step-00030000_esmfold2_n1024_len129_256"
)
SEED42_TMALIGN_ROOT = (
    SCOPE_ARTIFACTS_DIR / "table3/advanced_novelty_diversity_20260924"
)
REPEATS_ROOT = REPO_ROOT / "logs/table3_inference_repeats"
FOLDSEEK_BIN = Path(
    os.environ.get(
        "FOLDSEEK_BIN",
        str(SCOPE_ARTIFACTS_DIR / "zevals_tools/bin/foldseek"),
    )
)
FOLDSEEK_DB = Path(
    os.environ.get(
        "FOLDSEEK_DB",
        str(SCOPE_ARTIFACTS_DIR / "foldseek_dbs/scope2k_train/db"),
    )
)

MODELS = ("rfd3", "scratch", "joint_no_fc", "joint_fc", "joint_properties_fc")
MODEL_LABELS = {
    "rfd3": "RFdiffusion3",
    "scratch": "Zatom-2 (scratch)",
    "joint_no_fc": "Zatom-2 (joint, no FC)",
    "joint_fc": "Zatom-2 (joint, FC)",
    "joint_properties_fc": "Zatom-2 (joint + MLIP)",
}
SEED42_MODEL_TAGS = {
    "rfd3": "rfd3",
    "scratch": "zatom2_scratch",
    "joint_no_fc": "zatom2_joint_no_fc",
    "joint_fc": "zatom2_joint_fc",
    "joint_properties_fc": "zatom2_joint_properties_fc",
}

COMP_REGEX = re.compile(r"([A-Z][a-z]?)(\d+)")
PDB_DERIVED_BIO_PREFIXES = {
    "pdb_fragments_300K",
    "pdb_fragments_400K",
    "pdb_pockets_300K",
    "pdb_pockets_400K",
    "protein_interface",
    "ml_protein_interface",
    "protein_core",
    "rna",
    "dna",
    "nakb",
}
PROTEIN_PDB_BIO_PREFIXES = {
    "pdb_fragments_300K",
    "pdb_fragments_400K",
    "pdb_pockets_300K",
    "pdb_pockets_400K",
    "protein_interface",
    "ml_protein_interface",
    "protein_core",
}
NUCLEIC_PDB_BIO_PREFIXES = {"rna", "dna", "nakb"}


def parse_composition(comp: str) -> dict[str, int]:
    if not comp:
        return {}
    return {m.group(1): int(m.group(2)) for m in COMP_REGEX.finditer(comp)}


def extract_bio_metadata(src: str) -> tuple[str, str | None, str | None, str | None]:
    """Return (subcategory, pdb_id, chain_id, site_tag) from a biomolecules source string."""
    parts = src.split("/")
    if not parts:
        return ("unknown", None, None, None)
    prefix = parts[0]
    if len(parts) > 2 and parts[0] == "omol":
        prefix = f"{parts[0]}/{parts[1]}"

    if prefix in {
        "pdb_fragments_300K",
        "pdb_fragments_400K",
        "pdb_pockets_300K",
        "pdb_pockets_400K",
    }:
        # e.g. pdb_fragments_400K/5tiu_ABS01_state0_...
        item = parts[1] if len(parts) > 1 else ""
        tokens = item.split("_")
        pdb_id = tokens[0].lower() if tokens and len(tokens[0]) == 4 else None
        site_tag = tokens[1] if len(tokens) > 1 else None
        chain_id = site_tag[0] if site_tag and len(site_tag) >= 3 and "BS" in site_tag else None
        return (prefix, pdb_id, chain_id, site_tag)

    if prefix == "protein_interface":
        # e.g. protein_interface/4nat_ifaceA94_frame9_-1_1/orca.tar.zst
        item = parts[1] if len(parts) > 1 else ""
        tokens = item.split("_")
        pdb_id = tokens[0].lower() if tokens and len(tokens[0]) == 4 else None
        site_tag = tokens[1] if len(tokens) > 1 else None
        chain_id = site_tag[5] if site_tag and site_tag.startswith("iface") and len(site_tag) > 5 else None
        return (prefix, pdb_id, chain_id, site_tag)

    if prefix == "ml_protein_interface":
        # e.g. ml_protein_interface/protein_interface_md_eqv2_bio_4ah7_ifaceD170_0_1_1825/orca.tar.zst
        item = parts[1] if len(parts) > 1 else ""
        m = re.search(r"bio_([0-9a-zA-Z]{4})_(iface[A-Za-z0-9-]+)", item)
        if m:
            pdb_id = m.group(1).lower()
            site_tag = m.group(2)
            chain_id = site_tag[5] if len(site_tag) > 5 else None
            return (prefix, pdb_id, chain_id, site_tag)
        tokens = item.split("_")
        for idx, tok in enumerate(tokens):
            if len(tok) == 4 and tok[0].isdigit():
                site_tag = tokens[idx + 1] if idx + 1 < len(tokens) else None
                return (prefix, tok.lower(), None, site_tag)
        return (prefix, None, None, None)

    if prefix == "protein_core":
        # e.g. protein_core/7ree_coreA904_0_1/orca.tar.zst
        item = parts[1] if len(parts) > 1 else ""
        tokens = item.split("_")
        pdb_id = tokens[0].lower() if tokens and len(tokens[0]) == 4 else None
        site_tag = tokens[1] if len(tokens) > 1 else None
        chain_id = site_tag[4] if site_tag and site_tag.startswith("core") and len(site_tag) > 4 else None
        return (prefix, pdb_id, chain_id, site_tag)

    if prefix in {"rna", "dna", "nakb"}:
        # e.g. rna/7wts_2369_E_frame0_-3_1/orca.tar.zst or nakb/6WR3_A17_eqeq_...
        item = parts[1] if len(parts) > 1 else ""
        tokens = item.split("_")
        pdb_id = tokens[0].lower() if tokens and len(tokens[0]) == 4 else None
        site_tag = tokens[1] if len(tokens) > 1 else None
        chain_id = site_tag[0] if site_tag and site_tag[0].isalpha() else None
        return (prefix, pdb_id, chain_id, site_tag)

    return (prefix, None, None, None)


def extract_spice_metadata(src: str) -> tuple[str, str | None]:
    """Return (subcategory, detail) from a SPICE source string."""
    item = src.split("/")[1] if "/" in src else src
    if item.startswith("SPICE_Dipeptides"):
        m = re.search(r"spice_([a-z]{3}-[a-z]{3})_", item)
        return ("SPICE_Dipeptides", m.group(1) if m else None)
    if item.startswith("SPICE_Amino_Acid_Ligand"):
        m = re.search(r"spice_([A-Za-z0-9]+)_([A-Z]{3})_", item)
        return ("SPICE_Amino_Acid_Ligand", f"{m.group(1)}_{m.group(2)}" if m else None)
    if item.startswith("SPICE_DES370K"):
        return ("SPICE_DES370K", None)
    if item.startswith("SPICE_DES_Monomers"):
        return ("SPICE_DES_Monomers", None)
    if item.startswith("SPICE_Solvated_PubChem"):
        return ("SPICE_Solvated_PubChem", None)
    if item.startswith("SPICE_PubChem_Boron_Silicon"):
        return ("SPICE_PubChem_Boron_Silicon", None)
    if item.startswith("SPICE_PubChem"):
        return ("SPICE_PubChem", None)
    if item.startswith("SPICE_Ion_Pairs"):
        return ("SPICE_Ion_Pairs", None)
    return (item[:30], None)


def scan_single_shard(args: tuple[int, Path, set[str]]) -> dict[str, Any]:
    shard_idx, shard_path, scope_pdb_set = args
    ds = AseDBDataset(
        config={"src": str(shard_path), "a2g_args": {"r_energy": False, "r_forces": False}}
    )
    db = ds.dbs[0]
    n_rows = len(db)

    data_id_counts: Counter[str] = Counter()
    subcat_counts: Counter[str] = Counter()

    # Store compact histograms of num_atoms and n_heavy per category
    atom_hist: dict[str, Counter[int]] = defaultdict(Counter)
    heavy_hist: dict[str, Counter[int]] = defaultdict(Counter)
    nitrogen_hist: dict[str, Counter[int]] = defaultdict(Counter)

    # PDB ID tracking per biomolecule subcategory
    subcat_pdb_counts: dict[str, Counter[str]] = defaultdict(Counter)
    unparsed_bio_examples: list[str] = []

    # Detailed records for any row whose PDB ID is in scope_pdb_set (all 3 seeds + scope4k)
    overlapping_rows: list[dict[str, Any]] = []

    # SPICE dipeptides & amino acid ligand counters
    spice_dipeptides: Counter[str] = Counter()
    spice_aa_ligands: Counter[str] = Counter()

    for idx in range(n_rows):
        row = db._get_row_by_index(idx, include_data=True)
        data = row.data if hasattr(row, "data") else {}
        did = str(data.get("data_id", "unknown"))
        src = str(data.get("source", ""))
        num_atoms = int(data.get("num_atoms", 0))
        comp_str = str(data.get("composition", ""))
        comp = parse_composition(comp_str)
        n_h = comp.get("H", 0)
        n_heavy = num_atoms - n_h if num_atoms >= n_h else sum(v for k, v in comp.items() if k != "H")
        n_n = comp.get("N", 0)

        data_id_counts[did] += 1
        atom_hist[f"data_id:{did}"][num_atoms] += 1
        heavy_hist[f"data_id:{did}"][n_heavy] += 1
        nitrogen_hist[f"data_id:{did}"][n_n] += 1

        if did == "biomolecules":
            subcat, pdb_id, chain_id, site_tag = extract_bio_metadata(src)
            subcat_counts[f"bio:{subcat}"] += 1
            atom_hist[f"bio:{subcat}"][num_atoms] += 1
            heavy_hist[f"bio:{subcat}"][n_heavy] += 1
            nitrogen_hist[f"bio:{subcat}"][n_n] += 1

            if pdb_id is not None:
                subcat_pdb_counts[subcat][pdb_id] += 1
                if pdb_id in scope_pdb_set:
                    overlapping_rows.append(
                        {
                            "shard_idx": shard_idx,
                            "row_idx": idx,
                            "source": src,
                            "subcategory": subcat,
                            "pdb_id": pdb_id,
                            "chain_id": chain_id,
                            "site_tag": site_tag,
                            "num_atoms": num_atoms,
                            "n_heavy": n_heavy,
                            "n_N": n_n,
                            "n_C": comp.get("C", 0),
                            "n_O": comp.get("O", 0),
                            "n_S": comp.get("S", 0),
                            "n_P": comp.get("P", 0),
                            "composition": comp_str,
                        }
                    )
            elif subcat in PDB_DERIVED_BIO_PREFIXES and len(unparsed_bio_examples) < 20:
                unparsed_bio_examples.append(src)

        elif did == "spice":
            subcat, detail = extract_spice_metadata(src)
            subcat_counts[f"spice:{subcat}"] += 1
            atom_hist[f"spice:{subcat}"][num_atoms] += 1
            heavy_hist[f"spice:{subcat}"][n_heavy] += 1
            nitrogen_hist[f"spice:{subcat}"][n_n] += 1
            if subcat == "SPICE_Dipeptides" and detail:
                spice_dipeptides[detail] += 1
            elif subcat == "SPICE_Amino_Acid_Ligand" and detail:
                spice_aa_ligands[detail] += 1

    return {
        "shard_idx": shard_idx,
        "n_rows": n_rows,
        "data_id_counts": dict(data_id_counts),
        "subcat_counts": dict(subcat_counts),
        "atom_hist": {k: dict(v) for k, v in atom_hist.items()},
        "heavy_hist": {k: dict(v) for k, v in heavy_hist.items()},
        "nitrogen_hist": {k: dict(v) for k, v in nitrogen_hist.items()},
        "subcat_pdb_counts": {k: dict(v) for k, v in subcat_pdb_counts.items()},
        "unparsed_bio_examples": unparsed_bio_examples,
        "overlapping_rows": overlapping_rows,
        "spice_dipeptides": dict(spice_dipeptides),
        "spice_aa_ligands": dict(spice_aa_ligands),
    }


def stats_from_counter(hist: Counter[int]) -> dict[str, float]:
    total = sum(hist.values())
    if total == 0:
        return {
            "count": 0,
            "min": math.nan,
            "p05": math.nan,
            "p25": math.nan,
            "median": math.nan,
            "mean": math.nan,
            "std": math.nan,
            "p75": math.nan,
            "p95": math.nan,
            "p99": math.nan,
            "max": math.nan,
        }
    items = sorted(hist.items())
    vals = np.array([k for k, _ in items], dtype=np.float64)
    weights = np.array([v for _, v in items], dtype=np.float64)
    mean = float(np.sum(vals * weights) / total)
    var = float(np.sum(((vals - mean) ** 2) * weights) / total)
    cum = np.cumsum(weights)

    def pct(q: float) -> float:
        target = q * total
        idx = int(np.searchsorted(cum, target, side="left"))
        idx = min(max(idx, 0), len(vals) - 1)
        return float(vals[idx])

    return {
        "count": int(total),
        "min": float(vals[0]),
        "p05": pct(0.05),
        "p25": pct(0.25),
        "median": pct(0.50),
        "mean": mean,
        "std": math.sqrt(max(0.0, var)),
        "p75": pct(0.75),
        "p95": pct(0.95),
        "p99": pct(0.99),
        "max": float(vals[-1]),
    }


def analyze_3d_peptide_connectivity(row_records: list[dict[str, Any]]) -> dict[str, Any]:
    """Inspect 3D coordinates of OMol25 rows to count peptide bonds and contiguous chain lengths."""
    by_shard: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for rec in row_records:
        by_shard[int(rec["shard_idx"])].append(rec)

    peptide_bond_counts: list[int] = []
    max_contiguous_res_counts: list[int] = []
    n_discontinuous_fragments: list[int] = []

    for shard_idx, recs in sorted(by_shard.items()):
        shard_path = OMOL25_DIR / f"data{shard_idx:04d}.aselmdb"
        ds = AseDBDataset(
            config={"src": str(shard_path), "a2g_args": {"r_energy": False, "r_forces": False}}
        )
        db = ds.dbs[0]
        for rec in recs:
            row = db._get_row_by_index(int(rec["row_idx"]), include_data=False)
            atoms = row.toatoms()
            numbers = atoms.get_atomic_numbers()
            pos = atoms.get_positions()

            # Find C=O carbonyl carbons: C (Z=6) within 1.15..1.30 A of O (Z=8)
            c_idx = np.where(numbers == 6)[0]
            n_idx = np.where(numbers == 7)[0]
            o_idx = np.where(numbers == 8)[0]

            if len(c_idx) == 0 or len(n_idx) == 0 or len(o_idx) == 0:
                peptide_bond_counts.append(0)
                max_contiguous_res_counts.append(0)
                n_discontinuous_fragments.append(0)
                continue

            # Distance C to O
            d_co = np.linalg.norm(pos[c_idx][:, None, :] - pos[o_idx][None, :, :], axis=-1)
            carbonyl_mask = np.any((d_co >= 1.15) & (d_co <= 1.30), axis=1)
            carbonyl_c = c_idx[carbonyl_mask]

            if len(carbonyl_c) == 0:
                peptide_bond_counts.append(0)
                max_contiguous_res_counts.append(0)
                n_discontinuous_fragments.append(0)
                continue

            # Amide/peptide bond: carbonyl C to N within 1.25..1.45 A
            d_cn = np.linalg.norm(pos[carbonyl_c][:, None, :] - pos[n_idx][None, :, :], axis=-1)
            pep_pairs = np.argwhere((d_cn >= 1.25) & (d_cn <= 1.45))
            n_pep = len(pep_pairs)
            peptide_bond_counts.append(int(n_pep))

            # Estimate contiguous peptide segments by linking N_i - CA_i - C(=O)_i - N_{i+1}
            # CA is a non-carbonyl C bonded to both an N (1.38..1.56 A) and a carbonyl C (1.45..1.62 A)
            non_carb_c = c_idx[~carbonyl_mask]
            if len(non_carb_c) == 0 or n_pep == 0:
                max_contiguous_res_counts.append(1 if n_pep > 0 else 0)
                n_discontinuous_fragments.append(int(n_pep))
                continue

            d_nca = np.linalg.norm(pos[n_idx][:, None, :] - pos[non_carb_c][None, :, :], axis=-1)
            d_cac = np.linalg.norm(pos[non_carb_c][:, None, :] - pos[carbonyl_c][None, :, :], axis=-1)

            # Build directed graph among peptide bonds: pep_bond p1=(c1, n1) -> p2=(c2, n2)
            # if n1 is bonded to some CA which is bonded to c2
            adj: dict[int, list[int]] = defaultdict(list)
            in_deg: Counter[int] = Counter()
            for p_idx1, (c1_i, n1_i) in enumerate(pep_pairs):
                # CA attached to n1_i
                ca_candidates = np.where((d_nca[n1_i] >= 1.38) & (d_nca[n1_i] <= 1.56))[0]
                for p_idx2, (c2_i, n2_i) in enumerate(pep_pairs):
                    if p_idx1 == p_idx2:
                        continue
                    if any((d_cac[ca_i, c2_i] >= 1.45) & (d_cac[ca_i, c2_i] <= 1.62) for ca_i in ca_candidates):
                        adj[p_idx1].append(p_idx2)
                        in_deg[p_idx2] += 1

            # Longest path in DAG of peptide bonds (+1 for number of linked residues)
            max_chain_bonds = 1
            n_chains = 0
            visited = set()
            for p_idx in range(n_pep):
                if in_deg[p_idx] == 0:
                    n_chains += 1
                    # BFS/DFS depth
                    stack = [(p_idx, 1)]
                    while stack:
                        u, depth = stack.pop()
                        visited.add(u)
                        max_chain_bonds = max(max_chain_bonds, depth)
                        for v in adj.get(u, []):
                            if depth + 1 <= n_pep:
                                stack.append((v, depth + 1))
            if n_chains == 0 and n_pep > 0:
                n_chains = 1
            # A chain of k consecutive peptide bonds spans k+1 residues (or capped ends)
            max_contiguous_res_counts.append(int(max_chain_bonds + 1))
            n_discontinuous_fragments.append(int(n_chains))

    arr_pep = np.array(peptide_bond_counts, dtype=float)
    arr_contig = np.array(max_contiguous_res_counts, dtype=float)
    arr_frag = np.array(n_discontinuous_fragments, dtype=float)
    return {
        "n_inspected": len(row_records),
        "peptide_bonds_mean": float(np.mean(arr_pep)) if len(arr_pep) else 0.0,
        "peptide_bonds_median": float(np.median(arr_pep)) if len(arr_pep) else 0.0,
        "peptide_bonds_p95": float(np.percentile(arr_pep, 95)) if len(arr_pep) else 0.0,
        "peptide_bonds_max": float(np.max(arr_pep)) if len(arr_pep) else 0.0,
        "max_contiguous_residues_mean": float(np.mean(arr_contig)) if len(arr_contig) else 0.0,
        "max_contiguous_residues_median": float(np.median(arr_contig)) if len(arr_contig) else 0.0,
        "max_contiguous_residues_p95": float(np.percentile(arr_contig, 95)) if len(arr_contig) else 0.0,
        "max_contiguous_residues_max": float(np.max(arr_contig)) if len(arr_contig) else 0.0,
        "discontinuous_fragments_mean": float(np.mean(arr_frag)) if len(arr_frag) else 0.0,
        "discontinuous_fragments_median": float(np.median(arr_frag)) if len(arr_frag) else 0.0,
    }


def load_scope_csv(path: Path) -> list[dict[str, Any]]:
    rows = []
    with path.open(newline="") as f:
        for r in csv.DictReader(f):
            pdb_id = r["pdb_id"].strip().lower()
            dom_id = r["domain_id"].strip()
            s_class = r["scope_class"].strip()
            s_fold = r["scope_fold"].strip()
            s_sfam = r["scope_superfamily"].strip()
            s_fam = r["scope_family"].strip()
            chain_char = dom_id[5].upper() if len(dom_id) > 5 and dom_id[5] != "_" else None
            rows.append(
                {
                    "example_id": r["example_id"],
                    "pdb_id": pdb_id,
                    "domain_id": dom_id,
                    "chain_id": chain_char,
                    "scope_class": s_class,
                    "fold_id": f"{s_class}.{s_fold}",
                    "superfamily_id": f"{s_class}.{s_fold}.{s_sfam}",
                    "family_id": f"{s_class}.{s_fold}.{s_sfam}.{s_fam}",
                    "length": int(r["length"]),
                }
            )
    return rows


def get_scope_domain_residue_range(domain_id: str) -> tuple[set[str], set[int]]:
    """Read `data/scope/rungs/seed0/pdb_2000/<domain_id>.pdb` to get chains and residue numbers."""
    pdb_path = SCOPE2K_PDB_DIR / f"{domain_id}.pdb"
    chains: set[str] = set()
    res_nums: set[int] = set()
    if not pdb_path.exists():
        return chains, res_nums
    with pdb_path.open("r", errors="replace") as f:
        for line in f:
            if line.startswith("ATOM  "):
                ch = line[21].strip().upper()
                if ch:
                    chains.add(ch)
                try:
                    res_nums.add(int(line[22:26].strip()))
                except ValueError:
                    pass
    return chains, res_nums


def get_cohort_root(model: str, cohort: str, seed: int) -> Path:
    if seed == 42:
        if model == "rfd3":
            return SEED42_RFD3_ID_ROOT if cohort == "id" else SEED42_RFD3_OOD_ROOT
        return (SEED42_ID_ROOT if cohort == "id" else SEED42_OOD_ROOT) / model
    return REPEATS_ROOT / f"{model}_{cohort}_samplingseed{seed}"


def get_tmalign_dir(model: str, cohort: str, seed: int) -> Path:
    if seed == 42:
        tag = SEED42_MODEL_TAGS[model]
        sub = f"table3a_{tag}" if cohort == "id" else f"table3b_primary_{tag}"
        return SEED42_TMALIGN_ROOT / sub / "novelty_tmalign_query"
    row_id = f"{model}_{cohort}_samplingseed{seed}"
    return REPEATS_ROOT / row_id / "paper_metrics" / row_id / "novelty_tmalign_query"


def run_foldseek_nearest_targets(cohort_root: Path, entries: list[dict[str, Any]], cache_dir: Path) -> dict[str, tuple[str, float]]:
    """Return {sample: (nearest_domain_id, max_fident_or_alntmscore)} for all entries using Foldseek."""
    cache_file = cache_dir / "foldseek_nearest_scope2k.json"
    if cache_file.is_file():
        data = json.loads(cache_file.read_text())
        if len(data) >= len(entries):
            return {k: (v["target"], float(v["tm"])) for k, v in data.items()}

    # Check if best_foldseek_hits.csv already exists under cohort_root
    existing_csv = cohort_root / "novelty/scope2k_train/best_foldseek_hits.csv"
    if existing_csv.is_file():
        out: dict[str, tuple[str, float]] = {}
        with existing_csv.open(newline="") as f:
            for row in csv.DictReader(f):
                q = row["query"]
                t = row.get("best_target", "").split("_MODEL_")[0]
                tm = float(row["max_tm"]) if row.get("max_tm") not in (None, "", "nan") else 0.0
                out[q] = (t, tm)
        if all(e["sample"] in out for e in entries):
            cache_dir.mkdir(parents=True, exist_ok=True)
            cache_file.write_text(
                json.dumps({k: {"target": v[0], "tm": v[1]} for k, v in out.items()}, indent=2)
            )
            return out

    # Otherwise run foldseek easy-search on all entry backbones
    cache_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="fs_audit_") as tmpdir:
        tmp = Path(tmpdir)
        qdir = tmp / "queries"
        qdir.mkdir()
        for e in entries:
            link = qdir / f"{e['sample']}.pdb"
            link.symlink_to(Path(e["backbone_pdb"]).resolve())
        tsv_out = tmp / "hits.tsv"
        cmd = [
            str(FOLDSEEK_BIN),
            "easy-search",
            str(qdir),
            str(FOLDSEEK_DB),
            str(tsv_out),
            str(tmp / "work"),
            "--alignment-type",
            "1",
            "--tmscore-threshold",
            "0.0",
            "--max-seqs",
            "2000",
            "-e",
            "100000",
            "--format-output",
            "query,target,alntmscore,qtmscore,ttmscore",
            "--threads",
            "8",
        ]
        subprocess.run(cmd, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        best: dict[str, tuple[str, float]] = {}
        if tsv_out.is_file():
            with tsv_out.open("r") as f:
                for line in f:
                    parts = line.strip().split("\t")
                    if len(parts) < 4:
                        continue
                    q = Path(parts[0]).stem
                    t = Path(parts[1]).stem.split("_MODEL_")[0]
                    qtm = float(parts[3])
                    if q not in best or qtm > best[q][1]:
                        best[q] = (t, qtm)
        for e in entries:
            best.setdefault(e["sample"], ("none", 0.0))
        cache_file.write_text(
            json.dumps({k: {"target": v[0], "tm": v[1]} for k, v in best.items()}, indent=2)
        )
        return best


def parse_tmalign_cohort(
    tmalign_dir: Path,
    pdb_overlap_domains: set[str],
    sfam_overlap_domains: set[str],
    fold_overlap_domains: set[str],
) -> dict[str, dict[str, Any]]:
    """Parse exact TMalign chunks for a cohort and compute max TM across all & non-overlapping sets."""
    manifest = json.loads((tmalign_dir / "manifest.json").read_text())
    samples: list[str] = manifest["samples"]
    query_to_sample = {f"query_{idx:06d}": s for idx, s in enumerate(samples)}

    stats: dict[str, dict[str, Any]] = {
        s: {
            "max_tm_q_all": 0.0,
            "best_target_q_all": "",
            "max_tm_geo_all": 0.0,
            "best_target_geo_all": "",
            "max_tm_q_pdb_ov": 0.0,
            "max_tm_q_sfam_ov": 0.0,
            "max_tm_q_fold_ov": 0.0,
            "max_tm_geo_pdb_ov": 0.0,
            "max_tm_geo_sfam_ov": 0.0,
            "max_tm_geo_fold_ov": 0.0,
            "max_tm_q_excl_pdb": 0.0,
            "max_tm_q_excl_sfam": 0.0,
            "max_tm_q_excl_fold": 0.0,
            "max_tm_geo_excl_pdb": 0.0,
            "max_tm_geo_excl_sfam": 0.0,
            "max_tm_geo_excl_fold": 0.0,
        }
        for s in samples
    }

    chunk_dir = tmalign_dir / "chunks"
    for tsv_path in sorted(chunk_dir.glob("results_*.tsv")):
        with tsv_path.open("r") as f:
            for line in f:
                if not line.strip() or line.startswith("#"):
                    continue
                parts = line.split("\t")
                if len(parts) < 4:
                    continue
                q_id = Path(parts[0]).stem
                sample = query_to_sample.get(q_id)
                if sample is None:
                    continue
                t_id = Path(parts[1]).stem
                tm_q = float(parts[2])
                tm_t = float(parts[3])
                tm_geo = math.sqrt(max(0.0, tm_q * tm_t))

                st = stats[sample]
                if tm_q > st["max_tm_q_all"]:
                    st["max_tm_q_all"] = tm_q
                    st["best_target_q_all"] = t_id
                if tm_geo > st["max_tm_geo_all"]:
                    st["max_tm_geo_all"] = tm_geo
                    st["best_target_geo_all"] = t_id

                if t_id in pdb_overlap_domains:
                    if tm_q > st["max_tm_q_pdb_ov"]:
                        st["max_tm_q_pdb_ov"] = tm_q
                    if tm_geo > st["max_tm_geo_pdb_ov"]:
                        st["max_tm_geo_pdb_ov"] = tm_geo
                else:
                    if tm_q > st["max_tm_q_excl_pdb"]:
                        st["max_tm_q_excl_pdb"] = tm_q
                    if tm_geo > st["max_tm_geo_excl_pdb"]:
                        st["max_tm_geo_excl_pdb"] = tm_geo

                if t_id in sfam_overlap_domains:
                    if tm_q > st["max_tm_q_sfam_ov"]:
                        st["max_tm_q_sfam_ov"] = tm_q
                    if tm_geo > st["max_tm_geo_sfam_ov"]:
                        st["max_tm_geo_sfam_ov"] = tm_geo
                else:
                    if tm_q > st["max_tm_q_excl_sfam"]:
                        st["max_tm_q_excl_sfam"] = tm_q
                    if tm_geo > st["max_tm_geo_excl_sfam"]:
                        st["max_tm_geo_excl_sfam"] = tm_geo

                if t_id in fold_overlap_domains:
                    if tm_q > st["max_tm_q_fold_ov"]:
                        st["max_tm_q_fold_ov"] = tm_q
                    if tm_geo > st["max_tm_geo_fold_ov"]:
                        st["max_tm_geo_fold_ov"] = tm_geo
                else:
                    if tm_q > st["max_tm_q_excl_fold"]:
                        st["max_tm_q_excl_fold"] = tm_q
                    if tm_geo > st["max_tm_geo_excl_fold"]:
                        st["max_tm_geo_excl_fold"] = tm_geo

    return stats


def load_cohort_entries(cohort_root: Path, cohort: str) -> list[dict[str, Any]]:
    details = json.loads((cohort_root / "self_consistency_details.json").read_text())
    local_backbones: dict[str, Path] = {}
    for p in cohort_root.glob("shards/*/backbones/*.pdb"):
        local_backbones[p.name] = p

    refolds_by_sample: dict[str, list[float]] = defaultdict(list)
    for r in details.get("per_refold", []):
        val = r.get("scRMSD")
        if val is not None and math.isfinite(float(val)):
            refolds_by_sample[str(r["sample"])].append(float(val))

    entries: list[dict[str, Any]] = []
    for b in details.get("per_backbone", []):
        sample = str(b["sample"])
        m = re.search(r"(?:^|_)len(\d+)(?:_|$)", sample)
        length = int(m.group(1)) if m else int(b.get("length", 0))
        if cohort == "ood" and not (129 <= length <= 256):
            continue
        if cohort == "id" and not (50 <= length <= 128):
            continue
        raw_pdb = Path(str(b.get("backbone_pdb", sample + ".pdb")))
        pdb_path = local_backbones.get(raw_pdb.name, raw_pdb)
        sc_vals = refolds_by_sample[sample]
        min_sc = min(sc_vals) if sc_vals else math.nan
        n_pass = sum(v < 1.5 for v in sc_vals)
        entries.append(
            {
                "sample": sample,
                "length": length,
                "backbone_pdb": str(pdb_path),
                "designable": bool(sc_vals and min_sc < 1.5),
                "n_passing_refolds": n_pass,
                "n_refolds": len(sc_vals),
                "min_scRMSD": min_sc,
            }
        )
    return entries


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.time()

    # 1. Load SCOPe-2k and SCOPe-4k metadata
    scope2k_s0 = load_scope_csv(SCOPE2K_SEED0_CSV)
    scope2k_s1 = load_scope_csv(SCOPE2K_SEED1_CSV)
    scope2k_s2 = load_scope_csv(SCOPE2K_SEED2_CSV)
    scope4k_s0 = load_scope_csv(SCOPE4K_SEED0_CSV)

    all_scope_pdbs = (
        {r["pdb_id"] for r in scope2k_s0}
        | {r["pdb_id"] for r in scope2k_s1}
        | {r["pdb_id"] for r in scope2k_s2}
        | {r["pdb_id"] for r in scope4k_s0}
    )
    print(f"Loaded SCOPe metadata: seed0 has {len(scope2k_s0)} domains ({len({r['pdb_id'] for r in scope2k_s0})} unique PDB IDs).")

    # 2. Scan all 80 OMol25-4M shards in parallel (with disk cache)
    scan_cache_path = OUT_DIR / "omol25_80shards_scan_cache.json"
    if scan_cache_path.is_file():
        print(f"Loading cached 80-shard OMol25-4M scan from {scan_cache_path}...")
        shard_results = json.loads(scan_cache_path.read_text())
        for res in shard_results:
            res["atom_hist"] = {k: {int(ik): iv for ik, iv in v.items()} for k, v in res["atom_hist"].items()}
            res["heavy_hist"] = {k: {int(ik): iv for ik, iv in v.items()} for k, v in res["heavy_hist"].items()}
            res["nitrogen_hist"] = {k: {int(ik): iv for ik, iv in v.items()} for k, v in res["nitrogen_hist"].items()}
    else:
        shards = sorted(OMOL25_DIR.glob("data*.aselmdb"))
        print(f"Scanning {len(shards)} OMol25-4M shards with multiprocessing...")
        worker_args = [(idx, path, all_scope_pdbs) for idx, path in enumerate(shards)]

        with mp.Pool(processes=min(32, os.cpu_count() or 16)) as pool:
            shard_results = pool.map(scan_single_shard, worker_args)
        scan_cache_path.write_text(json.dumps(shard_results))

    t_scan = time.time()
    print(f"Completed 80-shard scan/load in {t_scan - t_start:.1f}s.")

    # Aggregate shard results
    total_rows = sum(r["n_rows"] for r in shard_results)
    data_id_counts: Counter[str] = Counter()
    subcat_counts: Counter[str] = Counter()
    atom_hist: dict[str, Counter[int]] = defaultdict(Counter)
    heavy_hist: dict[str, Counter[int]] = defaultdict(Counter)
    nitrogen_hist: dict[str, Counter[int]] = defaultdict(Counter)
    subcat_pdb_counts: dict[str, Counter[str]] = defaultdict(Counter)
    unparsed_bio_examples: list[str] = []
    overlapping_rows: list[dict[str, Any]] = []
    spice_dipeptides: Counter[str] = Counter()
    spice_aa_ligands: Counter[str] = Counter()

    for res in shard_results:
        data_id_counts.update(res["data_id_counts"])
        subcat_counts.update(res["subcat_counts"])
        for k, v in res["atom_hist"].items():
            atom_hist[k].update(v)
        for k, v in res["heavy_hist"].items():
            heavy_hist[k].update(v)
        for k, v in res["nitrogen_hist"].items():
            nitrogen_hist[k].update(v)
        for k, v in res["subcat_pdb_counts"].items():
            subcat_pdb_counts[k].update(v)
        unparsed_bio_examples.extend(res["unparsed_bio_examples"])
        overlapping_rows.extend(res["overlapping_rows"])
        spice_dipeptides.update(res["spice_dipeptides"])
        spice_aa_ligands.update(res["spice_aa_ligands"])

    # Compute overall histograms
    overall_atom_hist: Counter[int] = Counter()
    overall_heavy_hist: Counter[int] = Counter()
    for k, v in atom_hist.items():
        if k.startswith("data_id:"):
            overall_atom_hist.update(v)
    for k, v in heavy_hist.items():
        if k.startswith("data_id:"):
            overall_heavy_hist.update(v)

    distribution_summary: dict[str, Any] = {
        "overall": {
            "total_atoms": stats_from_counter(overall_atom_hist),
            "heavy_atoms": stats_from_counter(overall_heavy_hist),
        },
        "by_data_id": {},
        "by_biomolecules_subcategory": {},
        "by_spice_subcategory": {},
    }
    for did, count in data_id_counts.most_common():
        distribution_summary["by_data_id"][did] = {
            "count": count,
            "fraction_of_omol25": count / total_rows,
            "total_atoms": stats_from_counter(atom_hist[f"data_id:{did}"]),
            "heavy_atoms": stats_from_counter(heavy_hist[f"data_id:{did}"]),
            "nitrogen_atoms": stats_from_counter(nitrogen_hist[f"data_id:{did}"]),
        }
    bio_total = data_id_counts["biomolecules"]
    for k, count in subcat_counts.most_common():
        if k.startswith("bio:"):
            sub = k[4:]
            distribution_summary["by_biomolecules_subcategory"][sub] = {
                "count": count,
                "fraction_of_biomolecules": count / bio_total if bio_total else 0.0,
                "fraction_of_omol25": count / total_rows,
                "unique_pdb_ids": len(subcat_pdb_counts.get(sub, {})),
                "total_atoms": stats_from_counter(atom_hist[k]),
                "heavy_atoms": stats_from_counter(heavy_hist[k]),
                "nitrogen_atoms": stats_from_counter(nitrogen_hist[k]),
            }
        elif k.startswith("spice:"):
            sub = k[6:]
            distribution_summary["by_spice_subcategory"][sub] = {
                "count": count,
                "fraction_of_spice": count / data_id_counts["spice"] if data_id_counts["spice"] else 0.0,
                "fraction_of_omol25": count / total_rows,
                "total_atoms": stats_from_counter(atom_hist[k]),
                "heavy_atoms": stats_from_counter(heavy_hist[k]),
                "nitrogen_atoms": stats_from_counter(nitrogen_hist[k]),
            }

    # 3. Analyze PDB ID & SCOPe hierarchy overlap
    all_omol_pdbs: Counter[str] = Counter()
    protein_omol_pdbs: Counter[str] = Counter()
    nucleic_omol_pdbs: Counter[str] = Counter()
    for sub, pcounts in subcat_pdb_counts.items():
        all_omol_pdbs.update(pcounts)
        if sub in PROTEIN_PDB_BIO_PREFIXES:
            protein_omol_pdbs.update(pcounts)
        elif sub in NUCLEIC_PDB_BIO_PREFIXES:
            nucleic_omol_pdbs.update(pcounts)

    def compute_scope_overlap(scope_rows: list[dict[str, Any]], label: str) -> dict[str, Any]:
        scope_pdb_to_domains: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in scope_rows:
            scope_pdb_to_domains[r["pdb_id"]].append(r)

        ov_pdbs_all = sorted(set(scope_pdb_to_domains) & set(all_omol_pdbs))
        ov_pdbs_prot = sorted(set(scope_pdb_to_domains) & set(protein_omol_pdbs))
        ov_pdbs_nuc = sorted(set(scope_pdb_to_domains) & set(nucleic_omol_pdbs))

        ov_domains_all = [d for p in ov_pdbs_all for d in scope_pdb_to_domains[p]]
        ov_domains_prot = [d for p in ov_pdbs_prot for d in scope_pdb_to_domains[p]]

        # Subcategory breakdown for this SCOPe set
        by_subcat: dict[str, Any] = {}
        for sub, pcounts in sorted(subcat_pdb_counts.items()):
            sub_ov_pdbs = sorted(set(scope_pdb_to_domains) & set(pcounts))
            sub_ov_doms = [d["domain_id"] for p in sub_ov_pdbs for d in scope_pdb_to_domains[p]]
            sub_omol_rows = sum(pcounts[p] for p in sub_ov_pdbs)
            by_subcat[sub] = {
                "overlapping_pdb_count": len(sub_ov_pdbs),
                "overlapping_scope_domain_count": len(sub_ov_doms),
                "omol25_row_count_from_overlapping_pdbs": sub_omol_rows,
                "overlapping_pdb_ids": sub_ov_pdbs,
            }

        # Hierarchy propagation from all overlapping domains (ov_domains_all)
        ov_fams = {d["family_id"] for d in ov_domains_all}
        ov_sfams = {d["superfamily_id"] for d in ov_domains_all}
        ov_folds = {d["fold_id"] for d in ov_domains_all}

        doms_in_ov_fam = [d["domain_id"] for d in scope_rows if d["family_id"] in ov_fams]
        doms_in_ov_sfam = [d["domain_id"] for d in scope_rows if d["superfamily_id"] in ov_sfams]
        doms_in_ov_fold = [d["domain_id"] for d in scope_rows if d["fold_id"] in ov_folds]

        return {
            "label": label,
            "n_scope_domains": len(scope_rows),
            "n_scope_unique_pdbs": len(scope_pdb_to_domains),
            "n_scope_unique_folds": len({d["fold_id"] for d in scope_rows}),
            "n_scope_unique_superfamilies": len({d["superfamily_id"] for d in scope_rows}),
            "n_scope_unique_families": len({d["family_id"] for d in scope_rows}),
            "exact_pdb_overlap_all": {
                "n_overlapping_pdbs": len(ov_pdbs_all),
                "pct_of_scope_pdbs": 100.0 * len(ov_pdbs_all) / len(scope_pdb_to_domains),
                "n_overlapping_domains": len(ov_domains_all),
                "pct_of_scope_domains": 100.0 * len(ov_domains_all) / len(scope_rows),
                "n_omol25_rows": sum(all_omol_pdbs[p] for p in ov_pdbs_all),
                "pct_of_omol25_total": 100.0 * sum(all_omol_pdbs[p] for p in ov_pdbs_all) / total_rows,
                "pct_of_omol25_biomolecules": 100.0 * sum(all_omol_pdbs[p] for p in ov_pdbs_all) / bio_total,
                "overlapping_pdb_ids": ov_pdbs_all,
                "overlapping_domain_ids": [d["domain_id"] for d in ov_domains_all],
            },
            "exact_pdb_overlap_protein_only": {
                "n_overlapping_pdbs": len(ov_pdbs_prot),
                "pct_of_scope_pdbs": 100.0 * len(ov_pdbs_prot) / len(scope_pdb_to_domains),
                "n_overlapping_domains": len(ov_domains_prot),
                "pct_of_scope_domains": 100.0 * len(ov_domains_prot) / len(scope_rows),
                "n_omol25_rows": sum(protein_omol_pdbs[p] for p in ov_pdbs_prot),
            },
            "exact_pdb_overlap_nucleic_only": {
                "n_overlapping_pdbs": len(ov_pdbs_nuc),
                "n_omol25_rows": sum(nucleic_omol_pdbs[p] for p in ov_pdbs_nuc),
            },
            "hierarchy_overlap": {
                "n_overlapping_families": len(ov_fams),
                "n_domains_in_overlapping_families": len(doms_in_ov_fam),
                "pct_domains_in_overlapping_families": 100.0 * len(doms_in_ov_fam) / len(scope_rows),
                "n_overlapping_superfamilies": len(ov_sfams),
                "n_domains_in_overlapping_superfamilies": len(doms_in_ov_sfam),
                "pct_domains_in_overlapping_superfamilies": 100.0 * len(doms_in_ov_sfam) / len(scope_rows),
                "n_overlapping_folds": len(ov_folds),
                "n_domains_in_overlapping_folds": len(doms_in_ov_fold),
                "pct_domains_in_overlapping_folds": 100.0 * len(doms_in_ov_fold) / len(scope_rows),
                "domains_in_overlapping_pdbs": [d["domain_id"] for d in ov_domains_all],
                "domains_in_overlapping_superfamilies": doms_in_ov_sfam,
                "domains_in_overlapping_folds": doms_in_ov_fold,
            },
            "by_subcategory": by_subcat,
        }

    overlap_s0 = compute_scope_overlap(scope2k_s0, "SCOPe-2k (seed0, canonical training set)")
    overlap_s1 = compute_scope_overlap(scope2k_s1, "SCOPe-2k (seed1)")
    overlap_s2 = compute_scope_overlap(scope2k_s2, "SCOPe-2k (seed2)")
    overlap_4k = compute_scope_overlap(scope4k_s0, "SCOPe-4k (full pool)")

    # Chain & residue-range check on seed0 overlapping rows
    s0_pdb_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for d in scope2k_s0:
        s0_pdb_map[d["pdb_id"]].append(d)

    s0_overlapping_omol_rows = [r for r in overlapping_rows if r["pdb_id"] in s0_pdb_map]
    print(f"Seed0 overlapping OMol25 rows: {len(s0_overlapping_omol_rows)} rows across {overlap_s0['exact_pdb_overlap_all']['n_overlapping_pdbs']} PDB IDs.")

    # Cache residue ranges for seed0 overlapping domains
    dom_chain_res: dict[str, tuple[set[str], set[int]]] = {}
    for p in overlap_s0["exact_pdb_overlap_all"]["overlapping_pdb_ids"]:
        for d in s0_pdb_map[p]:
            dom_chain_res[d["domain_id"]] = get_scope_domain_residue_range(d["domain_id"])

    same_chain_rows = 0
    same_res_rows = 0
    for r in s0_overlapping_omol_rows:
        p = r["pdb_id"]
        r_ch = (r.get("chain_id") or "").upper()
        site = r.get("site_tag") or ""
        m_res = re.search(r"(?:iface|core)[A-Za-z](-?\d+)", site)
        r_res = int(m_res.group(1)) if m_res else None
        matched_chain = False
        matched_res = False
        for d in s0_pdb_map[p]:
            d_chains, d_res = dom_chain_res[d["domain_id"]]
            if not r_ch or r_ch in d_chains or (d["chain_id"] and r_ch == d["chain_id"]):
                matched_chain = True
                if r_res is not None and r_res in d_res:
                    matched_res = True
        if matched_chain:
            same_chain_rows += 1
        if matched_res:
            same_res_rows += 1

    # 4. 3D peptide connectivity check on all seed0-overlapping OMol25 rows
    print("Analyzing 3D peptide bond connectivity on seed0-overlapping OMol25 rows...")
    connectivity_s0_overlap = analyze_3d_peptide_connectivity(s0_overlapping_omol_rows)
    ov_atom_hist = Counter(r["num_atoms"] for r in s0_overlapping_omol_rows)
    ov_heavy_hist = Counter(r["n_heavy"] for r in s0_overlapping_omol_rows)
    ov_n_hist = Counter(r["n_N"] for r in s0_overlapping_omol_rows)

    # 5. Re-evaluate 3-seed ID and OOD Designability, Per-Sequence Success, and Novelty
    # excluding overlapping SCOPe PDBs, superfamilies, and folds
    pdb_ov_doms = set(overlap_s0["hierarchy_overlap"]["domains_in_overlapping_pdbs"])
    sfam_ov_doms = set(overlap_s0["hierarchy_overlap"]["domains_in_overlapping_superfamilies"])
    fold_ov_doms = set(overlap_s0["hierarchy_overlap"]["domains_in_overlapping_folds"])

    print(
        f"Evaluating 3-seed ID & OOD cohorts excluding: "
        f"|D_pdb|={len(pdb_ov_doms)}, |D_sfam|={len(sfam_ov_doms)}, |D_fold|={len(fold_ov_doms)} SCOPe-2k domains..."
    )

    evaluation_results: dict[str, dict[str, Any]] = {"ood": {}, "id": {}}
    fs_cache_root = OUT_DIR / "foldseek_cache"

    for cohort in ("ood", "id"):
        for model in MODELS:
            per_seed_records: dict[int, dict[str, Any]] = {}
            for seed in (42, 43, 44):
                c_root = get_cohort_root(model, cohort, seed)
                tm_dir = get_tmalign_dir(model, cohort, seed)
                entries = load_cohort_entries(c_root, cohort)
                tm_stats = parse_tmalign_cohort(tm_dir, pdb_ov_doms, sfam_ov_doms, fold_ov_doms)
                fs_nearest = run_foldseek_nearest_targets(
                    c_root, entries, fs_cache_root / f"{model}_{cohort}_seed{seed}"
                )

                # Assign each entry (designable or not) its nearest SCOPe-2k target:
                # use exact TMalign best_target_q_all when available (all designable entries),
                # and fallback to Foldseek nearest target for non-designable entries.
                n_total = len(entries)
                n_des = sum(1 for e in entries if e["designable"])
                n_seq_pass = sum(e["n_passing_refolds"] for e in entries)
                n_seq_total = sum(e["n_refolds"] for e in entries)

                # Helper for cohort filtering
                def eval_filtered(excl_pred) -> dict[str, float]:
                    kept = [e for e in entries if not excl_pred(e)]
                    if not kept:
                        return {"n_kept": 0, "des_pct": math.nan, "seq_pct": math.nan}
                    k_des = sum(1 for e in kept if e["designable"])
                    k_seq_pass = sum(e["n_passing_refolds"] for e in kept)
                    k_seq_tot = sum(e["n_refolds"] for e in kept)
                    return {
                        "n_kept": len(kept),
                        "n_excluded": n_total - len(kept),
                        "des_pct": 100.0 * k_des / len(kept),
                        "seq_pct": 100.0 * k_seq_pass / k_seq_tot if k_seq_tot else math.nan,
                    }

                def nearest_target(e: dict[str, Any]) -> str:
                    s = e["sample"]
                    if s in tm_stats and tm_stats[s]["best_target_q_all"]:
                        return tm_stats[s]["best_target_q_all"]
                    return fs_nearest.get(s, ("none", 0.0))[0]

                def nearest_tm_q(e: dict[str, Any]) -> float:
                    s = e["sample"]
                    if s in tm_stats:
                        return tm_stats[s]["max_tm_q_all"]
                    return fs_nearest.get(s, ("none", 0.0))[1]

                # Filter A: Exclude any generated backbone whose nearest SCOPe-2k neighbor is in D_pdb / D_sfam / D_fold
                filt_nn_pdb = eval_filtered(lambda e: nearest_target(e) in pdb_ov_doms)
                filt_nn_sfam = eval_filtered(lambda e: nearest_target(e) in sfam_ov_doms)
                filt_nn_fold = eval_filtered(lambda e: nearest_target(e) in fold_ov_doms)

                # Filter B: Exclude any generated backbone with TM_q >= 0.5 to D_pdb / D_sfam / D_fold
                filt_tm05_pdb = eval_filtered(
                    lambda e: (
                        tm_stats[e["sample"]]["max_tm_q_pdb_ov"] >= 0.5
                        if e["sample"] in tm_stats
                        else (nearest_target(e) in pdb_ov_doms and nearest_tm_q(e) >= 0.5)
                    )
                )
                filt_tm05_sfam = eval_filtered(
                    lambda e: (
                        tm_stats[e["sample"]]["max_tm_q_sfam_ov"] >= 0.5
                        if e["sample"] in tm_stats
                        else (nearest_target(e) in sfam_ov_doms and nearest_tm_q(e) >= 0.5)
                    )
                )
                filt_tm05_fold = eval_filtered(
                    lambda e: (
                        tm_stats[e["sample"]]["max_tm_q_fold_ov"] >= 0.5
                        if e["sample"] in tm_stats
                        else (nearest_target(e) in fold_ov_doms and nearest_tm_q(e) >= 0.5)
                    )
                )

                # Filter C: Exclude any generated backbone with TM_geo >= 0.5 to D_pdb / D_sfam / D_fold
                filt_tmgeo05_pdb = eval_filtered(
                    lambda e: e["sample"] in tm_stats and tm_stats[e["sample"]]["max_tm_geo_pdb_ov"] >= 0.5
                )
                filt_tmgeo05_sfam = eval_filtered(
                    lambda e: e["sample"] in tm_stats and tm_stats[e["sample"]]["max_tm_geo_sfam_ov"] >= 0.5
                )
                filt_tmgeo05_fold = eval_filtered(
                    lambda e: e["sample"] in tm_stats and tm_stats[e["sample"]]["max_tm_geo_fold_ov"] >= 0.5
                )

                # Strict full-denominator homology-penalized designability:
                # designable AND max TM_q (or TM_geo) to overlapping set < 0.5, divided by full n_total
                des_entries = [e for e in entries if e["designable"]]
                strict_tmq_pdb_pct = (
                    100.0
                    * sum(1 for e in des_entries if tm_stats[e["sample"]]["max_tm_q_pdb_ov"] < 0.5)
                    / n_total
                )
                strict_tmq_sfam_pct = (
                    100.0
                    * sum(1 for e in des_entries if tm_stats[e["sample"]]["max_tm_q_sfam_ov"] < 0.5)
                    / n_total
                )
                strict_tmq_fold_pct = (
                    100.0
                    * sum(1 for e in des_entries if tm_stats[e["sample"]]["max_tm_q_fold_ov"] < 0.5)
                    / n_total
                )
                strict_tmgeo_fold_pct = (
                    100.0
                    * sum(1 for e in des_entries if tm_stats[e["sample"]]["max_tm_geo_fold_ov"] < 0.5)
                    / n_total
                )

                # Novelty among designable backbones
                nov_q_all = 100.0 * sum(1 for e in des_entries if tm_stats[e["sample"]]["max_tm_q_all"] < 0.5) / len(des_entries)
                nov_geo_all = 100.0 * sum(1 for e in des_entries if tm_stats[e["sample"]]["max_tm_geo_all"] < 0.5) / len(des_entries)

                # Fraction of designable backbones whose nearest SCOPe-2k neighbor is in D_pdb / D_sfam / D_fold
                des_nn_in_pdb_pct = 100.0 * sum(1 for e in des_entries if tm_stats[e["sample"]]["best_target_q_all"] in pdb_ov_doms) / len(des_entries)
                des_nn_in_sfam_pct = 100.0 * sum(1 for e in des_entries if tm_stats[e["sample"]]["best_target_q_all"] in sfam_ov_doms) / len(des_entries)
                des_nn_in_fold_pct = 100.0 * sum(1 for e in des_entries if tm_stats[e["sample"]]["best_target_q_all"] in fold_ov_doms) / len(des_entries)

                # Fraction of designable backbones with TM_q >= 0.5 or TM_geo >= 0.5 to D_pdb / D_sfam / D_fold
                des_tmq05_pdb_pct = 100.0 * sum(1 for e in des_entries if tm_stats[e["sample"]]["max_tm_q_pdb_ov"] >= 0.5) / len(des_entries)
                des_tmq05_sfam_pct = 100.0 * sum(1 for e in des_entries if tm_stats[e["sample"]]["max_tm_q_sfam_ov"] >= 0.5) / len(des_entries)
                des_tmq05_fold_pct = 100.0 * sum(1 for e in des_entries if tm_stats[e["sample"]]["max_tm_q_fold_ov"] >= 0.5) / len(des_entries)
                des_tmgeo05_pdb_pct = 100.0 * sum(1 for e in des_entries if tm_stats[e["sample"]]["max_tm_geo_pdb_ov"] >= 0.5) / len(des_entries)
                des_tmgeo05_sfam_pct = 100.0 * sum(1 for e in des_entries if tm_stats[e["sample"]]["max_tm_geo_sfam_ov"] >= 0.5) / len(des_entries)
                des_tmgeo05_fold_pct = 100.0 * sum(1 for e in des_entries if tm_stats[e["sample"]]["max_tm_geo_fold_ov"] >= 0.5) / len(des_entries)

                per_seed_records[seed] = {
                    "n_total": n_total,
                    "n_designable": n_des,
                    "baseline_des_pct": 100.0 * n_des / n_total,
                    "baseline_seq_pct": 100.0 * n_seq_pass / n_seq_total,
                    "filt_nn_pdb": filt_nn_pdb,
                    "filt_nn_sfam": filt_nn_sfam,
                    "filt_nn_fold": filt_nn_fold,
                    "filt_tm05_pdb": filt_tm05_pdb,
                    "filt_tm05_sfam": filt_tm05_sfam,
                    "filt_tm05_fold": filt_tm05_fold,
                    "filt_tmgeo05_pdb": filt_tmgeo05_pdb,
                    "filt_tmgeo05_sfam": filt_tmgeo05_sfam,
                    "filt_tmgeo05_fold": filt_tmgeo05_fold,
                    "strict_tmq_pdb_pct": strict_tmq_pdb_pct,
                    "strict_tmq_sfam_pct": strict_tmq_sfam_pct,
                    "strict_tmq_fold_pct": strict_tmq_fold_pct,
                    "strict_tmgeo_fold_pct": strict_tmgeo_fold_pct,
                    "nov_q_all_pct": nov_q_all,
                    "nov_geo_all_pct": nov_geo_all,
                    "des_nn_in_pdb_pct": des_nn_in_pdb_pct,
                    "des_nn_in_sfam_pct": des_nn_in_sfam_pct,
                    "des_nn_in_fold_pct": des_nn_in_fold_pct,
                    "des_tmq05_pdb_pct": des_tmq05_pdb_pct,
                    "des_tmq05_sfam_pct": des_tmq05_sfam_pct,
                    "des_tmq05_fold_pct": des_tmq05_fold_pct,
                    "des_tmgeo05_pdb_pct": des_tmgeo05_pdb_pct,
                    "des_tmgeo05_sfam_pct": des_tmgeo05_sfam_pct,
                    "des_tmgeo05_fold_pct": des_tmgeo05_fold_pct,
                }

            def agg_metric(getter) -> dict[str, float]:
                vals = [float(getter(per_seed_records[s])) for s in (42, 43, 44)]
                return {
                    "mean": float(np.mean(vals)),
                    "std": float(np.std(vals, ddof=1)),
                    "seed42": vals[0],
                    "seed43": vals[1],
                    "seed44": vals[2],
                }

            evaluation_results[cohort][model] = {
                "model_label": MODEL_LABELS[model],
                "baseline_des_pct": agg_metric(lambda r: r["baseline_des_pct"]),
                "baseline_seq_pct": agg_metric(lambda r: r["baseline_seq_pct"]),
                # Filtered cohort by nearest-neighbor membership
                "excl_nn_pdb_des_pct": agg_metric(lambda r: r["filt_nn_pdb"]["des_pct"]),
                "excl_nn_pdb_seq_pct": agg_metric(lambda r: r["filt_nn_pdb"]["seq_pct"]),
                "excl_nn_pdb_n_kept": agg_metric(lambda r: r["filt_nn_pdb"]["n_kept"]),
                "excl_nn_sfam_des_pct": agg_metric(lambda r: r["filt_nn_sfam"]["des_pct"]),
                "excl_nn_sfam_seq_pct": agg_metric(lambda r: r["filt_nn_sfam"]["seq_pct"]),
                "excl_nn_sfam_n_kept": agg_metric(lambda r: r["filt_nn_sfam"]["n_kept"]),
                "excl_nn_fold_des_pct": agg_metric(lambda r: r["filt_nn_fold"]["des_pct"]),
                "excl_nn_fold_seq_pct": agg_metric(lambda r: r["filt_nn_fold"]["seq_pct"]),
                "excl_nn_fold_n_kept": agg_metric(lambda r: r["filt_nn_fold"]["n_kept"]),
                # Filtered cohort by TM_q >= 0.5 match to overlapping set
                "excl_tm05_pdb_des_pct": agg_metric(lambda r: r["filt_tm05_pdb"]["des_pct"]),
                "excl_tm05_pdb_seq_pct": agg_metric(lambda r: r["filt_tm05_pdb"]["seq_pct"]),
                "excl_tm05_pdb_n_kept": agg_metric(lambda r: r["filt_tm05_pdb"]["n_kept"]),
                "excl_tm05_sfam_des_pct": agg_metric(lambda r: r["filt_tm05_sfam"]["des_pct"]),
                "excl_tm05_sfam_seq_pct": agg_metric(lambda r: r["filt_tm05_sfam"]["seq_pct"]),
                "excl_tm05_sfam_n_kept": agg_metric(lambda r: r["filt_tm05_sfam"]["n_kept"]),
                "excl_tm05_fold_des_pct": agg_metric(lambda r: r["filt_tm05_fold"]["des_pct"]),
                "excl_tm05_fold_seq_pct": agg_metric(lambda r: r["filt_tm05_fold"]["seq_pct"]),
                "excl_tm05_fold_n_kept": agg_metric(lambda r: r["filt_tm05_fold"]["n_kept"]),
                # Filtered cohort by TM_geo >= 0.5 match to overlapping set
                "excl_tmgeo05_pdb_des_pct": agg_metric(lambda r: r["filt_tmgeo05_pdb"]["des_pct"]),
                "excl_tmgeo05_sfam_des_pct": agg_metric(lambda r: r["filt_tmgeo05_sfam"]["des_pct"]),
                "excl_tmgeo05_fold_des_pct": agg_metric(lambda r: r["filt_tmgeo05_fold"]["des_pct"]),
                "excl_tmgeo05_fold_seq_pct": agg_metric(lambda r: r["filt_tmgeo05_fold"]["seq_pct"]),
                # Full-denominator homology-penalized designability
                "strict_tmq_pdb_des_pct": agg_metric(lambda r: r["strict_tmq_pdb_pct"]),
                "strict_tmq_sfam_des_pct": agg_metric(lambda r: r["strict_tmq_sfam_pct"]),
                "strict_tmq_fold_des_pct": agg_metric(lambda r: r["strict_tmq_fold_pct"]),
                "strict_tmgeo_fold_des_pct": agg_metric(lambda r: r["strict_tmgeo_fold_pct"]),
                # Overlap diagnostics among designable backbones
                "des_nn_in_pdb_pct": agg_metric(lambda r: r["des_nn_in_pdb_pct"]),
                "des_nn_in_sfam_pct": agg_metric(lambda r: r["des_nn_in_sfam_pct"]),
                "des_nn_in_fold_pct": agg_metric(lambda r: r["des_nn_in_fold_pct"]),
                "des_tmq05_pdb_pct": agg_metric(lambda r: r["des_tmq05_pdb_pct"]),
                "des_tmq05_sfam_pct": agg_metric(lambda r: r["des_tmq05_sfam_pct"]),
                "des_tmq05_fold_pct": agg_metric(lambda r: r["des_tmq05_fold_pct"]),
                "des_tmgeo05_pdb_pct": agg_metric(lambda r: r["des_tmgeo05_pdb_pct"]),
                "des_tmgeo05_sfam_pct": agg_metric(lambda r: r["des_tmgeo05_sfam_pct"]),
                "des_tmgeo05_fold_pct": agg_metric(lambda r: r["des_tmgeo05_fold_pct"]),
                "per_seed": per_seed_records,
            }
            print(
                f"[{cohort.upper()} | {MODEL_LABELS[model]}] "
                f"Baseline Des={evaluation_results[cohort][model]['baseline_des_pct']['mean']:.2f}% | "
                f"Excl-NN-PDB Des={evaluation_results[cohort][model]['excl_nn_pdb_des_pct']['mean']:.2f}% | "
                f"Excl-NN-Sfam Des={evaluation_results[cohort][model]['excl_nn_sfam_des_pct']['mean']:.2f}% | "
                f"Excl-NN-Fold Des={evaluation_results[cohort][model]['excl_nn_fold_des_pct']['mean']:.2f}% | "
                f"Excl-TMq>=0.5-Fold Des={evaluation_results[cohort][model]['excl_tm05_fold_des_pct']['mean']:.2f}%"
            )

    full_report = {
        "omol25_total_rows": total_rows,
        "unique_omol25_pdbs_all": len(all_omol_pdbs),
        "unique_omol25_pdbs_protein": len(protein_omol_pdbs),
        "unique_omol25_pdbs_nucleic": len(nucleic_omol_pdbs),
        "unparsed_bio_examples_count": len(unparsed_bio_examples),
        "unparsed_bio_examples": unparsed_bio_examples[:20],
        "spice_summary": {
            "total_spice_rows": data_id_counts["spice"],
            "unique_dipeptides": len(spice_dipeptides),
            "unique_aa_ligand_pairs": len(spice_aa_ligands),
            "top_dipeptides": spice_dipeptides.most_common(10),
            "top_aa_ligands": spice_aa_ligands.most_common(10),
        },
        "distribution_summary": distribution_summary,
        "scope_overlap": {
            "seed0_2k": overlap_s0,
            "seed1_2k": overlap_s1,
            "seed2_2k": overlap_s2,
            "seed0_4k": overlap_4k,
        },
        "seed0_overlapping_omol25_rows_analysis": {
            "n_rows": len(s0_overlapping_omol_rows),
            "same_chain_rows": same_chain_rows,
            "same_residue_center_rows": same_res_rows,
            "total_atoms": stats_from_counter(ov_atom_hist),
            "heavy_atoms": stats_from_counter(ov_heavy_hist),
            "nitrogen_atoms": stats_from_counter(ov_n_hist),
            "connectivity_3d": connectivity_s0_overlap,
        },
        "evaluation_excluding_overlaps": evaluation_results,
        "elapsed_seconds": time.time() - t_start,
    }

    out_json = OUT_DIR / "omol25_scope2k_overlap_audit.json"
    out_json.write_text(json.dumps(full_report, indent=2))
    print(f"Saved full audit JSON to {out_json} in {time.time() - t_start:.1f}s.")


if __name__ == "__main__":
    main()
