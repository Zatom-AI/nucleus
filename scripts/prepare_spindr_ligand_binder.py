#!/usr/bin/env python3
"""Prepare the length-filtered SPINDR (<=384 tokens) ligand-conditioned protein dataset.

Following FLOWR.ROOT (Cremer et al., 2025; Zenodo record 16375073, CC BY 4.0),
this script processes the official SPINDR ``train``, ``val``, and ``test`` splits
into AtomWorks/Zatom-2/Zatom-2P compatible mmCIF files, metadata CSVs, canonical
TM-align training reference PDBs, and deterministic motif-scaffolding inference
inputs (96 validation sweep designs and 1,000 test evaluation designs).

Key invariants enforced for every retained complex:
1. Protein chain is cleaned to canonical 20 amino-acid heavy atoms with complete
   ``N, CA, C, O`` backbones (terminal caps ``ACE/NMA/NME/NH2``, waters, ``OXT``,
   ``UNK``, and hydrogens removed; ``MSE -> MET`` and standard protonation tags
   normalized; nucleic-acid-containing entries excluded; single protein chain
   with ``>= 30`` resolved residues).
2. Ligand SDF is sanitized with all hydrogens removed via
   ``Chem.RemoveAllHs(mol, sanitize=True)``, single connected covalent fragment,
   ``>= 1`` heavy atom, finite 3D coordinates, and minimum protein-ligand heavy
   atom distance ``< 8.0`` A.
3. Total Zatom-2 token count ``protein_residues + ligand_heavy_atoms <= 384``.
4. Ligand atoms are written on chain ``L`` (``res_id=1``) under the non-CCD
   3-letter code ``LA0`` with explicit RDKit covalent bond orders and formal
   charges, avoiding both CCD template atom injection during ``atomworks`` CIF
   parsing and ``UNL/UNK`` filtering in ``HandleUndesiredResTokens``.
"""

from __future__ import annotations

import argparse
import csv
import json
import multiprocessing as mp
import os
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

os.environ["PYTHON_DOTENV_DISABLED"] = "1"
os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("MKL_NUM_THREADS", "1")

import biotite.structure as struc
import numpy as np
from atomworks.io.utils.io_utils import to_cif_file
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")

STANDARD_AA_SET = frozenset(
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

MODIFIED_AA_MAP = {
    "HID": "HIS",
    "HIE": "HIS",
    "HIP": "HIS",
    "HSD": "HIS",
    "HSE": "HIS",
    "HSP": "HIS",
    "CYX": "CYS",
    "CYM": "CYS",
    "ASH": "ASP",
    "GLH": "GLU",
    "LYN": "LYS",
    "ARN": "ARG",
    "MSE": "MET",
}

IGNORED_RES_NAMES = frozenset({"ACE", "NMA", "NME", "NH2", "HOH", "WAT", "DOD", "UNK"})

NUCLEIC_RES_NAMES = frozenset(
    {"A", "C", "G", "U", "I", "DA", "DC", "DG", "DT", "DI", "DU"}
)

RDKIT_BOND_TO_BIOTITE = {
    Chem.BondType.SINGLE: struc.BondType.SINGLE,
    Chem.BondType.DOUBLE: struc.BondType.DOUBLE,
    Chem.BondType.TRIPLE: struc.BondType.TRIPLE,
    Chem.BondType.AROMATIC: struc.BondType.AROMATIC_SINGLE,
}

DEFAULT_LIGAND_RES_NAME = "LA0"


@dataclass(frozen=True)
class ComplexRecord:
    """Metadata row for one accepted SPINDR complex."""

    example_id: str
    pdb_id: str
    smiles: str
    protein_length: int
    ligand_num_atoms: int
    num_tokens: int
    min_prot_lig_dist: float
    split: str
    path: str


def _is_hydrogen(atom_name: str, element: str) -> bool:
    if element.upper() in {"H", "D", "T"}:
        return True
    if atom_name.startswith(("H", "D", "T")):
        return True
    if len(atom_name) >= 2 and atom_name[0].isdigit() and atom_name[1] in {"H", "D"}:
        return True
    return False


def parse_clean_protein_pdb(
    pdb_path: Path,
    *,
    min_residues: int = 30,
) -> tuple[struc.AtomArray | None, str | None]:
    """Parse and normalize a raw SPINDR protein ``.pdb`` into a canonical chain ``A``."""
    res_buckets: dict[
        tuple[str, int, str],
        list[tuple[str, str, float, float, float, float, float]],
    ] = {}
    res_order: list[tuple[str, int, str]] = []
    res_canon: dict[tuple[str, int, str], str] = {}
    chains_seen: set[str] = set()

    text = pdb_path.read_text(errors="replace")
    for line in text.splitlines():
        if line.startswith("ENDMDL"):
            break
        rec = line[:6].strip()
        if rec not in {"ATOM", "HETATM"}:
            continue
        altloc = line[16:17].strip()
        if altloc not in {"", "A", "1"}:
            continue
        raw_res = line[17:20].strip()
        if raw_res in NUCLEIC_RES_NAMES:
            return None, "contains_nucleic_acid"
        if raw_res in IGNORED_RES_NAMES:
            continue
        canon = MODIFIED_AA_MAP.get(raw_res, raw_res)
        if canon not in STANDARD_AA_SET:
            continue

        atom_name = line[12:16].strip()
        elem = line[76:78].strip() if len(line) >= 78 else ""
        if raw_res == "MSE" and atom_name == "SE":
            atom_name = "SD"
            elem = "S"
        if not elem:
            elem = "".join(ch for ch in atom_name if ch.isalpha())[:1].upper()
        if _is_hydrogen(atom_name, elem) or atom_name == "OXT":
            continue

        chain_id = line[21:22].strip() or "A"
        try:
            res_seq = int(line[22:26].strip())
            x = float(line[30:38])
            y = float(line[38:46])
            z = float(line[46:54])
        except ValueError:
            return None, "invalid_pdb_coordinates"
        if not np.isfinite([x, y, z]).all():
            return None, "nonfinite_pdb_coordinates"

        occ_str = line[54:60].strip() if len(line) >= 60 else ""
        bfac_str = line[60:66].strip() if len(line) >= 66 else ""
        occ = float(occ_str) if occ_str else 1.0
        bfac = float(bfac_str) if bfac_str else 20.0
        icode = line[26:27].strip()

        key = (chain_id, res_seq, icode)
        if key not in res_buckets:
            res_buckets[key] = []
            res_order.append(key)
            res_canon[key] = canon
            chains_seen.add(chain_id)
        seen_names = {entry[0] for entry in res_buckets[key]}
        if atom_name not in seen_names:
            res_buckets[key].append((atom_name, elem, x, y, z, occ, bfac))

    valid_keys = [
        key
        for key in res_order
        if {"N", "CA", "C", "O"}.issubset({entry[0] for entry in res_buckets[key]})
    ]
    valid_chains = {key[0] for key in valid_keys}
    if len(valid_chains) != 1:
        return None, "multi_or_empty_protein_chain"
    if len(valid_keys) < min_residues:
        return None, "too_few_protein_residues"

    atoms_data: list[tuple[int, str, str, str, float, float, float, float, float]] = []
    for new_res_id, key in enumerate(valid_keys, start=1):
        rname = res_canon[key]
        for aname, elem, x, y, z, occ, bfac in res_buckets[key]:
            atoms_data.append((new_res_id, rname, aname, elem, x, y, z, occ, bfac))

    n_atoms = len(atoms_data)
    arr = struc.AtomArray(n_atoms)
    arr.coord = np.array(
        [[item[4], item[5], item[6]] for item in atoms_data], dtype=np.float32
    )
    arr.chain_id = np.full(n_atoms, "A", dtype="U4")
    arr.res_id = np.array([item[0] for item in atoms_data], dtype=int)
    arr.ins_code = np.full(n_atoms, "", dtype="U1")
    arr.res_name = np.array([item[1] for item in atoms_data], dtype="U5")
    arr.hetero = np.zeros(n_atoms, dtype=bool)
    arr.atom_name = np.array([item[2] for item in atoms_data], dtype="U6")
    arr.element = np.array([item[3] for item in atoms_data], dtype="U2")
    arr.set_annotation("charge", np.zeros(n_atoms, dtype=int))
    arr.set_annotation(
        "occupancy", np.array([item[7] for item in atoms_data], dtype=np.float32)
    )
    arr.set_annotation(
        "b_factor", np.array([item[8] for item in atoms_data], dtype=np.float32)
    )
    arr.bonds = struc.connect_via_residue_names(arr)
    return arr, None


def parse_clean_ligand_sdf(
    sdf_path: Path,
    *,
    ligand_res_name: str = DEFAULT_LIGAND_RES_NAME,
) -> tuple[struc.AtomArray | None, Chem.Mol | None, str | None, str | None]:
    """Parse and sanitize a raw SPINDR ligand ``.sdf`` into heavy-atom ``AtomArray`` + ``Mol``."""
    try:
        suppl = Chem.SDMolSupplier(str(sdf_path), removeHs=False, sanitize=True)
        mol = next((m for m in suppl if m is not None), None)
    except Exception:
        mol = None
    if mol is None:
        return None, None, None, "invalid_sdf"

    try:
        mol_heavy = Chem.RemoveAllHs(mol, sanitize=True)
    except Exception:
        return None, None, None, "remove_hs_failed"

    if mol_heavy is None or mol_heavy.GetNumAtoms() < 1:
        return None, None, None, "empty_heavy_ligand"
    if len(Chem.GetMolFrags(mol_heavy)) != 1:
        return None, None, None, "disconnected_ligand_fragments"
    if mol_heavy.GetNumConformers() < 1:
        return None, None, None, "missing_conformer"

    coords = np.asarray(mol_heavy.GetConformer().GetPositions(), dtype=np.float32)
    if coords.shape != (mol_heavy.GetNumAtoms(), 3) or not np.isfinite(coords).all():
        return None, None, None, "nonfinite_ligand_coordinates"

    try:
        smiles = Chem.MolToSmiles(mol_heavy, isomericSmiles=True, canonical=True)
    except Exception:
        smiles = ""
    if not smiles:
        return None, None, None, "empty_smiles"

    n_atoms = mol_heavy.GetNumAtoms()
    arr = struc.AtomArray(n_atoms)
    arr.coord = coords
    arr.chain_id = np.full(n_atoms, "L", dtype="U4")
    arr.res_id = np.ones(n_atoms, dtype=int)
    arr.ins_code = np.full(n_atoms, "", dtype="U1")
    arr.res_name = np.full(n_atoms, ligand_res_name, dtype="U5")
    arr.hetero = np.ones(n_atoms, dtype=bool)

    elements = np.array([atom.GetSymbol() for atom in mol_heavy.GetAtoms()], dtype="U2")
    charges = np.array(
        [int(atom.GetFormalCharge()) for atom in mol_heavy.GetAtoms()], dtype=int
    )
    arr.element = elements
    arr.set_annotation("charge", charges)
    arr.set_annotation("occupancy", np.ones(n_atoms, dtype=np.float32))
    arr.set_annotation("b_factor", np.full(n_atoms, 20.0, dtype=np.float32))

    elem_counts: dict[str, int] = {}
    atom_names: list[str] = []
    for elem in elements:
        idx = elem_counts.get(str(elem), 0) + 1
        elem_counts[str(elem)] = idx
        atom_names.append(f"{elem}{idx}")
    arr.atom_name = np.array(atom_names, dtype="U6")

    bond_edges: list[tuple[int, int, int]] = []
    for bond in mol_heavy.GetBonds():
        i = int(bond.GetBeginAtomIdx())
        j = int(bond.GetEndAtomIdx())
        btype = int(RDKIT_BOND_TO_BIOTITE.get(bond.GetBondType(), struc.BondType.ANY))
        bond_edges.append((i, j, btype))
    arr.bonds = struc.BondList(
        n_atoms,
        np.array(bond_edges, dtype=int) if bond_edges else np.zeros((0, 3), dtype=int),
    )
    return arr, mol_heavy, smiles, None


def write_canonical_protein_pdb(atom_array: struc.AtomArray, pdb_path: Path) -> None:
    """Write a canonical single-model protein PDB file for ``TMalign``."""
    pdb_path.parent.mkdir(parents=True, exist_ok=True)
    lines: list[str] = []
    for serial, idx in enumerate(range(len(atom_array)), start=1):
        aname = str(atom_array.atom_name[idx]).strip()
        aname_fmt = f" {aname:<3s}" if len(aname) < 4 else f"{aname[:4]:4s}"
        rname = str(atom_array.res_name[idx]).strip()[:3]
        chain = str(atom_array.chain_id[idx]).strip()[:1] or "A"
        res_id = int(atom_array.res_id[idx])
        x, y, z = (float(c) for c in atom_array.coord[idx])
        elem = str(atom_array.element[idx]).strip()[:2]
        lines.append(
            f"ATOM  {serial:5d} {aname_fmt} {rname:>3s} {chain:1s}{res_id:4d}    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {elem:>2s}"
        )
    lines.append("TER")
    lines.append("END")
    pdb_path.write_text("\n".join(lines) + "\n")


def _process_entry(
    task: tuple[str, str, str, int, int, float, str, bool, bool],
) -> tuple[str, ComplexRecord | None, str | None]:
    (
        split,
        pdb_str,
        out_dir_str,
        max_tokens,
        min_protein_residues,
        max_pocket_contact_dist,
        ligand_res_name,
        write_ligand_artifacts,
        write_tmalign_pdb,
    ) = task
    pdb_path = Path(pdb_str)
    sys_id = pdb_path.stem
    sdf_path = pdb_path.with_suffix(".sdf")
    if not sdf_path.is_file():
        return sys_id, None, "missing_sdf"

    prot_arr, prot_err = parse_clean_protein_pdb(
        pdb_path, min_residues=min_protein_residues
    )
    if prot_arr is None:
        return sys_id, None, prot_err or "protein_parse_error"

    lig_arr, mol_heavy, smiles, lig_err = parse_clean_ligand_sdf(
        sdf_path, ligand_res_name=ligand_res_name
    )
    if lig_arr is None or mol_heavy is None or smiles is None:
        return sys_id, None, lig_err or "ligand_parse_error"

    n_prot_res = int(len(np.unique(prot_arr.res_id)))
    n_lig_atoms = int(len(lig_arr))
    num_tokens = n_prot_res + n_lig_atoms
    if num_tokens > max_tokens:
        return sys_id, None, "exceeds_max_tokens"

    diff = prot_arr.coord[:, None, :] - lig_arr.coord[None, :, :]
    min_dist = float(np.sqrt(np.min(np.sum(diff * diff, axis=-1))))
    if not np.isfinite(min_dist) or min_dist >= max_pocket_contact_dist:
        return sys_id, None, "no_pocket_contact"

    out_dir = Path(out_dir_str)
    complex_arr = struc.concatenate([prot_arr, lig_arr])
    complex_cif_stem = out_dir / "cifs" / split / sys_id
    complex_cif_stem.parent.mkdir(parents=True, exist_ok=True)
    to_cif_file(
        complex_arr,
        complex_cif_stem,
        file_type="cif",
        include_entity_poly=False,
    )

    if write_ligand_artifacts:
        lig_cif_stem = out_dir / "ligand_cifs" / split / sys_id
        lig_cif_stem.parent.mkdir(parents=True, exist_ok=True)
        to_cif_file(
            lig_arr,
            lig_cif_stem,
            file_type="cif",
            include_entity_poly=False,
        )
        lig_sdf_out = out_dir / "ligands" / split / f"{sys_id}.sdf"
        lig_sdf_out.parent.mkdir(parents=True, exist_ok=True)
        mol_copy = Chem.Mol(mol_heavy)
        mol_copy.SetProp("_Name", sys_id)
        mol_copy.SetProp("SMILES", smiles)
        writer = Chem.SDWriter(str(lig_sdf_out))
        writer.write(mol_copy)
        writer.close()

    if write_tmalign_pdb:
        tm_pdb = out_dir / "tmalign_train_targets" / f"{sys_id}.pdb"
        write_canonical_protein_pdb(prot_arr, tm_pdb)

    pdb_id = sys_id.split("__")[0].lower()
    record = ComplexRecord(
        example_id=sys_id,
        pdb_id=pdb_id,
        smiles=smiles,
        protein_length=n_prot_res,
        ligand_num_atoms=n_lig_atoms,
        num_tokens=num_tokens,
        min_prot_lig_dist=round(min_dist, 4),
        split=split,
        path=f"{split}/{sys_id}.cif",
    )
    return sys_id, record, None


def build_design_inputs(
    records: list[ComplexRecord],
    *,
    split: str,
    num_samples: int,
    input_path_prefix: str,
    ligand_res_name: str,
) -> tuple[dict[str, dict[str, Any]], list[dict[str, Any]]]:
    """Create deterministic round-robin motif-scaffolding design specs across targets."""
    if not records:
        raise ValueError(f"Cannot build design inputs for empty split {split!r}")
    ordered = sorted(records, key=lambda r: r.example_id)
    specs: dict[str, dict[str, Any]] = {}
    manifest: list[dict[str, Any]] = []
    width = max(4, len(str(max(0, num_samples - 1))))
    prefix = input_path_prefix.rstrip("/")

    for idx in range(num_samples):
        rec = ordered[idx % len(ordered)]
        replicate_idx = idx // len(ordered)
        sample_key = f"spindr_{split}_{idx:0{width}d}"
        contig = f"{rec.protein_length}-{rec.protein_length}"
        ligand_cif_rel = f"{prefix}/ligand_cifs/{split}/{rec.example_id}.cif"
        specs[sample_key] = {
            "input": ligand_cif_rel,
            "contig": contig,
            "ligand": ligand_res_name,
        }
        manifest.append(
            {
                "sample_key": sample_key,
                "replicate_index": replicate_idx,
                "target_example_id": rec.example_id,
                "pdb_id": rec.pdb_id,
                "smiles": rec.smiles,
                "protein_length": rec.protein_length,
                "ligand_num_atoms": rec.ligand_num_atoms,
                "num_tokens": rec.num_tokens,
                "contig": contig,
                "ligand_res_name": ligand_res_name,
                "ligand_cif": f"ligand_cifs/{split}/{rec.example_id}.cif",
                "ligand_sdf": f"ligands/{split}/{rec.example_id}.sdf",
                "native_complex_cif": f"cifs/{split}/{rec.example_id}.cif",
            }
        )
    return specs, manifest


def write_split_csv(records: list[ComplexRecord], csv_path: Path) -> None:
    """Write ``StructuralDatasetWrapper`` metadata CSV for one split."""
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = [
        "example_id",
        "pdb_id",
        "smiles",
        "protein_length",
        "ligand_num_atoms",
        "num_tokens",
        "min_prot_lig_dist",
        "split",
        "path",
    ]
    with csv_path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for rec in sorted(records, key=lambda r: r.example_id):
            writer.writerow(asdict(rec))


def _summarize_split(
    records: list[ComplexRecord],
    *,
    raw_total: int,
    reject_counts: dict[str, int],
) -> dict[str, Any]:
    tokens = np.array([r.num_tokens for r in records], dtype=int)
    prot_lens = np.array([r.protein_length for r in records], dtype=int)
    lig_lens = np.array([r.ligand_num_atoms for r in records], dtype=int)
    return {
        "raw_complexes": raw_total,
        "retained_complexes": len(records),
        "retained_fraction": round(len(records) / raw_total, 6) if raw_total else 0.0,
        "unique_pdb_ids": len({r.pdb_id for r in records}),
        "unique_smiles": len({r.smiles for r in records}),
        "reject_counts": dict(sorted(reject_counts.items())),
        "num_tokens": {
            "min": int(tokens.min()) if len(tokens) else 0,
            "median": float(np.median(tokens)) if len(tokens) else 0.0,
            "mean": round(float(tokens.mean()), 2) if len(tokens) else 0.0,
            "p90": float(np.percentile(tokens, 90)) if len(tokens) else 0.0,
            "max": int(tokens.max()) if len(tokens) else 0,
        },
        "protein_length": {
            "min": int(prot_lens.min()) if len(prot_lens) else 0,
            "median": float(np.median(prot_lens)) if len(prot_lens) else 0.0,
            "mean": round(float(prot_lens.mean()), 2) if len(prot_lens) else 0.0,
            "max": int(prot_lens.max()) if len(prot_lens) else 0,
        },
        "ligand_num_atoms": {
            "min": int(lig_lens.min()) if len(lig_lens) else 0,
            "median": float(np.median(lig_lens)) if len(lig_lens) else 0.0,
            "mean": round(float(lig_lens.mean()), 2) if len(lig_lens) else 0.0,
            "max": int(lig_lens.max()) if len(lig_lens) else 0,
        },
    }


def prepare_spindr_dataset(
    *,
    raw_dir: Path,
    out_dir: Path,
    max_tokens: int = 384,
    min_protein_residues: int = 30,
    max_pocket_contact_dist: float = 8.0,
    ligand_res_name: str = DEFAULT_LIGAND_RES_NAME,
    val_sweep_samples: int = 96,
    test_eval_samples: int = 1000,
    input_path_prefix: str = "data/spindr",
    ligand_artifact_splits: tuple[str, ...] = ("val", "test"),
    splits: tuple[str, ...] = ("train", "val", "test"),
    workers: int = 16,
) -> dict[str, Any]:
    """Process all requested SPINDR splits and write training + evaluation artifacts."""
    out_dir.mkdir(parents=True, exist_ok=True)
    split_records: dict[str, list[ComplexRecord]] = {}
    split_summaries: dict[str, Any] = {}

    for split in splits:
        split_dir = raw_dir / split
        if not split_dir.is_dir():
            raise FileNotFoundError(f"Missing raw SPINDR split directory: {split_dir}")
        pdb_paths = sorted(split_dir.glob("*.pdb"))
        if not pdb_paths:
            raise ValueError(f"No .pdb files found in {split_dir}")

        write_lig_artifacts = split in ligand_artifact_splits
        write_tmalign = split == "train"
        tasks = [
            (
                split,
                str(pdb_path),
                str(out_dir),
                max_tokens,
                min_protein_residues,
                max_pocket_contact_dist,
                ligand_res_name,
                write_lig_artifacts,
                write_tmalign,
            )
            for pdb_path in pdb_paths
        ]

        records: list[ComplexRecord] = []
        reject_counts: dict[str, int] = {}
        print(
            f"[prepare_spindr] Processing split={split!r}: {len(tasks)} raw PDBs (workers={workers})...",
            flush=True,
        )
        if workers <= 1 or len(tasks) < 8:
            results = list(map(_process_entry, tasks))
        else:
            ctx = mp.get_context("spawn")
            results = []
            with ProcessPoolExecutor(max_workers=workers, mp_context=ctx) as pool:
                for idx, item in enumerate(
                    pool.map(_process_entry, tasks, chunksize=128), start=1
                ):
                    results.append(item)
                    if idx % 5000 == 0 or idx == len(tasks):
                        print(
                            f"[prepare_spindr]   split={split!r}: {idx}/{len(tasks)} processed",
                            flush=True,
                        )

        for _, rec, err in results:
            if rec is not None:
                records.append(rec)
            else:
                reason = err or "unknown"
                reject_counts[reason] = reject_counts.get(reason, 0) + 1

        records.sort(key=lambda r: r.example_id)
        write_split_csv(records, out_dir / f"{split}.csv")
        split_records[split] = records
        split_summaries[split] = _summarize_split(
            records, raw_total=len(pdb_paths), reject_counts=reject_counts
        )

    if "train" in split_records:
        target_list_path = out_dir / "tmalign_train_target_list.txt"
        target_lines = [f"{r.example_id}.pdb" for r in split_records["train"]]
        target_list_path.write_text("\n".join(target_lines) + "\n")

    inputs_dir = out_dir / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    if "val" in split_records and val_sweep_samples > 0:
        val_specs, val_manifest = build_design_inputs(
            split_records["val"],
            split="val",
            num_samples=val_sweep_samples,
            input_path_prefix=input_path_prefix,
            ligand_res_name=ligand_res_name,
        )
        (inputs_dir / f"val_sweep_{val_sweep_samples}.json").write_text(
            json.dumps(val_specs, indent=2) + "\n"
        )
        (inputs_dir / f"val_sweep_{val_sweep_samples}_manifest.json").write_text(
            json.dumps(val_manifest, indent=2) + "\n"
        )

    if "test" in split_records and test_eval_samples > 0:
        test_specs, test_manifest = build_design_inputs(
            split_records["test"],
            split="test",
            num_samples=test_eval_samples,
            input_path_prefix=input_path_prefix,
            ligand_res_name=ligand_res_name,
        )
        (inputs_dir / f"test_eval_{test_eval_samples}.json").write_text(
            json.dumps(test_specs, indent=2) + "\n"
        )
        (inputs_dir / f"test_eval_{test_eval_samples}_manifest.json").write_text(
            json.dumps(test_manifest, indent=2) + "\n"
        )

    pdb_sets = {s: {r.pdb_id for r in recs} for s, recs in split_records.items()}
    cross_overlap: dict[str, int] = {}
    split_names = list(pdb_sets.keys())
    for i, s1 in enumerate(split_names):
        for s2 in split_names[i + 1 :]:
            overlap = len(pdb_sets[s1] & pdb_sets[s2])
            cross_overlap[f"{s1}_vs_{s2}_pdb_overlap"] = overlap
            if overlap != 0:
                raise ValueError(
                    f"Detected non-zero cross-split PDB ID overlap ({overlap}) "
                    f"between {s1} and {s2}!"
                )

    summary = {
        "dataset": "SPINDR (FLOWR.ROOT)",
        "source_doi": "10.5281/zenodo.16375073",
        "source_url": "https://zenodo.org/records/16375073",
        "license": "CC BY 4.0",
        "max_tokens": max_tokens,
        "min_protein_residues": min_protein_residues,
        "max_pocket_contact_dist": max_pocket_contact_dist,
        "ligand_res_name": ligand_res_name,
        "val_sweep_samples": val_sweep_samples,
        "test_eval_samples": test_eval_samples,
        "cross_split_pdb_overlap": cross_overlap,
        "splits": split_summaries,
    }
    (out_dir / "dataset_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    return summary


def _default_raw_dir() -> Path:
    env_raw = os.environ.get("SPINDR_RAW_DIR")
    if env_raw and Path(env_raw).is_dir():
        return Path(env_raw)
    scratch = os.environ.get("SCRATCH") or os.environ.get("PSCRATCH")
    if scratch:
        return Path(scratch) / "Data" / "spindr" / "raw" / "extracted"
    return Path("data/spindr/raw/extracted")


def _default_out_dir() -> Path:
    env_dir = os.environ.get("SPINDR_DATA_DIR")
    if env_dir:
        return Path(env_dir)
    scratch = os.environ.get("SCRATCH") or os.environ.get("PSCRATCH")
    if scratch:
        return Path(scratch) / "Data" / "spindr" / "processed_le384"
    return Path("data/spindr")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw-dir",
        type=Path,
        default=_default_raw_dir(),
        help="Directory containing extracted raw SPINDR train/val/test folders.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        default=_default_out_dir(),
        help="Output directory for processed CIFs, CSVs, and inference JSONs.",
    )
    parser.add_argument("--max-tokens", type=int, default=384)
    parser.add_argument("--min-protein-residues", type=int, default=30)
    parser.add_argument("--max-pocket-contact-dist", type=float, default=8.0)
    parser.add_argument("--ligand-res-name", type=str, default=DEFAULT_LIGAND_RES_NAME)
    parser.add_argument("--val-sweep-samples", type=int, default=96)
    parser.add_argument("--test-eval-samples", type=int, default=1000)
    parser.add_argument("--input-path-prefix", type=str, default="data/spindr")
    parser.add_argument(
        "--splits",
        nargs="+",
        default=["train", "val", "test"],
        choices=["train", "val", "test"],
    )
    parser.add_argument(
        "--ligand-artifact-splits",
        nargs="+",
        default=["val", "test"],
        choices=["train", "val", "test"],
    )
    parser.add_argument("--workers", type=int, default=32)
    args = parser.parse_args()

    summary = prepare_spindr_dataset(
        raw_dir=args.raw_dir,
        out_dir=args.out_dir,
        max_tokens=args.max_tokens,
        min_protein_residues=args.min_protein_residues,
        max_pocket_contact_dist=args.max_pocket_contact_dist,
        ligand_res_name=args.ligand_res_name,
        val_sweep_samples=args.val_sweep_samples,
        test_eval_samples=args.test_eval_samples,
        input_path_prefix=args.input_path_prefix,
        ligand_artifact_splits=tuple(args.ligand_artifact_splits),
        splits=tuple(args.splits),
        workers=args.workers,
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
