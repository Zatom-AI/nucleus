"""Unit tests for SPINDR ligand-conditioned protein binder evaluation helpers."""

from __future__ import annotations

import gzip
import importlib.util
import stat
import sys
from pathlib import Path

import biotite.structure as struc
import biotite.structure.io.pdbx as pdbx
import numpy as np
import pytest
from rdkit import Chem
from rdkit.Geometry import Point3D

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_eval_module():
    script_path = REPO_ROOT / "scripts" / "evaluate_spindr_ligand_binder.py"
    spec = importlib.util.spec_from_file_location(
        "evaluate_spindr_ligand_binder", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_test_ligand_sdf(path: Path) -> Chem.Mol:
    mol = Chem.MolFromSmiles("c1ccccc1C(=O)[O-]")
    assert mol is not None
    conf = Chem.Conformer(mol.GetNumAtoms())
    coords = np.array(
        [
            [1.40, 0.00, 0.00],
            [0.70, 1.21, 0.00],
            [-0.70, 1.21, 0.00],
            [-1.40, 0.00, 0.00],
            [-0.70, -1.21, 0.00],
            [0.70, -1.21, 0.00],
            [2.88, 0.00, 0.00],
            [3.52, 1.06, 0.00],
            [3.52, -1.06, 0.00],
        ],
        dtype=np.float64,
    )
    for idx, (x, y, z) in enumerate(coords):
        conf.SetAtomPosition(idx, Point3D(float(x), float(y), float(z)))
    mol.AddConformer(conf, assignId=True)
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()
    return mol


def _make_protein_atom_array(n_res: int = 8) -> struc.AtomArray:
    atoms_per_res = [("N", "N"), ("CA", "C"), ("C", "C"), ("O", "O")]
    offsets = np.array(
        [[-0.52, -1.20, 0.0], [0.0, 0.0, 0.0], [1.52, 0.0, 0.0], [2.15, 1.06, 0.0]],
        dtype=np.float64,
    )
    n_atoms = n_res * 4
    arr = struc.AtomArray(n_atoms)
    coords = []
    res_ids = []
    atom_names = []
    elements = []
    for r in range(n_res):
        base = np.array([3.8 * r, 6.0, 2.0 * np.sin(0.5 * r)], dtype=np.float64)
        for (aname, elem), off in zip(atoms_per_res, offsets):
            coords.append(base + off)
            res_ids.append(r + 10)
            atom_names.append(aname)
            elements.append(elem)
    arr.coord = np.asarray(coords, dtype=np.float32)
    arr.chain_id = np.full(n_atoms, "A", dtype="U4")
    arr.res_id = np.asarray(res_ids, dtype=int)
    arr.ins_code = np.full(n_atoms, "", dtype="U1")
    arr.res_name = np.full(n_atoms, "ALA", dtype="U5")
    arr.hetero = np.zeros(n_atoms, dtype=bool)
    arr.atom_name = np.asarray(atom_names, dtype="U6")
    arr.element = np.asarray(elements, dtype="U2")
    return arr


def test_kabsch_superpose_and_complex_extraction(tmp_path: Path) -> None:
    mod = _load_eval_module()
    sdf_path = tmp_path / "ref_lig.sdf"
    ref_mol = _write_test_ligand_sdf(sdf_path)
    prot_arr = _make_protein_atom_array(n_res=10)

    n_lig = ref_mol.GetNumAtoms()
    lig_arr = struc.AtomArray(n_lig)
    ref_coords = np.asarray(ref_mol.GetConformer().GetPositions(), dtype=np.float64)

    elem_counts: dict[str, int] = {}
    lig_names = []
    lig_elems = []
    for atom in ref_mol.GetAtoms():
        sym = atom.GetSymbol()
        elem_counts[sym] = elem_counts.get(sym, 0) + 1
        lig_names.append(f"{sym}{elem_counts[sym]}")
        lig_elems.append(sym)

    lig_arr.coord = ref_coords.astype(np.float32)
    lig_arr.chain_id = np.full(n_lig, "B", dtype="U4")
    lig_arr.res_id = np.ones(n_lig, dtype=int)
    lig_arr.ins_code = np.full(n_lig, "", dtype="U1")
    lig_arr.res_name = np.full(n_lig, "LA0", dtype="U5")
    lig_arr.hetero = np.ones(n_lig, dtype=bool)
    lig_arr.atom_name = np.asarray(lig_names, dtype="U6")
    lig_arr.element = np.asarray(lig_elems, dtype="U2")

    complex_arr = struc.concatenate([prot_arr, lig_arr])
    theta = 0.73
    rot = np.array(
        [
            [np.cos(theta), -np.sin(theta), 0.0],
            [np.sin(theta), np.cos(theta), 0.0],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )
    shift = np.array([12.5, -7.25, 4.0], dtype=np.float64)
    complex_arr.coord = (
        np.asarray(complex_arr.coord, dtype=np.float64) @ rot.T + shift
    ).astype(np.float32)

    cif_file = pdbx.CIFFile()
    pdbx.set_structure(cif_file, complex_arr)
    gen_cif_gz = tmp_path / "inputs_spindr_val_0000_0_model_0.cif.gz"
    with gzip.open(gen_cif_gz, "wt") as handle:
        cif_file.write(handle)

    out_dir = tmp_path / "extracted"
    info = mod.extract_generated_complex_artifacts(
        gen_cif_gz, sdf_path, out_dir, ligand_res_name="LA0"
    )
    assert info["n_ca_atoms"] == 10
    assert info["n_ligand_atoms"] == 9
    assert info["ligand_motif_rmsd_A"] < 1e-4

    aligned_mol = next(
        m
        for m in Chem.SDMolSupplier(info["ligand_sdf"], removeHs=True)
        if m is not None
    )
    assert aligned_mol.GetNumAtoms() == 9
    assert sum(a.GetFormalCharge() for a in aligned_mol.GetAtoms()) == -1
    expected_lig = ref_coords @ rot.T + shift
    actual_lig = np.asarray(aligned_mol.GetConformer().GetPositions(), dtype=np.float64)
    np.testing.assert_allclose(actual_lig, expected_lig, atol=1e-3)

    # Direct float64 Kabsch superposition has machine-precision (<1e-12 A) error.
    _, _, _, direct_rmsd = mod.kabsch_superpose(
        prot_arr.coord.astype(np.float64),
        (prot_arr.coord.astype(np.float64) @ rot.T + shift),
    )
    assert direct_rmsd < 1e-12

    # PDB fixed-width %8.3f formatting quantizes coordinates to 0.001 A (<= 1e-3 A RMSD).
    scrmsd_zero = mod.compute_ca_scrmsd(
        Path(info["protein_pdb"]), gen_cif_gz, chain_id="A"
    )
    assert scrmsd_zero is not None and scrmsd_zero < 1e-3

    # Verify complex.pdb columns: occupancy=1.00 and right-justified element symbol.
    complex_lines = Path(info["complex_pdb"]).read_text().splitlines()
    het_lines = [ln for ln in complex_lines if ln.startswith("HETATM")]
    assert len(het_lines) == 9
    for ln in het_lines:
        assert float(ln[54:60]) == pytest.approx(1.0)
        assert ln[76:78].strip() in {"C", "O"}


def test_pair_ipsae2_and_aggregation(tmp_path: Path) -> None:
    pytest.importorskip("zevals")
    mod = _load_eval_module()

    mock_ipsae = {
        "pairs": [
            {
                "chn1": "A",
                "chn2": "L",
                "ipsae2": 0.725,
                "ipsae2_12": 0.725,
                "ipsae2_21": 0.410,
                "ipsae2_source": "ipsae2_12",
                "status": "ok",
            }
        ]
    }
    row = mod.extract_pair_ipsae2(mock_ipsae, "L", "A")
    assert row["ipsae2"] == pytest.approx(0.725)
    assert row["status"] == "ok"

    # Build a deterministic mock TMalign executable to test diversity + novelty arithmetic.
    fake_tmalign = tmp_path / "fake_TMalign"
    fake_tmalign.write_text(
        """#!/usr/bin/env python3
import sys
from pathlib import Path

args = sys.argv[1:]
d1 = Path(args[args.index("-dir1") + 1])
l1 = Path(args[args.index("-dir1") + 2]).read_text().splitlines()
d2 = Path(args[args.index("-dir2") + 1])
l2 = Path(args[args.index("-dir2") + 2]).read_text().splitlines()
print("#PDBchain1\\tPDBchain2\\tTM1\\tTM2")
for q in l1:
    q = q.strip()
    if not q:
        continue
    assert "/" not in q, f"Query entry must be relative basename, got {q!r}"
    assert (d1 / q).is_file(), f"Missing staged query {(d1 / q)}"
    for t in l2:
        t = t.strip()
        if not t or q == t:
            continue
        assert "/" not in t, f"Target entry must be relative basename, got {t!r}"
        assert (d2 / t).is_file(), f"Missing target {(d2 / t)}"
        if "t_match" in t and q.endswith("q_00000.pdb"):
            tm1, tm2 = 0.72, 0.70
        else:
            tm1, tm2 = 0.31, 0.29
        print(f"{q}\\t{t}\\t{tm1:.4f}\\t{tm2:.4f}")
"""
    )
    fake_tmalign.chmod(fake_tmalign.stat().st_mode | stat.S_IEXEC)

    spindr_dir = tmp_path / "spindr"
    train_targets = spindr_dir / "tmalign_train_targets"
    train_targets.mkdir(parents=True)
    for tname in ("t_match.pdb", "t_other.pdb"):
        (train_targets / tname).write_text(
            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n"
        )
    (spindr_dir / "tmalign_train_target_list.txt").write_text(
        "/nonexistent/legacy_user_scratch/tmalign_train_targets/t_match.pdb\nt_other.pdb\n"
    )

    eval_dir = tmp_path / "eval"
    per_sample = eval_dir / "per_sample"
    per_sample.mkdir(parents=True)

    for idx, (min_rmsd, n_ok, clash_ok, ipsae_val) in enumerate(
        [
            (1.10, 6, True, 0.80),
            (1.35, 4, False, 0.60),
            (2.40, 0, True, 0.20),
        ]
    ):
        skey = f"spindr_val_{idx:04d}"
        p_pdb = tmp_path / f"{skey}.pdb"
        p_pdb.write_text(
            "ATOM      1  CA  ALA A   1       0.000   0.000   0.000  1.00 20.00           C\nEND\n"
        )
        mod.write_json_atomic(
            per_sample / f"{skey}.json",
            {
                "sample_key": skey,
                "target_example_id": f"sys_{idx}",
                "pdb_id": f"1ab{idx}",
                "smiles": "CCO",
                "protein_length": 60,
                "ligand_num_atoms": 3,
                "num_tokens": 63,
                "generated_cif": str(p_pdb),
                "protein_pdb": str(p_pdb),
                "complex_pdb": str(p_pdb),
                "ligand_sdf": str(p_pdb),
                "n_protein_atoms": 240,
                "n_ca_atoms": 60,
                "n_ligand_atoms": 3,
                "ligand_motif_rmsd_A": 0.01,
                "min_prot_lig_dist_A": 3.1,
                "n_heavy_clashes_lt_2A": 0 if clash_ok else 2,
                "pb_minimum_distance_to_protein": clash_ok,
                "pb_volume_overlap_with_protein": clash_ok,
                "pb_both_clash_free": clash_ok,
                "pb_pocket_contact_le_5A": True,
                "pb_passes_all_dock_checks": clash_ok,
                "pb_num_pairwise_clashes_protein": 0 if clash_ok else 2,
                "pb_smallest_distance_protein_A": 3.1 if clash_ok else 1.5,
                "pb_volume_overlap_protein": 0.01,
                "num_context_atoms_mpnn": 3,
                "num_sequences": 8,
                "min_scrmsd_A": min_rmsd,
                "designable_lt_1_5A": min_rmsd < 1.5,
                "designable_lt_2_0A": min_rmsd < 2.0,
                "n_sequences_lt_1_5A": n_ok,
                "n_sequences_lt_2_0A": n_ok,
                "per_seq_success_lt_1_5A": n_ok / 8.0,
                "per_seq_success_lt_2_0A": n_ok / 8.0,
                "best_scrmsd_plddt": 84.0,
                "best_scrmsd_ptm": 0.82,
                "best_scrmsd_iptm": 0.75,
                "ipsae2_at_best_scrmsd": ipsae_val,
                "max_ipsae2": ipsae_val,
                "mean_ipsae2": ipsae_val,
                "refolds": [
                    {"seq_index": 0, "ipsae2": ipsae_val, "scrmsd_A": min_rmsd}
                ],
            },
        )

    summary = mod.aggregate_eval_directory(
        eval_dir,
        spindr_data_dir=spindr_dir,
        tmalign_bin=str(fake_tmalign),
        tmalign_workers=2,
        tmalign_chunk_size=2,
        expected_samples=3,
    )
    hm = summary["headline_metrics"]
    assert hm["designability_pct"] == pytest.approx(100.0 * 2.0 / 3.0, rel=1e-4)
    assert hm["per_sequence_success_pct"] == pytest.approx(
        100.0 * ((6 / 8) + (4 / 8) + 0.0) / 3.0, rel=1e-4
    )
    assert hm["diversity_clusters"] == 2
    assert hm["novelty_pct"] == pytest.approx(50.0)
    assert hm["posebusters_clash_free_pct"] == pytest.approx(
        100.0 * 2.0 / 3.0, rel=1e-4
    )
    assert hm["ipsae2"] == pytest.approx((0.80 + 0.60 + 0.20) / 3.0, rel=1e-4)


def test_sample_seed_fits_signed_int32_for_rdkit() -> None:
    from rdkit.Chem import AllChem

    mod = _load_eval_module()
    params = AllChem.ETKDGv3()
    seeds = [
        mod.sample_seed(42, f"spindr_test_{i:04d}:seq_{k}", stage="spindr-esmfold2-v1")
        for i in range(64)
        for k in range(8)
    ]
    assert len(set(seeds)) == len(seeds)
    for s in seeds:
        assert 1 <= s <= 2_147_483_647
        params.randomSeed = s
        assert params.randomSeed == s


def test_readonly_spindr_dir_materializes_local_tmalign_cache(tmp_path: Path) -> None:
    import biotite.structure as struc
    from biotite.structure.io.pdbx import CIFFile, set_structure

    mod = _load_eval_module()
    ro_spindr = tmp_path / "readonly_spindr"
    cif_dir = ro_spindr / "cifs" / "train"
    cif_dir.mkdir(parents=True)

    # Write a minimal 5-residue C-alpha chain A CIF and train.csv without tmalign_train_targets.
    arr = struc.AtomArray(5)
    arr.coord = np.column_stack(
        [np.arange(5, dtype=np.float32) * 3.8, np.zeros(5), np.zeros(5)]
    )
    arr.atom_name = np.array(["CA"] * 5)
    arr.res_name = np.array(["ALA"] * 5)
    arr.res_id = np.arange(1, 6)
    arr.chain_id = np.array(["A"] * 5)
    arr.element = np.array(["C"] * 5)
    arr.hetero = np.zeros(5, dtype=bool)
    cif_file = CIFFile()
    set_structure(cif_file, arr, data_block="1ro0")
    cif_path = cif_dir / "1ro0__1__1.A__1.B.cif"
    cif_file.write(str(cif_path))

    (ro_spindr / "train.csv").write_text(
        "example_id,pdb_id,path\n1ro0__1__1.A__1.B,1ro0,train/1ro0__1__1.A__1.B.cif\n"
    )

    # Lock down ro_spindr to read-only so any write attempt into spindr_data_dir fails.
    for p in sorted(ro_spindr.rglob("*"), reverse=True):
        p.chmod(0o555 if p.is_dir() else 0o444)
    ro_spindr.chmod(0o555)

    try:
        eval_dir = tmp_path / "user_eval_out"
        eval_dir.mkdir()
        target_dir, target_list = mod._resolve_or_materialize_tmalign_targets(
            ro_spindr, eval_dir
        )
        assert (
            target_dir
            == eval_dir / "_tmalign_train_targets_cache" / "tmalign_train_targets"
        )
        assert (target_dir / "1ro0__1__1.A__1.B.pdb").is_file()
        assert target_list is not None
        assert target_list.read_text().splitlines() == ["1ro0__1__1.A__1.B.pdb"]
        assert not (ro_spindr / "tmalign_train_targets").exists()
    finally:
        ro_spindr.chmod(0o755)
        for p in ro_spindr.rglob("*"):
            p.chmod(0o755 if p.is_dir() else 0o644)


def test_cmd_aggregate_sweep_equal_weight_ranking(tmp_path: Path) -> None:
    import argparse
    import csv
    import json

    mod = _load_eval_module()
    sweep_dir = tmp_path / "val_sweep_96"
    checkpoints = {
        "step-00100000": {
            "designability_pct": 0.0,
            "per_sequence_success_pct": 0.0,
            "diversity_clusters": 0,
            "novelty_pct": 0.0,
            "posebusters_clash_free_pct": 0.0,
            "ipsae2": 0.0111,
        },
        "step-00115000": {
            "designability_pct": 3.125,
            "per_sequence_success_pct": 0.3906,
            "diversity_clusters": 3,
            "novelty_pct": 33.3333,
            "posebusters_clash_free_pct": 15.625,
            "ipsae2": 0.0282,
        },
        "step-00120000": {
            "designability_pct": 7.2917,
            "per_sequence_success_pct": 1.9531,
            "diversity_clusters": 6,
            "novelty_pct": 14.2857,
            "posebusters_clash_free_pct": 16.6667,
            "ipsae2": 0.0391,
        },
        "step-00130000": {
            "designability_pct": 3.125,
            "per_sequence_success_pct": 0.9115,
            "diversity_clusters": 3,
            "novelty_pct": 33.3333,
            "posebusters_clash_free_pct": 10.4167,
            "ipsae2": 0.0482,
        },
        "epoch-0081": {
            "designability_pct": 11.4583,
            "per_sequence_success_pct": 4.8177,
            "diversity_clusters": 3,
            "novelty_pct": 0.0,
            "posebusters_clash_free_pct": 16.6667,
            "ipsae2": 0.0910,
        },
    }
    for ckpt, hm in checkpoints.items():
        ckpt_dir = sweep_dir / ckpt
        ckpt_dir.mkdir(parents=True)
        (ckpt_dir / "summary.json").write_text(
            json.dumps({"n_samples": 96, "headline_metrics": hm})
        )

    mod.cmd_aggregate_sweep(argparse.Namespace(sweep_dir=sweep_dir))

    best = json.loads((sweep_dir / "best_checkpoint.json").read_text())
    assert best["checkpoint"] == "step-00120000"
    assert best["equal_weight_score"] == pytest.approx(0.688312, abs=1e-5)

    with (sweep_dir / "sweep_summary.csv").open(newline="") as handle:
        ranked = list(csv.DictReader(handle))
    assert [r["checkpoint"] for r in ranked] == [
        "step-00120000",
        "step-00130000",
        "step-00115000",
        "epoch-0081",
        "step-00100000",
    ]
