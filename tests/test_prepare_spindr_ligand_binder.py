"""Unit tests for SPINDR <=384 ligand-conditioned protein dataset preparation and pipelines."""

from __future__ import annotations

import csv
import importlib.util
import json
import os
from pathlib import Path

import numpy as np
import pytest
from atomworks.io.parser import parse
from hydra import compose, initialize_config_dir
from hydra.utils import instantiate
from rdkit import Chem
from rdkit.Chem import AllChem

os.environ.setdefault("PYTHON_DOTENV_DISABLED", "1")


def _load_prepare_module():
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "prepare_spindr_ligand_binder.py"
    spec = importlib.util.spec_from_file_location(
        "prepare_spindr_ligand_binder", script_path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    import sys

    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


def _write_synthetic_protein_pdb(
    path: Path,
    *,
    num_residues: int = 36,
    include_caps_and_mse: bool = True,
) -> None:
    lines: list[str] = []
    serial = 1
    if include_caps_and_mse:
        lines.append(
            f"HETATM{serial:5d}  C   ACE A   0      -2.000   0.000   0.000  1.00 20.00           C"
        )
        serial += 1
    for res_idx in range(1, num_residues + 1):
        res_name = "MSE" if (include_caps_and_mse and res_idx == 2) else "ALA"
        base_x = 3.8 * (res_idx - 1)
        backbone = [
            ("N", "N", base_x + 0.0, 0.0, 0.0),
            ("CA", "C", base_x + 1.45, 0.0, 0.0),
            ("C", "C", base_x + 2.45, 1.15, 0.0),
            ("O", "O", base_x + 2.20, 2.35, 0.0),
            ("CB", "C", base_x + 1.45, -1.25, 0.85),
        ]
        if res_name == "MSE":
            backbone.append(("SE", "SE", base_x + 1.45, -2.60, 1.50))
        for atom_name, elem, x, y, z in backbone:
            rec = "HETATM" if res_name == "MSE" else "ATOM  "
            lines.append(
                f"{rec}{serial:5d}  {atom_name:<3s} {res_name:>3s} A{res_idx:4d}    "
                f"{x:8.3f}{y:8.3f}{z:8.3f}  1.00 20.00          {elem:>2s}"
            )
            serial += 1
        # Add an explicit hydrogen and OXT to ensure they are stripped cleanly.
        lines.append(
            f"ATOM  {serial:5d}  H   {res_name:>3s} A{res_idx:4d}    "
            f"{base_x:8.3f}  -0.950   0.000  1.00 20.00           H"
        )
        serial += 1
    lines.append(
        f"ATOM  {serial:5d}  OXT ALA A{num_residues:4d}    "
        f"{3.8 * num_residues:8.3f}   1.500   0.000  1.00 20.00           O"
    )
    serial += 1
    lines.append(
        f"HETATM{serial:5d}  O   HOH A 999      10.000  10.000  10.000  1.00 20.00           O"
    )
    lines.append("END")
    path.write_text("\n".join(lines) + "\n")


def _write_synthetic_ligand_sdf(
    path: Path,
    *,
    smiles: str = "c1ccccc1C(=O)[O-]",
    offset: tuple[float, float, float] = (4.0, 3.2, 1.5),
) -> int:
    mol = Chem.AddHs(Chem.MolFromSmiles(smiles))
    params = AllChem.ETKDGv3()
    params.randomSeed = 17
    assert AllChem.EmbedMolecule(mol, params) == 0
    conf = mol.GetConformer()
    coords = np.asarray(conf.GetPositions(), dtype=np.float64)
    coords = coords - coords.mean(axis=0, keepdims=True) + np.asarray(offset)
    for idx in range(mol.GetNumAtoms()):
        conf.SetAtomPosition(idx, coords[idx].tolist())
    writer = Chem.SDWriter(str(path))
    writer.write(mol)
    writer.close()
    return Chem.RemoveAllHs(mol, sanitize=True).GetNumAtoms()


def test_prepare_spindr_filters_and_preserves_ligand_chemistry(tmp_path: Path) -> None:
    mod = _load_prepare_module()
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"

    for split, pdb_prefix in [("train", "1aaa"), ("val", "2bbb"), ("test", "3ccc")]:
        sdir = raw_dir / split
        sdir.mkdir(parents=True, exist_ok=True)
        # Valid complex <= 384 tokens (36 + 9 = 45 tokens)
        good_stem = f"{pdb_prefix}__1__1.A__1.B"
        _write_synthetic_protein_pdb(sdir / f"{good_stem}.pdb", num_residues=36)
        n_heavy = _write_synthetic_ligand_sdf(sdir / f"{good_stem}.sdf")
        assert n_heavy == 9

        # Too-long complex > 384 tokens (380 + 9 = 389 tokens) -> must be filtered out
        long_stem = f"{pdb_prefix[0]}zzz__1__1.A__1.B"
        _write_synthetic_protein_pdb(sdir / f"{long_stem}.pdb", num_residues=380)
        _write_synthetic_ligand_sdf(sdir / f"{long_stem}.sdf")

    summary = mod.prepare_spindr_dataset(
        raw_dir=raw_dir,
        out_dir=out_dir,
        max_tokens=384,
        val_sweep_samples=4,
        test_eval_samples=6,
        input_path_prefix=str(out_dir),
        workers=1,
    )

    for split in ("train", "val", "test"):
        assert summary["splits"][split]["raw_complexes"] == 2
        assert summary["splits"][split]["retained_complexes"] == 1
        assert summary["splits"][split]["reject_counts"] == {"exceeds_max_tokens": 1}
        with (out_dir / f"{split}.csv").open(newline="") as handle:
            rows = list(csv.DictReader(handle))
        assert len(rows) == 1
        assert int(rows[0]["protein_length"]) == 36
        assert int(rows[0]["ligand_num_atoms"]) == 9
        assert int(rows[0]["num_tokens"]) == 45

    # Verify portable relative basenames in tmalign_train_target_list.txt (no user paths)
    target_list_lines = (
        (out_dir / "tmalign_train_target_list.txt").read_text().splitlines()
    )
    assert target_list_lines == ["1aaa__1__1.A__1.B.pdb"]
    assert all("/" not in line for line in target_list_lines)
    assert (out_dir / "tmalign_train_targets" / "1aaa__1__1.A__1.B.pdb").is_file()

    # Verify MSE -> MET normalization and exact RDKit bonds + formal charge (-1) roundtrip
    complex_cif = out_dir / "cifs" / "val" / "2bbb__1__1.A__1.B.cif"
    parsed = parse(complex_cif, add_missing_atoms=True, ccd_mirror_path=None)
    aa = parsed["assemblies"]["1"][0]
    lig = aa[~aa.is_polymer]
    prot = aa[aa.is_polymer]
    assert "MSE" not in set(prot.res_name.tolist())
    assert "MET" in set(prot.res_name.tolist())
    assert len(lig) == 9
    assert set(lig.res_name.tolist()) == {"LA0"}
    assert len(lig.bonds.as_array()) == 9
    assert int(lig.charge.sum()) == -1

    # Verify leak-free ligand-only inference CIF + JSON manifests
    val_specs = json.loads((out_dir / "inputs" / "val_sweep_4.json").read_text())
    assert len(val_specs) == 4
    first_spec = val_specs["spindr_val_0000"]
    assert first_spec["contig"] == "36-36"
    assert first_spec["ligand"] == "LA0"
    lig_only_parsed = parse(
        Path(first_spec["input"]), add_missing_atoms=True, ccd_mirror_path=None
    )
    lig_only_aa = lig_only_parsed["assemblies"]["1"][0]
    assert int(lig_only_aa.is_polymer.sum()) == 0
    assert len(lig_only_aa) == 9


def test_spindr_hydra_configs_and_conditioning_pipeline(tmp_path: Path) -> None:
    from rfd3.inference.input_parsing import DesignInputSpecification

    from nucleus.inference_input_parsing import install_molecule_contig_support

    install_molecule_contig_support()
    mod = _load_prepare_module()
    raw_dir = tmp_path / "raw"
    out_dir = tmp_path / "processed"
    (raw_dir / "val").mkdir(parents=True)
    stem = "2bbb__1__1.A__1.B"
    _write_synthetic_protein_pdb(raw_dir / "val" / f"{stem}.pdb", num_residues=34)
    _write_synthetic_ligand_sdf(raw_dir / "val" / f"{stem}.sdf")
    mod.prepare_spindr_dataset(
        raw_dir=raw_dir,
        out_dir=out_dir,
        splits=("val",),
        val_sweep_samples=2,
        test_eval_samples=0,
        input_path_prefix=str(out_dir),
        workers=1,
    )

    repo_root = Path(__file__).resolve().parents[1]
    for pkg, expected_net in [
        ("zatom2", "zatom2.model.Zatom2"),
    ]:
        cfg_dir = repo_root / "models" / pkg / "configs"
        model_override = "model=zatom2_base"
        with initialize_config_dir(version_base=None, config_dir=str(cfg_dir)):
            cfg = compose(
                config_name="train",
                overrides=[
                    "experiment=paper-appendix-spindr-ligand-binder",
                    model_override,
                ],
            )
        assert cfg.model.net._target_ == expected_net
        assert cfg.datasets.crop_size == 384
        assert cfg.datasets.max_atoms_in_crop == 5376
        assert cfg.datasets.global_transform_args.center_option == "motif"
        assert (
            cfg.datasets.global_transform_args.train_conditions.ligand_conditioned_protein.frequency
            == pytest.approx(1.0)
        )

        # Verify GenericDFParser preserves dotted SPINDR system IDs (e.g. 2bbb__1__1.A__1.B.cif)
        import pandas as pd

        val_df = pd.read_csv(out_dir / "val.csv")
        row_parser = instantiate(
            cfg.datasets.train.spindr.dataset.dataset_parser,
            base_path=str(out_dir / "cifs"),
        )
        parsed_meta = row_parser.parse(val_df.iloc[0])
        assert parsed_meta["path"] == out_dir / "cifs" / "val" / f"{stem}.cif"
        assert parsed_meta["path"].is_file()

        # Verify training pipeline fixes all 9 ligand tokens and diffuses all 34 protein tokens
        train_pipe = instantiate(cfg.datasets.train.spindr.dataset.transform)
        parsed = parse(
            out_dir / "cifs" / "val" / f"{stem}.cif",
            add_missing_atoms=True,
            ccd_mirror_path=None,
        )
        out_train = train_pipe(
            {
                "example_id": stem,
                "atom_array": parsed["assemblies"]["1"][0].copy(),
                "chain_info": parsed["chain_info"],
                "ligand_info": parsed["ligand_info"],
                "metadata": parsed["metadata"],
            }
        )
        feats = out_train["feats"]
        assert out_train["sampled_condition_name"] == "ligand_conditioned_protein"
        assert tuple(feats["restype"].shape) == (43, 32)
        assert int(feats["is_protein"].sum()) == 34
        assert int(feats["is_ligand"].sum()) == 9
        assert int(feats["is_motif_token_with_fully_fixed_coord"].sum()) == 9
        assert int(feats["is_motif_atom_with_fixed_coord"].sum()) == 9
        assert int(feats["is_motif_atom_with_fixed_seq"].sum()) == 9
        assert int(feats["is_motif_atom_unindexed"].sum()) == 0

    # Verify DesignInputSpecification produces identical fixed-ligand + diffused-protein masks
    val_specs = json.loads((out_dir / "inputs" / "val_sweep_2.json").read_text())
    spec = DesignInputSpecification(**val_specs["spindr_val_0000"])
    inf_input = spec.to_pipeline_input(example_id="spindr_val_0000")
    iaa = inf_input["atom_array"]
    assert int(iaa.is_motif_atom_with_fixed_coord.sum()) == 9
    assert int(iaa.is_motif_atom_with_fixed_seq.sum()) == 9
    assert len(iaa.bonds.as_array()) == 9
