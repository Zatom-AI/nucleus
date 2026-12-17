"""Budget, sequence provenance and metric selection for the direct cofold arm."""

import importlib.util
import json
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest


def module():
    scripts = Path(__file__).resolve().parents[1] / "scripts"
    sys.path.insert(0, str(scripts))
    try:
        spec = importlib.util.spec_from_file_location(
            "spindr_direct_test", scripts / "evaluate_spindr_ligand_binder_direct.py"
        )
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    finally:
        sys.path.pop(0)


def test_sequence_uses_generated_residues_and_excludes_ligand(monkeypatch):
    import biotite.structure as struc

    mod = module()
    arr = struc.AtomArray(5)
    arr.atom_name = np.array(["N", "CA", "CA", "CA", "CA"])
    arr.res_name = np.array(["TRP", "TRP", "GLY", "ASP", "LA0"])
    arr.res_id = np.array([10, 10, 11, 12, 1])
    arr.chain_id = np.array(["X", "X", "X", "X", "L"])
    arr.hetero = np.array([False, False, False, False, True])
    monkeypatch.setattr(mod.base, "read_biotite_cif_structure", lambda _: arr)
    assert mod.direct_sequence(Path("generated.cif"), 3) == "WGD"
    with pytest.raises(ValueError, match="count/identity"):
        mod.direct_sequence(Path("generated.cif"), 4)
    arr.res_name[3] = "UNK"
    with pytest.raises(ValueError, match="Noncanonical"):
        mod.direct_sequence(Path("generated.cif"), 3)


def test_direct_record_does_not_inherit_ligandmpnn_success():
    mod = module()
    source = {
        "num_sequences": 8,
        "designable_lt_1_5A": True,
        "n_sequences_lt_1_5A": 3,
        "best_scrmsd_iptm": 0.9,
        "num_context_atoms_mpnn": 15,
        "pb_minimum_distance_to_protein": False,
    }
    ref = {"scrmsd_A": 10.0, "iptm": 0.2, "ipsae2": 0.1, "plddt": 40, "ptm": 0.3}
    result = mod.make_record(source, {"direct_sequence_sha256": "abc"}, ref)
    assert result["num_sequences"] == len(result["refolds"]) == 1
    assert not result["designable_lt_1_5A"]
    assert result["n_sequences_lt_1_5A"] == 0
    assert result["best_scrmsd_iptm"] == 0.2
    assert "num_context_atoms_mpnn" not in result
    assert result["pb_minimum_distance_to_protein"] is False
    ref["scrmsd_A"] = None
    result = mod.make_record(source, {}, ref)
    assert not result["designable_lt_2_0A"]
    assert result["best_scrmsd_iptm"] is None
    assert result["max_ipsae2"] == 0.1


def test_interface_means_selection_and_undefined_counts_are_distinct():
    mod = module()
    rows = [
        {
            "refolds": [
                {"scrmsd_A": 1.0, "iptm": 0.2, "ipsae2": None},
                {"scrmsd_A": 3.0, "iptm": 0.8, "ipsae2": 0.4},
            ]
        },
        {"refolds": [{"scrmsd_A": None, "iptm": None, "ipsae2": 0.0}]},
    ]
    result = mod.interface_summary(rows)
    assert result["n_backbones"] == 2
    assert result["n_holo_cofolds"] == 3
    assert result["iptm"]["mean_all_candidates"] == pytest.approx(0.5)
    assert result["iptm"]["mean_at_best_scrmsd"] == pytest.approx(0.2)
    assert result["iptm"]["mean_max_per_backbone"] == pytest.approx(0.8)
    assert result["iptm"]["n_undefined"] == 1
    assert result["ipsae2"]["mean_all_candidates"] == pytest.approx(0.2)
    assert result["ipsae2"]["mean_at_best_scrmsd"] is None


def test_cached_direct_requires_provenance_sequence_and_oracle_artifacts(tmp_path):
    mod = module()
    cif = tmp_path / "direct.cif"
    cif.write_text("mock structure")
    for suffix in (".pae.json.gz", ".ipsae2.json"):
        cif.with_suffix(suffix).touch()
    path = tmp_path / "record.json"
    identity = {"generated_cif_sha256": "generatedhash", "protocol": {"num_loops": 3}}
    record = {
        **identity,
        "sequence_method": "direct_generated",
        "num_sequences": 1,
        "refolds": [
            {
                "sequence": "WGD",
                "scrmsd_A": 1.0,
                "iptm": 0.1,
                "ipsae2": None,
                "ipsae2_status": "undefined",
                "refold_cif": str(cif),
                "refold_cif_sha256": mod.base.file_sha256(cif),
            }
        ],
    }
    path.write_text(json.dumps(record))
    mod.validate_cached(path, identity, "WGD")
    with pytest.raises(ValueError, match="provenance"):
        mod.validate_cached(path, {**identity, "protocol": {"num_loops": 4}}, "WGD")
    with pytest.raises(ValueError, match="Wrong direct sequence"):
        mod.validate_cached(path, identity, "AAA")
    cif.write_text("changed structure")
    with pytest.raises(ValueError, match="cofold changed"):
        mod.validate_cached(path, identity, "WGD")


def test_aggregate_writes_paired_methods_without_changing_source(tmp_path, monkeypatch):
    mod = module()
    output = tmp_path / "direct"
    source_dir = tmp_path / "ligandmpnn"
    source_dir.mkdir()
    source_summary = source_dir / "summary.json"
    source_summary.write_text(json.dumps({"headline_metrics": {"ipsae2": 0.3}}))
    original = source_summary.read_bytes()
    args = SimpleNamespace(
        eval_dir=output,
        source_eval_dir=source_dir,
        spindr_data_dir=tmp_path,
        tmalign_bin="unused",
        tmalign_workers=1,
        expected_samples=2,
        esmfold2_model="biohub/ESMFold2-Fast",
        num_loops=3,
        esmfold2_steps=50,
        seed=42,
    )
    sources = []
    for key in ("one", "two"):
        cif = tmp_path / f"{key}.cif"
        cif.write_text("mock oracle artifact")
        for suffix in (".pae.json.gz", ".ipsae2.json"):
            cif.with_suffix(suffix).touch()
        identity = {"protocol": mod.protocol(args)}
        ref = {
            "sequence": "WGD",
            "seq_index": 0,
            "scrmsd_A": 10.0,
            "plddt": 40,
            "ptm": 0.3,
            "iptm": 0.2,
            "ipsae2": 0.1,
            "ipsae2_A_to_L": 0.1,
            "ipsae2_L_to_A": 0.0,
            "ipsae2_status": "ok",
            "refold_cif": str(cif),
            "refold_cif_sha256": mod.base.file_sha256(cif),
        }
        source = {
            "sample_key": key,
            "refolds": [{**ref, "iptm": 0.6}] * 8,
            "pb_minimum_distance_to_protein": False,
            "pb_volume_overlap_with_protein": False,
            "pb_both_clash_free": False,
            "pb_passes_all_dock_checks": False,
        }
        record = mod.make_record(source, identity, ref)
        mod.base.write_json_atomic(output / "per_sample" / f"{key}.json", record)
        sources.append(({"sample_key": key}, source, identity, "WGD"))
    monkeypatch.setattr(mod, "load_sources", lambda _: sources)
    monkeypatch.setattr(mod.base, "_resolve_tmalign_binary", lambda _: "unused")
    mod.cmd_aggregate(args)
    combined = json.loads((output / "comparison_summary.json").read_text())
    assert combined["n_paired_backbones"] == 2
    assert combined["total_holo_cofolds"] == 18
    direct = combined["direct_generated"]
    assert direct["n_designable_lt_1_5A"] == 0
    assert direct["interface_metrics"]["n_holo_cofolds"] == 2
    assert "ipsae2_mean_max_of_8" not in direct["interaction_quality"]
    assert direct["headline_metrics"]["iptm"] == pytest.approx(0.2)
    lm = combined["ligandmpnn"]["interface_metrics"]
    assert lm["n_holo_cofolds"] == 16
    assert lm["iptm"]["mean_all_candidates"] == pytest.approx(0.6)
    assert source_summary.read_bytes() == original
    assert (output / "comparison_metrics.csv").is_file()
