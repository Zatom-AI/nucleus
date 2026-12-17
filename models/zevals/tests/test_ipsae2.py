"""Analytic and reference-parity checks for directional interface confidence."""

from __future__ import annotations

import gzip
import hashlib
import json
from importlib import metadata
from types import SimpleNamespace

import numpy as np
import pytest

from zevals import cli
from zevals.interfaces import compute_ipsae2, score_complex_prediction
from zevals.interfaces import ipsae2 as metric


@pytest.fixture
def model(tmp_path):
    pytest.importorskip("ipsae", reason="install zevals[ipsae2] for numerical tests")
    # Two one-residue proteins, a three-atom ligand, and a monoatomic ion.
    # B is remote; A/C/D contact. Protein and ligand frames are non-collinear.
    atoms = []
    for chain, offset in [("A", 0), ("B", 100)]:
        for name, xyz in [("N", (0, 0, 0)), ("CA", (1, 0, 0)), ("C", (1, 1, 0))]:
            atoms.append(
                ("ATOM", name, "ALA", chain, (xyz[0] + offset, *xyz[1:]), name[0])
            )
    for name, xyz in [("C1", (3, 0, 0)), ("C2", (3, 1, 0)), ("O1", (3, 0, 1))]:
        atoms.append(("HETATM", name, "LIG", "C", xyz, name[0]))
    atoms.append(("HETATM", "MG", "MG", "D", (2.5, 0, 0), "MG"))
    lines = []
    for serial, (record, name, residue, chain, (x, y, z), element) in enumerate(
        atoms, 1
    ):
        lines.append(
            f"{record:<6}{serial:5d} {name:^4} {residue:>3} {chain}   1    "
            f"{x:8.3f}{y:8.3f}{z:8.3f}{1:6.2f}{90:6.2f}          {element:>2}\n"
        )
    structure = tmp_path / "model.pdb"
    structure.write_text("".join(lines) + "END\n")
    matrix = np.full((6, 6), 25.0)
    np.fill_diagonal(matrix, 0.0)
    matrix[0, 2:5] = [1, 2, 3]
    matrix[2:5, 0] = 0.1  # Deliberately better reverse score: must not win.
    matrix[0, 5] = 1.0
    pae = tmp_path / "pae.json"

    def write_pae(**updates):
        payload = {
            "pae": matrix.tolist(),
            "token_chain_ids": ["A", "B", "C", "C", "C", "D"],
        }
        payload.update(updates)
        pae.write_text(json.dumps(payload))

    write_pae()
    return SimpleNamespace(
        structure=structure, pae=pae, matrix=matrix, write_pae=write_pae
    )


def test_ligand_analytic_direction_and_provenance(model):
    before = {p: p.read_bytes() for p in (model.structure, model.pae)}
    result = compute_ipsae2(model.structure, model.pae)
    pair = result.for_pair("C", "A")
    # Exact hand-computed mean of TM kernels with ligand d0=2, all three atoms.
    assert pair["ipsae2"] == pytest.approx((0.8 + 0.5 + 4 / 13) / 3, rel=0, abs=1e-14)
    assert pair["ipsae2_21"] > pair["ipsae2"]
    assert pair["ipsae2_source"] == "ipsae2_12"
    assert (pair["chn1"], pair["chn2"]) == ("A", "C")
    assert pair["n0_12"] == 3
    assert pair["d0_12"] == 2.0
    assert pair["iPAE12"] == 2.0
    assert result.metadata["reported_pairs"] == 3
    assert result.metadata["backend_version"] == "0.1.10"
    assert (
        result.metadata["inputs"]["pae"]["sha256"]
        == hashlib.sha256(before[model.pae]).hexdigest()
    )
    json.dumps(result.to_dict(), allow_nan=False)
    assert {p: p.read_bytes() for p in before} == before


def test_reference_parity_all_columns(model):
    from ipsae.contacts import prepare_geometry
    from ipsae.readers import load_model
    from ipsae.scores import calculate_scores

    data = load_model([str(model.structure), str(model.pae)], verbose=False)
    upstream = calculate_scores(
        data.pae, data.tokens, prepare_geometry(data.atoms), data.native, all_pairs=True
    )
    actual = compute_ipsae2(model.structure, model.pae, all_pairs=True)
    rename = {
        "ipsae": "ipsae2",
        "ipsae12": "ipsae2_12",
        "ipsae21": "ipsae2_21",
        "ipsae_source": "ipsae2_source",
    }
    import pandas as pd

    for expected in upstream.to_dict("records"):
        row = actual.for_pair(expected["chn1"], expected["chn2"])
        for key, value in expected.items():
            if pd.isna(value) or value == "NA":
                value = None
            elif key == "ipsae_source":
                value = rename[value]
            assert row[rename.get(key, key)] == value


def test_ligand_does_not_filter_large_pae(model):
    model.matrix[0, 4] = 30
    model.write_pae()
    row = compute_ipsae2(model.structure, model.pae, pae_cutoff=0.01).for_pair("A", "C")
    assert row["n0_12"] == 3
    assert row["ipsae2"] == pytest.approx((0.8 + 0.5 + 1 / 226) / 3, rel=0, abs=1e-14)


def test_explicit_transposed_convention(model):
    baseline = compute_ipsae2(model.structure, model.pae)
    model.write_pae(pae=model.matrix.T.tolist())
    reversed_axes = compute_ipsae2(model.structure, model.pae)
    corrected = compute_ipsae2(
        model.structure, model.pae, pae_orientation="scored_aligned"
    )
    assert corrected.pairs == baseline.pairs
    assert (
        reversed_axes.for_pair("A", "C")["ipsae2"]
        != baseline.for_pair("A", "C")["ipsae2"]
    )


def test_missing_undefined_and_zero_are_distinct(model):
    result = compute_ipsae2(model.structure, model.pae)
    with pytest.raises(ValueError, match="not reported"):
        result.for_pair("A", "B")
    with pytest.raises(ValueError, match="distinct"):
        result.for_pair("A", "A")
    ion = result.for_pair("A", "D")
    assert ion["ipsae2"] == pytest.approx(0.8, rel=0, abs=1e-14)
    assert ion["ipsae2_21"] is None
    distant = compute_ipsae2(model.structure, model.pae, all_pairs=True).for_pair(
        "A", "B"
    )
    assert distant["ipsae2"] == 0.0
    assert distant["status"] == "ok"
    model.write_pae(token_has_frame=[False] * 6)
    undefined = compute_ipsae2(model.structure, model.pae).for_pair("A", "C")
    assert undefined["ipsae2"] is None
    assert undefined["status"] == "undefined_alignment_frame"


def test_inclusive_protein_pae_cutoff_and_same_type_max(model):
    model.matrix[0, 1] = 10.0
    model.write_pae()
    row = compute_ipsae2(model.structure, model.pae, all_pairs=True).for_pair("A", "B")
    assert row["ipsae2"] == pytest.approx(1 / 101, rel=0, abs=1e-14)
    model.matrix[0, 1] = np.nextafter(10.0, np.inf)
    model.write_pae()
    assert (
        compute_ipsae2(model.structure, model.pae, all_pairs=True).for_pair("A", "B")[
            "ipsae2"
        ]
        == 0.0
    )


@pytest.mark.parametrize("bad", [float("nan"), float("inf"), -1.0])
def test_corrupt_pae_rejected(model, bad):
    model.matrix[0, 1] = bad
    model.write_pae()
    with pytest.raises(ValueError, match="finite, nonnegative"):
        compute_ipsae2(model.structure, model.pae)


@pytest.mark.parametrize(
    "update",
    [
        {"pae": [[0, 1]]},
        {"pae": [[0]]},
        {"token_chain_ids": ["wrong"] * 6},
        {"token_chain_ids": ["A"]},
        {"token_has_frame": [True]},
    ],
)
def test_mismatched_pae_and_metadata_rejected(model, update):
    model.write_pae(**update)
    with pytest.raises(ValueError):
        compute_ipsae2(model.structure, model.pae)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"pae_cutoff": 0},
        {"contact_cutoff": float("inf")},
        {"pae_orientation": "guess"},
        {"groups": "A+B"},
    ],
)
def test_bad_options_rejected_without_loading_backend(kwargs):
    with pytest.raises(ValueError):
        compute_ipsae2("missing.pdb", "missing.json", **kwargs)


def test_missing_dependency_message(monkeypatch):
    def missing(_name):
        raise metadata.PackageNotFoundError

    monkeypatch.setattr(metric.metadata, "version", missing)
    with pytest.raises(ImportError, match="optional Zevals extra"):
        metric._backend()


def test_version_drift_is_explicit(monkeypatch):
    monkeypatch.setattr(metric.metadata, "version", lambda _: "99.0")
    with pytest.raises(RuntimeError, match="Unsupported ipSAE2 version"):
        metric._backend()


def test_npz_gzip_and_cif_readers(model, tmp_path):
    import gemmi

    expected = compute_ipsae2(model.structure, model.pae).pairs
    npz = tmp_path / "pae.npz"
    np.savez(npz, pae=model.matrix)
    assert compute_ipsae2(model.structure, npz).pairs == expected
    compressed = tmp_path / "pae.json.gz"
    with gzip.open(compressed, "wt") as stream:
        stream.write(model.pae.read_text())
    assert compute_ipsae2(model.structure, compressed).pairs == expected
    structure = gemmi.read_structure(str(model.structure))
    structure.setup_entities()
    structure.assign_label_seq_id()
    cif = tmp_path / "model.cif"
    structure.make_mmcif_document().write_file(str(cif))
    result = compute_ipsae2(cif, npz)
    assert [p["ipsae2"] for p in result.pairs] == [p["ipsae2"] for p in expected]


def test_native_confidence_and_virtual_groups(model, tmp_path):
    confidence = tmp_path / "confidence.json"
    confidence.write_text(
        json.dumps(
            {
                "chain_pair_iptm": [
                    [0, 0.2, 0.8, 0.7],
                    [0.2, 0, 0.1, 0.01],
                    [0.8, 0.1, 0, 0.9],
                    [0.7, 0.01, 0.9, 0],
                ]
            }
        )
    )
    result = compute_ipsae2(model.structure, model.pae, confidence, groups=("A+B",))
    assert result.for_pair("A", "C")["iptm"] == 0.8
    group = result.for_pair("A+B", "C")
    assert group["ipsae2"] == max(group["ipsae2_12"], group["ipsae2_21"])
    assert group["iptm"] is None


def test_oracle_adapter_requires_matching_pae(model):
    prediction = SimpleNamespace(structure_path=model.structure, extra={})
    with pytest.raises(ValueError, match="cannot reconstruct PAE"):
        score_complex_prediction(prediction)
    prediction.extra["pae_path"] = model.pae
    assert (
        score_complex_prediction(prediction).pairs
        == compute_ipsae2(model.structure, model.pae).pairs
    )


@pytest.mark.parametrize(
    "update",
    [
        {"token_has_frame": ["False"] * 6},
        {"frame_mask": [float("nan")] * 6},
        {"frame_mask": [2] * 6},
        {"atom_to_token_idx": [0]},
        {"atom_to_token_idx": [float("nan")] * 10},
        {"atom_to_token_idx": [0.5] * 10},
    ],
)
def test_malformed_frame_and_atom_mapping_rejected(model, update):
    model.write_pae(**update)
    with pytest.raises(ValueError):
        compute_ipsae2(model.structure, model.pae)


def test_valid_explicit_atom_mapping_preserves_score(model):
    expected = compute_ipsae2(model.structure, model.pae).pairs
    model.write_pae(atom_to_token_idx=[0, 0, 0, 1, 1, 1, 2, 3, 4, 5])
    assert compute_ipsae2(model.structure, model.pae).pairs == expected


def test_cli_json_and_refuses_overwrite(model, tmp_path, capsys):
    args = ["ipsae2", str(model.structure), str(model.pae)]
    cli.main(args)
    result = json.loads(capsys.readouterr().out)
    assert result["metadata"]["reported_pairs"] == 3
    output = tmp_path / "scores.json"
    cli.main([*args, "--output", str(output), "--all-pairs"])
    assert json.loads(output.read_text())["metadata"]["reported_pairs"] == 6
    before = model.pae.read_bytes()
    with pytest.raises(SystemExit) as exc:
        cli.main([*args, "--output", str(model.pae)])
    assert exc.value.code == 2
    assert model.pae.read_bytes() == before


def test_cli_input_error_has_nonzero_status(model):
    model.write_pae(token_chain_ids=["wrong"] * 6)
    with pytest.raises(SystemExit) as exc:
        cli.main(["ipsae2", str(model.structure), str(model.pae)])
    assert exc.value.code == 2
