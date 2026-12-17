"""Analytic molecule-specific scales, directional semantics and reference parity."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from zevals import cli
from zevals.interfaces import compute_ipsae2


def make_complex(tmp_path, modified=False, hybrid=False):
    pytest.importorskip("ipsae")
    atoms = []
    for name, xyz in [("N", (0, 0, 0)), ("CA", (1, 0, 0)), ("C", (1, 1, 0))]:
        atoms.append((name, "ALA", "P", 1, xyz, name[0]))
    for chain, residue, number, x in [
        ("R", "A", 1, 2),
        ("R", "PSU" if modified else "U", 2, 3),
        ("R" if hybrid else "D", "DA", 3 if hybrid else 1, 4),
    ]:
        for name, xyz in [("C1'", (x, 0, 0)), ("C3'", (x, 1, 0)), ("C4'", (x, 0, 1))]:
            atoms.append((name, residue, chain, number, xyz, "C"))
    for name, xyz in [("C1", (3, 0, 0)), ("C2", (3, 1, 0)), ("O1", (3, 0, 1))]:
        atoms.append((name, "LIG", "L", 1, xyz, name[0]))
    atoms.append(("MG", "MG", "I", 1, (3, 3, 0), "MG"))
    lines = []
    for serial, (name, residue, chain, number, (x, y, z), element) in enumerate(
        atoms, 1
    ):
        record = "HETATM" if residue in ("PSU", "LIG", "MG") else "ATOM"
        lines.append(
            f"{record:<6}{serial:5d} {name:^4} {residue:>3} {chain}{number:4d}    {x:8.3f}{y:8.3f}{z:8.3f}{1:6.2f}{90:6.2f}          {element:>2}\n"
        )
    structure = tmp_path / "complex.pdb"
    structure.write_text("".join(lines) + "END\n")
    rna_indices = [1, 2, 3, 4] if modified else [1, 2]
    dna_index = max(rna_indices) + 1
    ligand_indices = np.arange(dna_index + 1, dna_index + 4)
    n = dna_index + 5
    matrix = np.full((n, n), 25.0)
    np.fill_diagonal(matrix, 0)
    matrix[0, rna_indices] = [1.5, 1.5, 3, 12] if modified else [1.5, 3]
    matrix[rna_indices, 0] = 1.0
    matrix[0, dna_index] = 2.0
    matrix[rna_indices, dna_index] = 2.0
    matrix[dna_index, rna_indices] = matrix[0, rna_indices]
    matrix[0, ligand_indices] = [1, 2, 3]
    matrix[0, -1] = 1.0
    pae = tmp_path / "pae.json"
    chains = [
        "P",
        *["R"] * len(rna_indices),
        "R" if hybrid else "D",
        "L",
        "L",
        "L",
        "I",
    ]

    def save(**kwargs):
        pae.write_text(
            json.dumps(
                dict(
                    pae=matrix.tolist(),
                    token_chain_ids=chains,
                    token_has_frame=[True] * (n - 1) + [False],
                    **kwargs,
                )
            )
        )

    save()
    return SimpleNamespace(
        structure=structure,
        pae=pae,
        matrix=matrix,
        save=save,
        rna=rna_indices,
        dna=dna_index,
    )


@pytest.fixture
def model(tmp_path):
    return make_complex(tmp_path)


def test_rna_default_is_scored_direction_specific(model):
    result = compute_ipsae2(model.structure, model.pae, all_pairs=True)
    row = result.for_pair("P", "R")
    assert row["ipsae2_12"] == pytest.approx(0.35, abs=1e-14)
    assert row["ipsae2_21"] == 0.5
    assert row["ipsae2"] == row["ipsae2_12"]  # Protein-aligned, not max.
    assert row["d0_12"] == 1.5 and row["d0_21"] == 1.0
    assert row["iPAE12"] == 2.25 and row["n0_12"] == 2
    dna = result.for_pair("R", "D")
    assert dna["d0_12"] == 2.0 and dna["d0_21"] == 1.5
    assert dna["ipsae2"] == 0.5  # Both upstream nuc: maximum direction.
    assert result.for_pair("P", "D")["ipsae2"] == 0.5
    assert result.for_pair("P", "L")["ipsae2"] == pytest.approx(
        (0.8 + 0.5 + 4 / 13) / 3, abs=1e-14
    )
    assert result.for_pair("P", "I")["ipsae2"] == 0.8
    assert result.for_pair("R", "I")["ipsae2_21"] is None
    assert result.metadata["d0_by_type"]["rna"] == 1.5
    json.dumps(result.to_dict(), allow_nan=False)


def test_rna_two_restores_reference_all_columns(model):
    import pandas as pd
    from ipsae.contacts import prepare_geometry
    from ipsae.readers import load_model
    from ipsae.scores import calculate_scores

    data = load_model([str(model.structure), str(model.pae)], verbose=False)
    expected = calculate_scores(
        data.pae, data.tokens, prepare_geometry(data.atoms), all_pairs=True
    )
    result = compute_ipsae2(
        model.structure, model.pae, all_pairs=True, d0_by_type={"rna": 2.0}
    )
    rename = {
        "ipsae": "ipsae2",
        "ipsae12": "ipsae2_12",
        "ipsae21": "ipsae2_21",
        "ipsae_source": "ipsae2_source",
    }
    for original in expected.to_dict("records"):
        row = result.for_pair(original["chn1"], original["chn2"])
        for key, value in original.items():
            if pd.isna(value) or value == "NA":
                value = None
            elif key == "ipsae_source":
                value = rename[value]
            assert row[rename.get(key, key)] == value
    # No shared backend mutation leaks from one call to the next.
    assert compute_ipsae2(model.structure, model.pae).for_pair("P", "R")["d0_12"] == 1.5


def test_all_type_overrides_and_adaptive_protein_floor(model):
    result = compute_ipsae2(
        model.structure,
        model.pae,
        d0_by_type={"rna": 3, "dna": 4, "ligand": 1, "ion": 1, "protein": 2},
    )
    assert result.for_pair("P", "R")["ipsae2_12"] == pytest.approx(
        (0.8 + 0.5) / 2, abs=1e-14
    )
    assert result.for_pair("P", "R")["ipsae2_21"] == 0.8
    assert result.for_pair("P", "D")["ipsae2"] == 0.8
    assert result.for_pair("P", "L")["ipsae2"] == pytest.approx(
        (0.5 + 0.2 + 0.1) / 3, abs=1e-14
    )
    assert result.for_pair("P", "I")["ipsae2"] == 0.5
    adaptive = compute_ipsae2(model.structure, model.pae, protein_min_d0=2)
    assert adaptive.for_pair("P", "R")["ipsae2_21"] == 0.8


def test_cutoff_applies_to_original_pae(model):
    model.matrix[0, model.rna] = [10, np.nextafter(10.0, np.inf)]
    model.save()
    row = compute_ipsae2(model.structure, model.pae).for_pair("P", "R")
    assert row["n0_12"] == 1 and row["iPAE12"] == 10
    assert row["ipsae2"] == pytest.approx(1 / (1 + (10 / 1.5) ** 2), abs=1e-14)
    row = compute_ipsae2(model.structure, model.pae, pae_cutoff=1).for_pair("P", "R")
    assert row["ipsae2"] == 0 and row["status"] == "ok"


def test_modified_rna_inherits_chain_and_equal_residue_weight(tmp_path):
    model = make_complex(tmp_path, modified=True)
    row = compute_ipsae2(model.structure, model.pae).for_pair("P", "R")
    # A contributes 0.5; PSU contributes mean(0.5, 0.2), excluding its 12A token.
    assert row["n0_12"] == 2 and row["d0_12"] == 1.5
    assert row["ipsae2"] == pytest.approx((0.5 + (0.5 + 0.2) / 2) / 2, abs=1e-14)
    assert row["iPAE12"] == pytest.approx((1.5 + (1.5 + 3) / 2) / 2, abs=1e-14)


def test_virtual_groups_and_hybrid_chain_use_each_scored_type(model, tmp_path):
    result = compute_ipsae2(model.structure, model.pae, groups=("R+D",))
    row = result.for_pair("R+D", "P")
    # Group is first, so 21 aligns protein and scores RNA + DNA.
    assert row["ipsae2_21"] == pytest.approx((0.5 + 0.2 + 0.5) / 3, abs=1e-14)
    assert row["d0_21"] is None
    assert row["d0_by_type21"] == {"rna": 1.5, "dna": 2.0}
    assert row["ipsae2"] == max(row["ipsae2_12"], row["ipsae2_21"])
    mixed = compute_ipsae2(model.structure, model.pae, groups=("P+L",)).for_pair(
        "P+L", "R"
    )
    # Only the protein token passes the group-wide PAE cutoff in this fixture.
    assert mixed["ipsae2_21"] == 0.5
    hybrid = make_complex(tmp_path, hybrid=True)
    row = compute_ipsae2(hybrid.structure, hybrid.pae).for_pair("P", "R")
    assert row["ipsae2"] == pytest.approx((0.5 + 0.2 + 0.5) / 3, abs=1e-14)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"d0_by_type": {"rna": v}}
        for v in [0, -1, float("nan"), float("inf"), None, True, "1.5"]
    ]
    + [{"d0_by_type": {"RNA": 1.5}}, {"d0_by_type": 1.5}, {"protein_min_d0": 0}],
)
def test_invalid_scales_fail_before_loading_backend(kwargs):
    with pytest.raises(ValueError):
        compute_ipsae2("missing.pdb", "missing.json", **kwargs)


def test_cli_rna_override_and_bad_value(model, capsys):
    args = ["ipsae2", str(model.structure), str(model.pae)]
    cli.main([*args, "--rna-d0", "3", "--ligand-d0", "1"])
    result = json.loads(capsys.readouterr().out)
    assert result["metadata"]["d0_by_type"]["rna"] == 3.0
    assert result["metadata"]["d0_by_type"]["ligand"] == 1.0
    with pytest.raises(SystemExit) as exc:
        cli.main([*args, "--rna-d0", "nan"])
    assert exc.value.code == 2
