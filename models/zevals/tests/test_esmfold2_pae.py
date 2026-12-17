"""PAE capture, structure/token correspondence and evaluation integration."""

import copy
import gzip
import json
import runpy
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("biotite")

from zevals.oracles.structure_predictors.esmfold2 import ESMFold2Predictor  # noqa: E402
from zevals.oracles.structure_predictors.esmfold2_pae import (  # noqa: E402
    PAEExportBuilderMixin,
    _prediction_metadata,
    write_pae_artifact,
)


@pytest.fixture
def prediction():
    coords = torch.tensor(
        [
            [0.0, 0.0, 0.0],
            [1.0, 0.0, 0.0],
            [1.0, 1.0, 0.0],
            [3.0, 0.0, 0.0],
            [3.0, 1.0, 0.0],
            [3.0, 0.0, 1.0],
        ]
    )
    frames = torch.tensor([[[0, 1, 2], [3, 4, 5], [4, 3, 5], [5, 3, 4]]])
    features = {
        "token_attention_mask": torch.ones(1, 4, dtype=torch.bool),
        "atom_attention_mask": torch.ones(1, 6, dtype=torch.bool),
        "atom_to_token": torch.tensor([[0, 0, 0, 1, 2, 3]]),
        "frames_idx": frames,
        "is_resolved": torch.zeros(1, 6, dtype=torch.bool),
    }
    tokens = [
        SimpleNamespace(
            token_index=i,
            residue_index=0,
            residue_name="ALA" if i == 0 else "LIG",
            atom_start=0 if i == 0 else i + 2,
            atom_count=3 if i == 0 else 1,
        )
        for i in range(4)
    ]
    chains = [
        SimpleNamespace(chain_id="A", tokens=tokens[:1]),
        SimpleNamespace(chain_id="L", tokens=tokens[1:]),
    ]
    cif = """data_test
loop_
_atom_site.group_PDB
_atom_site.id
_atom_site.type_symbol
_atom_site.label_atom_id
_atom_site.label_alt_id
_atom_site.label_comp_id
_atom_site.label_asym_id
_atom_site.label_entity_id
_atom_site.label_seq_id
_atom_site.auth_seq_id
_atom_site.auth_asym_id
_atom_site.Cartn_x
_atom_site.Cartn_y
_atom_site.Cartn_z
_atom_site.occupancy
_atom_site.B_iso_or_equiv
_atom_site.pdbx_PDB_model_num
ATOM 1 N N . ALA X 1 1 1 A 0 0 0 1 90 1
ATOM 2 C CA . ALA X 1 1 1 A 1 0 0 1 90 1
ATOM 3 C C . ALA X 1 1 1 A 1 1 0 1 90 1
HETATM 4 C C1 . LIG Y 2 . 1 L 3 0 0 1 90 1
HETATM 5 C C2 . LIG Y 2 . 1 L 3 1 0 1 90 1
HETATM 6 O O1 . LIG Y 2 . 1 L 3 0 1 1 90 1
"""
    mc = SimpleNamespace(
        atom_positions=coords.numpy(),
        atom_names=np.array(["N", "CA", "C", "C1", "C2", "O1"]),
        atom_elements=np.array(["N", "C", "C", "C", "C", "O"]),
        metadata=SimpleNamespace(chain_lookup={0: "A", 1: "L"}),
        to_mmcif=lambda: cif,
    )
    pae = torch.full((4, 4), 25.0)
    pae[0, 1:] = torch.tensor([1.0, 2.0, 3.0])
    result = SimpleNamespace(
        complex=mc,
        pae=pae,
        plddt=torch.tensor([0.9]),
        ptm=0.5,
        iptm=0.7,
        pair_chains_iptm=None,
    )
    return SimpleNamespace(
        result=result, features=features, chains=chains, coords=coords
    )


def capture(p):
    return _prediction_metadata(p.result, p.features, p.chains, p.coords)


def test_capture_preserves_atom_tokens_and_frames(prediction, tmp_path):
    p = prediction
    p.result._zevals_pae_metadata = capture(p)
    path = tmp_path / "complex.cif"
    path.write_text(p.result.complex.to_mmcif())
    extra = write_pae_artifact(p.result, path, {"seed": 42})
    with gzip.open(extra["pae_path"], "rt") as stream:
        data = json.load(stream)
    assert data["pae"] == p.result.pae.tolist()
    assert data["token_chain_ids"] == ["X", "Y", "Y", "Y"]
    assert data["chain_id_map"] == {"A": "X", "L": "Y"}
    assert data["atom_to_token_idx"] == [0, 0, 0, 1, 2, 3]
    assert data["token_has_frame"] == [True] * 4  # is_resolved is false at inference.
    assert data["pae_orientation"] == "aligned_scored"
    assert data["predictor"]["seed"] == 42


@pytest.mark.parametrize(
    "failure", ["missing_pae", "shape", "coordinates", "token_order", "masked_token"]
)
def test_capture_rejects_mismatch(prediction, failure):
    p = prediction
    if failure == "missing_pae":
        p.result.pae = None
    elif failure == "shape":
        p.result.pae = torch.zeros(3, 3)
    elif failure == "coordinates":
        p.result.complex.atom_positions = p.coords.numpy()[::-1]
    elif failure == "token_order":
        p.chains[0].tokens[0].token_index = 3
    else:
        p.features["token_attention_mask"][0, 1] = False
    with pytest.raises(ValueError):
        capture(p)


def test_capture_rejects_degenerate_frame_without_dropping_tokens(prediction):
    prediction.features["frames_idx"][0, 1] = torch.tensor([3, 3, 3])
    data = capture(prediction)
    assert data["token_has_frame"] == [True, False, True, True]
    assert len(data["pae"]) == 4


def test_export_rejects_wrong_cif_and_existing_artifact(prediction, tmp_path):
    prediction.result._zevals_pae_metadata = capture(prediction)
    path = tmp_path / "complex.cif"
    path.write_text(prediction.result.complex.to_mmcif().replace("C1", "C9"))
    with pytest.raises(ValueError, match="identity/order"):
        write_pae_artifact(prediction.result, path, {})
    path.write_text(prediction.result.complex.to_mmcif())
    extra = write_pae_artifact(prediction.result, path, {})
    before = extra["pae_path"].read_bytes()
    with pytest.raises(FileExistsError):
        write_pae_artifact(prediction.result, path, {})
    assert extra["pae_path"].read_bytes() == before


@pytest.mark.parametrize("ligand_d0", [2.0, 3.0])
def test_predict_complex_exports_and_scores_same_prediction(
    prediction, tmp_path, ligand_d0
):
    pytest.importorskip("ipsae")
    p = prediction

    class NativeDecoder:
        def decode(self, output, features, chain_infos, **kwargs):
            return p.result

    class Builder(PAEExportBuilderMixin, NativeDecoder):
        calls = 0

        def fold(self, model, spi, **kwargs):
            self.calls += 1
            return self.decode(
                {"sample_atom_coords": p.coords[None]}, p.features, p.chains
            )

    predictor = ESMFold2Predictor(
        device="cpu",
        score_ipsae2=True,
        seed=42,
        ipsae2_d0_by_type={"ligand": ligand_d0},
    )
    predictor._model = object()
    predictor._builder = Builder()
    predictor._input_types = {"structure": dict}
    result = predictor.predict_complex({}, tmp_path)[0]
    assert result.iptm == 0.7
    pair = result.extra["ipsae2"]["pairs"][0]
    assert pair["ipsae2"] == pytest.approx(
        np.mean(1 / (1 + (np.array([1, 2, 3]) / ligand_d0) ** 2)), rel=0, abs=1e-14
    )
    assert result.extra["ipsae2"]["metadata"]["d0_by_type"]["ligand"] == ligand_d0
    assert pair["chn1"] == "X" and pair["chn2"] == "Y"
    assert json.loads(result.extra["ipsae2_path"].read_text()) == result.extra["ipsae2"]
    assert predictor._builder.calls == 1
    before = result.structure_path.read_bytes()
    with pytest.raises(FileExistsError):
        predictor.predict_complex({}, tmp_path)
    assert predictor._builder.calls == 1
    assert result.structure_path.read_bytes() == before


def test_manifest_runner_parity_logging_and_resume_protocol(
    prediction, tmp_path, monkeypatch
):
    pytest.importorskip("ipsae")
    p = prediction

    class NativeBuilder:
        def decode(self, output, features, chain_infos, **kwargs):
            return copy.deepcopy(p.result)

        def fold(self, model, spi, **kwargs):
            return self.decode(
                {"sample_atom_coords": p.coords[None]}, p.features, p.chains
            )

    class CapturingBuilder(PAEExportBuilderMixin, NativeBuilder):
        pass

    fake_esm = ModuleType("esm.models.esmfold2")
    fake_esm.ESMFold2InputBuilder = NativeBuilder
    fake_esm.ProteinInput = fake_esm.LigandInput = fake_esm.StructurePredictionInput = (
        lambda **kwargs: kwargs
    )
    monkeypatch.setitem(sys.modules, "esm", ModuleType("esm"))
    monkeypatch.setitem(sys.modules, "esm.models", ModuleType("esm.models"))
    monkeypatch.setitem(sys.modules, "esm.models.esmfold2", fake_esm)
    from zevals.oracles.structure_predictors import esmfold2

    def factory(**kwargs):
        kwargs["device"] = "cpu"
        predictor = ESMFold2Predictor(**kwargs)
        predictor._model = object()
        predictor._builder = CapturingBuilder()
        predictor._input_types = {"structure": dict}
        return predictor

    monkeypatch.setattr(esmfold2, "ESMFold2Predictor", factory)
    manifest = tmp_path / "manifest.json"
    manifest.write_text(
        json.dumps(
            [{"id": "case", "sequence": "A", "ligand_smiles": "CCO", "seed": 42}]
        )
    )
    output = tmp_path / "output"
    script = Path(__file__).parents[1] / "scripts/evaluate_esmfold2_interfaces.py"
    argv = [
        str(script),
        "--manifest",
        str(manifest),
        "--output-dir",
        str(output),
        "--check-native-parity",
        "--check-native-repeatability",
    ]
    monkeypatch.setattr(sys, "argv", argv)
    runpy.run_path(str(script), run_name="__main__")
    row = json.loads((output / "case/result.json").read_text())
    assert row["native_decode_parity"]["same_forward_pass"] is True
    assert row["native_decode_parity"]["pae_identical"] is True
    assert row["native_repeatability"]["export_disabled"] is True
    assert row["native_repeatability"]["cif_identical"] is True
    assert row["analytic_error"] == 0.0
    assert json.loads((output / "shard-0.json").read_text())["completed"] == 1
    runpy.run_path(
        str(script), run_name="__main__"
    )  # Safe reuse of the exact protocol.
    monkeypatch.setattr(sys, "argv", [*argv, "--num-loops", "4"])
    with pytest.raises(ValueError, match="evaluation protocol"):
        runpy.run_path(str(script), run_name="__main__")


@pytest.mark.parametrize("preset", ["esmfold2", "esmfold2_rna", "esmfold2_full_rna"])
def test_d0_hydra_presets_and_override(preset):
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    path = (
        Path(__file__).resolve().parents[1]
        / "configs/oracle/structure_predictor"
        / f"{preset}.yaml"
    )
    config = OmegaConf.load(path)
    config.device = "cpu"
    predictor = instantiate(config)
    assert predictor.ipsae2_d0_by_type["rna"] == 1.5
    assert predictor.ipsae2_d0_by_type["dna"] == 2.0
    assert predictor.ipsae2_d0_by_type["protein"] is None
    OmegaConf.update(config, "ipsae2_d0_by_type.rna", 2.0)
    assert instantiate(config).ipsae2_d0_by_type["rna"] == 2.0
