"""Tests for the subprocess-backed Nucleo RNA structure predictor."""

from __future__ import annotations

import csv
import json
import os
import sys
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1] / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from zevals.oracles.structure_predictors import nucleo  # noqa: E402

# ---------------------------------------------------------------------------
# Fixtures emulating a Nucleo checkout and its outputs
# ---------------------------------------------------------------------------


def _make_checkout(tmp_path: Path, model_name: str = "nucleo_post_casp") -> Path:
    """Create the minimum tree `_validated_repo_path` and weights lookup need."""
    repo = tmp_path / "nucleo"
    (repo / "runner").mkdir(parents=True)
    (repo / "runner" / "predict_rna.py").write_text("")
    checkpoints = repo / "release_data" / "checkpoints"
    checkpoints.mkdir(parents=True)
    (checkpoints / f"{model_name}.pt").write_bytes(b"weights")
    return repo


def _summary(**overrides: Any) -> dict[str, Any]:
    confidence = {
        "plddt": 82.5,
        "ptm": 0.71,
        "ptm_rna": 0.68,
        "gpde": 3.2,
        "iptm": 0.0,
        "has_clash": 0.0,
        "ranking_score": 0.65,
        "num_recycles": 10,
    }
    confidence.update(overrides)
    return confidence


def _write_target_outputs(
    dump_dir: Path,
    name: str,
    seeds: tuple[int, ...] = (101,),
    samples: int = 1,
    rank_by: str = "plddt",
    plddts: list[float] | None = None,
) -> None:
    """Write the `seed_*/predictions` tree and the ranking manifest Nucleo emits.

    Mirrors `runner/dumper.py` naming and `runner/rank_predictions.py`'s
    manifest columns and absolute, resolved paths.
    """
    rows: list[tuple[float, Path, Path, Path, int, int]] = []
    index = 0
    for seed in seeds:
        predictions = dump_dir / name / f"seed_{seed}" / "predictions"
        predictions.mkdir(parents=True, exist_ok=True)
        for sample in range(samples):
            stem = f"{name}_seed_{seed}_sample_{sample}"
            cif = predictions / f"{stem}.cif"
            pdb = predictions / f"{stem}.pdb"
            summary = (
                predictions
                / f"{name}_seed_{seed}_summary_confidence_sample_{sample}.json"
            )
            cif.write_text("data_test\n")
            pdb.write_text("END\n")
            plddt = plddts[index] if plddts is not None else 82.5
            summary.write_text(json.dumps(_summary(plddt=plddt)))
            rows.append((plddt, cif, pdb, summary, seed, sample))
            index += 1

    # rank_predictions sorts pLDDT descending.
    rows.sort(key=lambda row: row[0], reverse=True)
    out_dir = dump_dir / name / f"top_{len(rows)}_by_{rank_by}"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "manifest.tsv").open("w") as handle:
        writer = csv.writer(handle, delimiter="\t")
        writer.writerow(
            ["rank", "seed", "sample_idx", rank_by, "cif", "pdb", "summary"]
        )
        for rank, (value, cif, pdb, summary, seed, sample) in enumerate(rows, start=1):
            writer.writerow(
                [
                    rank,
                    seed,
                    sample,
                    f"{value:.6f}",
                    str(cif.resolve()),
                    str(pdb.resolve()),
                    str(summary.resolve()),
                ]
            )


# ---------------------------------------------------------------------------
# predict(): command construction and output parsing
# ---------------------------------------------------------------------------


def test_predict_folds_every_record_and_parses_confidence(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "designed.fasta"
    fasta.write_text(">first\nACGU\n>second\nUGCA\n")
    captured: list[list[str]] = []

    def fake_run(cmd, **kwargs):
        captured.append(cmd)
        dump_dir = Path(cmd[cmd.index("--dump_dir") + 1])
        targets = json.loads(Path(cmd[cmd.index("--input_json_path") + 1]).read_text())
        for target in targets:
            _write_target_outputs(dump_dir, target["name"])

    monkeypatch.setattr(nucleo, "run_subprocess", fake_run)
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu")

    predictions = predictor.predict(fasta, tmp_path / "outputs")

    assert [prediction.sequence for prediction in predictions] == ["ACGU", "UGCA"]
    assert [prediction.plddt for prediction in predictions] == [82.5, 82.5]
    assert [prediction.ptm for prediction in predictions] == [0.71, 0.71]
    assert all(prediction.pdb_path.suffix == ".cif" for prediction in predictions)
    assert all(prediction.pdb_path.is_file() for prediction in predictions)
    # Nucleo-native confidence is retained for downstream reporting.
    assert predictions[0].extra["ptm_rna"] == 0.68
    assert predictions[0].extra["gpde"] == 3.2
    assert predictions[0].extra["num_recycles"] == 10
    assert predictions[0].extra["backend"] == "Nucleo"
    assert predictions[0].extra["mode"] == "single_sequence"
    assert predictions[0].extra["sequence_id"] == "first"
    # One subprocess call batches every record.
    assert len(captured) == 1


def test_predict_returns_one_structure_per_sequence_for_validity_pipeline(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`zevals.rna.validity` requires exactly one structure per input sequence
    and resolves the paths relative to the output directory it passed in."""
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "designed.fasta"
    fasta.write_text(">a\nACGU\n>b\nUGCA\n>c\nGGCC\n")

    def fake_run(cmd, **kwargs):
        dump_dir = Path(cmd[cmd.index("--dump_dir") + 1])
        for target in json.loads(
            Path(cmd[cmd.index("--input_json_path") + 1]).read_text()
        ):
            _write_target_outputs(dump_dir, target["name"])

    monkeypatch.setattr(nucleo, "run_subprocess", fake_run)
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu")
    output_dir = tmp_path / "outputs"

    predictions = predictor.predict(fasta, output_dir)

    assert len(predictions) == 3
    for prediction in predictions:
        prediction.pdb_path.relative_to(output_dir.resolve())


def test_predict_writes_single_sequence_input_json(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "designed.fasta"
    # The FASTA ID is the first whitespace-delimited token, as for Boltz/RhoFold.
    fasta.write_text(">weird/name|1 some description\nacgu\n")
    captured: dict[str, Any] = {}

    def fake_run(cmd, **kwargs):
        captured["targets"] = json.loads(
            Path(cmd[cmd.index("--input_json_path") + 1]).read_text()
        )
        dump_dir = Path(cmd[cmd.index("--dump_dir") + 1])
        for target in captured["targets"]:
            _write_target_outputs(dump_dir, target["name"])

    monkeypatch.setattr(nucleo, "run_subprocess", fake_run)
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu")

    predictor.predict(fasta, tmp_path / "outputs")

    targets = captured["targets"]
    assert len(targets) == 1
    # Lower-case FASTA input is upper-cased; Nucleo rejects lower case.
    assert targets[0]["sequences"] == [
        {"rnaSequence": {"sequence": "ACGU", "count": 1}}
    ]
    # Unsafe FASTA header characters never reach Nucleo's output directory name.
    assert targets[0]["name"].startswith("0000_weird_name_1_")
    assert "description" not in targets[0]["name"]
    assert set(targets[0]["name"]) <= set(
        "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_"
    )
    # No MSA, template or conditioning input is ever emitted.
    assert "conditioning" not in targets[0]
    assert "unpairedMsaPath" not in targets[0]["sequences"][0]["rnaSequence"]


def test_predict_names_are_unique_for_duplicate_fasta_headers(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Nucleo requires unique target names; FASTA headers are not unique."""
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "designed.fasta"
    fasta.write_text(">seq\nACGU\n>seq\nUGCA\n")
    captured: dict[str, Any] = {}

    def fake_run(cmd, **kwargs):
        captured["targets"] = json.loads(
            Path(cmd[cmd.index("--input_json_path") + 1]).read_text()
        )
        dump_dir = Path(cmd[cmd.index("--dump_dir") + 1])
        for target in captured["targets"]:
            _write_target_outputs(dump_dir, target["name"])

    monkeypatch.setattr(nucleo, "run_subprocess", fake_run)
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu")

    predictor.predict(fasta, tmp_path / "outputs")

    names = [target["name"] for target in captured["targets"]]
    assert len(set(names)) == 2


def test_predict_passes_single_sequence_and_ranking_flags(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "rna.fasta"
    fasta.write_text(">rna\nACGU\n")
    captured: list[str] = []

    def fake_run(cmd, **kwargs):
        captured.extend(cmd)
        dump_dir = Path(cmd[cmd.index("--dump_dir") + 1])
        for target in json.loads(
            Path(cmd[cmd.index("--input_json_path") + 1]).read_text()
        ):
            _write_target_outputs(dump_dir, target["name"], samples=2)

    monkeypatch.setattr(nucleo, "run_subprocess", fake_run)
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu", num_samples=2)

    predictor.predict(fasta, tmp_path / "outputs")

    def value_of(flag: str) -> str:
        return captured[captured.index(flag) + 1]

    assert value_of("--use_msa") == "False"
    assert value_of("--data.template.enable_3D") == "False"
    assert value_of("--use_wandb") == "False"
    assert value_of("--model_name") == "nucleo_post_casp"
    assert value_of("--seeds") == "101"
    assert value_of("--sample_diffusion.N_sample") == "2"
    assert value_of("--sample_diffusion.N_step") == "200"
    assert value_of("--load_strict") == "True"
    # Every sample is ranked, so the manifest gives a best-first order.
    assert value_of("--ranking.top_n") == "2"
    assert value_of("--ranking.rank_by") == "plddt"
    # The checkpoint directory, not the checkpoint file, is what Nucleo takes.
    assert value_of("--load_checkpoint_dir") == str(
        repo / "release_data" / "checkpoints"
    )
    # num_recycles is not a Nucleo flag.
    assert "--num_recycles" not in captured


def test_predict_orders_samples_best_first(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Nucleo's own sample index is not a quality order; the manifest is."""
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "rna.fasta"
    fasta.write_text(">rna\nACGU\n")

    def fake_run(cmd, **kwargs):
        dump_dir = Path(cmd[cmd.index("--dump_dir") + 1])
        for target in json.loads(
            Path(cmd[cmd.index("--input_json_path") + 1]).read_text()
        ):
            _write_target_outputs(
                dump_dir, target["name"], samples=3, plddts=[60.0, 90.0, 75.0]
            )

    monkeypatch.setattr(nucleo, "run_subprocess", fake_run)
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu", num_samples=3)

    predictions = predictor.predict(fasta, tmp_path / "outputs")

    assert [prediction.plddt for prediction in predictions] == [90.0, 75.0, 60.0]


def test_predict_can_return_the_pdb_counterpart(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "rna.fasta"
    fasta.write_text(">rna\nACGU\n")

    def fake_run(cmd, **kwargs):
        dump_dir = Path(cmd[cmd.index("--dump_dir") + 1])
        for target in json.loads(
            Path(cmd[cmd.index("--input_json_path") + 1]).read_text()
        ):
            _write_target_outputs(dump_dir, target["name"])

    monkeypatch.setattr(nucleo, "run_subprocess", fake_run)
    predictor = nucleo.NucleoPredictor(
        repo_path=str(repo), device="cpu", structure_format="pdb"
    )

    prediction = predictor.predict(fasta, tmp_path / "outputs")[0]

    assert prediction.pdb_path.suffix == ".pdb"
    assert prediction.pdb_path.is_file()


def test_predict_handles_multiple_seeds(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "rna.fasta"
    fasta.write_text(">rna\nACGU\n")
    captured: list[str] = []

    def fake_run(cmd, **kwargs):
        captured.extend(cmd)
        dump_dir = Path(cmd[cmd.index("--dump_dir") + 1])
        for target in json.loads(
            Path(cmd[cmd.index("--input_json_path") + 1]).read_text()
        ):
            _write_target_outputs(dump_dir, target["name"], seeds=(101, 102))

    monkeypatch.setattr(nucleo, "run_subprocess", fake_run)
    predictor = nucleo.NucleoPredictor(
        repo_path=str(repo), device="cpu", seeds=[101, 102]
    )

    predictions = predictor.predict(fasta, tmp_path / "outputs")

    assert captured[captured.index("--seeds") + 1] == "101,102"
    assert captured[captured.index("--ranking.top_n") + 1] == "2"
    assert len(predictions) == 2


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("sequence", ["ACGT", "ACGI", "acgu-"])
def test_predict_rejects_unsupported_alphabet_before_subprocess(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sequence: str
) -> None:
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "bad.fasta"
    fasta.write_text(f">bad\n{sequence}\n")
    monkeypatch.setattr(
        nucleo,
        "run_subprocess",
        lambda *args, **kwargs: pytest.fail("subprocess should not run"),
    )
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu")

    with pytest.raises(ValueError, match="only A/C/G/U/N"):
        predictor.predict(fasta, tmp_path / "outputs")


def test_predict_rejects_empty_fasta(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "empty.fasta"
    fasta.write_text("")
    monkeypatch.setattr(
        nucleo,
        "run_subprocess",
        lambda *args, **kwargs: pytest.fail("subprocess should not run"),
    )
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu")

    with pytest.raises(ValueError, match="No FASTA records"):
        predictor.predict(fasta, tmp_path / "outputs")


def test_rejects_unsupported_structure_format() -> None:
    with pytest.raises(ValueError, match="'cif' or 'pdb'"):
        nucleo.NucleoPredictor(structure_format="mmcif", device="cpu")


def test_rejects_rank_key_nucleo_cannot_sort_by() -> None:
    # ptm_rna is in the confidence JSON but rank_predictions.py cannot sort by it.
    with pytest.raises(ValueError, match="rank_by must be one of"):
        nucleo.NucleoPredictor(rank_by="ptm_rna", device="cpu")


def test_rejects_empty_seeds() -> None:
    with pytest.raises(ValueError, match="at least one seed"):
        nucleo.NucleoPredictor(seeds=[], device="cpu")


def test_seeds_accept_nucleos_comma_separated_form() -> None:
    predictor = nucleo.NucleoPredictor(seeds="101,102,103", device="cpu")

    assert predictor.seeds == (101, 102, 103)
    assert predictor.structures_per_sequence == 3


# ---------------------------------------------------------------------------
# Installation checks and failure reporting
# ---------------------------------------------------------------------------


def test_missing_runner_script_is_reported(tmp_path: Path) -> None:
    repo = tmp_path / "not-nucleo"
    repo.mkdir()
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu")

    with pytest.raises(FileNotFoundError, match="Missing Nucleo runner script"):
        predictor.predict(tmp_path / "any.fasta", tmp_path / "outputs")


def test_missing_checkpoint_points_at_the_fetch_script(tmp_path: Path) -> None:
    repo = tmp_path / "nucleo"
    (repo / "runner").mkdir(parents=True)
    (repo / "runner" / "predict_rna.py").write_text("")
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu")

    with pytest.raises(FileNotFoundError, match="fetch_weights.sh"):
        predictor.predict(tmp_path / "any.fasta", tmp_path / "outputs")


def test_checkpoint_resolves_model_name_within_checkpoint_dir(tmp_path: Path) -> None:
    repo = _make_checkout(tmp_path, model_name="contact")
    checkpoints = tmp_path / "elsewhere"
    checkpoints.mkdir()
    (checkpoints / "contact.pt").write_bytes(b"weights")
    predictor = nucleo.NucleoPredictor(
        repo_path=str(repo),
        checkpoint_dir=str(checkpoints),
        model_name="contact",
        device="cpu",
    )

    assert predictor._validated_checkpoint_path() == checkpoints / "contact.pt"


def test_repo_revision_mismatch_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = _make_checkout(tmp_path)

    class _Result:
        stdout = "deadbeef\n"

    monkeypatch.setattr(nucleo, "run_subprocess", lambda *args, **kwargs: _Result())
    predictor = nucleo.NucleoPredictor(
        repo_path=str(repo), device="cpu", expected_repo_revision="cafef00d"
    )

    with pytest.raises(RuntimeError, match="revision mismatch"):
        predictor.predict(tmp_path / "any.fasta", tmp_path / "outputs")


def test_per_target_error_file_is_surfaced(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """predict_rna.py catches per-target errors and still exits zero, so the
    adapter must read ERR/<name>.txt rather than report a bare missing file."""
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "rna.fasta"
    fasta.write_text(">rna\nACGU\n")

    def fake_run(cmd, **kwargs):
        dump_dir = Path(cmd[cmd.index("--dump_dir") + 1])
        name = json.loads(Path(cmd[cmd.index("--input_json_path") + 1]).read_text())[0][
            "name"
        ]
        error_dir = dump_dir / "ERR"
        error_dir.mkdir(parents=True, exist_ok=True)
        (error_dir / f"{name}.txt").write_text("KeyError: 'MSA of the wrong length'")

    monkeypatch.setattr(nucleo, "run_subprocess", fake_run)
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu")

    with pytest.raises(FileNotFoundError, match="MSA of the wrong length"):
        predictor.predict(fasta, tmp_path / "outputs")


def test_missing_manifest_without_error_file_is_reported(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "rna.fasta"
    fasta.write_text(">rna\nACGU\n")
    monkeypatch.setattr(nucleo, "run_subprocess", lambda *args, **kwargs: None)
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu")

    with pytest.raises(FileNotFoundError, match="no ranking manifest"):
        predictor.predict(fasta, tmp_path / "outputs")


def test_short_manifest_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """A seed that OOMed leaves fewer ranked structures than were asked for."""
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "rna.fasta"
    fasta.write_text(">rna\nACGU\n")

    def fake_run(cmd, **kwargs):
        dump_dir = Path(cmd[cmd.index("--dump_dir") + 1])
        for target in json.loads(
            Path(cmd[cmd.index("--input_json_path") + 1]).read_text()
        ):
            # Only one of the two requested samples made it; the ranking
            # directory is still named for the requested top_n.
            _write_target_outputs(dump_dir, target["name"], samples=1)
            (dump_dir / target["name"] / "top_1_by_plddt").rename(
                dump_dir / target["name"] / "top_2_by_plddt"
            )

    monkeypatch.setattr(nucleo, "run_subprocess", fake_run)
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu", num_samples=2)

    with pytest.raises(RuntimeError, match="expected 2"):
        predictor.predict(fasta, tmp_path / "outputs")


def test_manifest_referencing_a_missing_structure_is_refused(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "rna.fasta"
    fasta.write_text(">rna\nACGU\n")

    def fake_run(cmd, **kwargs):
        dump_dir = Path(cmd[cmd.index("--dump_dir") + 1])
        for target in json.loads(
            Path(cmd[cmd.index("--input_json_path") + 1]).read_text()
        ):
            _write_target_outputs(dump_dir, target["name"])
            for cif in (dump_dir / target["name"]).rglob("*.cif"):
                cif.unlink()

    monkeypatch.setattr(nucleo, "run_subprocess", fake_run)
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu")

    with pytest.raises(FileNotFoundError, match="missing structure/confidence"):
        predictor.predict(fasta, tmp_path / "outputs")


# ---------------------------------------------------------------------------
# Environment and device handling
# ---------------------------------------------------------------------------


def test_environment_path_uses_its_python_without_conda(tmp_path: Path) -> None:
    env = tmp_path / "env"
    python = env / "bin" / "python"
    python.parent.mkdir(parents=True)
    python.write_text("")
    predictor = nucleo.NucleoPredictor(conda_env=str(env), device="cpu")

    assert predictor._python_command() == (str(python), None)


def test_named_environment_falls_back_to_conda_run(tmp_path: Path) -> None:
    predictor = nucleo.NucleoPredictor(conda_env="nucleo", device="cpu")

    assert predictor._python_command() == ("python", "nucleo")


def test_environment_directory_without_python_is_reported(tmp_path: Path) -> None:
    env = tmp_path / "env"
    env.mkdir()
    predictor = nucleo.NucleoPredictor(conda_env=str(env), device="cpu")

    with pytest.raises(FileNotFoundError, match="no Python interpreter"):
        predictor._python_command()


def test_subprocess_environment_pins_the_requested_gpu(tmp_path: Path) -> None:
    """predict_rna.py places the model on cuda:<local_rank>, so an explicit
    device is honoured by restricting the visible devices."""
    repo = _make_checkout(tmp_path)
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cuda:3")

    environment = predictor._subprocess_environment(repo)

    assert environment["CUDA_VISIBLE_DEVICES"] == "3"
    assert environment["PYTHONPATH"].split(os.pathsep)[0] == str(repo)


def test_subprocess_environment_hides_gpus_for_cpu(tmp_path: Path) -> None:
    repo = _make_checkout(tmp_path)
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu")

    assert predictor._subprocess_environment(repo)["CUDA_VISIBLE_DEVICES"] == ""


def test_subprocess_environment_preserves_existing_pythonpath(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    repo = _make_checkout(tmp_path)
    monkeypatch.setenv("PYTHONPATH", "/existing/path")
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu")

    environment = predictor._subprocess_environment(repo)

    assert environment["PYTHONPATH"] == f"{repo}{os.pathsep}/existing/path"


def test_predict_runs_from_the_checkout_with_its_environment(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Nucleo reads configs and data relative to its own checkout."""
    repo = _make_checkout(tmp_path)
    fasta = tmp_path / "rna.fasta"
    fasta.write_text(">rna\nACGU\n")
    captured: dict[str, Any] = {}

    def fake_run(cmd, **kwargs):
        captured.update(kwargs)
        dump_dir = Path(cmd[cmd.index("--dump_dir") + 1])
        for target in json.loads(
            Path(cmd[cmd.index("--input_json_path") + 1]).read_text()
        ):
            _write_target_outputs(dump_dir, target["name"])

    monkeypatch.setattr(nucleo, "run_subprocess", fake_run)
    predictor = nucleo.NucleoPredictor(repo_path=str(repo), device="cpu")

    predictor.predict(fasta, tmp_path / "outputs")

    assert captured["cwd"] == repo
    assert captured["env"]["PYTHONPATH"].startswith(str(repo))
    assert str(repo) in captured["bind_paths"]


# ---------------------------------------------------------------------------
# Interface conformance
# ---------------------------------------------------------------------------


def test_predict_one_wraps_predict(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """`BaseStructurePredictor.predict_one` writes into tmp_dir and delegates."""
    repo = _make_checkout(tmp_path)

    def fake_run(cmd, **kwargs):
        dump_dir = Path(cmd[cmd.index("--dump_dir") + 1])
        for target in json.loads(
            Path(cmd[cmd.index("--input_json_path") + 1]).read_text()
        ):
            _write_target_outputs(dump_dir, target["name"])

    monkeypatch.setattr(nucleo, "run_subprocess", fake_run)
    predictor = nucleo.NucleoPredictor(
        repo_path=str(repo), device="cpu", tmp_dir=str(tmp_path / "scratch")
    )

    predictions = predictor.predict_one("ACGU", tmp_path / "outputs")

    assert len(predictions) == 1
    assert predictions[0].sequence == "ACGU"


def test_predictor_satisfies_the_structure_predictor_interface() -> None:
    from zevals.oracles.base import BaseStructurePredictor
    from zevals.oracles.structure_predictors import NucleoPredictor

    assert issubclass(NucleoPredictor, BaseStructurePredictor)
    assert NucleoPredictor is nucleo.NucleoPredictor


def test_shipped_config_instantiates_through_hydra(tmp_path: Path) -> None:
    """The Hydra config's _target_ and keys must match the constructor."""
    from hydra.utils import instantiate
    from omegaconf import OmegaConf

    config_path = (
        Path(__file__).resolve().parents[1]
        / "configs"
        / "oracle"
        / "structure_predictor"
        / "nucleo.yaml"
    )
    config = OmegaConf.create(
        {
            key: value
            for key, value in OmegaConf.load(config_path).items()
            # oc.env interpolations need no environment here.
            if not (isinstance(value, str) and value.startswith("${oc.env:"))
        }
    )
    predictor = instantiate(config, device="cpu")

    assert isinstance(predictor, nucleo.NucleoPredictor)
    assert predictor.model_name == "nucleo_post_casp"
    assert predictor.num_samples == 1
    assert predictor.seeds == (101,)
    assert predictor.structures_per_sequence == 1
    assert predictor.rank_by == "plddt"
    assert predictor.structure_format == "cif"
