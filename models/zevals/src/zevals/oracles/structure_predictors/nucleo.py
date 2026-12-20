"""Nucleo RNA structure-prediction oracle.

Nucleo is an RNA co-folding model built on Protenix/AlphaFold 3. Its CUDA
kernels, Protenix fork and conda environment (``nucleo`` / ``nucleo_bw``)
cannot co-exist with the Python 3.12 Zevals process, so this adapter follows
the pinned-subprocess pattern of :mod:`~zevals.oracles.structure_predictors.rhofold`:
it exchanges only JSON/mmCIF files with ``runner/predict_rna.py`` in an
external, pinned Nucleo checkout.

Zevals runs Nucleo in **single-sequence mode** — no MSAs, no templates, no
conditioning block. The oracle re-folds sequences that an inverse folder has
just designed, which have no alignment or template to supply, and
single-sequence is the reproducible benchmark default. Nucleo's MSA, template,
contact and chemical-reactivity conditioning is therefore deliberately not
exposed here; drive ``runner/predict_rna.py`` or ``fleet_predict.py``
directly for those.

Two base-class knobs do not map onto Nucleo:

* ``num_recycles`` — fixed by the checkpoint (10 for every released one) and
  not a CLI flag. The value Nucleo actually used is reported back in each
  prediction's ``extra["num_recycles"]``.
* ``num_samples`` — maps to ``--sample_diffusion.N_sample``. Note that
  ``zevals.rna.validity`` requires exactly one structure per input sequence,
  so leave ``num_samples`` and ``seeds`` at one each for the RNA
  self-consistency pipeline.

Hydra config: configs/oracle/structure_predictor/nucleo.yaml
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
import os
from pathlib import Path
from typing import Any

from zevals.oracles.base import (
    BaseStructurePredictor,
    StructurePrediction,
    run_subprocess,
)
from zevals.utils.devices import resolve_device

#: Residues Nucleo tokenises one-per-residue in an ``rnaSequence`` entity.
#: ``I`` and ``modifications`` are excluded on purpose: Nucleo tokenises those
#: one heavy atom per token, which changes residue numbering.
_VALID_RNA = frozenset("ACGUN")

#: ``runner/rank_predictions.py`` sorts by one of these keys.
_RANK_KEYS = frozenset({"plddt", "ptm", "ranking_score", "gpde"})

_MODEL_NAME = "nucleo_post_casp"


class NucleoPredictor(BaseStructurePredictor):
    """Run pinned Nucleo inference in its isolated conda environment."""

    def __init__(
        self,
        checkpoint_dir: str | None = None,
        model_name: str = _MODEL_NAME,
        device: str | None = None,
        seeds: list[int] | tuple[int, ...] | str = (101,),
        diffusion_steps: int = 200,
        structure_format: str = "cif",
        rank_by: str = "plddt",
        load_strict: bool = True,
        expected_repo_revision: str | None = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self.checkpoint_dir = (
            Path(checkpoint_dir).expanduser().resolve() if checkpoint_dir else None
        )
        self.model_name = model_name
        self.device = resolve_device(device)
        self.seeds = _parse_seeds(seeds)
        self.diffusion_steps = diffusion_steps
        if structure_format not in {"cif", "pdb"}:
            raise ValueError("Nucleo structure_format must be 'cif' or 'pdb'")
        self.structure_format = structure_format
        if rank_by not in _RANK_KEYS:
            raise ValueError(
                f"Nucleo rank_by must be one of {sorted(_RANK_KEYS)}; got {rank_by!r}"
            )
        self.rank_by = rank_by
        self.load_strict = load_strict
        self.expected_repo_revision = expected_repo_revision
        self._repo_validated = False

    @property
    def structures_per_sequence(self) -> int:
        """Total structures Nucleo writes per input record."""
        return self.num_samples * len(self.seeds)

    def predict(self, fasta_path: Path, output_dir: Path) -> list[StructurePrediction]:
        """Fold every FASTA record with Nucleo, single-sequence.

        Returns the records' structures in input order, each record's own
        samples ordered best-first by ``rank_by``.
        """
        repo_path = self._validated_repo_path()
        checkpoint_path = self._validated_checkpoint_path()
        records = _read_fasta(fasta_path)
        if not records:
            raise ValueError(f"No FASTA records found in {fasta_path}")

        output_dir = Path(output_dir).expanduser().resolve()
        output_dir.mkdir(parents=True, exist_ok=True)

        targets: list[dict[str, Any]] = []
        target_names: list[str] = []
        for index, (sequence_id, sequence) in enumerate(records):
            invalid = sorted(set(sequence) - _VALID_RNA)
            if invalid:
                raise ValueError(
                    f"Nucleo accepts only A/C/G/U/N here; {sequence_id!r} contains "
                    f"{invalid}. Translate the inverse-folder alphabet first."
                )
            name = _target_name(index, sequence_id, sequence)
            target_names.append(name)
            targets.append(
                {
                    "name": name,
                    "sequences": [{"rnaSequence": {"sequence": sequence, "count": 1}}],
                }
            )

        input_json = output_dir / "input.json"
        input_json.write_text(json.dumps(targets, indent=2))

        python_command, subprocess_conda_env = self._python_command()
        cmd = [
            python_command,
            str(repo_path / "runner" / "predict_rna.py"),
            "--input_json_path",
            str(input_json),
            "--dump_dir",
            str(output_dir),
            "--load_checkpoint_dir",
            str(checkpoint_path.parent),
            "--model_name",
            self.model_name,
            "--seeds",
            ",".join(str(seed) for seed in self.seeds),
            "--sample_diffusion.N_sample",
            str(self.num_samples),
            "--sample_diffusion.N_step",
            str(self.diffusion_steps),
            # Single-sequence mode: no MSAs, no 3D templates.
            "--use_msa",
            "False",
            "--data.template.enable_3D",
            "False",
            "--use_wandb",
            "False",
            "--load_strict",
            "True" if self.load_strict else "False",
            # Rank every sample so the manifest gives a best-first order;
            # Nucleo's own sample index is not a quality order.
            "--ranking.top_n",
            str(self.structures_per_sequence),
            "--ranking.rank_by",
            self.rank_by,
        ]
        run_subprocess(
            cmd,
            conda_env=subprocess_conda_env,
            singularity_image=self.singularity_image,
            bind_paths=[
                str(repo_path),
                str(checkpoint_path.parent),
                str(output_dir),
            ],
            cwd=repo_path,
            env=self._subprocess_environment(repo_path),
        )

        predictions: list[StructurePrediction] = []
        for name, (sequence_id, sequence) in zip(target_names, records):
            for structure_path, confidence in self._outputs(output_dir, name):
                predictions.append(
                    StructurePrediction(
                        sequence=sequence,
                        pdb_path=structure_path,
                        plddt=float(confidence.get("plddt", math.nan)),
                        ptm=float(confidence.get("ptm", math.nan)),
                        extra={
                            "backend": "Nucleo",
                            "model_name": self.model_name,
                            "mode": "single_sequence",
                            "sequence_id": sequence_id,
                            "target_name": name,
                            "ranked_by": self.rank_by,
                            **confidence,
                        },
                    )
                )
        return predictions

    def _outputs(
        self, output_dir: Path, name: str
    ) -> list[tuple[Path, dict[str, Any]]]:
        """Read one target's ranking manifest into (structure, confidence) pairs."""
        manifest_path = (
            output_dir
            / name
            / f"top_{self.structures_per_sequence}_by_{self.rank_by}"
            / "manifest.tsv"
        )
        if not manifest_path.is_file():
            raise FileNotFoundError(
                f"Nucleo produced no ranking manifest for {name!r}: {manifest_path}."
                + _target_error(output_dir, name)
            )
        outputs: list[tuple[Path, dict[str, Any]]] = []
        with manifest_path.open() as handle:
            for row in csv.DictReader(handle, delimiter="\t"):
                structure_path = Path(row[self.structure_format] or "")
                summary_path = Path(row["summary"])
                if not structure_path.is_file() or not summary_path.is_file():
                    raise FileNotFoundError(
                        "Nucleo manifest references a missing structure/confidence "
                        f"pair: {structure_path}, {summary_path}"
                    )
                outputs.append((structure_path, json.loads(summary_path.read_text())))
        if len(outputs) != self.structures_per_sequence:
            raise RuntimeError(
                f"Nucleo ranked {len(outputs)} structures for {name!r}; expected "
                f"{self.structures_per_sequence} "
                f"({self.num_samples} samples x {len(self.seeds)} seeds)."
                + _target_error(output_dir, name)
            )
        return outputs

    def _subprocess_environment(self, repo_path: Path) -> dict[str, str]:
        """Nucleo imports from its checkout and binds one GPU per process.

        ``predict_rna.py`` places the model on ``cuda:<local_rank>``, so an
        explicit device is honoured by restricting the visible devices rather
        than by a flag.
        """
        environment = dict(os.environ)
        environment["PYTHONPATH"] = os.pathsep.join(
            [str(repo_path), environment.get("PYTHONPATH", "")]
        ).rstrip(os.pathsep)
        if self.device == "cpu":
            environment["CUDA_VISIBLE_DEVICES"] = ""
        elif self.device.startswith("cuda:"):
            environment["CUDA_VISIBLE_DEVICES"] = self.device.split(":", 1)[1]
        return environment

    def _python_command(self) -> tuple[str, str | None]:
        """Use an environment's interpreter directly when given an env path.

        This avoids requiring ``conda`` to be loaded on every compute node.
        Named environments still use the generic ``conda run -n`` path.
        """
        conda_env = self.conda_env or str(_default_nucleo_environment())
        if Path(conda_env).expanduser().is_dir():
            python_path = Path(conda_env).expanduser() / "bin" / "python"
            if not python_path.is_file():
                raise FileNotFoundError(
                    f"Nucleo environment has no Python interpreter: {python_path}"
                )
            return str(python_path), None
        return "python", conda_env

    def _validated_repo_path(self) -> Path:
        if self.repo_path is None:
            self.repo_path = _default_nucleo_repo()
        self.repo_path = self.repo_path.expanduser().resolve()
        runner_path = self.repo_path / "runner" / "predict_rna.py"
        if not runner_path.is_file():
            raise FileNotFoundError(f"Missing Nucleo runner script: {runner_path}")
        if self.expected_repo_revision and not self._repo_validated:
            result = run_subprocess(
                ["git", "-C", str(self.repo_path), "rev-parse", "HEAD"],
                capture_output=True,
                text=True,
            )
            revision = result.stdout.strip()
            if revision != self.expected_repo_revision:
                raise RuntimeError(
                    "Nucleo checkout revision mismatch: expected "
                    f"{self.expected_repo_revision}, found {revision}"
                )
            self._repo_validated = True
        return self.repo_path

    def _validated_checkpoint_path(self) -> Path:
        """Resolve ``<checkpoint_dir>/<model_name>.pt``, Nucleo's load contract."""
        checkpoint_dir = self.checkpoint_dir
        if checkpoint_dir is None:
            checkpoint_dir = (
                self._validated_repo_path() / "release_data" / "checkpoints"
            )
        checkpoint_path = checkpoint_dir / f"{self.model_name}.pt"
        if not checkpoint_path.is_file():
            raise FileNotFoundError(
                f"No Nucleo checkpoint at {checkpoint_path}. Run the checkout's "
                "`bash scripts/fetch_weights.sh`, or set "
                "ZEVALS_NUCLEO_CHECKPOINT_DIR."
            )
        self.checkpoint_dir = checkpoint_dir
        return checkpoint_path


def _parse_seeds(seeds: list[int] | tuple[int, ...] | str) -> tuple[int, ...]:
    """Accept a Hydra list or Nucleo's own comma-separated string."""
    if isinstance(seeds, str):
        values = tuple(int(part) for part in seeds.split(",") if part.strip())
    else:
        values = tuple(int(seed) for seed in seeds)
    if not values:
        raise ValueError("Nucleo requires at least one seed")
    return values


def _target_error(output_dir: Path, name: str) -> str:
    """Surface the traceback Nucleo writes instead of failing a whole run.

    ``predict_rna.py`` catches every per-target error, writes it to
    ``<dump_dir>/ERR/<name>.txt`` and exits zero, so the subprocess call
    itself cannot report it.
    """
    for error_path in (
        output_dir / "ERR" / f"{name}.txt",
        output_dir / "ERR" / "error.txt",
    ):
        if error_path.is_file():
            return f" Nucleo reported in {error_path}:\n{error_path.read_text()}"
    return ""


def _read_fasta(path: Path) -> list[tuple[str, str]]:
    records: list[tuple[str, str]] = []
    sequence_id: str | None = None
    sequence_parts: list[str] = []
    for line in path.read_text().splitlines():
        if line.startswith(">"):
            if sequence_id is not None:
                records.append((sequence_id, "".join(sequence_parts).upper()))
            sequence_id = line[1:].split()[0]
            sequence_parts = []
        elif line.strip():
            if sequence_id is None:
                raise ValueError(
                    f"Sequence data precedes the first FASTA header in {path}"
                )
            sequence_parts.append(line.strip())
    if sequence_id is not None:
        records.append((sequence_id, "".join(sequence_parts).upper()))
    return records


def _target_name(index: int, name: str, sequence: str) -> str:
    """Build a unique, filesystem-safe Nucleo target name.

    Nucleo requires unique ``name`` values within one input JSON and uses the
    name as an output directory, but FASTA headers are neither unique nor
    safe.
    """
    safe_name = "".join(character if character.isalnum() else "_" for character in name)
    digest = hashlib.sha256(sequence.encode()).hexdigest()[:10]
    return f"{index:04d}_{safe_name[:48]}_{digest}"


def _source_repository_root() -> Path:
    """Return the monorepo root for a source checkout, or a harmless candidate."""
    return Path(__file__).resolve().parents[6]


def _default_nucleo_repo() -> Path:
    local_path = _source_repository_root() / "data" / "zevals" / "oracles" / "nucleo"
    cache_root = _zevals_cache_root() / "oracles" / "nucleo"
    return local_path if local_path.is_dir() else cache_root


def _default_nucleo_environment() -> Path:
    local_path = _source_repository_root() / "data" / "zevals" / "envs" / "nucleo"
    cache_root = _zevals_cache_root() / "envs" / "nucleo"
    return local_path if local_path.is_dir() else cache_root


def _zevals_cache_root() -> Path:
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    return cache_root / "zevals"
