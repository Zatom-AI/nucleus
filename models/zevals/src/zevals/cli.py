"""`zevals` console script.

Subcommands:

    zevals setup [--tools foldseek,mmseqs,usalign] [--install-dir DIR] [--force]
                 [--build-db PDB --db-dir /persistent/storage/foldseek_dbs]
                 [--checkpoints protein_mpnn_ca,soluble_mpnn,ligand_mpnn [--checkpoint-dir DIR]]
    zevals evaluate --modality proteins=outputs/backbones \\
                    --modality molecules=outputs/ligands \\
                    --ground-truth molecules=references/conformers \\
                    [--override proteins:oracle/inverse_folder=soluble_mpnn] \\
                    [--results-dir outputs/eval]
    zevals evaluate-rna-tasks --manifest outputs/rna_tasks.json \
                              --results-dir outputs/rna_task_eval
    zevals ipsae2 predicted.cif pae.json [--output interface_scores.json]

`--build-db`/`--db-dir` are a separate, explicit step run *after* installing
the binaries (`--tools`) — reference databases are multi-GB+ and
location-sensitive (persistent cluster storage, not wherever the tiny
binaries land), so they're never downloaded implicitly. See
`zevals.setup.build_database` and the README's FoldSeek database section.

`--checkpoints`/`--checkpoint-dir` fetch small (~6-45MB), publicly-hosted,
no-license-needed checkpoints (ProteinMPNN/SolubleMPNN/LigandMPNN/NA-MPNN
variants, plus gRNAde's weights for a separately-managed gRNAde env — see
README §5). Unlike `--build-db`, `--checkpoint-dir` defaults to
`zevals.setup.default_checkpoint_dir()` — the same location every shipped
`oracle/inverse_folder/*.yaml` config's `weights_dir`/`checkpoint_path`
already falls back to when left unset, so running this with no
`--checkpoint-dir` override is what makes the default proteins config work
end to end with zero further overrides.

`evaluate` is a thin one-off CLI wrapper around `ZevalSuite` for command-line
use. For a training loop, use `zevals.pipeline.suite.ZevalSuite`
directly in Python instead (construct once, call `.evaluate()` every
validation epoch) — see that class's docstring for why.

Uses stdlib `argparse` rather than Hydra's `@hydra.main`, since
`ZevalSuite.evaluate()`'s input is a `{modality: samples_dir}` mapping
(possibly spanning several modalities/configs in one call), which doesn't
fit Hydra's single-primary-config-per-invocation model.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from zevals.pipeline.suite import ZevalSuite


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="zevals")
    subparsers = parser.add_subparsers(dest="command", required=True)

    setup_parser = subparsers.add_parser(
        "setup",
        help="Download FoldSeek/MMseqs2 static binaries (see zevals.setup)",
    )
    setup_parser.add_argument(
        "--tools",
        type=str,
        default=None,
        help="Comma-separated tools to install (default: all — foldseek,mmseqs,usalign)",
    )
    setup_parser.add_argument(
        "--install-dir",
        type=str,
        default=None,
        help="Install location (default: ~/.local/bin)",
    )
    setup_parser.add_argument(
        "--force", action="store_true", help="Reinstall even if already on PATH"
    )
    setup_parser.add_argument(
        "--build-db",
        type=str,
        default=None,
        metavar="DB_NAME",
        help="After installing, also build a FoldSeek reference database for "
        "novelty (e.g. PDB, Alphafold/UniProt50-minimal — run "
        "'foldseek databases' with no args to list presets). Requires --db-dir.",
    )
    setup_parser.add_argument(
        "--db-dir",
        type=str,
        default=None,
        help="Persistent, large-storage directory to build --build-db under "
        "(not /tmp or purged scratch). Required if --build-db is set.",
    )
    setup_parser.add_argument(
        "--checkpoints",
        type=str,
        default=None,
        metavar="NAME1,NAME2,...",
        help="Comma-separated checkpoints to download — any of "
        "protein_mpnn_vanilla, protein_mpnn_ca, protein_mpnn_soluble, "
        "soluble_mpnn, ligand_mpnn, na_mpnn_design, na_mpnn_specificity, "
        "grnade, grnade_ribonanzanet, grnade_ribonanzanet_ss, rhofold.",
    )
    setup_parser.add_argument(
        "--checkpoint-dir",
        type=str,
        default=None,
        help="Checkpoint cache root for --checkpoints (default: "
        "zevals.setup.default_checkpoint_dir(), the same location the "
        "shipped oracle configs already fall back to).",
    )

    eval_parser = subparsers.add_parser(
        "evaluate", help="Evaluate one or more modalities' worth of generated samples"
    )
    eval_parser.add_argument(
        "--modality",
        action="append",
        required=True,
        metavar="NAME=SAMPLES_DIR",
        help="e.g. --modality proteins=outputs/backbones. Repeatable.",
    )
    eval_parser.add_argument(
        "--ground-truth",
        action="append",
        default=[],
        metavar="NAME=REFERENCES_DIR",
        help="Optional reference directory for a modality; repeatable. Molecule "
        "conformer ensembles require matching <target_id>/*.sdf layouts.",
    )
    eval_parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="MODALITY:KEY=VALUE",
        help="Hydra override scoped to one modality, e.g. "
        "--override proteins:oracle/inverse_folder=soluble_mpnn. Repeatable.",
    )
    eval_parser.add_argument(
        "--results-dir", type=str, default=None, help="If set, write results.json here"
    )

    rna_tasks_parser = subparsers.add_parser(
        "evaluate-rna-tasks",
        help="Evaluate task-labelled Zatom2N RNA outputs from a JSON manifest",
    )
    rna_tasks_parser.add_argument(
        "--manifest",
        type=str,
        required=True,
        help="JSON manifest of inverse-design, structure-prediction, and de novo outputs",
    )
    rna_tasks_parser.add_argument(
        "--override",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="Hydra override for rna_tasks.yaml; repeatable",
    )
    rna_tasks_parser.add_argument(
        "--results-dir",
        type=str,
        required=True,
        help="Directory for aggregate, per-sample, and metric-status JSON",
    )
    ipsae_parser = subparsers.add_parser(
        "ipsae2", help="Score predicted interfaces from matching coordinates and PAE"
    )
    ipsae_parser.add_argument("structure", help="Predicted PDB/mmCIF coordinates")
    ipsae_parser.add_argument(
        "pae", help="Matching JSON/NPZ PAE, in prediction token order"
    )
    ipsae_parser.add_argument("--confidence", help="Optional native confidence file")
    ipsae_parser.add_argument("--pae-cutoff", type=float, default=10.0)
    ipsae_parser.add_argument("--contact-cutoff", type=float, default=5.0)
    for kind, default in [
        ("rna", 1.5),
        ("dna", 2.0),
        ("nucleic-acid", 2.0),
        ("ligand", 2.0),
        ("ion", 2.0),
        ("protein", None),
    ]:
        ipsae_parser.add_argument(
            f"--{kind}-d0",
            type=float,
            default=default,
            help=f"Scored {kind} TM scale in angstroms (default: {default if default is not None else 'length-dependent'})",
        )
    ipsae_parser.add_argument("--protein-min-d0", type=float, default=1.0)
    ipsae_parser.add_argument("--all-pairs", action="store_true")
    ipsae_parser.add_argument("--group", action="append", default=[], metavar="H+L")
    ipsae_parser.add_argument("--pae-key", default="pae")
    ipsae_parser.add_argument(
        "--pae-orientation",
        choices=("aligned_scored", "scored_aligned"),
        default="aligned_scored",
        help="PAE row/column convention; default: aligned_scored",
    )
    ipsae_parser.add_argument(
        "--output", type=Path, help="New JSON file (default: stdout); never overwrites"
    )
    args = parser.parse_args(argv)

    if args.command == "ipsae2":
        from zevals.interfaces import compute_ipsae2

        try:
            result = compute_ipsae2(
                args.structure,
                args.pae,
                args.confidence,
                pae_cutoff=args.pae_cutoff,
                contact_cutoff=args.contact_cutoff,
                d0_by_type={
                    kind: getattr(args, f"{kind}_d0")
                    for kind in (
                        "protein",
                        "rna",
                        "dna",
                        "nucleic_acid",
                        "ligand",
                        "ion",
                    )
                },
                protein_min_d0=args.protein_min_d0,
                all_pairs=args.all_pairs,
                groups=args.group,
                pae_key=args.pae_key,
                pae_orientation=args.pae_orientation,
            )
            payload = json.dumps(result.to_dict(), indent=2, allow_nan=False) + "\n"
            if args.output is None:
                print(payload, end="")
            else:
                with args.output.open("x") as stream:
                    stream.write(payload)
        except (ImportError, ValueError, RuntimeError, OSError) as exc:
            parser.error(str(exc))
        return

    if args.command == "setup":
        from zevals.setup import build_database, download_checkpoint, install

        if args.build_db and not args.db_dir:
            parser.error("--build-db requires --db-dir")

        tools = args.tools.split(",") if args.tools else None
        install(tools=tools, install_dir=args.install_dir, force=args.force)

        if args.build_db:
            db_path = build_database(args.build_db, args.db_dir, force=args.force)
            print(f"FoldSeek database ready — set target_db to: {db_path}")

        if args.checkpoints:
            for name in args.checkpoints.split(","):
                path = download_checkpoint(
                    name, output_dir=args.checkpoint_dir, force=args.force
                )
                print(f"Checkpoint {name!r} ready at: {path}")
        return

    if args.command == "evaluate":
        samples_dirs = dict(_split_kv(m, sep="=") for m in args.modality)
        ground_truth_dirs = dict(
            _split_kv(ground_truth, sep="=") for ground_truth in args.ground_truth
        )

        modality_overrides: dict[str, list[str]] = {}
        for raw in args.override:
            modality, override = _split_kv(raw, sep=":")
            modality_overrides.setdefault(modality, []).append(override)

        suite = ZevalSuite(
            modality_overrides=modality_overrides, results_dir=args.results_dir
        )
        if ground_truth_dirs:
            suite.evaluate(samples_dirs, ground_truth_dirs=ground_truth_dirs)
        else:
            suite.evaluate(samples_dirs)
        return

    if args.command == "evaluate-rna-tasks":
        from hydra import compose, initialize_config_dir
        from hydra.utils import instantiate

        from zevals.pipeline.suite import _resolve_config_dir
        from zevals.rna.tasks import load_rna_task_manifest
        from zevals.utils.reporting import print_categorized_report

        with initialize_config_dir(
            config_dir=str(_resolve_config_dir()), version_base=None
        ):
            config = compose(config_name="rna_tasks", overrides=args.override)
        pipeline = instantiate(config.pipeline)
        results = pipeline.run(load_rna_task_manifest(args.manifest))
        results_dir = Path(args.results_dir)
        results_dir.mkdir(parents=True, exist_ok=True)
        (results_dir / "results.json").write_text(
            json.dumps(results.aggregate, indent=2, sort_keys=True) + "\n"
        )
        (results_dir / "per_sample.json").write_text(
            json.dumps(results.per_sample, indent=2, sort_keys=True) + "\n"
        )
        (results_dir / "metric_status.json").write_text(
            json.dumps(results.metadata, indent=2, sort_keys=True) + "\n"
        )
        print_categorized_report(results.aggregate, title="Zatom2N RNA task evaluation")
        return


def _split_kv(raw: str, sep: str) -> tuple[str, str]:
    if sep not in raw:
        raise ValueError(f"Expected '{sep}' in {raw!r}")
    key, value = raw.split(sep, 1)
    return key, value


if __name__ == "__main__":
    main(sys.argv[1:])
