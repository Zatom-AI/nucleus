#!/usr/bin/env python3
"""Add one direct-sequence holo cofold to each cached SPINDR backbone.

The original eight-sequence LigandMPNN evaluation is read-only. Direct sequences
come from the generated CIF residue identities, never from reference sequences.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import tempfile
from pathlib import Path

import evaluate_spindr_ligand_binder as base
import numpy as np


def direct_sequence(cif: Path, expected_length: int) -> str:
    """Extract one canonical residue per generated protein C-alpha, in order."""
    from biotite.sequence import ProteinSequence

    arr = base.read_biotite_cif_structure(cif)
    ca = arr[(arr.atom_name == "CA") & ~arr.hetero]
    keys = list(zip(ca.chain_id.tolist(), ca.res_id.tolist(), ca.ins_code.tolist()))
    if len(ca) != expected_length or len(set(keys)) != expected_length:
        raise ValueError(f"C-alpha count/identity mismatch: {cif}")
    if len(set(ca.chain_id.tolist())) != 1:
        raise ValueError(f"Expected one generated protein chain: {cif}")
    if any(str(name) not in base.CANONICAL_RESNAMES for name in ca.res_name):
        raise ValueError(f"Noncanonical generated protein sequence: {cif}")
    return "".join(ProteinSequence.convert_letter_3to1(str(n)) for n in ca.res_name)


def protocol(args) -> dict:
    return {
        "revision": "spindr-direct-holo-v1",
        "sequence_method": "direct_generated",
        "oracle_mode": "complex",
        "model": args.esmfold2_model,
        "num_loops": args.num_loops,
        "num_sampling_steps": args.esmfold2_steps,
        "num_samples": 1,
        "seed": args.seed,
        "score_ipsae2": True,
        "ipsae2_all_pairs": True,
        "ipsae2_direction": "protein_A_to_ligand_L",
        "ipsae2_ligand_d0_A": 2.0,
        "iptm_definition": "native_global_cofold_iptm",
    }


def load_sources(args) -> list[tuple[dict, dict, dict, str]]:
    """Verify the exact complete source cohort before spending oracle compute."""
    entries = json.loads(args.manifest.read_text())
    keys = [e["sample_key"] for e in entries]
    if len(keys) != len(set(keys)) or len(keys) != args.expected_samples:
        raise ValueError("Manifest must contain exactly the expected unique sample IDs")
    source = args.source_eval_dir.resolve()
    if source == args.eval_dir.resolve():
        raise ValueError("Direct outputs must be separate from the LigandMPNN outputs")
    budget = json.loads((source / "budget_verified.json").read_text())
    if budget["backbones"] != len(keys) or budget["holo_cofolds"] != 8 * len(keys):
        raise ValueError("Source evaluation is not the completed 96 x 8 holo cohort")
    paths = {p.stem: p for p in (source / "per_sample").glob("*.json")}
    if set(paths) != set(keys):
        raise ValueError("Source sample IDs differ from the frozen manifest")
    manifest_hash = base.file_sha256(args.manifest)
    output = []
    for entry in entries:
        key = entry["sample_key"]
        row = json.loads(paths[key].read_text())
        for field in ("sample_key", "target_example_id", "smiles", "protein_length"):
            if row[field] != entry[field]:
                raise ValueError(f"Source/manifest mismatch: {key}: {field}")
        if row["num_sequences"] != 8 or len(row["refolds"]) != 8:
            raise ValueError(f"Incomplete LigandMPNN evaluation: {key}")
        marker = source / "generated_cifs" / f"inputs_{key}_0_model_0.complete.json"
        saved = json.loads(marker.read_text())
        cif = base._find_generated_cif(source / "generated_cifs", key)
        cif_hash = base.file_sha256(cif)
        if saved["cif"] != cif.name or saved["sha256"] != cif_hash:
            raise ValueError(f"Generated CIF changed: {key}")
        if Path(row["generated_cif"]).resolve() != cif.resolve():
            raise ValueError(
                f"Source record references a different generated CIF: {key}"
            )
        sequence = direct_sequence(cif, int(entry["protein_length"]))
        protein = Path(row["protein_pdb"])
        if len(base.extract_chain_ca_coords(protein)) != len(sequence):
            raise ValueError(f"Source protein extraction length mismatch: {key}")
        identity = {
            "generated_cif_sha256": cif_hash,
            "source_record_sha256": base.file_sha256(paths[key]),
            "source_protein_pdb_sha256": base.file_sha256(protein),
            "direct_sequence_sha256": hashlib.sha256(sequence.encode()).hexdigest(),
            "manifest_sha256": manifest_hash,
            "protocol": protocol(args),
        }
        output.append((entry, row, identity, sequence))
    return output


def validate_cached(path: Path, identity: dict, sequence: str) -> dict:
    """Reject changed inputs or partial oracle artifacts instead of reusing them."""
    row = json.loads(path.read_text())
    if any(row.get(k) != v for k, v in identity.items()):
        raise ValueError(f"Direct result provenance changed: {path}")
    if (
        row.get("num_sequences") != 1
        or row.get("sequence_method") != "direct_generated"
    ):
        raise ValueError(f"Wrong direct sequence budget: {path}")
    refs = row.get("refolds", [])
    if len(refs) != 1 or refs[0]["sequence"] != sequence:
        raise ValueError(f"Wrong direct sequence in result: {path}")
    ref = refs[0]
    for field in ("scrmsd_A", "iptm", "ipsae2", "ipsae2_status"):
        if field not in ref:
            raise ValueError(f"Missing {field}: {path}")
    cif = Path(ref["refold_cif"])
    if base.file_sha256(cif) != ref["refold_cif_sha256"]:
        raise ValueError(f"Direct cofold changed: {path}")
    for suffix in (".pae.json.gz", ".ipsae2.json"):
        if not cif.with_suffix(suffix).is_file():
            raise ValueError(f"Missing direct interface artifact {suffix}: {path}")
    return row


def make_record(source: dict, identity: dict, ref: dict) -> dict:
    """Keep shared backbone measurements and replace every sequence-derived score."""
    row = dict(source)
    rmsd, ipsae = ref["scrmsd_A"], ref["ipsae2"]
    row.pop("num_context_atoms_mpnn", None)
    row.update(identity)
    row.update(
        sequence_method="direct_generated",
        num_sequences=1,
        refolds=[ref],
        min_scrmsd_A=rmsd,
        best_scrmsd_plddt=ref["plddt"] if rmsd is not None else None,
        best_scrmsd_ptm=ref["ptm"] if rmsd is not None else None,
        best_scrmsd_iptm=ref["iptm"] if rmsd is not None else None,
        ipsae2_at_best_scrmsd=ipsae if rmsd is not None else None,
        max_ipsae2=ipsae,
        mean_ipsae2=ipsae,
        backbone_metrics_source="reused_same_generated_backbone",
    )
    for label, threshold in (("1_5", 1.5), ("2_0", 2.0)):
        ok = rmsd is not None and rmsd < threshold
        row[f"designable_lt_{label}A"] = ok
        row[f"n_sequences_lt_{label}A"] = int(ok)
        row[f"per_seq_success_lt_{label}A"] = float(ok)
    return row


def cmd_score(args) -> None:
    if args.num_shards < 1 or not 0 <= args.shard_index < args.num_shards:
        raise ValueError("Invalid shard configuration")
    sources = load_sources(args)[args.shard_index :: args.num_shards]
    pending = []
    for item in sources:
        path = args.eval_dir / "per_sample" / f"{item[0]['sample_key']}.json"
        if path.is_file():
            validate_cached(path, item[2], item[3])
        else:
            pending.append(item)
    if not pending:
        print("All direct sequences in this shard are complete", flush=True)
        return

    from esm.models.esmfold2 import LigandInput, ProteinInput, StructurePredictionInput
    from zevals.oracles.structure_predictors.esmfold2 import ESMFold2Predictor

    os.environ.setdefault("ESMFOLD2_SVD_RETRY", "1")
    model = os.environ.get("ESMFOLD_MODEL_NAME", args.esmfold2_model)
    predictor = ESMFold2Predictor(
        model_name=model,
        num_loops=args.num_loops,
        num_sampling_steps=args.esmfold2_steps,
        num_samples=1,
        seed=args.seed,
        device=args.device,
        score_ipsae2=True,
        ipsae2_all_pairs=True,
    )
    for i, (entry, source, identity, sequence) in enumerate(pending, 1):
        key = entry["sample_key"]
        work = args.eval_dir.resolve() / "work" / key
        work.mkdir(parents=True, exist_ok=True)
        attempt = Path(tempfile.mkdtemp(prefix="attempt-", dir=work))
        fold_seed = base.sample_seed(args.seed, f"{key}:direct", "spindr-esmfold2-v1")
        predictor.seed = fold_seed
        spi = StructurePredictionInput(
            sequences=[
                ProteinInput(id="A", sequence=sequence),
                LigandInput(id="L", smiles=entry["smiles"]),
            ]
        )
        pred = predictor.predict_complex(spi, attempt, name="direct")[0]
        pair = base.extract_pair_ipsae2(pred.extra.get("ipsae2"), "A", "L")
        forward, reverse = pair["ipsae2_12"], pair["ipsae2_21"]
        if pair.get("chn1") == "L":
            forward, reverse = reverse, forward
        ref = {
            "seq_index": 0,
            "sequence": sequence,
            "ligand_mpnn_nll": None,
            "fold_seed": fold_seed,
            "scrmsd_A": base._clean_scalar(
                base.compute_ca_scrmsd(Path(source["protein_pdb"]), pred.structure_path)
            ),
            "plddt": base._clean_scalar(pred.plddt),
            "ptm": base._clean_scalar(pred.ptm),
            "iptm": base._clean_scalar(pred.iptm),
            "ipsae2": forward,
            "ipsae2_A_to_L": forward,
            "ipsae2_L_to_A": reverse,
            "ipsae2_status": pair["status"],
            "refold_cif": str(pred.structure_path),
            "refold_cif_sha256": base.file_sha256(pred.structure_path),
        }
        result = args.eval_dir / "per_sample" / f"{key}.json"
        base.write_json_atomic(result, make_record(source, identity, ref))
        validate_cached(result, identity, sequence)
        print(
            f"[direct {args.shard_index}/{args.num_shards}] {i}/{len(pending)} "
            f"{key}: scRMSD={ref['scrmsd_A']} ipTM={ref['iptm']} ipSAE2={forward}",
            flush=True,
        )


def interface_summary(records: list[dict]) -> dict:
    """Distinguish all-candidate means from selection by lowest protein scRMSD."""
    refs = [ref for r in records for ref in r["refolds"]]
    result = {"n_backbones": len(records), "n_holo_cofolds": len(refs)}
    for metric in ("iptm", "ipsae2", "ipsae2_A_to_L", "ipsae2_L_to_A"):
        vals = [r[metric] for r in refs if r.get(metric) is not None]
        selected = []
        maxima = []
        for record in records:
            candidates = [r for r in record["refolds"] if r.get("scrmsd_A") is not None]
            if candidates:
                value = min(candidates, key=lambda r: r["scrmsd_A"]).get(metric)
                if value is not None:
                    selected.append(value)
            available = [
                r[metric] for r in record["refolds"] if r.get(metric) is not None
            ]
            if available:
                maxima.append(max(available))
        result[metric] = {
            "n_defined": len(vals),
            "n_undefined": len(refs) - len(vals),
            "mean_all_candidates": float(np.mean(vals)) if vals else None,
            "n_defined_at_best_scrmsd": len(selected),
            "mean_at_best_scrmsd": float(np.mean(selected)) if selected else None,
            "mean_max_per_backbone": float(np.mean(maxima)) if maxima else None,
        }
    return result


def cmd_aggregate(args) -> None:
    sources = load_sources(args)
    paths = {p.stem: p for p in (args.eval_dir / "per_sample").glob("*.json")}
    if set(paths) != {item[0]["sample_key"] for item in sources}:
        raise ValueError("Direct result sample IDs do not match source cohort")
    direct = [
        validate_cached(paths[e["sample_key"]], identity, seq)
        for e, _, identity, seq in sources
    ]
    summary = base.aggregate_eval_directory(
        args.eval_dir.resolve(),
        spindr_data_dir=args.spindr_data_dir,
        tmalign_bin=base._resolve_tmalign_binary(args.tmalign_bin),
        tmalign_workers=args.tmalign_workers,
        expected_samples=args.expected_samples,
    )
    # The reused aggregator's historical key assumes eight redesigns.
    value = summary["interaction_quality"].pop("ipsae2_mean_max_of_8")
    summary["interaction_quality"]["ipsae2_mean_direct"] = value
    summary["sequence_method"] = "direct_generated"
    summary["protocol"] = protocol(args)
    summary["interface_metrics"] = interface_summary(direct)
    summary["headline_metrics"]["iptm"] = summary["interface_metrics"]["iptm"][
        "mean_all_candidates"
    ]
    base.write_json_atomic(args.eval_dir / "summary.json", summary)
    lm = json.loads((args.source_eval_dir / "summary.json").read_text())
    lm["sequence_method"] = "ligandmpnn"
    lm["interface_metrics"] = interface_summary([item[1] for item in sources])
    lm["headline_metrics"]["iptm"] = lm["interface_metrics"]["iptm"][
        "mean_at_best_scrmsd"
    ]
    combined = {
        "source_eval_dir": str(args.source_eval_dir.resolve()),
        "n_paired_backbones": len(sources),
        "total_holo_cofolds": len(sources) * 9,
        "direct_generated": summary,
        "ligandmpnn": lm,
    }
    base.write_json_atomic(args.eval_dir / "comparison_summary.json", combined)
    with (args.eval_dir / "comparison_metrics.csv").open("w", newline="") as handle:
        rows = []
        for method, result in (("direct_generated", summary), ("ligandmpnn", lm)):
            rows.append(
                {
                    "sequence_method": method,
                    **result["headline_metrics"],
                    "iptm_mean_all_candidates": result["interface_metrics"]["iptm"][
                        "mean_all_candidates"
                    ],
                    "ipsae2_mean_all_candidates": result["interface_metrics"]["ipsae2"][
                        "mean_all_candidates"
                    ],
                }
            )
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(
        json.dumps({"paired_backbones": len(sources), "holo_cofolds": len(sources) * 9})
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("score", "aggregate", "validate-source"))
    parser.add_argument("--source-eval-dir", type=Path, required=True)
    parser.add_argument("--eval-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--expected-samples", type=int, default=96)
    parser.add_argument("--esmfold2-model", default="biohub/ESMFold2-Fast")
    parser.add_argument("--num-loops", type=int, default=3)
    parser.add_argument("--esmfold2-steps", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--spindr-data-dir", type=Path)
    parser.add_argument("--tmalign-bin")
    parser.add_argument("--tmalign-workers", type=int, default=16)
    args = parser.parse_args()
    if args.command == "score":
        cmd_score(args)
    elif args.command == "aggregate":
        if args.spindr_data_dir is None:
            parser.error("aggregate requires --spindr-data-dir")
        cmd_aggregate(args)
    else:
        sources = load_sources(args)
        print(
            json.dumps(
                {
                    "backbones": len(sources),
                    "direct_holo_cofolds": len(sources),
                    "reused_ligandmpnn_holo_cofolds": 8 * len(sources),
                    "total_holo_cofolds": 9 * len(sources),
                }
            )
        )


if __name__ == "__main__":
    main()
