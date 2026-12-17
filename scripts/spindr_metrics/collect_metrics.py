#!/usr/bin/env python3
"""Collect completed SPINDR cofold records into reproducible metric tables.

This reads cached per_sample JSONs and structures; it runs no folding oracle.
Checkpoint selection remains in evaluate_spindr_ligand_binder.py aggregate-sweep.
"""

import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from pathlib import Path


def sha(path):
    with Path(path).open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def finite(value):
    return value is not None and math.isfinite(float(value))


def mean(values):
    values = [float(v) for v in values if finite(v)]
    return sum(values) / len(values) if values else None


def write_csv(path, rows):
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def collect_cohort(model, method, step, directory, manifest, nseq):
    """Reject missing/duplicate candidates and preserve failed-score denominators."""
    if method not in ("Direct", "LigandMPNN"):
        raise ValueError(f"Unknown method: {method}")
    directory = Path(directory).resolve()
    paths = {p.stem: p for p in (directory / "per_sample").glob("*.json")}
    if set(paths) != set(manifest):
        raise ValueError(f"Incomplete or unexpected sample IDs: {directory}")
    summary = json.loads((directory / "summary.json").read_text())
    if summary["n_samples"] != len(manifest):
        raise ValueError(f"Summary backbone count mismatch: {directory}")
    candidates, backbones = [], []
    for key in sorted(manifest):
        path = paths[key]
        record = json.loads(path.read_text())
        expected = manifest[key]
        for field in ("sample_key", "target_example_id", "smiles", "protein_length"):
            if record[field] != expected[field]:
                raise ValueError(f"{path}: manifest mismatch for {field}")
        refs = record["refolds"]
        if record["num_sequences"] != nseq or sorted(
            r["seq_index"] for r in refs
        ) != list(range(nseq)):
            raise ValueError(f"{path}: incomplete or duplicated sequence budget")
        if method == "Direct" and record.get("sequence_method") != "direct_generated":
            raise ValueError(f"{path}: record is not a direct generated sequence")
        source_hash = sha(path)
        rmsds = [r["scrmsd_A"] for r in refs if finite(r.get("scrmsd_A"))]
        minimum = min(rmsds) if rmsds else None
        if minimum != record.get("min_scrmsd_A"):
            raise ValueError(f"{path}: inconsistent best protein scRMSD")
        for ref in refs:
            if len(ref["sequence"]) != int(expected["protein_length"]):
                raise ValueError(f"{path}: incorrect sequence length")
            if not Path(ref["refold_cif"]).is_file():
                raise FileNotFoundError(ref["refold_cif"])
            forward = ref.get("ipsae2_A_to_L")
            if forward != ref.get("ipsae2"):
                raise ValueError(
                    f"{path}: ipSAE2 direction is not protein A to ligand L"
                )
            candidates.append(
                dict(
                    model=model,
                    method=method,
                    optimizer_step=step,
                    sample_key=key,
                    target_example_id=expected["target_example_id"],
                    replicate_index=expected.get("replicate_index"),
                    seq_index=ref["seq_index"],
                    scrmsd_A=ref.get("scrmsd_A"),
                    native_global_iptm=ref.get("iptm"),
                    ipsae2_A_to_L=forward,
                    ipsae2_L_to_A=ref.get("ipsae2_L_to_A"),
                    ipsae2_status=ref.get("ipsae2_status"),
                    ptm=ref.get("ptm"),
                    plddt=ref.get("plddt"),
                    sequence_sha256=hashlib.sha256(
                        ref["sequence"].encode()
                    ).hexdigest(),
                    refold_cif=ref["refold_cif"],
                    source_record=str(path),
                    source_sha256=source_hash,
                )
            )
        bb = dict(
            model=model,
            method=method,
            optimizer_step=step,
            sample_key=key,
            condition_id=expected["target_example_id"],
            protein_length=expected["protein_length"],
            min_scrmsd_A=minimum,
            mean_native_global_iptm=mean(r.get("iptm") for r in refs),
            mean_ipsae2_A_to_L=mean(r.get("ipsae2_A_to_L") for r in refs),
        )
        for label, threshold in [("1_5A", 1.5), ("2_0A", 2.0)]:
            success = minimum is not None and minimum < threshold
            if record[f"designable_lt_{label}"] != success:
                raise ValueError(f"{path}: inconsistent designability flag")
            bb[f"designable_lt_{label}"] = success
        backbones.append(bb)
    cohort = dict(
        model=model,
        method=method,
        optimizer_step=step,
        status="complete",
        source_directory=str(directory),
        record_count=len(backbones),
        expected_backbones=len(manifest),
        candidate_records_present=len(candidates),
        expected_holo_cofolds=len(manifest) * nseq,
        unique_conditions=len({r["target_example_id"] for r in manifest.values()}),
        summary_sha256=sha(directory / "summary.json"),
        mean_min_scrmsd_A=mean(r["min_scrmsd_A"] for r in backbones),
        defined_min_scrmsd_backbones=sum(finite(r["min_scrmsd_A"]) for r in backbones),
    )
    for label in ("1_5A", "2_0A"):
        count = sum(r[f"designable_lt_{label}"] for r in backbones)
        cohort[f"designable_count_lt_{label}"] = count
        cohort[f"designability_lt_{label}_pct"] = 100 * count / len(backbones)
    for field in ("native_global_iptm", "ipsae2_A_to_L", "ipsae2_L_to_A", "scrmsd_A"):
        label = "all_candidate_scrmsd_A" if field == "scrmsd_A" else field
        values = [r[field] for r in candidates]
        cohort[f"mean_{label}"] = mean(values)
        cohort[f"defined_{label}_count"] = sum(finite(v) for v in values)
        cohort[f"undefined_{label}_count"] = sum(not finite(v) for v in values)
    for key in (
        "designability_lt_1_5A_pct",
        "designability_lt_2_0A_pct",
        "mean_min_scrmsd_A",
    ):
        saved = summary["protein_quality"][key]
        if saved is None or cohort[key] is None:
            same = saved is None and cohort[key] is None
        else:
            same = math.isclose(saved, cohort[key], abs_tol=1e-10, rel_tol=1e-10)
        if not same:
            raise ValueError(f"{directory}: aggregate disagrees with summary for {key}")
    # Preserve existing diversity/novelty headline measurements without rerunning tools.
    for key in ("diversity_clusters", "novelty_pct"):
        cohort[key] = summary.get("headline_metrics", {}).get(key)
    return cohort, backbones, candidates


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument(
        "--cohort",
        nargs=4,
        metavar=("MODEL", "METHOD", "STEP", "EVAL_DIR"),
        action="append",
        required=True,
    )
    parser.add_argument("--expected-backbones", type=int, default=96)
    parser.add_argument("--ligandmpnn-sequences", type=int, default=8)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    entries = json.loads(args.manifest.read_text())
    manifest = {r["sample_key"]: r for r in entries}
    if (
        len(manifest) != len(entries)
        or len(manifest) != args.expected_backbones
        or not manifest
    ):
        parser.error(
            "Manifest must have exactly the requested number of unique backbone IDs"
        )
    if args.ligandmpnn_sequences < 1:
        parser.error("Sequence budget must be positive")
    keys = [(m, a, int(s)) for m, a, s, d in args.cohort]
    if len(set(keys)) != len(keys):
        parser.error("Duplicate cohort identity")
    cohorts, backbones, candidates = [], [], []
    for model, method, step, directory in args.cohort:
        nseq = args.ligandmpnn_sequences if method == "LigandMPNN" else 1
        cc, bb, rr = collect_cohort(model, method, int(step), directory, manifest, nseq)
        cohorts.append(cc)
        backbones.extend(bb)
        candidates.extend(rr)
    args.output.mkdir(parents=True, exist_ok=True)
    for name, rows in [
        ("checkpoint_metrics.csv", cohorts),
        ("per_backbone_metrics.csv", backbones),
        ("per_candidate_metrics.csv", candidates),
    ]:
        target = args.output / name
        if target.exists():
            raise FileExistsError(f"Use a fresh output directory: {target}")
        write_csv(target, rows)
    audit = dict(
        manifest_sha256=sha(args.manifest),
        expected_backbones=args.expected_backbones,
        sequences_per_ligandmpnn_backbone=args.ligandmpnn_sequences,
        cohorts=len(cohorts),
        backbone_method_records=len(backbones),
        cofolds=len(candidates),
        sequence_methods=dict(Counter(r["method"] for r in cohorts)),
        new_oracle_calls=0,
    )
    (args.output / "collection_audit.json").write_text(
        json.dumps(audit, indent=2) + "\n"
    )
    print(json.dumps(audit))


if __name__ == "__main__":
    main()
