#!/usr/bin/env python3
"""Validate the frozen96-backbone protocol and write completion markers."""

import argparse
import datetime
import hashlib
import json
import os
import re
from pathlib import Path

CHECK_ONLY = False


def utc():
    return datetime.datetime.now(datetime.timezone.utc).isoformat()


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def write(path, payload):
    if CHECK_ONLY:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + f".tmp.{os.getpid()}")
    temp.write_text(json.dumps(payload, indent=2) + "\n")
    temp.replace(path)


def validate_ligandmpnn(output, ids):
    summary = json.loads((output / "summary.json").read_text())
    assert summary["n_samples"] == 96
    records = [
        json.loads(p.read_text()) for p in (output / "per_sample").glob("*.json")
    ]
    assert len(records) == 96
    assert {r["sample_key"] for r in records} == set(ids)
    assert all((r["num_sequences"] == len(r["refolds"]) == 8 for r in records))
    assert all((r["num_context_atoms_mpnn"] > 0 for r in records))
    assert summary["protein_quality"]["n_designable"] == sum(
        (bool(r["designable_lt_1_5A"]) for r in records)
    ), "Novelty omitted a designable sample"
    for row in records:
        assert {r["seq_index"] for r in row["refolds"]} == set(range(8))
        for prediction in row["refolds"]:
            assert "scrmsd_A" in prediction and "ipsae2_status" in prediction
            assert Path(prediction["refold_cif"]).is_file()
        marker = (
            output
            / "generated_cifs"
            / f"inputs_{row['sample_key']}_0_model_0.complete.json"
        )
        saved = json.loads(marker.read_text())
        assert sha(output / "generated_cifs" / saved["cif"]) == saved["sha256"]
    result = {
        "verified_utc": utc(),
        "backbones": 96,
        "sequences": 768,
        "holo_cofolds": 768,
        "direct_refolds": 0,
        "protein_only_refolds": 0,
    }
    write(output / "budget_verified.json", result)
    return result


def validate_direct(output, ids):
    summary = json.loads((output / "summary.json").read_text())
    assert summary["n_samples"] == 96
    records = [
        json.loads(p.read_text()) for p in (output / "per_sample").glob("*.json")
    ]
    assert len(records) == 96 and {row["sample_key"] for row in records} == set(ids)
    for row in records:
        assert row["sequence_method"] == "direct_generated"
        assert row["num_sequences"] == len(row["refolds"]) == 1
        for key in (
            "generated_cif_sha256",
            "source_record_sha256",
            "direct_sequence_sha256",
        ):
            assert len(row[key]) == 64
        assert sha(Path(row["generated_cif"])) == row["generated_cif_sha256"]
        pred = row["refolds"][0]
        assert all(
            (key in pred for key in ("scrmsd_A", "iptm", "ipsae2", "ipsae2_status"))
        )
        assert Path(pred["refold_cif"]).is_file()
        assert Path(pred["refold_cif"]).with_suffix(".pae.json.gz").is_file()
        assert Path(pred["refold_cif"]).with_suffix(".ipsae2.json").is_file()
    assert (output / "comparison_summary.json").is_file()
    assert (output / "comparison_metrics.csv").is_file()
    result = {
        "verified_utc": utc(),
        "backbones_reused": 96,
        "new_backbones": 0,
        "direct_sequences": 96,
        "direct_holo_cofolds": 96,
        "new_mpnn_designs": 0,
        "protein_only_refolds": 0,
        "sequence_method": "direct_generated",
    }
    write(output / "budget_verified.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    sub = p.add_subparsers(dest="command", required=True)
    c = sub.add_parser("checkpoint")
    c.add_argument("--checkpoint", type=Path, required=True)
    c.add_argument("--output", type=Path, required=True)
    c = sub.add_parser("cohort")
    c.add_argument("--method", choices=["ligandmpnn", "direct"], required=True)
    c.add_argument("--eval-dir", type=Path, required=True)
    c.add_argument("--manifest", type=Path, required=True)
    c.add_argument("--check-only", action="store_true")
    a = p.parse_args()
    if a.command == "checkpoint":
        import torch

        checkpoint = a.checkpoint.resolve()
        state = torch.load(
            checkpoint, map_location="cpu", mmap=True, weights_only=False
        )
        step = int(state["global_step"])
        filename_match = re.fullmatch(r"step-(\d+)", checkpoint.stem)
        if filename_match:
            assert step == int(filename_match[1])
        write(
            a.output,
            {
                "global_step": step,
                "checkpoint_kind": state.get("checkpoint_kind"),
                "current_epoch": int(state["current_epoch"]),
                "path": str(checkpoint),
                "size": checkpoint.stat().st_size,
                "sha256": sha(checkpoint),
                "checked_utc": utc(),
            },
        )
    else:
        CHECK_ONLY = a.check_only
        entries = json.loads(a.manifest.read_text())
        ids = [x["sample_key"] for x in entries]
        assert len(ids) == len(set(ids)) == 96
        globals()["validate_" + a.method](a.eval_dir, ids)
        print(
            json.dumps(
                {
                    "validated": a.method,
                    "backbones": 96,
                    "check_only": CHECK_ONLY,
                    "directory": str(a.eval_dir),
                }
            )
        )
