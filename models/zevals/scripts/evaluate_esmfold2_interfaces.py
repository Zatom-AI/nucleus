"""Evaluate sequence/ligand manifest entries with ESMFold2 PAE and ipSAE2.

Each entry supplies id, sequence, ligand_smiles and seed. Shards reuse one model
per GPU; outputs contain the full PAE, per-pair scores and one result JSON per
case. This evaluates refolded complexes, not the original generated ligand pose.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model-name", default="biohub/ESMFold2-Fast")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--num-loops", type=int, default=3)
    parser.add_argument("--num-sampling-steps", type=int, default=50)
    parser.add_argument("--check-native-parity", action="store_true")
    parser.add_argument(
        "--check-native-repeatability",
        action="store_true",
        help="Record two export-disabled repeats of the first case separately",
    )
    parser.add_argument(
        "--wandb-run-id", help="Optional separate evaluation run in zatom/zatom2"
    )
    args = parser.parse_args()
    if not 0 <= args.shard_index < args.num_shards:
        parser.error("shard-index must be in [0, num-shards)")
    entries = json.loads(args.manifest.read_text())
    ids = [entry["id"] for entry in entries]
    if len(set(ids)) != len(ids) or any(
        Path(i).name != i or i in ("", ".", "..") for i in ids
    ):
        parser.error("Manifest IDs must be unique simple directory names")
    cases = entries[args.shard_index :: args.num_shards]
    if not cases:
        parser.error("No cases assigned to this shard")

    import numpy as np
    from esm.models.esmfold2 import (
        ESMFold2InputBuilder,
        LigandInput,
        ProteinInput,
        StructurePredictionInput,
    )
    from rdkit import Chem

    from zevals.oracles.structure_predictors.esmfold2 import ESMFold2Predictor

    class RejectUninitializedWeights(logging.Filter):
        def filter(self, record):
            if "newly initialized" in record.getMessage().lower():
                raise RuntimeError(
                    "Oracle checkpoint/runtime mismatch: " + record.getMessage()
                )
            return True

    logging.getLogger("transformers.modeling_utils").addFilter(
        RejectUninitializedWeights()
    )
    args.output_dir.mkdir(parents=True, exist_ok=True)
    predictor = ESMFold2Predictor(
        model_name=args.model_name,
        device="cuda:0",
        num_loops=args.num_loops,
        num_sampling_steps=args.num_sampling_steps,
        score_ipsae2=True,
        ipsae2_all_pairs=True,
    )
    manifest_hash = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
    protocol = {
        "model_name": args.model_name,
        "model_revision": predictor.model_revision,
        "esmc_model_name": predictor.esmc_model_name,
        "num_loops": args.num_loops,
        "num_sampling_steps": args.num_sampling_steps,
        "ipsae2_all_pairs": True,
        "check_native_parity": args.check_native_parity,
        "check_native_repeatability": args.check_native_repeatability,
    }
    wb = None
    if args.wandb_run_id:
        import wandb

        wb = wandb.init(
            entity="zatom",
            project="zatom2",
            id=args.wandb_run_id,
            name=args.wandb_run_id,
            resume="allow",
            job_type="ipsae2-evaluation",
            dir=str(args.output_dir),
            config={
                "manifest_sha256": manifest_hash,
                "cases": len(cases),
                "num_loops": args.num_loops,
                "num_sampling_steps": args.num_sampling_steps,
                "ipsae2_all_pairs": True,
                "model_name": args.model_name,
            },
        )
    records = []
    succeeded = False
    try:
        if args.check_native_parity:
            predictor._get_model()

            class VerifyDecode(type(predictor._builder)):
                def decode(self, output, features, chain_infos, **kwargs):
                    # Compare two decoders of one forward pass. Repeating a
                    # stochastic CUDA fold is a different reproducibility test.
                    native = ESMFold2InputBuilder.decode(
                        self, output, features, chain_infos, **kwargs
                    )
                    captured = super().decode(output, features, chain_infos, **kwargs)
                    import torch

                    identical = (
                        native.complex.to_mmcif() == captured.complex.to_mmcif()
                        and native.iptm == captured.iptm
                        and native.ptm == captured.ptm
                        and torch.equal(native.pae, captured.pae)
                        and torch.equal(native.plddt, captured.plddt)
                    )
                    if not identical:
                        raise ValueError(
                            "PAE capture changed native decoding of the same forward pass"
                        )
                    self.native_decode_parity = {
                        "same_forward_pass": True,
                        "cif_identical": True,
                        "pae_identical": True,
                        "plddt_identical": True,
                        "iptm_identical": True,
                        "ptm_identical": True,
                    }
                    return captured

            predictor._builder = VerifyDecode()
        for index, case in enumerate(cases):
            directory = args.output_dir / case["id"]
            result_path = directory / "result.json"
            if result_path.exists():
                saved = json.loads(result_path.read_text())
                if (
                    saved["manifest_sha256"] != manifest_hash
                    or saved.get("protocol") != protocol
                ):
                    raise ValueError(
                        "Existing result belongs to a different manifest or evaluation protocol"
                    )
                records.append(saved)
                continue
            # Preserve partial attempts; never replace a previously exported CIF/PAE.
            attempt = 0
            while (directory / f"attempt-{attempt}").exists():
                attempt += 1
            output = directory / f"attempt-{attempt}"
            predictor.seed = int(case["seed"])
            spi = StructurePredictionInput(
                sequences=[
                    ProteinInput(id="A", sequence=case["sequence"]),
                    LigandInput(id="L", smiles=case["ligand_smiles"]),
                ]
            )
            prediction = predictor.predict_complex(spi, output)[0]
            with gzip.open(prediction.extra["pae_path"], "rt") as stream:
                pae_data = json.load(stream)
            matrix = np.asarray(pae_data["pae"], dtype=float)
            chain_map = prediction.extra["chain_id_map"]
            chains = np.asarray(pae_data["token_chain_ids"])
            protein = chains == chain_map["A"]
            ligand = chains == chain_map["L"]
            if (
                protein.sum() != len(case["sequence"])
                or ligand.sum()
                != Chem.MolFromSmiles(case["ligand_smiles"]).GetNumHeavyAtoms()
            ):
                raise ValueError(
                    "PAE token counts do not match sequence/ligand chemistry"
                )
            frames = protein & np.asarray(pae_data["token_has_frame"], dtype=bool)
            pair = next(
                row
                for row in prediction.extra["ipsae2"]["pairs"]
                if {row["chn1"], row["chn2"]} == {chain_map["A"], chain_map["L"]}
            )
            # Independent analytic check for the protein-aligned ligand score.
            expected = float(
                (1 / (1 + (matrix[np.ix_(frames, ligand)] / 2) ** 2)).mean(axis=1).max()
            )
            if pair["ipsae2"] is None or abs(expected - pair["ipsae2"]) > 1e-12:
                raise ValueError(
                    "ipSAE2 disagrees with independent protein-to-ligand calculation"
                )
            row = {
                "case": case,
                "manifest_sha256": manifest_hash,
                "protocol": protocol,
                "structure_path": str(prediction.structure_path),
                "pae_path": str(prediction.extra["pae_path"]),
                "ipsae2_path": str(prediction.extra["ipsae2_path"]),
                "native_iptm": prediction.iptm,
                "ipsae2": pair["ipsae2"],
                "interface": pair,
                "pae_shape": list(matrix.shape),
                "protein_tokens": int(protein.sum()),
                "ligand_tokens": int(ligand.sum()),
                "analytic_error": abs(expected - pair["ipsae2"]),
                "pae_orientation": pae_data["pae_orientation"],
            }
            if args.check_native_parity:
                row["native_decode_parity"] = predictor._builder.native_decode_parity
            if args.check_native_repeatability and index == 0:
                capturing_builder = predictor._builder
                try:
                    predictor._builder = ESMFold2InputBuilder()
                    predictor.write_pae = predictor.score_ipsae2 = False
                    repeats = [
                        predictor.predict_complex(spi, output / f"native_repeat_{i}")[0]
                        for i in range(2)
                    ]
                finally:
                    predictor._builder = capturing_builder
                    predictor.write_pae = predictor.score_ipsae2 = True
                row["native_repeatability"] = {
                    "export_disabled": True,
                    "cif_identical": repeats[0].structure_path.read_bytes()
                    == repeats[1].structure_path.read_bytes(),
                    "iptm": [r.iptm for r in repeats],
                    "iptm_absolute_difference": abs(repeats[0].iptm - repeats[1].iptm),
                }
            directory.mkdir(parents=True, exist_ok=True)
            with result_path.open("x") as stream:
                json.dump(row, stream, indent=2, allow_nan=False)
                stream.write("\n")
            records.append(row)
            print(
                json.dumps(
                    {
                        "id": case["id"],
                        "ipsae2": row["ipsae2"],
                        "native_iptm": row["native_iptm"],
                        "pae_shape": row["pae_shape"],
                        "analytic_error": row["analytic_error"],
                    }
                ),
                flush=True,
            )
            if wb:
                wb.log(
                    {
                        "case_index": index,
                        "interface/ipsae2": row["ipsae2"],
                        "interface/native_iptm": row["native_iptm"],
                        "validation/analytic_error": row["analytic_error"],
                    }
                )
        summary = {
            "completed": len(records),
            "expected": len(cases),
            "manifest_sha256": manifest_hash,
            "max_analytic_error": max(r["analytic_error"] for r in records),
            "records": records,
        }
        (args.output_dir / f"shard-{args.shard_index}.json").write_text(
            json.dumps(summary, indent=2, allow_nan=False) + "\n"
        )
        succeeded = True
    finally:
        if wb:
            wb.finish(exit_code=0 if succeeded else 1)


if __name__ == "__main__":
    main()
