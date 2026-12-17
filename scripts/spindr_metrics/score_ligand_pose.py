#!/usr/bin/env python3
"""Score cached SPINDR ligand poses without folding or separately aligning ligands.

Reference: ligand motif in the original generated CIF. Protein alignment uses
the original scorer's protein.pdb and cofold C-alpha atoms. Exact heavy-atom
graph isomorphisms preserve bond order, formal charge, isotopes and stereochemistry.
No resonance/tautomer normalization is performed. The ESMFold2 canonical atom
names are reconstructed from the recorded input SMILES, not guessed from geometry.
"""

import argparse
import csv
import functools
import hashlib
import json
import os
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import gemmi
import numpy as np
from rdkit import Chem, rdBase

VERSION = "spindr-ligand-pose-v1"


def finite(value):
    """Whether a numeric CSV/JSON value is defined and finite."""
    try:
        return bool(np.isfinite(float(value)))
    except (TypeError, ValueError):
        return False


def validate_layout(rows, backbones, cohorts, expected_backbones, sequences):
    """Require complete, unique candidate sets for every declared cohort."""
    groups = defaultdict(list)
    for row in rows:
        key = tuple(row[k] for k in ("model", "method", "optimizer_step", "sample_key"))
        groups[key].append(row)
    bb_keys = [
        tuple(r[k] for k in ("model", "method", "optimizer_step", "sample_key"))
        for r in backbones
    ]
    cohort_keys = [
        tuple(r[k] for k in ("model", "method", "optimizer_step")) for r in cohorts
    ]
    if not groups or len(set(bb_keys)) != len(bb_keys) or set(bb_keys) != set(groups):
        raise ValueError("Candidate and backbone tables must have matching unique keys")
    if len(set(cohort_keys)) != len(cohort_keys) or set(cohort_keys) != {
        k[:3] for k in groups
    }:
        raise ValueError(
            "Checkpoint and backbone tables must have matching unique cohorts"
        )
    for key, candidates in groups.items():
        if key[1] not in ("LigandMPNN", "Direct"):
            raise ValueError(f"Unknown sequence method: {key[1]}")
        n = sequences if key[1] == "LigandMPNN" else 1
        if sorted(int(r["seq_index"]) for r in candidates) != list(range(n)):
            raise ValueError(f"Incomplete or duplicate candidate indices: {key}")
        if len({r["source_record"] for r in candidates}) != 1:
            raise ValueError(f"Candidates reference different backbone records: {key}")
    for cohort in cohort_keys:
        if sum(k[:3] == cohort for k in groups) != expected_backbones:
            raise ValueError(f"Unexpected backbone count in cohort: {cohort}")
    return groups


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + f".tmp-{os.getpid()}")
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n")
    tmp.replace(path)


def write_csv(path, rows):
    path = Path(path)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    tmp.replace(path)


def read_csv(path):
    with Path(path).open() as f:
        return list(csv.DictReader(f))


def kabsch(mobile, reference):
    mobile, reference = np.asarray(mobile, float), np.asarray(reference, float)
    if (
        mobile.shape != reference.shape
        or len(mobile) < 3
        or not np.isfinite([mobile, reference]).all()
    ):
        raise ValueError("Protein C-alpha count/coordinates invalid")
    p, q = mobile - mobile.mean(0), reference - reference.mean(0)
    if min(np.linalg.matrix_rank(p), np.linalg.matrix_rank(q)) < 2:
        raise ValueError("Protein alignment is geometrically underdetermined")
    u, _, vt = np.linalg.svd(p.T @ q)
    sign = 1 if np.linalg.det(vt.T @ u.T) >= 0 else -1
    rotation = vt.T @ np.diag([1, 1, sign]) @ u.T
    translation = reference.mean(0) - mobile.mean(0) @ rotation.T
    aligned = mobile @ rotation.T + translation
    return (
        rotation,
        translation,
        float(np.sqrt(np.mean(np.sum((aligned - reference) ** 2, axis=1)))),
    )


def pose_rmsd(predicted, reference, matches):
    """Coordinates already in the protein-aligned frame. No ligand superposition."""
    sq = np.mean(
        np.sum((np.asarray(predicted)[matches] - reference[None, :, :]) ** 2, axis=2),
        axis=1,
    )
    best = int(np.argmin(sq))
    return float(np.sqrt(sq[best])), best


def cif_atoms(path):
    block = gemmi.cif.read_file(str(path)).sole_block()
    tab = block.find(
        "_atom_site.",
        [
            "group_PDB",
            "label_asym_id",
            "label_comp_id",
            "label_atom_id",
            "type_symbol",
            "Cartn_x",
            "Cartn_y",
            "Cartn_z",
            "label_seq_id",
            "pdbx_PDB_model_num",
        ],
    )
    if not tab:
        raise ValueError(f"Incomplete atom_site columns: {path}")
    rows = [[gemmi.cif.as_string(x) for x in row] for row in tab if row[9] == "1"]
    # Match Biotite's float32 coordinate storage used by the existing scorer.
    coords = np.array(
        [[float(x) for x in row[5:8]] for row in rows], dtype=np.float32
    ).astype(float)
    meta = np.array([[*row[:5], row[8]] for row in rows])
    meta[:, 4] = np.char.upper(meta[:, 4])
    if not np.isfinite(coords).all():
        raise ValueError("Nonfinite CIF coordinates")
    return meta, coords


def pdb_ca(path):
    coords, ids = [], []
    for line in Path(path).read_text().splitlines():
        if (
            line.startswith("ATOM  ")
            and line[12:16].strip() == "CA"
            and line[21:22] == "A"
            and line[16:17].strip() in ("", "A", "1")
        ):
            rid = line[22:27]
            if rid not in ids:
                ids.append(rid)
                coords.append(
                    [float(line[30:38]), float(line[38:46]), float(line[46:54])]
                )
    return np.array(coords, dtype=float)


@functools.lru_cache(maxsize=128)
def smiles_info(smiles):
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise ValueError("Invalid input SMILES")
    # Exact naming rule in pinned esm/models/esmfold2/prepare_input.py.
    hydrogens = Chem.AddHs(mol)
    ranks = Chem.CanonicalRankAtoms(hydrogens)
    for atom, rank in zip(hydrogens.GetAtoms(), ranks):
        atom.SetProp("pose_atom_name", atom.GetSymbol().upper() + str(rank + 1))
    heavy = Chem.RemoveHs(hydrogens)
    return heavy, [a.GetProp("pose_atom_name") for a in heavy.GetAtoms()]


def reference_data(record):
    sdf = Chem.SDMolSupplier(record["ligand_sdf"], removeHs=True, sanitize=True)[0]
    if sdf is None:
        raise ValueError("Invalid reference ligand SDF")
    pred_mol, pred_names = smiles_info(record["smiles"])
    if Chem.MolToSmiles(sdf) != Chem.MolToSmiles(pred_mol):
        raise ValueError("Reference SDF and cofold SMILES chemistry differ")
    matches = pred_mol.GetSubstructMatches(
        sdf, uniquify=False, useChirality=True, maxMatches=100001
    )
    if (
        not matches
        or len(matches) >= 100001
        or sdf.GetNumAtoms() != pred_mol.GetNumAtoms()
    ):
        raise ValueError("Missing/truncated/nonbijective ligand mappings")
    matches = np.asarray(matches, dtype=int)
    n = sdf.GetNumAtoms()
    if any(len(set(m)) != n for m in matches):
        raise ValueError("Ligand mapping is not bijective")
    meta, coords = cif_atoms(record["generated_cif"])
    ligand = meta[:, 2] == "LA0"
    lm, lc = meta[ligand], coords[ligand]
    counts, gen_names = Counter(), []
    for atom in sdf.GetAtoms():
        counts[atom.GetSymbol()] += 1
        gen_names.append(f"{atom.GetSymbol()}{counts[atom.GetSymbol()]}")
    if len(lm) != n or len(set(lm[:, 3])) != n or set(gen_names) != set(lm[:, 3]):
        raise ValueError(
            "Generated ligand atom names/count do not match the reference SDF"
        )
    idx = {name: i for i, name in enumerate(lm[:, 3])}
    order = [idx[name] for name in gen_names]
    elements = [a.GetSymbol().upper() for a in sdf.GetAtoms()]
    if list(lm[order, 4]) != elements:
        raise ValueError("Generated ligand element mismatch")
    ref_lig = lc[order]
    ref_ca = pdb_ca(record["protein_pdb"])
    generated_ca = coords[(~ligand) & (meta[:, 3] == "CA")]
    if (
        ref_ca.shape != generated_ca.shape
        or np.max(np.abs(ref_ca - generated_ca)) > 0.001
    ):
        raise ValueError("Protein PDB and generated CIF frames differ")
    motif_error = float(
        np.sqrt(
            np.mean(np.sum((sdf.GetConformer().GetPositions() - ref_lig) ** 2, axis=1))
        )
    )
    if abs(motif_error - float(record["ligand_motif_rmsd_A"])) > 0.0002:
        raise ValueError(
            "Prepared SDF / generated motif deviation fails original extraction check"
        )
    return (
        ref_ca,
        ref_lig,
        pred_names,
        [a.GetSymbol().upper() for a in pred_mol.GetAtoms()],
        matches,
        motif_error,
    )


def score_group(task):
    rows, output, code_hash = task
    first = rows[0]
    key = f"{first['model']}/{first['method']}/step-{int(first['optimizer_step']):08d}/{first['sample_key']}"
    cache = Path(output) / "records" / f"{key}.json"
    if cache.exists():
        prev = json.loads(cache.read_text())
        if (
            prev["code_sha256"] == code_hash
            and prev["source_sha256"] == first["source_sha256"]
        ):
            if sha(first["source_record"]) != first["source_sha256"]:
                raise ValueError(f"Cached source record changed: {cache}")
            if len(prev["rows"]) != len(rows):
                raise ValueError(f"Cached candidate count changed: {cache}")
            for old, new in zip(prev["rows"], rows):
                if any(old[k] != v for k, v in new.items()):
                    raise ValueError(f"Cached candidate metadata changed: {cache}")
                if (
                    old["ligand_pose_status"] != "ok"
                    or sha(old["refold_cif"]) != old["refold_cif_sha256"]
                ):
                    raise ValueError(f"Cached prediction failed or changed: {cache}")
            for item in prev["input_files"]:
                if sha(item["path"]) != item["sha256"]:
                    raise ValueError(f'Cached reference input changed: {item["path"]}')
            return prev
        raise ValueError(f"Incompatible cached metric: {cache}")
    record_path = Path(first["source_record"])
    if sha(record_path) != first["source_sha256"]:
        raise ValueError(f"Source record changed: {record_path}")
    record = json.loads(record_path.read_text())
    result = dict(
        key=key,
        code_sha256=code_hash,
        source_sha256=first["source_sha256"],
        rows=[],
        input_files=[],
    )
    try:
        ref_ca, ref_lig, names, elements, matches, motif_error = reference_data(record)
        for k in ["generated_cif", "protein_pdb", "ligand_sdf"]:
            p = Path(record[k])
            result["input_files"].append(
                dict(role=k, path=str(p), sha256=sha(p), bytes=p.stat().st_size)
            )
        for row in rows:
            new = dict(row)
            try:
                refold = next(
                    r
                    for r in record["refolds"]
                    if int(r["seq_index"]) == int(row["seq_index"])
                )
                if (
                    refold["refold_cif"] != row["refold_cif"]
                    or abs(float(row["scrmsd_A"]) - refold["scrmsd_A"]) > 1e-10
                ):
                    raise ValueError("Candidate CSV and source record differ")
                if (
                    hashlib.sha256(refold["sequence"].encode()).hexdigest()
                    != row["sequence_sha256"]
                ):
                    raise ValueError("Candidate sequence hash mismatch")
                meta, coords = cif_atoms(row["refold_cif"])
                ca_mask = (
                    (meta[:, 0] == "ATOM") & (meta[:, 1] == "A") & (meta[:, 3] == "CA")
                )
                ca_ids = meta[ca_mask, 5].astype(int)
                if list(ca_ids) != list(range(1, len(ref_ca) + 1)):
                    raise ValueError("Protein residue correspondence is not one-to-one")
                rotation, translation, protein_rmsd = kabsch(coords[ca_mask], ref_ca)
                delta = abs(protein_rmsd - float(row["scrmsd_A"]))
                if delta > 1e-6:
                    raise ValueError(f"Recomputed protein scRMSD differs: {delta}")
                lm, lc = meta[meta[:, 1] == "L"], coords[meta[:, 1] == "L"]
                if (
                    len(lm) != len(names)
                    or len(set(lm[:, 3])) != len(names)
                    or set(lm[:, 3]) != set(names)
                ):
                    raise ValueError("Cofold ligand name/count mismatch")
                idx = {name: i for i, name in enumerate(lm[:, 3])}
                order = [idx[name] for name in names]
                if list(lm[order, 4]) != elements:
                    raise ValueError("Cofold ligand element mismatch")
                transformed = lc[order] @ rotation.T + translation
                rmsd, mapping = pose_rmsd(transformed, ref_lig, matches)
                new.update(
                    ligand_pose_status="ok",
                    ligand_pose_rmsd_A=rmsd,
                    ligand_pose_error="",
                    ligand_heavy_atom_count=len(ref_lig),
                    ligand_graph_mapping_count=len(matches),
                    ligand_mapping_index=mapping,
                    ligand_reference_to_smiles_indices=json.dumps(
                        matches[mapping].tolist(), separators=(",", ":")
                    ),
                    protein_scrmsd_recomputed_A=protein_rmsd,
                    protein_scrmsd_abs_delta_A=delta,
                    reference_motif_vs_prepared_sdf_rmsd_A=motif_error,
                    refold_cif_sha256=sha(row["refold_cif"]),
                    generated_cif=record["generated_cif"],
                )
            except Exception as exc:
                new.update(
                    ligand_pose_status="failed",
                    ligand_pose_rmsd_A=None,
                    ligand_pose_error=f"{type(exc).__name__}: {exc}",
                )
            result["rows"].append(new)
    except Exception as exc:
        result["rows"] = [
            dict(
                r,
                ligand_pose_status="failed",
                ligand_pose_rmsd_A=None,
                ligand_pose_error=f"{type(exc).__name__}: {exc}",
            )
            for r in rows
        ]
    atomic_json(cache, result)
    return result


def mean(values):
    return float(np.mean(values)) if len(values) else None


def summarize(candidate_rows, old_backbones, old_cohorts):
    groups = defaultdict(list)
    for r in candidate_rows:
        groups[
            tuple(r[k] for k in ["model", "method", "optimizer_step", "sample_key"])
        ].append(r)
    backbones = []
    for old in old_backbones:
        key = tuple(old[k] for k in ["model", "method", "optimizer_step", "sample_key"])
        rr = groups[key]
        good = [r for r in rr if r["ligand_pose_status"] == "ok"]
        protein_valid = [r for r in rr if finite(r.get("scrmsd_A"))]
        protein_best = (
            min(
                protein_valid, key=lambda r: (float(r["scrmsd_A"]), int(r["seq_index"]))
            )
            if protein_valid
            else None
        )
        best = (
            min(
                good,
                key=lambda r: (float(r["ligand_pose_rmsd_A"]), int(r["seq_index"])),
            )
            if good
            else None
        )
        r = dict(
            old,
            ligand_pose_defined_candidates=len(good),
            ligand_pose_expected_candidates=len(rr),
            mean_ligand_pose_rmsd_A=mean([r["ligand_pose_rmsd_A"] for r in good]),
            min_ligand_pose_rmsd_A=best["ligand_pose_rmsd_A"] if best else None,
            ligand_pose_rmsd_at_best_protein_A=protein_best.get("ligand_pose_rmsd_A")
            if protein_best
            else None,
            best_protein_seq_index=protein_best["seq_index"] if protein_best else None,
            best_ligand_pose_seq_index=best["seq_index"] if best else None,
        )
        backbones.append(r)
    cohorts = []
    for old in old_cohorts:
        key = tuple(old[k] for k in ["model", "method", "optimizer_step"])
        bb = [
            r
            for r in backbones
            if tuple(r[k] for k in ["model", "method", "optimizer_step"]) == key
        ]
        rr = [
            r
            for r in candidate_rows
            if tuple(r[k] for k in ["model", "method", "optimizer_step"]) == key
        ]
        good = [r for r in rr if r["ligand_pose_status"] == "ok"]
        r = dict(
            old,
            ligand_pose_expected_candidates=len(rr),
            ligand_pose_defined_candidates=len(good),
            ligand_pose_failed_candidates=len(rr) - len(good),
            mean_all_candidate_ligand_pose_rmsd_A=mean(
                [r["ligand_pose_rmsd_A"] for r in good]
            ),
            mean_min_ligand_pose_rmsd_A=mean(
                [
                    r["min_ligand_pose_rmsd_A"]
                    for r in bb
                    if r["min_ligand_pose_rmsd_A"] is not None
                ]
            ),
            mean_ligand_pose_rmsd_at_best_protein_A=mean(
                [
                    r["ligand_pose_rmsd_at_best_protein_A"]
                    for r in bb
                    if r["ligand_pose_rmsd_at_best_protein_A"] is not None
                ]
            ),
            ligand_pose_defined_backbones=sum(
                r["ligand_pose_defined_candidates"] > 0 for r in bb
            ),
            ligand_pose_complete_backbones=sum(
                r["ligand_pose_defined_candidates"]
                == r["ligand_pose_expected_candidates"]
                for r in bb
            ),
            ligand_pose_at_best_protein_defined_backbones=sum(
                r["ligand_pose_rmsd_at_best_protein_A"] is not None for r in bb
            ),
        )
        cohorts.append(r)
    return backbones, cohorts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--results", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=1)
    p.add_argument("--expected-backbones", type=int, default=96)
    p.add_argument("--ligandmpnn-sequences", type=int, default=8)
    p.add_argument(
        "--limit-backbones",
        type=int,
        help="Smoke test only; never published as full sweep",
    )
    args = p.parse_args()
    if min(args.workers, args.expected_backbones, args.ligandmpnn_sequences) < 1:
        p.error("Worker and evaluation budgets must be positive")
    if args.limit_backbones is not None and args.limit_backbones < 1:
        p.error("--limit-backbones must be positive")
    if args.results.resolve() == args.output.resolve():
        p.error("Score into a new directory; preserve original metrics")
    args.output.mkdir(parents=True, exist_ok=True)
    code_hash = sha(__file__)
    rows = read_csv(args.results / "per_candidate_metrics.csv")
    if any("ligand_pose_status" in r for r in rows):
        p.error("Use unaugmented input CSVs to preserve the original metric provenance")
    bbs = read_csv(args.results / "per_backbone_metrics.csv")
    cc = read_csv(args.results / "checkpoint_metrics.csv")
    groups = validate_layout(
        rows, bbs, cc, args.expected_backbones, args.ligandmpnn_sequences
    )
    tasks = [(r, str(args.output), code_hash) for r in groups.values()]
    if args.limit_backbones:
        tasks = tasks[: args.limit_backbones]
    start = datetime.now(timezone.utc).isoformat()
    scored, inputs = [], []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for i, result in enumerate(pool.map(score_group, tasks, chunksize=1), 1):
            scored.extend(result["rows"])
            inputs.extend(result["input_files"])
            if i % 96 == 0 or i == len(tasks):
                status = dict(
                    started_utc=start,
                    updated_utc=datetime.now(timezone.utc).isoformat(),
                    completed_backbones=i,
                    expected_backbones=len(tasks),
                    candidates=len(scored),
                    scores=Counter(r["ligand_pose_status"] for r in scored),
                )
                atomic_json(args.output / "status.json", status)
                print(json.dumps(status), flush=True)
    if args.limit_backbones:
        wanted = {
            tuple(r[k] for k in ["model", "method", "optimizer_step", "sample_key"])
            for r in scored
        }
        bbs = [
            r
            for r in bbs
            if tuple(r[k] for k in ["model", "method", "optimizer_step", "sample_key"])
            in wanted
        ]
        wanted_cohorts = {k[:3] for k in wanted}
        cc = [
            r
            for r in cc
            if tuple(r[k] for k in ["model", "method", "optimizer_step"])
            in wanted_cohorts
        ]
    backbones, cohorts = summarize(scored, bbs, cc)
    write_csv(args.output / "per_candidate_metrics.csv", scored)
    write_csv(args.output / "per_backbone_metrics.csv", backbones)
    write_csv(args.output / "checkpoint_metrics.csv", cohorts)
    # All original values are retained verbatim in augmented CSVs.
    assert all(all(r[k] == old[k] for k in old) for r, old in zip(backbones, bbs))
    assert all(all(r[k] == old[k] for k in old) for r, old in zip(cohorts, cc))
    for r in scored:
        for k in rows[0]:
            assert isinstance(r[k], str)
    files = {item["path"]: item for item in inputs}
    audit = dict(
        version=VERSION,
        started_utc=start,
        finished_utc=datetime.now(timezone.utc).isoformat(),
        code_sha256=code_hash,
        rdkit_version=rdBase.rdkitVersion,
        numpy_version=np.__version__,
        gemmi_version=gemmi.__version__,
        source_results=str(args.results.resolve()),
        input_csv_sha256={
            n: sha(args.results / n)
            for n in [
                "per_candidate_metrics.csv",
                "per_backbone_metrics.csv",
                "checkpoint_metrics.csv",
            ]
        },
        backbones=len(backbones),
        candidates=len(scored),
        cohorts=len(cohorts),
        scores=Counter(r["ligand_pose_status"] for r in scored),
        errors=Counter(
            r["ligand_pose_error"] for r in scored if r["ligand_pose_status"] != "ok"
        ),
        max_protein_scrmsd_abs_delta_A=max(
            (
                r["protein_scrmsd_abs_delta_A"]
                for r in scored
                if r["ligand_pose_status"] == "ok"
            ),
            default=None,
        ),
        max_reference_motif_vs_prepared_sdf_rmsd_A=max(
            (
                r["reference_motif_vs_prepared_sdf_rmsd_A"]
                for r in scored
                if r["ligand_pose_status"] == "ok"
            ),
            default=None,
        ),
        graph_mapping_counts=Counter(
            str(r["ligand_graph_mapping_count"])
            for r in scored
            if r["ligand_pose_status"] == "ok"
        ),
        new_oracle_calls=0,
        new_backbone_generations=0,
        smoke_test=bool(args.limit_backbones),
        expected_backbones_per_cohort=args.expected_backbones,
        ligandmpnn_sequences_per_backbone=args.ligandmpnn_sequences,
        metric_definition="Heavy-atom ligand RMSD to generated CIF motif after applying the protein C-alpha Kabsch transform, minimized over exact stereo/bond/charge preserving graph isomorphisms. No ligand alignment, no resonance/tautomer normalization.",
        mean_all_candidate_ligand_pose_rmsd_A="Mean over every defined cofold (768 LigandMPNN or 96 direct per checkpoint).",
        mean_ligand_pose_rmsd_at_best_protein_A="Mean over 96 backbones using the exact same candidate selected by minimum protein scRMSD; ties use smallest seq_index.",
        mean_min_ligand_pose_rmsd_A="Mean of per-backbone minimum ligand pose RMSD; can select a different candidate from protein scRMSD. Never a joint-success criterion.",
        limitations=[
            "Pose agreement with generated design is not agreement to an experimental bound structure, binding affinity, or a physical-validity check.",
            "Global protein misfolding also contributes to protein-aligned ligand RMSD.",
            "Best-of-eight and direct-one have different sequence budgets.",
            "Original protein designability and checkpoint selection are unchanged.",
        ],
        input_files=list(files.values()),
    )
    atomic_json(args.output / "ligand_pose_audit.json", audit)
    print(
        json.dumps({k: v for k, v in audit.items() if k != "input_files"}, indent=2),
        flush=True,
    )
    if audit["scores"].get("failed", 0):
        raise SystemExit(
            "Some ligand poses failed; inspect the audit and explicit failure rows"
        )


if __name__ == "__main__":
    main()
