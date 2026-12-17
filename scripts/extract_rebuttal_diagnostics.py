#!/usr/bin/env python3
"""Extract already-computed Table 1 / OMol25 diagnostics and prepare Exp 4 inputs."""

from __future__ import annotations

from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
import json
import os
import pickle
from pathlib import Path
from typing import Any

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parents[1]
load_dotenv(ROOT / ".env", override=True)

import lmdb
import numpy as np
from rdkit import Chem

from nucleus.inference_input_parsing import inference_load_preserving_hydrogens
from nucleus.metrics.molecule_generation import _atom_array_to_mol
from nucleus.utils.atom_array import _openbabel_obmol_from_atom_array

OUT_DIR = ROOT / "logs/analysis/rebuttal_exp4_force_sweep"


def _analyze_single_cif(cif_path_str: str) -> dict[str, Any]:
    cif_path = Path(cif_path_str)
    try:
        loaded = inference_load_preserving_hydrogens(cif_path)
        atom_array = loaded["atom_array"]
    except Exception:
        return {
            "n_atoms": 0,
            "rdkit_valid": False,
            "rdkit_num_frags": None,
            "rdkit_largest_frac": None,
            "ob_num_frags": None,
            "ob_largest_frac": None,
        }
    n_atoms_total = int(len(atom_array))

    # 1. OpenBabel bond perception (all geometries, before RDKit sanitization)
    ob_mol = _openbabel_obmol_from_atom_array(atom_array, example_id=cif_path.stem)
    ob_num_frags = None
    ob_largest_frac = None
    if ob_mol is not None and ob_mol.NumAtoms() > 0:
        n_ob = int(ob_mol.NumAtoms())
        adj: list[list[int]] = [[] for _ in range(n_ob)]
        for i in range(ob_mol.NumBonds()):
            bond = ob_mol.GetBond(i)
            u = int(bond.GetBeginAtomIdx()) - 1
            v = int(bond.GetEndAtomIdx()) - 1
            if 0 <= u < n_ob and 0 <= v < n_ob:
                adj[u].append(v)
                adj[v].append(u)
        visited = [False] * n_ob
        comp_sizes = []
        for start in range(n_ob):
            if not visited[start]:
                stack = [start]
                visited[start] = True
                size = 0
                while stack:
                    curr = stack.pop()
                    size += 1
                    for nxt in adj[curr]:
                        if not visited[nxt]:
                            visited[nxt] = True
                            stack.append(nxt)
                comp_sizes.append(size)
        ob_num_frags = len(comp_sizes)
        ob_largest_frac = max(comp_sizes) / float(n_ob)

    # 2. RDKit molecule via canonical _atom_array_to_mol
    mol = _atom_array_to_mol(atom_array)
    rdkit_valid = mol is not None
    rdkit_num_frags = None
    rdkit_largest_frac = None
    if mol is not None and mol.GetNumAtoms() > 0:
        frags = Chem.GetMolFrags(mol, asMols=False)
        rdkit_num_frags = len(frags)
        rdkit_largest_frac = max(len(f) for f in frags) / float(mol.GetNumAtoms())

    return {
        "n_atoms": n_atoms_total,
        "rdkit_valid": rdkit_valid,
        "rdkit_num_frags": rdkit_num_frags,
        "rdkit_largest_frac": rdkit_largest_frac,
        "ob_num_frags": ob_num_frags,
        "ob_largest_frac": ob_largest_frac,
    }


def summarize_cif_dir(name: str, cif_paths: list[Path]) -> dict[str, Any]:
    if not cif_paths:
        return {"name": name, "num_files": 0}
    with ProcessPoolExecutor(max_workers=16) as pool:
        rows = list(pool.map(_analyze_single_cif, [str(p) for p in cif_paths]))

    valid_rows = [r for r in rows if r["rdkit_valid"] and r["rdkit_num_frags"] is not None]
    ob_rows = [r for r in rows if r["ob_num_frags"] is not None]

    def _stats(sub_rows: list[dict[str, Any]], frag_key: str, frac_key: str) -> dict[str, Any]:
        if not sub_rows:
            return {}
        frags = np.array([r[frag_key] for r in sub_rows], dtype=np.float64)
        fracs = np.array([r[frac_key] for r in sub_rows], dtype=np.float64)
        hist = Counter(int(x) for x in frags)
        n = len(sub_rows)
        return {
            "count": n,
            "num_frags_mean": float(frags.mean()),
            "num_frags_median": float(np.median(frags)),
            "num_frags_p90": float(np.quantile(frags, 0.90)),
            "largest_frag_atom_frac_mean": float(fracs.mean()),
            "largest_frag_atom_frac_median": float(np.median(fracs)),
            "largest_frag_atom_frac_p10": float(np.quantile(fracs, 0.10)),
            "connected_1frag_count": int(hist.get(1, 0)),
            "connected_1frag_rate": float(hist.get(1, 0) / n),
            "frag_2_rate": float(hist.get(2, 0) / n),
            "frag_3_rate": float(hist.get(3, 0) / n),
            "frag_4plus_rate": float(sum(v for k, v in hist.items() if k >= 4) / n),
            "frag_histogram": {str(k): int(v) for k, v in sorted(hist.items())},
        }

    return {
        "name": name,
        "num_files": len(rows),
        "rdkit_valid_count": len(valid_rows),
        "rdkit_valid_rate": len(valid_rows) / len(rows),
        "rdkit_valid_fragment_stats": _stats(valid_rows, "rdkit_num_frags", "rdkit_largest_frac"),
        "all_geometries_openbabel_fragment_stats": _stats(ob_rows, "ob_num_frags", "ob_largest_frac"),
    }


def _scan_omol25_shard(args: tuple[int, str]) -> tuple[int, list[str]]:
    from fairchem.core.datasets.ase_datasets import AseDBDataset

    shard_idx, shard_path_str = args
    ds = AseDBDataset(
        config={"src": shard_path_str, "a2g_args": {"r_energy": False, "r_forces": False}}
    )
    db = ds.dbs[0]
    n_rows = len(db)
    data_ids: list[str] = []
    for idx in range(n_rows):
        row = db._get_row_by_index(idx, include_data=True)
        data = row.data if hasattr(row, "data") else {}
        data_ids.append(str(data.get("data_id", "unknown")))
    return shard_idx, data_ids


def compute_omol25_subset_connectivity() -> dict[str, Any]:
    omol_dir = Path(
        os.environ.get("OMOL25_DATA_DIR", str(ROOT / "data/omol25/raw/train_4M"))
    )
    if not omol_dir.exists():
        omol_dir = ROOT / "data/omol25/train_4M"
    shards = sorted(p for p in omol_dir.glob("*.aselmdb") if not p.name.startswith("._"))
    if not shards:
        return {}

    tasks = [(idx, str(s)) for idx, s in enumerate(shards)]
    results_by_shard: dict[int, list[str]] = {}
    with ProcessPoolExecutor(max_workers=16) as pool:
        for shard_idx, did_list in pool.map(_scan_omol25_shard, tasks):
            results_by_shard[shard_idx] = did_list

    all_data_ids: list[str] = []
    for idx in range(len(shards)):
        all_data_ids.extend(results_by_shard[idx])
    total_rows = len(all_data_ids)

    conn_path = ROOT / "data/omol25/subsets/train_4M_connected_indices.txt"
    with conn_path.open() as f_conn:
        conn_indices = np.fromiter(
            (int(line.strip()) for line in f_conn if line.strip() and not line.startswith("#")),
            dtype=np.int64,
        )
    is_connected = np.zeros(total_rows, dtype=bool)
    is_connected[conn_indices] = True

    merged: dict[str, dict[str, int]] = defaultdict(
        lambda: {"total": 0, "connected": 0, "disconnected": 0}
    )
    for row_idx, did in enumerate(all_data_ids):
        m = merged[did]
        m["total"] += 1
        if bool(is_connected[row_idx]):
            m["connected"] += 1
        else:
            m["disconnected"] += 1

    summary_by_subset = {}
    for did, stats in sorted(merged.items(), key=lambda kv: -kv[1]["total"]):
        tot = stats["total"]
        conn = stats["connected"]
        disc = stats["disconnected"]
        summary_by_subset[did] = {
            "total": tot,
            "connected": conn,
            "disconnected": disc,
            "connected_pct": 100.0 * conn / tot if tot else 0.0,
            "disconnected_pct": 100.0 * disc / tot if tot else 0.0,
            "share_of_train_4m_pct": 100.0 * tot / total_rows if total_rows else 0.0,
            "share_of_connected_subset_pct": 100.0 * conn / int(is_connected.sum())
            if is_connected.sum()
            else 0.0,
        }
    return {
        "total_rows": total_rows,
        "total_connected": int(is_connected.sum()),
        "total_disconnected": int(total_rows - is_connected.sum()),
        "connected_pct": 100.0 * float(is_connected.sum()) / total_rows,
        "by_data_id": summary_by_subset,
    }


def prepare_force_sweep_inputs() -> dict[str, str]:
    inputs_dir = OUT_DIR / "inputs"
    inputs_dir.mkdir(parents=True, exist_ok=True)
    targets = [0.05, 0.25, 1.0, 2.5, 5.0]

    sources = {
        "omol25": ROOT / "models/zatom2/docs/examples/omol25_val_structure_prediction_500.json",
        "omat24": ROOT / "models/zatom2/docs/examples/omat24_val_structure_prediction_500.json",
    }
    outputs = {}
    for domain, src_path in sources.items():
        data = json.loads(src_path.read_text())
        keys = [k for k in data.keys() if k != "global_args"]
        assert len(keys) == 500, f"Expected 500 keys in {src_path}, got {len(keys)}"
        # Evenly stratified 50 fixed validation targets across the 500 force-ordered examples
        selected_indices = list(range(0, 500, 10))
        assert len(selected_indices) == 50
        sweep_dict: dict[str, Any] = {}
        for rank_idx, orig_idx in enumerate(selected_indices):
            orig_key = keys[orig_idx]
            orig_spec = dict(data[orig_key])
            input_rel = orig_spec["input"]
            abs_input = str((src_path.parent / input_rel).resolve())
            orig_gt_force = float(orig_spec["mean_force_norm"])
            for target in targets:
                spec = dict(orig_spec)
                spec["input"] = abs_input
                spec["mean_force_norm"] = float(target)
                spec["has_mean_force_norm"] = True
                spec.pop("force_rms", None)
                spec.pop("force_p95", None)
                spec["has_force_rms_p95"] = False
                extra = dict(spec.get("extra", {}))
                extra["base_target_id"] = orig_key
                extra["base_target_ordinal"] = rank_idx
                extra["base_target_index_in_500"] = orig_idx
                extra["ground_truth_mean_force_norm_eV_per_angstrom"] = orig_gt_force
                extra["swept_force_target_eV_per_angstrom"] = float(target)
                spec["extra"] = extra
                target_str = f"{target:.2f}".replace(".", "p")
                new_key = f"{orig_key}_force_{target_str}"
                sweep_dict[new_key] = spec
        out_path = inputs_dir / f"{domain}_fixed50_force_sweep_250.json"
        out_path.write_text(json.dumps(sweep_dict, indent=2) + "\n")
        outputs[domain] = str(out_path)
    return outputs


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    # 1. Prepare force sweep inputs first
    sweep_inputs = prepare_force_sweep_inputs()
    print("Prepared force sweep inputs:", json.dumps(sweep_inputs, indent=2), flush=True)

    # 2. Analyze generated CIFs for Table 1 models
    model_dirs = {
        "Zatom-1": ROOT / "logs/analysis/omol25_zatom_1/samples",
        "Zatom-2 (I) Small G w/o FC": ROOT
        / "logs/train/paper-table1-zatom2-s-omol25-unconditional-without-force-conditioning/2026-09-04_00-47_JOB_57915121/val_structures/predictions/epoch_75/omol25_generation",
        "Zatom-2 (II) Small G w/ FC": ROOT
        / "logs/train/paper-table1-zatom2-s-omol25-unconditional-force-conditioned/2026-09-03_20-45_JOB_57911487/val_structures/predictions/epoch_75/omol25_generation",
        "Zatom-2 (IV) Base G+S w/ FC": ROOT
        / "logs/train/paper-table3-omol25-omat24-joint-force-conditioned/2026-09-02_13-55_JOB_57870983/val_structures/predictions/epoch_75/omol25_generation",
        "Zatom-2 (V) Base G+S+E/F w/ FC": ROOT
        / "logs/train/paper-table3-omol25-omat24-joint-properties-force-conditioned/2026-09-04_16-35_JOB_57928157/val_structures/predictions/epoch_75/omol25_generation",
        "Zatom-2 (VI) Large G+S+E/F w/ FC": ROOT
        / "logs/train/paper-table3-zatom2-l-omol25-omat24-joint-properties-force-conditioned/2026-09-05_10-28_JOB_57944145/val_structures/predictions/epoch_75/omol25_generation",
        "Zatom-2 (IV) + FT (ep 115)": ROOT
        / "logs/train/paper-table3-finetune-properties-from-joint-force-conditioned/2026-09-08_07-21_JOB_58071245/val_structures/predictions/epoch_115/omol25_generation",
        "Zatom-2 (V) + FT (ep 115)": ROOT
        / "logs/train/paper-table3-finetune-properties-from-joint-properties-force-conditioned/2026-09-07_06-04_JOB_58024699/val_structures/predictions/epoch_115/omol25_generation",
        "Zatom-2 (V) + FT (extended, ep 235)": ROOT
        / "logs/train/paper-table3-finetune-properties-from-joint-properties-force-conditioned/2026-09-15_22-23_JOB_58412892/val_structures/predictions/epoch_235/omol25_generation",
    }
    out_cif_json = OUT_DIR / "table1_fragment_diagnostics.json"
    cif_summaries = {}
    if out_cif_json.exists():
        try:
            existing = json.loads(out_cif_json.read_text())
            for k, v in existing.items():
                if isinstance(v, dict) and v.get("num_files", 0) > 0:
                    cif_summaries[k] = v
        except Exception:
            pass

    for label, dpath in model_dirs.items():
        if label in cif_summaries:
            print(f"Reusing cached CIF summary for {label} ({cif_summaries[label]['num_files']} files)", flush=True)
            continue
        cifs = sorted(dpath.glob("*.cif.gz"))
        print(f"Analyzing {len(cifs)} CIFs for {label}...", flush=True)
        cif_summaries[label] = summarize_cif_dir(label, cifs)
        out_cif_json.write_text(json.dumps(cif_summaries, indent=2) + "\n")

    out_cif_json.write_text(json.dumps(cif_summaries, indent=2) + "\n")
    print(f"Wrote {out_cif_json}", flush=True)

    # 3. Compute exact OMol25 subset connectivity breakdown across all 10 data_ids
    out_subset_json = OUT_DIR / "omol25_subset_connectivity.json"
    if out_subset_json.exists() and out_subset_json.stat().st_size > 100:
        print(f"Reusing cached {out_subset_json}", flush=True)
    else:
        print("Scanning 80 OMol25 shards for per-subset connectivity...", flush=True)
        subset_conn = compute_omol25_subset_connectivity()
        out_subset_json.write_text(json.dumps(subset_conn, indent=2) + "\n")
        print(f"Wrote {out_subset_json}", flush=True)


if __name__ == "__main__":
    main()
