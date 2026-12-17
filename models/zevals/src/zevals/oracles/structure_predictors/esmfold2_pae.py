"""Retain ESMFold2 PAE in the exact token order used by its confidence head."""

from __future__ import annotations

import gzip
import hashlib
import json
from importlib import metadata
from pathlib import Path
from typing import Any

import numpy as np


def _array(value: Any) -> np.ndarray:
    if hasattr(value, "detach"):
        value = value.detach().cpu()
        if value.is_floating_point():
            value = value.float()
        value = value.numpy()
    return np.asarray(value)


class PAEExportBuilderMixin:
    """Capture the *same* features used by fold(), without repeating preparation.

    Put this before Biohub's ESMFold2InputBuilder in the builder's MRO. The native
    fold/sampler/seed/dropout/decode path is preserved; only CPU metadata is added
    to each decoded result. Inference features' ``is_resolved`` describes absent
    experimental coordinates, so it must not be used as a prediction frame mask.
    """

    def decode(self, output, features, chain_infos, **kwargs):
        results = super().decode(output, features, chain_infos, **kwargs)
        samples = results if isinstance(results, (list, tuple)) else [results]
        for i, result in enumerate(samples):
            result._zevals_pae_metadata = _prediction_metadata(
                result, features, chain_infos, output["sample_atom_coords"][i]
            )
        return results


def _prediction_metadata(result, features, chain_infos, coordinates) -> dict[str, Any]:
    """Capture original tokens, output atom order and actual prediction frames."""
    if getattr(result, "pae", None) is None:
        raise ValueError(
            "ESMFold2 PAE export requested but the confidence head returned no PAE"
        )
    pae = _array(result.pae)
    tokens = [token for chain in chain_infos for token in chain.tokens]
    n = len(tokens)
    if pae.shape != (n, n) or not np.isfinite(pae).all() or np.any(pae < 0):
        raise ValueError(
            "ESMFold2 PAE must be finite, nonnegative and match all model tokens"
        )
    if [t.token_index for t in tokens] != list(range(n)):
        raise ValueError("ESMFold2 token ordering changed; cannot export PAE safely")
    if not np.array_equal(
        _array(features["token_attention_mask"])[0], np.ones(n, bool)
    ):
        raise ValueError(
            "Padded/masked ESMFold2 tokens are not supported for PAE export"
        )
    atom_mask = _array(features["atom_attention_mask"])[0].astype(bool)
    atom_to_token = _array(features["atom_to_token"])[0]
    frames = _array(features["frames_idx"])[0]
    coords = _array(coordinates)
    if frames.shape != (n, 3) or frames.min() < 0 or frames.max() >= len(atom_mask):
        raise ValueError("Invalid ESMFold2 alignment frame indices")
    # The native decoder iterates chains -> tokens -> present atoms, collapsing
    # atom-tokenized ligands/PTMs into residue records in the resulting complex.
    source_atoms = [
        a
        for token in tokens
        for a in range(token.atom_start, token.atom_start + token.atom_count)
        if atom_mask[a]
    ]
    expected_atoms = np.flatnonzero(atom_mask)
    if not np.array_equal(np.sort(source_atoms), expected_atoms):
        raise ValueError("ESMFold2 decoded atom coverage differs from input features")
    mc = result.complex
    if not np.array_equal(coords[source_atoms], np.asarray(mc.atom_positions)):
        raise ValueError(
            "ESMFold2 decoded coordinates do not match the source atom order"
        )
    frame_coords = coords[frames]
    valid_frames = atom_mask[frames].all(axis=1) & (
        np.linalg.norm(
            np.cross(
                frame_coords[:, 1] - frame_coords[:, 0],
                frame_coords[:, 2] - frame_coords[:, 0],
            ),
            axis=1,
        )
        > 1e-4
    )
    if not np.isfinite(coords[source_atoms]).all():
        raise ValueError("ESMFold2 returned nonfinite predicted coordinates")
    return {
        "pae": pae.tolist(),
        "token_has_frame": valid_frames.tolist(),
        "source_token_chain_ids": [
            chain.chain_id for chain in chain_infos for _ in chain.tokens
        ],
        "source_token_res_ids": [int(t.residue_index) for t in tokens],
        "token_res_names": [t.residue_name for t in tokens],
        "atom_to_token_idx": atom_to_token[source_atoms].tolist(),
        "atom_names": np.asarray(mc.atom_names).astype(str).tolist(),
        "atom_elements": np.asarray(mc.atom_elements).astype(str).tolist(),
        "pae_orientation": "aligned_scored",
        "pae_units": "angstrom",
        "frame_policy": "ESMFold2 frames_idx on predicted coordinates",
    }


def write_pae_artifact(
    result, cif_path: Path, settings: dict[str, Any]
) -> dict[str, Any]:
    """Write compressed PAE and metadata validated against the exported mmCIF.

    Uses actual label_asym_id values from the mmCIF, which can differ from the
    caller's chain names. Atom mapping excludes hydrogens, matching ipSAE2.
    Existing artifacts are never silently overwritten.
    """
    from biotite.structure.io.pdbx import CIFFile

    captured = getattr(result, "_zevals_pae_metadata", None)
    if captured is None:
        raise ValueError(
            "ESMFold2 PAE export requires the metadata-capturing input builder"
        )
    payload = dict(captured)
    site = CIFFile.read(cif_path).block["atom_site"]

    def column(name):
        return site[name].as_array(str)

    names, elements = column("label_atom_id"), column("type_symbol")
    if not np.array_equal(names, payload.pop("atom_names")) or not np.array_equal(
        elements, payload.pop("atom_elements")
    ):
        raise ValueError(
            "Exported mmCIF atom identity/order differs from ESMFold2 PAE metadata"
        )
    atom_map = np.asarray(payload["atom_to_token_idx"], dtype=int)
    if len(atom_map) != len(names):
        raise ValueError("Exported mmCIF/PAE atom counts differ")
    chains = column("label_asym_id")
    res_ids = column("auth_seq_id")
    res_names = column("label_comp_id")
    heavy = ~np.isin(elements, ["H", "D"])
    token_chains, token_res_ids, chain_id_map = [], [], {}
    for i, source_chain in enumerate(payload["source_token_chain_ids"]):
        positions = np.flatnonzero((atom_map == i) & heavy)
        if not len(positions):
            raise ValueError(f"PAE token {i} has no modeled heavy atoms")
        labels = set(chains[positions])
        residues = set(res_ids[positions])
        if (
            len(labels) != 1
            or len(residues) != 1
            or set(res_names[positions]) != {payload["token_res_names"][i]}
        ):
            raise ValueError(f"PAE token {i} spans inconsistent mmCIF identities")
        label = str(chains[positions[0]])
        if source_chain in chain_id_map and chain_id_map[source_chain] != label:
            raise ValueError("One ESMFold2 chain maps to multiple mmCIF chains")
        chain_id_map[source_chain] = label
        token_chains.append(label)
        token_res_ids.append(str(res_ids[positions[0]]))
    if len(set(chain_id_map.values())) != len(chain_id_map):
        raise ValueError("Multiple ESMFold2 chains map to one mmCIF chain")
    payload.update(
        token_chain_ids=token_chains,
        token_res_ids=token_res_ids,
        atom_to_token_idx=atom_map[heavy].tolist(),
        chain_id_map=chain_id_map,
        structure_sha256=hashlib.sha256(cif_path.read_bytes()).hexdigest(),
        predictor=settings,
        schema_version=1,
    )
    for name in ("esm", "transformers"):
        try:
            payload[f"{name}_version"] = metadata.version(name)
        except metadata.PackageNotFoundError:
            payload[f"{name}_version"] = None
    # Retain the native values separately. The pair matrix's index is asym_id;
    # the native decoder's chain lookup provides its explicit order.
    pair_iptm = getattr(result, "pair_chains_iptm", None)
    if pair_iptm is not None:
        order = list(result.complex.metadata.chain_lookup)
        matrix = _array(pair_iptm)
        payload["chain_pair_iptm"] = matrix[np.ix_(order, order)].tolist()
    iptm = getattr(result, "iptm", None)
    if iptm is not None and np.isfinite(iptm):
        payload["iptm"] = float(iptm)
    encoded = json.dumps(payload, allow_nan=False).encode("utf-8")
    path = cif_path.with_suffix(".pae.json.gz")
    with path.open("xb") as stream:
        stream.write(gzip.compress(encoded, mtime=0))
    return {
        "pae_path": path,
        "pae_orientation": "aligned_scored",
        "chain_id_map": chain_id_map,
    }
