"""Molecule-specific TM scales on top of the pinned ipSAE2 pair/readout policy.

The reference backend accepts one fixed scale for all nonprotein molecules.
Keep its pair filtering, native scores and default protein/ligand behavior;
recompute only directions whose scored molecules need a different scale.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import numpy as np

DEFAULT_D0_BY_TYPE = {
    "protein": None,  # Adaptive length-dependent scale, with protein_min_d0 floor.
    "rna": 1.5,
    "dna": 2.0,
    "nucleic_acid": 2.0,  # Unclassified/ambiguous modified nucleotide chains.
    "ligand": 2.0,
    "ion": 2.0,
}


def resolve_d0(d0_by_type=None, protein_min_d0=1.0):
    """Resolve partial overrides and reject invalid scales before backend loading."""
    if d0_by_type is not None and not isinstance(d0_by_type, Mapping):
        raise ValueError("d0_by_type must be a mapping of molecule types to scales")
    values = dict(DEFAULT_D0_BY_TYPE)
    for kind, value in (d0_by_type or {}).items():
        if kind not in values:
            raise ValueError(f"Unknown d0 molecule type {kind!r}; use {tuple(values)}")
        values[kind] = value
    for name, value in [*values.items(), ("protein_min_d0", protein_min_d0)]:
        if name == "protein" and value is None:
            continue
        if isinstance(value, (bool, str)) or value is None:
            raise ValueError(f"{name} d0 must be finite and positive")
        try:
            valid = math.isfinite(value) and value > 0
        except TypeError:
            valid = False
        if not valid:
            raise ValueError(f"{name} d0 must be finite and positive")
    return {
        key: float(value) if value is not None else None
        for key, value in values.items()
    }


def _token_types(tokens):
    """Refine upstream nuc tokens using canonical bases and chain context.

    Modified residues inherit an unambiguous canonical RNA/DNA chain label;
    ambiguous or wholly unclassified chains use the explicit nucleic_acid scale.
    """
    from ipsae.scores import molecule_label

    types = (
        tokens["type"]
        .map({"prot": "protein", "nuc": "nucleic_acid", "lig": "ligand", "ion": "ion"})
        .to_numpy(dtype=object)
    )
    names = tokens.resname.astype(str).str.upper().to_numpy()
    for chain in tokens.loc[tokens.type == "nuc", "chain"].unique():
        selected = (tokens.chain == chain).to_numpy()
        label = molecule_label(tokens, chain, "nuc").split("_")[0]
        if label in ("RNA", "DNA"):
            types[selected] = label.lower()
        # Canonical residues remain identifiable even within an RNA/DNA hybrid.
        types[selected & np.isin(names, ["A", "C", "G", "U", "I"])] = "rna"
        types[selected & np.isin(names, ["DA", "DC", "DG", "DT", "DI", "DU"])] = "dna"
    return types


def _score_direction(
    pae,
    tokens,
    aligned,
    scored,
    contact_units,
    types,
    scales,
    pae_cutoff,
    protein_min_d0,
    include_chain,
):
    """Use each scored residue/atom's scale without changing PAE or unit weights."""
    from ipsae.scores import DirectionResult

    frames = [int(i) for i in aligned if bool(tokens.iloc[i].frame_valid)]
    if not frames:
        return DirectionResult(None, None, None, None, None, None), {}
    units = {}
    for index in scored:
        units.setdefault(str(tokens.iloc[index].unit_key), []).append(int(index))
    keys = list(units)
    kinds = [types[indices[0]] for indices in units.values()]
    use_cutoff = any(
        kind in ("protein", "rna", "dna", "nucleic_acid") for kind in kinds
    )
    values = [pae[np.ix_(frames, indices)] for indices in units.values()]
    masks = [
        value <= pae_cutoff if use_cutoff else np.ones_like(value, dtype=bool)
        for value in values
    ]
    present = np.stack([mask.any(axis=1) for mask in masks], axis=1)
    counts = present.sum(axis=1)
    protein_counts = present[:, np.asarray(kinds) == "protein"].sum(axis=1)
    protein_d0 = np.maximum(
        protein_min_d0, 1.24 * np.cbrt(np.maximum(protein_counts, 1) - 15.0) - 1.8
    )
    scale_arrays = [
        protein_d0 if scales[kind] is None else np.full(len(frames), scales[kind])
        for kind in kinds
    ]
    unit_tm, unit_pae = [], []
    for value, mask, scale in zip(values, masks, scale_arrays):
        size = mask.sum(axis=1)
        denominator = np.maximum(size, 1)
        unit_tm.append(
            np.where(mask, 1.0 / (1.0 + (value / scale[:, None]) ** 2), 0.0).sum(axis=1)
            / denominator
        )
        unit_pae.append(np.where(mask, value, 0.0).sum(axis=1) / denominator)
    means = np.stack(unit_tm, axis=1).sum(axis=1) / np.maximum(counts, 1)
    best = int(np.argmax(means))
    n0 = int(counts[best])
    ipae = float(np.stack(unit_pae, axis=1)[best].sum() / n0) if n0 else None
    selected = np.flatnonzero(present[best])
    used = {kinds[i]: float(scale_arrays[i][best]) for i in selected}
    # Report one scale only when the direction actually has a uniform scale.
    all_scales = set(float(scale[best]) for scale in scale_arrays)
    d0 = next(iter(all_scales)) if len(all_scales) == 1 else None
    token = tokens.iloc[frames[best]]
    label = f'{token["resname"]}:{token["resnum"]}:{token["atom_name"]}'
    if include_chain:
        label = f'{token["chain"]}/{label}'
    contacts = sum(keys[i] in contact_units for i in selected)
    return DirectionResult(float(means[best]), ipae, n0, d0, contacts, label), used


def apply_molecule_d0(
    table,
    pae,
    tokens,
    geometries,
    scales,
    pae_cutoff,
    contact_cutoff,
    protein_min_d0,
    groups,
):
    """Adjust affected directional scores while preserving reference pair semantics."""
    from ipsae.scores import entity_contacts, resolve_groups

    types = _token_types(tokens)
    changed = np.array(
        [
            scales[kind] is not None if kind == "protein" else scales[kind] != 2.0
            for kind in types
        ]
    )
    if table.empty or (not changed.any() and not groups):
        return table
    # resolve_groups validates group specs; original pairs also remain in the table.
    entities = {chain: (chain,) for chain in tokens.chain.unique()}
    entities.update(resolve_groups(tokens, groups))
    indices = {
        name: np.flatnonzero(tokens.chain.isin(members))
        for name, members in entities.items()
    }

    def needs_scale(indices):
        kinds = set(types[indices])
        return changed[indices].any() or ("protein" in kinds and len(kinds) > 1)

    rows = table.to_dict("records")
    for row in rows:
        left, right = row["chn1"], row["chn2"]
        if not (needs_scale(indices[left]) or needs_scale(indices[right])):
            continue
        contact_left, contact_right = entity_contacts(
            geometries, entities[left], entities[right], contact_cutoff
        )
        for suffix, aligned, scored, contacts in [
            ("12", left, right, contact_right),
            ("21", right, left, contact_left),
        ]:
            if not needs_scale(indices[scored]):
                continue
            result, used = _score_direction(
                pae,
                tokens,
                indices[aligned],
                indices[scored],
                contacts,
                types,
                scales,
                pae_cutoff,
                protein_min_d0,
                len(entities[aligned]) > 1,
            )
            for column, value in [
                ("ipsae", result.score),
                ("iPAE", result.ipae),
                ("n0_", result.n0),
                ("d0_", result.d0),
                ("n_scored_contact", result.ncontact),
                ("align_token", result.best_token),
            ]:
                row[column + suffix] = value
            row["d0_by_type" + suffix] = used
        a, b = row["ipsae12"], row["ipsae21"]
        defined_a = a is not None and math.isfinite(a)
        defined_b = b is not None and math.isfinite(b)
        take_max = (
            row["type1"] == row["type2"]
            or len(entities[left]) > 1
            or len(entities[right]) > 1
        )
        if take_max and defined_b and (not defined_a or b > a):
            row["ipsae"], row["ipsae_source"] = b, "ipsae21"
        else:
            row["ipsae"], row["ipsae_source"] = (
                (a, "ipsae12") if defined_a else (None, "NA")
            )
    import pandas as pd

    result = pd.DataFrame(rows)
    for column in ("n0_12", "n0_21", "n_scored_contact12", "n_scored_contact21"):
        result[column] = pd.array(result[column], dtype="Int64")
    return result
