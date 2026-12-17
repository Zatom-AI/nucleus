"""Directional ipSAE2 using the pinned Dunbrack laboratory implementation.

PAE rows are alignment frames and columns are scored tokens. Coordinates and
PAE must describe the same prediction in the same token order. This is predicted
interface confidence, not affinity or accuracy against an experimental pose.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import asdict, dataclass
from importlib import metadata
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, Mapping, Sequence

import numpy as np

from zevals.interfaces._ipsae2_d0 import apply_molecule_d0, resolve_d0

if TYPE_CHECKING:
    from zevals.oracles.base import ComplexPrediction

REFERENCE_VERSION = "0.1.10"
REFERENCE_REVISION = "df6e46f2b7a2b49c8751556cb2ee24c336d50db4"
REFERENCE_URL = "https://github.com/DunbrackLab/IPSAE2"


@dataclass(frozen=True)
class IpSAE2Result:
    """Per-pair scores and reproducibility metadata; undefined scores are None.

    Pair rows retain the upstream chain order and diagnostics. ``ipsae2_12``
    aligns on ``chn1`` and scores ``chn2``; ``ipsae2_21`` is the reverse direction.
    There is deliberately no implicit best-interface reduction across a complex.
    """

    pairs: list[dict[str, Any]]
    metadata: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        """Return JSON-serializable results without NaN or infinity."""
        return asdict(self)

    def for_pair(self, chain1: str, chain2: str) -> dict[str, Any]:
        """Select an unordered pair, retaining the row's directional labels.

        A filtered or nonexistent pair is an error, never a zero confidence.
        An included pair with no valid alignment frame has ``ipsae2=None``.
        """
        if chain1 == chain2:
            raise ValueError("Select two distinct molecular chains or groups")
        for row in self.pairs:
            if {row["chn1"], row["chn2"]} == {chain1, chain2}:
                return dict(row)
        raise ValueError(
            f"Pair {chain1!r}/{chain2!r} was not reported. Check label_asym_id "
            "for mmCIF, chain IDs for PDB, contact filtering (all_pairs=True), "
            "and undefined ion-ion pairs."
        )


def _backend():
    try:
        installed = metadata.version("ipsae2")
    except metadata.PackageNotFoundError as exc:
        raise ImportError(
            "ipSAE2 requires the optional Zevals extra: "
            "pip install -e './models/zevals[ipsae2]' (from the Nucleus root)."
        ) from exc
    if installed != REFERENCE_VERSION:
        raise RuntimeError(
            f"Unsupported ipSAE2 version {installed}; expected {REFERENCE_VERSION}. "
            "Install zevals[ipsae2] to use the validated reference revision."
        )
    from ipsae.contacts import prepare_geometry
    from ipsae.readers import load_model, read_pae
    from ipsae.scores import calculate_scores

    return installed, load_model, read_pae, prepare_geometry, calculate_scores


def _file_record(path: Path) -> dict[str, str]:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return {"path": str(path.resolve()), "sha256": digest.hexdigest()}


def compute_ipsae2(
    structure_path: str | Path,
    pae_path: str | Path,
    confidence_path: str | Path | None = None,
    *,
    pae_cutoff: float = 10.0,
    contact_cutoff: float = 5.0,
    d0_by_type: Mapping[str, float | None] | None = None,
    protein_min_d0: float = 1.0,
    all_pairs: bool = False,
    groups: Sequence[str] = (),
    pae_key: str = "pae",
    pae_orientation: Literal["aligned_scored", "scored_aligned"] = "aligned_scored",
) -> IpSAE2Result:
    """Score interfaces from matching prediction coordinates and PAE files.

    Uses upstream readers for PDB/mmCIF and JSON/NPZ PAE, including gzip PDB/JSON.
    Same-type pairs use the maximum direction; mixed pairs align on the higher
    ranked type (protein > nucleic acid > ligand > ion). Ligand/ion scores use
    every heavy-atom token with default d0=2 A and no PAE cutoff. RNA defaults
    to d0=1.5 A; DNA/unclassified nucleic acids default to 2 A. A <=5 A heavy-atom
    contact gates reported pairs by default, but does not restrict scored tokens.

    Args:
        structure_path: Predicted coordinates, not an unrelated reference.
        pae_path: Matching directional PAE matrix with token metadata if available.
        confidence_path: Optional native confidence JSON/NPZ; not used in ipSAE2.
        pae_cutoff: Inclusive protein/nucleic-acid PAE cutoff in angstroms.
        contact_cutoff: Inclusive heavy-atom contact cutoff in angstroms.
        d0_by_type: Partial scale overrides in angstroms: protein, rna, dna,
            nucleic_acid (unclassified), ligand, ion. Protein defaults to None
            (length-dependent); a positive value selects a fixed protein scale.
            Scales follow the scored molecule, including within virtual groups.
        protein_min_d0: Floor for the default length-dependent protein scale.
        all_pairs: Include noncontacting pairs; ion-ion remains undefined.
        groups: Disjoint virtual groups, e.g. ("H+L",); upstream group semantics.
        pae_key: Matrix key in the JSON/NPZ input.
        pae_orientation: Explicit axis convention. Default matches upstream;
            transpose only for a predictor known to emit [scored, aligned].

    Raises:
        ImportError: Optional backend is absent.
        ValueError: Invalid PAE, inconsistent token metadata, or ambiguous mapping.
        RuntimeError: Installed backend version differs from the validated version.

    No input files are modified, and missing PAE is never reconstructed from ipTM.
    """
    scales = resolve_d0(d0_by_type, protein_min_d0)
    for name, value in [("pae_cutoff", pae_cutoff), ("contact_cutoff", contact_cutoff)]:
        if not math.isfinite(value) or value <= 0:
            raise ValueError(f"{name} must be finite and positive")
    if pae_orientation not in ("aligned_scored", "scored_aligned"):
        raise ValueError("pae_orientation must be aligned_scored or scored_aligned")
    if isinstance(groups, str):
        raise ValueError("groups must be a sequence, e.g. ('H+L',), not one string")
    paths = [Path(structure_path), Path(pae_path)]
    if confidence_path is not None:
        paths.append(Path(confidence_path))
    for path in paths:
        if not path.is_file():
            raise FileNotFoundError(path)
    installed, load_model, read_pae, prepare_geometry, calculate_scores = _backend()
    # The upstream protein scorer can omit nonfinite entries. Reject corrupt
    # matrices uniformly instead of silently improving the score's denominator.
    pae, source_metadata = read_pae(str(paths[1]), key=pae_key)
    if not np.isfinite(pae).all() or np.any(pae < 0):
        raise ValueError("PAE must contain only finite, nonnegative errors")
    for key in (
        "token_chain_ids",
        "token_res_ids",
        "token_has_frame",
        "frame_mask",
        "asym_id",
        "token_asym_id",
    ):
        if key in source_metadata and np.shape(source_metadata[key]) != (len(pae),):
            raise ValueError(f"{key} must contain one entry per PAE token")
    for key in ("token_has_frame", "frame_mask"):
        if key in source_metadata and not np.isin(source_metadata[key], [0, 1]).all():
            raise ValueError(f"{key} must contain only booleans or 0/1")
    if "atom_to_token_idx" in source_metadata:
        mapping = source_metadata["atom_to_token_idx"]
        if (
            mapping.ndim != 1
            or not np.issubdtype(mapping.dtype, np.number)
            or not np.isfinite(mapping).all()
            or np.any(mapping < 0)
            or np.any(mapping >= len(pae))
            or np.any(mapping != np.floor(mapping))
        ):
            raise ValueError(
                "atom_to_token_idx must contain valid zero-based token indices"
            )
    data = load_model([str(path) for path in paths], pae_key=pae_key, verbose=False)
    if "atom_to_token_idx" in source_metadata:
        mapping = source_metadata["atom_to_token_idx"]
        expected = data.atoms.token_id.to_numpy(dtype=int) - 1
        if not np.array_equal(mapping, expected):
            raise ValueError(
                "atom_to_token_idx must match the zero-based token index of each "
                "modeled heavy atom, in coordinate order"
            )
    if not np.isfinite(data.atoms[["x", "y", "z"]].to_numpy()).all():
        raise ValueError("Structure contains nonfinite coordinates")
    matrix = data.pae.T if pae_orientation == "scored_aligned" else data.pae
    geometry = prepare_geometry(data.atoms)
    table = calculate_scores(
        matrix,
        data.tokens,
        geometry,
        data.native,
        pae_cutoff=pae_cutoff,
        contact_cutoff=contact_cutoff,
        # Reference pass; affected directions get their per-type scale below.
        fixed_d0=2.0,
        protein_min_d0=protein_min_d0,
        all_pairs=all_pairs,
        groups=tuple(groups),
    )
    table = apply_molecule_d0(
        table,
        matrix,
        data.tokens,
        geometry,
        scales,
        pae_cutoff,
        contact_cutoff,
        protein_min_d0,
        tuple(groups),
    )
    rename = {
        "ipsae": "ipsae2",
        "ipsae12": "ipsae2_12",
        "ipsae21": "ipsae2_21",
        "ipsae_source": "ipsae2_source",
    }
    import pandas as pd

    pairs = []
    for row in table.to_dict(orient="records"):
        converted = {}
        for key, value in row.items():
            if (
                pd.isna(value)
                or (isinstance(value, str) and value == "NA")
                or (
                    isinstance(value, (float, np.floating)) and not math.isfinite(value)
                )
            ):
                value = None
            elif isinstance(value, np.generic):
                value = value.item()
            if key == "ipsae_source" and value is not None:
                value = rename[value]
            converted[rename.get(key, key)] = value
        converted["status"] = (
            "ok" if converted["ipsae2"] is not None else "undefined_alignment_frame"
        )
        pairs.append(converted)
    return IpSAE2Result(
        pairs=pairs,
        metadata={
            "metric": "ipsae2",
            "backend": REFERENCE_URL,
            "backend_version": installed,
            "reference_revision": REFERENCE_REVISION,
            "inputs": {
                key: _file_record(path)
                for key, path in zip(("structure", "pae", "native_confidence"), paths)
            },
            "token_policy": data.token_policy,
            "frame_policy": data.frame_policy,
            "pae_orientation": pae_orientation,
            "pae_cutoff": pae_cutoff,
            "contact_cutoff": contact_cutoff,
            "all_pairs": all_pairs,
            "groups": list(groups),
            "d0_by_type": scales,
            "protein_min_d0": protein_min_d0,
            "d0_policy": "scored_molecule_type_v1",
            "nucleic_acid_type_policy": "canonical residues; modified residues inherit unambiguous chain type; otherwise nucleic_acid",
            "reported_pairs": len(pairs),
            "defined_pairs": sum(row["ipsae2"] is not None for row in pairs),
        },
    )


def score_complex_prediction(
    prediction: ComplexPrediction, **kwargs: Any
) -> IpSAE2Result:
    """Score a Zevals oracle result that retained its matching PAE artifact.

    Boltz can provide ``extra['pae_path']`` when PAE output was requested. An
    ipTM scalar, a CIF alone, or an older cache without PAE is insufficient.
    Other predictors must supply a validated PAE/token mapping and orientation.
    """
    pae_path = prediction.extra.get("pae_path")
    if pae_path is None:
        raise ValueError(
            "ipSAE2 requires prediction.extra['pae_path']; retain matching PAE "
            "during oracle inference. ipTM and coordinates cannot reconstruct PAE."
        )
    return compute_ipsae2(prediction.structure_path, pae_path, **kwargs)
