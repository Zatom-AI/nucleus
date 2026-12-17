# ipSAE2 interface confidence

Zevals exposes the [Dunbrack Lab ipSAE2 reference implementation](https://github.com/DunbrackLab/IPSAE2)
through `zevals.interfaces.compute_ipsae2` and `zevals ipsae2`. It scores
predicted protein, nucleic-acid, ligand and ion interfaces from **matching
coordinates and directional predicted aligned error (PAE)**. It does not require
an experimental reference structure or GPU. Keep native ipTM alongside ipSAE2
when comparing methods; neither score measures binding affinity or experimental
pose accuracy directly.

## Install and run

Install in the evaluation environment, from the Nucleus root:

```bash
uv pip install -e './models/zevals[ipsae2]'
zevals ipsae2 predicted.cif pae.json --output interface_scores.json
# Optional native confidence, noncontacting pairs, and virtual chain groups:
zevals ipsae2 predicted.cif pae.npz --confidence confidence.json --all-pairs
zevals ipsae2 antibody.cif pae.json --group H+L
```

This opt-in extra pins upstream version **0.1.10** at commit
`df6e46f2b7a2b49c8751556cb2ee24c336d50db4`; Git/network access is needed at
installation. It is excluded from the default and `all` extras. The runtime
version check rejects other backend versions. The result records the reference
pin, installed version, input SHA256 hashes, cutoffs and inferred token/frame
policies. The pin identifies the validated reference, not an independent audit
of locally modified dependency files.

The CLI prints strict JSON to stdout, or creates a new `--output` file. It refuses
to overwrite an existing file, including an input artifact. No input is changed.
Expected input/dependency failures exit with status 2.

```python
from zevals.interfaces import compute_ipsae2, score_complex_prediction

result = compute_ipsae2("predicted.cif", "pae.json")
interface = result.for_pair("A", "B")
print(interface["ipsae2"], interface["ipsae2_source"])
# Chain order is preserved: *_12 aligns chn1 and scores chn2, even when
# for_pair() is called with those chain IDs in the reverse order.
print(result.to_dict())

# For a ComplexPrediction retaining its original PAE artifact:
# result = score_complex_prediction(prediction)
# requires prediction.extra["pae_path"]
```

## Molecule-specific TM scales

The scale follows the **scored** molecule: `*_12` uses the type of chain 2,
not the alignment-frame type of chain 1. Defaults (angstroms) are:

| Scored molecule | d0 |
| --- | --- |
| Protein | Length-dependent, minimum 1.0 |
| RNA | **1.5** |
| DNA | 2.0 |
| Unclassified nucleic acid | 2.0 |
| Ligand | 2.0 |
| Ion | 2.0 |

RNA 1.5 is a configurable Zevals choice motivated by short RNA strands (<30 nt),
not the reference backend's 2.0 default or a new validated accuracy claim.
It applies to all RNA lengths; there is no hidden length-based switch. To restore
2.0 for RNA, or tune other molecule types:

```bash
zevals ipsae2 predicted.cif pae.json --rna-d0 2.0
zevals ipsae2 predicted.cif pae.json --rna-d0 1.5 --dna-d0 2.0 --ligand-d0 2.0
# --ion-d0, --nucleic-acid-d0, --protein-d0 and --protein-min-d0 are also available.
```

```python
result = compute_ipsae2(
    "predicted.cif", "pae.json",
    d0_by_type={"rna": 1.5, "ligand": 2.0},
    protein_min_d0=1.0,
)
```

Overrides are partial; omitted types retain their defaults. `protein=None`
keeps the reference length-dependent scale; a positive `protein` override fixes
that scale. Every numerical value must be finite and positive. RNA/DNA identity
uses canonical residue names. Modified residues inherit an unambiguous RNA/DNA
chain type; otherwise `nucleic_acid` controls their scale. Canonical RNA and DNA
residues in hybrid chains retain their own types.

The pinned backend still supplies tokenization, frames, contact filtering,
reference directional reduction and native confidence. Zevals recomputes affected
TM kernels using the configured scales, retaining the original PAE cutoff and
equal weighting of atom-tokenized modified residues. Mixed virtual groups use
each scored unit's molecule-specific scale (protein length counts protein
residues only). Heterogeneous groups therefore have a different scaling policy
from the reference backend. Pair ordering and group maximum-direction selection
remain unchanged.

Results record the resolved `metadata.d0_by_type`, `protein_min_d0` and
`d0_policy`. A recomputed direction also reports `d0_by_type12/21` for contributing
units at the selected frame. `d0_12/21` is null when the scored direction has
multiple scales; this does not make its score undefined. Setting RNA to 2.0
recovers reference scores for ordinary ungrouped pairs. Existing protein–ligand
pairs retain the original defaults and scores.

## Input contract

- Use PDB/mmCIF coordinates and JSON/NPZ PAE from the **same prediction**, with
  the same modeled residues, heavy atoms and token order. Upstream also reads
  gzipped PDB/JSON. mmCIF chain names are `label_asym_id`, not `auth_asym_id`.
- Rows are **aligned** frames and columns are **scored** tokens by default.
  If the predictor demonstrably exports the reverse convention, pass
  `pae_orientation="scored_aligned"` / `--pae-orientation scored_aligned`.
  Never guess the convention from matrix symmetry.
- Upstream recognizes `pae`, `token_pair_pae` and `predicted_aligned_error`;
  `pae_key` / `--pae-key` can select another matrix key.
- Preserve predictor token metadata when available. The reference reader checks
  token count, chain order and compatible atom mapping, and rejects ambiguous
  tokenization. Zevals additionally rejects nonfinite/negative PAE and malformed
  per-token metadata dimensions, non-boolean frame masks and inconsistent
  `atom_to_token_idx` (zero-based indices for modeled heavy atoms). These checks
  cannot prove that a matrix without
  identifying metadata belongs to the coordinates; callers retain that duty.
- Complete frames matter: C-alpha-only structures generally cannot establish
  protein alignment frames without predictor frame metadata. Missing frames
  produce undefined scores, not confident or failed predictions.

The Boltz wrapper retains `extra["pae_path"]` when its PAE output is requested
(`cli_options={"write_full_pae": True}`). ESMFold2 supports opt-in export and
automatic scoring as described below. Old CIF/ipTM-only caches still require
another folding pass to obtain PAE. PAE export and automatic scoring remain opt-in.

## ESMFold2 export and evaluation

```python
from zevals.oracles.structure_predictors.esmfold2 import ESMFold2Predictor

predictor = ESMFold2Predictor(
    score_ipsae2=True, device="cuda:0",
    ipsae2_d0_by_type={"rna": 1.5},
    ipsae2_protein_min_d0=1.0,
)
# native_input is a Biohub StructurePredictionInput containing protein + ligand.
# Use a new output directory for each prediction; existing artifacts are protected.
prediction = predictor.predict_complex(native_input, output_dir)[0]
print(prediction.extra["pae_path"])
print(prediction.extra["ipsae2_path"])
print(prediction.extra["ipsae2"]["pairs"])
```

`write_pae=True` saves `<name>.pae.json.gz` without requiring the ipSAE2 backend.
`score_ipsae2=True` implies PAE export, runs the scorer for complex predictions
and saves `<name>.ipsae2.json`. `extra["ipsae2"]` exposes the complete score record
to callers; `ipsae2_all_pairs=True` explicitly includes noncontacting pairs.
The flags and scales are also available in the ESMFold2 Hydra configs, including
the RNA presets. For example, override
`oracle.structure_predictor.ipsae2_d0_by_type.rna=2.0`. Scale changes affect
ipSAE2 only; exported PAE, native ipTM and structure prediction are unchanged.

The native input builder's decode path captures the features from the **same
forward pass**. Export retains the full atom-tokenized ligand/PTM PAE, chain and
residue identities, zero-based atom-to-token mapping, native confidence values,
model settings and structure hash. It validates output atom identity/order and
maps the caller's chain names to the mmCIF's actual `label_asym_id` values through
`extra["chain_id_map"]`. Prediction frame validity uses the model's `frames_idx`
and predicted geometry; the inference `is_resolved` mask is not appropriate
because it describes absent experimental coordinates. PAE remains in the native
aligned-row/scored-column order used by ESMFold2's row-wise TM reduction.

A manifest runner logs the intended protein–ligand pair, native ipTM, token counts
and an independent analytic check of the ligand score:

```json
[{"id": "case_0", "sequence": "MKTAA", "ligand_smiles": "CC(O)C(=O)O", "seed": 42}]
```

```bash
python models/zevals/scripts/evaluate_esmfold2_interfaces.py \
  --manifest cases.json --output-dir outputs/ipsae2 \
  --check-native-parity
```

This runner uses `ipsae2_all_pairs=True` so noncontacting refolds still receive a
score; inspect `n_scored_contact12/21` when interpreting the interface. It keeps
one model per GPU, supports `--shard-index`/`--num-shards`, writes per-case JSON and
shard summaries, and preserves partial attempts. `--check-native-parity` compares
native and metadata-capturing decodes of the **same forward pass**, requiring
identical mmCIF, PAE, pLDDT, ipTM and pTM. `--check-native-repeatability` separately
records two export-disabled folds of the first assigned case; this diagnoses
runtime repeatability without conflating it with export correctness.
Optional `--wandb-run-id` (requires `wandb`) logs to a separate
`zatom/zatom2` evaluation run; `WANDB_MODE=offline` retains logs for later sync.
Cached results must match both the manifest and evaluation protocol. Use a
distinct output directory when changing model or sampling settings.

These scores describe the sequence-plus-ligand **refolded complex**, not confidence
in the original generated ligand pose. The independent analytic check verifies
implementation and directionality; it does not establish biological calibration
of ESMFold2-derived ipSAE2 or justify a pass/fail threshold.

## Scoring and output

The wrapper calls the reference Python scorer at full precision and applies the
molecule-specific scales described above, retaining per-pair diagnostics. The
upstream `ipsae`, `ipsae12`, `ipsae21`, `ipsae_source`
columns become `ipsae2`, `ipsae2_12`, `ipsae2_21`, `ipsae2_source` to distinguish
this metric from the original ipSAE.

- Same-type pairs select the maximum valid direction. Mixed-type pairs align
  on the higher-ranked partner: protein > nucleic acid > ligand > ion. Thus a
  protein–ligand interface scores ligand atoms aligned on protein frames, even
  when the reverse direction has a higher score.
- Protein/nucleic-acid scored units use an inclusive 10 Å PAE cutoff. Protein
  d0 is length-dependent with a 1 Å floor. Ligand/ion scoring includes **every
  heavy-atom token**, without a PAE cutoff, and uses d0=2 Å. Nucleic acids also
  use the configured scale: RNA defaults to 1.5 Å, DNA to 2 Å. Atom-tokenized
  modified polymer residues receive equal residue
  weights in the reference implementation.
- A heavy-atom distance <=5 Å gates reported pairs by default. It selects
  interfaces, not the subset of tokens scored. `all_pairs=True` disables the
  gate; ion–ion pairs remain omitted. Disjoint virtual groups such as `H+L`
  preserve the upstream group definitions and maximum-direction reduction.
- Undefined values serialize as JSON `null`. An included pair with no usable
  chosen alignment direction has `status="undefined_alignment_frame"`.
  A valid frame with no protein/nucleic-acid units passing the cutoff can yield
  a genuine zero with `status="ok"`. A filtered/missing pair is absent, and
  `for_pair()` raises; it is never silently counted as a zero.
- Native ipTM is retained separately when the supplied confidence data supports
  that pair. A multichain global scalar is not assigned to every interface.
  There is no implicit maximum or average across unrelated interfaces. Select
  the intended pair and report defined/missing counts when aggregating samples.

The reference release is alpha research software. Its published validation is
for AlphaFold3 and Boltz2; application to other predictors and transfer of score
thresholds require validation. See the [reference methods and citation](https://github.com/DunbrackLab/IPSAE2#citation).
Do not replace self-consistency RMSD/TM-score, pose geometry checks or native
ipTM with an unvalidated universal pass/fail threshold.
