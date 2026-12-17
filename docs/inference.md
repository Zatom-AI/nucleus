# Inference and Property Prediction with Zatom-2

This guide walks through everything you can run with a pretrained Zatom-2 model—from generating brand-new molecules, crystals, and proteins to predicting 3D coordinates for a known formula, estimating physical energies and atomic forces in a single pass, and scoring generated structures.

Install the repository first by following the [root README](../README.md), and run all commands below from the repository root. If you prefer calling Zatom-2 directly from Python code, browse the copy-paste recipes in our [Python API reference](https://zatom-ai.github.io/nucleus/api.html).

**In this guide:**
[Downloading Checkpoints](#downloading-checkpoints) ·
[Generating Molecules, Crystals, and Proteins](#generating-molecules-crystals-and-proteins) ·
[Predicting 3D Structure from Composition](#predicting-3d-structure-from-composition) ·
[Predicting Energies and Forces](#predicting-energies-and-forces) ·
[Attaching Energies and Forces to Generated Structures](#attaching-energies-and-forces-to-generated-structures) ·
[Scoring Generated Outputs](#scoring-generated-outputs)

---

## Downloading Checkpoints

All 25 released ICLR 2027 models can be browsed and downloaded with the `nucleus` command-line tool. Every checkpoint is verified against its expected SHA-256 fingerprint in the [checkpoint registry](../src/nucleus/inference_engines/checkpoint_registry.py) so corrupted or mismatched files are caught immediately.

```bash
nucleus list-available
nucleus install zatom2
```

The short alias `zatom2` installs our flagship 270M multitask model (`zatom2-table1-zatom2-l-joint-properties-ablation`). Avoid running `nucleus install all` unless you truly need every paper checkpoint—downloading all 25 models takes many gigabytes of disk space, whereas the examples below need only one. Hub files preserve their published folder names, and `hf auth login` is only required for gated external repositories (see [release status](release_status.md)).

### Storing weights in a custom directory

By default, weights are saved in `~/.nucleus/checkpoints`. If you prefer to keep them on a shared scratch volume or external drive, pass `--checkpoint-dir` during download and export `NUCLEUS_CHECKPOINT_DIRS` in any shell where you run inference:

```bash
export NUCLEUS_CHECKPOINT_DIRS=/path/to/checkpoints
nucleus install zatom2 --checkpoint-dir "$NUCLEUS_CHECKPOINT_DIRS"
```

Wherever a command accepts `ckpt_path`, you may provide either a registered checkpoint name or a direct path to a local `.ckpt` file. Generating structures from scratch does not require downloading any training datasets; physical normalization statistics are bundled inside the published checkpoints so they never depend on author-specific paths.

---

## Generating Molecules, Crystals, and Proteins

Generating a small molecule, a periodic crystal, or a protein fold uses the same `zatom2 design` command—only the input blueprint (JSON file) and, for proteins, the transferred checkpoint change:

```bash
# Generate a small molecule using the flagship model
zatom2 design inputs=models/zatom2/docs/examples/demo.json out_dir=logs/molecule

# Generate a periodic crystal using the same flagship model
zatom2 design inputs=models/zatom2/docs/examples/material.json out_dir=logs/material

# Download the SCOPe-2k protein model and generate a protein fold
nucleus install zatom2-table3-scope-from-joint-properties-force-conditioned
zatom2 design \
  ckpt_path=zatom2-table3-scope-from-joint-properties-force-conditioned \
  inputs=models/zatom2/docs/examples/protein.json out_dir=logs/protein
```

Beyond the flagship model and the Base protein model above, the ICLR 2027 release includes specialized checkpoints you can drop into `ckpt_path`:

- **Rebalanced Base multitask model:** `zatom2-table9-joint-properties-mat10-1-1` (Configuration V continued with restored crystal-geometry weights) and its stronger SCOPe-2k protein transfer model (`zatom2-table11-scope-from-joint-properties-force-conditioned-mat10-1-1`).
- **Standalone benchmark models:** drug-like molecule generation on GEOM-Drugs (`zatom2-table2-geom-drugs-unconditional`) and crystal structure prediction on MP20 (`zatom2-table20-mp20-structure-prediction`).
- **Drug-binding protein pockets:** ligand-conditioned binder design on SPINDR (`zatom2-table24-spindr-from-joint-properties-force-conditioned`).

### Common generation options

Each run writes generated `.cif` structure files alongside `.json` metadata files beneath `out_dir`. You can tailor batching and saved artifacts directly on the command line:

- `n_batches=4` repeats generation for four batches per input specification.
- `diffusion_batch_size` sets how many samples are generated per input in a single pass, while `inference_batch_size` controls how many independent inputs share a GPU at once.
- `dump_trajectories=true` saves the intermediate denoising steps alongside the finished structure (keep in mind that full trajectories can consume substantial disk space).
- `skip_existing=false` forces the CLI to regenerate structures even when output files already exist.

### Paper generation with force guidance

The demo manifests above are lightweight smoke checks. To reproduce the paper's full molecular generation runs with force conditioning—steering samples more strongly toward a requested level of physical strain via force-only classifier-free guidance—use one of the frozen request manifests:

```bash
zatom2 design ckpt_path=zatom2 \
  inputs=models/zatom2/docs/examples/omol25_train_4m_mean_force_norm_1000_with_hydrogens_with_forces.json \
  out_dir=logs/omol25 classifier_free_guidance=force_only \
  inference_sampler.cfg_scale=2.0
```

> [!NOTE]
> The standard paper sampling recipe uses smoothed exponential moving average (EMA) weights, 200 refinement steps, two denoiser recycling passes, a step scale of `1.5`, a noise scale of `1.003`, a schedule exponent of `7`, and churn of `0.6`. The separate QM9/MP20 Table 2 benchmark uses a dedicated 100-step, unguided protocol.

---

## Predicting 3D Structure from Composition

In structure prediction mode, Zatom-2 starts from random 3D coordinates and builds a realistic spatial arrangement while keeping every atom's chemical identity fixed to an input structure. Inside an input JSON manifest, two flags enable this mode:

- `select_fixed_atoms: false` tells Zatom-2 to initialize atomic coordinates from noise and refine them into place.
- `select_unfixed_sequence: false` tells Zatom-2 to preserve the exact chemical composition and element identities from the input file.

Any relative file path in `input` is resolved automatically relative to the folder containing the JSON manifest.

### Crystal structure prediction

To predict the 3D geometry of a single inorganic material:

```bash
zatom2 design ckpt_path=zatom2 \
  inputs=models/zatom2/docs/examples/omat24_rattled_300_train_0001_structure_prediction.json \
  out_dir=logs/structure_prediction/omat24_single
```

The manifest names the input CIF, specifies which region to predict (`contig`), sets the coordinate and sequence flags, and optionally supplies a target force level:

```json
{
  "omat24_rattled_300_train_0001_structure_prediction": {
    "input": "input_cifs/omat24_rattled_300_train_0001.cif",
    "contig": "A1",
    "select_fixed_atoms": false,
    "select_unfixed_sequence": false,
    "mean_force_norm": 1.3231431893640304,
    "has_mean_force_norm": true
  }
}
```

To run one specific structure out of the 500-target OMat24 benchmark manifest, pass `json_keys_subset`:

```bash
zatom2 design ckpt_path=zatom2 \
  inputs=models/zatom2/docs/examples/omat24_rattled_300_structure_prediction_500.json \
  json_keys_subset=omat24_rattled_300_test_000 \
  out_dir=logs/structure_prediction/omat24_500
```

### Molecular structure prediction

Predicting 3D conformers from the 500-target OMol25 validation cohort works the same way:

```bash
zatom2 design ckpt_path=zatom2 \
  inputs=models/zatom2/docs/examples/omol25_geom_orca6_structure_prediction_500.json \
  json_keys_subset=omol25_geom_orca6_val_force_sample_000 \
  out_dir=logs/structure_prediction/omol25_500
```

Molecular manifests additionally declare electronic state—net charge and spin multiplicity—alongside the coordinate and sequence flags:

```json
{
  "omol25_geom_orca6_val_force_sample_000": {
    "example_id": "data0058:4584",
    "input": "input_cifs/omol25_geom_orca6_structure_prediction_500/000_data0058_4584.cif",
    "contig": "A1",
    "select_fixed_atoms": false,
    "select_unfixed_sequence": false,
    "total_charge": 0,
    "spin_multiplicity": 1
  }
}
```

By default, molecular structure prediction infers covalent bonds on the fly with Open Babel (`bond_sidecar_path=null`). When reproducing the exact paper benchmark with precomputed reference bonds stored in our companion LMDB database, pass `bond_sidecar_path`:

```bash
zatom2 design ckpt_path=zatom2 \
  inputs=models/zatom2/docs/examples/omol25_geom_orca6_structure_prediction_500.json \
  json_keys_subset=omol25_geom_orca6_val_force_sample_000 \
  bond_sidecar_path=data/omol25/sidecars/val_all_bonds.lmdb \
  out_dir=logs/structure_prediction/omol25_500
```

---

## Predicting Energies and Forces

Zatom-2 can also act as a Machine Learning Interatomic Potential (MLIP), estimating the total potential energy of an existing 3D structure and the physical force vector acting on every atom. In your JSON manifest, signal this mode with:

- `select_fixed_atoms: true` (hold the input 3D coordinates completely fixed with no added noise).
- `select_unfixed_sequence: false` (keep every atom's element identity fixed).
- Alternatively, explicitly set `"atomistic_property_task": "mlip"` inside the `extra` dictionary.

When these settings are active, Zatom-2 bypasses iterative generation altogether and runs a single clean forward pass through the shared Transformer at the endpoint of the flow schedule ($t=1$).

### Evaluating crystals and molecules

```bash
# Predict energy and atomic forces for a crystal from OMat24
zatom2 design ckpt_path=zatom2 \
  inputs=models/zatom2/docs/examples/omat24_rattled_300_energy_force_prediction_500.json \
  json_keys_subset=omat24_rattled_300_test_000 \
  out_dir=logs/mlip/omat24

# Predict energy and atomic forces for a molecule from OMol25
zatom2 design ckpt_path=zatom2 \
  inputs=models/zatom2/docs/examples/omol25_geom_orca6_energy_force_prediction_500.json \
  json_keys_subset=omol25_geom_orca6_val_force_sample_000 \
  out_dir=logs/mlip/omol25
```

### Reading outputs and comparing against quantum-chemistry references

For each structure, Zatom-2 saves the `.cif` file and a metadata `.json` file under `out_dir`, storing physical predictions under `"atomistic_properties"`:

```json
{
  "atomistic_properties": {
    "energy_eV": -16.92788575,
    "forces_eV_per_angstrom": [
      [-0.008865, 0.112996, -0.305205],
      [-0.111019, 0.085175, -0.172062]
    ]
  }
}
```

The bundled example manifests also carry authoritative Density Functional Theory (DFT) reference values inside `extra` (`energy_gt_eV` and `forces_gt_eV_per_angstrom`). You can compare Zatom-2's predictions directly against those quantum-chemistry references:

```bash
python scripts/compare_atomistic_property_predictions.py logs/mlip/omat24/*.json
```

The script prints a JSON summary covering four physical error checks:

- `energy_error_eV` — signed difference between predicted and reference total energy.
- `force_mae_eV_per_angstrom` — average absolute error across individual Cartesian force components.
- `force_rmse_eV_per_angstrom` — root-mean-square error across force components (more sensitive to large outliers).
- `force_mean_cosine_alignment` — average directional agreement between predicted and reference force vectors.

---

## Attaching Energies and Forces to Generated Structures

Models trained with energy and force heads—such as our flagship `zatom2` checkpoint (`zatom2-table1-zatom2-l-joint-properties-ablation`) or `zatom2-table3-scope-from-joint-properties-force-conditioned`—can automatically report physical energy and atomic forces for newly generated structures at the final refinement step.

> [!IMPORTANT]
> **Keep four requirements in mind when attaching properties during generation:**
> 1. **Use a property-enabled checkpoint:** The model must have trained energy and force heads (`atomistic_property_prediction_enabled: true`). Generative-only ablation checkpoints cannot output physical properties.
> 2. **Leave force conditioning turned off:** If an input requests a target force statistic (`has_mean_force_norm: true` or `has_force_rms_p95: true`), Zatom-2 intentionally disables simultaneous property readout so it never feeds the target force back into its own prediction. Omit force fields or set `has_mean_force_norm: false` to attach energies and forces during generation.
> 3. **Provide molecular charge and spin:** Molecular generation manifests must specify an integer `total_charge` (for example, `0`) and a positive integer `spin_multiplicity` (for example, `1`).
> 4. **How elemental reference energies are combined:** During unconditional generation, element types are still soft predictions at the end of sampling, so Zatom-2 weights elemental reference energies by the predicted atom-type probabilities (`atom_type_logits_I`). During structure prediction, element identities are already known from the input, so exact elemental references (`ref_element`) are used instead.

### Unconditional generation with attached properties

Write a manifest without force-conditioning fields:

```json
{
  "unconditional_molecule": {
    "contig": "38m",
    "total_charge": 0,
    "spin_multiplicity": 1
  }
}
```

Then run generation as usual:

```bash
zatom2 design ckpt_path=zatom2 inputs=my_unconditional_molecule.json out_dir=logs/unconditional_properties
```

The resulting `<sample_name>.json` file will include `"atomistic_properties"` (`energy_eV` and `forces_eV_per_angstrom`) right alongside the generated `.cif` coordinates.

### Structure prediction with attached properties

To attach energies and forces to predicted 3D structures, leave `has_mean_force_norm` out or set it to `false`:

```json
{
  "material_structure_prediction": {
    "input": "input_cifs/omat24_rattled_300_train_0001.cif",
    "contig": "A1",
    "select_fixed_atoms": false,
    "select_unfixed_sequence": false,
    "has_mean_force_norm": false
  }
}
```

```bash
zatom2 design ckpt_path=zatom2 inputs=my_structure_prediction.json out_dir=logs/structure_properties
```

Each `<sample_name>.json` output records both the generation metadata and the decoded `atomistic_properties`.

### Evaluating energies and forces on already-generated CIFs

If you generated structures earlier with force conditioning enabled—or produced geometries with an external tool—you can still evaluate their energies and forces afterward without repeating generation. Point a fixed-coordinate manifest at the existing CIF:

```json
{
  "post_hoc_mlip_evaluation": {
    "input": "/path/to/generated_structure.cif",
    "contig": "A1",
    "select_fixed_atoms": true,
    "select_unfixed_sequence": false
  }
}
```

```bash
zatom2 design ckpt_path=zatom2 inputs=post_hoc_eval.json out_dir=logs/post_hoc_mlip
```

Zatom-2 evaluates the exact coordinates in a single $t=1$ forward pass and writes `<sample_name>.json` with the predicted energy and forces.

---

## Scoring Generated Outputs

To run the paper's full generation and structure-prediction evaluation pipelines—saving individual samples, audit manifests, and aggregate metrics—use `zatom2 evaluate-generation`:

```bash
zatom2 evaluate-generation ckpt_path=zatom2 out_dir=logs/evaluation/omol25 \
  evaluation=omol25_unconditional
zatom2 evaluate-generation ckpt_path=zatom2 out_dir=logs/evaluation/omat24 \
  evaluation=omat24_unconditional
```

These full benchmark commands require the training-set novelty references and external AFD and UMA oracles described in the [data preparation guide](data.md). For the included 500-target structure prediction benchmarks, select `evaluation=omol25_structure_prediction` or `evaluation=omat24_structure_prediction` and pass `evaluation.expected_num_samples=500`.

To score energy and force accuracy directly over the full validation shards, export `OMOL25_VAL_DIR` and `OMAT24_VAL_DIR` and run:

```bash
zatom2 evaluate-mlip ckpt_path=zatom2 out_dir=logs/evaluation/mlip
```

> [!TIP]
> Reproducing the full paper numbers requires a GPU and the complete validation datasets. If you only want to verify that your local pipeline runs cleanly end-to-end, add `evaluation.max_examples_per_domain=10` as a quick smoke test—just do not treat those ten-sample figures as benchmark results.
