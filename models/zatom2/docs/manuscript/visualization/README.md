# Appendix C: Structure Galleries and Latent-Space Plots

This folder holds everything needed to recreate the visual showcases and internal representation plots in **Appendix C** of the Zatom-2 [ICLR 2027 manuscript](https://openreview.net/forum?id=1YLDlrCVvr):

- **Six Mol\* structure galleries** (`../figs/generated_*_molstar.pdf`) rendering 57 real, unrelaxed Zatom-2 outputs with crisp vector text labels—reproducible without running model inference, relaxation, sequence design, or refolding.
- **Internal latent-space PCA comparisons** (`../figs/subset_embeddings_pca.pdf` and `subset_embeddings_joint_pca.pdf`) showing how adding energy and force supervision sharpens Zatom-2's internal chemical map.

---

## Structure Galleries: Sources and Selection Rules

Every structure shown in the galleries is archived as a small, unmodified decompressed copy inside `structures/` so the figures can be rebuilt independently of any local `logs/` directory (source logs were treated as strictly read-only). Complete repository-relative paths, cryptographic checksums, checkpoint origins, sample seeds (where available), and exact selection rules are recorded in `manifest.json`.

> [!NOTE]
> These panels are a curated qualitative gallery designed to show representative behavior across domains—not a random sample, a new benchmark, or proof of novel folds or experimental stability.

- **QM9 molecules:** Drawn from our joint QM9 + MP20 model at epoch 9,925 (`logs/evaluation/table2/paper-table2-qm9-mp20-unconditional-without-force-conditioning-epoch-9925-unrelaxed/qm9/`). We selected the first nine distinct chemical formulas (in ascending sample-ID order) that form connected, sanitizable neutral RDKit graphs. RDKit bond perception was used purely as a visual selection filter, separate from the benchmark scorer; Mol\* infers displayed bonds directly from the saved mmCIF coordinates, which is not a chemical-validity check.
- **MP20 crystals:** Drawn from the same checkpoint and run, taking the first nine distinct unit-cell compositions from the archived LeMat-GenBench validity list. Every staged file matches its original output byte-for-byte after decompression. Structures are unrelaxed with no stability or novelty filter applied. Displayed formulas count atoms inside the saved cell in alphabetical order (or Hill order when carbon is present).
- **OMol25 molecules and OMat24 crystals:** Taken from the `epoch_75` validation outputs of `paper-table3-omol25-omat24-joint-properties-force-conditioned` (job `2026-09-04_16-35_JOB_57928157` under `logs/train/`), using the saved `omol25_generation` and `omat24_generation` outputs (1,000 samples per domain)—not reference geometries or structure-prediction runs. Both runs use force conditioning, supplying atom counts (plus molecular charge and spin where relevant) while generating compositions and 3D coordinates. OMol25 panels are stratified across all ten conditioning-source chemical subsets as detailed below; OMat24 picks the first nine distinct unit-cell compositions with at most 40 atoms (for clear visualization), checking only for finite lattice parameters and positive cell volume with no LeMat validity, stability, or novelty filter. All coordinates and crystal lattices are unrelaxed. Short labels (`omol25-NNNN`, `omat24-NNNN`) mirror the manifest index while full IDs and hashes stay in `manifest.json`.
- **SCOPe protein folds:** Taken from `logs/analysis/scope_best_20260919/joint_properties_fc/` at raw step 130,000 (30,000 SCOPe finetuning steps), out of 1,027 generated backbones (13 at every length 50–128). Among designable backbones (saved best-of-eight alpha-carbon scRMSD `< 1.5 Å`), we picked the first sample ID nearest target lengths `60`, `90`, and `120` in three structural classes: helix-rich ($\alpha \ge 0.6$, $\beta < 0.1$), mixed ($\alpha \ge 0.2$, $\beta \ge 0.2$), and sheet-rich ($\beta \ge 0.4$, $\alpha < 0.1$). Secondary-structure fractions and scRMSDs come directly from `per_backbone_metrics.csv` without recomputation. Short labels strip `scope_` and `_0_model_0`, and rendered PDBs are Zatom-2's raw generated backbones rather than ESMFold2 refolds.
- **SPINDR drug-binding protein complexes:** Taken from `logs/eval/paper-appendix-spindr-row5-zatom2-from-joint-properties-force-conditioned/test_eval_1000_step-00145000*` (raw step 145,000; 47,400 SPINDR finetuning steps across seeds `42`, `43`, `44`). Nine complexes ordered by ascending binder length (132–274 residues) were selected that simultaneously pass best-of-eight holo `ESMFold2-Fast` alpha-carbon scRMSD `< 1.5 Å`, training-set novelty ($\mathrm{TM}_{\mathrm{geo}} < 0.50$, including all six strict $\mathrm{TM}_q < 0.50$ cases), pairwise structural diversity across nine distinct fold clusters ($\mathrm{TM} < 0.50$) and nine distinct held-out test ligands, and PoseBusters protein–ligand clash checks (`minimum_distance_to_protein` and `volume_overlap_with_protein`), with calm UMA-S-1p2 pocket intermolecular forces (`0.23–1.08 eV/Å`). Staged mmCIFs are exact byte-for-byte decompressed Zatom-2 outputs with no relaxation or refolding.

### How the 12 OMol25 panels cover all 10 chemical subsets

The twelve OMol25 panels span every single `data_id` source group represented in the 1,000-input generation cohort. For biomolecules, panel **(a)** keeps the first source filename while panel **(b)** showcases the largest generated biomolecule by total atom count (including hydrogens, breaking ties by filename). In ascending filename order, we then pick the first two electrolyte samples and the first eligible sample from each remaining subset under the connectivity policy below:

| Panel(s) | Conditioning-Source Subset | Raw `data_id` | Cohort Inputs |
| --- | --- | --- | ---: |
| a, b | Biomolecules | `biomolecules` | 210 |
| c | SPICE | `spice` | 11 |
| d, e | Electrolytes | `elytes` | 195 |
| f | Metal complexes | `metal_complexes` | 211 |
| g | Reactivity | `reactivity` | 181 |
| h | Transition-1x | `trans1x` | 57 |
| i | RGD1 | `rgd` | 21 |
| j | ANI-2x | `ani2x` | 46 |
| k | GEOM | `geom_orca6` | 55 |
| l | OrbNet Denali | `orbnet_denali` | 13 |

Panel **(b)** (`omol25-0878`, 177 atoms vs. 74 in panel **a**) is the largest of all 210 biomolecule-conditioned outputs in this saved 1,000-sample cohort, conditioned on reference statistics from `rna/4v5s_DB100_eqeq_frame0_-5_1`. Selection ranks actual generated atom counts rather than reference sizes, with all 210 candidates logged in descending order in `manifest.json` after verifying finite coordinates and exact atom-count, charge, spin, and force-norm agreement (no connectivity filter is applied to biomolecules).

Each input's `extra.source_row_index` was joined back to OMol25 `train_4M` via `atomworks.ml.datasets.ASELMDBDataset` over lexicographically sorted `*.aselmdb` shards under `OMOL25_DATA_DIR` (skipping `._*` files; `return_type="record"`, `readonly=True`, `readahead=False`, `include_data=True`), matching `scripts/make_omol25_atom_count_contig_json.py`. Across all 1,000 inputs, reference atom counts, charges, and spins matched identically and recomputed mean atomic forces agreed within `1e-10 eV/Å`. Full join provenance—keeping reference and generated formulas explicitly distinct—is saved in `manifest.json`.

> [!IMPORTANT]
> **Subset names reflect conditioning-source provenance, not chemical classification of outputs.** During generation, Zatom-2 receives only atom count, total charge, spin multiplicity, and target mean force—never a subset label or reference composition. In particular, Transition-1x and RGD1 come from reaction-path datasets, so panels derived from them are *not* verified transition states (no transition-state search or vibrational check was performed). All generated atoms and coordinates are kept as-is without optimization or fragment pruning.

**Connectivity filter for single-molecule subsets:** GEOM panels must form a single connected graph; ANI-2x, OrbNet Denali, and SPICE panels must be connected whenever their conditioning reference is connected under the same rule (allowing genuinely noncovalent complexes from those mixed datasets to remain eligible). Biomolecules, electrolytes, metal complexes, reactivity, Transition-1x, and RGD1 stay unfiltered so clusters, complexes, and reactive geometries are never artificially excluded. Connectivity uses RDKit `DetermineConnectivity(useHueckel=False, useVdw=True, covFactor=1.3)` and `GetMolFrags` across **all atoms including hydrogens** (threshold `1.3×` the sum of covalent radii)—strictly a coordinate-based visual filter without bond-order perception or sanitization. Under this rule, GEOM `omol25-0002` (fragments `35, 16, 16, 16`) is replaced by `omol25-0003` (59 connected atoms), and ANI-2x `omol25-0034` (`12 + 1` atoms) is replaced by `omol25-0040` (9 connected atoms); SPICE, OrbNet Denali, and the other eight panels already pass unchanged.

To re-run that connectivity selection against local `train_4M` data and generation logs with `OMOL25_DATA_DIR` configured:

```bash
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --no-sync python \
  models/zatom2/docs/manuscript/visualization/filter_omol25_connectivity.py
```

Then re-render with `render.py --galleries omol25` below (only the four filtered entries and their bundled structures change; original logs and datasets stay untouched).

---

## Rebuilding the Mol\* Gallery PDFs

From the repository root, install the lightweight rendering environment and pinned Mol\* 5.11.0 viewer (all public packages), then run `render.py`:

```bash
uv venv --python 3.12 /tmp/zatom2-visualization-venv
uv pip install --python /tmp/zatom2-visualization-venv/bin/python \
  playwright==1.63.0 pillow==12.3.0 pymupdf==1.28.2
PLAYWRIGHT_BROWSERS_PATH=/tmp/zatom2-playwright \
  /tmp/zatom2-visualization-venv/bin/python -m playwright install chromium
mkdir -p /tmp/zatom2-molstar
curl --fail --location https://registry.npmjs.org/molstar/-/molstar-5.11.0.tgz \
  --output /tmp/zatom2-molstar/molstar.tgz
tar -xzf /tmp/zatom2-molstar/molstar.tgz -C /tmp/zatom2-molstar
PLAYWRIGHT_BROWSERS_PATH=/tmp/zatom2-playwright \
  /tmp/zatom2-visualization-venv/bin/python \
  models/zatom2/docs/manuscript/visualization/render.py \
  --molstar-viewer /tmp/zatom2-molstar/package/build/viewer
```

Before drawing a single frame, the renderer checks the Mol\* bundle checksum and every structure file hash. It renders locally inside headless Chromium using CPU WebGL (SwiftShader) with all outbound network requests blocked—so structures are never uploaded to `molstar.org`—and exports `1400 × 1100` images, trimming only outer white margins before PDF assembly. Any empty frame or clipped geometry fails the build. Use `--output DIR` to write PDFs and audits to a temporary folder, or `--galleries omol25 omat24` to rebuild specific galleries while keeping other PDFs intact. (Minor pixel differences can still appear across GPU/driver stacks while coordinates remain identical.)

**Visual conventions:**
- **Molecules:** Element-colored ball-and-stick views including explicit hydrogens, oriented along each structure's principal axes.
- **Crystals:** Element-colored spheres shown in a `2 × 2 × 2` repeating supercell (eight unit-cell copies, verified by rendered atom count) with the original unit cell outlined in gray and a fixed oblique camera angle. Saved mmCIFs record `P1` symmetry without inferring or imposing higher space groups.
- **Proteins & binder complexes:** Mol\* ribbons colored from start (blue) to end (red) along the chain—not a confidence color scale—oriented along principal axes.

Camera snapshots and rendered atom counts are logged in `../figs/molstar_render_audit.json`. After rendering, compile `../iclr2027_conference.tex` with its bibliography to inspect Appendix C; LaTeX needs only the six checked-in PDFs.

---

## OMol25 / OMat24 Latent-Space PCA Comparison

`../figs/subset_embeddings_pca.pdf` places Base **Zatom-2 (IV)** (pretrained without energy and force heads) side-by-side with Base **Zatom-2 (V)** (pretrained with energy and force supervision) across the combined corpus, OMol25 alone, and OMat24 alone using identical colors and validation structures. Both models use EMA weights at step `97,500` (zero-based epoch 79) with force conditioning switched off during extraction. Remember that Configuration V also shifts task probabilities from `0.5/0.5` (generation / structure) to `0.34/0.33/0.33` (generation / structure / MLIP) and adds rotation-consistency regularization, so this plot compares the two complete pretraining recipes rather than isolating one loss term.

### Re-plotting directly from checked-in archives (no GPU or checkpoints required)

```bash
# Full six-panel appendix comparison
OPENBLAS_NUM_THREADS=4 uv run --no-sync python \
  scripts/plot_zatom2_subset_embeddings.py plot

# Compact two-panel main-text figure (reuses exact saved coordinates without refitting)
uv run --no-sync python scripts/plot_zatom2_subset_embeddings.py plot-main
```

The `subset_embeddings_without_properties.npz` and `subset_embeddings_with_properties.npz` archives hold mean-pooled final atom-decoder representations, element fractions, atom counts, chemical labels, and per-structure checksums, paired with `_provenance.json` manifests recording checkpoint, preprocessing, manifest, and archive hashes (plotting refuses to compare mismatched inputs). Diagnostics and coordinates live in `subset_embeddings_results.json` and `subset_embeddings_pca.csv`, and `subset_embeddings_checkpoint_comparison.json` logs saved training counters, task frequencies, and config diffs. The earlier large-model archive (`subset_embeddings.npz`) is kept purely for historical reference. `plot-main` writes `subset_embeddings_joint_pca.pdf` and `.png` with identical panel colors and ordering.

### Re-extracting representations from local checkpoints

`subset_embeddings_samples.json` freezes the exact **1,472 validation structures** (128 per molecular group and 64 per crystal subset, drawn without replacement using seed `20260922` from structures with 2–512 atoms; "neutral organics" pools ANI-2x, OrbNet Denali, and GEOM-ORCA6 without artificial rebalancing). Both models replay those exact shard and row IDs with every atom—including hydrogens—retained.

To repeat extraction into a fresh directory with local paths to `zatom2-table1-joint-ablation` (`BASE_WITHOUT_EF`) and `zatom2-table1-joint-properties-ablation` (`BASE_WITH_EF`):

```bash
for variant in without_properties with_properties; do
  checkpoint="$BASE_WITHOUT_EF"
  if [ "$variant" = with_properties ]; then checkpoint="$BASE_WITH_EF"; fi
  DEBUG=false OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 uv run --no-sync python \
    scripts/plot_zatom2_subset_embeddings.py extract --variant "$variant" \
    --checkpoint "$checkpoint" --preprocessing-checkpoint "$BASE_WITH_EF" \
    --output logs/subset_embeddings_repeat
done
OPENBLAS_NUM_THREADS=4 uv run --no-sync python \
  scripts/plot_zatom2_subset_embeddings.py plot \
  --output logs/subset_embeddings_repeat
```

Extraction runs on one GPU per model, never downloads weights, and refuses to overwrite existing archives. Both checkpoints share the supervised Base model's exact MLIP preprocessing, evaluating clean reference coordinates, known elements, and native charge/spin in a single forward pass at flow time `1` with no force conditioning or random augmentation. A forward hook captures decoded atom features (`Q_L`) from `diffusion_module.backbone` before any task head—letting both models be probed identically—and verifies exact equality with `predict_properties(..., return_embeddings=True)` on one example per domain for the supervised model (after removing the singleton diffusion axis).

> [!NOTE]
> **Interpreting PCA projections and neighborhood purity:** Each panel fits an independent centered PCA with equal structure weights and no channel standardization or vector normalization. Because principal axes are not aligned across checkpoints, do not compare raw axis signs, coordinates, or visual cluster areas directly between columns. Full-space Euclidean 10-nearest-neighbor subset purity (excluding the query itself) is benchmarked against simple element-fraction vectors and exact random-label expectations; these are descriptive statistics on one matched sample and one checkpoint per recipe, and do not isolate physical similarity independently of composition, size, periodicity, electronic metadata, or near-neighbor conformers.

---

## References

- [Zatom-1, Appendix C.2](https://arxiv.org/html/2602.22251v4#A3.SS2)
- [Mol\* Viewer](https://molstar.org/)
- [Sehnal et al., 2021](https://doi.org/10.1093/nar/gkab314)
- [OMol25: Source Domains and Community Datasets](https://arxiv.org/html/2505.08762v2)
