# Protein Generation and Binder Evaluation

This guide walks through evaluating Zatom-2's biological transfer models from Tables 3, 11–12, and 24 of the [ICLR 2027 paper](https://openreview.net/forum?id=1YLDlrCVvr): generating protein folds on **SCOPe-2k**, testing whether an independent folding model recovers those 3D shapes, measuring fold novelty and diversity, and scoring small-molecule drug-binding pockets on **SPINDR**.

Before starting, prepare the frozen SCOPe domain lists and experimental structures as described in the [data preparation guide](data.md).

---

## Setting Up the Isolated Refolding Environment

Generate protein structures inside your main Nucleus environment, then run sequence design and ESMFold2 refolding inside a dedicated Python 3.12 environment so oracle dependencies never collide with training packages:

```bash
uv venv --python 3.12 .venv-protein-eval
uv pip install --python .venv-protein-eval/bin/python \
  -e './models/zevals[proteins-esmfold2]'
.venv-protein-eval/bin/zevals setup --tools usalign,mmseqs
.venv-protein-eval/bin/zevals setup --checkpoints soluble_mpnn
```

Before submitting jobs to offline compute nodes, pre-download `ESMFold2-Fast`, its ESMC stem, and Chemical Component Dictionary (CCD) assets through the pinned Zevals oracle configuration, ensuring your account has access to the gated model weights. Note that while AtomWorks normally falls back to Biotite's built-in CCD, our seeded protein-generation script explicitly requires a readable local CCD mirror pointed to by `CCD_MIRROR_PATH` (set this up using the [AtomWorks setup guide](https://github.com/amorehead/atomworks)).

---

## Generating the Frozen Protein Cohorts

First install the checkpoint you want to evaluate—for example, our Table 3 Base model transferred from chemistry and physics pretraining:

```bash
nucleus install zatom2-table3-scope-from-joint-properties-force-conditioned
```

The commands below construct the exact **1,027-backbone in-range cohort** (13 generated backbones at every integer length from 50 to 128 amino acids), run deterministic seeded generation, and extract clean protein backbone PDBs:

```bash
mkdir -p logs/protein-paper
python scripts/make_scope_unconditional_inputs.py \
  --scope-csv data/scope/rungs/seed0/scope_4000.csv \
  --exclude-csv data/scope/rungs/seed0/scope_2000.csv \
  --output-json logs/protein-paper/inputs.json \
  --manifest-json logs/protein-paper/inputs.manifest.json \
  --lengths "$(seq -s, 50 128)" --samples-per-length 13 --seed 1
python scripts/generate_scope_seeded.py --package zatom2 \
  --checkpoint /path/to/installed/protein-checkpoint.ckpt \
  --inputs logs/protein-paper/inputs.json \
  --output logs/protein-paper/generated --seed 42
python scripts/extract_protein_backbones.py \
  --input-dir logs/protein-paper/generated \
  --output-dir logs/protein-paper/backbones
```

Repeat generation with seeds **`43`** and **`44`** into fresh output directories using the exact same checkpoint and length manifest. Per-sample random streams are derived deterministically from each sample ID, so results remain identical regardless of GPU sharding or job resumption, and completion records bind every request to its seed and output CIF hash.

To build the **length-extrapolation cohort** (lengths longer than any protein seen during SCOPe-2k training), pass `--lengths "$(seq -s, 129 256)" --samples-per-length 8 --allow-ood-fixed-lengths`. This yields exactly **1,024** backbones—keep all 1,024 in your scoring counts (the manuscript caption phrases this more loosely than the archived evaluator, so do not silently adjust the count). Optional long-length stress cohorts test lengths `384` and `512` with `64` samples each.

---

## Refolding, Designability, Novelty, and Diversity

### Self-consistency refolding

For every generated backbone, SolubleMPNN designs eight candidate amino-acid sequences (temperature `0.1`, backbone noise `0.02`), and `ESMFold2-Fast` independently predicts the 3D structure of each sequence (three trunk loops, 50 sampling steps, one prediction per sequence, seed `0`):

```bash
.venv-protein-eval/bin/python scripts/run_scope_self_consistency_shard.py \
  --shard-index 0 --zevals-dir models/zevals \
  --backbone-dir logs/protein-paper/backbones \
  --zevals-output-dir logs/protein-paper/refolds \
  --progress-json logs/protein-paper/progress.json \
  --structure-predictor esmfold2 --esmfold-model-name biohub/ESMFold2-Fast \
  --mpnn-num-sequences 8 --mpnn-temperature 0.1 --mpnn-backbone-noise 0.02 \
  --mpnn-seed 42 --esmfold2-num-loops 3 --esmfold2-num-sampling-steps 50 \
  --esmfold2-num-samples 1 --esmfold2-seed 0 \
  --sc-rmsd-threshold 1.5 --sc-atom CA --tmalign-bin TMalign
python scripts/collect_zevals_self_consistency.py \
  --backbone-dir logs/protein-paper/backbones \
  --zevals-output-dir logs/protein-paper/refolds \
  --out-json logs/protein-paper/self_consistency.json \
  --out-csv logs/protein-paper/refolds.csv \
  --sc-rmsd-threshold 1.5 --sc-atom CA
```

Match `--mpnn-seed` to the generation replicate seed (`42`, `43`, or `44`), and keep every generated backbone and all eight refolds in your accounting. A backbone counts as **designable** if the lowest alpha-carbon coordinate error (scRMSD) among its eight refolds is **strictly below 1.5 Å**, with no per-residue confidence (pLDDT) filter applied.

### Structural novelty and fold diversity

First prepare canonical TM-align reference structures from the 2,000 SCOPe training domains:

```bash
python scripts/prepare_scope2k_canonical_tmalign_targets.py \
  --input-dir data/scope/rungs/seed0/pdb_2000 \
  --output-dir artifacts/scope-targets
```

Then run `compute_scope_advanced_novelty_diversity.py` on your `self_consistency.json` summary (use `--help` for parallel worker and merge options). It computes exact structural similarity against all training domains—reporting query-normalized $\mathrm{TM}_q$ alongside the length-corrected symmetric metrics $\mathrm{TM}_{\mathrm{geo}} = \sqrt{\mathrm{TM}_q\mathrm{TM}_t}$ and $\mathrm{TM}_{\mathrm{avg}} = \frac{1}{2}(\mathrm{TM}_q + \mathrm{TM}_t)$ featured in ICLR 2027 Tables 3 and 11–12—and clusters designable backbones into distinct folds:

- **Novel fold:** maximum TM-score against every training domain is strictly below `0.5`.
- **Distinct structural cluster:** folds are grouped together when their pairwise TM-score is at least `0.5`.
- **Joint sequence–structure cluster:** additionally requires at least 10% sequence identity and 70% bidirectional alignment coverage.

> [!IMPORTANT]
> **Freeze one checkpoint before final evaluation.** In the paper, every model's training step is chosen upfront using a 96-backbone validation sweep—never select a different checkpoint step for each of the three final inference seeds. Always report the mean and sample standard deviation across seeds `42`, `43`, and `44`, and retain per-seed tables and any failed samples. (The external RFdiffusion3 baseline checkpoint used for comparison in the paper is outside the released Zatom-2 registry; see [release status](release_status.md).)

---

## SPINDR Drug-Binding Pocket Evaluation (Table 24)

To evaluate ligand-conditioned protein binders around held-out small-molecule drugs, create a dedicated Python 3.12 environment bundling `zevals[proteins-esmfold2,ipsae2]` and PoseBusters:

```bash
bash scripts/setup_spindr_eval_venv.sh
```

Run the full evaluation pipeline—combining LigandMPNN sequence redesign, ligand-bound (`holo`) ESMFold2-Fast co-folding, directional `ipSAE2` interface confidence, PoseBusters protein–ligand clash checks, and UMA-S-1p2 pocket intermolecular force scoring—with `scripts/evaluate_spindr_ligand_binder.py`. To additionally test Zatom-2's directly generated amino-acid sequences without post-hoc redesign, use `scripts/evaluate_spindr_ligand_binder_direct.py`.

For full ligand-pose alignment definitions, cached table aggregation, and cohort verification commands, consult the [SPINDR metrics companion guide](../scripts/spindr_metrics/README.md) and the [Zevals ipSAE2 guide](../models/zevals/docs/ipSAE2-guide.md).
