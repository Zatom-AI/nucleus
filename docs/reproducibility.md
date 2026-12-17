# Reproducing the Zatom-2 Paper

This guide maps every major experiment, ablation, transfer run, and figure in our camera-ready [**ICLR 2027 manuscript**](https://openreview.net/forum?id=1YLDlrCVvr) ([`iclr2027_conference.tex`](../models/zatom2/docs/manuscript/iclr2027_conference.tex))—including its appendices—to the exact commands that reproduce it.

> [!NOTE]
> **How Hydra config names map to final ICLR 2027 numbering:** While all CLI checkpoint names follow the final ICLR 2027 table and figure numbers, a few Hydra experiment filenames preserve numbering from an earlier draft: `paper-table3-*` pretraining configs correspond to final **Table 1**, `paper-table4-scope` corresponds to final **Table 3**, and `paper-figure1-*` corresponds to final **Figure 3**. Check the [release status summary](release_status.md) for any external artifacts needed for a full reproduction.

**In this guide:**
[Environment and Launch Basics](#environment-and-launch-basics) ·
[Pretraining Ablations and Scaling](#pretraining-ablations-and-scaling) ·
[Generation, Force Control, and Structure Prediction](#generation-force-control-and-structure-prediction) ·
[Standard Molecule and Crystal Benchmarks](#standard-molecule-and-crystal-benchmarks) ·
[Energy and Force Finetuning](#energy-and-force-finetuning-table-10) ·
[Protein Transfer on SCOPe-2k](#protein-transfer-on-scope-2k-table-3-and-table-11) ·
[Drug-Binding Pockets on SPINDR](#drug-binding-pockets-on-spindr-appendix-e9-table-24) ·
[Representation Analyses, Diagnostics, and Figures](#representation-analyses-diagnostics-and-figures)

---

## Environment and Launch Basics

Start from the pinned root lockfile, Python 3.12, and prepared datasets described in the [data preparation guide](data.md). Full paper runs were trained on 80 GB NVIDIA A100 GPUs and require thousands of GPU hours in total; per-experiment compute estimates are listed in the manuscript. Training writes CSV logs by default, with Weights & Biases optional. With every reproduction run, save the Git commit hash, `uv.lock`, input hashes, resolved configuration, random seeds, and checkpoint SHA-256 so results remain fully auditable.

The portable launcher `scripts/train_paper.py` automatically scales gradient accumulation to preserve the paper's effective optimizer token batch across different GPU counts, and can preview the exact underlying command with `--dry-run`. It runs inside whatever compute allocation you already hold rather than requesting cluster jobs on its own:

```bash
python scripts/train_paper.py paper-table3-joint-properties-force-conditioned \
  --nodes 1 --devices 4 --dry-run
python scripts/train_paper.py paper-table3-joint-properties-force-conditioned \
  --nodes 1 --devices 4
```

When training across multiple nodes, launch within an allocation configured for Lightning Fabric distributed data parallel (DDP) training with one process per GPU and consistent rendezvous settings, passing your real `--nodes` and `--devices` counts. At our reference scale of 64 GPUs, Small and Base runs use one accumulation step with a 7,168-token cap per GPU, while Large, QM9/MP20, and energy/force finetuning runs use two accumulation steps with a 3,584-token cap per GPU. Smaller GPU allocations automatically raise the number of accumulation steps to hold that effective batch budget steady. Because batches use dynamic packing, the token budget acts as an upper ceiling rather than a fixed count of structures. You may pass debugging overrides after `--`, but keep in mind that they alter the paper protocol.

---

## Pretraining Ablations and Scaling

Each row below links a configuration from the ICLR 2027 paper to its Hydra experiment file (passed to `scripts/train_paper.py`) and its published checkpoint name:

| Paper Setting | Hydra Experiment | Registered Checkpoint |
| --- | --- | --- |
| Table 1, Config I — Small (70M), molecule generation, no force conditioning | `paper-table1-zatom2-s-omol25-unconditional-without-force-conditioning` | `zatom2-table1-unconditional-no-force-ablation` |
| Table 1, Config II — Small (70M), molecule generation + force conditioning | `paper-table1-zatom2-s-omol25-unconditional-force-conditioned` | `zatom2-table1-unconditional-ablation` |
| Table 1, Config III — Small (70M), molecule generation + structure prediction + force conditioning | `paper-table1-zatom2-s-omol25-joint-force-conditioned` | `zatom2-table1-ablation` |
| Table 1, Config IV — Base (140M), molecules + crystals, generation + structure + force conditioning | `paper-table3-joint-force-conditioned` | `zatom2-table1-joint-ablation` |
| Table 1, Config V — Base (140M), molecules + crystals, all tasks + force conditioning | `paper-table3-joint-properties-force-conditioned` | `zatom2-table1-joint-properties-ablation` |
| Table 1, Config VI — Large (270M), molecules + crystals, all tasks + force conditioning | `paper-table3-zatom2-l-joint-properties-force-conditioned` | `zatom2-table1-zatom2-l-joint-properties-ablation` |
| Table 9 — Config V continued +10 epochs with restored `10/1/1` crystal weights | `paper-rebuttal-v-cont10-mat10-1-1` | `zatom2-table9-joint-properties-mat10-1-1` |
| Control — Base (140M), generation + structure, no force conditioning | `paper-table3-joint-without-force-conditioning` | *(train from config)* |
| Figure 3 — Base (140M), 500k structures/domain (80 effective epochs) | `paper-figure1-zatom2-500k-each-joint-properties-force-conditioned` | `zatom2-figure3-500k-joint-properties-ablation-epoch16` |
| Figure 3 — Large (270M), 500k structures/domain (80 effective epochs) | `paper-figure1-zatom2-l-500k-each-joint-properties-force-conditioned` | `zatom2-figure3-zatom2-l-500k-joint-properties-ablation-epoch16` |

### Shared pretraining recipe

Every pretraining run trains for 80 epochs with Adam at a learning rate of `1e-4`, drawing molecules and crystals with equal probability (with replacement) for 4,996,604 draws per mixed-domain epoch. When only generation and structure prediction are active, tasks are split evenly (`0.5/0.5`); adding energy and force prediction shifts the balance to `0.34/0.33/0.33`. Force conditioning is supplied on 80% of eligible generation and structure-prediction examples. All loss weights, warmup schedules, augmentations, crop caps, and architecture dimensions are stored directly inside the Hydra configs.

### Data scaling and the rebalanced crystal continuation

The **Figure 3** scaling runs restrict training to a fixed pool of 500,000 structures per domain while keeping the same total sampling budget as full-corpus training. Always compare models at matched *effective* epochs rather than treating one epoch as a single pass over the smaller pool—our registered Figure 3 endpoints correspond to 80 effective epochs (`epoch16`, saved at raw zero-based epoch 15).

For the **Table 9** crystal-weight control, continue Configuration V for 10 additional epochs (epochs 80–89) with `paper-rebuttal-v-cont10-mat10-1-1`. This restores the fractional-coordinate and crystal-lattice loss weights to `10/1/1` while keeping the energy, force, and rotation-consistency weights unchanged ($\lambda_E/\lambda_F/\lambda_{\mathrm{eq}} = 0.1/0.3/0.1$).

---

## Generation, Force Control, and Structure Prediction

To evaluate any Table 1 checkpoint, follow the commands in the [inference and property prediction guide](inference.md). The frozen generation manifests contain 1,000 targets per domain, and structure prediction evaluates 500 targets with a single generated candidate per target.

Force-conditioning accuracy is scored with the independent UMA-S-1p2 neural force field without post-hoc relaxation, using the `omol` head for molecules, the `omat` head for crystals, and a low-versus-high force cutoff of 1 eV/Å (or 2.5 eV/Å on ANI2x). Inference runs for 200 refinement steps with force-only classifier-free guidance set to scale `2`.

For OMol25 structure prediction, pass the validation bond sidecar database and set `evaluation.expected_num_samples=500`. The evaluator saves exact sample counts, computed scores, and full input provenance. Always report missing or failed oracle calls explicitly rather than computing averages over only the structures that succeeded.

---

## Standard Molecule and Crystal Benchmarks

To train Zatom-2 from scratch on the classic joint QM9 + MP20 benchmark and on GEOM-Drugs:

```bash
python scripts/train_paper.py \
  paper-table2-qm9-mp20-unconditional-without-force-conditioning --devices 4
python scripts/train_paper.py train-geom-drugs --devices 4
```

- **QM9 and MP20 (Table 2):** Training runs for up to 10,000 epochs. Score the resulting model with `zatom2 evaluate-table2`, following our dedicated [Table 2 evaluation guide](../models/zatom2/docs/table2_evaluation.md) for the pinned RDKit/OpenBabel/PoseBusters chemistry overlay and the isolated LeMat-GenBench crystal environment. The paper protocol draws 10,000 QM9 molecules and 2,500 MP20 crystals with seed `42` using 100-step EMA sampling.
- **GEOM-Drugs (Table 2a):** Trains for 80 completed epochs on the pinned processed GEOM split and generates 10,000 drug-like molecules (`zatom2-table2-geom-drugs-unconditional`). Score those samples with `scripts/evaluate_geom_zatom1.py` and `scripts/evaluate_geom_zatom1_supplement.py`, which evaluate validity, PoseBusters geometry checks, novelty, and diversity using the public [Zatom-1 evaluator](https://github.com/Zatom-AI/zatom).
- **MP20 crystal structure prediction (Table 20):** The released model is registered as `zatom2-table20-mp20-structure-prediction`. (The separate GEOM conformer-generation checkpoint remains outside the public registry.)

---

## Energy and Force Finetuning (Table 10)

You can evaluate any pretrained checkpoint's raw energy and force accuracy directly with `zatom2 evaluate-mlip`. To run the dedicated energy-and-force finetuning experiments in Table 10, bootstrap `paper-table3-finetune-joint-properties` from the saved **epoch checkpoint** of Configuration IV or V:

```bash
python scripts/train_paper.py paper-table3-finetune-joint-properties \
  --devices 4 --checkpoint /path/to/epoch-0079.ckpt --bootstrap
```

This configuration carries forward the pretraining epoch counter and stops at 120 completed epochs (40 additional epochs beyond raw epoch 79). It switches to full numerical precision, focuses 80% of batches on energy and force prediction (`0.1/0.1/0.8` across generation, structure prediction, and MLIP), and removes MLIP loss warmup.

The extended Configuration V finetune trains for another 120 epochs. Note that in the checkpoint registry, the `epoch240` identifier points to raw epoch 236 rather than 240—always match the exact raw epoch listed in the registry. When resuming an interrupted finetuning run on the same branch, pass `--checkpoint` *without* `--bootstrap`; exact mid-epoch continuation requires keeping the original GPU count, token budget, and accumulation settings.

---

## Protein Transfer on SCOPe-2k (Table 3 and Table 11)

To train a protein generator from scratch on the 2,000-protein SCOPe-2k split or transfer weights from a chemistry-pretrained Zatom-2 checkpoint:

```bash
# Train from scratch on SCOPe-2k
python scripts/train_paper.py paper-table4-scope --devices 4

# Transfer from a pretrained chemistry checkpoint (e.g., Config IV, V, or IV without force conditioning)
python scripts/train_paper.py paper-table4-scope --devices 4 \
  --checkpoint /path/to/epoch-0080.ckpt --bootstrap
```

The three Base pretrained starting points are Configuration IV, Configuration V, and Configuration IV without force conditioning. The launcher maintains 64 input proteins per optimizer update (16 GPU equivalents × 4 systems), four noisy views per protein, a 128-residue crop limit, and a 50,000-update budget. Passing `--bootstrap` deliberately starts a fresh branch—discarding incompatible optimizer state and adjusting the stopping epoch—rather than attempting an exact continuation of chemistry pretraining.

Checkpoints are chosen from a 96-backbone validation sweep with best-of-eight refolding before freezing the selected step for final evaluation:

- **Base (140M) selected global steps:** `25,000` (from scratch), `120,000` (from IV), `130,000` (from V), `125,000` (from IV without force conditioning), and `155,000` (from `10/1/1`-restored V, Table 11).
- **Small (70M, molecule-only pretraining) selected global steps (Table 11):** `35,000` (from scratch), `145,000` (from I), `135,000` (from II), and `140,000` (from III).

Follow the [protein evaluation guide](protein_evaluation.md) to generate and refold the 1,027 in-range backbones (50–128 residues) and 1,024 length-extrapolation backbones (129–256 residues) across three inference seeds (`42`, `43`, and `44`). Because training uses data seed `0`, the three inference replicates measure sampling variation rather than independent training runs; the abstract and tables report means and standard deviations across those repeats.

---

## Drug-Binding Pockets on SPINDR (Appendix E.9, Table 24)

Without changing a single layer of Zatom-2's architecture, the same model can hold a small-molecule drug fixed in 3D and design an all-atom protein pocket around it:

```bash
python scripts/prepare_spindr_ligand_binder.py --output-dir data/spindr
python scripts/train_paper.py paper-appendix-spindr-ligand-binder --devices 4
python scripts/train_paper.py paper-appendix-spindr-ligand-binder --devices 4 \
  --checkpoint /path/to/epoch-0079.ckpt --bootstrap
```

The SPINDR$\le$384 split represents each paired small-molecule ligand as centered single-atom tokens (`atom1`) held fixed in place while diffusing a full-atom protein binder (`atom14`). The dataset spans 23,955 training, 43 validation, and 137 test complexes with zero parent-PDB overlap across splits. The two manuscript checkpoints are registered as `zatom2-table24-spindr-no-pretraining` (step `35,000`) and `zatom2-table24-spindr-from-joint-properties-force-conditioned` (step `145,000`).

To score 1,000 generated complexes across seeds `42`, `43`, and `44` using LigandMPNN sequence design, complexed ESMFold2-Fast refolding, directional `ipSAE2` interface confidence, PoseBusters clash checks, and UMA-S-1p2 pocket intermolecular forces, follow the [protein evaluation guide](protein_evaluation.md) together with the [SPINDR metrics companion guide](../scripts/spindr_metrics/README.md).

---

## Representation Analyses, Diagnostics, and Figures

Every diagnostic experiment and figure script from the ICLR 2027 manuscript is included in the repository (under `scripts/` unless another path is shown):

| Paper Analysis or Figure | Included Script(s) |
| --- | --- |
| Figure 3 — Data and model scaling curves | `analyze_zatom2_figure2.py`, `recompute_zatom2_figure2_metrics.py`, `plot_zatom2_figure2_epochs.py` |
| Protein embedding clustering and localized single-residue edits | `probe_protein_embeddings.py`, `analyze_protein_embeddings.py` |
| Molecule/crystal subset and element embedding maps | `plot_zatom2_subset_embeddings.py`, `plot_zatom2_element_embeddings.py` |
| Cross-model representation alignment | `zatom2_representation_alignment.py` |
| Zero-shot single-step cleanup and force-dial sweeps (Tables 21–23) | `probe_zero_shot_relaxation.py`, `extract_rebuttal_diagnostics.py`, `summarize_rebuttal_exp4_force_sweep.py` |
| Rotation and translation consistency of energy/force predictions | `probe_atomistic_property_equivariance.py` |
| Protein fold novelty/diversity ($\mathrm{TM}_{\mathrm{geo}}$, $\mathrm{TM}_{\mathrm{avg}}$) and checkpoint plots | `compute_scope_advanced_novelty_diversity.py`, `evaluate_scope_rebuttal_exp2.py`, `plot_scope_self_consistency_comparison.py`, `plot_scope_novelty_diversity_comparison.py` |
| Raw protein stereochemistry, UMA energetics, native sequence, and ESMFold v1 cross-check (Tables 13–14) | `evaluate_scope_rebuttal_exp1.py` |
| OMol25 vs. SCOPe-2k data-leakage and homology audit (Table 15) | `audit_omol25_scope2k_overlap.py` |
| Table 9 / Table 11 `10/1/1` crystal-weight continuation summary | `summarize_rebuttal_v_continuations.py` |
| SPINDR binder evaluation and ligand-pose tables (Table 24) | `evaluate_spindr_ligand_binder.py`, `evaluate_spindr_ligand_binder_direct.py`, `scripts/spindr_metrics/` |
| Appendix C molecule, crystal, protein, and SPINDR 3D galleries | `models/zatom2/docs/manuscript/visualization/render.py` |
| Interactive 3D web trajectories for the project page | `prepare_project_page_trajectories.py` |

Run any script with `--help` to inspect its required local inputs. Compact embedding archives, frozen structure IDs, result tables, and rendered manuscript figures are already checked in under `models/zatom2/docs/manuscript/figs`. Scripts that plot full training curves require either the logs from your own reproduction run or the original archived histories—we never synthesize curves backward from summary tables.

### Building the manuscript and previewing the website locally

To compile the camera-ready ICLR 2027 PDF from LaTeX, run `latexmk -pdf iclr2027_conference.tex` inside `models/zatom2/docs/manuscript/` (the preprint is also posted on [arXiv](https://arxiv.org/abs/2610.11454)). To preview the interactive project page and Python API docs locally in your browser, start a static server from the repository root:

```bash
python -m http.server 8000 --directory models/zatom2/docs
```
