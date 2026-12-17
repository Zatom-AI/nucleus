# SPINDR Protein and Ligand-Pose Scoring Guide

This companion guide turns completed **SPINDR** protein–ligand co-folding runs into audited checkpoint, backbone, and candidate CSV tables, adds protein-aligned ligand-pose accuracy (RMSD), and plots checkpoint sweeps. The tools support both post-hoc **LigandMPNN** sequence redesign and Zatom-2's **directly generated** amino-acid sequences. Raw CSV outputs, checkpoints, and predicted structures remain external to Git.

---

## How Ligand-Pose Self-Consistency Is Defined

When evaluating a designed drug-binding pocket, we want to know not just whether the protein folds into the designed shape, but also whether the bound small-molecule drug ends up sitting in the exact same spot inside that pocket:

1. **Align the protein first:** Protein self-consistency error (`scRMSD`) aligns matching alpha-carbon atoms between the generated design and the `ESMFold2-Fast` co-fold using a rigid 3D rotation and translation (proper Kabsch alignment, with mirror reflections rejected).
2. **Score the ligand in the protein's frame:** Ligand-pose RMSD applies **that exact same protein alignment** to the co-folded small molecule, then measures heavy-atom distance against the original conditioning ligand motif (`LA0`) in the generated CIF. There is **no independent alignment of the ligand by itself**.

Because the ligand is evaluated inside the protein's frame, global protein folding errors naturally carry over into the ligand score. This makes ligand-pose RMSD a strict check of pocket-level self-consistency relative to the generated design, distinct from protein designability itself. Checkpoint selection continues to use the equal-weight, min-max-normalized designability/diversity/novelty rule in `evaluate_spindr_ligand_binder.py aggregate-sweep`.

### Exact chemical matching rules

The reference `.sdf` file supplies chemical bond graphs and atom correspondence, while target 3D coordinates come from the generated `LA0` motif. Predicted ligand atom names follow the pinned ESMFold2 convention (`CanonicalRankAtoms(AddHs(MolFromSmiles(smiles)))`), verifying every atom name, element, and count. To handle symmetric chemical groups fairly, RMSD takes the minimum over exact RDKit graph isomorphisms preserving bond order, formal charge, isotope, and specified stereochemistry (enumeration fails safely if it hits its symmetry cap). Note that this revision does not normalize alternative resonance forms or tautomers, so symmetry handling may differ from docking benchmarks.

### Three exported ligand-pose summaries

Each candidate row stores `ligand_pose_rmsd_A`, while checkpoint summaries export three complementary averages (with explicit defined and failed counts, leaving missing entries blank):

| Checkpoint Column | What It Measures |
| --- | --- |
| `mean_all_candidate_ligand_pose_rmsd_A` | Average ligand-pose RMSD across every scored candidate sequence. |
| `mean_ligand_pose_rmsd_at_best_protein_A` | Ligand-pose RMSD of the **same** candidate chosen by lowest protein `scRMSD` (ties pick the smallest sequence index), averaged over backbones. |
| `mean_min_ligand_pose_rmsd_A` | Lowest ligand-pose RMSD per backbone, averaged over backbones (may select a different candidate than the protein-best criterion). |

As an integrity check, the scorer recomputes protein `scRMSD` and confirms it matches the cached value within `1e-6 Å`. If any pose cannot be scored, it writes diagnostic rows and exits with a non-zero status rather than silently dropping failures.

---

## Setting Up the Lightweight CPU Analysis Environment

Scoring cached structures runs entirely on CPU and requires only NumPy, RDKit, Gemmi, and Matplotlib (validated with NumPy `1.26.4`, RDKit `2026.09.1`, Gemmi `0.7.5`, and Matplotlib `3.11.0`):

```bash
uv venv .venv-spindr-metrics
uv pip install --python .venv-spindr-metrics/bin/python \
  numpy==1.26.4 rdkit==2026.9.1 gemmi==0.7.5 matplotlib==3.11.0 pytest==8.4.2
```

(To run fresh generation or GPU co-folding, use the full Zevals evaluation environment described in [protein_evaluation.md](../../docs/protein_evaluation.md).)

Make sure your environment can read the frozen manifest, each completed evaluation's `per_sample/*.json` and `summary.json`, and all referenced structure files—generated CIFs, protein PDBs, reference ligand SDFs, and co-fold CIFs. CSV files alone cannot reconstruct missing 3D coordinates, and copying old CSVs without their referenced structures will not relocate source files across machines.

---

## Collecting and Scoring Cached Runs (Zero Oracle Calls)

From the repository root, export paths to your frozen manifest (`SPINDR_MANIFEST`), completed LigandMPNN and Direct evaluation directories (`LM_EVAL`, `DIRECT_EVAL`), and a fresh output folder (`ANALYSIS_OUT`). Pass `--cohort <model> <method> <step> <eval_dir>` once for each checkpoint or model you want to include:

```bash
PYTHON=.venv-spindr-metrics/bin/python
"$PYTHON" scripts/spindr_metrics/collect_metrics.py \
  --manifest "$SPINDR_MANIFEST" \
  --cohort Zatom-2 LigandMPNN 50000 "$LM_EVAL" \
  --cohort Zatom-2 Direct 50000 "$DIRECT_EVAL" \
  --output "$ANALYSIS_OUT/raw"
"$PYTHON" scripts/spindr_metrics/score_ligand_pose.py \
  --results "$ANALYSIS_OUT/raw" --output "$ANALYSIS_OUT/pose" --workers 4
"$PYTHON" scripts/spindr_metrics/plot_ligand_pose.py \
  --results "$ANALYSIS_OUT/pose" --output "$ANALYSIS_OUT/plots"
```

The default protocol expects **96 backbones per cohort**, **8 LigandMPNN sequences per backbone**, and **1 directly generated sequence** (override with `--expected-backbones` and `--ligandmpnn-sequences` for a custom collection/scoring protocol; note that the direct companion and validator below strictly enforce the original `96 × (8 + 1)` budget).

`collect_metrics.py` rejects missing or extra sample IDs, duplicate sequence indices, incomplete cohorts, and inconsistent summaries. Designability always divides by the full backbone count, undefined interface scores are counted explicitly, native `ipTM` and directional `A→L ipSAE2` averages include all candidates, and diversity and novelty carry forward directly from the main evaluator's headline metrics.

`score_ligand_pose.py` writes `checkpoint_metrics.csv`, `per_backbone_metrics.csv`, `per_candidate_metrics.csv`, resumable per-backbone caches, and `ligand_pose_audit.json` (logging input hashes and software versions) while preserving all existing metric columns. Always feed unaugmented tables into the scorer; cached results are reused only when code, input, and structure hashes match. Passing `--limit-backbones` is strictly a smoke check and cannot be plotted as a complete sweep. The plotting script gracefully handles any completed subset of checkpoints and marks missing combinations as unavailable.

---

## Adding Directly Generated-Sequence Co-Folds

The main SPINDR evaluator already handles structure generation, LigandMPNN redesign, protein designability, native `ipTM`, directional `ipSAE2`, diversity, novelty, and checkpoint ranking. To test how well Zatom-2's *own* generated amino-acid sequences fold around the ligand without post-hoc LigandMPNN redesign, `scripts/evaluate_spindr_ligand_binder_direct.py` extracts residue identities straight from the same generated backbones and checks their provenance.

After completing a standard LigandMPNN evaluation (`generate`, `score --keep-refold-cifs`, and `aggregate --expected-samples 96`), validate the source cohort first:

```bash
"$EVAL_PYTHON" scripts/spindr_metrics/validate_cohort.py cohort \
  --method ligandmpnn --eval-dir "$LM_EVAL" --manifest "$SPINDR_MANIFEST"
"$EVAL_PYTHON" scripts/evaluate_spindr_ligand_binder_direct.py validate-source \
  --source-eval-dir "$LM_EVAL" --eval-dir "$DIRECT_EVAL" \
  --manifest "$SPINDR_MANIFEST"
```

> [!WARNING]
> **GPU oracle budget:** The `score` step below runs **96 new ligand-bound (`holo`) ESMFold2-Fast predictions**—one per generated sequence. Launch it only on an allocated GPU when you intend to spend that compute budget.

```bash
"$EVAL_PYTHON" scripts/evaluate_spindr_ligand_binder_direct.py score \
  --source-eval-dir "$LM_EVAL" --eval-dir "$DIRECT_EVAL" \
  --manifest "$SPINDR_MANIFEST" --device cuda
"$EVAL_PYTHON" scripts/evaluate_spindr_ligand_binder_direct.py aggregate \
  --source-eval-dir "$LM_EVAL" --eval-dir "$DIRECT_EVAL" \
  --manifest "$SPINDR_MANIFEST" --spindr-data-dir "$SPINDR_DATA_DIR"
```

Defaults match the recorded sweep: `ESMFold2-Fast` with three trunk loops, 50 sampling steps, one holo prediction per sequence, native global co-fold `ipTM`, and directional `A→L ipSAE2` with ligand scale `d0=2 Å` and `all_pairs=True`, with no extra protein-only prediction or pLDDT filter. Together, LigandMPNN and Direct scoring total `768 + 96 = 864` co-folds per checkpoint. Direct scoring supports `--num-shards`, `--shard-index`, and hash-verified cache reuse; aggregation requires `TM-align` and the same training-set novelty references as the main evaluator.

---

## Running the Regression Tests

Inside an environment with `pytest` and Biotite installed, run the standalone SPINDR test suite (`--noconftest` skips unrelated Foundry test fixtures):

```bash
python -m pytest --noconftest tests/test_spindr_ligand_pose.py \
  tests/test_spindr_metrics_tables.py tests/test_spindr_ligand_binder_direct.py -q
```

These tests verify rigid-motion invariance, confirm that ligand displacement is never fitted away by independent alignment, and check graph symmetry, chirality, mirror-reflection rejection, canonical atom naming, missing-score denominators, candidate selection, sample budgets, and direct-sequence provenance. Cached-structure checks can also compare output tables against an archived sweep without calling any GPU oracle.
