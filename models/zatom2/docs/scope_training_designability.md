# SCOPe-2k Training-Set Designability Baseline

To contextualize how well Zatom-2's generated protein backbones refold, this study measures the exact same designability benchmark across all **2,000 experimental training structures** in `data/scope/rungs/seed0/scope_2000.csv`. Rather than folding each protein's native sequence, we follow the paper's SCOPe-2k transfer protocol verbatim—designing eight fresh SolubleMPNN sequences per experimental backbone and checking whether `ESMFold2-Fast` recovers the original 3D fold.

---

## Headline Results (September 19, 2026)

**Experimental SCOPe-2k training-set designability: 58.20% (1,164 / 2,000 domains).** All 16,000 independent refolds finished cleanly, and recomputing the pass count directly from the exported per-refold CSV reproduced the JSON aggregate identically.

| Cohort | Domains Evaluated | Designability ($\uparrow$) | Mean Best-of-8 scRMSD (Å, $\downarrow$) | Mean Best-of-8 scTM ($\uparrow$) |
| --- | ---: | ---: | ---: | ---: |
| **SCOPe-2k experimental training structures** | 2,000 | **0.5820** | **2.1824** | **0.8812** |
| 96-backbone checkpoint sweep: no pretraining | 96 | 0.760 | 1.317 | 0.915 |
| 96-backbone checkpoint sweep: generation + structure | 96 | 0.865 | 1.084 | 0.929 |
| 96-backbone checkpoint sweep: generation + structure + energy/forces | 96 | 0.896 | 1.057 | 0.939 |

Across the 2,000 experimental structures, the median best-of-eight self-consistency error (scRMSD) is **1.2041 Å** and the median best-of-eight structural similarity (scTM) is **0.93245**. Matching our main evaluator, minimum RMSD and maximum TM-score are selected independently across each backbone's eight refolds.

Looking closely at backbone completeness, the 1,980 structures with all four backbone atoms (`N`, `CA`, `C`, `O`) present at every residue pass at **58.48% (1,158 / 1,980)**, while the remaining 20 structures—each missing a single carbonyl oxygen (`O`) atom—pass at **30.0% (6 / 20)** for the reason explained below. Note that these figures are point estimates from a single sequence-design sweep over the entire training set, whereas the generated cohorts in the 96-backbone checkpoint sweep follow a separate held-out length distribution.

---

## Evaluation Protocol

- **Sequence design:** SolubleMPNN (`solublempnn_v_48_020`) generates eight sequences per domain at temperature `0.1` and backbone noise `0.02`. Each domain's random seed is derived from the first four bytes of `SHA256(domain ID)` interpreted as an unsigned big-endian integer, keeping sequence sampling deterministic regardless of GPU sharding or job resumption.
- **Structure refolding:** `ESMFold2-Fast` (revision `c6c7958d63f5f2f1f0fed0bb9462316f8ccceea6`) runs with three trunk loops, 50 sampling steps, one prediction per sequence, and its fixed seed `0`.
- **Pass criterion:** A domain passes if the lowest of its eight alpha-carbon rigid-alignment errors (Kabsch RMSD) is **strictly below 1.5 Å**, with no per-residue confidence (pLDDT) filter and all 2,000 domains kept in the total count.
- **Preparing experimental backbones:** Inputs take the first structural model and Biopython's default alternate conformations, keeping only observed `N`, `CA`, `C`, and `O` atoms. Residues are renumbered consecutively in chain `A` so ProteinMPNN never inserts missing residues across source numbering gaps. Atomic coordinates stay untouched—every prepared structure is checked for exact alpha-carbon coordinate identity, and every length matches the training CSV. All 2,000 structures have complete `N`, `CA`, and `C` atoms; the 20 domains missing a single `O` atom are retained without guessing missing coordinates. Because SolubleMPNN masks any residue missing an `N`/`CA`/`C`/`O` atom and leaves its native amino acid fixed, one position remains fixed in each of those 20 domains. Reporting both the full 2,000-domain rate and the 1,980-domain complete-backbone subset keeps this quirk transparent without excluding any training domain.
- **Cohort coverage:** The 2,000 training domains span 488 SCOPe folds ranging from 20 to 128 residues (mean `94.882`, median `98`). Domain IDs and lengths match the exact training CSV used in our saved 96-backbone checkpoint sweeps, giving the true base rate of the full training set rather than a length-matched subsample.

---

## Reproducing the Study

The evaluation driver lives at `scripts/evaluate_scope_training_designability.py`. Run the three stages from the repository root inside a compatible Zevals ESMFold2 environment:

```bash
python scripts/evaluate_scope_training_designability.py prepare \
  --output logs/analysis/scope_training_base_rate --shards 16

# Run each shard on an allocated GPU, substituting its index and local model path.
python scripts/evaluate_scope_training_designability.py run \
  --output logs/analysis/scope_training_base_rate --shard 0 \
  --model /path/to/pinned/ESMFold2-Fast

# Requires all 16 completed shards and exactly eight refolds per domain.
python scripts/evaluate_scope_training_designability.py summarize \
  --output logs/analysis/scope_training_base_rate
```

The script writes the input manifest, coordinate audit, per-refold CSV, per-domain measurements, subset summaries, and coverage checks inside your chosen output folder—archive them alongside any reproduction run (original cluster logs and accounting records are excluded from the public repository).

> [!NOTE]
> **Pinned historical model revisions:** When comparing against our reported baseline, use the exact oracle revisions below:
> - Biohub Transformers commit `ef32577f55da19a4989cd7b22e004dc43a4998cb` (recovered from the `huggingface/transformers` GitHub archive after the original Biohub fork URL became unavailable)
> - ESM commit `26b0bc2b771e3e419ea74f445a5f35cc094a1509`
> - ESMC-6B snapshot `45b0fa5d7fb06faefbd5e3b89bdcef35d564e79a` (referenced by a run-local copy of the historical ESMFold2 config)
