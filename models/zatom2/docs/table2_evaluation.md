# Reproducing the Zatom-2 Table 2 Evaluation

This guide walks through reproducing Zatom-2's Table 2 benchmark—joint molecule generation on **QM9** and inorganic crystal generation on **MP20**—using `zatom2 evaluate-table2`.

Out of the box, the command enforces the exact paper protocol: **10,000** QM9 generation attempts, **2,500** MP20 generation attempts, random seed `42`, smoothed exponential moving average (EMA) weights, and the checkpoint's native 100-step AF3 sampler. Every run writes out all generated structures, exact sample counts, cryptographic hashes, the resolved configuration, and complete LeMat-GenBench logs; it never inserts or guesses manuscript numbers.

Run all commands below from the Nucleus repository root. Before starting, prepare the QM9 and MP20 ASE-LMDB training partitions by following the [QM9 and MP20 data guide](../../../docs/qm9_mp20.md)—the evaluator reads those exact training splits to draw realistic atom counts.

**In this guide:**
[Pinned QM9 Chemistry Overlay](#pinned-qm9-chemistry-overlay) ·
[One-Time LeMat-GenBench Setup](#one-time-lemat-genbench-setup) ·
[Running an Evaluation](#running-an-evaluation) ·
[Optional CHGNet Pre-Relaxation](#optional-chgnet-pre-relaxation) ·
[Resuming and Running Individual Stages](#resuming-and-running-individual-stages) ·
[Reusing One Frozen Protocol Across Checkpoints](#reusing-one-frozen-protocol-across-checkpoints) ·
[Metric Definitions and Exact Counts](#metric-definitions-and-exact-counts) ·
[Output Directory Layout](#output-directory-layout) ·
[Reproducibility Boundaries](#reproducibility-boundaries)

---

## Pinned QM9 Chemistry Overlay

QM9 scoring follows [Zatom-1 Table 2 and Appendix B.3](https://arxiv.org/html/2602.22251v4#S3.T2) and its [released evaluator](https://github.com/Zatom-AI/zatom/blob/0d4676571d9958e1bc072fe57144451474d2e3ac/zatom/eval/molecule_generation.py). Because small updates to chemistry libraries can shift benchmark scores—in particular, PoseBusters `0.6` changed its internal-energy calculation compared to `0.5.1`—the Table 2 scorer strictly requires the four package versions pinned by that release: **RDKit 2025.3.5**, **OpenBabel-wheel 3.1.1.22**, **pymatgen 2024.11.13**, and **PoseBusters 0.5.1**.

> [!IMPORTANT]
> **Keep these legacy chemistry pins out of your main `.venv`.** Never install `table2_qm9.requirements.txt` directly with `uv pip install` or add it to `pyproject.toml`. Instead, layer it on demand inside a temporary `uv` environment for every Table 2 command.

Define this shell helper from the repository root:

```bash
table2() {
    uv run --no-sync \
        --with-requirements models/zatom2/docs/table2_qm9.requirements.txt \
        python -m zatom2.cli evaluate-table2 "$@"
}
```

Here `--no-sync` ensures `uv` never touches your main `.venv` or rewrites `uv.lock`, while `--with-requirements` spins up a separate temporary overlay carrying the exact four chemistry pins (downloaded wheels simply stay in your `uv` cache; see the [uv CLI reference](https://docs.astral.sh/uv/reference/cli/#uv-run)).

You can verify that your main environment stays untouched while the overlay sees PoseBusters `0.5.1`:

```bash
# Main environment: run again afterward to confirm its PoseBusters version is unchanged.
uv run --no-sync python -c \
    'import sys; from importlib.metadata import version; print(sys.prefix, version("posebusters"))'

# Temporary Table 2 overlay: this must print PoseBusters 0.5.1.
uv run --no-sync \
    --with-requirements models/zatom2/docs/table2_qm9.requirements.txt \
    python -c \
    'import sys; from importlib.metadata import version; print(sys.prefix, version("posebusters"))'
```

Use the `table2` helper for generation, scoring, *and* reporting (because the `report` stage recomputes QM9 numbers). The scorer logs every package version and hashes the PoseBusters implementation and configuration; its dedicated QM9 path leaves the rest of Nucleus's shared molecule evaluators completely unaffected.

---

## One-Time LeMat-GenBench Setup

LeMat-GenBench brings its own Python 3.11 PyTorch, PyTorch Geometric, MACE, ORB, and UMA dependency stack. Keep it isolated in its own directory rather than installing it into Nucleus's Python 3.12 environment.

Pick a fresh absolute directory path (the setup helper refuses to overwrite an existing folder):

```bash
export LEMAT_GENBENCH_DIR=$HOME/lemat-genbench-table2

(
    cd models/zevals
    bash scripts/setup_lematgenbench.sh "$LEMAT_GENBENCH_DIR"
)
export ZEVALS_LEMAT_GENBENCH_REPO="$LEMAT_GENBENCH_DIR"
```

Under the hood, the helper checks out LeMat-GenBench commit `58e6eae3e4a6c87c22171cf069123ecc4e2fa7e6`, verifies the SHA-256 of its committed `uv.lock`, and runs `uv sync --python 3.11 --frozen`. It skips Git LFS binary downloads because the upstream repository's LFS quota is exhausted, and our `structure-matcher` protocol does not use the affected augmented-BAWL files. Never run `uv lock` inside this checkout.

### Gated UMA access and pre-cached oracle weights

The comprehensive crystal benchmark relies on Meta FAIR's gated [`facebook/UMA`](https://huggingface.co/facebook/UMA) weights. Request access on Hugging Face, sign in on the account your evaluation job uses, and confirm authentication before scoring:

```bash
hf auth login
hf auth whoami
```

If an old `hf` binary on your `PATH` complains about a missing Python interpreter, call `.venv/bin/hf` directly (the evaluation launcher never modifies your login state or repairs external environments).

Before requesting a GPU allocation, follow our [oracle checkpoint download guide](table2_checkpoints.md) to download and hash-check the exact ORB, MACE, and UMA files, including UMA's atomic energy references. Keep ORB's `CACHED_PATH_CACHE_ROOT` on fast shared scratch storage to avoid file-locking stalls on home directories.

> [!WARNING]
> **Leave `data/convex_hulls/` absent inside the LeMat checkout.** Any local files placed there act as unversioned overrides of the pinned Hugging Face phase-stability references, so our adapter deliberately rejects them during manuscript runs. Also avoid upstream's `download_above_hull_datasets.py`, which fetches legacy references rather than the multi-MLIP hull inputs used here. Standard verified caches populated on first run can be reused offline on compute nodes; see the [Zevals LeMat-GenBench guide](../../zevals/docs/LeMat-GenBench-guide.md) for every frozen lock hash, upstream dataset revision, and known limitation.

---

## Running an Evaluation

Point the evaluator at your prepared QM9 and MP20 training shards and your installed checkpoint, choosing a brand-new output directory for every checkpoint or protocol:

```bash
export QM9_DATA_DIR="$(pwd)/data/qm9/raw/train_100k"
export MP20_DATA_DIR="$(pwd)/data/mp_20/raw/train_27138"
export ZEVALS_LEMAT_GENBENCH_REPO="$LEMAT_GENBENCH_DIR"

CHECKPOINT=/absolute/path/to/installed/paper-checkpoint.ckpt
OUTPUT=logs/evaluation/paper-table2-qm9-mp20-unconditional-without-force-conditioning/epoch-0100

table2 \
    "ckpt_path=$CHECKPOINT" \
    "out_dir=$OUTPUT"
```

The harness verifies that the checkpoint file exists and records its SHA-256—never reuse one epoch's output folder for another checkpoint.

With no stage filter specified, `table2` runs all five stages in sequence: `prepare`, `sample`, `score_qm9`, `score_mp20`, and `report`. Because both structure generation and multi-MLIP crystal scoring are substantial GPU jobs, running one stage at a time (shown below) is usually much easier to schedule on shared clusters.

---

## Optional CHGNet Pre-Relaxation

To evaluate the optional CHGNet pre-relaxed crystal variant alongside raw generated crystals, first install the isolated [CHGNet environment](../../zevals/docs/CHGNet-prerelaxation.md), then enable pre-relaxation during scoring:

```bash
bash models/zevals/scripts/setup_chgnet_prerelax.sh /absolute/path/to/chgnet-env
export ZEVALS_CHGNET_PYTHON=/absolute/path/to/chgnet-env/bin/python

table2 \
    "ckpt_path=$CHECKPOINT" "out_dir=$OUTPUT" \
    evaluation.mp20.prerelax.enabled=true \
    evaluation.resume=true
```

This matches FlowMM's exact pre-relaxation recipe: CHGNet `0.3.1` (bundled model `0.3.0`), the FIRE optimizer, ASE's historical `ExpCellFilter` with full unit-cell relaxation, force tolerance `fmax=0.1` eV/Å, and at most 1,500 steps. The original raw samples in `mp20/samples/` are never modified; relaxed structures are written into `mp20/chgnet_prerelax/cifs/` and passed to every LeMat-GenBench metric family.

Every CIF and completion record is saved cleanly all-or-nothing. If a structure fails to parse or hits a scientific relaxation failure, the original bytes are preserved with an explicit fallback status; finite but unconverged endpoints are kept and marked. Not a single structure is ever dropped from the 2,500-attempt total. By contrast, hardware or filesystem errors stop the job immediately instead of masquerading as scientific failures.

Result JSON and CSV files clearly distinguish `unrelaxed` from `chgnet-flowmm`. Use separate output directories for those two variants, and keep the same `prerelax.enabled` setting through both scoring and reporting. The CHGNet manifest records source and output file hashes, software versions, checkpoint details, convergence status, step counts, and energies. Note that this is an optional preprocessing step completely separate from the internal MLIP relaxations LeMat-GenBench performs during stability scoring.

---

## Resuming and Running Individual Stages

### Safe resumption after interruption

Run the CLI directly inside your GPU allocation—no cluster-specific wrapper is required. Passing `evaluation.resume=true` audits and reuses already-finished work at fine granularity:

- **Sampling** commits one eight-replica group at a time.
- **CHGNet pre-relaxation** commits each individual crystal CIF.
- **LeMat-GenBench** commits every individual ORB, MACE, and UMA relaxation as well as each completed full-set metric family; novelty additionally saves every structure's reference check, and uniqueness/SUN save comparison rows while preserving the exact full-set algorithm.

Any in-flight group, CIF, novelty query, or active comparison row interrupted by a timeout is cleanly recomputed on resume, while other in-progress families (such as distribution) restart cleanly from their family boundary. Global distribution, novelty, and uniqueness are always evaluated over the entire generated set together—never averaged across chunks. Partial adapter attempts are archived under `mp20/lematgenbench/resume_state/attempts/`. If the checkpoint, inputs, numerical settings, software versions, or GPU hardware have changed, resume refuses to mix mismatched work.

### Running the five stages individually

Keep identical checkpoint, output, dataset, seed, and protocol paths across all five commands. The initial `prepare` stage scans and hash-stamps both full training partitions (taking a few minutes without loading the model):

```bash
table2 "ckpt_path=$CHECKPOINT" "out_dir=$OUTPUT" evaluation.stages=prepare
table2 "ckpt_path=$CHECKPOINT" "out_dir=$OUTPUT" evaluation.stages=sample
table2 "ckpt_path=$CHECKPOINT" "out_dir=$OUTPUT" evaluation.stages=score_qm9
table2 "ckpt_path=$CHECKPOINT" "out_dir=$OUTPUT" evaluation.stages=score_mp20
table2 "ckpt_path=$CHECKPOINT" "out_dir=$OUTPUT" evaluation.stages=report
```

Both scoring stages read the saved CIF and metadata pairs without rerunning structure generation. Re-invoking `sample` on an existing folder requires `evaluation.resume=true` to reuse verified progress; never combine `resume` with `overwrite`, and always start a fresh `out_dir` if you change sampling settings.

### Reparsing raw crystal results without rerunning MLIPs

If you update only the compact Table 2 projection while the generated crystals and LeMat configuration remain unchanged, you can reparse the archived raw LeMat output directly:

```bash
table2 \
    "ckpt_path=$CHECKPOINT" "out_dir=$OUTPUT" \
    evaluation.stages=score_mp20 \
    evaluation.mp20.lematgenbench.reuse_raw_results=true
```

Reuse is allowed only when every single verification check still matches the original run: structure hashes, sample manifest, attempt/load/parser-drop counts, upstream commit and lockfile, config, family list, fingerprint method, reference revisions, ORB/MACE/UMA checkpoint identities and full coverage, CUDA policy, and every archived adapter file. Even during a reuse pass, manuscript rate columns are recomputed from raw counts using all 2,500 attempts.

### Rescoring an older EDM-only Table 2 run

Completed protocol version-3 samples and protocol assets can be rescored under the corrected Zatom-1-compatible QM9 evaluator without repeating generation. Because the corrected QM9 scorer tracks its own provenance, it rejects older five-metric QM9 JSON files instead of mixing them into Table 2. Using the `table2` helper and the original checkpoint, output folder, protocol path, and pre-relaxation flag, run:

```bash
table2 "ckpt_path=$CHECKPOINT" "out_dir=$OUTPUT" \
    evaluation.stages=score_qm9 evaluation.resume=false

table2 "ckpt_path=$CHECKPOINT" "out_dir=$OUTPUT" \
    evaluation.stages=score_mp20 evaluation.resume=false \
    evaluation.mp20.lematgenbench.reuse_raw_results=true

table2 "ckpt_path=$CHECKPOINT" "out_dir=$OUTPUT" \
    evaluation.stages=report
```

The `score_mp20` command refreshes report provenance from the verified raw LeMat archive without rerunning any force-field oracles or altering crystal metric definitions (it requires a complete reusable raw result). Generation is not rerun, though incomplete sampling still enforces strict code and environment matching and cannot resume across an implementation change.

---

## Reusing One Frozen Protocol Across Checkpoints

Because the atom-count plans and training partition hashes do not depend on which checkpoint you evaluate, you can prepare them once and share them across every epoch you score—avoiding repeated scans over all 100,000 QM9 molecules and 27,138 MP20 crystals:

```bash
PROTOCOL="$(pwd)/logs/evaluation/table2-protocol-seed42"

table2 \
    "ckpt_path=$CHECKPOINT" "out_dir=$OUTPUT" \
    "evaluation.protocol_dir=$PROTOCOL" \
    evaluation.stages=prepare

NEXT_CHECKPOINT=/absolute/path/to/another/checkpoint.ckpt
NEXT_OUTPUT="$(pwd)/logs/evaluation/table2/another-checkpoint"

table2 \
    "ckpt_path=$NEXT_CHECKPOINT" "out_dir=$NEXT_OUTPUT" \
    "evaluation.protocol_dir=$PROTOCOL" \
    evaluation.stages=sample
```

Follow up with `score_qm9`, `score_mp20`, and `report` on `NEXT_OUTPUT`, supplying the same `evaluation.protocol_dir` every time. The loader checks every artifact against `protocol_manifest.json`. Share a protocol directory only across checkpoints trained on those exact dataset splits, and never modify files inside it.

---

## Metric Definitions and Exact Counts

### Atom-count sampling and padding removal

For both QM9 and MP20, target atom counts are drawn with replacement from the empirical atom-count distribution of the exact training split using a dedicated CPU PyTorch generator seeded with `42`. QM9 molecules are requested as neutral singlets with explicit hydrogens. Because each generation specification asks for one fixed atom count and produces eight replicas per pass, the frozen seed-42 plans expand to 1,261 QM9 specifications (10,088 raw outputs, 88 excess tail replicas discarded) and 320 MP20 specifications (2,560 raw outputs, 60 excess tail replicas discarded). The harness restores the original sample ordering and saves only the requested **10,000** QM9 and **2,500** MP20 attempts—discarded padding replicas never enter any metric calculation.

### QM9 molecule metrics

QM9 reproduces Zatom-1's geometry-to-molecule pipeline step for step: build a `pymatgen` molecule from the generated elements and 3D coordinates, infer chemical bonds with Open Babel, write to PDB, and parse back into RDKit with `removeHs=False` (preserving PDB coordinate precision and explicit hydrogens). Canonical isomeric SMILES strings are taken from the largest fragment, while PoseBusters scores the **entire valid molecule**—including every fragment—under its pinned `mol` configuration without relaxing generated coordinates beforehand.

| Table 2 Column | What Counts in the Numerator | Divided By |
| --- | --- | --- |
| **Valid** | Attempts yielding a chemically sanitizable canonical SMILES | All 10,000 attempts |
| **Unique** | Distinct canonical SMILES strings | Valid attempts |
| **Atoms connected** | Valid molecules passing `all_atoms_connected` | Valid attempts |
| **Bond angles** | Valid molecules passing `bond_angles` | Valid attempts |
| **Bond lengths** | Valid molecules passing `bond_lengths` | Valid attempts |
| **Aromatic ring flat** | Valid molecules passing `aromatic_ring_flatness` | Valid attempts |
| **Double bond flat** | Valid molecules passing `double_bond_flatness` | Valid attempts |
| **Internal energy** | Valid molecules passing `internal_energy` | Valid attempts |
| **No steric clash** | Valid molecules passing `internal_steric_clash` | Valid attempts |

Matching Zatom-1's evaluator, PoseBusters pass rates are averaged over all valid attempts (including duplicate molecules), and missing per-check values are excluded from that check's count just like pandas means. The JSON records every missing count and exact denominator, returning `0` alongside an explicit `zero_denominator_metrics` entry if a denominator is zero, while missing PoseBusters rows or columns raise an error. Connectivity is tracked separately so a fragmented molecule can still pass largest-fragment SMILES validity. Atom/molecule stability and novelty are not Table 2 molecule columns (the older EDM scorer remains available separately; protocol version 3 still keeps its historical training-SMILES archive for backward compatibility with existing sampling manifests, though the corrected QM9 scorer does not use it). Preparation verifies source, selected-index, and per-shard SHA-256 fingerprints so an unrelated split of the same size can never slip in silently.

### MP20 crystal metrics

MP20 crystals are evaluated by the pinned LeMat-GenBench `comprehensive_multi_mlip_hull` configuration. Following the Zatom-1 Table 2 convention, every compact manuscript percentage divides raw passing counts by all **2,500** generation attempts rather than conditioning on LeMat's validity-filtered subset:

| Table 2 Column | How It Is Computed |
| --- | --- |
| **Overall valid** | Structurally and chemically valid crystals ÷ 2,500 |
| **Unique** | Distinct generated crystals ÷ 2,500 |
| **Novel** | Crystals not found in the reference dataset ÷ 2,500 |
| **Stable** | Crystals with ensemble energy above the convex hull $\le 0$ eV/atom ÷ 2,500 |
| **SUN** | Stable, unique, and novel crystals ÷ 2,500 |
| **MetaSUN** | Unique, novel crystals with ensemble energy above hull in $(0, 0.1]$ eV/atom (`msun`) ÷ 2,500 |

LeMat's native ratios—including validity-conditioned downstream percentages—are preserved inside `mp20/metrics.json`, but never substitute them for the attempt-normalized columns in Table 2.

The harness hands LeMat the saved CIF folder directly rather than reparsing files inside Nucleus. Any saved CIF that upstream fails to parse remains counted among the 2,500 attempts (adding zero to validity), with attempted, loaded, and dropped counts logged explicitly. The adapter hashes every source CIF before staging and rehashes the staged bytes after scoring. Missing ORB/MACE/UMA hull coverage on any valid crystal, unversioned local hull overrides, or a MACE fallback to `small` all trigger hard failures.

> [!NOTE]
> **How distribution and diversity columns are chosen:** At the pinned revision, LeMat reports three distribution metrics (`JSDistance`, `MMD`, `FrechetDistance`) and four diversity metrics (`element_diversity`, `space_group_diversity`, `site_number_diversity`, `physical_size_diversity`) without defining a single combined average for either family. Our harness maps `distribution/JSDistance` and `diversity/element_diversity` into the manuscript's singular columns while saving every component inside `mp20/metrics.json`. Because this is a manuscript reporting choice rather than an upstream aggregate, keep those exact two keys fixed (or override them explicitly) across every method you compare.

---

## Output Directory Layout

```text
OUTPUT/
├── protocol/
│   ├── protocol_manifest.json
│   ├── qm9_inputs.json
│   ├── mp20_inputs.json
│   └── *_train_*.json.gz
├── resolved_config.yaml
├── run_manifest.json
├── qm9/
│   ├── samples/
│   ├── sample_manifest.json
│   └── metrics.json
├── mp20/
│   ├── samples/
│   ├── sample_manifest.json
│   ├── metrics.json
│   └── lematgenbench/
│       ├── lematgenbench_raw.json
│       ├── lematgenbench_metrics.json
│       ├── lematgenbench_manifest.json
│       ├── lematgenbench.uv.lock
│       ├── cif_paths.txt
│       ├── input_cifs/
│       ├── lematgenbench_runtime.json
│       ├── lematgenbench_reference_pin_audit.jsonl
│       ├── lematgenbench_reference_pin_shim/sitecustomize.py
│       └── lematgenbench*.log
├── table2_metrics.json
└── table2_metrics.csv
```

When sharing an external `evaluation.protocol_dir`, `OUTPUT/protocol/` is omitted and `run_manifest.json` records the external manifest path and checksum instead. Use `table2_metrics.csv` for the compact paper row, and inspect the `.json` files to audit exact counts, denominators, component metrics, sample hashes, checkpoint hashes, Git state, package versions, CUDA devices, command lines, and LeMat provenance. Every scoring stage also fingerprints its local implementation code and package versions; `report` verifies those fingerprints and requires an explicit rescore whenever scorer code or dependencies change.

---

## Reproducibility Boundaries

- **Single-GPU deterministic seeding (Protocol v3):** Protocol version 3 runs on one node and one GPU (`num_nodes=1`, `devices_per_node=1`). After model setup, each eight-replica sampling group draws its seed from the first four bytes of `SHA256("zatom2-table2-v3:42:<domain>:<group_id>")` (unsigned big-endian integer), while atom counts use seed `42`. Fresh and resumed jobs therefore follow identical random streams regardless of where batch jobs pause and restart. Note that differences in CUDA kernels or GPU hardware can still alter low-order floating-point bits, so bitwise identity across different GPU architectures is not claimed.
- **No mixing of Protocol v2 and v3:** Older version-2 runs used a single continuous random stream per domain and cannot be mixed with version-3 outputs. Start fresh protocol and output folders when upgrading, and compare all checkpoints under the same protocol version.
- **Frozen LeMat GPU runtime audit:** Crystal scoring enforces `runtime_device=cuda`, strips inherited Python import paths, verifies CUDA visibility inside the isolated Python 3.11 environment, and logs the Python binary, Torch/CUDA/cuDNN versions, GPU model, visibility mask, determinism flags, and TF32 settings. Keep GPU hardware consistent across comparisons so any numerical drift stays attributable.
- **Locked sampler hyperparameters:** Never alter the checked-in sampler when comparing checkpoints—it pins EMA weights, the AF3 solver, 100 steps, `sigma_data=16`, `gamma_0=0.8`, `gamma_min=1.0`, `noise_scale=1.003`, `step_scale=1.5`, `p=7`, `s_min=4e-4`, `s_max=160`, two recycles, zero motif-fixing steps, and classifier-free guidance disabled. The entire sampler and transform override maps are locked (so adding extra Hydra keys makes a run noncanonical, and the generic `zatom2 design` CLI has different defaults). Pass `evaluation.allow_noncanonical_protocol=true` *only* for quick diagnostic smoke tests; such runs are stamped noncanonical and must never enter Table 2.
- **Known upstream MACE ambiguity:** The pinned LeMat-GenBench revision invokes MACE without naming a checkpoint explicitly. Our adapter enforces and hashes `medium-mpa-0` at that call site and blocks upstream's fallback to `small`, though exact equivalence to the undocumented MACE weights behind LeMat's published hull remains an [open upstream issue](https://github.com/LeMaterial/lemat-genbench/issues/87). Always archive the adapter lockfile and logs, and never compare numbers generated under different locks or fallback paths.
