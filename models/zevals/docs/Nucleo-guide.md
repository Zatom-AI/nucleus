# Nucleo RNA structure prediction

## Words used in this document

| Word | What it means |
|---|---|
| **Nucleo** | An RNA co-folding model built on AlphaFold 3 and its open-weights reproduction Protenix, with RNA-specific alignments, templates and conditioning. It predicts RNA and RNA complexes. |
| **Forward folding** | Turning a sequence into a 3D structure. The opposite of inverse folding, which turns a structure into sequences. |
| **Oracle** | A frozen, swappable model `zevals` calls to judge generated structures. It is never a training target. |
| **Single-sequence mode** | Folding a sequence on its own, with no multiple sequence alignment and no 3D template. The only mode this adapter runs. |
| **scTM** | Self-consistency TM-score. A generated backbone is inverse-folded into sequences, those sequences are folded again, and the re-folded structure is compared with the original. The forward-folding oracle is the second step. |
| **pLDDT** | The model's own confidence in each residue's local geometry, 0–100. Higher is better. |
| **gPDE** | Global predicted distance error, weighted by contact probability. Lower is better. |
| **Checkout** | A clone of the Nucleo repository, installed in its own conda environment. `zevals` calls into it; it does not vendor it. |

## What this module does

`NucleoPredictor` makes Nucleo available as a `zevals` forward-folding oracle,
so RNA self-consistency (`zevals.rna.validity`) can re-fold designed sequences
with Nucleo instead of Boltz-2 or RhoFold+.

Nucleo's CUDA kernels, its Protenix fork and its conda environment cannot
co-exist with the Python 3.12 `zevals` process. This adapter therefore follows
the same **pinned-subprocess** pattern as
`zevals.oracles.structure_predictors.rhofold`: it writes a Nucleo input JSON,
calls `runner/predict_rna.py` inside a separately installed Nucleo checkout, and
reads the structures and confidence JSONs back. **No Nucleo model code is
vendored into `zevals`.**

Therefore this oracle is **optional, and it is not the default**. `configs/rna.yaml`
still defaults to Boltz-2; Nucleo is one config override away.

Contents:

1. [Install](#1-install)
2. [Switch it on](#2-switch-it-on)
3. [What you get](#3-what-you-get)
4. [Single-sequence only — what is not exposed](#4-single-sequence-only--what-is-not-exposed)
5. [Direct use in Python](#5-direct-use-in-python)
6. [Performance and device](#6-performance-and-device)
7. [Caveats](#7-caveats)
8. [Test](#8-test)
9. [Sources](#9-sources)

---

## 1. Install

Three separate pieces: the `zevals` extra, the Nucleo checkout and its
environment, and the weights.

### 1.1 The package

```bash
uv pip install -e '.[rna]'
```

**A bare `pip install zevals` is not enough.** The adapter itself needs only the
standard library, but it imports
`zevals.utils.devices.resolve_device`, which imports torch, and
`zevals.oracles.structure_predictors.__init__` eagerly imports the torch-based
ESMFold oracles. With base dependencies alone both imports fail:

```
ModuleNotFoundError: No module named 'torch'
```

`zevals[rna]` resolves to `zevals[proteins]` plus `riboseek`, so it also installs
`transformers`, `accelerate`, `prody`, `biopython` and `biotite`. The Nucleo code
path touches none of them. This is a property of the shared oracle package, not
of this adapter — `RhoFoldPredictor` has the identical requirement for the
identical reason.

### 1.2 The Nucleo checkout and environment

Nucleo runs on Linux with an NVIDIA GPU. From the Nucleo repository's own
install guide:

```bash
git clone https://github.com/RNA-Structure-AI-HHMI/nucleo.git
cd nucleo
mamba env create -f environment.yml    # env `nucleo`, CUDA 12.8
mamba activate nucleo
pip install -e .                       # editable: the code reads configs and data from the checkout
```

**On Blackwell GPUs use `environment-bw.yml` (env `nucleo_bw`) instead. Never run
`nucleo_bw` on an A100, H100 or H200.**

The editable install matters: Nucleo reads its configs and chemical component
dictionary from the checkout, which is why the adapter runs the subprocess with
`cwd` set to the checkout and the checkout prepended to `PYTHONPATH`.

### 1.3 The weights

Weights are not tracked in the Nucleo repository. From the checkout:

```bash
bash scripts/fetch_weights.sh      # weights + chemical component dictionary, checked against SHA256SUMS
```

This writes `release_data/checkpoints/`, which is where the adapter looks by
default. `zevals setup --checkpoints` has **no** `nucleo` entry — Nucleo's own
fetch script is the only supported path, because it also fetches the chemical
component dictionary and verifies both against `SHA256SUMS`.

| `model_name` | File | Use |
|---|---|---|
| `nucleo_post_casp` | `release_data/checkpoints/nucleo_post_casp.pt` | the default checkpoint; the one to use for a single checkpoint |
| `contact` | `release_data/checkpoints/specialists/contact.pt` | follows input contacts — needs conditioning this adapter does not emit |
| `atom_template_contacts` | `release_data/checkpoints/specialists/atom_template_contacts.pt` | follows atom templates and contacts — likewise |

Weights load as `<checkpoint_dir>/<model_name>.pt`. Only `nucleo_post_casp` is
useful here; the specialists exist to follow conditioning inputs that
single-sequence mode never supplies (see [§4](#4-single-sequence-only--what-is-not-exposed)).

### 1.4 Environment variables

The shipped config reads three, all optional:

| Variable | Default when unset | What it points at |
|---|---|---|
| `ZEVALS_NUCLEO_REPO` | `data/zevals/oracles/nucleo`, else `$XDG_CACHE_HOME/zevals/oracles/nucleo` | the Nucleo checkout |
| `ZEVALS_NUCLEO_ENV` | `data/zevals/envs/nucleo`, else `$XDG_CACHE_HOME/zevals/envs/nucleo` | the `nucleo` conda environment |
| `ZEVALS_NUCLEO_CHECKPOINT_DIR` | `<checkout>/release_data/checkpoints` | the directory holding `<model_name>.pt` |

```bash
export ZEVALS_NUCLEO_REPO=/abs/path/to/nucleo
export ZEVALS_NUCLEO_ENV=/abs/path/to/conda/envs/nucleo
```

Give `ZEVALS_NUCLEO_ENV` a **path** rather than a name where you can. A path lets
the adapter call that environment's `bin/python` directly, so `conda` need not be
loaded on every compute node. A bare name such as `nucleo` falls back to
`conda run -n nucleo`.

---

## 2. Switch it on

One config override. Nucleo is not the default for any pipeline.

### 2.1 RNA pipeline — `configs/rna.yaml`

```yaml
defaults:
  - oracle/structure_predictor: nucleo    # was: boltz_rna
  - oracle/inverse_folder: na_mpnn
  - oracle/structure_search: usalign
  - _self_
```

### 2.2 Through the CLI

```bash
zevals evaluate --modality rna=outputs/backbones \
                --override rna:oracle/structure_predictor=nucleo
```

### 2.3 Through `ZevalSuite`

```python
from zevals.pipeline.suite import ZevalSuite

suite = ZevalSuite(modality_overrides={
    "rna": ["oracle/structure_predictor=nucleo"],
})
results = suite.evaluate({"rna": "outputs/backbones"})
```

Construct the suite **once** and reuse it. That is what makes the adapter's
one-time checkout, revision and checkpoint validation happen once rather than per
call.

### 2.4 The shipped config

`configs/oracle/structure_predictor/nucleo.yaml`:

| Key | Default | What it does |
|---|---|---|
| `model_name` | `nucleo_post_casp` | the checkpoint stem under `checkpoint_dir` |
| `num_samples` | `1` | `--sample_diffusion.N_sample`; samples per seed |
| `seeds` | `[101]` | `--seeds`; a list, or Nucleo's own comma-separated string |
| `diffusion_steps` | `200` | `--sample_diffusion.N_step` |
| `structure_format` | `cif` | which of the two files Nucleo writes per sample to hand back |
| `rank_by` | `plddt` | `plddt`, `ptm`, `ranking_score` or `gpde` |
| `load_strict` | `true` | fail on any checkpoint key mismatch |
| `expected_repo_revision` | `null` | set it to pin the checkout's git revision |
| `device` | `null` | `null`/`auto` round-robins across visible GPUs |

**Leave `num_samples` and `seeds` at one each for the RNA pipeline.**
`zevals.rna.validity` requires exactly one structure per designed sequence and
raises `Structure predictor did not produce one RNA structure for every designed
sequence` otherwise. This constraint is the pipeline's, not Nucleo's; it applies
to `BoltzPredictor` identically.

---

## 3. What you get

One `StructurePrediction` per input sequence per sample, in input order, each
record's samples ordered **best first** by `rank_by`:

| Field | Value |
|---|---|
| `sequence` | the input sequence, upper-cased |
| `pdb_path` | the `.cif` (or `.pdb`) Nucleo wrote, under the `output_dir` you passed |
| `plddt` | mean pLDDT, 0–100, straight from Nucleo's summary confidence JSON |
| `ptm` | predicted TM-score, 0–1 |
| `extra` | provenance plus every key of the confidence JSON |

`extra` carries the adapter's own keys — `backend`, `model_name`, `mode`
(always `single_sequence`), `sequence_id`, `target_name`, `ranked_by` — and then
Nucleo's native confidence: `gpde`, `ptm_rna`, `iptm`, `has_clash`, `disorder`,
`ranking_score`, `num_recycles`, and the per-chain and per-chain-pair arrays
`chain_plddt`, `chain_gpde`, `chain_ptm`, `chain_iptm`, `chain_pair_*`.

Two of those are worth knowing:

* **`ptm_rna`** is pTM over the RNA tokens only, using US-align's RNA d0. Nucleo's
  own guidance is to judge a prediction's global fold by it rather than by `ptm`.
  It is reported but cannot be a `rank_by` key — `runner/rank_predictions.py` has
  no `ptm_rna` option.
* **`num_recycles`** is the recycling count Nucleo actually used. It is fixed by
  the checkpoint (10 for every released one) and is **not** a CLI flag, so the
  `num_recycles` constructor argument inherited from `BaseStructurePredictor` has
  no effect here. Read the value back from `extra` rather than setting it.

Results are read from Nucleo's ranking manifest,
`<output_dir>/<target>/top_<N>_by_<rank_by>/manifest.tsv`, not by globbing the
prediction directories. Nucleo numbers its samples by `ranking_score`, and **the
sample number is not a quality order** — the manifest is.

---

## 4. Single-sequence only — what is not exposed

The adapter emits an input JSON containing one `rnaSequence` entity per record and
nothing else. It passes `--use_msa False` and `--data.template.enable_3D False`,
and never writes a `conditioning` block.

| Nucleo feature | Status here |
|---|---|
| MSAs (`unpairedMsaPath`) | not exposed |
| 3D templates, template gating | not exposed |
| Contact pairs, secondary structure, atom templates | not exposed |
| Chemical reactivity conditioning and the chemmap head | not exposed |
| Proteins, DNA, ligands, ions, covalent bonds | not exposed |
| `fleet_predict.py` (the five-checkpoint CASP fleet) | not exposed |
| OpenMM relaxation (`--postprocess.recipe`) | not exposed |
| `predict_complex` for RNA–protein interfaces | not implemented |

This is deliberate. The oracle re-folds sequences an inverse folder has just
designed, which have no alignment, template or complex partner to supply, and
single-sequence is the reproducible benchmark default.

**Consequence worth stating plainly:** this adapter does not reproduce Nucleo's
published accuracy. The paper's protocol is 15 seeds × 5 samples with MSAs, gated
MMseqs2 templates, top 5 by pLDDT and OpenMM relaxation. Run
`runner/predict_rna.py` or `fleet_predict.py` in the checkout directly for that.
Use this oracle to judge generated RNA, not to quote Nucleo's numbers.

---

## 5. Direct use in Python

```python
from pathlib import Path
from zevals.oracles.structure_predictors import NucleoPredictor

predictor = NucleoPredictor(
    repo_path="/abs/path/to/nucleo",
    conda_env="/abs/path/to/conda/envs/nucleo",
    device="cuda:1",
)

predictions = predictor.predict(
    Path("designed.fasta"), Path("outputs/nucleo")
)
for prediction in predictions:
    print(prediction.extra["sequence_id"], prediction.plddt,
          prediction.extra["ptm_rna"], prediction.pdb_path)
```

One subprocess call folds every record in the FASTA. For a single sequence,
`predict_one` wraps the same path:

```python
predictions = predictor.predict_one("GGAGUCGCAAGAGACUCC", Path("outputs/nucleo"))
```

**Accepted alphabet: A, C, G, U and N, upper or lower case.** Anything else is
rejected before the subprocess starts:

```
ValueError: Nucleo accepts only A/C/G/U/N here; 'design_3' contains ['T'].
            Translate the inverse-folder alphabet first.
```

`I` and modified residues are refused even though Nucleo supports them, because
Nucleo tokenises them one heavy atom per token, which changes residue numbering.

FASTA headers do not reach Nucleo unchanged. The adapter builds a unique,
filesystem-safe target name per record (`0000_<safe-id>_<hash>`), because Nucleo
requires unique `name` values within one input JSON and uses the name as an
output directory, while FASTA headers are neither unique nor safe. The original
header survives as `extra["sequence_id"]`.

---

## 6. Performance and device

* **Device.** `device: null` (or `"auto"`) round-robins across visible GPUs,
  skipping index 0. An explicit `"cuda:2"` passes through.
* **The device is pinned with `CUDA_VISIBLE_DEVICES`, not a flag.**
  `runner/predict_rna.py` places the model on `cuda:<local_rank>` and takes no
  device argument, so the adapter restricts the subprocess's visible devices
  instead. `device="cpu"` sets `CUDA_VISIBLE_DEVICES=""`; Nucleo then runs on CPU,
  which is not practical for anything but a smoke test.
* **GPU memory.** An L4 (about 22 GB) handles targets up to roughly 1,000 tokens.
  Above that use an A100, H100 or H200. For large targets, Nucleo's own
  `NUCLEO_EMPTY_CACHE_BETWEEN_BLOCKS=1` and
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` apply — the adapter passes
  the parent environment through, so export them before the run.
* **Cost.** Nucleo is an AlphaFold 3-class model: far more expensive per sequence
  than RhoFold+, and in the same range as Boltz-2. A self-consistency sweep calls
  it once per generated backbone, so keep `num_samples: 1` and one seed.
* **Compare predictions only within one GPU type.** This is a Nucleo rule, not a
  `zevals` one.

---

## 7. Caveats

* **A failed target does not fail the run — and does not raise on its own.**
  `runner/predict_rna.py` catches every per-target error, writes the traceback to
  `<dump_dir>/ERR/<name>.txt` and **exits zero**. The adapter therefore cannot
  rely on the subprocess's exit status: when a target's ranking manifest is
  missing it reads that error file and raises with its contents. If you see a
  `FileNotFoundError` quoting a Nucleo traceback, that is this path.
* **The returned paths are real files, not the manifest's symlinks.** Nucleo's
  `top_N_by_<rank_by>/` directory holds absolute symlinks; the adapter returns the
  prediction files themselves. This matters because `zevals.rna.validity` renames
  the output directory after `predict` returns, which would break symlinks but
  moves the real files with it.
* **`num_recycles` is inert.** See [§3](#3-what-you-get). Setting it changes
  nothing.
* **`num_samples > 1` or more than one seed breaks the RNA pipeline.** See
  [§2.4](#24-the-shipped-config). The adapter itself handles both correctly and
  returns `num_samples × len(seeds)` structures per record; it is
  `zevals.rna.validity` that requires exactly one.
* **A short manifest is refused.** If a seed dies — out of memory is the usual
  cause — Nucleo ranks fewer structures than were asked for. The adapter raises
  rather than silently returning a partial set, and quotes the `ERR` file if
  there is one.
* **`expected_repo_revision` is unset by default**, so a drifting checkout will
  not be caught. The Boltz and RhoFold+ configs pin a revision; set
  `expected_repo_revision` to the commit you intend to evaluate against if you
  need the same guarantee.
* **`structure_format: pdb` is best-effort.** Nucleo always writes the mmCIF and
  then tries a PDB beside it, which can fail for long chain IDs or non-standard
  residue names. The mmCIF is authoritative; `zevals`' RNA tooling (NA-MPNN,
  TMalign, qTMclust) dispatches on the file suffix and handles either.
* **RNA structure prediction is much less accurate than protein prediction.**
  Treat scTM results from any RNA oracle with corresponding scepticism.

---

## 8. Test

```bash
pytest -q tests/test_nucleo_predictor.py
```

34 tests, all of which run anywhere — no Nucleo checkout, no conda environment,
no weights, no GPU, no network. `run_subprocess` is stubbed and the fixtures
reproduce Nucleo's real output layout: `dumper.py`'s
`<name>_seed_<S>_sample_<R>.cif` / `..._summary_confidence_sample_<R>.json`
naming, and `rank_predictions.py`'s manifest columns and absolute resolved paths.

What the groups guard:

| Group | Failure it catches |
|---|---|
| Command construction | a dropped single-sequence flag, a wrong ranking `top_n`, a device not pinned, the wrong `--load_checkpoint_dir` level |
| Input JSON | an MSA or conditioning key leaking in, lower-case sequences, unsafe or colliding target names |
| Output parsing | samples returned in sample-index rather than rank order, cif/pdb confusion, paths outside the caller's `output_dir` |
| Validation | a non-RNA letter, an empty FASTA, a bad `structure_format`, `rank_by` or seed list |
| Failure reporting | a swallowed `ERR` traceback, a missing manifest, a short manifest, a manifest pointing at a deleted file |
| Interface conformance | `predict_one`, ABC conformance, and that the shipped YAML still instantiates through Hydra |

There is **no** real-model test. Nothing in this suite proves the live
`runner/predict_rna.py` contract. The flags and output paths were verified
against Nucleo's source, but before trusting a run, fold one short RNA in the
checkout and confirm the adapter reads it back.

---

## 9. Sources

* Nucleo repository: <https://github.com/RNA-Structure-AI-HHMI/nucleo>
* Nucleo weights: <https://huggingface.co/RNA-Structure-AI-HHMI/nucleo>
* Nucleo paper: <https://www.biorxiv.org/content/10.64898/2026.12.07.771142v1>
* Browser demo: <https://huggingface.co/spaces/chaitjo/nucleo>
* In the checkout: `docs/install.md`, `docs/inference.md` (the input JSON, the
  runners, the output layout and ranking), `docs/input_json.md`,
  `docs/checkpoints.md`, `docs/troubleshooting.md`
