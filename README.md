<div align="center">

# Nucleus &mdash; Zatom-2 (ICLR 2027)

**One atomistic foundation model for molecules, crystals, proteins, and drug-binding pockets.**

[![ICLR 2027](https://img.shields.io/badge/Venue-ICLR%202027-0f766e.svg)](https://openreview.net/forum?id=1YLDlrCVvr)
[![arXiv](https://img.shields.io/badge/arXiv-2610.11454-b31b1b.svg)](https://arxiv.org/abs/2610.11454)
[![Project Page](https://img.shields.io/badge/Project-Page-1d4ed8.svg)](https://zatom-ai.github.io/nucleus)
[![Python API](https://img.shields.io/badge/Docs-Python%20API-4f46e5.svg)](https://zatom-ai.github.io/nucleus/api.html)
[![Hugging Face](https://img.shields.io/badge/Weights-25%20Checkpoints-f59e0b.svg)](https://huggingface.co/Zatom-AI/Zatom-2)
[![PyPI](https://img.shields.io/badge/PyPI-zatom--nucleus-3775a9.svg)](https://pypi.org/project/zatom-nucleus/)
[![License](https://img.shields.io/badge/License-BSD-475569.svg)](LICENSE.md)

</div>

---

**Nucleus** is the shared home for [**Zatom-2**](models/zatom2/README.md) (published at [**ICLR 2027**](https://openreview.net/forum?id=1YLDlrCVvr)) and [**Zevals**](models/zevals/README.md), its cross-domain evaluation suite. In scientific AI, models for small molecules, inorganic crystals, and proteins are usually built in separate silos even though every structure is made of atoms obeying the same underlying physics. Zatom-2 brings these worlds together in a single multiscale Transformer pretrained on five million quantum-chemistry structures—four million molecules from OMol25 and one million crystals from OMat24.

Rather than learning only to draw 3D shapes, Zatom-2 trains jointly on three complementary capabilities: creating new structures from random noise, predicting 3D coordinates from a chemical formula, and estimating physical energies and per-atom forces. That shared physical pretraining yields strong molecule and crystal generation, lets you dial how relaxed or strained a generated structure should be, and transfers directly to low-data biological design—including novel protein folds and protein pockets shaped around small-molecule drugs.

This repository provides everything needed to explore Zatom-2 or reproduce the paper: the model and training code, every paper configuration, data preparation utilities, a command-line tool for verified weight downloads and structure generation, the [interactive project page](https://zatom-ai.github.io/nucleus), and the [Python API reference](https://zatom-ai.github.io/nucleus/api.html).

<p align="center">
  <img src="docs/images/nucleus_overview.svg" alt="Overview of the Nucleus monorepo uniting atomistic domains, Zatom-2, Zevals, shared Nucleus infrastructure, and research workflows" width="100%">
</p>
<p align="center">
  <em><strong>Nucleus at a glance.</strong> A shared monorepo connecting atomistic domains (molecules, periodic crystals, proteins, and drug-binding pockets) through shared core layers and checkpoint utilities to the <a href="models/zatom2/README.md">Zatom-2</a> foundation model and <a href="models/zevals/README.md">Zevals</a> evaluation suite.</em>
</p>

---

## Installation

### From PyPI (quickest way to run inference)

If you want to download pretrained weights and generate structures or predict energies and forces right away, install `zatom-nucleus` and `zatom2` using [uv](https://docs.astral.sh/uv/) (recommended) or `pip`:

```bash
uv venv
source .venv/bin/activate
uv pip install zatom-nucleus zatom2
```

To include the `zevals` evaluation suite in the same environment, install with the `all` extra instead:

```bash
uv pip install "zatom-nucleus[all]"
```

> [!TIP]
> When working inside a `uv venv`, prefer `uv pip install` over bare `pip install`. Because `uv` creates lightweight virtual environments without bundling `pip` by default, calling `pip` directly can accidentally invoke an outer system or Conda Python on your `PATH` and trigger library conflicts (such as duplicate OpenMP runtimes on macOS). If you need standard `pip` inside the environment, create it with `uv venv --seed`.

### From source (recommended for training and paper reproduction)

Developing on the codebase, training models, or reproducing the ICLR 2027 benchmarks works best from a local checkout using Python 3.12 and [uv](https://docs.astral.sh/uv/). The paper runs used Linux machines with NVIDIA A100 80 GB GPUs, PyTorch 2.13, and CUDA 13.2; GPU execution requires a compatible NVIDIA driver. The checked-in lockfile pins the exact public AtomWorks and Foundry revisions used in our experiments.

```bash
git clone https://github.com/Zatom-AI/nucleus.git
cd nucleus
uv sync --locked --extra all
source .venv/bin/activate
```

A single installation from the repository root sets up `nucleus`, `zatom2`, and `zevals` together—you do not need to install each subpackage separately. Running inference on the bundled demo examples requires no training data downloads. When you are ready to train models or score full benchmarks, copy `.env.example` to `.env` and follow the [data preparation guide](docs/data.md).

---

## Quickstart: Download Weights and Generate a Structure

All 25 released ICLR 2027 checkpoints are hosted on [Hugging Face](https://huggingface.co/Zatom-AI/Zatom-2) and managed through the `nucleus` command-line tool. Every download is automatically checked against its expected SHA-256 fingerprint and stored in `~/.nucleus/checkpoints`.

To see the full catalog, download our flagship 270M multitask model, and generate a sample molecule:

```bash
nucleus list-available
nucleus install zatom2
zatom2 design inputs=models/zatom2/docs/examples/demo.json out_dir=logs/demo
```

The short name `zatom2` points to our primary large model trained across molecules, crystals, and physical energy and force prediction (Configuration VI in the paper). To try another released model—such as our pretrained-and-transferred protein generator—simply install it by its paper name from `nucleus list-available` and pass that name as `ckpt_path`:

```bash
nucleus install zatom2-table3-scope-from-joint-properties-force-conditioned
zatom2 design \
  ckpt_path=zatom2-table3-scope-from-joint-properties-force-conditioned \
  inputs=models/zatom2/docs/examples/protein.json out_dir=logs/protein
```

From here, the [inference guide](docs/inference.md) walks through generating materials and proteins, predicting 3D structures from fixed formulas, running single-pass energy and force predictions, dialing force conditioning, choosing custom checkpoint folders, and scoring generated outputs. You can also browse ready-to-run Python recipes in the [Python API reference](https://zatom-ai.github.io/nucleus/api.html) and check artifact availability in the [release status summary](docs/release_status.md).

---

## Documentation and Paper Reproduction

Whether you want to understand how Zatom-2 works under the hood or reproduce a specific table from the ICLR 2027 paper, start with the guide that fits your goal:

- [**Zatom-2 Model Overview**](models/zatom2/README.md) — A plain-language walkthrough of Zatom-2's multiscale architecture, how it compares to RFdiffusion3 and Emyx, and a catalog of all 25 released paper checkpoints.
- [**Inference & Property Prediction Guide**](docs/inference.md) — Practical instructions for generating molecules, crystals, and proteins, predicting 3D coordinates, evaluating energies and forces, and attaching physical properties to generated structures.
- [**Paper Reproduction Guide**](docs/reproducibility.md) — Maps every table and figure in the ICLR 2027 paper to its exact command, covering pretraining ablations, scaling runs, generation, structure and property prediction, the rebalanced crystal-geometry continuation (`10/1/1` weights), SCOPe-2k protein transfer, and SPINDR drug-binding pocket design.
- [**Data Preparation Guide**](docs/data.md) — Explains where to obtain every dataset, how licenses apply, how to install the companion reference data archive, and how to build molecular bond databases and evaluation caches.
- [**Protein & Binder Evaluation Guide**](docs/protein_evaluation.md) — Step-by-step evaluation for SCOPe-2k protein backbones and SPINDR small-molecule binding pockets.
- [**Zevals Evaluation Suite**](models/zevals/README.md) — Documentation for cross-domain metrics, directional interface scoring (`ipSAE2`), and isolated external oracle environments.
- [**Release Status & Provenance**](docs/release_status.md) — Tracks published weights, split GitHub release attachments, and what is included or intentionally left outside this public release.
- **Manuscript & Web Sources** — Includes the [ICLR 2027 paper](https://openreview.net/forum?id=1YLDlrCVvr), its [camera-ready LaTeX source](models/zatom2/docs/manuscript/iclr2027_conference.tex), the [arXiv preprint source](models/zatom2/docs/manuscript/arxiv_preprint.tex), the [interactive project page](models/zatom2/docs/index.html), and the [Python API documentation](models/zatom2/docs/api.html).

---

## Repository Layout

| Directory | What Lives Here |
| --- | --- |
| `src/nucleus/` | Shared model building blocks, training loops, data transforms, evaluation metrics, and dataset loaders |
| `src/nucleus_cli/` | Command-line utility for browsing and checksum-verifying released model weights |
| `models/zatom2/` | The Zatom-2 model package, Hydra experiment configurations, example inputs, paper LaTeX source, and web pages |
| `models/zevals/` | The Zevals cross-domain evaluation pipelines, metric implementations, and external oracle adapters |
| `scripts/` | Standalone scripts for dataset preparation, training launches, paper evaluations, and figure generation |
| `data/` | Lightweight reproducibility artifacts, normalization statistics, and frozen dataset split indices |
| `tests/` | Automated regression tests verifying released functionality and packaging contracts |

---

## Citation and Licensing

If you use Zatom-2, Nucleus, or Zevals in your research, please cite our [ICLR 2027 paper](https://openreview.net/forum?id=1YLDlrCVvr) (also available in [CITATION.cff](CITATION.cff)):

```bibtex
@inproceedings{cretu2027zatom2,
  title     = {Zatom-2: Multitask Pretraining on Atomistic Data for Generative Modeling across Domains},
  author    = {Cretu, Miruna and Abrudan, Alex and Panescu, Antonia and Perez, Tynan and Anand, Rishabh and Erichson, N. Benjamin and Mahoney, Michael W. and Blau, Samuel and Jacobson, Joseph and G{\'o}mez-Bombarelli, Rafael and Ying, Rex and Knowles, Tuomas and Li{\`o}, Pietro and Morehead, Alex},
  booktitle = {The Fifteenth International Conference on Learning Representations},
  year      = {2027},
  url       = {https://openreview.net/forum?id=1YLDlrCVvr}
}
```

Code in this repository is distributed under the [Nucleus license](LICENSE.md). Licenses and attribution for third-party datasets, pretrained models, external evaluation oracles, and web assets are documented in [third-party notices](THIRD_PARTY_NOTICES.md).
