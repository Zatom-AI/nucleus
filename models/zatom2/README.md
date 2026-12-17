<div align="center">

# Zatom-2 (ICLR 2027)

**Multitask Pretraining on Atomistic Data for Generative Modeling across Domains**

[![ICLR 2027](https://img.shields.io/badge/Venue-ICLR%202027-0f766e.svg)](https://openreview.net/forum?id=1YLDlrCVvr)
[![arXiv](https://img.shields.io/badge/arXiv-2610.11454-b31b1b.svg)](https://arxiv.org/abs/2610.11454)
[![Project Page](https://img.shields.io/badge/Interactive-Project%20Page-1d4ed8.svg)](https://zatom-ai.github.io/nucleus)
[![Python API](https://img.shields.io/badge/Docs-Python%20API-4f46e5.svg)](https://zatom-ai.github.io/nucleus/api.html)
[![Hugging Face](https://img.shields.io/badge/Weights-25%20Checkpoints-f59e0b.svg)](https://huggingface.co/Zatom-AI/Zatom-2)

</div>

---

**Zatom-2** is a single atomistic foundation model for generating and understanding molecules, inorganic crystals, proteins, and drug-binding protein pockets. Pretrained on roughly five million quantum-chemistry structures—four million molecules from OMol25 and one million periodic crystals from OMat24—Zatom-2 learns generation, 3D structure prediction, and energy-and-force prediction together inside one shared Transformer.

To get started, install the shared [Nucleus monorepo](../../README.md), then explore the [inference guide](../../docs/inference.md), the [paper reproduction guide](../../docs/reproducibility.md), and the [data preparation guide](../../docs/data.md). This directory includes the [interactive project page](docs/index.html), the [Python API reference](docs/api.html), and the [camera-ready LaTeX source](docs/manuscript/iclr2027_conference.tex). Read the [ICLR 2027 paper](https://openreview.net/forum?id=1YLDlrCVvr) or the [arXiv preprint](https://arxiv.org/abs/2610.11454).

---

## How Zatom-2 Works

Most generative models in computational science specialize in a single domain: one architecture draws organic molecules, another builds crystal lattices, and a third designs proteins. Zatom-2 handles all of them with one unified design that zooms in on local atomic bonds and zooms out to reason across the full structure.

<p align="center">
  <img src="docs/static/images/zatom2_overview.svg" alt="Overview of Zatom-2's multiscale Transformer architecture, task-masked conditioning, three operating modes, distogram recycling, and task-specific readouts" width="100%">
</p>
<p align="center">
  <em><strong>Zatom-2 at a glance.</strong> Static conditioning is prepared once by <code>ZatomInitializer</code>, then routed through local atom layers, a global token Transformer trunk, distogram recycling, and task-specific atom and token readout heads across generation, structure prediction, and energy-and-force (MLIP) modes.</em>
</p>

### Separating fixed context from moving 3D geometry

The top-level [`Zatom2`](src/zatom2/model/Zatom2.py) model splits its work cleanly into two components:

1. **A static context initializer** ([`ZatomInitializer`](../../src/nucleus/model/layers/encoders.py)) gathers everything that stays constant while a structure is being generated—whether the input is a molecule, crystal, or protein; its electronic charge and spin; any known chemical bonds or fixed structural motifs; and any requested physical force target. It organizes this background information at two levels—once per coarse token (each atom for molecules and crystals, or each amino acid for proteins) and once per individual atom—without looking at the current noise level or moving 3D positions.
2. **A multiscale flow-matching network** ([`Zatom2DiffusionModule`](src/zatom2/model/Zatom2_diffusion_module.py)) takes the current 3D positions and progress along the generation timeline, feeds them into local atom layers that capture tight chemical neighborhoods, pools those representations up into a global token Transformer (`TransformerBackbone`) to reason across the entire system, and decodes back down to individual atoms.

### Three modes through one backbone

Because the same network learns both how structures form and how atoms push and pull on one another, it supports three distinct workflows without changing its architecture:

- **Training:** Starting from a blend of random noise and a true 3D structure, the model predicts the smooth velocity that carries every atom toward the clean target geometry (conditional flow matching). An optional self-embedding guidance pass can also summarize a clean reference pass to condition the backbone during training.
- **Iterative structure generation:** At inference time, a lightweight translation adapter (`FlowMatchingEDMAdapter`) connects our flow-matching network to an iterative step schedule modeled after RFdiffusion3 (`ZatomConditionalDiffusionSampler`). Over a series of small steps, the model turns a random cloud of points into a coherent 3D structure, with optional classifier-free guidance to steer the generated strain toward a requested force level.
- **Single-step energy and force prediction:** When given an existing 3D structure, Zatom-2 skips iterative sampling altogether and evaluates total potential energy and per-atom force vectors in a single clean forward pass.

### Coordinate recycling and task-specific outputs

During each evaluation, Zatom-2 can run a brief recycling loop that feeds the pairwise distances from its previous coordinate estimate back into the token-level relationships—giving the model a fresh geometric summary without carrying over heavy internal hidden states. From the final decoded atom and token representations, dedicated output heads predict everything a task requires: 3D atomic motion for Euclidean coordinates, element or amino-acid identities, fractional crystal coordinates and repeating unit-cell boxes, and (when enabled) physical energies, direct per-atom forces, and rotation-consistency supervision.

```mermaid
flowchart TD
    inputs["Input structure & context<br/>3D coordinates, generation progress, task, motifs, charge/spin, force target"] --> wrapper["Zatom2 model wrapper"]

    wrapper --> init["Static Context Initializer (ZatomInitializer)<br/>Runs once without noise or moving coordinates"]
    init --> tok["Token-level context<br/>Sequence, task, material, charge/spin, force target<br/>Relative positions, bonds & reference geometry"]
    init --> atom["Atom-level context<br/>Per-atom features & fixed motif geometry<br/>Linked to parent token representations"]
    tok --> context["Prepared token & atom context"]
    atom --> context

    wrapper --> train["Training mode<br/>Single flow-matching step"]
    wrapper --> infer["Generation mode<br/>Iterative refinement from noise"]
    wrapper --> prop["Energy & force mode<br/>Single pass on clean geometry"]
    context --> train
    context --> infer
    context --> prop

    train --> seg{"Self-embedding<br/>guidance?"}
    seg -->|optional| clean["Clean reference pass<br/>Summarizes target structure into global conditioning"]
    clean --> core
    seg -->|no| core

    infer --> cfg{"Force guidance<br/>enabled?"}
    cfg -->|yes| ref_init["Build unguided reference context<br/>(with force targets removed)"]
    cfg -->|no| sampler
    ref_init --> sampler["Iterative Sampler<br/>RFdiffusion3-style step schedule"]
    sampler --> adapter["Flow-to-Diffusion Adapter<br/>Maps sampler step into flow state & time"]
    adapter --> core["Main Multiscale Network (Zatom2DiffusionModule)<br/>Injects scaled 3D coordinates & time"]
    prop --> core

    core --> attn_graph["Build local sparse attention neighborhoods"]
    attn_graph --> recycle{{"Coordinate recycling loop"}}
    recycle --> disto["Feed back pairwise distances from previous coordinates"]
    disto --> backbone["Multiscale Transformer Backbone<br/>Local atom encoder → Cross-attention pool<br/>Global token Transformer → Cross-attention unpack<br/>Local atom decoder"]
    backbone --> heads["Task-specific output heads<br/>3D coordinates, atom/residue identities,<br/>crystal boxes & fractional positions,<br/>optional energies & atomic forces"]
    heads -->|next recycle| recycle
    heads --> out["Finished 3D structure and optional physical properties"]
```

---

## Relationship to RFdiffusion3 and Emyx

Zatom-2 draws inspiration from two closely related all-atom generative frameworks: it mirrors **RFdiffusion3** in its high-level wrapper and sampling loop, while its atom-to-token-to-atom backbone layout closely resembles **Emyx**. The key departure is generality—Zatom-2 extends both the input representation and output heads beyond proteins to handle small molecules, periodic crystals, physical property prediction, and force conditioning inside one compact backbone.

| Design Dimension | Zatom-2 | RFdiffusion3 | Emyx |
| --- | --- | --- | --- |
| **Generative formulation** | Conditional flow matching that predicts smooth atomic velocities, paired with `FlowMatchingEDMAdapter` so it can use an RFdiffusion3-style sampling schedule and optional guidance. | All-atom diffusion model using EDM preconditioning with the same overarching wrapper and sampling loop. | Conditional flow matching with an exact mathematical reparameterization to EDM-style sampling. |
| **How structures are represented** | Flexible atom-to-token mapping built on AtomWorks—supports single-atom tokens for molecules and crystals alongside amino-acid tokens for proteins and bound ligands. | Biomolecular all-atom representation (up to 14 atoms per residue), tokenizing standard amino acids by residue while allowing atom-level tokens for ligands and modified residues. | Two-level protein representation (`Rep14`) pairing amino-acid and small-molecule tokens with fixed atom slots. |
| **Preparing static context** | `ZatomInitializer` encodes token-level properties (including force targets and AllScAIP-style charge and spin embeddings), pairwise token relationships, per-atom features, and motif geometry once—independent of noise level or moving coordinates. | `TokenInitializer` embeds token and atom features, builds pairwise relationships through a small Pairformer stack using relative positions, bonds, and reference geometry, then projects down to atom pairs. | Builds sparse neighborhood connectivity alongside token, atom, time, and pairwise conditioning before entering the main Transformer. |
| **Main denoising backbone** | `Zatom2DiffusionModule` combines scaled noisy coordinates and generation progress with the static context, then passes through the shared `TransformerBackbone` with lightweight distance-only recycling. | Runs a local atom encoder, pools into token features, adds a diffusion-step token encoder and token Transformer, and decodes back to atoms. | Local atom encoder, gated pooling into a deep sparse Transformer trunk, unpacking back to atoms, and a velocity prediction head. |
| **Bridging atoms and tokens** | Residual cross-attention layers (`Downcast` and `Upcast`) connect the local atom Transformer layers to the global token Transformer. | Learnable cross-attention replaces simple mean pooling, and the decoder interleaves unpacking steps with atom Transformer blocks. | Gated cross-attention bridges atom and token levels through the `Rep14` mapping. |
| **Pairwise geometry & attention** | Precomputed pairwise attention biases from the initializer combined with sparse local neighborhoods over atoms (and optionally over tokens). | Pairwise biases from both the initializer and the diffusion token encoder, emphasizing sequence- and structure-local sparse atom attention. | Sparse edge graph with learned pair biases, avoiding expensive dense quadratic pair updates. |
| **Recycling between passes** | Passes back only pairwise distances computed from the previous coordinate estimate; internal atom and token hidden states are not recycled. | Recycles central-atom (alpha-carbon) pairwise distances through the diffusion token encoder without recycling atom-level hidden states. | Recycles both pairwise distances and previous atom/token hidden representations, backpropagating gradients only through the final pass. |
| **What the model predicts** | 3D coordinate velocities; conditioned output heads for protein sequence, element types, crystal lattices, and energies; fractional crystal coordinates; and optional direct atomic forces and rotation-consistency training. | 3D atomic coordinates and amino-acid sequence logits in the public diffusion pathway. | Primarily all-atom coordinates for protein scaffolding, leaving sequence design to downstream inverse-folding tools in reported benchmarks. |

*References: [RFdiffusion3 bioRxiv preprint](https://www.biorxiv.org/content/10.1101/2025.09.18.676967v2), [RFdiffusion3 Foundry source](https://github.com/RosettaCommons/foundry/tree/production/models/rfd3), and [Emyx arXiv preprint](https://arxiv.org/html/2606.19377v1).*

---

## Downloading Paper Checkpoints

All 25 SHA-256 verified ICLR 2027 checkpoints live in [`Zatom-AI/Zatom-2`](https://huggingface.co/Zatom-AI/Zatom-2/tree/main/paper-ready-checkpoints) on Hugging Face and can be listed and downloaded directly with the `nucleus` CLI:

```bash
nucleus list-available

# Flagship 270M multitask molecule & crystal model (Configuration VI)
nucleus install zatom2
# Or install using its explicit paper identifier:
nucleus install zatom2-table1-zatom2-l-joint-properties-ablation

# Standalone drug-like molecule generator trained on GEOM-Drugs (Table 2a)
nucleus install zatom2-table2-geom-drugs-unconditional

# Standalone crystal structure predictor trained on MP20 (Table 20)
nucleus install zatom2-table20-mp20-structure-prediction

# Base protein generator transferred from Configuration V onto SCOPe-2k (Table 3)
nucleus install zatom2-table3-scope-from-joint-properties-force-conditioned

# Rebalanced Base continuation with restored crystal weights (Table 9) and its SCOPe-2k protein model (Table 11)
nucleus install zatom2-table9-joint-properties-mat10-1-1
nucleus install zatom2-table11-scope-from-joint-properties-force-conditioned-mat10-1-1

# Extended energy-and-force (MLIP) finetune (raw epoch 236, Table 10)
nucleus install zatom2-table10-properties-finetune-from-joint-properties-epoch240

# Drug-binding protein pocket generator transferred from Configuration V onto SPINDR (Table 24)
nucleus install zatom2-table24-spindr-from-joint-properties-force-conditioned
```

### How checkpoint names map to the paper

Every identifier follows the numbering of our camera-ready **ICLR 2027** manuscript so you can trace any model straight back to its table or figure:

- **Table 1** — Pretraining ablation ladder across molecules, crystals, structure prediction, force conditioning, and energy/force prediction (Configurations I–VI).
- **Table 2** — Standard benchmarks trained from scratch on GEOM-Drugs and joint QM9 + MP20.
- **Table 3** — Base (140M) protein generation models transferred to the 2,000-protein SCOPe-2k dataset.
- **Table 9** — Ten-epoch continuation of Configuration V with crystal geometry loss weights restored to `10/1/1`.
- **Table 10** — Dedicated energy-and-force finetuning runs.
- **Table 11** — Expanded protein transfer ladder covering Small (70M, molecule-only pretraining) models and the rebalanced `10/1/1` Base continuation.
- **Table 20** — Standalone MP20 crystal structure prediction.
- **Table 24** — SPINDR ligand-conditioned protein binder design.
- **Figure 3** — Data-scaling endpoints trained on 500,000 structures per domain for 80 effective epochs (`epoch16`, saved at raw zero-based epoch 15).

### Registered protein and drug-pocket checkpoints

To keep downloads clean and unambiguous, the registry includes only the exact checkpoints selected by our manuscript sweep for protein monomer and ligand-binder evaluation. Note that for pretrained models, the global optimizer step counts both pretraining and biological finetuning, while the rightmost column shows the biological finetuning steps alone:

| Checkpoint Identifier | Global Optimizer Step | Protein / Binder Training Steps |
| --- | ---: | ---: |
| `zatom2-table3-scope-no-pretraining` | 25,000 | 25,000 |
| `zatom2-table3-scope-from-joint-force-conditioned` | 120,000 | 20,000 |
| `zatom2-table3-scope-from-joint-properties-force-conditioned` | 130,000 | 30,000 |
| `zatom2-table3-scope-from-joint-without-force-conditioning` | 125,000 | 25,000 |
| `zatom2-table11-scope-from-joint-properties-force-conditioned-mat10-1-1` | 155,000 | 46,584 |
| `zatom2-table11-scope-zatom2-s-no-pretraining` | 35,000 | 35,000 |
| `zatom2-table11-scope-zatom2-s-from-omol25-unconditional-without-force-conditioning` | 145,000 | 47,484 |
| `zatom2-table11-scope-zatom2-s-from-omol25-unconditional-force-conditioned` | 135,000 | 37,485 |
| `zatom2-table11-scope-zatom2-s-from-omol25-joint-force-conditioned` | 140,000 | 35,408 |
| `zatom2-table24-spindr-no-pretraining` | 35,000 | 35,000 |
| `zatom2-table24-spindr-from-joint-properties-force-conditioned` | 145,000 | 47,400 |

---

## Deeper Technical Guides

Additional protocol and study notes specific to Zatom-2 live inside `models/zatom2/docs/`:

- [**Table 2 Benchmark Evaluation (QM9 & MP20)**](docs/table2_evaluation.md) — Exact chemistry environment, isolated LeMat-GenBench setup, resumable multi-stage scoring, and metric definitions.
- [**Downloading External Table 2 Oracle Weights**](docs/table2_checkpoints.md) — Hash-verified download instructions for ORB, MACE, and UMA before running offline crystal evaluations.
- [**SCOPe-2k Training-Set Designability Study**](docs/scope_training_designability.md) — Baseline refolding measurement across all 2,000 experimental SCOPe training structures.
- [**Zero-Shot Coordinate Relaxation Probe**](docs/zero_shot_relaxation.md) — Testing how well a single denoiser pass cleans up perturbed molecules and rattled crystals without extra training.
- [**Appendix C Galleries & Latent-Space Analysis**](docs/manuscript/visualization/README.md) — Rebuilding the Mol\* structure galleries and internal embedding comparisons featured in the manuscript.
