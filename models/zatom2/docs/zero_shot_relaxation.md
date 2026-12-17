# Zero-Shot Coordinate Relaxation Probe

Can a frozen generative model clean up a noisy 3D structure in a single forward pass—without any fine-tuning, gradient-based force guidance, candidate ranking, or multiple tries? This probe puts our frozen flagship **Zatom-2-L** joint-property checkpoint (`zatom2-table1-zatom2-l-joint-properties-ablation`, Configuration VI; labeled Table 3 in the earlier draft) to that exact test, keeping every atom and chemical element fixed while asking the model to predict a calmer 3D geometry in one shot.

---

## Key Findings (September 17, 2026)

> [!NOTE]
> **Takeaway: Fast partial cleanup, not a full replacement for iterative relaxation.** A single denoiser pass substantially reduces both energy and atomic forces across perturbed molecules and rattled crystals—all 2,496 input and output structures scored cleanly—but none of the 2,304 generated outputs (including 16-pass controls) reached a strict local energy minimum (maximum atomic force below `0.05 eV/Å`).

In the table below, the primary requested force target is `0.05 eV/Å`. Force ratios report the median paired ratio of output-to-input mean atomic force (lower means calmer), along with 95% bootstrap confidence intervals across the 32 source structures; energy changes (`ΔE/atom`) are medians in eV/atom:

| Input Geometry & Force Target | Output / Input Force Ratio [95% CI] | Median ΔE / Atom (eV) | Both Energy & Force Improved |
| --- | ---: | ---: | ---: |
| Molecules, 0.1 Å noise, no force target | 0.173 [0.157, 0.201] | −0.431 | 32 / 32 |
| Molecules, 0.1 Å noise, target 0.05 eV/Å | 0.164 [0.147, 0.184] | −0.439 | 32 / 32 |
| Molecules, native geometry, target 0.05 eV/Å | 0.859 [0.711, 1.291] | −0.035 | 18 / 32 |
| Crystals, native rattled geometry, no force target | 0.454 [0.439, 0.567] | −0.276 | 31 / 32 |
| Crystals, native rattled geometry, target 0.05 eV/Å | 0.374 [0.339, 0.484] | −0.318 | 31 / 32 |
| Crystals, extra 0.1 Å noise, target 0.05 eV/Å | 0.367 [0.289, 0.433] | −0.368 | 31 / 32 |

### What the controls reveal

- **Finite force conditioning helps clearly on crystals, modestly on molecules:** Compared directly against unconditioned denoising on the same inputs, targeting `0.05 eV/Å` yields a paired force ratio of `0.795 [0.718, 0.890]` on native rattled crystals (improving 27 of 32 structures), while the molecular advantage is small and uncertain at `0.898 [0.864, 1.007]`.
- **Avoid asking for literal zero force:** Asking for an exact `0` force target performs much worse than a realistic small value like `0.05 eV/Å`. On clean native molecules, a literal zero target actually *raises* median energy by `0.025 eV/atom` and pushes the median force ratio up to `1.407`.
- **Where one-pass cleanup stops:** Primary output mean forces settle around `1.12 eV/Å` in both domains. Every one of the 32 primary molecular outputs passes our source-bond distance check (though that diagnostic alone does not establish full chemical or stereochemical validity). Confirmation structures span 7–117 atoms for molecules and 10–20 atoms for crystals, with chemical composition preserved by fixed-identity conditioning and source element labels.
- **Comparison against full iterative relaxation:** Running a full fixed-cell UMA/BFGS optimization on the same 0.1 Å inputs reaches the strict `< 0.05 eV/Å` max-force threshold on **30 / 32 molecules and 29 / 32 crystals** (versus 0 / 32 for single-pass denoising), taking a median of `97` and `117.5` iterations to reach median mean forces of `0.024` and `0.027 eV/Å`. The two molecular and three crystal runs that hit the 200-step cap remain included in those averages.

The full conditioning and noise grid, bootstrap intervals, source IDs, checkpoint hashes, package versions, and BFGS logs are archived in [`zero_shot_refinement_results.json`](manuscript/zero_shot_refinement_results.json). The qualified 32-structure result and control table appear in the [arXiv preprint](manuscript/arxiv_preprint.tex), and an expanded 50-structure version appears in the [ICLR 2027 manuscript](https://openreview.net/forum?id=1YLDlrCVvr) ([LaTeX source](manuscript/iclr2027_conference.tex)). Targeted numerical and aggregation tests pass; the LaTeX environments, references, and citations were audited, though no local LaTeX compiler was available during the original probe run.

---

## Single-Step UMA Baseline (September 24, 2026)

To compare single structural updates head-to-head, we also ran **one** fresh `UMA-S-1p2` BFGS step on the exact same 64 structures (32 perturbed molecules and 32 native rattled crystals). All 64 attempts succeeded and reduced both energy and mean force, though none reached max force below `0.05 eV/Å`:

| Input Cohort | One-Step UMA Force Ratio [95% CI] | One-Step UMA Mean Force (eV/Å) | One-Pass Zatom-2 Mean Force, Target 0.05 (eV/Å) |
| --- | ---: | ---: | ---: |
| Molecules, 0.1 Å perturbation | 0.764 [0.745, 0.771] | 5.506 | 1.116 |
| Crystals, native rattled geometry | 0.853 [0.830, 0.873] | 2.253 | 1.117 |

All output columns are medians across structures. Under these default settings, a single untuned BFGS step reduces force considerably less than Zatom-2's single denoiser pass (median energy changes of `−0.118` and `−0.065 eV/atom`), though this compares one default update against one forward pass rather than tuned step sizes or matched compute. The UMA checkpoint hash and package versions match the original oracle run, with recomputed input forces agreeing within `1.91e-6 eV/Å` and energies within `3.57e-6 eV`. Complete baseline metadata, per-sample metrics, and raw-file hashes are stored in the result artifact.

---

## Reproducing the Probe

First install the exact flagship checkpoint (expected SHA-256: `ebaa4afa55b7ab4d51df819ad45a95182cf03435a05460a37d1e64242c79b386`):

```bash
DEBUG=false .venv/bin/nucleus install zatom2-table1-zatom2-l-joint-properties-ablation
```

The probe runs with smoothed EMA weights, one denoiser recycle, and `bfloat16` mixed precision. Dataset directories are loaded from `.env`, and both `UMA-S-1p2` and `fairchem-core` must be available in your evaluation environment.

On a single NVIDIA A100 80 GB GPU, execute the five stages in order:

```bash
export DEBUG=false OMP_NUM_THREADS=4 PYTHONUNBUFFERED=1
.venv/bin/python scripts/probe_zero_shot_relaxation.py generate \
  --count 32 --seed 20260918 --output logs/zero_shot_relaxation/confirmation
.venv/bin/python scripts/probe_zero_shot_relaxation.py score \
  --output logs/zero_shot_relaxation/confirmation
.venv/bin/python scripts/probe_zero_shot_relaxation.py summarize \
  --output logs/zero_shot_relaxation/confirmation
.venv/bin/python scripts/probe_zero_shot_relaxation.py relax \
  --output logs/zero_shot_relaxation/confirmation
.venv/bin/python scripts/probe_zero_shot_relaxation.py one-step-uma \
  --output logs/zero_shot_relaxation/confirmation
```

Generation refuses to overwrite existing structures, while `score` and `relax` safely resume completed records. All raw geometries, per-candidate scores, manifests, and BFGS endpoints stay inside the output folder. The `one-step-uma` stage writes separate `uma_one_step_baseline.jsonl` and `uma_one_step_summary.json` files without overwriting existing records. Pass `--uma-checkpoint /path/to/uma-s-1p2.pt` to pin a local UMA file explicitly.

---

## Experimental Protocol

- **Pilot vs. confirmation split:** A separate pilot chose settings on 4 structures per domain (seed `20260917`), while the confirmation run evaluates 32 structures per domain (seed `20260918`) drawn in seeded random order from OMol25 validation and OMat24 validation (`rattled-300`). Eligible structures have 3–128 atoms, valid energy/force labels, and a supported structure-prediction condition; disconnected molecular graphs are excluded by normal preprocessing.
- **Pre-selected settings:** Before confirmation scoring began, the pilot locked `sigma=0.1 Å` for 0.1 Å perturbed molecules and `sigma=0.3 Å` for crystals at the `0.05 eV/Å` target, while retaining the entire grid in the summary rather than tuning per structure.
- **Coordinate perturbations:** Every structure is evaluated at its native coordinates and after adding zero-centered Gaussian coordinate noise with per-component standard deviations of `0.1 Å` and `0.3 Å` (reusing the same random direction across noise levels and targets).
- **Force conditioning targets:** Tested with no target, literal `0`, and `0.05 eV/Å`. Literal zero maps to `log10(max(target, 1e-8))` to match training transforms, while `0.05 eV/Å` checks that gains do not rely on extrapolating to that extreme boundary.
- **Single-pass denoising vs. 16-step rollout:** For denoiser noise scale `sigma` in `{0.1, 0.3, 1.0}` Å, the flow state is initialized at `t0 * X_input` with `t0 = 16 / (16 + sigma)` and decoded straight to its clean coordinate prediction in **one pass**—no added random noise and no force evaluations. The 16-pass control integrates the same flow from `sigma=0.3` using Euler steps with physical velocity `16 * V_L`.
- **Fixed chemical identity and crystal box:** Element identities, conditioning bonds, charge, and spin remain fixed. Crystals stay in Cartesian coordinates inside their original fixed unit cell—this probe tests fixed-cell coordinate cleanup, not unit-cell relaxation or the separate fractional-coordinate and lattice heads.
- **Independent oracle scoring:** `UMA-S-1p2` scores every input and output through its `omol` (molecules) or `omat` (crystals) head, pairing energies within identical composition and electronic state. Zatom-2's own energy/force heads are never used to score or pick structures.
- **Uncertainty and geometry checks:** Reported metrics include the median per-structure force ratio, paired energy change per atom, count improving both, and count reaching max force `< 0.05 eV/Å`. Confidence intervals use a 10,000-resample percentile bootstrap over source structures separately per condition (never treating individual atoms or variants as independent). Molecular bonds are checked against `0.65–1.5×` the sum of covalent radii as a quick geometry sanity check, not a complete validity or stereochemistry proof.
- **Iterative and single-step UMA references:** Iterative fixed-cell UMA/BFGS runs with `maxstep=0.04 Å`, `fmax=0.05 eV/Å`, and a 200-step cap, retaining failed or unconverged runs in all summaries. The single-step UMA baseline (Table 10 in the preprint) takes one fresh ASE BFGS update on the 32 perturbed molecules and 32 native rattled crystals using `alpha=70 eV/Å²` and `maxstep=0.04 Å` (displacement `F/70`, rescaled uniformly if any atom moves more than `0.04 Å`), with no optimizer history, line search, or tuning. One initial UMA evaluation sets the step, and a second measures the endpoint. Note that UMA acts as both the baseline potential and the scoring oracle.

---

## Scope and Caveats

Hold-out validation splits from OMol25 and OMat24 do not guarantee completely unseen molecular graphs or crystal compositions, and Gaussian coordinate noise is only a proxy for realistic high-energy conformers. Furthermore, UMA is a learned neural surrogate sharing similar training domains rather than a fresh quantum-chemistry DFT calculation, and lower mean force alone does not prove a true local minimum, intact stereochemistry, or chemical validity. Native molecular geometries serve as an essential negative control to reveal when denoising unnecessarily disturbs already-clean structures. Pilot outputs in `logs/zero_shot_relaxation/pilot_v2/` are kept strictly out of all confirmation statistics.
