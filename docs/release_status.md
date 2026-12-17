# Release Status and Provenance

This public release of **Nucleus** tracks the camera-ready **ICLR 2027** edition of **Zatom-2** alongside the **Zevals** evaluation suite in a single monorepo. It was synced from development snapshots `05f6ce04` and `eba4cb38`, together with the Table 2 and Table 20 checkpoint updates (`9ca39b80`, `212c0e5b`, `db244607`).

To keep the public repository focused, self-contained, and cleanly licensed, this release omits unreleased model families, post-ICLR exploratory branches (such as looped flows and AtomWorks 3 migrations), experimental StructureCloud training code, cluster-specific account and reservation scripts, private `.env` files, raw training logs, Weights & Biases / Overleaf administration scripts, scratch oracle prototypes, unfinished oracle adapters, and intermediate LaTeX build files.

---

## Published Artifacts and Dependencies

### 1. Pretrained model weights (25 checkpoints)

All 25 SHA-256 verified paper checkpoints are publicly hosted on Hugging Face at [`Zatom-AI/Zatom-2`](https://huggingface.co/Zatom-AI/Zatom-2) (pinned Hub revision `d60e4f8607dee2f885f29889345e6428cd800ed9`). Alongside the core pretraining and scaling ladder, this revision includes the newly added ICLR 2027 models:

- **GEOM-Drugs molecule generation (Table 2a):** `zatom2-table2-geom-drugs-unconditional`
- **Rebalanced Base continuation (Table 9):** `zatom2-table9-joint-properties-mat10-1-1` (Configuration V continued with restored `10/1/1` crystal weights)
- **Expanded SCOPe-2k protein transfer ladder (Table 11):** `zatom2-table11-scope-from-joint-properties-force-conditioned-mat10-1-1` and all four 70M `zatom2-table11-scope-zatom2-s-*` transfer checkpoints
- **MP20 crystal structure prediction (Table 20):** `zatom2-table20-mp20-structure-prediction`
- **SPINDR drug-binding protein pockets (Table 24):** `zatom2-table24-spindr-no-pretraining` and `zatom2-table24-spindr-from-joint-properties-force-conditioned`

### 2. Companion reference data archive (Release `1.0.0`)

Because large binary caches do not belong in Git history—and GitHub Releases enforces a 2 GB limit per file—our 2.26 GB (`2,255,986,830` bytes) evaluation reference archive `dist/zatom2-reference-data.tar.gz` is attached to GitHub release **`1.0.0`** (tag `1.0.0`) as two equal halves plus a checksum file:

- `zatom2-reference-data.tar.gz.part00` (`1,127,993,415` bytes)
- `zatom2-reference-data.tar.gz.part01` (`1,127,993,415` bytes)
- `checksums.sha256`

Every file's size and SHA-256 fingerprint is recorded in [`docs/reference_data_manifest.json`](reference_data_manifest.json). The archive bundles the original OMol25 training and validation bond sidecars, custom molecular AFD conformer records and cached reference features (including audited OMol25 metadata), OMol25 and OMat24 novelty caches, and the GEOM-subset training SMILES and fingerprints.

**Download and reassemble via GitHub CLI:**

```bash
gh release download 1.0.0 -R Zatom-AI/nucleus \
  -p "zatom2-reference-data.tar.gz.part*" \
  -p "checksums.sha256"
sha256sum -c checksums.sha256 --ignore-missing
cat zatom2-reference-data.tar.gz.part* > zatom2-reference-data.tar.gz
sha256sum -c checksums.sha256
```

**Or download directly with `curl`:**

```bash
curl -LO https://github.com/Zatom-AI/nucleus/releases/download/1.0.0/zatom2-reference-data.tar.gz.part00
curl -LO https://github.com/Zatom-AI/nucleus/releases/download/1.0.0/zatom2-reference-data.tar.gz.part01
curl -LO https://github.com/Zatom-AI/nucleus/releases/download/1.0.0/checksums.sha256
cat zatom2-reference-data.tar.gz.part* > zatom2-reference-data.tar.gz
```

**Install the verified files into `data/`:**

```bash
python scripts/install_reference_data.py --archive zatom2-reference-data.tar.gz
```

### 3. Camera-ready manuscript and preprint

The [Zatom-2 paper](https://openreview.net/forum?id=1YLDlrCVvr) is published at **ICLR 2027**. Its full camera-ready LaTeX source is included at [`models/zatom2/docs/manuscript/iclr2027_conference.tex`](../models/zatom2/docs/manuscript/iclr2027_conference.tex), and the preprint is hosted on [arXiv (2610.11454)](https://arxiv.org/abs/2610.11454).

### 4. External baselines outside the Zatom-2 registry

Two comparison models referenced in the manuscript—the RFdiffusion3 SCOPe-2k protein baseline and the separate GEOM conformer-generation checkpoint—remain external to the public Zatom-2 checkpoint registry.

## Publishing Python packages

The [Publish to PyPI workflow](https://github.com/Zatom-AI/nucleus/actions/workflows/publish-pypi.yml) publishes `zatom-nucleus` and `zatom2` together when a maintainer publishes a stable GitHub release with a new `vX.Y.Z` tag. Hatch reads the version from Git. Zevals ships inside `zatom-nucleus`.

### One-time setup

1. In [GitHub environments](https://github.com/Zatom-AI/nucleus/settings/environments), create `pypi`. Under **Deployment branches and tags**, select **Selected branches and tags** and add a **tag** rule for `v*.*.*`.
2. On PyPI, a project owner must add a [GitHub trusted publisher](https://docs.pypi.org/trusted-publishers/adding-a-publisher/) to both [zatom-nucleus](https://pypi.org/manage/project/zatom-nucleus/settings/publishing/) and [zatom2](https://pypi.org/manage/project/zatom2/settings/publishing/). Use these values for each project.

   | Field | Value |
   | --- | --- |
   | Owner | `Zatom-AI` |
   | Repository name | `nucleus` |
   | Workflow filename | `publish-pypi.yml` |
   | Environment name | `pypi` |

Only the upload job can request a short-lived PyPI credential. No API token secret is needed.

### Release procedure

1. To check the build at any time, run `gh workflow run publish-pypi.yml --ref main`. Manual runs build and check both packages and skip the upload. They cannot verify PyPI authorization.
2. Tag a commit containing the workflow, push the tag, and publish its GitHub release. A tag push alone, a draft, or a prerelease will not upload anything.
3. Check the workflow run and confirm that [zatom-nucleus](https://pypi.org/project/zatom-nucleus/) and [zatom2](https://pypi.org/project/zatom2/) each list a wheel and source distribution for the new version.

If an upload fails partway through, fix the cause and use **Re-run failed jobs** on the same run to reuse the checked files. The uploader skips files already on PyPI. To replace a published file, issue a new version.
