# Data and Reference Preparation

This guide explains where to obtain every dataset used to train and evaluate Zatom-2, how to install the companion archive of precomputed evaluation references, and how to recreate any derived cache from scratch.

Run all commands below from the repository root after setting up the environment with `uv sync --locked --extra all`. Copy `.env.example` to `.env` and fill in your local dataset paths. Large raw corpora, external model weights, and generated caches are kept out of Git; what *is* checked into this repository are the frozen split indices, energy-and-force normalization statistics, frozen evaluation manifests, and 1,500 reference CIF structures used by the paper's evaluations.

**In this guide:**
[OMol25 and OMat24](#omol25-and-omat24) ·
[Reference Data Archive (Release 1.0.0)](#reference-data-archive-release-100) ·
[QM9 and MP20](#qm9-and-mp20) ·
[GEOM-Drugs](#geom-drugs) ·
[SCOPe-2k Proteins](#scope-2k-proteins) ·
[SPINDR Protein–Ligand Complexes](#spindr-proteinligand-complexes-384-tokens) ·
[Dataset Licenses](#dataset-licenses)

---

## OMol25 and OMat24

Zatom-2's five-million-structure pretraining corpus combines two quantum-chemistry datasets released by Meta FAIR:

- **OMol25 (train 4M and validation)** — download from the [official OMol25 data card](https://huggingface.co/facebook/OMol25).
- **OMat24 (train 1M and validation)** — download from the [official OMat24 data card](https://huggingface.co/datasets/facebook/OMAT24).

Review and accept the upstream terms wherever prompted, then unpack the original ASE-LMDB shard archives without renaming or merging any files. The Hugging Face cards remain the authoritative source for download links and licensing terms.

> [!IMPORTANT]
> **Preserve exact shard layouts and counts.** Training expects exactly **3,986,754** OMol25 molecules and **1,009,850** OMat24 crystals, with OMat24's subset folders (`rattled-*`, `aimd-*`) left intact. Because the data loader sorts shard paths alphabetically, renaming, removing, or reordering shards will shift our frozen index selections. Keep validation strictly separate: full energy-and-force evaluation uses **2.76 million** OMol25 and **107,732** OMat24 validation records.

Once unpacked, export the four paths and verify your setup:

```bash
export OMOL25_DATA_DIR=/path/to/omol25/train_4M
export OMOL25_VAL_DIR=/path/to/omol25/val
export OMAT24_DATA_DIR=/path/to/omat24/train
export OMAT24_VAL_DIR=/path/to/omat24/val
python scripts/validate_data.py
```

Molecular shards are read through the [OMol25 loader configuration](../models/zatom2/configs/datasets/train/omol25/omol25.yaml) using AtomWorks' ASE database loaders to build atom arrays with energy and force labels; periodic crystals use the [OMat24 materials loader](../models/zatom2/configs/datasets/train/omat24/omat24.yaml). Before sampling begins, the shared training builder applies deterministic subsetting. For the 500,000-structure-per-domain scaling runs in Figure 3, separate NumPy PCG64 random generators seeded with `42` enforce these exact index fingerprints:

| Dataset | Selected-Index SHA-256 |
| --- | --- |
| OMol25 (500k subset) | `36b7366932ae1dbe3941743373610a063018697a2f2cd16664efbca114bdf01e` |
| OMat24 (500k subset) | `73d46f5304147e419a81c6df15f9a0fa628c199a525566637bf2b6fc887a5227` |

### Precomputed molecular bond databases

For molecular structure prediction, the paper perceives covalent bonds with Open Babel and holds disconnected multi-fragment complexes out of the structure-prediction task (leaving the connected 60.32% of the OMol25 training pool). To save you hours of preprocessing, the companion release archive already bundles our exact training and validation bond databases (see [Reference Data Archive (Release 1.0.0)](#reference-data-archive-release-100)):

```bash
python scripts/install_reference_data.py --archive zatom2-reference-data.tar.gz
```

If you prefer to rebuild both bond databases from scratch inside the pinned environment, run:

```bash
python scripts/prepare_omol25_bonds_lmdb.py \
  --input-dir "$OMOL25_DATA_DIR" --data-id all \
  --output data/omol25/sidecars/train_4M_all_bonds.lmdb
python scripts/prepare_omol25_bonds_lmdb.py \
  --input-dir "$OMOL25_VAL_DIR" --data-id all \
  --output data/omol25/sidecars/val_all_bonds.lmdb
```

Each companion database indexes records by `example_id` rather than positional row numbers, and writes any bond-perception failure reports beside the `.lmdb` file. During training, the connected-fragment filter is applied only to the structure-prediction task. Checked-in subset lists under `data/omol25/subsets/` preserve the original dataset order.

### Energy normalization and novelty references

The checked-in file `data/atomistic_property_statistics.v1.json` stores per-element reference energies and domain normalization scales fitted strictly on the training sets—never fit these statistics on validation or test splits. To recompute normalization statistics and novelty fingerprints from the same source shards:

```bash
python scripts/fit_atomistic_property_statistics.py \
  --output artifacts/atomistic_property_statistics.v1.json
python scripts/prepare_omol25_reference_smiles.py \
  --input-dir "$OMOL25_DATA_DIR" --partition all \
  --output data/omol25/subsets/omol25_train_4M_smiles_obabel.smi
python scripts/prepare_omol25_reference_fpsim2.py \
  --input data/omol25/subsets/omol25_train_4M_smiles_obabel.smi \
  --output data/omol25/subsets/omol25_train_4M_smiles_obabel_fpsim2.h5
python scripts/prepare_omat24_reference_fingerprints.py \
  --input-dir "$OMAT24_DATA_DIR" \
  --output data/omat24/subsets/train_1M_fingerprints.npy
```

Distribution similarity scoring via Atomistic Fréchet Distance (AFD) uses separate Conditional Equivariant Transformer weights and reference embeddings (see the [AFD guide](../models/zevals/docs/AFD-guide.md)). The OMol25 evaluation protocol points to a custom reference artifact, `data/omol25/geom_orca6_rdkit_conformers.pt`, whose size and SHA-256 are recorded in [`reference_data_manifest.json`](reference_data_manifest.json).

Our reference release archive includes all of these derived evaluation files together: `geom_orca6_rdkit_conformers.pt`, both OMol25 bond databases, the OMol25 and OMat24 novelty caches, the GEOM-subset training SMILES and fingerprints, and the cached `ct-scd-geom10` and `ct-scd-omol25` AFD reference features (along with the checksum and protocol metadata expected by the manuscript figure scripts). Do not substitute QM9 or MP20 reference features when scoring OMol25 molecules; for crystal AFD, use the `Ty-Perez/ct-scd-amp20` checkpoint and MP20 reference.

---

## Reference Data Archive (Release 1.0.0)

Because GitHub Releases caps individual files at 2 GB, the 2.26 GB (`2,255,986,830` bytes) archive `zatom2-reference-data.tar.gz` is published under release **`1.0.0`** (tag `1.0.0`) as two equal halves alongside a `checksums.sha256` verification file:

- `zatom2-reference-data.tar.gz.part00` (`1,127,993,415` bytes)
- `zatom2-reference-data.tar.gz.part01` (`1,127,993,415` bytes)

### 1. Download the split parts

Using the GitHub CLI:

```bash
gh release download 1.0.0 -R Zatom-AI/nucleus \
  -p "zatom2-reference-data.tar.gz.part*" \
  -p "checksums.sha256"
```

Or with `curl`:

```bash
curl -LO https://github.com/Zatom-AI/nucleus/releases/download/1.0.0/zatom2-reference-data.tar.gz.part00
curl -LO https://github.com/Zatom-AI/nucleus/releases/download/1.0.0/zatom2-reference-data.tar.gz.part01
curl -LO https://github.com/Zatom-AI/nucleus/releases/download/1.0.0/checksums.sha256
```

### 2. Verify and reassemble the archive

First confirm both downloaded halves match their published checksums:

```bash
sha256sum -c checksums.sha256 --ignore-missing
```

Next stitch the two parts back into one `.tar.gz` archive:

- **Linux / macOS:**
  ```bash
  cat zatom2-reference-data.tar.gz.part* > zatom2-reference-data.tar.gz
  ```
- **Windows (Command Prompt):**
  ```cmd
  copy /b zatom2-reference-data.tar.gz.part00 + zatom2-reference-data.tar.gz.part01 zatom2-reference-data.tar.gz
  ```

Finally verify the reassembled archive:

```bash
sha256sum -c checksums.sha256
```

### 3. Install into `data/`

Extract and verify every file into the repository's `data/` directory (or pass `--destination /path/to/data`):

```bash
python scripts/install_reference_data.py --archive zatom2-reference-data.tar.gz
```

The installer checks every extracted file's exact byte size and SHA-256 against [`reference_data_manifest.json`](reference_data_manifest.json). Existing identical files are kept untouched, while any conflicting file halts installation safely rather than silently overwriting your data.

> [!NOTE]
> This archive provides *derived* evaluation references only. Download the raw OMol25/OMat24 ASE-LMDB datasets and external oracle checkpoints separately as described above. Frozen index selections and normalization statistics are already tracked in Git. Check [release status](release_status.md) for publication details.

---

## QM9 and MP20

For the Table 2 joint molecule-and-crystal benchmark, follow the dedicated [QM9 and MP20 preparation guide](qm9_mp20.md). It downloads pinned source revisions—QM9 `fbf62fcfdcd61960160b04c3056d161ebb62724e` (exactly 100,000 training molecules) and MP20 `9d9e762a5590105b591e237cf3bc61bd5b671890` (exactly 27,138 training crystals)—converts them into ASE-LMDB shards, records source and index hashes, verifies final record counts, and refuses to mix new shards into an existing folder.

---

## GEOM-Drugs

Download the pinned GEOM-Drugs dataset and generate the 10,000-molecule evaluation manifest:

```bash
python scripts/download_geom.py --data-dir data/geom
python scripts/make_geom_unconditional_json.py --data-dir data/geom \
  --num-samples 10000 --seed 42 \
  --output models/zatom2/docs/examples/geom_drugs_unconditional_10000.json
```

The downloader automatically checks Hugging Face revision `855cd36632b30787b913743ec21903283dba41c8` and archive SHA-256 `3183cae6e8eaaa63500cc67fd1e949d62d4c97b27148c922486ef008359856d5`. The training split spans **243,480** molecules and **1,172,577** conformers (up to five released conformers per molecule), treated as separate training examples. Keep in mind that ConfGF/GO-Flow conformer generation is a separate experimental protocol and must not be scored with unconditional GEOM manifests.

---

## SCOPe-2k Proteins

The exact SCOPe-2k domain lists and CSV tables are already checked in under `data/scope/rungs/seed0` (along with seeds `1` and `2` where present in the source snapshot). Download the experimental SCOPe 2.08 ASTRAL-40 coordinates and link them into place:

```bash
mkdir -p data
curl -L --fail https://scop.berkeley.edu/downloads/pdbstyle/pdbstyle-sel-gs-bib-40-2.08.tgz \
  -o data/pdbstyle-sel-gs-bib-40-2.08.tgz
tar -xf data/pdbstyle-sel-gs-bib-40-2.08.tgz -C data
python scripts/link_scope_structures.py --pdbstyle-dir data/pdbstyle-2.08
```

`link_scope_structures.py` links directly from the frozen CSV without resampling domains. If you want to recreate the fold-balanced selection from scratch, run [`prepare_scope_rungs.py`](../scripts/prepare_scope_rungs.py) with Genie's `coords/*.npy`, `classes.txt`, and original pdbstyle files—it cycles through shuffled SCOPe fold groups, excludes the six parser-incompatible domains, and constructs nested 1k, 2k, and 4k selections from the 3,936-domain short-protein pool.

Protein preprocessing also relies on AtomWorks' Chemical Component Dictionary (CCD) reference catalog. Configure `CCD_MIRROR_PATH` following the [AtomWorks setup guide](https://github.com/amorehead/atomworks); our seeded protein sampler checks for this mirror upfront and exits cleanly before loading a model if it is missing.

---

## SPINDR Protein–Ligand Complexes (≤384 Tokens)

Download the SPINDR protein–ligand complex archive from [Zenodo (10.5281/zenodo.16375073)](https://doi.org/10.5281/zenodo.16375073), unpack it locally, and build the $\le$384-token split—**23,955** training, **43** validation, and **137** test complexes with zero parent-PDB overlap across splits:

```bash
python scripts/prepare_spindr_ligand_binder.py \
  --raw-dir /path/to/spindr/extracted \
  --output-dir data/spindr/processed_le384
```

Then set `SPINDR_DATA_DIR=./data/spindr/processed_le384` in `.env` before launching `paper-appendix-spindr-ligand-binder` training or `scripts/evaluate_spindr_ligand_binder.py`.

---

## Dataset Licenses

| Dataset | License / Usage Terms |
| --- | --- |
| **OMol25** and **OMat24** | CC BY 4.0 |
| **QM9** | CC0 |
| **MP20** | Materials Project and upstream redistribution terms |
| **GEOM-Drugs** | CC0 |
| **SCOPe / ASTRAL** | Upstream SCOPe terms (underlying PDB coordinates are CC0) |
| **SPINDR** | CC BY 4.0 on Zenodo (underlying PDB structures are CC0 1.0) |
| **LeMat-Bulk** | CC BY 4.0 |

Consult the dataset-license table in the [ICLR 2027 manuscript](https://openreview.net/forum?id=1YLDlrCVvr) and each dataset's official upstream card for complete attribution and reuse conditions.
