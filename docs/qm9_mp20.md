# Preparing QM9 and MP20 for Table 2

This guide prepares the **QM9** molecule and **MP20** crystal datasets used in Zatom-2's Table 2 joint generation benchmark. While Zatom-1 read serialized PyTorch Geometric `.pt` files, Zatom-2's training configs read fast, memory-mapped ASE-LMDB database shards (`*.aselmdb`) through AtomWorks.

Run every command below from the repository root inside the installed Nucleus environment:

```bash
uv sync --locked --extra all
source .venv/bin/activate
```

---

## Canonical Benchmark Splits

The released [Zatom-1 data module][zatom-datamodule] defines standard benchmark partitions across 130,831 QM9 molecules and 45,229 MP20 crystals:

| Dataset | Training | Validation | Test | Total |
| --- | ---: | ---: | ---: | ---: |
| **QM9** (molecules) | 100,000 | 18,000 | 12,831 | 130,831 |
| **MP20** (crystals) | 27,138 | 9,046 | 9,045 | 45,229 |

Table 2 matches Zatom-1's exact training sizes: **100,000** QM9 molecules and **27,138** MP20 structures. MP20's validation and test splits are never included in training. When converting the data, our script writes a `manifest.json` file recording the source file's SHA-256 fingerprint, selection rule, random seed, record count, shard filenames, and selected-index hash.

---

## Step 1: Download the Zatom-1 Source Artifacts

The quickest route downloads the official preprocessed archives directly from the [Zatom-AI QM9][zatom-qm9-hf] and [Zatom-AI MP20][zatom-mp20-hf] Hugging Face repositories at pinned revisions.

> [!WARNING]
> These upstream files are serialized PyTorch Geometric checkpoints. Always verify that you are loading artifacts downloaded directly from a trusted source.

```bash
export ZATOM1_DATA_ROOT=/path/to/zatom1_sources

mkdir -p "$ZATOM1_DATA_ROOT/qm9"
mkdir -p "$ZATOM1_DATA_ROOT/mp_20"

hf download Zatom-AI/qm9 processed.tar.gz \
  --type dataset \
  --revision fbf62fcfdcd61960160b04c3056d161ebb62724e \
  --local-dir "$ZATOM1_DATA_ROOT/qm9"
hf download Zatom-AI/mp_20 processed.tar.gz \
  --type dataset \
  --revision 9d9e762a5590105b591e237cf3bc61bd5b671890 \
  --local-dir "$ZATOM1_DATA_ROOT/mp_20"

tar -C "$ZATOM1_DATA_ROOT/qm9" \
  -xzf "$ZATOM1_DATA_ROOT/qm9/processed.tar.gz"
tar -C "$ZATOM1_DATA_ROOT/mp_20" \
  -xzf "$ZATOM1_DATA_ROOT/mp_20/processed.tar.gz"

test -f "$ZATOM1_DATA_ROOT/qm9/data_v3.pt"
test -f "$ZATOM1_DATA_ROOT/mp_20/mp20.pt"
```

The archives extract directly into the folders above; our converter also recognizes the `processed/data_v3.pt` and `processed/mp20.pt` subdirectory layout produced by older Zatom-1 installs.

If you already have a local Zatom-1 checkout, you can alternatively run the [official Zatom-1 downloader][zatom-downloader] (note the underscore in `mp_20`):

```bash
cd /path/to/zatom
python zatom/data/download_data.py --dataset qm9
python zatom/data/download_data.py --dataset mp_20
```

That route populates `data/qm9` and `data/mp_20` inside the Zatom-1 checkout, though it also fetches raw files that our LMDB converter does not need.

---

## Step 2: Convert into ASE-LMDB Shards

`scripts/prepare_qm9_mp20_lmdb.py` converts both datasets into the exact ASE-LMDB format read by AtomWorks, keeping explicit hydrogens on QM9 molecules and storing MP20 crystals as fully periodic ASE `Atoms` structures with their space-group metadata intact. Afterward, it reopens the finished shards to verify every record count.

To match Zatom-1's split definitions, QM9 is shuffled with a dedicated PyTorch random generator seeded with `42` before taking the first 100,000 molecules, whereas MP20 keeps its original source order:

```bash
python scripts/prepare_qm9_mp20_lmdb.py qm9 \
  --source-root "$ZATOM1_DATA_ROOT/qm9" \
  --output-dir data/qm9/raw/train_100k \
  --num-examples 100000 \
  --seed 42 \
  --shard-size 10000

python scripts/prepare_qm9_mp20_lmdb.py mp20 \
  --source-root "$ZATOM1_DATA_ROOT/mp_20" \
  --output-dir data/mp_20/raw/train_27138 \
  --num-examples 27138 \
  --shard-size 10000
```

> [!NOTE]
> As a safety check, the converter refuses to write into a directory that already contains shards, a manifest, or partial output from an interrupted run. If you ever convert a different split, inspect any leftover files first and point `--output-dir` at a fresh folder.

During Table 2 training, each epoch draws 127,138 examples (the exact sum of 100,000 and 27,138) while choosing QM9 and MP20 with equal 50/50 probability—meaning individual structures from the smaller crystal dataset can be sampled more than once within an epoch.

---

## Step 3: Verify Loader Compatibility

Although the converter already checks record counts, you can run this quick standalone smoke test to confirm both directories load cleanly through the exact AtomWorks loaders used by our Hydra configs:

```bash
export QM9_DATA_DIR="$(pwd)/data/qm9/raw/train_100k"
export MP20_DATA_DIR="$(pwd)/data/mp_20/raw/train_27138"

python - <<'PY'
import os

from atomworks.ml.datasets import ASELMDBDataset
from atomworks.ml.datasets.loaders import (
    create_ase_atoms_loader,
    create_ase_materials_loader,
)

with ASELMDBDataset(
    paths=os.environ["QM9_DATA_DIR"],
    name="qm9_smoke",
    loader=create_ase_atoms_loader(res_name="LIG"),
    readonly=True,
    readahead=False,
) as qm9:
    assert len(qm9) == 100_000
    assert "atom_array" in qm9[0]
    assert not qm9[0]["atoms"].pbc.any()

with ASELMDBDataset(
    paths=os.environ["MP20_DATA_DIR"],
    name="mp20_smoke",
    loader=create_ase_materials_loader(
        res_name="LIG",
        wrap_fractional_coordinates=True,
        include_atom_array=True,
    ),
    readonly=True,
    readahead=False,
) as mp20:
    assert len(mp20) == 27_138
    record = mp20[0]
    assert record["atoms"].pbc.all()
    assert record["fractional_coordinates"].shape[1] == 3

print("QM9 and MP20 ASE-LMDB smoke checks passed.")
PY
```

---

## Step 4: Launch Training and Evaluation

The repository-local paths above match the defaults in `models/zatom2/configs/paths/data/default.yaml`. If you placed your shards somewhere else, export `QM9_DATA_DIR` and `MP20_DATA_DIR` before launching training:

```bash
export QM9_DATA_DIR=/path/to/qm9/train_100k
export MP20_DATA_DIR=/path/to/mp_20/train_27138

python scripts/train_paper.py paper-table2-qm9-mp20-unconditional-without-force-conditioning --devices 4
```

This experiment draws QM9 and MP20 equally and runs without an in-training validation loop. Once training completes, sample and score your checkpoint using the paper's exact QM9 chemistry stack and LeMat-GenBench crystal suite by following the [Table 2 evaluation guide](../models/zatom2/docs/table2_evaluation.md).

[zatom-datamodule]: https://github.com/Zatom-AI/zatom/blob/main/zatom/data/joint_datamodule.py
[zatom-downloader]: https://github.com/Zatom-AI/zatom/blob/main/zatom/data/download_data.py
[zatom-qm9-hf]: https://huggingface.co/datasets/Zatom-AI/qm9
[zatom-mp20-hf]: https://huggingface.co/datasets/Zatom-AI/mp_20
