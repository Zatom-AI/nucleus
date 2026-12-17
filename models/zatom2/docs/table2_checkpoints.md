# Downloading External Oracle Weights for Table 2

The crystal half of Zatom-2's Table 2 benchmark scores generated materials using an ensemble of three independent neural force fields—**ORB**, **MACE**, and **UMA**—inside LeMat-GenBench. Run the commands in this guide from the Nucleus repository root on a machine with internet access *before* submitting offline evaluation jobs.

Each command populates the exact local cache expected by the isolated LeMat environment without requiring a GPU or altering any installed packages. Our [LeMat-GenBench adapter](../../zevals/src/zevals/materials/lematgenbench.py) enforces every model identity and SHA-256 fingerprint listed below so crystal stability scores stay strictly comparable across runs.

---

## Step 1: Configure Environment and Cache Paths

First create the isolated Python 3.11 LeMat-GenBench environment by following the [Table 2 evaluation guide](table2_evaluation.md), then point these variables to its installation folder and your cache root:

```bash
export ZEVALS_LEMAT_GENBENCH_REPO="/path/to/lemat-genbench-table2"
export LEMAT_PYTHON="$ZEVALS_LEMAT_GENBENCH_REPO/.venv/bin/python"
export CACHED_PATH_CACHE_ROOT="$HOME/.cache/cached_path-table2"
mkdir -p "$CACHED_PATH_CACHE_ROOT"
```

Keep these environment variables exported whenever you launch evaluation. On shared clusters, place caches on persistent storage that supports file locking and is visible to all compute workers. You can also redirect Hugging Face benchmark reference caches with `HF_DATASETS_CACHE`, `HF_HUB_CACHE`, and `HF_XET_CACHE`.

> [!IMPORTANT]
> **Watch out for hardcoded cache paths in MACE and FAIRChem:** The pinned MACE loader always looks under `~/.cache/mace`, and the pinned FAIRChem loader explicitly passes `~/.cache/fairchem` to Hugging Face—meaning `HF_HUB_CACHE` does *not* redirect UMA's download path. Populate both locations before running offline workers.

---

## Step 2: Cache and Verify ORB (~102 MB)

Download `orb_v3_conservative_inf_omat` through `cached_path` rather than saving it manually to an arbitrary filename, so ORB finds the exact URL and ETag cache directory layout it expects:

```bash
"$LEMAT_PYTHON" - <<'PY'
import hashlib
from pathlib import Path
from cached_path import cached_path

url = (
    "https://orbitalmaterials-public-models.s3.us-west-1.amazonaws.com/"
    "forcefields/orb-v3/orb-v3-conservative-inf-omat-20250404.ckpt"
)
path = Path(cached_path(url))
with path.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
expected = "0a41ef1132ad9c41ee0c7b9d855fccabfefb97abe04625c97ec0d07930b6c0f0"
if digest != expected:
    raise RuntimeError(f"ORB checkpoint hash mismatch: {digest}")
print(f"ORB verified: {path} ({path.stat().st_size} bytes)")
PY
```

---

## Step 3: Cache and Verify MACE (~79 MB)

Request `medium-mpa-0` explicitly—passing plain `medium` fetches a different model. If the checkpoint is already cached (typically at `~/.cache/mace/macempa0mediummodel`), MACE reuses it automatically:

```bash
"$LEMAT_PYTHON" - <<'PY'
import hashlib
from pathlib import Path
from mace.calculators.foundations_models import download_mace_mp_checkpoint

path = Path(download_mace_mp_checkpoint("medium-mpa-0"))
with path.open("rb") as stream:
    digest = hashlib.file_digest(stream, "sha256").hexdigest()
expected = "75428afe3a1d7d8062e19bcaabd5c433623cabf308242ec9fb493e38604fb638"
if digest != expected:
    raise RuntimeError(f"MACE checkpoint hash mismatch: {digest}")
print(f"MACE verified: {path} ({path.stat().st_size} bytes)")
PY
```

---

## Step 4: Cache and Verify UMA and Its Atomic References

Downloading **UMA** requires approved Hugging Face access to the gated [`facebook/UMA`](https://huggingface.co/facebook/UMA) repository. Use the Hugging Face CLI bundled inside Nucleus (`.venv/bin/hf`) rather than an unrelated `hf` binary elsewhere on your `PATH`:

```bash
.venv/bin/hf auth whoami
# If needed, authenticate interactively with: .venv/bin/hf auth login

.venv/bin/hf download facebook/UMA checkpoints/uma-s-1.pt \
    --revision f611b917d9c68566bbbeccbb0aa0f7cad1696cb2 \
    --cache-dir "$HOME/.cache/fairchem"

.venv/bin/hf download facebook/UMA references/iso_atom_elem_refs.yaml \
    --revision f611b917d9c68566bbbeccbb0aa0f7cad1696cb2 \
    --cache-dir "$HOME/.cache/fairchem"
```

FAIRChem's `uma-s-1` loader needs both files, and our Table 2 adapter pins requests to this exact revision using the `omat` task head. Do not substitute `main` or a newer UMA release.

Confirm that the isolated LeMat environment can read and hash-verify both files completely offline:

```bash
"$LEMAT_PYTHON" - <<'PY'
import hashlib
from pathlib import Path
from huggingface_hub import hf_hub_download

revision = "f611b917d9c68566bbbeccbb0aa0f7cad1696cb2"
for filename in ("checkpoints/uma-s-1.pt", "references/iso_atom_elem_refs.yaml"):
    path = Path(hf_hub_download(
        "facebook/UMA", filename=filename, revision=revision,
        cache_dir=str(Path.home() / ".cache/fairchem"), local_files_only=True,
    ))
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    if filename.endswith(".pt"):
        expected = "02f83e20547294d3d47dd9dfbe4a4ee51eebca21b2e1febe63210e55b764cc78"
        if digest != expected:
            raise RuntimeError(f"UMA checkpoint hash mismatch: {digest}")
    print(f"{filename}: {path} ({path.stat().st_size} bytes), sha256={digest}")
PY
```

---

## Using Your Prepared Caches

If you started an evaluation worker before exporting `CACHED_PATH_CACHE_ROOT`, restart that worker—changing environment variables in another terminal will not update an already running process. As long as you keep the same checkpoint identities, scoring settings, and output folder, any completed CHGNet or LeMat progress will be reused cleanly.

> [!NOTE]
> The commands above prepare only the three neural force-field checkpoints and UMA's isolated-atom energy references. They do **not** pre-download the separate LeMat benchmark datasets, convex-hull phase references, or embedding references. Do not turn on global Hugging Face offline mode until those pinned datasets are cached as well—see the [LeMat-GenBench guide](../../zevals/docs/LeMat-GenBench-guide.md) for their exact revisions.
