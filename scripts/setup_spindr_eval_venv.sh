#!/bin/bash
# Bootstrap a portable Python 3.12 evaluation virtualenv for Appendix E SPINDR
# ligand-conditioned protein binder scoring (PoseBusters + LigandMPNN + holo
# ESMFold2-Fast + ipSAE2 + TM-align aggregation).
#
# Usage:
#   bash scripts/setup_spindr_eval_venv.sh [TARGET_VENV_DIR]
#
# Optionally set SPINDR_EVAL_WHEELS_DIR to a local directory containing
# pre-built ESMFold2/transformers/ipsae2 wheels for offline installation.

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_DIR="${REPO_DIR:-$(cd "$SCRIPT_DIR/.." && pwd)}"
TARGET_VENV="${1:-${EVAL_VENV:-$REPO_DIR/.venv-spindr-eval}}"
WHEELS_DIR="${SPINDR_EVAL_WHEELS_DIR:-}"

if [[ -z "${PYTHON_BIN:-}" ]]; then
    if command -v python3.12 >/dev/null 2>&1; then
        PYTHON_BIN="$(command -v python3.12)"
    else
        PYTHON_BIN="3.12"
    fi
fi

echo "[setup_spindr_eval_venv] Creating evaluation venv at $TARGET_VENV (python=$PYTHON_BIN)..."
uv venv --clear --python "$PYTHON_BIN" "$TARGET_VENV"

export UV_LINK_MODE="${UV_LINK_MODE:-copy}"

if [[ -n "$WHEELS_DIR" && -f "$WHEELS_DIR/transformers-4.57.6-py3-none-any.whl" && -f "$WHEELS_DIR/esm-3.3.0-py3-none-any.whl" && -f "$WHEELS_DIR/ipsae2-0.1.10-py3-none-any.whl" ]]; then
    echo "[setup_spindr_eval_venv] Installing evaluation dependencies + staged Biohub ESMFold2/transformers wheels..."
    uv pip install --python "$TARGET_VENV/bin/python" \
        "$WHEELS_DIR/transformers-4.57.6-py3-none-any.whl" \
        "$WHEELS_DIR/ipsae2-0.1.10-py3-none-any.whl" \
        "${REPO_DIR}/models/zevals[proteins]" \
        "posebusters==0.6.5" \
        "biotite>=1.4,<2.0" \
        "rdkit>=2024.3" \
        "scipy>=1.13" \
        "pandas>=2.2" \
        "gemmi>=0.6" \
        "pydssp>=0.9" \
        "dockq>=2.1" \
        "biopython>=1.83" \
        "einops" \
        "msgpack-numpy" \
        "cloudpathlib" \
        "httpx" \
        "tenacity" \
        "zstd" \
        "brotli" \
        "attrs" \
        "scikit-learn" \
        "pygtrie" \
        "boto3" \
        "accelerate"
    uv pip install --python "$TARGET_VENV/bin/python" --no-deps \
        "$WHEELS_DIR/esm-3.3.0-py3-none-any.whl"
else
    echo "[setup_spindr_eval_venv] Installing VCS extras zevals[proteins-esmfold2,ipsae2]..."
    uv pip install --python "$TARGET_VENV/bin/python" \
        "${REPO_DIR}/models/zevals[proteins-esmfold2,ipsae2]" \
        "posebusters==0.6.5" \
        "biotite>=1.4,<2.0" \
        "rdkit>=2024.3" \
        "scipy>=1.13" \
        "pandas>=2.2" \
        "gemmi>=0.6" \
        "pydssp>=0.9" \
        "dockq>=2.1" \
        "biopython>=1.83"
fi

"$TARGET_VENV/bin/python" -c "
import biotite, esm, ipsae, posebusters, rdkit, scipy, torch, zevals
from esm.models.esmfold2 import ESMFold2InputBuilder, LigandInput, ProteinInput, StructurePredictionInput
from transformers.models.esmfold2.modeling_esmfold2 import ESMFold2Model
from zevals.interfaces.ipsae2 import _backend
from zevals.oracles.inverse_folders.ligand_mpnn import LigandMPNNFolder
from zevals.oracles.structure_predictors.esmfold2 import ESMFold2Predictor
_backend()
print('[setup_spindr_eval_venv] Verified all SPINDR evaluation imports successfully! torch=' + torch.__version__)
"
