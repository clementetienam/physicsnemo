#!/bin/bash
cat <<'EOF'
#############################################################
# Author: Clement Etienam
# PHYSICSNEMO + PYTORCH VENV SETUP, MATCHED TO THE LOCAL CUDA
# - Reads the CUDA version from nvcc (or the driver if no nvcc)
# - Installs the PyTorch wheel built for that CUDA (cuXYZ index)
# - Installs the newest PhysicsNeMo that accepts that torch
# - Attempts official Transformer Engine build (needs cuDNN 9.x)
# - If cuDNN/TE build fails, installs a safe shim (use_te=False)
#
# Overrides (env): CUDA_HOME, TORCH_CUDA_TAG (e.g. cu128),
#                  PHYSICSNEMO_VERSION (e.g. 1.3.0), VENV_NAME
#############################################################
EOF

set -euo pipefail

echo "Setting up venv for PhysicsNeMo + PyTorch matched to the local CUDA"

# --- Sanity: GPU present?
if ! command -v nvidia-smi >/dev/null; then
  echo "[FAIL] No NVIDIA GPU detected."; exit 1
fi

# --- Find nvcc and CUDA_HOME (PATH, CUDA_HOME, /usr/local/cuda, HPC SDK)
NVCC=""
for c in "${CUDA_HOME:-}/bin/nvcc" "$(command -v nvcc || true)" /usr/local/cuda/bin/nvcc \
         /opt/nvidia/hpc_sdk/Linux_*/*/cuda/*/bin/nvcc; do
  if [ -n "$c" ] && [ -x "$c" ]; then NVCC="$c"; break; fi
done
if [ -n "$NVCC" ]; then
  export CUDA_HOME="$(cd "$(dirname "$NVCC")/.." && pwd)"
  CUDA_VER="$("$NVCC" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')"
  echo "[OK] nvcc: $NVCC  (CUDA $CUDA_VER, CUDA_HOME=$CUDA_HOME)"
else
  CUDA_VER="$(nvidia-smi | sed -n 's/.*CUDA Version: *\([0-9]*\.[0-9]*\).*/\1/p' | head -1)"
  echo "WARNING: nvcc not found; using the driver's CUDA $CUDA_VER (runtime only, no TE build)"
fi
CUDA_MAJOR="${CUDA_VER%%.*}"
CUDA_MINOR="${CUDA_VER##*.}"

# --- PyTorch wheel index for that CUDA: the newest cuXY tag not newer than the
#     local CUDA (wheels ship their own runtime; they need a driver >= their CUDA).
if [ -z "${TORCH_CUDA_TAG:-}" ]; then
  TORCH_CUDA_TAG=""
  for tag in cu130 cu129 cu128 cu126 cu124 cu121 cu118; do
    v="${tag#cu}"; tmaj="${v:0:2}"; tmin="${v:2}"
    if [ "$tmaj" -lt "$CUDA_MAJOR" ] || { [ "$tmaj" -eq "$CUDA_MAJOR" ] && [ "$tmin" -le "$CUDA_MINOR" ]; }; then
      if curl -fsI "https://download.pytorch.org/whl/$tag/torch/" >/dev/null 2>&1; then
        TORCH_CUDA_TAG="$tag"; break
      fi
    fi
  done
  [ -n "$TORCH_CUDA_TAG" ] || { echo "[FAIL] No PyTorch wheel index for CUDA $CUDA_VER"; exit 1; }
fi
echo "[OK] PyTorch wheels: https://download.pytorch.org/whl/$TORCH_CUDA_TAG"

# --- Pick python
if command -v python3.12 >/dev/null; then
  PYTHON_BIN=python3.12
elif command -v python3.11 >/dev/null; then
  PYTHON_BIN=python3.11
elif command -v python3.10 >/dev/null; then
  PYTHON_BIN=python3.10
else
  PYTHON_BIN=python3
fi
echo "[OK] Using $($PYTHON_BIN --version)"

# --- Create venv
VENV_NAME="${VENV_NAME:-physicsnemo_venv}"
$PYTHON_BIN -m venv "$VENV_NAME"
# shellcheck source=/dev/null
source "$VENV_NAME/bin/activate"

# --- Toolchain / CUDA env
export CC=gcc CXX=g++
export CFLAGS="-O2 -fPIC" CXXFLAGS="-O2 -fPIC"
if [ -n "${CUDA_HOME:-}" ]; then
  export PATH=$CUDA_HOME/bin:$PATH
  export LD_LIBRARY_PATH=$CUDA_HOME/lib64:${LD_LIBRARY_PATH:-}
  export CPATH=$CUDA_HOME/include:${CPATH:-}
  export NVTE_CUDA_INCLUDE_PATH=$CUDA_HOME/include
fi

echo "[OK] Python: $(python --version)"
echo "[OK] Pip:    $(pip --version)"

# --- Clean conflicting installs
pip uninstall -y torch torchvision torchaudio \
  transformer-engine transformer_engine dgl || true

# --- Base wheels
pip install --upgrade pip setuptools wheel typing-extensions --no-build-isolation
pip install Cython numpy --no-build-isolation

# --- PyTorch for this CUDA
echo "Installing PyTorch ($TORCH_CUDA_TAG)"
pip install --index-url "https://download.pytorch.org/whl/$TORCH_CUDA_TAG" \
  torch torchvision torchaudio --no-build-isolation
TORCH_VER="$(python -c 'import torch; print(torch.__version__.split("+")[0])')"
echo "[OK] torch $TORCH_VER"
# Pin that torch for everything after, so no later install swaps it for a CPU or other-CUDA build
CONSTRAINTS="$VENV_NAME/torch-constraints.txt"
python - "$CONSTRAINTS" <<'PY'
import sys, importlib.metadata as md
with open(sys.argv[1], "w") as f:
    for p in ("torch", "torchvision", "torchaudio"):
        f.write(f"{p}=={md.version(p)}\n")
PY
export PIP_CONSTRAINT="$CONSTRAINTS"

# --- Try to ensure cuDNN headers are present (needed by TE build)
if [ -n "${CUDA_HOME:-}" ] && [ ! -f "$CUDA_HOME/include/cudnn.h" ] && [ -f "/usr/include/cudnn.h" ]; then
  export CPATH=/usr/include:${CPATH:-}
fi
for d in /usr/include/x86_64-linux-gnu /usr/include/aarch64-linux-gnu; do
  [ -f "$d/cudnn.h" ] && export CPATH=$d:${CPATH:-}
done

echo "Check cudnn.h..."
if [ -n "${CUDA_HOME:-}" ] && [ -f "$CUDA_HOME/include/cudnn.h" ]; then
  echo "   [OK] found at \$CUDA_HOME/include"
elif [ -f "/usr/include/cudnn.h" ]; then
  echo "   [OK] found at /usr/include"
else
  echo "   WARNING: cudnn.h not found; TE build may fail (will fallback to shim)."
fi

# --- Attempt official Transformer Engine install (PyTorch extension)
TE_OK=0
if [ -n "$NVCC" ]; then
  echo "Installing Transformer Engine (PyTorch extension)..."
  export NVTE_FRAMEWORK=pytorch
  export MAX_JOBS=1 NVTE_BUILD_THREADS_PER_JOB=1  # avoid OOM
  set +e
  pip install --no-build-isolation "transformer_engine[pytorch]" && \
    python -c "import transformer_engine.pytorch" && TE_OK=1
  if [ "$TE_OK" -ne 1 ]; then
    echo "Retrying TE from GitHub @stable..."
    pip uninstall -y transformer-engine transformer_engine
    pip install --no-build-isolation git+https://github.com/NVIDIA/TransformerEngine.git@stable && \
      python -c "import transformer_engine.pytorch" && TE_OK=1
  fi
  set -e
fi

# --- If TE still not importable, install a harmless shim (works with use_te=False)
if [ "$TE_OK" -ne 1 ]; then
  echo "Installing Transformer Engine shim (safe with use_te=False)..."
  python - <<'PY'
import site, pathlib
p = pathlib.Path(site.getsitepackages()[0]) / "transformer_engine" / "pytorch"
p.mkdir(parents=True, exist_ok=True)
(p / "__init__.py").write_text("# shim for use_te=False\n__all__ = []\n")
print("Shim installed at:", p)
PY
  export TRANSFORMER_ENGINE_DISABLE=1
  echo "ℹ Using shim; set 'use_te=False' in Transolver."
else
  echo "[OK] Transformer Engine ready. You can use 'use_te=True' or keep it False."
fi

# --- PhysicsNeMo for this torch: the newest release whose torch requirement the
#     pinned torch satisfies (pip backtracks through releases under the constraint).
CUPY="cupy-cuda${CUDA_MAJOR}x"
if [ -n "${PHYSICSNEMO_VERSION:-}" ]; then
  PNEMO="nvidia-physicsnemo==$PHYSICSNEMO_VERSION"
else
  PNEMO="nvidia-physicsnemo"
fi
echo "Installing $PNEMO for torch $TORCH_VER, and $CUPY"
pip install "$PNEMO" "$CUPY" --no-build-isolation
pip install vtk termcolor
pip install \
  xlsxwriter PyWavelets scikit-mps kneed pyDOE FyeldGenerator py-cpuinfo gdown pyvista \
  gstools scikit-image accelerate einops loky xgboost numba scikit-learn pandas openpyxl \
  gpytorch mlflow tqdm wandb pillow sympy fsspec pyaml --no-build-isolation mayavi
pip install hydra-core h5py filelock --no-build-isolation

# --- Verifications
echo "System checks..."
nvidia-smi
[ -n "$NVCC" ] && "$NVCC" --version || echo "WARNING: nvcc not found (ok if you only need runtime)."
python - <<'PY'
import torch, physicsnemo
print("PyTorch:", torch.__version__, "CUDA:", torch.version.cuda, "is_available:", torch.cuda.is_available())
print("PhysicsNeMo:", physicsnemo.__version__)
PY

# --- Test PhysicsNeMo import + Transolver instantiation with use_te=False
python - <<'PY'
try:
    from physicsnemo.models.transolver import Transolver
    m = Transolver(
        functional_dim=4, out_dim=1,
        n_layers=8, n_hidden=256, n_head=8,
        use_te=False, unified_pos=True, structured_shape=(22,46,112),
    )
    print("[OK] PhysicsNeMo Transolver constructed (use_te=False).")
except Exception as e:
    print("[FAIL] PhysicsNeMo import failed:", e)
PY

pip freeze > installed_physicsnemo_env.txt

echo ""
echo "#############################################################"
echo "[OK] Setup complete: CUDA $CUDA_VER -> torch $TORCH_VER ($TORCH_CUDA_TAG) -> $(python -c 'import physicsnemo; print("physicsnemo", physicsnemo.__version__)')"
echo "To activate later: source $VENV_NAME/bin/activate"
echo "#############################################################"
