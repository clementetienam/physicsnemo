#!/usr/bin/env bash
# SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Clement Etienam

# install_physicsnemo.sh — PhysicsNeMo environment for the Norne pipeline on x86_64 Linux / WSL.
#
#   bash scripts/install_physicsnemo.sh          # creates ~/physicsnemo_venv
#
# The x86_64 counterpart of norne/scripts/docker/install_phynemo.sh (which targets the
# GB200 aarch64 HPC-SDK image: its CUDA_HOME is /opt/nvidia/hpc_sdk/LLinux_aarch64/..., a
# path that does not exist on x86 and has a doubled "L" on aarch64 too).  Same packages
# and pins; Transformer Engine is replaced by the same shim that script falls back to
# (the Norne models run with use_te=False), which avoids a long cuDNN-dependent build.
set -euo pipefail
VENV="${PHYSICSNEMO_VENV:-$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)/.venv}"
command -v nvidia-smi >/dev/null || { echo "no NVIDIA GPU visible"; exit 1; }
[[ -d "$VENV" ]] || python3 -m venv "$VENV"
# shellcheck source=/dev/null
source "$VENV/bin/activate"
pip install -q --upgrade pip "setuptools<82" wheel "typing-extensions>=4.12.2"
pip install -q Cython numpy
TI="${TORCH_INDEX:-https://download.pytorch.org/whl/cu128}"
python -c "import torch" 2>/dev/null || pip install -q --index-url "$TI" torch torchvision
# torchvision must come from the same index as torch: PyPI's build fails with "operator torchvision::nms does not exist"
python -c "import torchvision" 2>/dev/null || pip install -q --force-reinstall --no-deps --index-url "$TI" torchvision
python - <<'PY'
import pathlib, site
p = pathlib.Path(site.getsitepackages()[0]) / "transformer_engine" / "pytorch"
p.mkdir(parents=True, exist_ok=True)
(p / "__init__.py").write_text("# shim: the Norne models run with use_te=False\n__all__ = []\n")
(p.parent / "__init__.py").write_text("")
print("Transformer Engine shim at", p)
PY
pip install -q nvidia-physicsnemo==1.3.0 cupy-cuda12x
pip install -q vtk termcolor
pip install -q xlsxwriter PyWavelets scikit-mps kneed pyDOE FyeldGenerator py-cpuinfo gdown pyvista \
  gstools scikit-image accelerate einops loky xgboost numba scikit-learn pandas openpyxl \
  gpytorch mlflow tqdm pillow sympy pyaml
pip install -q hydra-core h5py "filelock==3.14" scipy matplotlib
python - <<'PY'
import torch
print("PyTorch", torch.__version__, "CUDA", torch.version.cuda, "GPUs", torch.cuda.device_count())
import physicsnemo
from physicsnemo.models.fno import FNO
from physicsnemo.models.transolver import Transolver
m = Transolver(functional_dim=4, out_dim=1, n_layers=2, n_hidden=64, n_head=4, use_te=False,  # Norne configuration: 2-D unified positions
               unified_pos=True, structured_shape=(46, 112))
print("PhysicsNeMo", physicsnemo.__version__, "- FNO and Transolver import OK")
import mpslib
print("scikit-mps (mpslib) OK")
PY
pip freeze > "$VENV/installed_physicsnemo_env.txt"
echo "PHYSICSNEMO_DONE  (activate: source $VENV/bin/activate)"
