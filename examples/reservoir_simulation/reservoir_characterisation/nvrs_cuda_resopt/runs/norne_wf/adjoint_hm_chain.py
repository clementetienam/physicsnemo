# SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Author: Clement Etienam
"""Both NVRS-CUDA adjoint history matches, one after the other on the Ada (2026-12-16): from the prior
mean, then from the champion of the HM competition.  Each ends with
adjoint_hm_compare.py, so the page in the GUI's Adjoint HM tab always holds what has finished.

    python runs/norne_wf/adjoint_hm_chain.py [--iters 10]
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
it = sys.argv[sys.argv.index("--iters") + 1] if "--iters" in sys.argv else "10"
rc = subprocess.run([sys.executable, str(HERE / "adjoint_hm.py"), "hm", "--start", "prior", "--iters", it,
                     "--skip-check"]).returncode  # user 2026-12-16: start the match, no check first
print(f"prior match: exit {rc}", flush=True)
rc2 = subprocess.run([sys.executable, str(HERE / "adjoint_hm.py"), "hm", "--start", "champion", "--iters", it,
                      "--skip-check"]).returncode
print(f"champion match: exit {rc2}", flush=True)
sys.exit(rc or rc2)
