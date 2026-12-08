# SPDX-FileCopyrightText: Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES.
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

"""One process per GPU for the surrogate training, as torchrun does (the environment PhysicsNeMo's
DistributedManager reads: RANK, WORLD_SIZE, LOCAL_RANK, MASTER_ADDR, MASTER_PORT).  torchrun's own
rendezvous needs libuv, which the Windows PyTorch builds lack; this starts the processes directly and
they meet in a plain TCP store (USE_LIBUV=0), with gloo for the collectives.  Rank r runs on
cuda:r of CUDA_VISIBLE_DEVICES.  If any rank fails, the others are stopped.

    python -m resopt.generic_ar.launch --nproc 2 -- <resopt.generic_ar.train arguments>
"""

from __future__ import annotations

import argparse
import os
import socket
import subprocess
import sys
import time


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def launch(nproc: int, train_args: list[str], module: str = "resopt.generic_ar.train") -> int:
    port = str(free_port())
    # the file store the ranks meet in (resopt.generic_ar.train._windows_dist_init); a fresh one per launch
    import tempfile
    store = os.path.join(tempfile.mkdtemp(prefix="resopt_dist_"), "store")
    procs = []
    for r in range(nproc):
        env = dict(os.environ, RANK=str(r), LOCAL_RANK=str(r), WORLD_SIZE=str(nproc), LOCAL_WORLD_SIZE=str(nproc),
                   MASTER_ADDR="127.0.0.1", MASTER_PORT=port, USE_LIBUV="0", RESOPT_DIST_STORE=store)
        procs.append(subprocess.Popen([sys.executable, "-m", module, *train_args], env=env))
    rc = 0
    try:
        while procs:
            for p in list(procs):
                code = p.poll()
                if code is None:
                    continue
                procs.remove(p)
                if code != 0:
                    rc = code
                    print(f"launch: a rank exited with code {code}; stopping the others", flush=True)
                    for q in procs:
                        q.kill()
                    procs = []
                    break
            time.sleep(1)
    except KeyboardInterrupt:
        for p in procs:
            p.kill()
        raise
    return rc


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    rest = []
    if "--" in argv:
        k = argv.index("--")
        argv, rest = argv[:k], argv[k + 1:]
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--nproc", type=int, required=True)
    ap.add_argument("--module", default="resopt.generic_ar.train")
    a, unknown = ap.parse_known_args(argv)  # without "--" (PowerShell may drop it): the rest goes on
    sys.exit(launch(a.nproc, unknown + rest, a.module))


if __name__ == "__main__":
    main()
