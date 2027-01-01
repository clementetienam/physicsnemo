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
"""Start of the label-free training (run.py starts it): one process per GPU, each with its share of the rocks of a batch.

The gradients are summed over the GPUs before every update, so N GPUs take the same batch as one.  The balances and the
pressure solve are the ones of equation_loss.py with their small GPU operations compiled together; the numbers are the same.
EQ_FAST=0 runs the plain version."""
import os
import sys

RANK, WORLD = int(os.environ.get("RANK", 0)), int(os.environ.get("WORLD_SIZE", 1))
import torch  # noqa: E402

if WORLD > 1:
    import torch.distributed as td
    if "microsoft" in os.uname().release.lower():        # Linux inside Windows: NCCL hangs or fails without these
        for v, n in (("CUMEM_ENABLE", 0), ("P2P_DISABLE", 1), ("SHM_DISABLE", 1)):
            os.environ.setdefault("NCCL_" + v, str(n))
    from physicsnemo.distributed import DistributedManager
    DistributedManager.initialize()                      # as train.py: ranks and cards from torchrun, NCCL between them
    torch.cuda.set_device(DistributedManager().device)
    seen = torch.ones(1, device="cuda")
    td.all_reduce(seen)                                  # the cards answer each other before anything long starts
if "NORNE_GRAD_CKPT" not in os.environ:      # keep the activations where they fit (12 GB for a Norne rock), else compute them twice
    each = -(-int(os.environ.get("BS", 4)) // WORLD)
    os.environ["NORNE_GRAD_CKPT"] = str(int(torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory / 2**30 < 13 * each + 8))
import equation_loss as E  # noqa: E402
import train_equations as Q  # noqa: E402
from balance import W, accum, dev  # noqa: E402


def _ten(a, b, g, D, J, mp, Ci, x, r, p, rz):
    """ten steps of conjugate gradients, the last without its new direction"""
    nr, N = Ci.shape[:2]
    for k in range(10):
        f = g * (p[a] - p[b])
        q = (D * p).index_add(0, a, f).index_add(0, b, -f)
        al = rz / (p * q).sum()
        x = x + al * p
        r = r - al * q
        c = torch.zeros(nr * N, dtype=r.dtype, device=r.device).index_add(0, mp, r).reshape(nr, N, 1)
        z = r / J + (Ci @ c).reshape(-1)[mp]
        n = (r * z).sum()
        last = p
        p = z + n / rz * p
        rz = n
    return x, r, p, rz, last


class Grid(E.Grid):
    """the same matrix, tolerance and preconditioner; the coarse matrix is inverted once instead of solved with in every iteration"""

    def __init__(s, *a):
        super().__init__(*a)
        nr, N = s.C.sh
        s.Ci = torch.cholesky_inverse(s.C.L)
        s.mp = (s.C.q * N + s.C.l)[s.m]

    @torch.no_grad()
    def solve(s, b):
        nr, N = s.C.sh
        c = torch.zeros(nr * N, dtype=b.dtype, device=b.device).index_add(0, s.mp, b).reshape(nr, N, 1)
        z = b / s.J + (s.Ci @ c).reshape(-1)[s.mp]
        x, r, p, rz = torch.zeros_like(b), b, z, (b * z).sum()
        r0 = float(rz)
        for it in range(0, E.CGM, 10):
            x, r, p, rz, _ = ten(s.a, s.b, s.g, s.D, s.J, s.mp, s.Ci, x, r, p, rz)
            if float(rz) <= E.CGT ** 2 * r0:
                break
        s.it = it + 10
        return x


def install():
    """compiled balances in the loss; what is only read (the input of the networks, the conservation step) without the loss terms"""
    global ten
    ten = torch.compile(_ten)
    import fast_balance as fb
    import fast_loss as fl

    def bal(R, p, sw, sg, rs, h, A0, dt, k, ut=None):
        G = fb.geo(R)
        q, A, d, u, dph, pr = fb.core(G, p, sw, sg, rs, *h)
        c, wl, wi, Q_, wr = R.w[k]
        W.c[0] = (c, wl, wi, Q_)
        s, o = (fb.sinks_ if len(Q_) > 1 else E._sinks)(0, G, Q.F, p, q, pr[:, wr])
        E._st["s"] = s
        return [(A[i] - A0[i]) / dt + d[i] + s[i] for i in range(3)], q, (*o, u, dph)

    full = E.equation_loss

    def read_only(f, need):
        def g(*a, **k):
            Q.equation_loss = lambda R, x0, y, n, part="ps": (fb.lean2(R, x0, y, n, need), None)
            try:
                return f(*a, **k)
            finally:
                Q.equation_loss = full
        return g

    fl.lean = fb.lean2
    Q.leftover_now = read_only(Q.leftover_now, "all")
    Q.conserve = read_only(Q.conserve, "last")
    E.bal, E.Grid = bal, Grid


def total(v):
    """sum over the GPUs"""
    if WORLD > 1:
        td.all_reduce(v)
    return v


def over_batch(v, rocks):
    """a mean over the rocks of this GPU -> over the whole batch: the scale of a correction must not depend on how the rocks are shared"""
    b = torch.cat([v.reshape(-1) * rocks, v.new_tensor([float(rocks)])])
    td.all_reduce(b)
    return (b[:-1] / b[-1]).reshape(v.shape)


def share_gradients(nets, weight):
    """the gradient of the whole batch: every GPU's own, weighted by its share of the rocks"""
    if WORLD == 1:
        return
    for q in nets:
        g = [p.grad for p in q.parameters() if p.grad is not None]
        g = [torch.view_as_real(v) if v.is_complex() else v for v in g]
        flat = torch.cat([v.reshape(-1) for v in g]).mul_(weight)
        td.all_reduce(flat)
        torch._foreach_copy_(g, [f.view_as(v) for f, v in zip(flat.split([v.numel() for v in g]), g)])


if __name__ == "__main__":
    if os.environ.get("EQ_FAST", "1") != "0":
        install()
    Q.GPUS = f"1, {torch.cuda.get_device_name()}"
    if WORLD > 1:
        Q.over_batch = over_batch
        kinds = [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())][:WORLD]
        Q.GPUS = f"{int(seen)} ({' + '.join(f'{kinds.count(k)} x {k}' for k in dict.fromkeys(kinds))}), gradients summed with NCCL {'.'.join(map(str, torch.cuda.nccl.version()))}"
    if RANK:
        sys.stdout = open(os.devnull, "w")
    Q.main(RANK, WORLD, share_gradients, total)
    if WORLD > 1:
        DistributedManager.cleanup()
