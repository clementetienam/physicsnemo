"""Train the generic autoregressive surrogate on any set of NVRS-CUDA runs.

    python -m generic_ar.train --runs RUN_DIR [RUN_DIR ...] --deck CASE.DATA --out model.pt
    python -m generic_ar.train --runs-glob "../nvrs_cuda_resopt/runs/forward/M*/OUTPUT" --deck ...

Loss per batch (all masked to active cells; no per-batch normalisation):
  L = L_pair                       one step, pairs (k, k+j), j = 1..J  (dt augmentation)
    + w_unroll * L_unroll          K-step rollout from the truth, with state noise
                                   N(0, noise_std^2) injected with probability noise_prob
                                   (the configured robustness the Norne trainer never applied)
    + w_semi   * L_semigroup       || G(u, a+b) - G(G(u, a), b) ||^2
    + w_well   * L_well            well rates from the true state at completions
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .dataset import Scales, load_run, pairs, scaled
from .model import FlowMap, WellHead


def well_features(u, static, wells, qmap_k, s):
    """Per-well feature rows from a state u (3,Z,X,Y) and the step's control map (2,Z,X,Y)."""
    rows = []
    for name, cells in wells:
        z, x, y = (torch.tensor([c[i] for c in cells], device=u.device) for i in range(3))
        p, sw, sg = u[0, z, x, y].mean(), u[1, z, x, y].mean(), u[2, z, x, y].mean()
        lk = static[0, z, x, y].mean()
        prod, inj = qmap_k[0, z, x, y].sum(), qmap_k[1, z, x, y].sum()
        rows.append(torch.stack([p, sw, sg, lk, prod - inj, (inj > prod).float()]))
    return torch.stack(rows) if rows else torch.zeros(0, 6, device=u.device)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="*", default=[])
    ap.add_argument("--runs-glob", default="")
    ap.add_argument("--deck", required=True, help="deck (with INCLUDEs) the runs were made from; used for COMPDAT")
    ap.add_argument("--out", default="generic_ar.pt")
    ap.add_argument("--epochs", type=int, default=300)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--J", type=int, default=3, help="pair augmentation span")
    ap.add_argument("--K", type=int, default=4, help="unroll length")
    ap.add_argument("--noise-std", type=float, default=0.02)
    ap.add_argument("--noise-prob", type=float, default=0.5)
    ap.add_argument("--w-unroll", type=float, default=0.5)
    ap.add_argument("--w-semi", type=float, default=0.2)
    ap.add_argument("--w-well", type=float, default=0.5)
    ap.add_argument("--width", type=int, default=32)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)

    # Multi-GPU: launched by torchrun (WORLD_SIZE > 1), one process per GPU.
    # Training runs are sharded round-robin and gradients are averaged with an
    # NCCL all-reduce after every backward pass; validation, logging and the
    # checkpoint are rank 0's.  One process behaves exactly as before.
    import os
    world = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    dist = None
    if world > 1:
        import torch.distributed as dist
        local = int(os.environ.get("LOCAL_RANK", "0"))
        torch.cuda.set_device(local)
        dist.init_process_group("nccl")
        a.device = f"cuda:{local}"

    dirs = list(a.runs) + sorted(glob.glob(a.runs_glob)) if a.runs_glob else list(a.runs)
    runs = []
    for d in dirs:
        try:
            runs.append(load_run(Path(d), Path(a.deck)))
        except Exception as e:  # a failed simulation should not stop training
            print(f"  skip {d}: {e}")
    if len(runs) < 2:
        raise SystemExit("need at least two runs")
    nval = max(1, int(round(a.val_frac * len(runs))))
    train_runs, val_runs = runs[:-nval], runs[-nval:]
    s = Scales.fit(train_runs)
    dev = torch.device(a.device)
    torch.manual_seed(0)

    def tens(run):
        u, q = scaled(run, s)
        return (torch.tensor(run.static, device=dev), torch.tensor(u, device=dev), torch.tensor(q, device=dev),
                torch.tensor(run.static[-1:], device=dev))

    data = [(r, *tens(r), pairs(r, s, a.J)[2]) for r in train_runs]
    if world > 1:
        # equal shards (padded by wrapping) so every rank takes the same steps
        per = -(-len(data) // world)
        data = [data[(rank + world * i) % len(data)] for i in range(per)]
        np.random.seed(rank)
    vdata = [(r, *tens(r)) for r in val_runs]
    dt_max = max(p[2] for *_, ps in data for p in ps)
    net = FlowMap(train_runs[0].static.shape[0], 2, width=a.width).to(dev)
    head = WellHead().to(dev)
    opt = torch.optim.AdamW(list(net.parameters()) + list(head.parameters()), lr=a.lr, weight_decay=1e-4)
    steps_per_epoch = sum(len(ps) for *_, ps in data)
    sch = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=a.epochs * len(data) + 1)
    rscale = torch.tensor(s.r_scale, device=dev, dtype=torch.float32)
    hist = []
    t0 = time.time()

    def mloss(a_, b_, m):
        return (((a_ - b_) * m) ** 2).sum() / (m.sum() * a_.shape[1] + 1e-9)

    for ep in range(a.epochs):
        tot = {"pair": 0.0, "unroll": 0.0, "semi": 0.0, "well": 0.0}
        for run, st, u, q, m, ps in data:
            stb, mb = st[None], m[None]
            idx = np.random.permutation(len(ps))[: min(len(ps), 16)]
            k0 = torch.tensor([ps[i][0] for i in idx], device=dev)
            k1 = torch.tensor([ps[i][1] for i in idx], device=dev)
            dts = torch.tensor([ps[i][2] for i in idx], device=dev, dtype=torch.float32)
            B = len(idx)
            pred = net.step(stb.expand(B, -1, -1, -1, -1), u[k0], q[k0], dts, mb)
            l_pair = mloss(pred, u[k1], mb)
            # K-step unroll with state-noise injection
            n = u.shape[0] - 1
            ks = np.random.randint(0, max(1, n - a.K + 1))
            v = u[ks:ks + 1]
            if np.random.rand() < a.noise_prob:
                v = v + a.noise_std * torch.randn_like(v) * mb
            l_un = 0.0
            K = min(a.K, n - ks)
            for j in range(K):
                dt = torch.tensor([float(run.t[ks + j + 1] - run.t[ks + j])], device=dev)
                v = net.step(stb, v, q[ks + j:ks + j + 1], dt, mb)
                l_j = mloss(v, u[ks + j + 1:ks + j + 2], mb)
                if torch.isfinite(l_j):
                    l_un = l_un + l_j / K
            # semigroup consistency on random splits of the sampled dts
            frac = torch.rand(B, device=dev) * 0.6 + 0.2
            da, db = dts * frac, dts * (1 - frac)
            st_b = stb.expand(B, -1, -1, -1, -1)
            long_ = net.step(st_b, u[k0], q[k0], dts, mb)
            short = net.step(st_b, net.step(st_b, u[k0], q[k0], da, mb), q[k0], db, mb)
            l_semi = mloss(long_, short, mb)
            # well head on true states
            l_well = torch.tensor(0.0, device=dev)
            if run.wells:
                kk = int(np.random.randint(0, n))
                F = well_features(u[kk + 1], st, run.wells, q[kk], s)
                R = torch.tensor(np.stack([run.rates[w][kk] for w, _ in run.wells]), device=dev, dtype=torch.float32)
                l_well = ((head(F) - R / rscale) ** 2).mean()
            loss = l_pair + a.w_unroll * l_un + a.w_semi * l_semi + a.w_well * l_well
            ok = bool(torch.isfinite(loss))
            opt.zero_grad()
            if ok:
                loss.backward()
            if dist is not None:
                # every rank reduces, finite loss or not, so none can deadlock
                params = list(net.parameters()) + list(head.parameters())
                for p_ in params:
                    if p_.grad is None:
                        p_.grad = torch.zeros_like(p_)
                cnt = torch.tensor([1.0 if ok else 0.0], device=dev)
                dist.all_reduce(cnt)
                for p_ in params:
                    dist.all_reduce(p_.grad)
                    p_.grad /= max(float(cnt), 1.0)
                ok = float(cnt) > 0
            if not ok:
                continue
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sch.step()
            tot["pair"] += float(l_pair); tot["unroll"] += float(l_un); tot["semi"] += float(l_semi); tot["well"] += float(l_well)
        # validation: full rollout from the initial state with the run's own schedule
        if rank != 0:
            continue
        with torch.no_grad():
            verr = []
            for run, st, u, q, m in vdata:
                v = u[:1]
                for k in range(len(run.t) - 1):
                    dt = torch.tensor([float(run.t[k + 1] - run.t[k])], device=dev)
                    v = net.step(st[None], v, q[k:k + 1], dt, m[None])
                verr.append(float(torch.sqrt(mloss(v, u[-1:], m[None]))))
        h = {"epoch": ep, **{k: v / len(data) for k, v in tot.items()}, "val_rollout_rmse": float(np.mean(verr))}
        hist.append(h)
        if ep % max(1, a.epochs // 20) == 0 or ep == a.epochs - 1:
            print(f"  ep {ep:4d}  pair {h['pair']:.3e}  unroll {h['unroll']:.3e}  semi {h['semi']:.3e}  "
                  f"well {h['well']:.3e}  val rollout RMSE {h['val_rollout_rmse']:.4f}  ({time.time() - t0:.0f}s)", flush=True)

    if rank != 0:
        if dist is not None:
            dist.destroy_process_group()
        return
    torch.save({"net": net.state_dict(), "head": head.state_dict(), "scales": s.to_dict(), "dt_max": dt_max,
                "n_static": train_runs[0].static.shape[0], "width": a.width,
                "grid": [train_runs[0].grid.nx, train_runs[0].grid.ny, train_runs[0].grid.nz],
                "history": hist}, a.out)
    Path(a.out).with_suffix(".json").write_text(json.dumps(hist, indent=1))
    print(f"  saved {a.out}; dt_max trained = {dt_max:.3g} days (longer steps are substepped)"
          + (f"; {world} GPUs" if world > 1 else ""))
    if dist is not None:
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
