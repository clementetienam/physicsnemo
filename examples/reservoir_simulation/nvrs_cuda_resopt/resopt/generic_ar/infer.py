"""Roll the generic surrogate over any schedule, including beyond the training horizon.

    python -m generic_ar.infer --model generic_ar.pt --run RUN_DIR --deck CASE.DATA \
        [--times 0 30 60 ... 7300] [--out rollout.npz]

Initial state, rock and controls come from RUN_DIR (an NVRS OUTDIR).  ``--times``
may extend past the run's last time: the last control map is held, and steps
longer than the trained dt_max are substepped (Phi(a+b) = Phi(b) o Phi(a)).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from .dataset import Scales, load_run, scaled
from .model import FlowMap, WellHead, substeps
from .train import well_features


def load(model_path, device):
    ck = torch.load(model_path, map_location=device, weights_only=False)
    net = FlowMap(ck["n_static"], 2, width=ck["width"]).to(device)
    net.load_state_dict(ck["net"])
    head = WellHead().to(device)
    head.load_state_dict(ck["head"])
    return net.eval(), head.eval(), Scales.from_dict(ck["scales"]), float(ck["dt_max"])


@torch.no_grad()
def rollout(net, head, s, dt_max, run, times, device):
    u, q = scaled(run, s)
    st = torch.tensor(run.static, device=device)[None]
    m = st[:, -1:]
    v = torch.tensor(u[:1], device=device)
    qt = torch.tensor(q, device=device)
    states, rates = [v[0].cpu().numpy()], []
    for k in range(len(times) - 1):
        kq = int(np.clip(np.searchsorted(run.t, times[k], side="right") - 1, 0, len(qt) - 1))
        for h in substeps(float(times[k + 1] - times[k]), dt_max):
            v = net.step(st, v, qt[kq:kq + 1], torch.tensor([h], device=device), m)
        states.append(v[0].cpu().numpy())
        if run.wells:
            F = well_features(v[0], st[0], run.wells, qt[kq], s)
            rates.append(head(F).cpu().numpy() * s.r_scale)
    S = np.array(states)
    S[:, 0] = S[:, 0] * s.p_scale + s.p_ref  # back to pressure units
    return S, (np.array(rates) if rates else None)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--run", required=True)
    ap.add_argument("--deck", required=True)
    ap.add_argument("--times", nargs="*", type=float)
    ap.add_argument("--out", default="rollout.npz")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    a = ap.parse_args(argv)
    dev = torch.device(a.device)
    net, head, s, dt_max = load(a.model, dev)
    run = load_run(Path(a.run), Path(a.deck))
    times = np.array(a.times) if a.times else run.t
    S, R = rollout(net, head, s, dt_max, run, times, dev)
    np.savez_compressed(a.out, t=times, state=S, rates=R if R is not None else np.zeros(0),
                        wells=np.array([w for w, _ in run.wells]))
    m = min(len(times), len(run.t))
    if m > 1 and np.allclose(times[:m], run.t[:m]):
        act = run.static[-1] > 0
        e = np.sqrt(np.mean((S[1:m, 0][:, act] - run.state[1:m, 0][:, act]) ** 2))
        print(f"  pressure RMSE vs the run over its own {m - 1} steps: {e:.3f}")
    print(f"  wrote {a.out}: {len(times) - 1} steps to t = {times[-1]:.0f} d (dt_max trained {dt_max:.3g} d)")


if __name__ == "__main__":
    main()
