"""Buckley-Leverett: the simulator against the analytic solution of a one-dimensional waterflood.

Runs a horizontal, incompressible oil/water displacement on four grids, compares the water saturation after 0.3 pore
volumes injected with the analytic profile, and prints the L1 error, its observed order and the water balance.

    python buckley_leverett.py <nvrs_cuda> <work folder>
"""
import json, struct, subprocess, sys
from pathlib import Path
import numpy as np

BIN, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
SWC = SOR = 0.2; UW, UO = 0.5, 2.0                       # quadratic curves, as built into the two-phase kernel
L, W, H, PHI, K, Q = 2000.0, 100.0, 50.0, 0.2, 500.0, 500.0   # ft, ft, ft, -, mD, STB/day
PV = L * W * H * PHI / 5.614583; PVI = 0.3; T = PVI * PV / Q


def flux(s):
    e = np.clip((s - SWC) / (1 - SWC - SOR), 0, 1); w, o = e**2 / UW, (1 - e) ** 2 / UO
    return w / (w + o)


def analytic(x):
    """Cell-average-free water saturation at x (0 to 1 of the length) after PVI pore volumes."""
    s = np.linspace(SWC + 1e-6, 1 - SOR, 200001); f = flux(s); front = int(np.argmax(f / (s - SWC)))
    r, v = s[front:], np.gradient(f, s)[front:]            # rarefaction behind the shock; speed falls as s rises
    pos = v * PVI; return np.where(x <= pos[0], np.interp(x, pos[::-1], r[::-1]), SWC), s[front], pos[0]


def deck(n, folder, aim):
    return f"""TITLE BUCKLEY LEVERETT {n}
NCOMP 2
MODEL BLACKOIL
OUTDIR {folder}
CASENAME BL
NX {n}
NY 1
NZ 1
DX {L / n}
DY {W}
DZ {H}
PERMMIN {K}
PERMMAX {K}
POROMIN {PHI}
POROMAX {PHI}
PVTCONST 1
UW {UW}
UO {UO}
BW 1.0
BO 1.0
RHOW 1.0
RHOO 1.0
CFW 0.0
CFO 0.0
SWI {SWC}
SWR {SOR}
PINIT 4000
SWINIT {SWC}
SOINIT {1 - SWC}
GRAVITY 0
JACOBIAN ANALYTIC
AIM {aim}
LINTOL 1e-6
NEWTONTOL 1e-6
DTREPORT {T / 10}
DTMAX {T / (2 * n)}
TEND {T}
ECLOUT 1
AUTOPLOT 0
WELLS
1 1 1 {Q} 0.25 0.0 9000 all INJ
{n} 1 -1 -1 0.25 0.0 1000 all PRO
/
"""


def last_swat(f):
    b, i, sw = f.read_bytes(), 0, None
    while i < len(b):                                      # big-endian Fortran records: header, then data blocks
        name, cnt, typ = b[i + 4:i + 12].decode().strip(), struct.unpack(">i", b[i + 12:i + 16])[0], b[i + 16:i + 20].decode()
        i += 24; size = {"REAL": 4, "INTE": 4, "LOGI": 4, "DOUB": 8, "CHAR": 8, "MESS": 0}[typ]; raw = b""
        while len(raw) < cnt * size:
            m = struct.unpack(">i", b[i:i + 4])[0]; raw += b[i + 4:i + 4 + m]; i += m + 8
        if name == "SWAT": sw = np.frombuffer(raw, ">f4" if typ == "REAL" else ">f8").astype(float)
    return sw


res = []
for aim in (0, 1):
    for n in (50, 100, 200, 400):
        d = OUT / f"n{n}_aim{aim}"; d.mkdir(parents=True, exist_ok=True); (d / "BL.DATA").write_text(deck(n, d, aim))
        r = subprocess.run(["mpirun", "--allow-run-as-root", "-n", "1", str(BIN), str(d / "BL.DATA")], capture_output=True, text=True)
        (d / "log.txt").write_text(r.stdout + r.stderr)
        f = sorted(d.rglob("*.UNRST"))
        if r.returncode or not f: print(n, aim, "failed", (r.stdout + r.stderr)[-600:]); continue
        sw, x = last_swat(f[0]), (np.arange(n) + 0.5) / n; ref, sf, xf = analytic(x)
        fine = analytic((np.arange(n * 50) + 0.5) / (n * 50))[0].reshape(n, 50).mean(1)      # cell averages
        res.append(dict(cells=n, aim=aim, l1=float(np.abs(sw - fine).mean()), front=float(x[np.where(sw > (SWC + sf) / 2)[0][-1]]),
                        front_exact=float(xf), sat_front=float(sf), balance=float((sw - SWC).mean() * PV * 1.0 / (Q * T) - 1), sw=sw.tolist()))
for aim in (0, 1):
    e = [q for q in res if q["aim"] == aim]
    for a, q in zip([None] + e, e):
        o = "" if a is None else f"{np.log2(a['l1'] / q['l1']):.2f}"
        print(f"AIM {aim}  {q['cells']:4d} cells  L1 {q['l1']:.5f}  order {o:>5}  front {q['front']:.4f} (exact {q['front_exact']:.4f})  water balance {100 * q['balance']:+.4f} %")
(OUT / "bl.json").write_text(json.dumps(res))
