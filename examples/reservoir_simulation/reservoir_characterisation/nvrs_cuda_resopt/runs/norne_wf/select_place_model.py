"""Pick the model for well placement (2026-12-16, user): the highest pooled R2 against the true data over the
history steps in NVRS-CUDA, among the aREKI champion, the aREKI mean and the adjoint matches made after the aREKI
rerun (1 mD floor).  Reads the newest adjoint compare.json; prints NPZ=<path> for an adjoint model, or WHICH=<name>."""
import json, sys
from pathlib import Path
H = Path(__file__).resolve().parent
sys.path.insert(0, str(H))
import adjoint_hm_compare as C
t0 = float(sys.argv[1]) if len(sys.argv) > 1 else 0.0  # epoch of the aREKI rerun start
cj = sorted((H / "adjoint_hm").glob("2*/compare.json"), key=lambda p: p.stat().st_mtime)[-1]
met = json.load(open(cj))
fold = {lab: fd for lab, fd in C.RUNS if fd is not None}
cand = {}
for m, d in met.items():
    r2 = d.get("pooled_assim", [None])[0]
    if r2 is None or m == "prior mean":
        continue
    if m in fold and (fold[m] / "adjoint_hm_best.npz").stat().st_mtime < t0:
        continue  # an adjoint match from the old aREKI models
    cand[m] = r2
w = max(cand, key=cand.get)
print("  placement model candidates (pooled R2, history, NVRS-CUDA):", file=sys.stderr)
for m in sorted(cand, key=cand.get, reverse=True):
    print(f"    {m:28s} {cand[m]:.4f}{'   <-- placement' if m == w else ''}", file=sys.stderr)
# an adjoint model wins: placement/adjoint_model.txt names it (hm_to_deck.py reads it); otherwise the file is
# removed and placement keeps its own rule (AUTO: the matched model with the best R2 in HM_MODELS.joblib)
cf = H / "placement" / "adjoint_model.txt"
cf.parent.mkdir(exist_ok=True)
# if w in fold:
#     cf.write_text(str(fold[w] / "adjoint_hm_best.npz").replace("\\", "/"), newline="\n")
# elif cf.exists():
#     cf.unlink()
# (12-16) always the winner itself, the aREKI ones too (AUTO would take the HM's own best-R2 model on the surrogate)
if w in fold:
    npz = fold[w] / "adjoint_hm_best.npz"
else:
    import numpy as np
    import hm_to_deck
    k, p, f, _ = hm_to_deck.load_model("MEAN" if w == "aREKI mean" else "BEST", None)
    k, p, f = (np.asarray(v, float).reshape(-1, order="F") for v in (k, p, f))
    if k.max() <= 1.0 + 1e-6:
        import scipy.io as sio
        k = k * float(np.ravel(sio.loadmat(hm_to_deck.SUR / "data" / "conversions.mat")["maxK"])[0])
    npz = H / "placement" / "areki_model.npz"
    np.savez_compressed(npz, PERM=k, PORO=p, FAULT=f)
cf.write_text(str(npz).replace("\\", "/"), newline="\n")
print(w)
