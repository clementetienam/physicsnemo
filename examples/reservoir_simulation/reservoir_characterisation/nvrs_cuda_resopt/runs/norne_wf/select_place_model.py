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
# fold = {lab: fd for lab, fd in C.RUNS if fd is not None}
# (2026-12-17) RUNS lives inside adjoint_hm_compare.main(): the folders from its newest() here
_SP = {"prior + DCT adjoint": ("prior", "dct"), "aREKI mean + DCT adjoint": ("mean", "dct"),
       "prior + PCA adjoint": ("prior", "pca"), "aREKI mean + PCA adjoint": ("mean", "pca"),
       "aREKI mean + DCT LM": ("mean", "dctlm")}
fold = {lab: fd for lab, fd in ((lab, C.newest(*sp)) for lab, sp in _SP.items()) if fd is not None}
# cand = {}
# for m, d in met.items():
#     r2 = d.get("pooled_assim", [None])[0]
#     ...
# w = max(cand, key=cand.get)
# (12-16, user) the candidates are the prior-DCT adjoint, the aREKI-mean-DCT adjoint and the aREKI mean of the
# inside HM; each one's WOPR, WWPR and WGPR in NVRS-CUDA over the history steps against the true data; the
# lowest error, mean of 1 - R2 over the three rates (normalised MSE), goes to placement
# CAND = ("prior + DCT adjoint", "aREKI mean + DCT adjoint", "aREKI mean")
# CAND = ("prior + DCT adjoint", "aREKI mean + DCT adjoint", "prior + PCA adjoint", "aREKI mean + PCA adjoint", "aREKI mean")  # + PCA (user 23:10)
CAND = ("prior + DCT adjoint", "aREKI mean + DCT adjoint", "prior + PCA adjoint", "aREKI mean + PCA adjoint",
        "aREKI mean + DCT LM", "aREKI mean")  # + LM (user 23:40)
cand, parts = {}, {}
for m in CAND:
    d = met.get(m)
    if d is None:
        continue
    if m in fold and (fold[m] / "adjoint_hm_best.npz").stat().st_mtime < t0:
        continue  # an adjoint match from the old aREKI models
    parts[m] = [1.0 - d[f"{q}_assim"][0] for q in ("WOPR", "WWPR", "WGPR")]
    cand[m] = sum(parts[m]) / 3.0
w = min(cand, key=cand.get)
print("  " + "-" * 86, file=sys.stderr)
print(f"  | {'placement candidate':28s} | {'WOPR 1-R2':>10s} | {'WWPR 1-R2':>10s} | {'WGPR 1-R2':>10s} | {'mean':>8s} | {'':6s} |", file=sys.stderr)
print("  " + "-" * 86, file=sys.stderr)
for m in sorted(cand, key=cand.get):
    a, b, c = parts[m]
    print(f"  | {m:28s} | {a:10.4f} | {b:10.4f} | {c:10.4f} | {cand[m]:8.4f} | {'<--' if m == w else '':6s} |", file=sys.stderr)
print("  " + "-" * 86 + "  (NVRS-CUDA, history steps 1-200)", file=sys.stderr)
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
