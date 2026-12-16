"""(2026-12-16, user: "the worse champion is being picked") For HM results written before competition.py saved the
overall winner: where the ensemble mean beat the best member in NVRS-CUDA, CHAMPION_RESERVOIR_MODEL becomes the
MEAN (with its surrogate states) and HM_MODELS.joblib's CHAMPION entry follows; the best-member champion is kept
as stale_CHAMPION_BEST_MEMBER.  python fix_champion_mean.py HM_RESULTS_AI HM_RESULTS_INSIDE HM_RESULTS"""
import json, shutil, sys
from pathlib import Path
import joblib
S = Path(__file__).resolve().parents[2] / "surrogate" / "RESULTS"
for name in sys.argv[1:]:
    d = S / name
    cj = d / "COMPETITION" / "competition.json"
    if not cj.exists():
        print(f"  {name:20s} no competition.json"); continue
    c = json.loads(cj.read_text())
    nb, nm = c["champion"].get("nvrs"), c["champion_mean"].get("nvrs")
    pick = c.get("overall_champion", {}).get("pick") or ("MEAN" if (nb is not None and nm is not None and nm < nb) else "BEST")
    if pick != "MEAN":
        print(f"  {name:20s} best member stays the champion (NVRS-CUDA {nb} vs mean {nm})"); continue
    cd, md = d / "CHAMPION_RESERVOIR_MODEL", d / "MEAN_RESERVOIR_MODEL"
    st = d / "stale_CHAMPION_BEST_MEMBER"
    if not st.exists():
        shutil.copytree(cd, st)
    shutil.copy2(md / "MEAN_RESERVOIR_MODEL.pkl.gz", cd / "CHAMPION_RESERVOIR_MODEL.pkl.gz")
    J = joblib.load(d / "HM_MODELS.joblib")
    J["CHAMPION"] = J["MEAN"]
    for k, v in J["meta"].items():
        if isinstance(v, dict) and "MEAN" in v and "CHAMPION" in v:
            v["CHAMPION"] = v["MEAN"]
    J["meta"]["champion"] = "MEAN (lower NVRS-CUDA data RMSE than the best member)"
    joblib.dump(J, d / "HM_MODELS.joblib")
    c["champion_saved"] = "MEAN"
    cj.write_text(json.dumps(c, indent=1))
    print(f"  {name:20s} champion -> ensemble mean (NVRS-CUDA {nm:.4f} vs best member {nb:.4f})")
