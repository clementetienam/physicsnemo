"""Compare the two history matches (AI well-model combo vs analytical combo): wall time, time to solution
(start to the saved champion), surrogate forward speed, aREKI time, NVRS-CUDA check time, and the NVRS-CUDA
data RMSE of each.  Reads hm_{ai,analytic}.log, HM_DUAL/timing.tsv and HM_RESULTS_<TAG>; writes
surrogate/RESULTS/HM_DUAL/dual_hm.json and prints one table."""
import json, re
from pathlib import Path
import numpy as np

H = Path(__file__).resolve().parent
RES = H.parents[1] / "surrogate" / "RESULTS"
ANSI = re.compile(r"\x1b\[[0-9;]*m")


def nums(pat, txt):
    return [float(x) for x in re.findall(pat, txt)]


T = {}
tsv = RES / "HM_DUAL" / "timing.tsv"
if tsv.exists():
    for ln in tsv.read_text().split("\n"):
        if ln.strip():
            tag, rc, t0, t1 = ln.split("\t")
            T[tag] = (int(rc), int(t0), int(t1))
out = {}
# for tag in ("ai", "analytic"):
for tag in ("ai", "analytic", "inside"):
    log = H / f"hm_{tag}.log"
    if not log.exists():
        continue
    txt = ANSI.sub("", log.read_text(errors="ignore"))
    rc, t0, t1 = T.get(tag, (None, None, None))
    d = RES / f"HM_RESULTS_{tag.upper()}"
    champ = d / "CHAMPION_RESERVOIR_MODEL"
    t_sol = None
    if champ.exists() and t0:
        mt = [p.stat().st_mtime for p in champ.rglob("*") if p.is_file()]
        t_sol = (min(mt) - t0) if mt else None
    fw = nums(r"surrogate forward: \d+ members in \d+ chunks, ([\d.]+) s", txt)
    it = nums(r"iteration time: ([\d.]+) s", txt)
    nv = re.findall(r"NVRS-CUDA run \d+/\d+ \[([^\]]+)\]: data RMSE ([\d.]+) \((\d+) s\)", txt)
    ar = nums(r"aREKI total: \d+ iterations, ([\d.]+) s", txt)
    lb = re.findall(r"L-BFGS \(torch\): -log posterior ([\d.]+) -> ([\d.]+) in (\d+) evaluations", txt)
    comp = {}
    cj = d / "COMPETITION" / "competition.json"
    if cj.exists():
        try:
            comp = json.loads(cj.read_text())
        except Exception:
            comp = {}
    if not nv and comp:  # 2026-12-15: hm_<tag>.log is empty (output goes to norne110.log); the checks are in competition.json
        nv = [(k_, (comp.get(k_) or {}).get("nvrs"), 0) for k_ in ("champion", "champion_mean") if (comp.get(k_) or {}).get("nvrs") is not None]
    out[tag] = {
        "exit": rc, "wall_s": (t1 - t0) if t0 else None, "time_to_solution_s": t_sol,
        "surrogate_forward_s_mean": float(np.mean(fw)) if fw else None, "n_forwards": len(fw),
        "per_member_forward_ms": float(np.mean(fw)) / 200 * 1000 if fw else None,
        "iteration_s_mean": float(np.mean(it)) if it else None, "aREKI_total_s": ar[0] if ar else None,
        "nvrs_checks": [{"entrant": a, "rmse": float(b), "s": int(c)} for a, b, c in nv],
        "nvrs_check_total_s": sum(int(c) for _, _, c in nv),
        "best_nvrs_rmse": min((float(b) for _, b, _ in nv), default=None),
        "lbfgs": [{"from": float(a), "to": float(b), "evals": int(c)} for a, b, c in lb],
        "well_choice": json.loads((H / "well_models_110" / f"well_model_choice_oot_{tag}.json").read_text())["per_quantity"],
        "competition_keys": list(comp)[:12],
    }
(RES / "HM_DUAL").mkdir(parents=True, exist_ok=True)
(RES / "HM_DUAL" / "dual_hm.json").write_text(json.dumps(out, indent=1))
f = lambda v, fmt="{:.0f}": "-" if v is None else fmt.format(v)
line = "-" * 84
print(line); print("  Three history matches: AI combo and analytical combo (inside + past), and the inside-only hybrid"); print(line)
rows = [("exit code", "exit", "{}"), ("wall clock, s", "wall_s", "{:.0f}"), ("time to solution (champion saved), s", "time_to_solution_s", "{:.0f}"),
        ("surrogate forward, 200 members, s", "surrogate_forward_s_mean", "{:.1f}"), ("per member forward, ms", "per_member_forward_ms", "{:.0f}"),
        ("aREKI iteration, s", "iteration_s_mean", "{:.0f}"), ("aREKI total, s", "aREKI_total_s", "{:.0f}"),
        ("NVRS-CUDA checks, s", "nvrs_check_total_s", "{:.0f}"), ("best NVRS-CUDA data RMSE", "best_nvrs_rmse", "{:.4f}")]
print(f"  {'':40s} {'AI combo':>18s} {'analytical combo':>18s} {'inside-only':>18s}")
for lab, k, fmt in rows:
    print(f"  {lab:40s} {f(out.get('ai', {}).get(k), fmt):>18s} {f(out.get('analytic', {}).get(k), fmt):>18s} "
          f"{f(out.get('inside', {}).get(k), fmt):>18s}")
for tag in out:
    print(f"  {tag:9s} well models: " + ", ".join(f"{q} {m}" for q, m in out[tag]["well_choice"].items()))
print(line)
