"""Is the answer the same? Every ablation arm's well rates and BHP against plain FP64 trial 1 (2026-12-15)."""
import csv, glob, numpy as np
def load(f):
    r = list(csv.reader(open(f))); h = r[0]; a = np.array([[float(x or 0) for x in row] for row in r[1:]])
    return h, a
h0, A0 = load('fp64-1.rates.csv'); t = A0[:, 0]
cols = {q: [i for i, c in enumerate(h0) if f'-{q}(' in c] for q in ('WOPR', 'WWPR', 'WGPR', 'WBHP')}
def cum(a, i): return np.trapezoid(a[:, i].sum(1), t)
rows = []
print(f"{'arm':12s} {'trial':5s} " + ' '.join(f'{q+" R2":>9s}' for q in cols) + '   FOPT diff  FWPT diff  FGPT diff  max|dBHP| psi')
for f in sorted(glob.glob('*-[12].rates.csv')):
    arm, tr = f[:-10].rsplit('-', 1)
    if arm in ('tc', 'all_tc'):
        continue
    h, A = load(f); assert h == h0 and len(A) == len(A0), f
    r2 = []
    for q, ii in cols.items():
        y0, y = A0[:, ii].ravel(), A[:, ii].ravel()
        r2.append(1 - ((y - y0) ** 2).sum() / ((y0 - y0.mean()) ** 2).sum())
    d = [100 * (cum(A, cols[q]) / cum(A0, cols[q]) - 1) for q in ('WOPR', 'WWPR', 'WGPR')]
    bhp = np.abs(A[:, cols['WBHP']] - A0[:, cols['WBHP']]).max()
    print(f"{arm:12s} {tr:5s} " + ' '.join(f'{x:9.5f}' for x in r2) + ''.join(f'{x:+10.3f}%' for x in d) + f'  {bhp:10.2f}')
    rows.append([arm, tr] + r2 + d + [bhp])
with open('accuracy_vs_fp64.csv', 'w') as g:
    g.write('arm,trial,R2_WOPR,R2_WWPR,R2_WGPR,R2_WBHP,dFOPT_pct,dFWPT_pct,dFGPT_pct,max_abs_dBHP_psi\n')
    for r in rows: g.write(','.join(str(x) for x in r) + '\n')
