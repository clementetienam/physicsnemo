"""ablation.html from summary.txt (2026-12-15): mean of the trials per arm, bars with values at the tips."""
import re, statistics as st, html, base64, os
D = {}
SRC = ['summary.txt'] + [f for f in ['summary_fp64b.txt'] if os.path.exists(f)]  # 2026-12-15: FP64 without dt
for l in (l for f in SRC for l in open(f, encoding='utf-8')):
    if 'trial' not in l:
        continue
    m = re.search(r'simulator\s+([\d.]+) s\s+wall\s+([\d.]+) s\s+Newton/substep ([\d.]+)\s+substeps (\d+)\s+chops (\d+)', l)
    D.setdefault(l.split()[0], []).append(tuple(float(x) for x in m.groups()))
what = {'fp64': 'all FP64, linear tolerance cap 1e-4', 'mixed': 'mixed precision (FP32 AMG inside FP64 GMRES)',
        'tc': 'mixed + tensor-core Jacobian (FP32, no CUTLASS)', 'ew': 'mixed + Eisenstat-Walker cap 1e-2',
        'prior': 'ew + online Newton prior', 'dt': 'ew + online time-step control', 'all': 'ew + prior + dt',
        'all_tc': 'all + tensor-core Jacobian', 'fp64_dt': 'FP64 + EW cap 1e-2 + online time step',
        'fp64_all': 'FP64 + EW cap 1e-2 + prior + dt', 'fp64_ew': 'FP64 + EW cap 1e-2', 'fp64_prior': 'FP64 + EW cap 1e-2 + online prior'}
for _a in ('tc', 'all_tc'):  # 2026-12-15 (user): tensor-core results removed
    what.pop(_a)
order = [a for a in what if a in D]
base = st.mean(r[0] for r in D['fp64'])
M = {a: (st.mean(r[0] for r in D[a]), min(r[0] for r in D[a]), max(r[0] for r in D[a]), D[a][0][2], int(D[a][0][3]), int(D[a][0][4]), len(D[a])) for a in order}
best = min(M, key=lambda a: M[a][0])
W, bh, gap, L = 700, 24, 8, 90
mx = max(v[0] for v in M.values()) * 1.2
svg = [f'<svg viewBox="0 0 {W} {len(order) * (bh + gap) + 10}" width="{W}" xmlns="http://www.w3.org/2000/svg" font-family="sans-serif" font-size="13">']
for i, a in enumerate(order):
    y = i * (bh + gap) + 5; w = (W - L - 120) * M[a][0] / mx; c = '#2a9d3a' if a == best else '#1f5fbf'
    svg += [f'<text x="{L - 8}" y="{y + bh * 0.7}" text-anchor="end">{a}</text>',
            f'<rect x="{L}" y="{y}" width="{w:.1f}" height="{bh}" rx="3" fill="{c}"><title>{a}: {M[a][0]:.1f} s</title></rect>',
            f'<text x="{L + w + 6:.1f}" y="{y + bh * 0.7}">{M[a][0]:.1f} s ({base / M[a][0]:.2f}x)</text>']
svg.append('</svg>')
tr = ''.join(f'<tr><td><b>{a}</b></td><td>{html.escape(what[a])}</td><td>{v[0]:.1f}</td><td>{v[1]:.1f} to {v[2]:.1f}</td><td><b>{base / v[0]:.2f}x</b></td><td>{v[3]:.2f}</td><td>{v[4]}</td><td>{v[5]}</td><td>{v[6]}</td></tr>' for a, v in M.items())
page = f'''<!DOCTYPE html><html><head><meta charset="utf-8"><title>NVRS-CUDA ablation on the Ada</title>
<style>body{{font-family:sans-serif;max-width:1000px;margin:24px auto;color:#222}}table{{border-collapse:collapse;font-size:14px}}td,th{{border:1px solid #bbb;padding:4px 8px;text-align:right}}td:nth-child(2),td:first-child{{text-align:left}}th{{background:#eef}}</style></head><body>
<h2>NVRS-CUDA ablation: Norne, RTX 6000 Ada</h2>
<p>Two trials per arm (the second in reverse order), nothing else on the GPU. Simulator time is the solver's own clock, mean of the trials; speed-up against all-FP64. Fastest arm in green.</p>
{''.join(svg)}
<table><tr><th>arm</th><th>what it switches on</th><th>simulator (s)</th><th>range</th><th>speed-up</th><th>Newton / substep</th><th>substeps</th><th>chops</th><th>trials</th></tr>{tr}</table>
<h3>Reading it</h3><ul>
<li><b>Online time-step control pays most</b>: FP64 + EW + dt 39.9 s (1.60x) and mixed + EW + dt 42.9 s (1.49x).</li>
<li><b>The Eisenstat-Walker cap on its own</b> halves the AMG V-cycle time (18.4 to 9.5 s in FP64) but the looser solves cost Newton convergence: 3.8 Newton per substep, 597 substeps and 26 chops against 510 and 1, so the run only falls from 63.9 to 57.3 s (FP64) and stays at 57.0 s (mixed).</li>
<li><b>The online prior</b> repairs that: FP64 + EW + prior 44.8 s with 3 chops, mixed + EW + prior 48.4 s. On top of dt it hurts in both precisions (49.5 against 39.9 s, 46.7 against 42.9 s).</li>
<li><b>Mixed precision</b> saves 6.9 s at a fixed tolerance (63.9 to 57.0 s), but once the tolerance follows Newton the FP64 arms are as fast or faster: 57.3 against 57.0, 44.8 against 48.4, 39.9 against 42.9 s.</li>
<li><b>Stage 2</b> of the CPR preconditioner is block-Jacobi on each cell's 3x3 block (pressure, S<sub>w</sub>, S<sub>g</sub> or R<sub>s</sub>), applied after the AMG pressure V-cycle (stage 1).</li>
</ul>
<h3>Where the time goes</h3>
<p>From each run's own timers, mean of the two trials. The solver times the AMG V-cycles, the AMG setup, the second CPR stage, the operator with its halo, the CGS2 orthogonalisation, the well-control refresh and the output; the rest (residual and Jacobian assembly, properties, line search, the well model) is shown as one remainder.</p>
{{IMG}}
</body></html>'''
IMG = ''.join(f'<p><img style="max-width:100%" src="data:image/png;base64,{base64.b64encode(open(n + ".png", "rb").read()).decode()}"></p>' for n in ['abl_phase_stack', 'abl_phase_pies', 'abl_step_hist', 'abl_cum_wall'] if os.path.exists(n + '.png'))
page = page.replace('{IMG}', IMG)
open('ablation.html', 'w', encoding='utf-8', newline='\n').write(page)
print({a: round(M[a][0], 1) for a in order}, 'best', best)
