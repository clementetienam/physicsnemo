# Review of the physics-informed (PINO) terms in the Norne example

Scope: `norne/src/forward/binaries_extract.py::Black_oil`,
`norne/src/forward/gradients_extract.py` (`Black_oil_peacemann`, `pdeinp`,
finite-difference operators), `norne/src/forward/simulator.py` (PVT and
relative-permeability closures), `norne/src/data_extract/opm_extract_rates.py::normalize_tensors_adjusted`,
and the formulation in `norne/README.md` section 1.

Findings are ordered by impact. Line numbers are against branch
`feature/norne-examples` as cloned on 2026-12-01. "Fixed in" refers to the
corrected implementation in `NVRS_CUDA_RESOPT/resopt/physics/blackoil_residual.py`.

## Changes applied to `norne/` (2026-12-01)

The physics loss is now corrected in the Norne example itself; the same code is
mirrored in `resopt/physics/grid_residual.py` with `tests/test_grid_residual.py`.

| Where | Change |
|---|---|
| `src/forward/tpfa_residual.py` (new) | Conservative TPFA residual on the (nz, nx, ny) grid: half-cell transmissibilities with the metric Darcy constant, MULTFLT on faces, per-layer PERMZ factors, MULTZ and NTG from the deck, per-cell DX/DY/DZ from `FULLNORNE2.EGRID`, gravity, upstream mobility, differenced accumulation, signed injection. PVT read from `PVT-WET-GAS.INC` (METRIC). Fixed scaling (fraction of pore volume per step). Replaces P1-P8, P10-P14. |
| `src/forward/binaries_extract.py` | `Black_oil_seq` and `Black_oil` delegate to it (signatures unchanged). In an unrolled chunk, step n now uses predicted state n-1, not the chunk's initial state for every step. `Black_oil` used the cumulative time as dt; it now uses its first difference. |
| `src/forward/gradients_extract.py` | `Black_oil_peacemann`: r_w 200 m -> 0.1 m, Peaceman r0 = 0.14 sqrt(DX^2 + DY^2), metric Darcy constant, deck PVT, per-step pressure (was one mean over all steps), signed rate (was `abs`), Stone II on the tables, fixed scale (was batch min-max). |
| `src/forward/utils/sequential/seq_misc_operation_1.py` | Producer completions (data hold only a -1 flag) are recorded as `neededM["prod_mask"]` before the clip, and masked in the residual rather than seen as q = 0. Constant-placeholder `Pini` falls back to the first report with a warning. |
| `compare/sequential/misc_gather.py`, `data_extract/opm_extract_rates.py`, `utils/opm_utils.py` | `get_dyna2` gave gas injectors the water schedule (`Q` for `Qg`). `misc_forward.py` already had it right. **The stored `data_*.pkl.gz` were built with this bug (max Qg == max Qw == 1125.92); re-extract.** |
| `compare/sequential/misc_gather_utils.py`, `extract_data.py` | The restart's report 0 (equilibrated initial state) is kept and used as Pini/Sini, instead of `PROPS.P1 = 3000` (psi placeholder; Norne is ~255 bar). |
| `conf/DECK_CONFIG.yaml`, `train.py` | `PVT_INCLUDE`, `DX`, `DY`, `DZ`, `KVKH` keys; `configure_from_cfg(cfg)` at start-up. |
| `utils/ensemble_utils.py`, `compare/sequential/misc_operations.py`, `inverse/inversion_operation_uq.py` | `pyDOE` 1.8 renamed its module `pydoe`; `from pyDOE import lhs` failed on every fresh Linux install. Both names are now tried. |

Cells ACTNUM keeps but OPM removed (MINPV, pinch-outs: 7.5 % of active cells, p = 0
in the data) are dropped from both the equations and the transmissibilities.

**Check on the stored Norne data** (4 members x 9 report intervals, true states;
median |residual| in pore volumes per step over active, non-well cells):

| states | pressure eq. | water eq. | free-gas eq. |
|---|---|---|---|
| simulator (true) | 3.1 | 5.0e-4 | 1.2e-2 |
| p + N(0, 2 bar) | x5.6 | x1.1 | x3.0 |
| p + N(0, 10 bar) | x23 | x1.8 | x22 |
| p + smooth 10 bar | x7.4 | x1.8 | x6.8 |
| Sw + N(0, 0.02) | x1.0 | x22 | x1.0 |

The residual is smallest at the simulator's states and grows with errors in the
variable each equation governs. It is not zero on the stored data because those
snapshots are about 18 report steps (~200 days) apart, so a one-step implicit residual
across them carries time-discretisation error, mostly in the pressure equation. Data
extracted at every report step (or the NVRS substeps) would remove it. A
`Black_oil_seq` call with autograd on, shaped as in `train.py`, returns finite gradients.

## Critical: the physics loss cannot be minimised to zero

**P1. Residuals are min-max normalised and noised before the loss.**
`Black_oil` (binaries_extract.py:878), `Black_oil_peacemann` (gradients_extract.py:1324)
and `pdeinp` (gradients_extract.py:1343) return
`normalize_tensors_adjusted(residual)`, which maps every residual tensor to
`0.9 (r - min r)/(max r - min r) + xi`, `xi >= 0.1`, `xi ~ N(0.1, 0.01)`.

- An exactly satisfied PDE (`r = 0` everywhere) hits the `max == min` branch and
  returns pure noise around 0.1, so the loss is never zero at the true solution.
- For `r != 0` the map is affine in `r` with a data-dependent slope, so
  `min |normalised r|` is achieved by collapsing the *spread* of `r`, i.e. making
  every cell equal to the most negative residual, not to zero. The sign of the
  residual is discarded.
- The random term injects gradient noise uncorrelated with the physics.

Consequence: the `pressured / saturationd / gasd / peacemanned` terms do not enforce
the PDE. With weights of 1e-6 they are probably harmless, which is likely why
PINO and FNO results look alike in the logs.

Fix: scale each residual by a fixed, physically meaningful constant (for example the
cell pore volume times a reference rate, or the residual of the initial state) and
use `mean(r^2)` or `mean(|r|)`. Never use per-batch min-max on a residual.

## Critical: wrong operators

**P2. Sign error in the expanded divergence.** `Black_oil` expands
`div(lambda grad p) = grad(lambda).grad(p) + lambda lap(p)`, but
`compute_second_order_gradient_3d` uses the stencil `[-1, 2, -1]`
(gradients_extract.py:804), which is `-d2/dx2`. The residual is therefore
`grad(lambda).grad(p) - lambda lap(p)`. The 2-D helper `ddx` uses `[1, -2, 1]`, so the two
code paths disagree.
Fix: use `[1, -2, 1]`. Better still, use the conservative two-point flux
`sum_faces T_f lambda_f^up (p_j - p_i)`, which is what OPM and NVRS solve, so the
residual is the discrete equation the training data came from.

**P3. The gas-equation divergence sums nine terms instead of three.**
binaries_extract.py:851-862 adds `d(U_x)/dx + d(U_x)/dy + d(U_x)/dz + d(U_y)/dx + ...`.
A divergence is `d(U_x)/dx + d(U_y)/dy + d(U_z)/dz`. The six cross terms are not
physics, and `- 9 * fingas` scales the source to match the wrong count.

**P4. The gas accumulation is not a time derivative.** `div_term = phi (S_g/B_g + R_s S_o/B_o) / dt`
(binaries_extract.py:863-871) divides the current *value* by dt. It must be
`[phi(S_g/B_g + R_s S_o/B_o)]^{n+1} - [.]^{n}`, divided by dt.

**P5. Total mobility is dimensionally inconsistent.** `Mt = Mw + Mo + Mg + Mo*RS`
(binaries_extract.py:717). `Mo*RS` is in scf/STB times a mobility, and with
`RS ~ 178.11^2/5.615 ~ 5650` it outweighs the other terms about 5000 to 1. The
pressure equation is then effectively an equation for dissolved gas. The pressure
equation needs total mobility in reservoir volume, `sum k_ra/mu_a`. The
`R_s lambda_o` term belongs only in the gas component equation.

**P6. Mixed-unit source.** `fin = finoil + fingas + finwater` (line 769) adds STB/d,
Mscf/d and STB/d. Convert to reservoir volume first: `q_t = B_o q_o + B_w q_w + B_g (q_g - R_s q_o)`.

**P7. Source signs are destroyed.** `Q, Qw, Qg` are clamped to `[1e-6, 1e6]`
(lines 604-631), which removes either every injector or every producer depending
on the sign convention, and sets every non-well cell to a source of 1e-6.
The pressure equation also uses `+q` while the water equation uses `-q`
(line 801-811), so at most one of the two can be consistent.

## Wrong PVT trends (simulator.py)

**P8. B_g increases with pressure.** `calc_bg = exp(-1.7e-3 (p_atm - p))`
`= exp(1.7e-3 (p - p_atm))` below the bubble point: at 3000 psi B_g is about 160.
B_g should *decrease* with pressure (`B_g ~ z T p_sc /(T_sc p)`).

**P9. B_o has both trends reversed.** Below p_b, `calc_bo = exp(-8e-5 (p - p_atm))`
falls with p (it should rise as gas dissolves). Above p_b, the code gives
`exp(+CFO (p - p_b))`, which rises with p (it should fall:
`B_o = B_ob exp(-c_o (p - p_b))`). At p = p_b it gives B_o = 0.79 < 1, which
is unphysical.

**P10. The R_s magnitude is suspicious.** `178.11^2/5.615 ~ 5650 scf/STB`. Norne's
initial GOR is roughly 100 Sm3/Sm3 (about 560 scf/STB). The deck's `PVTO` table
should be interpolated rather than using an analytic fit.

**P11. The PVT is evaluated at the field-average pressure.** `avg_p = prior_pressure.mean(dim=(2,3,4))`
makes B_o, B_g, R_s and mu_g spatially constant, so compressibility effects and the
bubble-point transition never appear locally. Evaluate them per cell.

## Relative permeability

**P12. `StoneIIModel` is not Stone II.** simulator.py:1503-1507 computes
`k_ro = k_romax (1 - S_w*)^p (1 - S_g/den)^q`, a product of Corey factors. The
README states the Stone II formula. With `Relperm: 1` the code uses Stone I
(`k_ro = S_o* k_row k_rog /((1 - S_w*)(1 - S_g*))`) while the README calls it Corey.
Either rename both or implement the documented closures. The `k_ro^cw` normalisation is
also missing from the Stone I branch.

**P13. NaN from negative bases.** `((S_w - S_wi)/den).pow(n)` with `S_w < S_wi` gives NaN
for non-integer n. `replace_with_mean` then hides it by substituting a noised mean.
Clamp the normalised saturations to [0, 1] first.

## Peaceman well term (`Black_oil_peacemann`, `compute_peacemannoil`)

**P14.** `rwell = 200` (gradients_extract.py:1259). A well radius of 200 ft (or m) makes
`ln(r_e/r_w)` small or negative, and `torch.abs` then hides the sign. Typical
r_w is 0.25-0.5 ft. Use the deck's `COMPDAT` diameter and Peaceman's r_o.

**P15.** The productivity index uses `2 pi k h` without the unit constant. In field
units `J = 0.001127 * 2 pi k h k_r /(mu B (ln(r_o/r_w) + s))` (=`0.00708 k h ...`),
so the predicted rates are off by about 887 times. The README formula also puts the skin
outside the `mu` factor; it should be `mu B (ln(r_o/r_w) + s)`.

**P16.** `drawdown = pressure.mean() - pwf` uses one scalar for every well and every
time. Each well needs its own connection-cell pressure at each time.

**P17.** Surface gas rate omits dissolved gas: `q_g^surf = q_g^free + R_s q_o`.

**P18.** `pwf_producer = 100` is hard-coded, while Norne producers are BHP-limited at
schedule-dependent values from `WCONHIST`/`WCONPROD`.

## Discretisation

**P19.** One grid spacing `dxf = 1e-2` is used in x, y and z (binaries_extract.py:644),
but Norne cells are about 80 m x 80 m x 1-20 m on a corner-point grid. The
anisotropy, the real cell volumes and the transmissibilities (including `MULTFLT`
fault multipliers, which the code multiplies into mobility instead of into face
transmissibility) are all lost. Use the `TRANX/Y/Z` arrays from the `INIT` file,
which the extraction already reads.

**P20.** `compute_second_differential` (gradients_extract.py:343-346) uses
`(u[i+2] - 2u[i] + u[i-2]) / dx^2`, which is a stride-2 stencil, so the divisor must be
`(2 dx)^2`: z-curvature is overstated 4 times.

**P21.** The initial saturation for the first residual step is the scalar
`sini[0,0,0,0,0]` broadcast to the whole grid (line 643, 674). Norne is initialised
by equilibration, and S_w varies strongly with depth. Use the `SWAT` field from
the restart at t = 0.

**P22.** Gravity is absent from every flux. Norne has a significant dip and three
fluid contacts, so `grad(p) - rho_a g grad(z)` matters (it is why the
initial state is not uniform).

## README section 1

- 1.1: the stated linearisation
  `d/dt(phi S/B) ~ (phi S/B)(c_phi + c_f) dp/dt` omits the `(phi/B) dS/dt` term, which is
  the transport term itself. Correct expansion:
  `d/dt(phi S/B) = (phi/B) dS/dt + S (phi/B)(c_phi + c_f) dp/dt`.
- 1.2: the skin placement (see P15).
- 1.3: the formula shown is Stone II, the code is not (see P12).
- 4.2: the alpha-REKI rule is printed inverted. Iglesias & Yang (2021) set
  `1/alpha_i = min(max(n_d/(2 Phi_bar), sqrt(n_d/(2 Var Phi))), 1 - t_i)`, so alpha
  *grows* with the misfit. The README's `alpha_i = min(n_d/(2 Phi_bar), rho alpha_{i-1})`
  is the reciprocal and would take its largest step when furthest from the data.
  The logged alphas (65.4 down to 11.3 as the RMSE falls) show the code follows the correct
  rule, so this is a documentation error only.

## Configuration labels

**P23.** `DECK_CONFIG.yaml` labels `SWOW` rows as `[Sw, Krw, Kro]` and says the first row
is "connate water, Krw = 1, Kro = 0". The values are `[Sw, Kro, Krw]`: the second
column falls from 1 to 0 and the third rises from 0, as oil and water relative
permeability must. `Black_oil` reads column 1 as `KROW` and column 2 as `KRW`, which matches
the values, so the code is right and the label and comment are wrong. The same
check applies to `SWOG`.

## What the corrected residual does

`resopt/physics/blackoil_residual.py` implements the fully implicit black-oil
residual in the same form the reference simulators solve:

`R_a,i = (V_i/dt)[(phi b_a S_a)^{n+1} - (phi b_a S_a)^n] + sum_j T_ij b_a^up lambda_a^up (Phi_a,i - Phi_a,j) + q_a,i`,

with `b = 1/B`, potentials `Phi = p - rho g z`, upstream weighting, and gas
`R_g = ... + R_s(oil terms)`. It uses deck PVT tables per cell, TPFA transmissibilities
from `INIT`, signed well sources, and a fixed scale `s_a = V phi b_a^ref / dt` so that the
loss is `mean((R_a/s_a)^2)`, which is zero exactly at the discrete solution.
`tests/test_blackoil_residual.py` checks flux conservation, a zero residual for a
column in hydrostatic equilibrium, and the Stone II endpoints. Checking the residual of
OPM's converged Norne state against OPM's tolerance needs an OPM run, so that test is
pending.

## Units of the pressure inputs (checked against `norne/data`)

**P24. Pini and Pressure are on different pressure scales, and the PVT is in the wrong units.**
How `conversions.mat` is built (`extract_data.py`):

1. line 718: `ini_pressure = cfg.custom.PROPS.P1 * ones(...)`, a uniform 3000 from the
   YAML, documented there as psi (`DECK_CONFIG.yaml:131`);
2. line 723: `maxP1 = max(ini_pressure) = 3000`;
3. line 807: `maxP = max(maxP1, max(simulated pressure))`. Norne is a `METRIC` deck
   (`FULLNORNE.DATA` line 23), so the simulated pressures are in bar and peak around
   603, which gives `maxP = 3000`;
4. line 850: `Pini = ini_pressure / maxP = 1.0`, while `Pressure = p_bar / 3000`
   (active-cell mean 0.0848 at day 8, i.e. 254 bar);
5. lines 809-814: `meanPp` and `stdPp` are computed over the configured 3000 and the
   bar pressures together, which is why `conversions.mat` holds mean 1551 and
   std 1452. Neither describes the data.

So the first autoregressive input says the reservoir is at a uniform configured 3000,
in psi, while every later input is the simulated pressure in bar, around 254. The same
channel differs by a factor of about 12 between step 0 and step 1, and the
equilibrated (depth-dependent) initial state is replaced by a constant. Dividing by
the initial pressure is a valid choice of scale. The fix is to take the initial pressure
from the simulator's own t = 0 restart, in the same units as every later snapshot, and to
divide all of them by one fixed constant. For the same reason, the PVT closures in
`simulator.py` (`PB = 3000`, `PATM = 14.7`, `CFO` per psi) are being evaluated on bar
pressures.

## The autoregressive training loop (`train.py:327-540`)

| # | Finding | Consequence |
|---|---|---|
| A1 | absolute time `t` is an input; `t` and `dt` are both divided by `maxT` (2105 d) | inputs leave [0, 1] beyond the training horizon or step length; on a test with an exact solution, the rollout error at 4x the horizon is 27.6 % against 5.7 % for a flow map without T (`resopt/ml/time_generalization.py`) |
| A2 | `noise_std`, `noise_prob` and `long_rollout: "gaussian"` are configured but not read anywhere in the training code | no robustness to compounding error during rollout, despite the README |
| A3 | Sw, So and Sg come from independent heads with no closure, and are fed back as inputs | saturations drift from Sw + So + Sg = 1 and the drift compounds |
| A4 | the step >= 1 input dict hard-codes all 12 keys regardless of `input_variables` | any other input selection gives step 0 and step >= 1 different channels |
| A5 | the absolute state is predicted, not the increment | harder target, particularly for pressure |
| A6 | `cfg.training.max_steps = 1500` (train.py:308) and `max_epoch = 1000` (training_function.py:201) override the YAML when `unroll` is on | the configured training length is ignored |
| A7 | a non-finite step zeroes the accumulated window loss | gradient from the earlier steps of that window is lost silently |
| A8 | see P24: the step-0 pressure input is on a different scale from steps >= 1 | the network has to learn two meanings for one channel |

`resopt/generic_ar` addresses all eight: no absolute-time input, log-dt features, pair
augmentation and semigroup substepping (A1); state-noise injection during the K-step unroll (A2);
So = 1 - Sw - Sg with Sw and Sg kept in a valid box (A3); one fixed input layout (A4);
increment prediction (A5); all settings on the command line (A6); per-step finite checks
(A7); and the initial state taken from the t = 0 restart with one fixed pressure scale (A8).
It works for any deck NVRS-CUDA runs, and `resopt.generic_ar.norne_data` adapts the
existing `norne/data` tensors so the two formulations can be compared on the same data.

## History matching (`run_inverse.py`, `inverse/`)

The design is right: alpha-REKI with the Iglesias & Yang step
`1/alpha = min(max(n_d/(2 Phi_bar), sqrt(n_d/(2 Var Phi))), 1 - t)` and the `sum 1/alpha = 1`
stop (`history_matching.py:505-507`), perturbations scaled by `sqrt(alpha)`, ES-MDA as the
fixed-alpha variant, and Gaspari-Cohn localisation of the update. The Kalman update expands
to `dM dD^T (dD dD^T + alpha C_d)^{-1} (d + sqrt(alpha) e - g)`, which is correct for a diagonal C_d.

| # | Where | Finding | Consequence |
|---|---|---|---|
| H1 | `history_matching.py:494-495` | `yyy = 0.5 (Dd - sim)^T C_d^{-1} (Dd - sim)` is the Ne x Ne Gram matrix; the code takes its row mean instead of its diagonal | each member's misfit includes cross terms `r_i^T C_d^{-1} r_j` from the other members, so Phi_bar and Var Phi, and therefore alpha and the stopping iteration, are wrong. Fix: `Phi_j = 0.5 * sum(r_j**2 / diag(C_d))` |
| H2 | `inversion_operation_misc.py:479-480` | `torch.linalg.inv(CDd).sqrt()` takes an element-wise square root | equals C_d^{-1/2} only because C_d is diagonal; any correlated-noise C_d gives NaNs (negative off-diagonals) or a wrong update. Use `diag(C_d)**-0.5`, or a Cholesky factor |
| H3 | `ensemble_generation.py:1234` | `sigma = sqrt(noise_level * d)`, i.e. variance proportional to d | the README describes "a 25 %-of-data-magnitude diagonal noise model" (`sigma = 0.25 d`); the two give very different weights to large and small rates |
| H4 | `inversion_operation_misc.py:479-511` | dense n_d x n_d inverse, SVD and Cholesky | same result as the Ne x Ne ensemble-space solve at O(n_d^3) instead of O(Ne^3) cost; for n_d >> Ne this dominates the update |
| H5 | `README.md` 4.2 | alpha formula printed inverted | documentation only (see section 1 notes above) |

`resopt/hm/ensemble.py` uses the diagonal misfit, ensemble-space algebra and never forms C_d^{-1}.

## Environment (PhysicsNeMo 1.3.0)

**E1.** `forward/machine_extract.py:493` accepts a 3-D `structured_shape`, but PhysicsNeMo 1.3.0's
`Transolver.get_grid` unpacks it into two values, so `unified_pos=True` with a 3-D shape raises
`ValueError: too many values to unpack`. The training path passes the 2-D `(46, 112)` and works.
Either restrict the check to 2-D when `unified_pos=True`, or pass `unified_pos=False` with an
explicit `embedding_dim` for 3-D.

**E2.** `scripts/docker/install_phynemo.sh` smoke-tests exactly that unsupported case
(`structured_shape=(22,46,112), unified_pos=True`) inside `try/except`, so every install prints
"PhysicsNeMo import failed" even when PhysicsNeMo is installed and working. Its `CUDA_HOME` is also
`/opt/nvidia/hpc_sdk/LLinux_aarch64/...` (doubled "L"), and the HPC-SDK paths are aarch64-only,
so the script does not run as written on x86_64.
