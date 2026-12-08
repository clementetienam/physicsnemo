# NVRS-CUDA adjoint and tangent linear: status (2026-12-02)

**Experimental. Off by default (`ADJOINT 0`); forward runs are unaffected.**

## What is in place and works

| Piece | Where | State |
|---|---|---|
| Trajectory recording per accepted substep (u, u_old, switching flags, completion settings, Rs-cap / So-max / hysteresis arrays), truncated on report-step retries | `src/adjoint.cu` `Adjoint::record` | works; Norne: 516 substeps, 3.1 GB host RAM |
| Replay of substep n (state, wells, history of substep n-1, dt, PVT refresh) and re-assembly of J_n | `Adjoint::backward`, `Adjoint::tangent` | deterministic (two assemblies at one state agree bit for bit) |
| J^T without a second sparsity pattern (pattern structurally symmetric: 0 entries without a mirror on Norne) | transpose maps | works |
| Transposed system written **in place** (the solver replays CUDA graphs captured with the forward buffers) and the df64 hi/lo split refreshed | backward | works (a pointer swap silently solved with J) |
| Transpose-consistent CPR: (J^T T) y = g, lambda = T y, T_c = [w_c, e1, e2]; stage 1 = transpose of the forward pressure matrix | backward | most solves converge to 1e-7 |
| dR/dm for per-layer log multipliers of in-layer T and PV by residual-only perturbation (residual linear in both) | both | works |
| Objectives: time-averaged well-block pressure, or data misfit from `NVRS_ADJ_OBS` | `prepare_objective` | works |
| Parameter vector at start-up (`NVRS_ADJ_MULT`), single perturbation (`NVRS_ADJ_PERTURB`) | `adjoint_apply_perturbation` | works |
| Python driver: observation files from a reference run, gradient check, L-BFGS-B history matching | `resopt/hm/nvrs_adjoint.py` | ready, blocked on the gradient |

## What does not work yet

Both recursions are unstable on Norne:

* adjoint: the right-hand side grows by about 10^5-10^6 per backward substep (8e-6 at the last substep,
  1e159 thirty substeps earlier) and the gradient comes out NaN;
* tangent linear: S grows the same way (sensitivities ~1e141), with most forward solves not converging.

For a stable implicit scheme ||J_n^{-1} (dR_n/du^{n-1})|| should be at most about one, so the shared
ingredient, **dR_n/du^{n-1}**, is the prime suspect.  It is formed by perturbing u_old (all cells of one
unknown at once, block-diagonal because AIM is off) and differencing the residual.  Its size relative to
J_n has not been measured yet.

A related observation: the residual re-assembled at a recorded "converged" substep is ~4e6 in max norm,
which looks large for a converged state.  If the replay does not reproduce the state Newton converged on
(well settings refreshed after acceptance, history arrays one substep off, or the record taken after a
post-convergence update), both J_n and dR_n/du^{n-1} are evaluated at the wrong point.

## Next diagnostics (each is one short run with `NVRS_ADJ_STEPS=k`)

1. At the last recorded substep, print ||R(u^n; u^{n-1})|| against the forward's final Newton residual for
   that substep; if they differ, fix the record point (record before `drsdt_update` / `hyst_update`, and
   record the well settings Newton used rather than the refreshed ones).
2. Form dR_n/du^{n-1} as explicit 3x3 blocks and compare with the accumulation part of J_n's self block
   (they should be equal and opposite up to the pressure argument); check the perturbation sizes h for
   Rs-primary cells.
3. With the recursion stable, compare adjoint against tangent linear (`python -m resopt.hm.nvrs_adjoint
   check`); they differentiate the same discrete model and must agree.  Finite differences of full Norne
   runs are too noisy for a 1 % check: +/-1 % perturbations moved the objective by 8-28 psi in both
   directions because the nonlinear path (chops) changes; use a smaller deck or tighter NEWTONTOL.

## Debug switches

`NVRS_ADJ_STEPS=k` (last k backward substeps), `NVRS_ADJ_VERBOSE=1|2`, `NVRS_ADJ_NOTRANSPOSE=1` (solve with J
through the same path), `NVRS_ADJ_PREC=fwd` (forward preconditioner on J^T), `NVRS_ADJ_SKIPBACK=1`,
`NVRS_ADJ_TL="T:14,PV:14"`, `NVRS_NANCHECK=1` (non-finite inputs and residuals at the first assembly).
