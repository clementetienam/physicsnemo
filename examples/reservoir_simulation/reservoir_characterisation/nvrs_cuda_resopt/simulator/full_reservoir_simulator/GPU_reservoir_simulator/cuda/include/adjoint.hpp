// SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
// SPDX-FileCopyrightText: All rights reserved.
// SPDX-License-Identifier: Apache-2.0
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.
//
// Author: Clement Etienam

// adjoint.hpp -- discrete adjoint of the fully implicit black-oil run (ADJOINT 1).
//
// The forward run records every accepted substep n: its start state u^{n-1},
// converged state u^n, the variable-switching meanings at both, the completion
// cells' well settings and dt.  After the run, for n = N..1, the backward pass
// re-assembles the simulator's own Jacobian J_n = dR_n/du^n at the stored state
// and solves the transposed system with the same CPR/AmgX solver,
//
//     J_n^T lambda_n = -dF/du^n - (dR_{n+1}/du^n)^T lambda_{n+1},
//
// then accumulates dF_total/dm = sum_n lambda_n^T dR_n/dm.
//
//   * J_n^T: the connection pattern is structurally symmetric, so the transpose
//     has the same sparsity; values (and the pressure matrix and stage-2 block
//     inverses, inv(D^T) = inv(D)^T) are mirrored into it.
//   * dR_{n+1}/du^n is the accumulation term only (AIM off): block diagonal,
//     obtained exactly from bs residual evaluations with u^n perturbed.
//   * dR_n/dm for log multipliers of in-layer transmissibility and of pore
//     volume per layer: the residual is linear in both, so a residual-only
//     perturbation is exact to roundoff.  No Newton solves.
//
// Objective F: time-averaged well-block pressure,
//     F = (1/T) sum_n dt_n mean_{c in completions(n)} p_c^n.
//
// Model the adjoint differentiates: wells at their recorded settings (the
// matrix-free coupling of rate-controlled injectors is left out of J^T), the
// history-dependent arrays (hysteresis, Rs caps) frozen at their recorded values,
// one rank.  NVRS_ADJ_PERTURB=kind,layer,eps (kind T or PV) applies one
// multiplier at start-up, for checking the gradient by finite differences.
#pragma once

#include <functional>
#include <string>
#include <vector>

#include "linear_solver.hpp"
#include "physics.hpp"
#include "wellcell.hpp"

namespace nvrs {

class CprSolver;

struct AdjRecord {
  double t0 = 0, dt = 0;
  std::vector<double> u, uo, gp, gpo;
  std::vector<int> wcell;        // completion cells at this substep
  std::vector<WellCell> wval;    // their settings
  // The eliminated-well coupling of J at this substep (WELLSCHUR): the host
  // rebuilds it at every well update, so the backward pass restores it per substep.
  std::vector<WellSchurEntry> schur;
  int schur_groups = 0;
  // History arrays AFTER this substep's update (Rs cap, So max, hysteresis
  // maxima).  Substep n was assembled with substep n-1's, so the backward pass
  // restores the previous record's (or the initial snapshot for the first).
  std::vector<double> hist;
  int sched = -1;                // schedule record in force (well controls), -1 unknown
};

struct Adjoint {
  bool enabled = false;
  int bs = 0, n = 0, cells = 0;
  int nlayers = 0;
  std::vector<int> layer;        // per cell, -1 when unknown
  std::vector<AdjRecord> rec;
  std::vector<double> hist0;     // history arrays before the first substep
  double objective = 0, t_total = 0;
  std::string objective_name;
  // dF/du at each record: (entry of u, value), from prepare_objective().
  std::vector<std::vector<std::pair<int, double>>> dF;
  // NVRS_ADJ_OBS=<file> with lines "t_days cell value sigma" (cell = local
  // active index, value in the simulator's pressure unit): F = 1/2 sum
  // ((p - value)/sigma)^2 at the substep ending at t.  Otherwise the
  // time-averaged well-block pressure.
  void prepare_objective();

  // Well controls (2026-12-16).  NVRS_ADJ_NPV="po,pg,cwp,cwi,r[,fo,fg,fw]" makes F the
  // discounted cash flow of the field, sum_n dt_n (1+r)^(-t_n/365) (po fo Qo + pg fg Qg
  // - cwp fw Qw - cwi fw Qinj), Q the field's surface rates at substep n (f: simulator
  // unit -> priced unit).  NVRS_ADJ_CTRL="W1,W2,..." writes dF/dlog(target) of those wells
  // per substep (<out_dir>/adjoint_controls.txt): the simulator's own well update is re-run
  // at the recorded state with the target scaled by 1 +- eps, so the rate split over the
  // completions and a switch to the pressure limit are the forward's.
  int cur_sched = -1;            // set by main before record()
  // Scale one well's targets at schedule record `sched` by `factor`, re-run the well
  // update at the current state, restore the targets.  Returns 1 injector, 2 producer,
  // 0 when the well is not open there.
  std::function<int(int sched, const std::string& well, double factor)> well_update;
  // Local completion cells of a well at a schedule record.
  std::function<std::vector<int>(int sched, const std::string& well)> well_cells;
  // (2026-12-16) a well's BHP limit at a schedule record (injector: ceiling); 0 when none
  std::function<double(int sched, const std::string& well)> well_bhp_limit;
  // (2026-12-16) history-RESV target of well #iw at record `sched`, recomputed at the current device
  // state and pore volumes (the region average it uses is weighted by cellvol); -1 when not RESV
  std::function<double(int sched, int iw)> resv_target;
  // (2026-12-16) the same for every well of the record at once (one target evaluation): T per well index
  std::function<std::vector<double>(int sched)> resv_targets;

  // groups: per-cell layer index (or -1); call once after the reservoir exists.
  void init(const Reservoir& r, const DeviceLinearSystem& sys,
            const std::vector<int>& cell_layer, int nranks, int rank);
  // After an accepted substep: u converged, u_old its start.
  void record(const Reservoir& r, double t0, double dt);
  // The backward pass; writes <out_dir>/adjoint_gradient.txt.
  void backward(Reservoir& r, DeviceLinearSystem& sys, CprSolver& solver,
                const std::string& out_dir, int rank);
  // Tangent-linear sensitivities for NVRS_ADJ_TL="T:3,PV:3,..." (forward
  // solves only); writes <out_dir>/tangent_gradient.txt.
  void tangent(Reservoir& r, DeviceLinearSystem& sys, CprSolver& solver,
               const std::string& out_dir, int rank);
};

// NVRS_ADJ_PERTURB=T,<layer>,<eps> or PV,<layer>,<eps>: scale in-layer
// transmissibility or pore volume of that layer by (1 + eps).
void adjoint_apply_perturbation(Reservoir& r, const std::vector<int>& cell_layer,
                                int rank);

}  // namespace nvrs
