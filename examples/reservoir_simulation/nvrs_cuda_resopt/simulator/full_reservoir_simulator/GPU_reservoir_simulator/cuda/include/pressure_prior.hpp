// SPDX-FileCopyrightText: Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES.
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

// Learned pressure prior for the Newton initial iterate (PRESSUREPRIOR).
//
// Newton starts every substep from the converged state u^n.  Over a long step
// the pressure moves far from u^n near wells and fronts, and the first Newton
// iterations are spent recovering that move.  A surrogate (resopt.ml.pressure_prior)
// predicts p^{n+1}; this module replaces the pressure slot of the initial
// iterate by
//
//     p0 = p^n + w * clamp(p_pred(t^{n+1}) - p^n, -DPMAX, +DPMAX)
//
// with w = PRIORBLEND (default 1) and DPMAX = PRIORMAXDP (default 0 = no clamp).
// u_old (the accumulation term's u^n) is not touched, so the discrete equations
// and the converged answer are unchanged: only the starting point moves.  The
// saturations are left at u^n, where the Appleyard chop already handles them.
//
// The multigrid sees the prior through the Newton residual: the first CPR
// solve is for the *correction* from p0, which is smaller and smoother than the
// correction from p^n when the prior is good, so the FP32 AMG cycle needs fewer
// Krylov iterations to reach the inexact-Newton forcing tolerance.
//
// File format (little-endian):
//   int32 ncell, int32 nt, float64 t[nt] (days, increasing),
//   float64 p[nt][ncell]   (deck pressure units, active cells in NVRS order)
// Single rank only for now: with several ranks the module disables itself and
// says so, because the local-to-global map belongs to the partitioner.
#pragma once

#include <string>
#include <vector>

#include "common.hpp"

namespace nvrs {

struct PressurePrior {
  bool enabled = false;
  int ncell = 0;
  std::vector<double> t;     // nt
  std::vector<double> p;     // nt * ncell
  double blend = 1.0;
  double max_dp = 0.0;
  int delta = 0;             // PRIORMODE DELTA
  // 1: pressure only (original file).  3: pressure, Sw, Sg; 4: and Rs (NaN where
  // the learned run had no Rs primary).  A file that starts
  // with the int32 -2 carries nvar after the cell and time counts, so the whole
  // state moves together and Newton does not start from a pressure that is
  // inconsistent with the saturations and phase state it sits on.
  int nvar = 1;
  Real* d_buf = nullptr;     // device scratch, ncell
  long long applied = 0;

  // Returns false (and prints why) if the file is absent, malformed or the
  // cell count does not match.
  bool load(const std::string& path, int n_local_cells, int nranks, int rank);
  // Overwrite the pressure slot of u (bs-interleaved) with the blended prior
  // interpolated to time t_target.  No-op when disabled or t_target is outside
  // the prior's time range by more than one interval.
  // With delta = 1 the pressure moves by pp(t_target) - pp(t_start) instead.
  // gas_primary (device, may be null) says what u's third slot means per cell:
  // 0 Sg, 1 Rs, 2 Rv.  Sg cells take the Sg prior, Rs cells the Rs prior.
  void apply(Real* u, int bs, double t_target, double t_start = -1.0,
             const Real* gas_primary = nullptr);
  void release();
};

}  // namespace nvrs
