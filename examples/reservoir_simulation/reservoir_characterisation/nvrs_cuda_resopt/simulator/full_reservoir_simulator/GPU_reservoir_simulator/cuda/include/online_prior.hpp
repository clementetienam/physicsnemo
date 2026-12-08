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

// online_prior.hpp -- a Newton initial iterate learned DURING the run.
//
// Deck keyword ONLINEPRIOR 1.  No earlier run and no file: the model is fitted on
// the run's own accepted substeps as they happen.  For every unknown group
// v in {pressure, Sw, third primary (Sg or Rs, where its meaning is unchanged)}
//
//     du_{n+1} ~ a_v * r * du_n + b_v * r * du_{n-1},   r = dt_{n+1} / dt_n,
//
// with (a_v, b_v) refitted after every accepted substep by recursive least
// squares with exponential forgetting (ONLINEPRIORFORGET, default 0.9), so the
// model follows the reservoir as it moves between regimes.  The prediction moves
// the whole state together -- pressure alone left Newton starting from a state
// inconsistent with its saturations and Rs, and made Norne slower.
//
// Schedule events.  Norne takes about two substeps per report step, so half of
// them start right after the well controls changed, and the change they make is
// caused by those new controls, which no extrapolation of the past can know (a
// prior learned from an earlier run did know it, which is why it reached 33 s).
// So: the first substep after a report boundary gets no prediction and is not
// learned from by the main model; the second extrapolates du_n alone
// (du_(n-1) belongs to the old controls); from the third on both terms are used.
//
// Report-step starts have a model of their own, learned only from them:
//     du_start ~ aB_v * r * du_n      (how much of the trend survives new controls)
// on every cell except the completion cells, where the controls act directly;
// those are left alone and kept out of the fit.  It predicts once it has learned
// from two starts, and a start where it hurt rests it for the next
// ONLINEPRIORCOOLDOWN starts.  Opt-in (ONLINEPRIORSTART 1): on Norne it raised
// the chops from 9 to 19 and the wall from 43.0 s to 47.1 s -- pressure carries
// almost nothing across a control change (aB ~ 0.06) and the saturation
// carry-over misleads next to the wells that just changed.
//
// Safeguards: a prediction that, once the substep converged, turned out further
// from the answer than the unmoved start (negative gain) switches the prior off
// for the next ONLINEPRIORCOOLDOWN accepted substeps (default 4).  PRIORMAXDP
// caps |dp| per cell; saturations stay in [0, 1] with Sw + Sg <= 1; Rs >= 0.
//
// The reductions are written per block and summed on the host in block order,
// then over ranks with MPI_Allreduce, so every rank fits the same coefficients
// and a run is bit-for-bit reproducible for a given rank count.  Each rank moves
// only its owned cells; the ghosts are refreshed by the assembly's halo exchange.
#pragma once

#include <vector>

#include "common.hpp"
#include "wellcell.hpp"

namespace nvrs {

struct OnlinePrior {
  bool enabled = false;
  int bs = 0, n = 0;
  double forget = 0.9;      // RLS forgetting factor per accepted substep
  double max_dp = 0.0;      // psi, 0 = no cap
  double blend = 1.0;
  int cooldown_len = 4;
  int start_model = 0;      // ONLINEPRIORSTART: predict report-step starts too
  int nranks = 1;           // several ranks: each predicts its own cells, the fit is global

  // Device history: the last two accepted changes, and the third primary's
  // meaning at the end of the last accepted substep.
  Real* dA = nullptr;       // du_n      (bs*n)
  Real* dB = nullptr;       // du_{n-1}  (bs*n)
  Real* applied = nullptr;  // what the last prediction moved (bs*n)
  Real* gp_last = nullptr;  // meaning at u_n (n), null for bs < 3
  double* partial = nullptr;  // per-block reduction scratch
  int nblocks = 0, nblocks_stats = 0;

  int history = 0;          // accepted changes stored (0, 1, 2)
  double dt_last = 0;       // length of the last accepted substep
  double r_used = 0;        // dt ratio of the prediction now in flight
  bool in_flight = false;   // a prediction was applied to the current attempt
  int cooldown = 0;

  // RLS normal-equation sums per group: [ff_aa, ff_ab, ff_bb, fy_a, fy_b]
  double S[3][5] = {};
  double a[3] = {1, 1, 1}, b[3] = {0, 0, 0};

  long long n_applied = 0, n_learned = 0, n_cooldowns = 0, n_boundary = 0;
  // Report-step-start model.
  double SB[3][5] = {};
  double aB[3] = {0, 0, 0};
  long long nb_learned = 0, nb_applied = 0, nb_cooldowns = 0;
  int cooldown_b = 0;
  bool flight_boundary = false;
  double gainB_sum = 0;
  double gain_sum = 0;
  double gain_last[3] = {0, 0, 0};

  void init(int bs_, int ncell, int nranks, int rank);
  // At the start of a substep of length dt_new, after u_old was frozen;
  // k = accepted substeps already taken in this report step; wells = the
  // per-cell completion array (device), so report-step starts can skip them.
  void predict(Real* u, const Real* gas_primary, double dt_new, int k,
               const WellCell* wells);
  // After the substep was accepted: u = converged, u_old = its start, k = its
  // index within the report step.
  void learn(const Real* u, const Real* u_old, const Real* gas_primary,
             double dt_acc, int k, const WellCell* wells);
  // A failed attempt: the state is rolled back, nothing was learned.
  void abandon() { in_flight = false; }
  void report(int rank) const;
  void release();
};

}  // namespace nvrs
