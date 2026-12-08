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
//
// ONLINEDT: a time-step model learned during the run, from the run's own substeps.
//
// No file and no earlier run: every accepted or failed substep is one training
// sample, taken the moment it happens, and the next substep's length is chosen
// from what the model has learned so far.  The same idea as ONLINEPRIOR (which
// learns the Newton start), applied to the step length.
//
//   features  f = [1, x, x^2/10, i_prev, c_prev, r, h]
//               x       = ln(dt / 1 day)                the length being judged
//               i_prev  = Newton iterations of the last accepted substep / target
//               c_prev  = log10 of its relative state change (the PID error) / 4
//               r       = 1 on the first substep of a report step (schedule events)
//               h       = 1 just after a failure, halving with each accepted substep
//                         (failures cluster: phase appearance, a control switch)
//   target    y = Newton iterations the substep took; a failed substep counts as
//               1.5 x NEWTONMAX, so the model learns where the cliff is
//   learner   recursive least squares with forgetting (ONLINEDTFORGET, default
//             0.95): recent behaviour dominates as fronts move and wells change.
//             The covariance is kept symmetric and its trace bounded; a
//             non-finite update resets the fit, which then relearns from the
//             run's next samples.
//   proposal  the iteration/PID controller's own proposal is judged first.  If
//             the model predicts it converges comfortably (under 70 % of
//             NEWTONMAX) it stands, or grows toward the longest length predicted
//             to stay at DTTARGET (at most 2x, still under the failure ceiling
//             and DTMAX); if it predicts trouble, the step is cut to the longest
//             length predicted at DTTARGET (down to 1/4).  So the model acts where
//             it knows something -- an approaching failure, or room the iteration
//             rule is too timid to take -- and is silent otherwise.  The
//             controller's chop/ceiling logic still handles every failure.
//
// It proposes only after ONLINEDTSTART samples of this run, while longer steps
// are predicted to cost more (a positive slope), and while its recent prediction
// error on converged substeps is small (an exponential average under DTTARGET / 2).  ONLINEDT 0 turns
// it off.

#pragma once

#include <algorithm>
#include <cmath>
#include <cstdio>

struct OnlineDt {
  static constexpr int P = 7;
  bool   enabled   = false;
  double forget    = 0.95;
  int    start     = 6;
  double target    = 8.0;
  double fail_y    = 45.0;
  double max_grow  = 2.0;
  int    newton_max = 20;
  // RLS state
  double th[P] = {0};
  double Pm[P][P] = {{0}};
  long long n = 0;
  // memory of the last accepted substep
  double last_iters = 8.0, last_change = 1e-3, recent_fail = 0.0;
  // statistics
  long long n_learn = 0, n_prop = 0, n_changed = 0, n_cut = 0, n_grow = 0;
  long long n_fail = 0, n_fail_after = 0, n_reset = 0, n_err = 0;
  double sum_ratio = 0.0, sum_abs_err = 0.0, err_ema = -1.0;
  bool   last_was_ml = false;

  void reset_fit() {
    for (int i = 0; i < P; ++i) {
      th[i] = 0.0;
      for (int j = 0; j < P; ++j) Pm[i][j] = (i == j) ? 1e2 : 0.0;
    }
    th[0] = target;  // prior guess: every step costs the target
    n = 0;
    err_ema = -1.0;
  }

  void init(double target_iters, int newton_max_, double dt_max_grow, double forget_, int start_) {
    enabled = true;
    target = target_iters > 0 ? target_iters : 8.0;
    newton_max = newton_max_ > 0 ? newton_max_ : 20;
    fail_y = 1.5 * (double)newton_max;
    max_grow = dt_max_grow > 1.0 ? dt_max_grow : 2.0;
    forget = forget_;
    start = start_;
    last_iters = target;
    reset_fit();
  }

  void features(double dt, bool report_start, double* f) const {
    const double x = std::log(dt > 1e-8 ? dt : 1e-8);
    f[0] = 1.0;
    f[1] = x;
    f[2] = 0.1 * x * x;
    f[3] = last_iters / target;
    f[4] = std::log10(last_change > 1e-12 ? last_change : 1e-12) / 4.0;
    f[5] = report_start ? 1.0 : 0.0;
    f[6] = recent_fail;
  }

  double predict(const double* f) const {
    double y = 0.0;
    for (int i = 0; i < P; ++i) y += th[i] * f[i];
    return y;
  }

  // One sample: the substep of length dt that just converged in `iters` Newton
  // iterations with relative change `change`, or failed after `iters`.
  void learn(double dt, int iters, bool failed, bool report_start, double change) {
    if (!enabled || !(dt > 0)) return;
    double f[P];
    features(dt, report_start, f);
    const double y = failed ? fail_y : (double)(iters > 0 ? iters : 1);
    const double e = y - predict(f);
    if (n >= start && std::isfinite(e)) { sum_abs_err += std::fabs(e); ++n_err; }
    if (!failed && std::isfinite(e))
      err_ema = (err_ema < 0) ? std::fabs(e) : 0.8 * err_ema + 0.2 * std::fabs(e);
    // RLS with forgetting: k = P f / (lambda + f' P f);  th += k e;  P = (P - k f' P) / lambda
    double Pf[P];
    double den = forget;
    for (int i = 0; i < P; ++i) {
      Pf[i] = 0.0;
      for (int j = 0; j < P; ++j) Pf[i] += Pm[i][j] * f[j];
      den += f[i] * Pf[i];
    }
    bool healthy = (den > 1e-12) && std::isfinite(den) && std::isfinite(e);
    if (healthy) {
      for (int i = 0; i < P; ++i) th[i] += Pf[i] / den * e;
      for (int i = 0; i < P; ++i)
        for (int j = 0; j < P; ++j) Pm[i][j] = (Pm[i][j] - Pf[i] * Pf[j] / den) / forget;
      double tr = 0.0;
      for (int i = 0; i < P; ++i) {
        for (int j = 0; j < i; ++j) Pm[i][j] = Pm[j][i] = 0.5 * (Pm[i][j] + Pm[j][i]);
        tr += Pm[i][i];
      }
      if (!(tr > 0) || !std::isfinite(tr)) healthy = false;
      else if (tr > 1e4)
        for (int i = 0; i < P; ++i)
          for (int j = 0; j < P; ++j) Pm[i][j] *= 1e4 / tr;
      for (int i = 0; i < P; ++i)
        if (!std::isfinite(th[i])) healthy = false;
    }
    ++n_learn;
    if (failed) {
      ++n_fail;
      if (last_was_ml) ++n_fail_after;
      recent_fail = 1.0;
    } else {
      recent_fail *= 0.5;
      last_iters = (double)(iters > 0 ? iters : 1);
      if (change > 0 && std::isfinite(change)) last_change = change;
    }
    last_was_ml = false;
    if (!healthy) {
      reset_fit();
      ++n_reset;
      return;
    }
    ++n;
  }

  // The next substep's length.  dt_ctrl: the iteration/PID controller's proposal
  // (already under the ceiling and DTMAX; the caller re-applies both).
  double propose(double dt_ctrl, bool report_start) {
    if (!enabled || n < start || !(dt_ctrl > 0)) return dt_ctrl;
    if (!(err_ema >= 0 && err_ema < 0.5 * target)) return dt_ctrl;
    const double slope = th[1] + 0.2 * th[2] * std::log(dt_ctrl);
    if (!(slope > 0.0) || !std::isfinite(slope)) return dt_ctrl;
    double f[P];
    features(dt_ctrl, report_start, f);
    const bool risky = predict(f) > 0.7 * (double)newton_max;
    const double lo = std::log(dt_ctrl * (risky ? 0.25 : 1.0));
    const double hi = std::log(dt_ctrl * (risky ? 1.0 : std::min(2.0, max_grow)));
    double best = risky ? dt_ctrl * 0.25 : dt_ctrl;
    const int G = 32;
    for (int g = 0; g <= G; ++g) {
      const double x = lo + (hi - lo) * g / G;
      features(std::exp(x), report_start, f);
      if (predict(f) <= target) best = std::exp(x);
    }
    ++n_prop;
    sum_ratio += best / dt_ctrl;
    if (std::fabs(best - dt_ctrl) > 1e-6 * dt_ctrl) {
      ++n_changed;
      if (best < dt_ctrl) ++n_cut; else ++n_grow;
      last_was_ml = true;
    }
    return best;
  }

  void report(int rank) const {
    if (!enabled || rank != 0) return;
    std::printf("  [online-dt] learned from %lld substeps of this run (%lld failed, %lld reset(s)); "
                "judged %lld proposals, changed %lld (%lld cut ahead of a predicted failure, %lld "
                "grown), mean ratio %.2f; %lld changed step(s) then failed; mean |predicted - "
                "actual Newton| %.2f\n",
                n_learn, n_fail, n_reset, n_prop, n_changed, n_cut, n_grow,
                n_prop ? sum_ratio / (double)n_prop : 1.0, n_fail_after,
                n_err ? sum_abs_err / (double)n_err : 0.0);
  }
};
