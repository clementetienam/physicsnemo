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

#include "online_prior.hpp"

#include <cuda_runtime.h>
#include <mpi.h>

#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

namespace nvrs {
namespace {

constexpr int kThreads = 256;
constexpr int kStatThreads = 128;  // 128 x 24 doubles of shared memory
constexpr int kSums = 8;  // per group: ff_aa ff_ab ff_bb fy_a fy_b yy ee count

__device__ __forceinline__ bool third_is(const Real* gp, int c, int want) {
  const Real m = gp ? gp[c] : (Real)0;
  return want == 0 ? m < (Real)0.5 : (want == 1 ? (m > (Real)0.5 && m < (Real)1.5)
                                                : m > (Real)1.5);
}

// Third primary usable for this cell: Sg or Rs, and the same meaning now as at
// the end of the last accepted substep (a switched variable has no history).
__device__ __forceinline__ bool third_ok(const Real* gp_now, const Real* gp_last,
                                         int c) {
  if (!gp_now) return true;  // no switching: always Sg
  const Real m = gp_now[c];
  if (m > (Real)1.5) return false;  // Rv: not modelled
  return gp_last && fabs(gp_last[c] - m) < (Real)0.5;
}

__global__ void k_predict(Real* __restrict__ u, int bs, int n,
                          const Real* __restrict__ dA, const Real* __restrict__ dB,
                          const Real* __restrict__ gp_now,
                          const Real* __restrict__ gp_last, Real r,
                          Real a0, Real b0, Real a1, Real b1, Real a2, Real b2,
                          Real w, Real maxdp, int useB, Real* __restrict__ applied,
                          const WellCell* __restrict__ wells) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n) return;
  if (wells && (wells[c].is_inj || wells[c].is_prod)) {
    for (int v = 0; v < bs; ++v) applied[(size_t)bs * c + v] = 0;
    return;
  }
  Real* uc = u + (size_t)bs * c;
  const Real* A = dA + (size_t)bs * c;
  const Real* B = dB + (size_t)bs * c;
  if (!useB) { b0 = 0; b1 = 0; b2 = 0; }
  Real* ap = applied + (size_t)bs * c;
  for (int v = 0; v < bs; ++v) ap[v] = 0;
  // pressure
  Real d = w * r * (a0 * A[0] + b0 * B[0]);
  if (maxdp > 0) d = fmax(-maxdp, fmin(maxdp, d));
  if (isfinite(d)) { uc[0] += d; ap[0] = d; }
  if (bs < 2) return;
  const bool sg_cell = bs >= 3 && third_is(gp_now, c, 0);
  const bool use3 = bs >= 3 && third_ok(gp_now, gp_last, c) && isfinite(A[2]) &&
                    (!useB || isfinite(B[2]));
  const Real sw0 = uc[1];
  Real sw = sw0;
  const Real dsw = w * r * (a1 * A[1] + b1 * B[1]);
  if (isfinite(dsw)) sw += dsw;
  Real x0 = bs >= 3 ? uc[2] : (Real)0, x = x0;
  if (use3) {
    const Real dx = w * r * (a2 * A[2] + b2 * B[2]);
    if (isfinite(dx)) x += dx;
  }
  sw = fmin(fmax(sw, (Real)0), (Real)1);
  if (sg_cell) x = fmin(fmax(x, (Real)0), (Real)1 - sw);
  else if (bs >= 3) x = fmax(x, (Real)0);  // Rs
  uc[1] = sw;
  ap[1] = sw - sw0;
  if (bs >= 3) { uc[2] = x; ap[2] = x - x0; }
}

// Per-block sums for the RLS update and the realised gain.  Deterministic: one
// partial per block, summed on the host in block order.
__global__ void k_stats(const Real* __restrict__ u, const Real* __restrict__ uo,
                        int bs, int n, const Real* __restrict__ dA,
                        const Real* __restrict__ dB,
                        const Real* __restrict__ gp_now,
                        const Real* __restrict__ gp_last,
                        const Real* __restrict__ applied, Real r, int have_pred,
                        int useB, const WellCell* __restrict__ wells,
                        double* __restrict__ partial) {
  __shared__ double sh[kStatThreads][3 * kSums];
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  double loc[3 * kSums] = {};
  if (c < n && !(wells && (wells[c].is_inj || wells[c].is_prod))) {
    for (int v = 0; v < bs && v < 3; ++v) {
      if (v == 2 && !third_ok(gp_now, gp_last, c)) continue;
      const Real y = u[(size_t)bs * c + v] - uo[(size_t)bs * c + v];
      const Real fa = r * dA[(size_t)bs * c + v];
      const Real fb = useB ? r * dB[(size_t)bs * c + v] : (Real)0;
      if (!isfinite(y) || !isfinite(fa) || !isfinite(fb)) continue;
      double* s = loc + v * kSums;
      s[0] += (double)fa * fa; s[1] += (double)fa * fb; s[2] += (double)fb * fb;
      s[3] += (double)fa * y;  s[4] += (double)fb * y;  s[5] += (double)y * y;
      if (have_pred) {
        const double e = (double)y - (double)applied[(size_t)bs * c + v];
        s[6] += e * e;
      }
      s[7] += 1.0;
    }
  }
  for (int k = 0; k < 3 * kSums; ++k) sh[threadIdx.x][k] = loc[k];
  __syncthreads();
  for (int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
    if (threadIdx.x < stride)
      for (int k = 0; k < 3 * kSums; ++k) sh[threadIdx.x][k] += sh[threadIdx.x + stride][k];
    __syncthreads();
  }
  if (threadIdx.x == 0)
    for (int k = 0; k < 3 * kSums; ++k) partial[(size_t)blockIdx.x * 3 * kSums + k] = sh[0][k];
}

// dB <- dA; dA <- u - u_old (NaN in the third slot where its meaning switched);
// remember the meaning at the new state.
__global__ void k_shift(const Real* __restrict__ u, const Real* __restrict__ uo,
                        int bs, int n, Real* __restrict__ dA, Real* __restrict__ dB,
                        const Real* __restrict__ gp_now, Real* __restrict__ gp_last) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n) return;
  const bool ok3 = third_ok(gp_now, gp_last, c);
  for (int v = 0; v < bs; ++v) {
    const size_t i = (size_t)bs * c + v;
    dB[i] = dA[i];
    dA[i] = (v == 2 && !ok3) ? (Real)NAN : u[i] - uo[i];
    if (v == 2 && !ok3) dB[i] = (Real)NAN;
  }
  if (gp_last) gp_last[c] = gp_now ? gp_now[c] : (Real)0;
}

}  // namespace

void OnlinePrior::init(int bs_, int ncell, int nranks_, int rank) {
  enabled = false;
  nranks = nranks_;
  bs = bs_;
  n = ncell;
  nblocks = (n + kThreads - 1) / kThreads;
  nblocks_stats = (n + kStatThreads - 1) / kStatThreads;
  cudaMalloc(&dA, sizeof(Real) * (size_t)bs * n);
  cudaMalloc(&dB, sizeof(Real) * (size_t)bs * n);
  cudaMalloc(&applied, sizeof(Real) * (size_t)bs * n);
  cudaMemset(applied, 0, sizeof(Real) * (size_t)bs * n);
  if (bs >= 3) {
    cudaMalloc(&gp_last, sizeof(Real) * (size_t)n);
    cudaMemset(gp_last, 0, sizeof(Real) * (size_t)n);
  }
  cudaMalloc(&partial, sizeof(double) * (size_t)nblocks_stats * 3 * kSums);
  enabled = true;
  if (rank == 0)
    std::printf("  [online-prior] learning the Newton start during the run: "
                "du ~ a r du_n + b r du_(n-1) per unknown, RLS forgetting %.2f, "
                "cooldown %d, max |dp| %s\n",
                forget, cooldown_len,
                max_dp > 0 ? std::to_string(max_dp).c_str() : "unlimited");
}

void OnlinePrior::predict(Real* u, const Real* gas_primary, double dt_new, int k,
                          const WellCell* wells) {
  in_flight = false;
  flight_boundary = false;
  if (!enabled || history < 1 || dt_last <= 0) return;
  r_used = dt_new / dt_last;
  if (k == 0) {  // new controls: the report-step-start model, off the completions
    if (!start_model || nb_learned < 2 || cooldown_b > 0) { ++n_boundary; return; }
    k_predict<<<nblocks, kThreads>>>(u, bs, n, dA, dB, gas_primary, gp_last,
                                     (Real)r_used, (Real)aB[0], (Real)0,
                                     (Real)aB[1], (Real)0, (Real)aB[2], (Real)0,
                                     (Real)blend, (Real)max_dp, 0, applied, wells);
    in_flight = flight_boundary = true;
    ++nb_applied;
    return;
  }
  if (cooldown > 0) return;
  const int useB = (k >= 2 && history >= 2) ? 1 : 0;
  k_predict<<<nblocks, kThreads>>>(u, bs, n, dA, dB, gas_primary, gp_last,
                                   (Real)r_used, (Real)a[0], (Real)b[0],
                                   (Real)a[1], (Real)b[1], (Real)a[2], (Real)b[2],
                                   (Real)blend, (Real)max_dp, useB, applied, nullptr);
  in_flight = true;
  ++n_applied;
}

namespace {
// One RLS update of (a, b) from the summed statistics; returns the mean realised
// gain over the groups that had a prediction in flight (NaN if none).
double rls_update(const double* tot, int bs, double forget, double (*S)[5],
                  double* a, double* b, bool flight, double* gain_last) {
  double num = 0, den = 0;
  for (int v = 0; v < 3 && v < bs; ++v) {
    const double* t = tot + v * kSums;
    if (t[7] < 1) continue;
    for (int q = 0; q < 5; ++q) S[v][q] = forget * S[v][q] + t[q];
    const double lam = 1e-9 * (S[v][0] + S[v][2]) + 1e-300;
    const double m00 = S[v][0] + lam, m01 = S[v][1], m11 = S[v][2] + lam;
    const double det = m00 * m11 - m01 * m01;
    if (det > 0) {
      const double na = (m11 * S[v][3] - m01 * S[v][4]) / det;
      const double nb = (m00 * S[v][4] - m01 * S[v][3]) / det;
      if (std::isfinite(na) && std::isfinite(nb)) {
        a[v] = std::fmax(-0.5, std::fmin(2.0, na));
        if (b) b[v] = std::fmax(-1.0, std::fmin(1.0, nb));
      }
    }
    if (flight && t[5] > 0) {
      const double g = 1.0 - std::sqrt(t[6] / t[5]);
      if (gain_last) gain_last[v] = g;
      num += g;
      den += 1.0;
    }
  }
  return den > 0 ? num / den : NAN;
}
}  // namespace

void OnlinePrior::learn(const Real* u, const Real* u_old, const Real* gas_primary,
                        double dt_acc, int k, const WellCell* wells) {
  if (!enabled) return;
  auto reduce = [&](int useB, const WellCell* skip, double r, double* tot) {
    k_stats<<<nblocks_stats, kStatThreads>>>(u, u_old, bs, n, dA, dB, gas_primary,
                                             gp_last, applied, (Real)r,
                                             in_flight ? 1 : 0, useB, skip, partial);
    std::vector<double> h((size_t)nblocks_stats * 3 * kSums);
    cudaMemcpy(h.data(), partial, sizeof(double) * h.size(), cudaMemcpyDeviceToHost);
    for (int q = 0; q < 3 * kSums; ++q) tot[q] = 0;
    for (int blk = 0; blk < nblocks_stats; ++blk)  // fixed order: reproducible
      for (int q = 0; q < 3 * kSums; ++q) tot[q] += h[(size_t)blk * 3 * kSums + q];
    // One model for the whole field: every rank adds its cells' statistics.
    if (nranks > 1)
      MPI_Allreduce(MPI_IN_PLACE, tot, 3 * kSums, MPI_DOUBLE, MPI_SUM, MPI_COMM_WORLD);
  };
  // Report-step start: its own model, completions excluded.
  if (k == 0 && history >= 1 && dt_last > 0) {
    double tot[3 * kSums];
    reduce(0, wells, dt_acc / dt_last, tot);
    const double g = rls_update(tot, bs, forget, SB, aB, nullptr, flight_boundary, nullptr);
    if (flight_boundary && std::isfinite(g)) {
      gainB_sum += g;
      if (g < 0) { cooldown_b = cooldown_len; ++nb_cooldowns; }
    } else if (cooldown_b > 0) {
      --cooldown_b;
    }
    ++nb_learned;
  }
  // Only substeps whose change the main model could have predicted: not the
  // first of a report step (new controls).
  if (k >= 1 && history >= 1 && dt_last > 0) {
    const double r = dt_acc / dt_last;
    const int useB = (k >= 2 && history >= 2) ? 1 : 0;
    double tot[3 * kSums];
    reduce(useB, nullptr, r, tot);
    const bool flight = in_flight && !flight_boundary;
    const double g = rls_update(tot, bs, forget, S, a, b, flight, gain_last);
    if (flight && std::isfinite(g)) {
      gain_sum += g;
      if (g < 0) {  // the prediction hurt: rest it, then try again
        cooldown = cooldown_len;
        ++n_cooldowns;
      }
    } else if (cooldown > 0) {
      --cooldown;
    }
    ++n_learned;
  }
  k_shift<<<nblocks, kThreads>>>(u, u_old, bs, n, dA, dB, gas_primary, gp_last);
  history = history < 2 ? history + 1 : 2;
  dt_last = dt_acc;
  in_flight = false;
}

void OnlinePrior::report(int rank) const {
  if (!enabled || rank != 0) return;
  std::printf("  [online-prior] applied on %lld substeps, learned from %lld, "
              "mean realised gain %.3f, %lld cooldown(s); final a/b: p %.3f/%.3f  "
              "Sw %.3f/%.3f  x %.3f/%.3f\n",
              n_applied, n_learned, n_applied ? gain_sum / n_applied : 0.0,
              n_cooldowns, a[0], b[0], a[1], b[1], a[2], b[2]);
  std::printf("  [online-prior] report-step starts: predicted %lld, left alone %lld, "
              "learned from %lld, mean realised gain %.3f, %lld cooldown(s); "
              "carry-over aB: p %.3f  Sw %.3f  x %.3f\n",
              nb_applied, n_boundary, nb_learned,
              nb_applied ? gainB_sum / nb_applied : 0.0, nb_cooldowns,
              aB[0], aB[1], aB[2]);
}

void OnlinePrior::release() {
  cudaFree(dA); cudaFree(dB); cudaFree(applied);
  if (gp_last) cudaFree(gp_last);
  cudaFree(partial);
  dA = dB = applied = gp_last = nullptr;
  partial = nullptr;
  enabled = false;
}

}  // namespace nvrs
