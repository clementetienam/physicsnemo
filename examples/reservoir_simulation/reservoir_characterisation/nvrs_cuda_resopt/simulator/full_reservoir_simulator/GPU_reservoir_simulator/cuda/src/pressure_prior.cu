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

#include "pressure_prior.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>

namespace nvrs {
namespace {

__global__ void k_apply_prior(Real* __restrict__ u, int bs, int n,
                              const Real* __restrict__ pp, Real w, Real maxdp,
                              int delta, int nvar,
                              const Real* __restrict__ gas_primary) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n) return;
  Real* uc = u + (size_t)bs * c;
  const Real p0 = uc[0];
  Real d = delta ? pp[c] : pp[c] - p0;
  if (maxdp > 0) d = fmax(-maxdp, fmin(maxdp, d));
  if (isfinite(d)) uc[0] = p0 + w * d;
  if (nvar < 2 || bs < 2) return;
  // Saturations: move by the learned change, then keep the state physical.
  const Real meaning = gas_primary ? gas_primary[c] : (Real)0;
  const bool sg_cell = bs >= 3 && meaning < (Real)0.5;
  const Real sw0 = uc[1];
  const Real dsw = delta ? pp[(size_t)n + c] : pp[(size_t)n + c] - sw0;
  Real sw = isfinite(dsw) ? sw0 + w * dsw : sw0;
  Real sg = sg_cell ? uc[2] : (Real)0;
  if (sg_cell && nvar >= 3) {
    const Real dsg = delta ? pp[2 * (size_t)n + c] : pp[2 * (size_t)n + c] - sg;
    if (isfinite(dsg)) sg += w * dsg;
  }
  sw = fmin(fmax(sw, (Real)0), (Real)1);
  sg = fmin(fmax(sg, (Real)0), (Real)1 - sw);
  uc[1] = sw;
  if (sg_cell) uc[2] = sg;
  // Undersaturated (Rs-primary) cells: dissolved gas moves with the pressure.
  if (bs >= 3 && nvar >= 4 && meaning > (Real)0.5 && meaning < (Real)1.5) {
    const Real rs0 = uc[2];
    const Real drs = delta ? pp[3 * (size_t)n + c] : pp[3 * (size_t)n + c] - rs0;
    if (isfinite(drs)) uc[2] = fmax((Real)0, rs0 + w * drs);
  }
}

}  // namespace

bool PressurePrior::load(const std::string& path, int n_local_cells, int nranks,
                         int rank) {
  enabled = false;
  if (path.empty()) return false;
  if (nranks > 1) {
    if (rank == 0)
      std::printf("  [prior] PRESSUREPRIOR is single-rank only; ignored on %d ranks\n",
                  nranks);
    return false;
  }
  std::ifstream f(path, std::ios::binary);
  if (!f) {
    std::printf("  [prior] cannot open %s; running without a prior\n", path.c_str());
    return false;
  }
  int32_t hdr[2] = {0, 0};
  f.read(reinterpret_cast<char*>(hdr), sizeof hdr);
  nvar = 1;
  if (hdr[0] == -2) {  // multi-variable file: -2, ncell, nt, nvar
    int32_t more[2] = {0, 0};
    f.read(reinterpret_cast<char*>(more), sizeof more);
    hdr[0] = hdr[1];
    hdr[1] = more[0];
    nvar = more[1];
  }
  ncell = hdr[0];
  const int nt = hdr[1];
  if (!f || nt < 1 || ncell != n_local_cells) {
    std::printf("  [prior] %s: %d cells x %d times, simulator has %d cells; "
                "running without a prior\n",
                path.c_str(), ncell, nt, n_local_cells);
    return false;
  }
  if (nvar != 1 && nvar != 3 && nvar != 4) {
    std::printf("  [prior] %s: %d variables per cell; expected 1, 3 or 4\n", path.c_str(), nvar);
    return false;
  }
  t.resize(nt);
  p.resize((size_t)nt * nvar * ncell);
  f.read(reinterpret_cast<char*>(t.data()), sizeof(double) * nt);
  f.read(reinterpret_cast<char*>(p.data()), sizeof(double) * p.size());
  if (!f || !std::is_sorted(t.begin(), t.end())) {
    std::printf("  [prior] %s is truncated or its times are not increasing\n",
                path.c_str());
    return false;
  }
  cudaMalloc(&d_buf, sizeof(Real) * (size_t)nvar * ncell);
  enabled = true;
  std::printf("  [prior] %s prior (%s): %d snapshots over %.1f..%.1f days, "
              "blend %.2f, max |dp| %s\n",
              nvar == 4 ? "pressure + Sw + Sg + Rs"
                        : (nvar == 3 ? "pressure + Sw + Sg" : "pressure"),
              delta ? "delta" : "absolute", nt, t.front(), t.back(), blend,
              max_dp > 0 ? std::to_string(max_dp).c_str() : "unlimited");
  return true;
}

void PressurePrior::apply(Real* u, int bs, double t_target, double t_start,
                          const Real* gas_primary) {
  if (!enabled) return;
  const int nt = (int)t.size();
  const double span = nt > 1 ? (t.back() - t.front()) / (nt - 1) : 1.0;
  if (t_target < t.front() - span || t_target > t.back() + span) return;
  // Linear interpolation in time, constant extrapolation inside one interval.
  const size_t nv = (size_t)nvar * ncell;  // one snapshot: [var][cell]
  auto at = [&](double tt, std::vector<Real>& h) {
    const int k = (int)(std::upper_bound(t.begin(), t.end(), tt) - t.begin());
    if (k <= 0 || nt == 1) {
      for (size_t c = 0; c < nv; ++c) h[c] = (Real)p[c];
    } else if (k >= nt) {
      const double* last = &p[(size_t)(nt - 1) * nv];
      for (size_t c = 0; c < nv; ++c) h[c] = (Real)last[c];
    } else {
      const double a = (tt - t[k - 1]) / (t[k] - t[k - 1]);
      const double* p0 = &p[(size_t)(k - 1) * nv];
      const double* p1 = &p[(size_t)k * nv];
      for (size_t c = 0; c < nv; ++c) h[c] = (Real)((1 - a) * p0[c] + a * p1[c]);
    }
  };
  std::vector<Real> h(nv);
  at(t_target, h);
  const int use_delta = (delta && t_start >= 0.0) ? 1 : 0;
  if (use_delta) {
    std::vector<Real> h0(nv);
    at(t_start, h0);
    for (size_t c = 0; c < nv; ++c) h[c] -= h0[c];
  }
  cudaMemcpy(d_buf, h.data(), sizeof(Real) * nv, cudaMemcpyHostToDevice);
  const int nb = (ncell + 255) / 256;
  k_apply_prior<<<nb, 256>>>(u, bs, ncell, d_buf, (Real)blend, (Real)max_dp,
                             use_delta, nvar, gas_primary);
  ++applied;
}

void PressurePrior::release() {
  if (d_buf) cudaFree(d_buf);
  d_buf = nullptr;
  enabled = false;
}

}  // namespace nvrs
