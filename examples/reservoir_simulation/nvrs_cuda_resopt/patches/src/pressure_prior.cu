// SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES.
// SPDX-License-Identifier: Apache-2.0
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
                              const Real* __restrict__ pp, Real w, Real maxdp) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= n) return;
  const Real p0 = u[(size_t)bs * c];
  Real d = pp[c] - p0;
  if (maxdp > 0) d = fmax(-maxdp, fmin(maxdp, d));
  if (isfinite(d)) u[(size_t)bs * c] = p0 + w * d;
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
  ncell = hdr[0];
  const int nt = hdr[1];
  if (!f || nt < 1 || ncell != n_local_cells) {
    std::printf("  [prior] %s: %d cells x %d times, simulator has %d cells; "
                "running without a prior\n",
                path.c_str(), ncell, nt, n_local_cells);
    return false;
  }
  t.resize(nt);
  p.resize((size_t)nt * ncell);
  f.read(reinterpret_cast<char*>(t.data()), sizeof(double) * nt);
  f.read(reinterpret_cast<char*>(p.data()), sizeof(double) * p.size());
  if (!f || !std::is_sorted(t.begin(), t.end())) {
    std::printf("  [prior] %s is truncated or its times are not increasing\n",
                path.c_str());
    return false;
  }
  cudaMalloc(&d_buf, sizeof(Real) * ncell);
  enabled = true;
  std::printf("  [prior] pressure prior: %d snapshots over %.1f..%.1f days, "
              "blend %.2f, max |dp| %s\n",
              nt, t.front(), t.back(), blend,
              max_dp > 0 ? std::to_string(max_dp).c_str() : "unlimited");
  return true;
}

void PressurePrior::apply(Real* u, int bs, double t_target) {
  if (!enabled) return;
  const int nt = (int)t.size();
  const double span = nt > 1 ? (t.back() - t.front()) / (nt - 1) : 1.0;
  if (t_target < t.front() - span || t_target > t.back() + span) return;
  // Linear interpolation in time, constant extrapolation inside one interval.
  int k = (int)(std::upper_bound(t.begin(), t.end(), t_target) - t.begin());
  std::vector<Real> h(ncell);
  if (k <= 0 || nt == 1) {
    for (int c = 0; c < ncell; ++c) h[c] = (Real)p[c];
  } else if (k >= nt) {
    const double* last = &p[(size_t)(nt - 1) * ncell];
    for (int c = 0; c < ncell; ++c) h[c] = (Real)last[c];
  } else {
    const double a = (t_target - t[k - 1]) / (t[k] - t[k - 1]);
    const double* p0 = &p[(size_t)(k - 1) * ncell];
    const double* p1 = &p[(size_t)k * ncell];
    for (int c = 0; c < ncell; ++c) h[c] = (Real)((1 - a) * p0[c] + a * p1[c]);
  }
  cudaMemcpy(d_buf, h.data(), sizeof(Real) * ncell, cudaMemcpyHostToDevice);
  const int nb = (ncell + 255) / 256;
  k_apply_prior<<<nb, 256>>>(u, bs, ncell, d_buf, (Real)blend, (Real)max_dp);
  ++applied;
}

void PressurePrior::release() {
  if (d_buf) cudaFree(d_buf);
  d_buf = nullptr;
  enabled = false;
}

}  // namespace nvrs
