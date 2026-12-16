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

// Discrete adjoint of the fully implicit black-oil run.  See adjoint.hpp.
#include "adjoint.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

#include "common.hpp"

namespace nvrs {
namespace {

constexpr int kT = 256;
inline int nb(long long n) { return (int)((n + kT - 1) / kT); }

__global__ void k_gather(Real* __restrict__ out, const Real* __restrict__ in,
                         const int* __restrict__ perm, long long n) {
  const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  const int p = perm[k];
  out[k] = p >= 0 ? in[p] : (Real)0;
}
__global__ void k_gather_f(PrecReal* __restrict__ out, const PrecReal* __restrict__ in,
                           const int* __restrict__ perm, long long n) {
  const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  const int p = perm[k];
  out[k] = p >= 0 ? in[p] : (PrecReal)0;
}
// Stage-1 operator for J^T: its pressure-variable rows and columns,
// pT[k] = aT[pmap[k]] (scalar entry (bs*c, bs*c') of J^T).
__global__ void k_ptrans(PrecReal* __restrict__ pT, const Real* __restrict__ aT,
                         const int* __restrict__ pmap, long long n) {
  const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  const int m = pmap[k];
  pT[k] = m >= 0 ? (PrecReal)aT[m] : (PrecReal)0;
}
// Quasi-IMPES for J^T: weights = first row of (D^T)^{-1}, i.e. the first row
// of the transposed stage-2 inverse dT; the pressure operator is the weighted
// combination of J^T's rows, Ap'(c,c') = sum_a w_{c,a} J^T((c,a),(c',0)), whose
// diagonal is 1 by construction, as in the forward CPR.
__global__ void k_qimpes_T(PrecReal* __restrict__ w, const PrecReal* __restrict__ dT,
                           int cells, int bs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cells) return;
  for (int a = 0; a < bs; ++a) w[(size_t)bs * c + a] = dT[(size_t)c * bs * bs + a];
}
__global__ void k_ptrans_w(PrecReal* __restrict__ pT, const Real* __restrict__ aT,
                           const int* __restrict__ pmap3, const int* __restrict__ prow,
                           const PrecReal* __restrict__ w, long long n, int bs) {
  const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  const int c = prow[k];
  double s = 0;
  for (int a = 0; a < bs; ++a) {
    const int m = pmap3[k * bs + a];
    if (m >= 0) s += (double)w[(size_t)bs * c + a] * (double)aT[m];
  }
  pT[k] = (PrecReal)s;
}
__global__ void k_e0_weights(PrecReal* __restrict__ w, int cells, int bs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cells) return;
  for (int a = 0; a < bs; ++a) w[(size_t)bs * c + a] = a == 0 ? (PrecReal)1 : (PrecReal)0;
}
// Transpose-consistent CPR.  NVRS's CPR injects the stage-1 correction into
// unknown slot 0 and restricts with per-cell row weights.  For J^T we solve
//     (J^T T) y = g,   lambda = T y,   T_c = [w_c, e_1, e_2],
// with w_c the forward quasi-IMPES weights (first row of D_c^{-1}).  With row
// weights e_0 the stage-1 operator of J^T T is then exactly Ap^T, the transpose
// of the forward pressure matrix: elliptic, unit diagonal, what AmgX is built
// for.  Stage 2 inverts the diagonal blocks of J^T T.
__global__ void k_right_T(Real* __restrict__ out, const Real* __restrict__ aT,
                          const int* __restrict__ colind, const PrecReal* __restrict__ w,
                          long long nnz, int bs) {
  const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= nnz) return;
  const int col = colind[k];
  if (col % bs != 0) { out[k] = aT[k]; return; }
  const int cc = col / bs;
  double s = 0;
  for (int b = 0; b < bs; ++b) s += (double)aT[k + b] * (double)w[(size_t)bs * cc + b];
  out[k] = (Real)s;
}
__global__ void k_diag_inv(PrecReal* __restrict__ dout, const Real* __restrict__ a,
                           const int* __restrict__ rowptr, const int* __restrict__ dmap,
                           int cells, int bs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cells) return;
  double m[3][6];
  const int off = dmap[c] - rowptr[bs * c];
  for (int i = 0; i < bs; ++i)
    for (int j = 0; j < bs; ++j) {
      m[i][j] = off >= 0 ? (double)a[rowptr[bs * c + i] + off + j] : (i == j ? 1.0 : 0.0);
      m[i][bs + j] = i == j ? 1.0 : 0.0;
    }
  bool ok = true;
  for (int col = 0; col < bs && ok; ++col) {
    int piv = col;
    for (int r = col + 1; r < bs; ++r) if (fabs(m[r][col]) > fabs(m[piv][col])) piv = r;
    if (fabs(m[piv][col]) < 1e-300) { ok = false; break; }
    if (piv != col) for (int j = 0; j < 2 * bs; ++j) { double t = m[col][j]; m[col][j] = m[piv][j]; m[piv][j] = t; }
    const double inv = 1.0 / m[col][col];
    for (int j = 0; j < 2 * bs; ++j) m[col][j] *= inv;
    for (int r = 0; r < bs; ++r) {
      if (r == col) continue;
      const double f = m[r][col];
      for (int j = 0; j < 2 * bs; ++j) m[r][j] -= f * m[col][j];
    }
  }
  PrecReal* o = dout + (size_t)c * bs * bs;
  for (int i = 0; i < bs; ++i)
    for (int j = 0; j < bs; ++j) o[i * bs + j] = ok ? (PrecReal)m[i][bs + j] : (PrecReal)(i == j);
}
// y = A x for the scalar CSR of the system (rowptr/colind), A's values given (2026-12-16 check)
__global__ void k_spmv_chk(double* __restrict__ y, const Real* __restrict__ a, const int* __restrict__ rp,
                           const int* __restrict__ ci, const Real* __restrict__ x, int n) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  double s = 0;
  for (int k = rp[i]; k < rp[i + 1]; ++k) s += (double)a[k] * (double)x[ci[k]];
  y[i] = s;
}
__global__ void k_back_T(Real* __restrict__ lam, const PrecReal* __restrict__ w, int cells,
                         int bs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cells) return;
  Real* y = lam + (size_t)bs * c;
  const Real y0 = y[0];
  y[0] = (Real)w[(size_t)bs * c] * y0;
  for (int a = 1; a < bs; ++a) y[a] += (Real)w[(size_t)bs * c + a] * y0;
}
// The eliminated-well low-rank term of J, U V^T (y += dr_dg (dg_du . x)), for the transposed
// operator J^T T that the adjoint solve applies: V (U^T T).  T is the forward right weight
// per cell (T x)_0 = w_0 x_0, (T x)_a = x_a + w_a x_0, so the reduce row becomes U^T T and the
// apply column V.  Written over the forward entries in place (CUDA graphs hold the address).
__global__ void k_schur_T(WellSchurEntry* __restrict__ out, const WellSchurEntry* __restrict__ in,
                          int ne, const PrecReal* __restrict__ w, int bs, int modes) {
  const int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= ne) return;
  const WellSchurEntry a = in[i];
  WellSchurEntry o = a;
  const int na = bs < 3 ? bs : 3;
  const PrecReal* wc = w + (size_t)bs * a.cell;
  for (int k = 0; k < 9; ++k) { o.dg_du[k] = 0; o.dr_dg[k] = 0; }
  for (int m = 0; m < modes; ++m) {
    double s0 = 0;
    for (int eq = 0; eq < na; ++eq) s0 += (double)a.dr_dg[3 * eq + m] * (double)wc[eq];
    o.dg_du[3 * m] = (Real)s0;
    for (int v = 1; v < na; ++v) o.dg_du[3 * m + v] = a.dr_dg[3 * v + m];
    for (int eq = 0; eq < na; ++eq) o.dr_dg[3 * eq + m] = a.dg_du[3 * m + eq];
  }
  out[i] = o;
}
// inv(D^T) = inv(D)^T, block by block.
__global__ void k_transpose_blocks(PrecReal* __restrict__ out,
                                   const PrecReal* __restrict__ in, int cells, int bs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cells) return;
  const PrecReal* a = in + (size_t)c * bs * bs;
  PrecReal* o = out + (size_t)c * bs * bs;
  for (int i = 0; i < bs; ++i)
    for (int j = 0; j < bs; ++j) o[i * bs + j] = a[j * bs + i];
}
__global__ void k_scale_all(Real* __restrict__ a, long long n, Real f) {
  const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n) a[k] *= f;
}
__global__ void k_scale_idx(Real* __restrict__ a, const int* __restrict__ idx, int n,
                            Real f) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n) a[idx[k]] *= f;
}
// Deterministic dot: one partial per block, summed on the host in order.
__global__ void k_dot_diff(const Real* __restrict__ lam, const Real* __restrict__ b,
                           const Real* __restrict__ b0, long long n,
                           double* __restrict__ part) {
  __shared__ double s[kT];
  const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  s[threadIdx.x] = k < n ? (double)lam[k] * ((double)b[k] - (double)b0[k]) : 0.0;
  __syncthreads();
  for (int st = blockDim.x / 2; st > 0; st >>= 1) {
    if (threadIdx.x < st) s[threadIdx.x] += s[threadIdx.x + st];
    __syncthreads();
  }
  if (threadIdx.x == 0) part[blockIdx.x] = s[0];
}
// carry[c*bs+v] = sum_a dR_{c,a}/du_old_{c,v} * lam_{c,a}; dR = -(b - b0)/h.
__global__ void k_carry(Real* __restrict__ carry, const Real* __restrict__ lam,
                        const Real* __restrict__ b, const Real* __restrict__ b0,
                        const Real* __restrict__ h, int cells, int bs, int v) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cells) return;
  double s = 0;
  for (int a = 0; a < bs; ++a) {
    const size_t i = (size_t)bs * c + a;
    s += (double)lam[i] * (-((double)b[i] - (double)b0[i]));
  }
  carry[(size_t)bs * c + v] = (Real)(s / (double)h[c]);
}
// gas_old (optional, the old-state meaning of the third primary): the old-time accumulation takes
// the saturated branch once the old gas saturation exceeds SG_OLD_SWITCH (assemble_blackoil.cu,
// rsmax_n).  A step of +1e-7 from Sg_old ~ 0 crosses that switch and the quotient becomes a jump
// over h (observed: carry wrong by 2e2..2e4 on the gas column, lambda growing 1e4 per substep).
// The derivative is taken on the branch the forward used: step down when Sg_old is at or below it.
#define SG_OLD_SWITCH ((Real)1e-7)
__global__ void k_perturb_col(Real* __restrict__ u, const Real* __restrict__ base,
                              Real* __restrict__ h, int cells, int bs, int v,
                              const Real* __restrict__ gas_old = nullptr) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cells) return;
  const Real x = base[(size_t)bs * c + v];
  // Saturations and the third primary perturbed absolutely, pressure relatively.
  Real hh = v == 0 ? (Real)1e-6 * fmax((Real)1, fabs(x))
                   : (Real)1e-7 * fmax((Real)1, fabs(x));
  if (gas_old && v == 2 && gas_old[c] < (Real)0.5 && x <= SG_OLD_SWITCH) hh = -hh;
  h[c] = hh;
  u[(size_t)bs * c + v] = x + hh;
}

// Per-cell parameter gradients (NVRS_ADJ_CELLS=1).  prod[c] = sum_a lam_{c,a} (b - b0)_{c,a}:
// the residual change of cell c alone, weighted by its adjoint.  When the perturbed
// parameters touch disjoint cells (one connection per cell in a colour, or a per-cell
// quantity), each cell's change belongs to one parameter, so one assembly serves them all.
__global__ void k_cellprod(double* __restrict__ out, const Real* __restrict__ lam,
                           const Real* __restrict__ b, const Real* __restrict__ b0,
                           int cells, int bs) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cells) return;
  double s = 0;
  for (int a = 0; a < bs; ++a) {
    const size_t i = (size_t)bs * c + a;
    s += (double)lam[i] * ((double)b[i] - (double)b0[i]);
  }
  out[c] = s;
}
// dF/dlog T of each connection pair of one colour: lambda^T dR/dlog T, dR = -(b - b0)/eps.
__global__ void k_pair_acc(double* __restrict__ G, const double* __restrict__ prod,
                           const int* __restrict__ pc, const int* __restrict__ pj,
                           const int* __restrict__ pid, int np, double inv_eps) {
  const int k = blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= np) return;
  G[pid[k]] += -(prod[pc[k]] + prod[pj[k]]) * inv_eps;
}
__global__ void k_cell_acc(double* __restrict__ G, const double* __restrict__ prod, int cells,
                           double inv_eps) {
  const int c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= cells) return;
  G[c] += -prod[c] * inv_eps;
}

// The history arrays the residual reads, in a fixed order; null ones skipped.
void hist_save(const Reservoir& r, int cells, std::vector<double>& out) {
  const Real* arr[4] = {r.rs_cap, r.so_max, r.sg_hy, r.sw_ow_hy};
  out.clear();
  for (const Real* a : arr) {
    if (!a) continue;
    const size_t o = out.size();
    out.resize(o + cells);
    cudaMemcpy(out.data() + o, a, sizeof(Real) * cells, cudaMemcpyDeviceToHost);
  }
}
void hist_load(Reservoir& r, int cells, const std::vector<double>& in) {
  Real* arr[4] = {r.rs_cap, r.so_max, r.sg_hy, r.sw_ow_hy};
  size_t o = 0;
  for (Real* a : arr) {
    if (!a) continue;
    if (o + cells > in.size()) return;
    cudaMemcpy(a, in.data() + o, sizeof(Real) * cells, cudaMemcpyHostToDevice);
    o += cells;
  }
}

double host_sum(const std::vector<double>& p) {
  double s = 0;
  for (double x : p) s += x;
  return s;
}

}  // namespace

void Adjoint::init(const Reservoir& r, const DeviceLinearSystem& sys,
                   const std::vector<int>& cell_layer, int nranks, int rank) {
  enabled = false;
  if (nranks > 1) {
    if (rank == 0) std::printf("  [adjoint] one rank only; ADJOINT ignored on %d ranks\n", nranks);
    return;
  }
  if (!(r.use_conn_list && r.conn_ptr)) {
    if (rank == 0) std::printf("  [adjoint] needs a connection-list grid (corner point); ignored\n");
    return;
  }
  bs = sys.bs;
  cells = sys.cells;
  n = sys.n;
  layer = cell_layer;
  layer.resize(cells, -1);
  nlayers = 0;
  for (int l : layer) nlayers = std::max(nlayers, l + 1);
  enabled = true;
  hist_save(r, cells, hist0);
  if (rank == 0)
    std::printf("  [adjoint] recording the trajectory: %d cells, %d layers, objective = "
                "time-averaged well-block pressure; parameters: log multipliers of in-layer "
                "transmissibility and pore volume per layer (%d)\n",
                cells, nlayers, 2 * nlayers);
}

void Adjoint::record(const Reservoir& r, double t0, double dt) {
  if (!enabled) return;
  // A retried report step discards substeps already recorded past t0.
  while (!rec.empty() && rec.back().t0 >= t0 - 1e-12) rec.pop_back();
  AdjRecord a;
  a.t0 = t0;
  a.dt = dt;
  a.sched = cur_sched;
  a.u.resize(n);
  a.uo.resize(n);
  cudaMemcpy(a.u.data(), r.u, sizeof(Real) * n, cudaMemcpyDeviceToHost);
  cudaMemcpy(a.uo.data(), r.u_old, sizeof(Real) * n, cudaMemcpyDeviceToHost);
  if (r.gas_primary) {
    a.gp.resize(cells);
    a.gpo.resize(cells);
    cudaMemcpy(a.gp.data(), r.gas_primary, sizeof(Real) * cells, cudaMemcpyDeviceToHost);
    cudaMemcpy(a.gpo.data(), r.gas_primary_old, sizeof(Real) * cells, cudaMemcpyDeviceToHost);
  }
  std::vector<WellCell> w(cells);
  cudaMemcpy(w.data(), r.wellcells, sizeof(WellCell) * cells, cudaMemcpyDeviceToHost);
  for (int c = 0; c < cells; ++c)
    if (w[c].is_inj || w[c].is_prod) {
      a.wcell.push_back(c);
      a.wval.push_back(w[c]);
    }
  if (r.well_schur && r.well_schur_enabled && r.well_schur_count > 0) {
    a.schur.resize(r.well_schur_count);
    cudaMemcpy(a.schur.data(), r.well_schur, sizeof(WellSchurEntry) * r.well_schur_count,
               cudaMemcpyDeviceToHost);
    a.schur_groups = r.well_schur_groups;
  }
  hist_save(r, cells, a.hist);
  rec.push_back(std::move(a));
}

void Adjoint::prepare_objective() {
  t_total = 0;
  objective = 0;
  for (const AdjRecord& a : rec) t_total += a.dt;
  dF.assign(rec.size(), {});
  if (const char* nv = std::getenv("NVRS_ADJ_NPV"); nv && *nv) {
    // Field cash flow: evaluated, with its dF/du, inside the backward pass (2026-12-16).
    objective_name = "field NPV sum dt (1+r)^(-t/365) (po Qo + pg Qg - cwp Qw - cwi Qinj)";
    return;
  }
  if (const char* wo = std::getenv("NVRS_ADJ_WELLOBS"); wo && *wo) {
    // Well-data misfit: evaluated, with its dF/du, inside the backward pass at each
    // observed substep (it needs the completion rates, which need assemblies).
    objective_name = "well-data misfit 1/2 sum ((y - d)/sigma)^2 (WOPR WWPR WGPR WWCT WGOR)";
    return;
  }
  const char* obs_path = std::getenv("NVRS_ADJ_OBS");
  if (obs_path && *obs_path) {
    std::ifstream f(obs_path);
    struct Ob { double t; int c; double v, sig; };
    std::vector<Ob> obs;
    double t, v, sg;
    int c;
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#') continue;
      if (std::sscanf(line.c_str(), "%lf %d %lf %lf", &t, &c, &v, &sg) == 4 && c >= 0 &&
          c < cells && sg > 0)
        obs.push_back({t, c, v, sg});
    }
    long long used = 0;
    for (size_t s = 0; s < rec.size(); ++s) {
      const double te = rec[s].t0 + rec[s].dt;
      for (const Ob& o : obs) {
        if (std::fabs(te - o.t) > 1e-6 * std::max(1.0, std::fabs(o.t))) continue;
        const double r = (rec[s].u[(size_t)bs * o.c] - o.v) / o.sig;
        objective += 0.5 * r * r;
        dF[s].push_back({bs * o.c, r / o.sig});
        ++used;
      }
    }
    objective_name = "data misfit 1/2 sum ((p - d)/sigma)^2 (" + std::to_string(used) +
                     " of " + std::to_string(obs.size()) + " observations matched)";
    return;
  }
  for (size_t s = 0; s < rec.size(); ++s) {
    const AdjRecord& a = rec[s];
    if (a.wcell.empty()) continue;
    double sum = 0;
    for (int c : a.wcell) sum += a.u[(size_t)bs * c];
    objective += a.dt * sum / (double)a.wcell.size() / t_total;
    const double w = a.dt / (t_total * (double)a.wcell.size());
    for (int c : a.wcell) dF[s].push_back({bs * c, w});
  }
  objective_name = "time-averaged well-block pressure [psi]";
}

void Adjoint::backward(Reservoir& r, DeviceLinearSystem& sys, CprSolver& solver,
                       const std::string& out_dir, int rank) {
  if (!enabled || rec.empty()) return;
  if (std::getenv("NVRS_ADJ_SKIPBACK") && std::getenv("NVRS_ADJ_SKIPBACK")[0] == '1') return;
  const auto t_begin = std::chrono::steady_clock::now();
  const long long nnz = sys.nnz, pnnz = sys.pnnz;

  prepare_objective();

  // --- transpose maps (structurally symmetric pattern) ------------------------
  std::vector<int> rp(n + 1), ci(nnz);
  cudaMemcpy(rp.data(), sys.rowptr, sizeof(int) * (n + 1), cudaMemcpyDeviceToHost);
  cudaMemcpy(ci.data(), sys.colind, sizeof(int) * nnz, cudaMemcpyDeviceToHost);
  std::vector<int> perm(nnz, -1);
  long long missing = 0;
  {
    std::vector<std::unordered_map<int, int>> pos(n);
    for (int row = 0; row < n; ++row)
      for (int k = rp[row]; k < rp[row + 1]; ++k) pos[row][ci[k]] = k;
    for (int row = 0; row < n; ++row)
      for (int k = rp[row]; k < rp[row + 1]; ++k) {
        const int col = ci[k];
        if (col < 0 || col >= n) { ++missing; continue; }
        auto it = pos[col].find(row);
        if (it == pos[col].end()) ++missing;
        else perm[k] = it->second;
      }
  }
  std::vector<int> prp(cells + 1), pci(pnnz), pperm(pnnz, -1);
  cudaMemcpy(prp.data(), sys.prowptr, sizeof(int) * (cells + 1), cudaMemcpyDeviceToHost);
  cudaMemcpy(pci.data(), sys.pcolind, sizeof(int) * pnnz, cudaMemcpyDeviceToHost);
  {
    std::vector<std::unordered_map<int, int>> pos(cells);
    for (int row = 0; row < cells; ++row)
      for (int k = prp[row]; k < prp[row + 1]; ++k) pos[row][pci[k]] = k;
    for (int row = 0; row < cells; ++row)
      for (int k = prp[row]; k < prp[row + 1]; ++k) {
        const int col = pci[k];
        if (col < 0 || col >= cells) continue;
        auto it = pos[col].find(row);
        if (it != pos[col].end()) pperm[k] = it->second;
      }
  }
  // The forward CPR restricts with quasi-IMPES weights W built for J; for J^T
  // those do not match any pressure operator we can form, and every transposed
  // solve stalled at the iteration limit.  For J^T we restrict with the
  // pressure-variable rows instead (weights e0) and give AMG the matching
  // operator: the pressure rows and columns of J^T itself.
  std::vector<int> pmap(pnnz, -1);
  for (int c = 0; c < cells; ++c) {
    const int row = bs * c;
    for (int k = prp[c]; k < prp[c + 1]; ++k) {
      const int cc = pci[k];
      if (cc < 0 || cc >= cells) continue;
      for (int q = rp[row]; q < rp[row + 1]; ++q)
        if (ci[q] == bs * cc) { pmap[k] = q; break; }
    }
  }
  std::vector<int> pmap3((size_t)pnnz * bs, -1), prow(pnnz, 0);
  for (int c = 0; c < cells; ++c)
    for (int k = prp[c]; k < prp[c + 1]; ++k) {
      prow[k] = c;
      const int cc = pci[k];
      if (cc < 0 || cc >= cells) continue;
      for (int a = 0; a < bs; ++a) {
        const int row = bs * c + a;
        for (int q = rp[row]; q < rp[row + 1]; ++q)
          if (ci[q] == bs * cc) { pmap3[(size_t)k * bs + a] = q; break; }
      }
    }
  std::vector<int> dmap(cells, -1);
  for (int c = 0; c < cells; ++c)
    for (int q = rp[bs * c]; q < rp[bs * c + 1]; ++q)
      if (ci[q] == bs * c) { dmap[c] = q; break; }
  int* d_dmap = nullptr;
  Real* d_aP = nullptr;
  cudaMalloc(&d_dmap, sizeof(int) * cells);
  cudaMemcpy(d_dmap, dmap.data(), sizeof(int) * cells, cudaMemcpyHostToDevice);
  cudaMalloc(&d_aP, sizeof(Real) * nnz);
  int *d_pmap3 = nullptr, *d_prow = nullptr;
  cudaMalloc(&d_pmap3, sizeof(int) * (size_t)pnnz * bs);
  cudaMalloc(&d_prow, sizeof(int) * pnnz);
  cudaMemcpy(d_pmap3, pmap3.data(), sizeof(int) * (size_t)pnnz * bs, cudaMemcpyHostToDevice);
  cudaMemcpy(d_prow, prow.data(), sizeof(int) * pnnz, cudaMemcpyHostToDevice);
  int* d_pmap = nullptr;
  PrecReal* d_wT = nullptr;
  cudaMalloc(&d_pmap, sizeof(int) * pnnz);
  cudaMemcpy(d_pmap, pmap.data(), sizeof(int) * pnnz, cudaMemcpyHostToDevice);
  cudaMalloc(&d_wT, sizeof(PrecReal) * (size_t)cells * bs);
  k_e0_weights<<<nb(cells), kT>>>(d_wT, cells, bs);
  int *d_perm = nullptr, *d_pperm = nullptr;
  Real* d_aT = nullptr;
  PrecReal *d_pT = nullptr, *d_dT = nullptr;
  cudaMalloc(&d_perm, sizeof(int) * nnz);
  cudaMalloc(&d_pperm, sizeof(int) * pnnz);
  cudaMalloc(&d_aT, sizeof(Real) * nnz);
  cudaMalloc(&d_pT, sizeof(PrecReal) * pnnz);
  cudaMalloc(&d_dT, sizeof(PrecReal) * (size_t)cells * bs * bs);
  Real* bk_a = nullptr;
  PrecReal *bk_p = nullptr, *bk_d = nullptr, *bk_w = nullptr;
  WellSchurEntry* bk_ws = nullptr;
  int bk_ws_n = 0;
  cudaMalloc(&bk_a, sizeof(Real) * nnz);
  cudaMalloc(&bk_p, sizeof(PrecReal) * pnnz);
  cudaMalloc(&bk_d, sizeof(PrecReal) * (size_t)cells * bs * bs);
  cudaMalloc(&bk_w, sizeof(PrecReal) * (size_t)cells * bs);
  cudaMemcpy(d_perm, perm.data(), sizeof(int) * nnz, cudaMemcpyHostToDevice);
  cudaMemcpy(d_pperm, pperm.data(), sizeof(int) * pnnz, cudaMemcpyHostToDevice);

  // --- parameter groups ---------------------------------------------------------
  int nconn = 0;
  cudaMemcpy(&nconn, r.conn_ptr + cells, sizeof(int), cudaMemcpyDeviceToHost);
  std::vector<int> cptr(cells + 1), cnbr(nconn);
  cudaMemcpy(cptr.data(), r.conn_ptr, sizeof(int) * (cells + 1), cudaMemcpyDeviceToHost);
  cudaMemcpy(cnbr.data(), r.conn_nbr, sizeof(int) * nconn, cudaMemcpyDeviceToHost);
  std::vector<std::vector<int>> tconn(nlayers), lcell(nlayers);
  for (int c = 0; c < cells; ++c) {
    const int l = layer[c];
    if (l < 0) continue;
    lcell[l].push_back(c);
    for (int m = cptr[c]; m < cptr[c + 1]; ++m) {
      const int j = cnbr[m];
      if (j >= 0 && j < cells && layer[j] == l) tconn[l].push_back(m);
    }
  }
  std::vector<int*> d_tconn(nlayers, nullptr), d_lcell(nlayers, nullptr);
  for (int l = 0; l < nlayers; ++l) {
    if (!tconn[l].empty()) {
      cudaMalloc(&d_tconn[l], sizeof(int) * tconn[l].size());
      cudaMemcpy(d_tconn[l], tconn[l].data(), sizeof(int) * tconn[l].size(), cudaMemcpyHostToDevice);
    }
    if (!lcell[l].empty()) {
      cudaMalloc(&d_lcell[l], sizeof(int) * lcell[l].size());
      cudaMemcpy(d_lcell[l], lcell[l].data(), sizeof(int) * lcell[l].size(), cudaMemcpyHostToDevice);
    }
  }
  const Real eps_m = (Real)1e-4;  // residual is linear in T and PV: exact to roundoff

  // --- device scratch -----------------------------------------------------------------
  const int nbn = nb(n);
  Real *d_lam = nullptr, *d_b0 = nullptr, *d_carry = nullptr, *d_uo0 = nullptr,
       *d_h = nullptr, *d_rhs = nullptr;
  double* d_part = nullptr;
  cudaMalloc(&d_lam, sizeof(Real) * sys.n_ext);
  cudaMalloc(&d_b0, sizeof(Real) * n);
  cudaMalloc(&d_carry, sizeof(Real) * n);
  cudaMalloc(&d_uo0, sizeof(Real) * n);
  cudaMalloc(&d_h, sizeof(Real) * cells);
  cudaMalloc(&d_rhs, sizeof(Real) * n);
  cudaMalloc(&d_part, sizeof(double) * nbn);
  cudaMemset(d_carry, 0, sizeof(Real) * n);
  std::vector<double> part(nbn);
  auto dot_diff = [&](const Real* b) {
    k_dot_diff<<<nbn, kT>>>(d_lam, b, d_b0, n, d_part);
    cudaMemcpy(part.data(), d_part, sizeof(double) * nbn, cudaMemcpyDeviceToHost);
    return host_sum(part);
  };

  std::vector<double> gT(nlayers, 0.0), gPV(nlayers, 0.0);
  std::vector<WellCell> wfull(cells);

  // --- per-cell parameters (NVRS_ADJ_CELLS=1) ------------------------------------------
  // Connection pairs (c < j, both directed entries) coloured so that no two pairs of a
  // colour share a cell (greedy edge colouring); then one assembly per colour gives
  // dF/dlog T of every pair, one assembly dF/dlog WI of every completion and one
  // dF/dlog PV of every cell.  The per-layer groups are skipped unless NVRS_ADJ_LAYERS=1.
  const bool cells_mode = std::getenv("NVRS_ADJ_CELLS") && std::getenv("NVRS_ADJ_CELLS")[0] == '1';
  const bool layers_mode = !cells_mode ||
                           (std::getenv("NVRS_ADJ_LAYERS") && std::getenv("NVRS_ADJ_LAYERS")[0] == '1');
  std::vector<int> pair_c, pair_j;
  std::vector<std::vector<int>> col_dir, col_pc, col_pj, col_pid;  // per colour
  if (cells_mode) {
    std::vector<std::vector<int>> used(cells);  // colours taken at each cell
    for (int c = 0; c < cells; ++c)
      for (int m = cptr[c]; m < cptr[c + 1]; ++m) {
        const int j = cnbr[m];
        if (j <= c || j >= cells) continue;
        int mm = -1;
        for (int q = cptr[j]; q < cptr[j + 1]; ++q)
          if (cnbr[q] == c) { mm = q; break; }
        const int pid = (int)pair_c.size();
        pair_c.push_back(c);
        pair_j.push_back(j);
        int col = 0;
        while (std::find(used[c].begin(), used[c].end(), col) != used[c].end() ||
               std::find(used[j].begin(), used[j].end(), col) != used[j].end()) ++col;
        used[c].push_back(col);
        used[j].push_back(col);
        if ((int)col_dir.size() <= col) {
          col_dir.resize(col + 1); col_pc.resize(col + 1); col_pj.resize(col + 1); col_pid.resize(col + 1);
        }
        col_dir[col].push_back(m);
        if (mm >= 0) col_dir[col].push_back(mm);
        col_pc[col].push_back(c);
        col_pj[col].push_back(j);
        col_pid[col].push_back(pid);
      }
    if (rank == 0)
      std::printf("  [adjoint] per-cell gradients: %zu connection pairs in %zu colours, %d cells\n",
                  pair_c.size(), col_dir.size(), cells);
  }
  const int ncol = (int)col_dir.size();
  std::vector<int*> d_cdir(ncol, nullptr), d_cpc(ncol, nullptr), d_cpj(ncol, nullptr), d_cpid(ncol, nullptr);
  auto up_int = [](const std::vector<int>& v) {
    int* p = nullptr;
    cudaMalloc(&p, sizeof(int) * std::max<size_t>(1, v.size()));
    if (!v.empty()) cudaMemcpy(p, v.data(), sizeof(int) * v.size(), cudaMemcpyHostToDevice);
    return p;
  };
  for (int k = 0; k < ncol; ++k) {
    d_cdir[k] = up_int(col_dir[k]);
    d_cpc[k] = up_int(col_pc[k]);
    d_cpj[k] = up_int(col_pj[k]);
    d_cpid[k] = up_int(col_pid[k]);
  }
  double *d_prod = nullptr, *d_Gpair = nullptr, *d_Gwi = nullptr, *d_Gpv = nullptr;
  if (cells_mode) {
    cudaMalloc(&d_prod, sizeof(double) * cells);
    cudaMalloc(&d_Gpair, sizeof(double) * std::max<size_t>(1, pair_c.size()));
    cudaMalloc(&d_Gwi, sizeof(double) * cells);
    cudaMalloc(&d_Gpv, sizeof(double) * cells);
    cudaMemset(d_Gpair, 0, sizeof(double) * std::max<size_t>(1, pair_c.size()));
    cudaMemset(d_Gwi, 0, sizeof(double) * cells);
    cudaMemset(d_Gpv, 0, sizeof(double) * cells);
  }
  std::vector<double> Gwi_direct(cells_mode ? cells : 0, 0.0);  // dF/dlog WI through the rates in F

  // --- well-data objective (NVRS_ADJ_WELLOBS=<file>) -----------------------------------
  // Lines:  W <id> <n> <cell_1> .. <cell_n>        a well and its completion cells (local)
  //         O <t_days> <id> <kind> <value> <sigma>  kind 0 WOPR 1 WWPR 2 WGPR 3 WWCT 4 WGOR
  //         S <kind> <factor>                      simulator unit -> observation unit
  // y is evaluated from the completion rates at the substep ending at t: a producer's
  // completion adds its surface rates to its cell's residual (R_oil += q_o, ...), so the
  // residual change under WI -> (1 + eps) WI is eps q exactly, and its change under a
  // state perturbation gives dq/du.  Injector data (WBHP) are not in this objective.
  struct WObs { double t; int well, kind; double val, sig; };
  std::vector<std::vector<int>> wobs_cells;
  std::vector<WObs> wobs;
  double wscale[5] = {1, 1, 1, 1, 1};
  const char* wobs_path = std::getenv("NVRS_ADJ_WELLOBS");
  const bool wobs_mode = wobs_path && *wobs_path;
  if (wobs_mode) {
    std::ifstream f(wobs_path);
    std::string line;
    while (std::getline(f, line)) {
      if (line.empty() || line[0] == '#') continue;
      std::istringstream is(line);
      std::string tag;
      is >> tag;
      if (tag == "W") {
        int id, nc;
        is >> id >> nc;
        if (id < 0) continue;
        if ((int)wobs_cells.size() <= id) wobs_cells.resize(id + 1);
        for (int q = 0; q < nc; ++q) {
          int c;
          is >> c;
          if (c >= 0 && c < cells) wobs_cells[id].push_back(c);
        }
      } else if (tag == "O") {
        WObs o;
        is >> o.t >> o.well >> o.kind >> o.val >> o.sig;
        if (is && o.sig > 0 && o.kind >= 0 && o.kind < 5) wobs.push_back(o);
      } else if (tag == "S") {
        int k;
        double fct;
        is >> k >> fct;
        if (is && k >= 0 && k < 5) wscale[k] = fct;
      }
    }
    if (rank == 0)
      std::printf("  [adjoint] well-data objective: %zu observations on %zu wells from %s\n",
                  wobs.size(), wobs_cells.size(), wobs_path);
  }
  std::vector<double> wobs_sim(wobs.size(), std::nan(""));
  Real* d_ub = nullptr;
  cudaMalloc(&d_ub, sizeof(Real) * n);
  const Real eps_w = (Real)1e-4;  // residual is linear in WI: exact to roundoff
  std::vector<Real> hb_a(n), hb_b(n);
  std::vector<WellCell> wscaled(cells);
  // Upload the record's wells with producer/injector WI scaled by f (1 = as recorded).
  auto upload_wells = [&](Real f) {
    if (f == (Real)1) {
      cudaMemcpy(r.wellcells, wfull.data(), sizeof(WellCell) * cells, cudaMemcpyHostToDevice);
      return;
    }
    wscaled = wfull;
    for (auto& w : wscaled)
      if (w.is_prod || w.is_inj) w.wi *= f;
    cudaMemcpy(r.wellcells, wscaled.data(), sizeof(WellCell) * cells, cudaMemcpyHostToDevice);
  };
  // Completion surface rates q (cells x bs, production positive) at the current r.u.
  auto completion_rates = [&](std::vector<double>& q, const std::vector<int>& cl) {
    r.assembly_pvt_ready = 0;
    assemble_blackoil(r, sys);
    cudaMemcpy(hb_a.data(), sys.b, sizeof(Real) * n, cudaMemcpyDeviceToHost);
    upload_wells(1 + eps_w);
    r.assembly_pvt_ready = 0;
    assemble_blackoil(r, sys);
    cudaMemcpy(hb_b.data(), sys.b, sizeof(Real) * n, cudaMemcpyDeviceToHost);
    upload_wells(1);
    for (int c : cl)
      for (int k = 0; k < bs; ++k) {
        const size_t i = (size_t)bs * c + k;
        q[i] = -((double)hb_b[i] - (double)hb_a[i]) / (double)eps_w;  // b = -R
      }
  };
  // --- field NPV objective and well-control gradients (2026-12-16) ----------------------
  const char* npv_env = std::getenv("NVRS_ADJ_NPV");
  const bool npv_mode = npv_env && *npv_env;
  double npv_v[8] = {0, 0, 0, 0, 0, 0.158987294928, 0.0283168466, 0.158987294928};
  if (npv_mode) {
    std::string t(npv_env);
    std::replace(t.begin(), t.end(), ',', ' ');
    std::istringstream is(t);
    for (int k = 0; k < 8 && (is >> npv_v[k]); ++k) {}
  }
  // per surface unit of the simulator: oil, water, gas (the completion-rate order), injection
  const double coef[3] = {npv_v[0] * npv_v[5], -npv_v[2] * npv_v[7], npv_v[1] * npv_v[6]};
  const double cinj = npv_v[3] * npv_v[7];
  auto cash_of = [&](const std::vector<double>& q, const std::vector<int>& cl) {
    double v = 0;
    for (int c : cl)
      for (int k = 0; k < bs && k < 3; ++k) v += coef[k] * q[(size_t)bs * c + k];
    return v;
  };
  std::vector<std::string> ctrl_wells;
  if (const char* ce = std::getenv("NVRS_ADJ_CTRL"); ce && *ce) {
    std::string t(ce);
    std::replace(t.begin(), t.end(), ',', ' ');
    std::istringstream is(t);
    for (std::string w; is >> w;) ctrl_wells.push_back(w);
  }
  // NVRS_ADJ_OBJONLY=1: the objective alone, no transposed solves (finite-difference runs)
  const bool obj_only = std::getenv("NVRS_ADJ_OBJONLY") && std::getenv("NVRS_ADJ_OBJONLY")[0] == '1';
  const double eps_c = std::getenv("NVRS_ADJ_CTRL_EPS") ? std::atof(std::getenv("NVRS_ADJ_CTRL_EPS")) : 1e-3;
  struct CtrlOut { int s, sched; double t0, dt; int well; double direct, total; };
  std::vector<CtrlOut> ctrl_out;
  long long ctrl_skipped = 0;
  auto restore_schur = [&](const AdjRecord& a) {
    if (r.well_schur && r.well_schur_enabled) {
      const int ns = std::min((int)a.schur.size(), r.well_schur_capacity);
      if (ns > 0)
        cudaMemcpy(r.well_schur, a.schur.data(), sizeof(WellSchurEntry) * ns, cudaMemcpyHostToDevice);
      r.well_schur_count = ns;
      r.well_schur_groups = ns > 0 ? a.schur_groups : 0;
    }
  };
  if (rank == 0 && npv_mode)
    std::printf("  [adjoint] NPV objective: po %.6g pg %.6g cwp %.6g cwi %.6g r %.4g; units %.6g %.6g %.6g\n",
                npv_v[0], npv_v[1], npv_v[2], npv_v[3], npv_v[4], npv_v[5], npv_v[6], npv_v[7]);
  if (rank == 0 && !ctrl_wells.empty())
    std::printf("  [adjoint] control gradients for %zu well(s), eps %.1e%s\n", ctrl_wells.size(), eps_c,
                well_update ? "" : " -- no well-update hook, skipped");

  long long n_obs_used = 0;
  const Real tol_save = (Real)1e-4;
  solver.set_tolerance((Real)1e-7);
  const int maxit_save = solver.max_iters();
  solver.set_max_iters(1500);
  long long lin_iters = 0, nsolves = 0, notconv = 0;
  double res_max = 0, res_sum = 0, lam_norm_max = 0;

  const bool no_transpose = std::getenv("NVRS_ADJ_NOTRANSPOSE") &&
                            std::getenv("NVRS_ADJ_NOTRANSPOSE")[0] == '1';
  int s_stop = 0;
  if (const char* e = std::getenv("NVRS_ADJ_STEPS"))
    s_stop = std::max(0, (int)rec.size() - std::atoi(e));
  for (int s = (int)rec.size() - 1; s >= s_stop; --s) {
    const AdjRecord& a = rec[s];
    // state: start state first (refresh_pvt reads it), then the converged one
    cudaMemcpy(r.u, a.uo.data(), sizeof(Real) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(r.u_old, a.uo.data(), sizeof(Real) * n, cudaMemcpyHostToDevice);
    if (r.gas_primary && !a.gp.empty()) {
      cudaMemcpy(r.gas_primary_old, a.gpo.data(), sizeof(Real) * cells, cudaMemcpyHostToDevice);
      cudaMemcpy(r.gas_primary, a.gpo.data(), sizeof(Real) * cells, cudaMemcpyHostToDevice);
    }
    std::fill(wfull.begin(), wfull.end(), WellCell{});
    for (size_t q = 0; q < a.wcell.size(); ++q) wfull[a.wcell[q]] = a.wval[q];
    cudaMemcpy(r.wellcells, wfull.data(), sizeof(WellCell) * cells, cudaMemcpyHostToDevice);
    if (r.well_schur && r.well_schur_enabled) {  // this substep's well coupling, not the last one's
      const int ns = std::min((int)a.schur.size(), r.well_schur_capacity);
      if (ns > 0)
        cudaMemcpy(r.well_schur, a.schur.data(), sizeof(WellSchurEntry) * ns, cudaMemcpyHostToDevice);
      r.well_schur_count = ns;
      r.well_schur_groups = ns > 0 ? a.schur_groups : 0;
    }
    r.dt = (Real)a.dt;
    hist_load(r, cells, s > 0 ? rec[s - 1].hist : hist0);
    r.assembly_pvt_ready = 0;
    refresh_pvt(r);
    cudaMemcpy(r.u, a.u.data(), sizeof(Real) * n, cudaMemcpyHostToDevice);
    if (r.gas_primary && !a.gp.empty())
      cudaMemcpy(r.gas_primary, a.gp.data(), sizeof(Real) * cells, cudaMemcpyHostToDevice);

    // Well-data objective at this substep and its dF/du (before the base assembly:
    // these assemblies overwrite the system).
    std::vector<std::pair<int, double>> dFw;
    if (wobs_mode) {
      const double te = a.t0 + a.dt;
      std::vector<int> here;
      for (size_t o = 0; o < wobs.size(); ++o)
        if (wobs[o].well < (int)wobs_cells.size() &&
            std::fabs(te - wobs[o].t) <= 1e-6 * std::max(1.0, std::fabs(wobs[o].t)))
          here.push_back((int)o);
      if (!here.empty()) {
        std::vector<int> cl;
        for (int o : here)
          for (int c : wobs_cells[wobs[o].well]) cl.push_back(c);
        std::sort(cl.begin(), cl.end());
        cl.erase(std::unique(cl.begin(), cl.end()), cl.end());
        std::vector<double> q0((size_t)n, 0.0), qv((size_t)n, 0.0), dq((size_t)n * bs, 0.0);
        std::vector<Real> hh(cells);
        completion_rates(q0, cl);
        cudaMemcpy(d_ub, a.u.data(), sizeof(Real) * n, cudaMemcpyHostToDevice);
        for (int v = 0; v < bs; ++v) {
          k_perturb_col<<<nb(cells), kT>>>(r.u, d_ub, d_h, cells, bs, v);
          completion_rates(qv, cl);
          cudaMemcpy(hh.data(), d_h, sizeof(Real) * cells, cudaMemcpyDeviceToHost);
          for (int c : cl)
            for (int k = 0; k < bs; ++k) {
              const size_t i = (size_t)bs * c + k;
              dq[i * bs + v] = (qv[i] - q0[i]) / (double)hh[c];
            }
          cudaMemcpy(r.u, d_ub, sizeof(Real) * n, cudaMemcpyDeviceToDevice);
        }
        std::unordered_map<int, double> acc;
        for (int o : here) {
          const WObs& ob = wobs[o];
          double Q[3] = {0, 0, 0};
          for (int c : wobs_cells[ob.well])
            for (int k = 0; k < bs && k < 3; ++k) Q[k] += q0[(size_t)bs * c + k];
          const double fl = 1.0 / wscale[0];  // 1 observation unit per day, the ratio floor
          double y = 0, dy[3] = {0, 0, 0};
          switch (ob.kind) {
            case 0: y = Q[0]; dy[0] = 1; break;
            case 1: y = Q[1]; dy[1] = 1; break;
            case 2: y = Q[2]; dy[2] = 1; break;
            case 3: {
              const double L = Q[0] + Q[1];
              if (L > fl) { y = Q[1] / L; dy[0] = -Q[1] / (L * L); dy[1] = Q[0] / (L * L); }
              else { y = Q[1] / fl; dy[1] = 1 / fl; }
              break;
            }
            default: {
              if (Q[0] > fl) { y = Q[2] / Q[0]; dy[0] = -Q[2] / (Q[0] * Q[0]); dy[2] = 1 / Q[0]; }
              else { y = Q[2] / fl; dy[2] = 1 / fl; }
            }
          }
          y *= wscale[ob.kind];
          for (double& v : dy) v *= wscale[ob.kind];
          wobs_sim[o] = y;
          const double rr = (y - ob.val) / ob.sig;
          objective += 0.5 * rr * rr;
          const double g = rr / ob.sig;  // dF/dy
          ++n_obs_used;
          for (int c : wobs_cells[ob.well]) {
            double gq = 0;
            for (int k = 0; k < bs && k < 3; ++k) gq += dy[k] * q0[(size_t)bs * c + k];
            if (cells_mode) Gwi_direct[c] += g * gq;  // q is proportional to WI
            for (int v = 0; v < bs; ++v) {
              double sv = 0;
              for (int k = 0; k < bs && k < 3; ++k) sv += dy[k] * dq[((size_t)bs * c + k) * bs + v];
              if (sv != 0) acc[bs * c + v] += g * sv;
            }
          }
        }
        dFw.assign(acc.begin(), acc.end());
        r.assembly_pvt_ready = 0;
      }
    }

    // Field NPV at this substep and its dF/du (before the base assembly, as above).
    // Producer completion rates at fixed wells give the frozen-well part; wells on a rate
    // target also move their eliminated BHP g with the state (WELLSCHUR entries carry
    // dg/du), so dF/du += (dF/dg) dg/du with dF/dg from one assembly with every producer
    // completion's pwf shifted.
    const double wdt = a.dt * std::pow(1.0 + npv_v[4], -(a.t0 + a.dt) / 365.0);
    std::vector<std::pair<int, double>> dFn;
    if (npv_mode) {
      std::vector<int> cl;
      double qinj = 0;
      for (int c = 0; c < cells; ++c) {
        if (wfull[c].is_prod) cl.push_back(c);
        if (wfull[c].is_inj) qinj += (double)wfull[c].qw_inj;
      }
      std::vector<double> q0((size_t)n, 0.0), qv((size_t)n, 0.0);
      std::vector<Real> hh(cells);
      completion_rates(q0, cl);
      objective += wdt * (cash_of(q0, cl) - cinj * qinj);
      if (obj_only) continue;
      std::unordered_map<int, double> acc;
      cudaMemcpy(d_ub, a.u.data(), sizeof(Real) * n, cudaMemcpyHostToDevice);
      for (int v = 0; v < bs; ++v) {
        k_perturb_col<<<nb(cells), kT>>>(r.u, d_ub, d_h, cells, bs, v);
        completion_rates(qv, cl);
        cudaMemcpy(hh.data(), d_h, sizeof(Real) * cells, cudaMemcpyDeviceToHost);
        for (int c : cl) {
          double sv = 0;
          for (int k = 0; k < bs && k < 3; ++k) {
            const size_t i = (size_t)bs * c + k;
            sv += coef[k] * (qv[i] - q0[i]);
          }
          if (sv != 0) acc[bs * c + v] += wdt * sv / (double)hh[c];
        }
        cudaMemcpy(r.u, d_ub, sizeof(Real) * n, cudaMemcpyDeviceToDevice);
      }
      if (!a.schur.empty() && !(std::getenv("NVRS_ADJ_NOGDU") && std::getenv("NVRS_ADJ_NOGDU")[0] == '1')) {
        std::unordered_map<int, int> grp;
        for (const auto& e : a.schur) grp[e.cell] = e.group;
        const double dpw = 1.0;  // psi; the rates are linear in pwf at a fixed state
        for (int c : cl) wfull[c].pwf += (Real)dpw;
        completion_rates(qv, cl);
        for (int c : cl) wfull[c].pwf -= (Real)dpw;
        upload_wells(1);
        std::unordered_map<int, double> dFdg;
        for (int c : cl) {
          auto it = grp.find(c);
          if (it == grp.end()) continue;
          double sv = 0;
          for (int k = 0; k < bs && k < 3; ++k) {
            const size_t i = (size_t)bs * c + k;
            sv += coef[k] * (qv[i] - q0[i]);
          }
          dFdg[it->second] += wdt * sv / dpw;
        }
        for (const auto& e : a.schur) {
          auto it = dFdg.find(e.group);
          if (it == dFdg.end()) continue;
          for (int v = 0; v < bs && v < 3; ++v)
            if (e.dg_du[v] != 0) acc[bs * e.cell + v] += it->second * (double)e.dg_du[v];  // mode 0: g = BHP
        }
      }
      dFn.assign(acc.begin(), acc.end());
      r.assembly_pvt_ready = 0;
    }

    if (obj_only) continue;
    // base assembly: J_n and -R_n
    assemble_blackoil(r, sys);
    cudaMemcpy(d_b0, sys.b, sizeof(Real) * n, cudaMemcpyDeviceToDevice);
    if (std::getenv("NVRS_ADJ_VERBOSE") && s >= (int)rec.size() - 2) {
      // Determinism of the residual: a second assembly at the same state.
      std::vector<Real> b0h(n), b1h(n);
      cudaMemcpy(b0h.data(), d_b0, sizeof(Real) * n, cudaMemcpyDeviceToHost);
      assemble_blackoil(r, sys);
      cudaMemcpy(b1h.data(), sys.b, sizeof(Real) * n, cudaMemcpyDeviceToHost);
      double dmax = 0, bmax = 0;
      int imax = -1;
      for (int i = 0; i < n; ++i) {
        const double d = std::fabs((double)b1h[i] - (double)b0h[i]);
        if (d > dmax) { dmax = d; imax = i; }
        bmax = std::max(bmax, std::fabs((double)b0h[i]));
      }
      std::printf("  [adjoint] repeat assembly at substep %d: max|db| %.3e at row %d (max|b| %.3e)\n",
                  s, dmax, imax, bmax);
    }

    // rhs = -dF/du^n - carry (carry = (dR_{n+1}/du^n)^T lambda_{n+1})
    std::vector<Real> rhs(n, 0);
    std::vector<Real> carry(n);
    cudaMemcpy(carry.data(), d_carry, sizeof(Real) * n, cudaMemcpyDeviceToHost);
    for (const auto& e : dF[s]) rhs[e.first] -= (Real)e.second;
    for (const auto& e : dFw) rhs[e.first] -= (Real)e.second;
    for (const auto& e : dFn) rhs[e.first] -= (Real)e.second;
    for (int i = 0; i < n; ++i) rhs[i] -= carry[i];
    // Unit max-norm right-hand side; lambda is rescaled after the solve.  The
    // raw rhs is O(dt/T/n_completions) ~ 1e-5 against Jacobian entries ~ 1e5.
    double rhs_scale = 0;
    for (int i = 0; i < n; ++i) rhs_scale = std::max(rhs_scale, std::fabs((double)rhs[i]));
    if (!(rhs_scale > 0)) rhs_scale = 1;
    for (int i = 0; i < n; ++i) rhs[i] = (Real)(rhs[i] / rhs_scale);

    // transposed system in place: values, pressure matrix, stage-2 inverses
    if (no_transpose) {  // debug: solve with J itself through the same path
      cudaMemcpy(d_aT, sys.aval64, sizeof(Real) * nnz, cudaMemcpyDeviceToDevice);
      cudaMemcpy(d_pT, sys.pval, sizeof(PrecReal) * pnnz, cudaMemcpyDeviceToDevice);
      cudaMemcpy(d_dT, sys.dinv, sizeof(PrecReal) * (size_t)cells * bs * bs, cudaMemcpyDeviceToDevice);
      cudaMemcpy(d_wT, sys.pweight, sizeof(PrecReal) * (size_t)cells * bs, cudaMemcpyDeviceToDevice);
    } else {
      // J^T, then J^T T (T from the forward weights in sys.pweight), Ap^T,
      // the stage-2 inverses of J^T T, and row weights e_0.
      k_gather<<<nb(nnz), kT>>>(d_aP, sys.aval64, d_perm, nnz);
      k_right_T<<<nb(nnz), kT>>>(d_aT, d_aP, sys.colind, sys.pweight, nnz, bs);
      k_gather_f<<<nb(pnnz), kT>>>(d_pT, sys.pval, d_pperm, pnnz);
      k_diag_inv<<<nb(cells), kT>>>(d_dT, d_aT, sys.rowptr, d_dmap, cells, bs);
      k_e0_weights<<<nb(cells), kT>>>(d_wT, cells, bs);
      if (std::getenv("NVRS_ADJ_PREC") && std::string(std::getenv("NVRS_ADJ_PREC")) == "fwd") {
        cudaMemcpy(d_pT, sys.pval, sizeof(PrecReal) * pnnz, cudaMemcpyDeviceToDevice);
        cudaMemcpy(d_dT, sys.dinv, sizeof(PrecReal) * (size_t)cells * bs * bs, cudaMemcpyDeviceToDevice);
        cudaMemcpy(d_wT, sys.pweight, sizeof(PrecReal) * (size_t)cells * bs, cudaMemcpyDeviceToDevice);
      }
      if (s == (int)rec.size() - 1 && std::getenv("NVRS_ADJ_VERBOSE")) {
        std::vector<Real> h1(nnz), h2(nnz);
        std::vector<PrecReal> hp(pnnz), hpf(pnnz);
        cudaMemcpy(h1.data(), sys.aval64, sizeof(Real) * nnz, cudaMemcpyDeviceToHost);
        cudaMemcpy(h2.data(), d_aT, sizeof(Real) * nnz, cudaMemcpyDeviceToHost);
        cudaMemcpy(hp.data(), d_pT, sizeof(PrecReal) * pnnz, cudaMemcpyDeviceToHost);
        cudaMemcpy(hpf.data(), sys.pval, sizeof(PrecReal) * pnnz, cudaMemcpyDeviceToHost);
        double s1 = 0, s2 = 0, sp = 0, spf = 0;
        long long nanp = 0;
        for (long long k = 0; k < nnz; ++k) { s1 += std::fabs(h1[k]); s2 += std::fabs(h2[k]); }
        for (long long k = 0; k < pnnz; ++k) {
          if (!std::isfinite((double)hp[k])) ++nanp;
          sp += std::fabs((double)hp[k]); spf += std::fabs((double)hpf[k]);
        }
        std::printf("  [adjoint] check: sum|J| %.6e sum|J^T| %.6e; sum|Ap| %.6e sum|Ap^T-qimpes| %.6e "
                    "(%lld non-finite)\n", s1, s2, spf, sp, nanp);
      }
    }
    // In place, not by swapping pointers: the solver replays CUDA graphs
    // captured with the forward buffers' addresses, so a swapped pointer is
    // never read and the "transposed" solve silently used J.  Back up, overwrite,
    // restore after the solve.
    cudaMemcpy(bk_a, sys.aval64, sizeof(Real) * nnz, cudaMemcpyDeviceToDevice);
    cudaMemcpy(bk_p, sys.pval, sizeof(PrecReal) * pnnz, cudaMemcpyDeviceToDevice);
    cudaMemcpy(bk_d, sys.dinv, sizeof(PrecReal) * (size_t)cells * bs * bs, cudaMemcpyDeviceToDevice);
    cudaMemcpy(bk_w, sys.pweight, sizeof(PrecReal) * (size_t)cells * bs, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sys.aval64, d_aT, sizeof(Real) * nnz, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sys.pval, d_pT, sizeof(PrecReal) * pnnz, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sys.dinv, d_dT, sizeof(PrecReal) * (size_t)cells * bs * bs, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sys.pweight, d_wT, sizeof(PrecReal) * (size_t)cells * bs, cudaMemcpyDeviceToDevice);
    // The default mixed run applies the operator in emulated FP64 from the
    // hi/lo split of aval64 made after assembly; re-split for J^T (and again
    // for J after the restore), or the solve keeps applying J.
    if (sys.aval_hi) split_operator_df64(sys);
    // The well coupling (the injector's rate split over its completions, through its BHP) is
    // part of J; the transposed solve applies its transpose, not nothing.  NVRS_ADJ_NOSCHUR=1
    // drops it (the earlier behaviour, for comparison).
    const void* ws = sys.well_schur;
    const int wsc = sys.well_schur_count;
    const bool schur_T = ws && wsc > 0 && !no_transpose &&
                         !(std::getenv("NVRS_ADJ_NOSCHUR") && std::getenv("NVRS_ADJ_NOSCHUR")[0] == '1');
    if (schur_T) {
      if (wsc > bk_ws_n) {
        cudaFree(bk_ws);
        cudaMalloc(&bk_ws, sizeof(WellSchurEntry) * wsc);
        bk_ws_n = wsc;
      }
      WellSchurEntry* we = (WellSchurEntry*)const_cast<void*>(ws);
      cudaMemcpy(bk_ws, we, sizeof(WellSchurEntry) * wsc, cudaMemcpyDeviceToDevice);
      k_schur_T<<<nb(wsc), kT>>>(we, bk_ws, wsc, bk_w, bs, sys.well_schur_modes);
    } else {
      sys.well_schur = nullptr;
      sys.well_schur_count = 0;
    }
    cudaMemcpy(sys.b, rhs.data(), sizeof(Real) * n, cudaMemcpyHostToDevice);
    cudaMemset(d_lam, 0, sizeof(Real) * sys.n_ext);
    solver.invalidate_amg();
    const SolveStats st = solver.solve(sys, d_lam, true);
    lin_iters += st.iters;
    res_max = std::max(res_max, (double)st.final_residual);
    res_sum += (double)st.final_residual;
    ++nsolves;
    if (!st.converged) ++notconv;
    if (!no_transpose) k_back_T<<<nb(cells), kT>>>(d_lam, bk_w, cells, bs);
    k_scale_all<<<nb(n), kT>>>(d_lam, n, (Real)rhs_scale);
    // NVRS_ADJ_CHECKSOLVE=1: ||J^T lam - rhs|| and ||J lam - rhs|| (relative), from the plain
    // transposed values d_aP and the restored J, independent of the solver (2026-12-16)
    if (std::getenv("NVRS_ADJ_CHECKSOLVE") && std::getenv("NVRS_ADJ_CHECKSOLVE")[0] == '1') {
      double* d_y = nullptr;
      cudaMalloc(&d_y, sizeof(double) * n);
      std::vector<double> yT(n), yJ(n);
      k_spmv_chk<<<nb(n), kT>>>(d_y, d_aP, sys.rowptr, sys.colind, d_lam, n);
      cudaMemcpy(yT.data(), d_y, sizeof(double) * n, cudaMemcpyDeviceToHost);
      k_spmv_chk<<<nb(n), kT>>>(d_y, bk_a, sys.rowptr, sys.colind, d_lam, n);
      cudaMemcpy(yJ.data(), d_y, sizeof(double) * n, cudaMemcpyDeviceToHost);
      cudaFree(d_y);
      double rT = 0, rJ = 0, rr = 0;
      for (int i = 0; i < n; ++i) {
        const double g = (double)rhs[i] * rhs_scale;
        rT += (yT[i] - g) * (yT[i] - g); rJ += (yJ[i] - g) * (yJ[i] - g); rr += g * g;
      }
      std::printf("  [adjoint] substep %d check: |J^T lam - g|/|g| %.3e   |J lam - g|/|g| %.3e%s\n", s,
                  std::sqrt(rT / std::max(rr, 1e-300)), std::sqrt(rJ / std::max(rr, 1e-300)),
                  schur_T ? " (well coupling not in this check)" : "");
    }
    if ((s == (int)rec.size() - 1 || (std::getenv("NVRS_ADJ_VERBOSE") && std::getenv("NVRS_ADJ_VERBOSE")[0] == '2')) && std::getenv("NVRS_ADJ_VERBOSE"))
      std::printf("  [adjoint] substep %d: rhs scale %.3e, %d iterations, relative "
                  "residual %.3e, converged %d\n", s, rhs_scale, st.iters,
                  (double)st.final_residual, (int)st.converged);
    cudaMemcpy(sys.aval64, bk_a, sizeof(Real) * nnz, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sys.pval, bk_p, sizeof(PrecReal) * pnnz, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sys.dinv, bk_d, sizeof(PrecReal) * (size_t)cells * bs * bs, cudaMemcpyDeviceToDevice);
    cudaMemcpy(sys.pweight, bk_w, sizeof(PrecReal) * (size_t)cells * bs, cudaMemcpyDeviceToDevice);
    if (sys.aval_hi) split_operator_df64(sys);
    if (schur_T)
      cudaMemcpy(const_cast<void*>(ws), bk_ws, sizeof(WellSchurEntry) * wsc, cudaMemcpyDeviceToDevice);
    sys.well_schur = ws;
    sys.well_schur_count = wsc;
    solver.invalidate_amg();

    // well controls: dF/dlog(target) = direct (cash flow at fixed u) - lambda^T (b+ - b-)/(2 eps),
    // b+- after the simulator's own well update at this substep's state with the target
    // scaled by 1 +- eps (2026-12-16)
    if (!ctrl_wells.empty() && well_update && a.sched >= 0) {
      std::vector<WellCell> wnow(cells);
      for (size_t iw = 0; iw < ctrl_wells.size(); ++iw) {
        double val[2] = {0, 0}, dir[2] = {0, 0};
        bool ok = true;
        for (int sg = 0; sg < 2 && ok; ++sg) {
          upload_wells(1);
          restore_schur(a);
          if (!well_update(a.sched, ctrl_wells[iw], sg ? 1 - eps_c : 1 + eps_c)) { ok = false; break; }
          r.assembly_pvt_ready = 0;
          assemble_blackoil(r, sys);
          val[sg] = dot_diff(sys.b);
          if (npv_mode) {
            cudaMemcpy(wnow.data(), r.wellcells, sizeof(WellCell) * cells, cudaMemcpyDeviceToHost);
            std::swap(wfull, wnow);
            std::vector<int> clp;
            double qi = 0;
            for (int c = 0; c < cells; ++c) {
              if (wfull[c].is_prod) clp.push_back(c);
              if (wfull[c].is_inj) qi += (double)wfull[c].qw_inj;
            }
            std::vector<double> qq((size_t)n, 0.0);
            completion_rates(qq, clp);
            dir[sg] = wdt * (cash_of(qq, clp) - cinj * qi);
            std::swap(wfull, wnow);
          }
        }
        if (!ok) { ++ctrl_skipped; continue; }
        const double g_dir = (dir[0] - dir[1]) / (2 * eps_c);
        const double g_adj = -(val[0] - val[1]) / (2 * eps_c);
        ctrl_out.push_back({s, a.sched, a.t0, a.dt, (int)iw, g_dir, g_dir + g_adj});
      }
      upload_wells(1);
      restore_schur(a);
      r.assembly_pvt_ready = 0;
    }

    // per-cell parameters: every connection pair (one assembly per colour), every
    // completion's WI and every cell's pore volume (one assembly each)
    if (cells_mode) {
      const double inv = 1.0 / (double)eps_m;
      for (int k = 0; k < ncol; ++k) {
        const int nd = (int)col_dir[k].size(), np = (int)col_pc[k].size();
        k_scale_idx<<<nb(nd), kT>>>(r.conn_trans, d_cdir[k], nd, 1 + eps_m);
        r.assembly_pvt_ready = 0;
        assemble_blackoil(r, sys);
        k_cellprod<<<nb(cells), kT>>>(d_prod, d_lam, sys.b, d_b0, cells, bs);
        k_pair_acc<<<nb(np), kT>>>(d_Gpair, d_prod, d_cpc[k], d_cpj[k], d_cpid[k], np, inv);
        k_scale_idx<<<nb(nd), kT>>>(r.conn_trans, d_cdir[k], nd, 1 / (1 + eps_m));
      }
      upload_wells(1 + eps_w);
      r.assembly_pvt_ready = 0;
      assemble_blackoil(r, sys);
      k_cellprod<<<nb(cells), kT>>>(d_prod, d_lam, sys.b, d_b0, cells, bs);
      k_cell_acc<<<nb(cells), kT>>>(d_Gwi, d_prod, cells, 1.0 / (double)eps_w);
      upload_wells(1);
      if (r.cellvol) {
        k_scale_all<<<nb(cells), kT>>>(r.cellvol, cells, 1 + eps_m);
        r.assembly_pvt_ready = 0;
        assemble_blackoil(r, sys);
        k_cellprod<<<nb(cells), kT>>>(d_prod, d_lam, sys.b, d_b0, cells, bs);
        k_cell_acc<<<nb(cells), kT>>>(d_Gpv, d_prod, cells, inv);
        k_scale_all<<<nb(cells), kT>>>(r.cellvol, cells, 1 / (1 + eps_m));
      }
      r.assembly_pvt_ready = 0;
    }

    // parameters: lambda_n^T dR_n/dm, dR = -(b - b0)/eps
    for (int l = 0; l < nlayers && layers_mode; ++l) {
      if (!tconn[l].empty()) {
        k_scale_idx<<<nb((long long)tconn[l].size()), kT>>>(r.conn_trans, d_tconn[l],
                                                       (int)tconn[l].size(), 1 + eps_m);
        assemble_blackoil(r, sys);
        gT[l] += -dot_diff(sys.b) / (double)eps_m;
        k_scale_idx<<<nb((long long)tconn[l].size()), kT>>>(r.conn_trans, d_tconn[l],
                                                       (int)tconn[l].size(), 1 / (1 + eps_m));
      }
      if (!lcell[l].empty() && r.cellvol) {
        k_scale_idx<<<nb((long long)lcell[l].size()), kT>>>(r.cellvol, d_lcell[l],
                                                       (int)lcell[l].size(), 1 + eps_m);
        assemble_blackoil(r, sys);
        gPV[l] += -dot_diff(sys.b) / (double)eps_m;
        k_scale_idx<<<nb((long long)lcell[l].size()), kT>>>(r.cellvol, d_lcell[l],
                                                       (int)lcell[l].size(), 1 / (1 + eps_m));
      }
    }

    // carry for the previous substep: (dR_n/du^{n-1})^T lambda_n, block diagonal
    cudaMemcpy(d_uo0, r.u_old, sizeof(Real) * n, cudaMemcpyDeviceToDevice);
    const bool diag_here = std::getenv("NVRS_ADJ_VERBOSE") && s == (int)rec.size() - 1;
    std::vector<Real> hA, hb0d, hbv(n), hh(cells), hpo(cells), hcv(cells);
    if (diag_here) {
      // replay residual: where it is large, raw and CNV-scaled (|R| dt / PV)
      hA.resize(nnz); hb0d.resize(n);
      cudaMemcpy(hA.data(), sys.aval64, sizeof(Real) * nnz, cudaMemcpyDeviceToHost);
      cudaMemcpy(hb0d.data(), d_b0, sizeof(Real) * n, cudaMemcpyDeviceToHost);
      cudaMemcpy(hpo.data(), r.poro, sizeof(Real) * cells, cudaMemcpyDeviceToHost);
      if (r.cellvol) cudaMemcpy(hcv.data(), r.cellvol, sizeof(Real) * cells, cudaMemcpyDeviceToHost);
      std::vector<char> isw(cells, 0);
      for (int c : a.wcell) isw[c] = 1;
      double mw = 0, mo = 0, cw = 0, co = 0;
      int argo = -1;
      for (int c = 0; c < cells; ++c)
        for (int q = 0; q < bs; ++q) {
          const double v = std::fabs((double)hb0d[(size_t)bs * c + q]);
          const double pv = (r.cellvol ? hcv[c] : 1.0) * hpo[c];
          const double cv = pv > 0 ? v * a.dt / pv : 0;
          if (isw[c]) { mw = std::max(mw, v); cw = std::max(cw, cv); }
          else { if (v > mo) { mo = v; argo = c; } co = std::max(co, cv); }
        }
      std::printf("  [adjoint] replay residual at substep %d: completion cells max|R| %.3e (|R|dt/PV %.3e); "
                  "others max|R| %.3e at cell %d (|R|dt/PV %.3e)\n", s, mw, cw, mo, argo, co);
    }
    for (int v = 0; v < bs; ++v) {
      k_perturb_col<<<nb(cells), kT>>>(r.u_old, d_uo0, d_h, cells, bs, v, r.gas_primary_old);
      assemble_blackoil(r, sys);
      k_carry<<<nb(cells), kT>>>(d_carry, d_lam, sys.b, d_b0, d_h, cells, bs, v);
      if (diag_here) {
        // dR/du_old column v against the self block's column v of J
        cudaMemcpy(hbv.data(), sys.b, sizeof(Real) * n, cudaMemcpyDeviceToHost);
        cudaMemcpy(hh.data(), d_h, sizeof(Real) * cells, cudaMemcpyDeviceToHost);
        std::vector<double> ratio;
        double cmax = 0;
        for (int c = 0; c < cells; ++c) {
          if (dmap[c] < 0) continue;
          const int off = dmap[c] - rp[bs * c];
          double jcol = 0, ccol = 0;
          for (int q = 0; q < bs; ++q) {
            jcol = std::max(jcol, std::fabs((double)hA[rp[bs * c + q] + off + v]));
            const double cq = -((double)hbv[(size_t)bs * c + q] - (double)hb0d[(size_t)bs * c + q]) / hh[c];
            ccol = std::max(ccol, std::fabs(cq));
          }
          cmax = std::max(cmax, ccol);
          if (jcol > 0) ratio.push_back(ccol / jcol);
        }
        std::sort(ratio.begin(), ratio.end());
        auto pct = [&](double f) { return ratio.empty() ? 0.0 : ratio[(size_t)(f * (ratio.size() - 1))]; };
        std::printf("  [adjoint] dR/du_old column %d: |C|/|J_self| median %.3e  p99 %.3e  max %.3e; max|C| %.3e\n",
                    v, pct(0.5), pct(0.99), ratio.empty() ? 0.0 : ratio.back(), cmax);
      }
      cudaMemcpy(r.u_old, d_uo0, sizeof(Real) * n, cudaMemcpyDeviceToDevice);
    }
    // NVRS_ADJ_CHECKCARRY=1: the block-diagonal carry against a directional derivative of R_n in
    // u^{n-1} along a random direction z (each column scaled as k_perturb_col's step):
    //     carry . z   vs   lam^T (R(u_old + e z) - R(u_old)) / e   (2026-12-16)
    if (std::getenv("NVRS_ADJ_CHECKCARRY") && std::getenv("NVRS_ADJ_CHECKCARRY")[0] == '1') {
      std::vector<Real> uo(n), z(n), cr(n), up(n);
      cudaMemcpy(uo.data(), d_uo0, sizeof(Real) * n, cudaMemcpyDeviceToHost);
      cudaMemcpy(cr.data(), d_carry, sizeof(Real) * n, cudaMemcpyDeviceToHost);
      for (int col = -1; col < bs; ++col) {
      unsigned long long st = 88172645463325252ull + (unsigned long long)s;
      double cz = 0;
      for (int i = 0; i < n; ++i) {
        st ^= st << 13; st ^= st >> 7; st ^= st << 17;
        const double rnd = ((double)(st % 2000001) / 1000000.0) - 1.0;
        const int v = i % bs;
        const double sc = v == 0 ? 1e-6 * std::max(1.0, std::fabs((double)uo[i]))
                                 : 1e-7 * std::max(1.0, std::fabs((double)uo[i]));
        z[i] = (col < 0 || v == col) ? (Real)(rnd * sc) : (Real)0;
        if (v == 2 && i / bs < (int)a.gpo.size() && a.gpo[i / bs] < (Real)0.5) {  // stay on the forward's branch
          const double x = uo[i];
          if (x <= 1e-7) z[i] = -(Real)std::fabs((double)z[i]);
          else if (x - std::fabs((double)z[i]) <= 1e-7) z[i] = (Real)std::fabs((double)z[i]);
        }
        up[i] = uo[i] + z[i];
        cz += (double)cr[i] * (double)z[i];
      }
      cudaMemcpy(r.u_old, up.data(), sizeof(Real) * n, cudaMemcpyHostToDevice);
      assemble_blackoil(r, sys);
      const double dd = -dot_diff(sys.b);  // lam^T (R+ - R0), b = -R
      cudaMemcpy(r.u_old, d_uo0, sizeof(Real) * n, cudaMemcpyDeviceToDevice);
      long long nexp = -1, nsw = 0;
      if (r.aimflag) {
        std::vector<Real> af(cells);
        cudaMemcpy(af.data(), r.aimflag, sizeof(Real) * cells, cudaMemcpyDeviceToHost);
        nexp = 0;
        for (int c = 0; c < cells; ++c) nexp += af[c] < (Real)0.5;
      }
      for (size_t c = 0; c < a.gp.size() && c < a.gpo.size(); ++c) nsw += std::fabs(a.gp[c] - a.gpo[c]) > 0.5;
      std::printf("  [adjoint] substep %d carry check col %d: carry.z %.6e   directional %.6e   ratio %.4f   "
                  "explicit cells %lld, meaning switches %lld\n",
                  s, col, cz, dd, dd != 0 ? cz / dd : 0.0, nexp, nsw);
      }
      {  // the largest gas-variable carry entry: perturb that cell alone and list who moves
        int cm = -1; double vm = 0;
        for (int c = 0; c < cells; ++c) {
          const double v = std::fabs((double)cr[(size_t)bs * c + 2] * 1e-7 * std::max(1.0, std::fabs((double)uo[(size_t)bs * c + 2])));
          if (v > vm) { vm = v; cm = c; }
        }
        if (cm >= 0) {
          const double x = uo[(size_t)bs * cm + 2];
          const double h = (cm < (int)a.gpo.size() && a.gpo[cm] < (Real)0.5 && x <= 1e-7 ? -1.0 : 1.0) * 1e-7 * std::max(1.0, std::fabs(x));
          up = uo; up[(size_t)bs * cm + 2] = (Real)(x + h);
          cudaMemcpy(r.u_old, up.data(), sizeof(Real) * n, cudaMemcpyHostToDevice);
          assemble_blackoil(r, sys);
          std::vector<Real> bb(n), b0h(n), lh(n);
          cudaMemcpy(bb.data(), sys.b, sizeof(Real) * n, cudaMemcpyDeviceToHost);
          cudaMemcpy(b0h.data(), d_b0, sizeof(Real) * n, cudaMemcpyDeviceToHost);
          cudaMemcpy(lh.data(), d_lam, sizeof(Real) * n, cudaMemcpyDeviceToHost);
          cudaMemcpy(r.u_old, d_uo0, sizeof(Real) * n, cudaMemcpyDeviceToDevice);
          double own = 0, oth = 0; int nch = 0;
          for (int c = 0; c < cells; ++c) {
            double sc = 0; bool ch = false;
            for (int q = 0; q < bs; ++q) {
              const size_t i = (size_t)bs * c + q;
              const double d = -((double)bb[i] - (double)b0h[i]);
              if (d != 0) ch = true;
              sc += (double)lh[i] * d;
            }
            if (!ch) continue;
            ++nch;
            if (c == cm) own += sc; else oth += sc;
            if (nch <= 6)
              std::printf("  [adjoint]    cell %d%s dR = %.3e %.3e %.3e\n", c, c == cm ? " (own)" : "",
                          -((double)bb[(size_t)bs*c]-(double)b0h[(size_t)bs*c]),
                          -((double)bb[(size_t)bs*c+1]-(double)b0h[(size_t)bs*c+1]),
                          -((double)bb[(size_t)bs*c+2]-(double)b0h[(size_t)bs*c+2]));
          }
          std::vector<Real> gpo_h(a.gpo.begin(), a.gpo.end());
          std::printf("  [adjoint] substep %d single cell %d (x_old %.6g, meaning old %.0f new %.0f): %d cells change; "
                      "lam.dR own %.3e others %.3e; carry*h %.3e\n", s, cm, x,
                      cm < (int)a.gpo.size() ? a.gpo[cm] : -1.0, cm < (int)a.gp.size() ? a.gp[cm] : -1.0,
                      nch, own / h, oth / h, (double)cr[(size_t)bs * cm + 2]);
        }
      }
    }
    NVRS_CHECK_CUDA(cudaGetLastError());
  }
  solver.set_tolerance(tol_save);
  solver.set_max_iters(maxit_save);

  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_begin).count();
  if (rank == 0) {
    const std::string path = out_dir + "/adjoint_gradient.txt";
    std::ofstream f(path);
    f.precision(12);
    f << "# NVRS-CUDA discrete adjoint\n# objective F = " << objective_name << "\n";
    f << "objective " << objective << "\n";
    f << "# dF/dlog(m): kind layer(0-based) value\n";
    for (int l = 0; l < nlayers; ++l) f << "T " << l << " " << gT[l] << "\n";
    for (int l = 0; l < nlayers; ++l) f << "PV " << l << " " << gPV[l] << "\n";
    if (wobs_mode) {
      std::ofstream g(out_dir + "/adjoint_wellobs.txt");
      g.precision(10);
      g << "# t_days well kind simulated observed sigma (observation units)\n";
      for (size_t o = 0; o < wobs.size(); ++o)
        g << wobs[o].t << " " << wobs[o].well << " " << wobs[o].kind << " " << wobs_sim[o] << " "
          << wobs[o].val << " " << wobs[o].sig << "\n";
      std::printf("  [adjoint] well-data objective: %lld of %zu observations matched to substeps\n",
                  n_obs_used, wobs.size());
    }
    if (!ctrl_wells.empty()) {
      std::ofstream g(out_dir + "/adjoint_controls.txt");
      g.precision(12);
      g << "# dF/dlog(target) per substep: substep sched t0_days dt_days well direct total\n";
      std::vector<double> tot(ctrl_wells.size(), 0.0);
      for (const auto& o : ctrl_out) {
        g << o.s << " " << o.sched << " " << o.t0 << " " << o.dt << " " << ctrl_wells[o.well] << " "
          << o.direct << " " << o.total << "\n";
        tot[o.well] += o.total;
      }
      for (size_t iw = 0; iw < ctrl_wells.size(); ++iw)
        std::printf("  [adjoint] dF/dlog(target) %s over the run: %.6e\n", ctrl_wells[iw].c_str(), tot[iw]);
      std::printf("  [adjoint] control gradients: %zu (substep, well) pairs, %lld not open\n",
                  ctrl_out.size(), ctrl_skipped);
    }
    if (cells_mode) {
      std::vector<double> Gp(pair_c.size()), Gw(cells), Gv(cells);
      if (!pair_c.empty()) cudaMemcpy(Gp.data(), d_Gpair, sizeof(double) * pair_c.size(), cudaMemcpyDeviceToHost);
      cudaMemcpy(Gw.data(), d_Gwi, sizeof(double) * cells, cudaMemcpyDeviceToHost);
      cudaMemcpy(Gv.data(), d_Gpv, sizeof(double) * cells, cudaMemcpyDeviceToHost);
      std::ofstream g(out_dir + "/adjoint_gradient_conn.txt");
      g.precision(12);
      g << "# dF/dlog T per connection pair: cell_i cell_j (local active, i < j) value\n";
      for (size_t p = 0; p < pair_c.size(); ++p) g << pair_c[p] << " " << pair_j[p] << " " << Gp[p] << "\n";
      std::ofstream h(out_dir + "/adjoint_gradient_cells.txt");
      h.precision(12);
      h << "# per cell (local active): dF/dlog WI (residual + rates in F)  dF/dlog PV\n";
      for (int c = 0; c < cells; ++c) h << c << " " << Gw[c] + Gwi_direct[c] << " " << Gv[c] << "\n";
      std::printf("  [adjoint] per-cell gradients written: %zu connection pairs, %d cells\n",
                  pair_c.size(), cells);
    }
    std::printf("  [adjoint] %zu substeps, %lld transposed solves (%lld linear iterations, "
                "%lld not converged; relative residual mean %.2e, worst %.2e), %lld transpose "
                "entries without a mirror; %.1f s; objective %.6f psi; gradient written to %s\n",
                rec.size(), nsolves, lin_iters, notconv, nsolves ? res_sum / nsolves : 0.0,
                res_max, missing, secs, objective, path.c_str());
    std::printf("  [adjoint] objective %.12e\n", objective);
  }

  cudaFree(bk_a); cudaFree(bk_p); cudaFree(bk_d); cudaFree(bk_w); cudaFree(d_dmap); cudaFree(d_aP);
  cudaFree(d_pmap); cudaFree(d_wT); cudaFree(d_pmap3); cudaFree(d_prow);
  cudaFree(d_perm); cudaFree(d_pperm); cudaFree(d_aT); cudaFree(d_pT); cudaFree(d_dT);
  for (int k = 0; k < ncol; ++k) { cudaFree(d_cdir[k]); cudaFree(d_cpc[k]); cudaFree(d_cpj[k]); cudaFree(d_cpid[k]); }
  cudaFree(d_prod); cudaFree(d_Gpair); cudaFree(d_Gwi); cudaFree(d_Gpv); cudaFree(d_ub);
  cudaFree(bk_ws);
  cudaFree(d_lam); cudaFree(d_b0); cudaFree(d_carry); cudaFree(d_uo0); cudaFree(d_h);
  cudaFree(d_rhs); cudaFree(d_part);
  for (int l = 0; l < nlayers; ++l) {
    if (d_tconn[l]) cudaFree(d_tconn[l]);
    if (d_lcell[l]) cudaFree(d_lcell[l]);
  }
}

// ---------------------------------------------------------------------------
// Tangent-linear (forward) sensitivities for a few parameters.
//     S_n = -J_n^{-1} (dR_n/dm + (dR_n/du^{n-1}) S_{n-1}),  dF/dm = sum_n dF/du^n S_n
// Only forward solves with J (the production CPR), so it checks the adjoint's
// ingredients independently and gives exact gradients for a handful of
// parameters (well controls, a few multipliers).  NVRS_ADJ_TL="T:3,PV:3".
// ---------------------------------------------------------------------------
namespace {
__global__ void k_axpy_to(Real* __restrict__ out, const Real* __restrict__ base,
                          const Real* __restrict__ dir, Real h, long long n) {
  const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (k < n) out[k] = base[k] + h * dir[k];
}
// rhs = (b_m - b0)/eps + (b_s - b0)/h   (= -(dR/dm + C S))
__global__ void k_tl_rhs(Real* __restrict__ rhs, const Real* __restrict__ bm,
                         const Real* __restrict__ bs_, const Real* __restrict__ b0,
                         Real eps, Real h, int use_s, long long n) {
  const long long k = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (k >= n) return;
  Real v = (bm[k] - b0[k]) / eps;
  if (use_s) v += (bs_[k] - b0[k]) / h;
  rhs[k] = v;
}
}  // namespace

void Adjoint::tangent(Reservoir& r, DeviceLinearSystem& sys, CprSolver& solver,
                      const std::string& out_dir, int rank) {
  const char* spec = std::getenv("NVRS_ADJ_TL");
  if (!enabled || rec.empty() || !spec || !*spec) return;
  const auto t_begin = std::chrono::steady_clock::now();
  if (dF.size() != rec.size()) prepare_objective();
  // parameters
  struct Par { bool T; int l; };
  std::vector<Par> par;
  {
    std::string sp(spec);
    size_t a = 0;
    while (a < sp.size()) {
      size_t b = sp.find(',', a);
      if (b == std::string::npos) b = sp.size();
      const std::string tok = sp.substr(a, b - a);
      const size_t c = tok.find(':');
      if (c != std::string::npos)
        par.push_back({tok.substr(0, c) == "T", std::atoi(tok.c_str() + c + 1)});
      a = b + 1;
    }
  }
  if (par.empty()) return;
  // index lists
  int nconn = 0;
  cudaMemcpy(&nconn, r.conn_ptr + cells, sizeof(int), cudaMemcpyDeviceToHost);
  std::vector<int> cptr(cells + 1), cnbr(nconn);
  cudaMemcpy(cptr.data(), r.conn_ptr, sizeof(int) * (cells + 1), cudaMemcpyDeviceToHost);
  cudaMemcpy(cnbr.data(), r.conn_nbr, sizeof(int) * nconn, cudaMemcpyDeviceToHost);
  std::vector<int*> d_idx(par.size(), nullptr);
  std::vector<int> nidx(par.size(), 0);
  for (size_t q = 0; q < par.size(); ++q) {
    std::vector<int> idx;
    for (int c = 0; c < cells; ++c) {
      if (layer[c] != par[q].l) continue;
      if (!par[q].T) { idx.push_back(c); continue; }
      for (int m = cptr[c]; m < cptr[c + 1]; ++m) {
        const int j = cnbr[m];
        if (j >= 0 && j < cells && layer[j] == par[q].l) idx.push_back(m);
      }
    }
    nidx[q] = (int)idx.size();
    cudaMalloc(&d_idx[q], sizeof(int) * std::max<size_t>(1, idx.size()));
    cudaMemcpy(d_idx[q], idx.data(), sizeof(int) * idx.size(), cudaMemcpyHostToDevice);
  }
  const Real eps_m = (Real)1e-4;
  const int P = (int)par.size();
  std::vector<Real*> d_S(P, nullptr);
  for (int q = 0; q < P; ++q) {
    cudaMalloc(&d_S[q], sizeof(Real) * sys.n_ext);
    cudaMemset(d_S[q], 0, sizeof(Real) * sys.n_ext);
  }
  Real *d_b0 = nullptr, *d_bm = nullptr, *d_bs = nullptr, *d_uo0 = nullptr, *d_x = nullptr;
  cudaMalloc(&d_b0, sizeof(Real) * n);
  cudaMalloc(&d_bm, sizeof(Real) * n);
  cudaMalloc(&d_bs, sizeof(Real) * n);
  cudaMalloc(&d_uo0, sizeof(Real) * n);
  cudaMalloc(&d_x, sizeof(Real) * sys.n_ext);
  std::vector<double> grad(P, 0.0);
  std::vector<bool> have_s(P, false);
  std::vector<WellCell> wfull(cells);
  std::vector<Real> hS(n), hU(n);
  const Real tol_save = (Real)1e-4;
  solver.set_tolerance((Real)1e-8);
  long long notconv = 0, nsolves = 0;

  for (size_t s = 0; s < rec.size(); ++s) {
    const AdjRecord& a = rec[s];
    cudaMemcpy(r.u, a.uo.data(), sizeof(Real) * n, cudaMemcpyHostToDevice);
    cudaMemcpy(r.u_old, a.uo.data(), sizeof(Real) * n, cudaMemcpyHostToDevice);
    if (r.gas_primary && !a.gp.empty()) {
      cudaMemcpy(r.gas_primary_old, a.gpo.data(), sizeof(Real) * cells, cudaMemcpyHostToDevice);
      cudaMemcpy(r.gas_primary, a.gpo.data(), sizeof(Real) * cells, cudaMemcpyHostToDevice);
    }
    std::fill(wfull.begin(), wfull.end(), WellCell{});
    for (size_t q = 0; q < a.wcell.size(); ++q) wfull[a.wcell[q]] = a.wval[q];
    cudaMemcpy(r.wellcells, wfull.data(), sizeof(WellCell) * cells, cudaMemcpyHostToDevice);
    if (r.well_schur && r.well_schur_enabled) {  // this substep's well coupling, not the last one's
      const int ns = std::min((int)a.schur.size(), r.well_schur_capacity);
      if (ns > 0)
        cudaMemcpy(r.well_schur, a.schur.data(), sizeof(WellSchurEntry) * ns, cudaMemcpyHostToDevice);
      r.well_schur_count = ns;
      r.well_schur_groups = ns > 0 ? a.schur_groups : 0;
    }
    r.dt = (Real)a.dt;
    hist_load(r, cells, s > 0 ? rec[s - 1].hist : hist0);
    r.assembly_pvt_ready = 0;
    refresh_pvt(r);
    cudaMemcpy(r.u, a.u.data(), sizeof(Real) * n, cudaMemcpyHostToDevice);
    if (r.gas_primary && !a.gp.empty())
      cudaMemcpy(r.gas_primary, a.gp.data(), sizeof(Real) * cells, cudaMemcpyHostToDevice);
    cudaMemcpy(d_uo0, r.u_old, sizeof(Real) * n, cudaMemcpyDeviceToDevice);
    cudaMemcpy(hU.data(), r.u_old, sizeof(Real) * n, cudaMemcpyDeviceToHost);

    assemble_blackoil(r, sys);
    cudaMemcpy(d_b0, sys.b, sizeof(Real) * n, cudaMemcpyDeviceToDevice);

    for (int q = 0; q < P; ++q) {
      // dR/dm
      Real* arr = par[q].T ? r.conn_trans : r.cellvol;
      if (nidx[q]) {
        k_scale_idx<<<nb(nidx[q]), kT>>>(arr, d_idx[q], nidx[q], 1 + eps_m);
        assemble_blackoil(r, sys);
        cudaMemcpy(d_bm, sys.b, sizeof(Real) * n, cudaMemcpyDeviceToDevice);
        k_scale_idx<<<nb(nidx[q]), kT>>>(arr, d_idx[q], nidx[q], 1 / (1 + eps_m));
      } else {
        cudaMemcpy(d_bm, d_b0, sizeof(Real) * n, cudaMemcpyDeviceToDevice);
      }
      // C S_{n-1}: directional derivative along S
      Real h = 0;
      if (have_s[q]) {
        cudaMemcpy(hS.data(), d_S[q], sizeof(Real) * n, cudaMemcpyDeviceToHost);
        double ratio = 0;
        for (int i = 0; i < n; ++i)
          ratio = std::max(ratio, std::fabs((double)hS[i]) / std::max(1.0, std::fabs((double)hU[i])));
        h = ratio > 0 ? (Real)(1e-6 / ratio) : (Real)0;
        if (h > 0) {
          k_axpy_to<<<nb(n), kT>>>(r.u_old, d_uo0, d_S[q], h, n);
          assemble_blackoil(r, sys);
          cudaMemcpy(d_bs, sys.b, sizeof(Real) * n, cudaMemcpyDeviceToDevice);
          cudaMemcpy(r.u_old, d_uo0, sizeof(Real) * n, cudaMemcpyDeviceToDevice);
        }
      }
      // J_n at the base state, then solve J S = rhs.  The default mixed run
      // applies the operator from the df64 hi/lo split made after each Newton
      // assembly (main.cu); without re-splitting, the solve used whatever the
      // last split held and did not converge.
      assemble_blackoil(r, sys);
      if (sys.aval_hi) split_operator_df64(sys);
      k_tl_rhs<<<nb(n), kT>>>(sys.b, d_bm, d_bs, d_b0, eps_m, h, h > 0 ? 1 : 0, n);
      cudaMemset(d_x, 0, sizeof(Real) * sys.n_ext);
      solver.invalidate_amg();
      const SolveStats st = solver.solve(sys, d_x, true);
      ++nsolves;
      if (!st.converged) ++notconv;
      cudaMemcpy(d_S[q], d_x, sizeof(Real) * n, cudaMemcpyDeviceToDevice);
      have_s[q] = true;
      if (!dF[s].empty()) {
        cudaMemcpy(hS.data(), d_S[q], sizeof(Real) * n, cudaMemcpyDeviceToHost);
        double g = 0;
        for (const auto& e : dF[s]) g += e.second * hS[e.first];
        grad[q] += g;
      }
    }
  }
  solver.set_tolerance(tol_save);
  const double secs = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_begin).count();
  if (rank == 0) {
    const std::string path = out_dir + "/tangent_gradient.txt";
    std::ofstream f(path);
    f.precision(12);
    f << "# NVRS-CUDA tangent-linear sensitivities, dF/dlog(m)\nobjective " << objective << "\n";
    for (int q = 0; q < P; ++q)
      f << (par[q].T ? "T " : "PV ") << par[q].l << " " << grad[q] << "\n";
    std::printf("  [tangent] %d parameter(s) x %zu substeps: %lld forward solves (%lld not converged), "
                "%.1f s; written to %s\n", P, rec.size(), nsolves, notconv, secs, path.c_str());
    for (int q = 0; q < P; ++q)
      std::printf("  [tangent] dF/dlog %s[%d] = %.9g psi\n", par[q].T ? "T" : "PV", par[q].l, grad[q]);
  }
  for (int q = 0; q < P; ++q) { cudaFree(d_S[q]); cudaFree(d_idx[q]); }
  cudaFree(d_b0); cudaFree(d_bm); cudaFree(d_bs); cudaFree(d_uo0); cudaFree(d_x);
}

static void scale_layer(Reservoir& r, const std::vector<int>& cell_layer, bool T, int lay,
                        double f, int rank);

void adjoint_apply_perturbation(Reservoir& r, const std::vector<int>& cell_layer,
                                int rank) {
  // NVRS_ADJ_MULT=<file>: lines "T|PV layer multiplier", all applied (the
  // optimiser's parameter vector).
  if (const char* mf = std::getenv("NVRS_ADJ_MULT")) {
    std::ifstream f(mf);
    std::string kind;
    int lay;
    double val;
    int napplied = 0;
    while (f >> kind >> lay >> val) {
      if (kind[0] == '#') { std::getline(f, kind); continue; }
      if (val > 0 && val != 1.0) {
        scale_layer(r, cell_layer, kind == "T", lay, val, -1);
        ++napplied;
      }
    }
    if (rank == 0)
      std::printf("  [adjoint] NVRS_ADJ_MULT: %d layer multiplier(s) applied from %s\n", napplied, mf);
  }
  const char* e = std::getenv("NVRS_ADJ_PERTURB");
  if (!e || !*e) return;
  char kind[8] = {0};
  int lay = -1;
  double eps = 0;
  if (std::sscanf(e, "%7[^,],%d,%lf", kind, &lay, &eps) != 3) return;
  scale_layer(r, cell_layer, std::strcmp(kind, "T") == 0, lay, 1 + eps, rank);
}

// Scale in-layer transmissibility (T) or pore volume (PV) of one layer by f.
static void scale_layer(Reservoir& r, const std::vector<int>& cell_layer, bool T, int lay,
                        double f, int rank) {
  const int cells = r.grid.n_local();
  std::vector<int> idx;
  if (T && r.use_conn_list && r.conn_ptr) {
    int nconn = 0;
    cudaMemcpy(&nconn, r.conn_ptr + cells, sizeof(int), cudaMemcpyDeviceToHost);
    std::vector<int> cptr(cells + 1), cnbr(nconn);
    cudaMemcpy(cptr.data(), r.conn_ptr, sizeof(int) * (cells + 1), cudaMemcpyDeviceToHost);
    cudaMemcpy(cnbr.data(), r.conn_nbr, sizeof(int) * nconn, cudaMemcpyDeviceToHost);
    for (int c = 0; c < cells; ++c)
      if (c < (int)cell_layer.size() && cell_layer[c] == lay)
        for (int m = cptr[c]; m < cptr[c + 1]; ++m) {
          const int j = cnbr[m];
          if (j >= 0 && j < (int)cell_layer.size() && cell_layer[j] == lay) idx.push_back(m);
        }
  } else if (!T && r.cellvol) {
    for (int c = 0; c < cells && c < (int)cell_layer.size(); ++c)
      if (cell_layer[c] == lay) idx.push_back(c);
  }
  if (!idx.empty()) {
    int* d = nullptr;
    cudaMalloc(&d, sizeof(int) * idx.size());
    cudaMemcpy(d, idx.data(), sizeof(int) * idx.size(), cudaMemcpyHostToDevice);
    k_scale_idx<<<nb((long long)idx.size()), kT>>>(T ? r.conn_trans : r.cellvol, d,
                                                   (int)idx.size(), (Real)f);
    cudaFree(d);
  }
  if (rank == 0)
    std::printf("  [adjoint] %s of layer %d scaled by %.6g on %zu %s\n", T ? "T" : "PV", lay, f,
                idx.size(), T ? "connections" : "cells");
}

}  // namespace nvrs
