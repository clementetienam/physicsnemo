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
// export_model.cpp -- what the simulator reads from a deck, written to files.  Plain C++, no GPU, nothing simulated.
//
//   export_model <field deck> <prefix>                     cells and connections
//   export_model <field deck> <prefix> s                   and the wells of every report step
//   export_model <field deck> <prefix> s <run deck>        and fluids, rock, curves and the starting state
//
// The last form serves any deck NVRS-CUDA reads: corner-point or block grids, one PVT and one saturation region.
// Everything in <prefix>_model.json and <prefix>_props.f64 is metric (bar, m, sm3) whatever the deck's units; the other
// files are metric too when a run deck is given, and in the deck's units otherwise.
#include "cpgrid.hpp"
#include "deck.hpp"
#include "equil.hpp"
#include "pvt_tables.hpp"
#include "schedule.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <limits>
#include <string>
#include <vector>
using namespace nvrs;

namespace {
// multiply a FIELD quantity by these to get metric; all one for a METRIC deck
struct Metric {
  double p = 1, len = 1, liq = 1, gas = 1, rs = 1, rv = 1, bg = 1, rho = 1, trans = 1;
  explicit Metric(bool field) {
    if (!field) return;
    p = 1 / 14.503773773; len = 1 / 3.280839895; liq = 1 / 6.2898107704; gas = 1000 / 35.3146667;  // Mscf -> sm3
    rs = gas / liq; rv = liq / gas; bg = liq / gas; rho = 16.01846337; trans = liq / p;
  }
};

void list(FILE* f, const char* name, const std::vector<double>& v, const char* end = ",\n") {
  std::fprintf(f, "  \"%s\": [", name);
  for (size_t i = 0; i < v.size(); ++i) std::fprintf(f, "%s%.12g", i ? ", " : "", v[i]);
  std::fprintf(f, "]%s", end);
}

// Water held above the contact by capillary pressure, as the simulator starts from (src/field_model.cu): each cell's Pcow
// curve read backwards at the oil-water pressure difference of its depth.  t: Sw krw krow Pcow, four per row, bar.
void transition_zone(const CornerPointGrid& g, const std::vector<double>& t, double bar, InitialState& s) {
  const size_t m = t.size() / 4;
  if (s.n_swatinit || m < 2 || s.pcow_target.size() != (size_t)g.n_active()) return;
  double top = 0;
  for (size_t i = 0; i < m; ++i) top = std::max(top, t[4 * i + 3]);
  const double lo = t[0], hi = t[4 * (m - 1)];
  if (top <= 1e-10 || hi <= lo + 1e-12) return;
  const std::vector<Real> swl = g.has_array("SWL") ? g.active_array("SWL") : std::vector<Real>();
  const std::vector<Real> swu = g.has_array("SWU") ? g.active_array("SWU") : std::vector<Real>();
  for (int a = 0; a < g.n_active(); ++a) {
    const double want = s.pcow_target[a] * bar;
    if (s.sg[a] > 1e-12 || s.sw[a] >= 1 - 1e-9 || !(want > 0)) continue;
    double st = lo;
    if (want < t[3]) {
      st = hi;
      for (size_t i = 0; i + 1 < m; ++i) {
        const double p0 = t[4 * i + 3], p1 = t[4 * i + 7];
        if (p0 >= want && p1 <= want) {
          st = p0 > p1 ? t[4 * i] + (p0 - want) * (t[4 * i + 4] - t[4 * i]) / (p0 - p1) : t[4 * i];
          break;
        }
      }
    }
    const double c = swl.empty() ? lo : swl[a], d = swu.empty() ? hi : swu[a];
    s.sw[a] = std::max((double)s.sw[a], std::min(std::max(c + (st - lo) * (d - c) / (hi - lo), c), d));
  }
}

void model(const std::string& field_deck, const std::string& run_deck, const std::string& p, const CornerPointGrid& g,
           const Schedule& sc, const Metric& u) {
  Deck d = parse_deck(run_deck);
  PvtTables t;
  t.read(field_deck);
  Equilibration eq;
  eq.read(field_deck);
  if (!d.have_gradients) throw std::runtime_error("the run deck gives no GRADOIL / GRADWATER / GRADGAS");
  eq.set_gradients(d.grad_oil, d.grad_water, d.grad_gas);
  InitialState s = eq.initialise(g, d.connate_water);
  const std::vector<Real> rs = eq.rs_anchor(g, 1.0);

  FILE* f = std::fopen((p + "_model.json").c_str(), "w");
  std::fprintf(f, "{\n  \"dims\": [%d, %d, %d],\n  \"start_day\": %.10g,\n", g.nx, g.ny, g.nz, sc.start_day());
  std::vector<double> r;
  r.clear();                                     // rs, pb, bo, mu and the slopes of ln Bo and mu above the bubble point
  if (t.have_pvto())
    for (const PvtoRecord& o : t.pvto()) {
      const size_t m = o.p.size() - 1;
      const bool above = m > 0;
      const double cb = above ? std::log(o.bo[m] / o.bo[0]) / ((o.p[m] - o.p[0]) * u.p) : NAN;
      const double cm = above ? (o.mu[m] - o.mu[0]) / ((o.p[m] - o.p[0]) * u.p) : NAN;
      for (double x : {o.rs * u.rs, o.p[0] * u.p, (double)o.bo[0], (double)o.mu[0], above ? cb : -1e30, above ? cm : -1e30})
        r.push_back(x);
    }
  list(f, "pvto", r);
  r.clear();                                     // p, rv, bg, mu on the saturated line
  if (t.have_pvtg())
    for (const PvtgRecord& o : t.pvtg())
      for (double x : {o.p * u.p, (o.rv.empty() ? 0.0 : (double)o.rv[0]) * u.rv, o.bg[0] * u.bg, (double)o.mu[0]}) r.push_back(x);
  list(f, "pvtg", r);
  const PvtwRecord& w = t.pvtw();
  list(f, "pvtw", {w.p_ref * u.p, (double)w.bw, w.cw / u.p, (double)w.mu, w.cmu / u.p});
  const PvtDensity& rho = t.density();
  list(f, "density", {rho.oil * u.rho, rho.water * u.rho, rho.gas * u.rho});
  list(f, "rock", {t.have_rock() ? t.rock_pref() * u.p : 0.0, t.have_rock() ? t.rock_cr() / u.p : 0.0});
  std::vector<double> sw, sg;                    // Sw krw krow Pcow (bar); Sg krg krog Pcog (bar)
  if (t.have_satfunc()) {
    for (const auto& q : t.swof()) for (double x : {(double)q.s, (double)q.kr, (double)q.kro, q.pc * u.p}) sw.push_back(x);
    for (const auto& q : t.sgof()) for (double x : {(double)q.s, (double)q.kr, (double)q.kro, q.pc * u.p}) sg.push_back(x);
  } else {                                       // the run deck's: oil second, pressures already in psi
    const double psi = 1 / 14.503773773;
    for (size_t i = 0; i < d.swof.size(); ++i)
      for (double x : {(double)d.swof[i][0], (double)d.swof[i][2], (double)d.swof[i][1],
                       i < d.swof_pcow.size() ? d.swof_pcow[i] * psi : 0.0}) sw.push_back(x);
    for (size_t i = 0; i < d.sgof.size(); ++i)
      for (double x : {(double)d.sgof[i][0], (double)d.sgof[i][2], (double)d.sgof[i][1],
                       i < d.sgof_pcog.size() ? d.sgof_pcog[i] * psi : 0.0}) sg.push_back(x);
  }
  transition_zone(g, sw, u.p, s);
  list(f, "swof", sw);
  list(f, "sgof", sg);
  auto regions = [&](const char* name) {
    if (!g.has_array(name)) return 1;
    std::vector<Real> a = g.active_array(name);
    std::sort(a.begin(), a.end());
    return (int)(std::unique(a.begin(), a.end()) - a.begin());
  };
  // the array names the cells carry, in the column order of <prefix>_props.f64 after the first six
  const char* names[] = {"SWL", "SWCR", "SWU", "SGL", "SGCR", "SGU", "SOWCR", "SOGCR", "KRW", "KRO", "KRG",
                         "ISWL", "ISWCR", "ISWU", "ISGL", "ISGCR", "ISGU", "ISOWCR", "ISOGCR", "IKRW", "IKRO", "IKRG"};
  std::fprintf(f, "  \"endscale\": %d,\n  \"three_point\": %d,\n  \"hysteresis\": %d,\n  \"ehystr_model\": %d,\n",
               d.use_endscale, (int)g.scalecrs, (int)t.have_ehystr(), t.have_ehystr() ? t.ehystr_kr_model() : -1);
  std::fprintf(f, "  \"satnum_regions\": %d,\n  \"pvtnum_regions\": %d,\n", regions("SATNUM"), regions("PVTNUM"));
  std::fprintf(f, "  \"swatinit_cells\": %d,\n  \"vapoil\": %d,\n  \"drsdt\": %.10g,\n  \"vappars\": [%.10g, %.10g],\n",
               s.n_swatinit, (int)d.vapoil, sc.have_drsdt() ? (double)sc.drsdt() * u.rs : -1.0,
               sc.have_vappars() ? (double)sc.vap1() : 0.0, sc.have_vappars() ? (double)sc.vap2() : 0.0);
  std::fprintf(f, "  \"props\": [\"P\", \"SW\", \"SG\", \"PCOW\", \"RS\", \"EQLNUM\"");
  for (const char* q : names) std::fprintf(f, ", \"%s\"", q);
  std::fprintf(f, "]\n}\n");
  std::fclose(f);

  std::vector<std::vector<double>> col;
  const double nan = std::numeric_limits<double>::quiet_NaN();
  const int n = g.n_active();
  for (const char* q : names) {
    std::vector<double> v((size_t)n, nan);       // not in the deck: the curves' own end points apply
    if (g.has_array(q)) {
      const std::vector<Real> a = g.active_array(q);
      const std::vector<char> def = g.active_array_defined(q);
      for (int i = 0; i < n && i < (int)a.size(); ++i) if (q[0] != 'I' || def.size() != a.size() || def[i]) v[i] = a[i];
    }
    col.push_back(v);
  }
  f = std::fopen((p + "_props.f64").c_str(), "wb");
  for (int a = 0; a < n; ++a) {
    std::vector<double> x = {s.pressure[a] * u.p, (double)s.sw[a], (double)s.sg[a], s.pcow_target[a] * u.p,
                             a < (int)rs.size() ? rs[a] * u.rs : nan, (double)s.region[a]};
    for (const auto& c : col) x.push_back(c[a]);
    std::fwrite(x.data(), 8, x.size(), f);
  }
  std::fclose(f);
}
}  // namespace

int main(int c, char** v) {
  try {
    if (c < 3) { std::fprintf(stderr, "export_model <field deck> <prefix> [s [run deck]]\n"); return 2; }
    CornerPointGrid g;
    g.read_props_arrays = true;
    g.read_grdecl(v[1]);
    g.build();
    const std::string p = v[2];
    const Metric u(c > 4 && g.units() == Units::Field);
    FILE* f = std::fopen((p + "_cells.f64").c_str(), "wb");
    for (int a = 0; a < g.n_active(); ++a) {
      double r[10] = {(double)g.global_of_active(a), g.depth[a] * u.len, g.porv[a] * u.liq, g.permx[a], g.permy[a], g.permz[a],
                      g.dx[a] * u.len, g.dy[a] * u.len, g.dz[a] * u.len, g.ntg[a]};
      std::fwrite(r, 8, 10, f);
    }
    std::fclose(f);
    f = std::fopen((p + "_conns.f64").c_str(), "wb");
    for (auto& k : g.conns) {
      double r[5] = {(double)k.a, (double)k.b, k.trans * u.trans, (double)k.dir, k.threshold * u.p};
      std::fwrite(r, 8, 5, f);
    }
    std::fclose(f);
    if (c > 3) {
      Schedule sc;
      sc.read(v[1]);
      sc.resolve(g);
      auto nm = sc.well_names();
      FILE* n = std::fopen((p + "_wells.txt").c_str(), "w");
      for (auto& x : nm) std::fprintf(n, "%s\n", x.c_str());
      std::fprintf(n, "DAYS");
      for (int q = 0; q < sc.n_steps(); ++q) std::fprintf(n, " %.10g", sc.step(q).day);
      std::fprintf(n, "\n");
      std::fclose(n);
      FILE* h = std::fopen((p + "_sched.f64").c_str(), "wb");
      FILE* m2 = c > 4 ? std::fopen((p + "_limits.f64").c_str(), "wb") : nullptr;  // step well bhp_limit ref_depth dir per row of _sched
      for (int q = 0; q < sc.n_steps(); ++q)
        for (auto& w : sc.step(q).wells) {
          int id = -1;
          for (size_t i = 0; i < nm.size(); ++i) if (nm[i] == w.name) id = (int)i;
          auto& t = w.state;
          const bool gas = t.type == WellType::Injector && t.inj_phase == InjectedPhase::Gas;
          for (auto& m : w.completions) {
            double r[15] = {(double)q, (double)id, (double)(t.type == WellType::Injector), (double)(int)t.inj_phase, (double)(int)t.mode,
                            (double)t.open, t.orat * u.liq, t.wrat * u.liq, t.grat * u.gas, t.surface_rate * (gas ? u.gas : u.liq),
                            (double)m.cell, m.wi * u.trans, (double)m.open, t.efficiency, (double)t.historical};
            std::fwrite(r, 8, 15, h);
            if (m2) {
              double x[4] = {t.bhp_limit * u.p, w.ref_depth >= 0 ? w.ref_depth * u.len : -1.0, t.lrat * u.liq, t.resv * u.liq};
              std::fwrite(x, 8, 4, m2);
            }
          }
        }
      std::fclose(h);
      if (m2) std::fclose(m2);
      if (c > 4) model(v[1], v[4], p, g, sc, u);
    }
    std::printf("%s", g.summary().c_str());
    std::printf("units %d\n", (int)g.units());
    return 0;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "export_model: %s\n", e.what());
    return 1;
  }
}
