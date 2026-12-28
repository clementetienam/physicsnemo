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

// Authors: Clement Etienam, Tsubasa Onishi, Oleg Ovcharenko,
//          Nick Luiken, Issam Said
//
// test_solver_keywords.cpp -- the stage-1 library keywords of the NVRS deck.
//
// LINSOLVER picks which multigrid sits inside CPR, and each library carries its
// own knobs.  A typo in one of them must stop the run, not silently select a
// default: a benchmark labelled "Ginkgo FP16" that actually ran FP32, or AmgX,
// is worse than no benchmark.  So every accepted spelling is checked to land
// in the Deck, and every rejected one to throw.
//
//   g++ -O2 -std=c++17 -I../include test_solver_keywords.cpp ../src/deck.cpp -o t && ./t

#include "deck.hpp"

#include <cstdio>
#include <fstream>
#include <stdexcept>
#include <string>

using namespace nvrs;

namespace {

int g_checks = 0, g_failures = 0;

void check(bool ok, const std::string& what) {
  ++g_checks;
  if (!ok) { ++g_failures; std::printf("  FAIL  %s\n", what.c_str()); }
  else      std::printf("  ok    %s\n", what.c_str());
}

const char* kPath = "test_solver_keywords.DATA";

Deck parse_text(const std::string& body) {
  {
    std::ofstream f(kPath);
    f << body;
  }
  return parse_deck(kPath);
}

bool throws(const std::string& body) {
  try {
    (void)parse_text(body);
  } catch (const std::exception&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  std::printf("LINSOLVER and the stage-1 library keywords\n");

  {
    const Deck d = parse_text("");
    check(d.backend == 1, "default stage-1 library is AmgX");
    check(d.ginkgo_precision == 16, "default GINKGOPREC is 16");
  }

  for (const char* v : {"AMGX", "amgx", "1"})
    check(parse_text(std::string("LINSOLVER ") + v + "\n").backend == 1,
          std::string("LINSOLVER ") + v + " selects AmgX");
  for (const char* v : {"HYPRE", "hypre", "0"})
    check(parse_text(std::string("LINSOLVER ") + v + "\n").backend == 0,
          std::string("LINSOLVER ") + v + " selects HYPRE");
  for (const char* v : {"GINKGO", "ginkgo", "Ginkgo", "2"})
    check(parse_text(std::string("LINSOLVER ") + v + "\n").backend == 2,
          std::string("LINSOLVER ") + v + " selects Ginkgo");
  check(parse_text("AMGLIB GINKGO\n").backend == 2, "AMGLIB is an alias");

  for (const char* v : {"32", "FP32", "single"})
    check(parse_text(std::string("GINKGOPREC ") + v + "\n").ginkgo_precision == 32,
          std::string("GINKGOPREC ") + v + " is FP32");
  for (const char* v : {"16", "fp16", "HALF"})
    check(parse_text(std::string("GINKGOPREC ") + v + "\n").ginkgo_precision == 16,
          std::string("GINKGOPREC ") + v + " is FP16");

  check(throws("LINSOLVER AMGXX\n"), "LINSOLVER typo is rejected");
  check(throws("LINSOLVER 7\n"), "LINSOLVER 7 is rejected");
  check(throws("GINKGOPREC 8\n"), "GINKGOPREC 8 is rejected");
  check(throws("GINKGOPREC FP64\n"), "GINKGOPREC FP64 is rejected");

  // The Tensor Core keywords parse in every build; only the run needs TENSORCORE=1.
  check(parse_text("JACOBIAN TENSORCORE\n").jacobian == 2, "JACOBIAN TENSORCORE");
  check(parse_text("JACOBIAN ANALYTIC\n").jacobian == 1, "JACOBIAN ANALYTIC");
  check(parse_text("JACOBIAN ANALYTIC\nJACOBIAN TENSORCORE\n").jacobian == 2,
        "the last JACOBIAN in a deck wins");
  check(parse_text("TCPRECISION TF32\n").tc_precision == 32, "TCPRECISION TF32");
  check(parse_text("TCPRECISION FP32\n").tc_precision == 0, "TCPRECISION FP32");
  check(parse_text("TCVALIDATE 1\n").tc_validate == 1, "TCVALIDATE 1");
  check(parse_text("\n").tc_validate == 0, "TCVALIDATE is off by default");
  check(throws("JACOBIAN TENSORCOREX\n"), "JACOBIAN typo is rejected");
  check(throws("TCPRECISION FP16\n"), "TCPRECISION FP16 is rejected");

  // A deck that cannot be honoured stops the run unless STRICT 0 is given.
  const std::string good =
      "SWOF\n0.2 1.0 0.0\n0.5 0.4 0.1\n0.8 0.0 0.4\n/\n";
  const std::string swapped =
      "SWOF\n0.2 0.0 1.0\n0.5 0.1 0.4\n0.8 0.4 0.0\n/\n";
  check(parse_text("").strict == 1, "STRICT is on by default");
  check(parse_text(good).swof.size() == 3, "a valid SWOF is read");
  check(throws(swapped), "SWOF in ECLIPSE column order is rejected");
  check(parse_text(swapped + "STRICT 0\n").swof.size() == 3,
        "STRICT 0 accepts it");
  check(throws("SWOF\n0.5 1.0 0.0\n0.2 0.4 0.1\n/\n"),
        "decreasing saturation is rejected");
  check(throws("NEWTONTOLL 1e-3\n"), "an unknown scalar keyword is rejected");
  check(throws("PVTX\n1 2 3\n/\n"), "an unknown list keyword is rejected");
  check(throws("WELLS\n1 1 -1\n/\n"), "a short WELLS record is rejected");
  check(!throws("RUNSPEC\nNX 4\nSOLVER\nLINTOL 1e-3\nCONNLIST 1\n"),
        "section headers and CONNLIST are accepted");
  check(!throws("NEWTONTOLL 1e-3\nSTRICT 0\n"), "STRICT 0 only warns");
  check(unsupported_physics({"WTEST", "WELSEGS", "AQUCT", "WELSEGS"}) ==
            std::vector<std::string>({"AQUCT", "WELSEGS"}),
        "unsupported physics is picked out of the skipped keywords");

  std::remove(kPath);
  std::printf("\n%d checks, %d failures\n", g_checks, g_failures);
  return g_failures ? 1 : 0;
}
