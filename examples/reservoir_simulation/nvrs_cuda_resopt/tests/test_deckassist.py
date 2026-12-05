# SPDX-FileCopyrightText: Copyright (c) 2024 - 2026 NVIDIA CORPORATION & AFFILIATES.
# SPDX-FileCopyrightText: All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
#
# Author: Clement Etienam

from resopt.deckassist.lint import lint
from resopt.deckassist.llm_help import keyword_db, offline_answer


def test_db_has_solver_and_eclipse_keywords():
    db = keyword_db()
    for k in ("LINSOLVER", "DTSEQFILE", "JACOBIAN", "TCPRECISION", "COMPDAT", "WCONPROD", "RUNSPEC"):
        assert k in db and db[k]["description"]
    assert {"AMGX", "HYPRE", "GINKGO"} <= set(db["LINSOLVER"]["values"])


def test_lint_flags_bad_enum_unknown_and_unclosed():
    deck = "LINSOLVER PETSC\nFOOBAR 3\nLINTOL 1e-6\nCOMPDAT\n 'P1' 1 1 1 2 'OPEN' /\n"
    msgs = [d["message"] for d in lint(deck)]
    assert any("LINSOLVER accepts" in m for m in msgs)
    assert any(m.startswith("FOOBAR") for m in msgs)
    assert any("COMPDAT" in m and "not closed" in m for m in msgs)
    assert not any("LINTOL" in m for m in msgs)


def test_lint_clean_deck():
    assert lint("LINSOLVER AMGX\nJACOBIAN TENSORCORE\nDTSEQFILE dt.txt\nSWOF\n0.2 0 1 0\n1 1 0 0\n/\n") == []


def test_offline_answer():
    assert "AMGX" in offline_answer("linsolver")
    assert "does not read" in offline_answer("NOTAKEYWORD")
