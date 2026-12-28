# SPDX-FileCopyrightText: Copyright (c) 2024 - 2027 NVIDIA CORPORATION & AFFILIATES.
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

"""LLM help for NVRS-CUDA deck keywords, grounded in the keyword database.

The database built from deck.cpp / deck.hpp is placed in a cached system prompt,
so answers come from what the NVRS parser actually does (defaults, admissible
values, errors) rather than from generic ECLIPSE knowledge.  Without Anthropic
credentials every call degrades to the database text, so the editor still works.

Credentials are resolved by the SDK (ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or
an ``ant auth login`` profile).
"""

from __future__ import annotations

import json
import os
from functools import lru_cache
from pathlib import Path

MODEL = os.environ.get("RESOPT_LLM_MODEL", "claude-opus-5-5")
DB_PATH = Path(__file__).with_name("keywords.json")

SYSTEM_PREAMBLE = """You help reservoir engineers write input decks for NVRS-CUDA, a GPU \
black-oil and compositional reservoir simulator that reads ECLIPSE/OPM-format decks plus \
its own solver keywords.

Ground every answer in the keyword database below. It was generated from the simulator's \
parser source, so its defaults, admissible values and error messages are authoritative. \
If a keyword is not in the database, say that NVRS does not read it (a run deck with \
an unknown keyword stops the run unless STRICT is 0) instead of guessing what it does. Use the units the deck declares \
(METRIC or FIELD).

When asked to explain a keyword: one-paragraph meaning, the syntax line, the default, the \
admissible values, and one short example. When asked to review a deck fragment: list \
concrete problems (unknown keyword, value outside the admissible set, missing terminating \
slash, conflicting options) with the line they occur on, then a corrected fragment. Keep \
answers short and plain; no preamble.

KEYWORD DATABASE (JSON):
"""


@lru_cache(maxsize=1)
def keyword_db() -> dict:
    return json.loads(DB_PATH.read_text(encoding="utf-8"))["keywords"]


def offline_answer(keyword: str) -> str:
    e = keyword_db().get(keyword.upper())
    if not e:
        return f"{keyword}: NVRS does not read this keyword (an unknown keyword in a run deck stops the run unless STRICT is 0)."
    parts = [f"{e['keyword']} ({e['kind']})", e["description"], f"Syntax: {e['syntax']}"]
    if e.get("default") is not None:
        parts.append(f"Default: {e['default']}")
    if e.get("values"):
        parts.append("Values: " + ", ".join(e["values"]))
    return "\n".join(parts)


@lru_cache(maxsize=1)
def _client():
    try:
        import anthropic
    except ImportError:
        return None
    try:
        c = anthropic.Anthropic()
    except Exception:  # no credentials resolvable
        return None
    # The client builds even with nothing to authenticate with and only fails on the first
    # request, so look for a credential: a key, a token, or an `ant auth login` profile.
    prof = Path(os.environ.get("ANTHROPIC_CONFIG_DIR") or Path.home() / ".config" / "anthropic")
    if getattr(c, "api_key", None) or getattr(c, "auth_token", None) or os.environ.get("ANTHROPIC_PROFILE") \
            or (prof.exists() and any(prof.rglob("*"))):
        return c
    return None


def ask(question: str, deck_excerpt: str | None = None) -> dict:
    """Answer a question about NVRS keywords. Returns {'answer', 'source'}."""
    client = _client()
    if client is None:
        word = question.strip().split()[0] if question.strip() else ""
        return {"answer": offline_answer(word), "source": "database (no LLM credentials)"}

    import anthropic

    content = question if not deck_excerpt else f"{question}\n\nDeck fragment:\n```\n{deck_excerpt}\n```"
    system = [{
        "type": "text",
        "text": SYSTEM_PREAMBLE + json.dumps(keyword_db(), separators=(",", ":")),
        "cache_control": {"type": "ephemeral"},  # the database is the stable prefix
    }]
    try:
        resp = client.beta.messages.create(
            model=MODEL,
            max_tokens=16000,
            system=system,
            messages=[{"role": "user", "content": content}],
            output_config={"effort": "low"},  # short reference answers
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.RateLimitError:
        return {"answer": "Rate limited; try again shortly.", "source": "error"}
    except anthropic.APIStatusError as e:
        return {"answer": f"API error {e.status_code}: {e.message}", "source": "error"}
    except (anthropic.APIConnectionError, TypeError):
        word = question.strip().split()[0] if question.strip() else ""
        return {"answer": offline_answer(word), "source": "database (LLM not reachable)"}

    if resp.stop_reason == "refusal":
        return {"answer": "The model declined this request.", "source": "refusal"}
    text = "".join(b.text for b in resp.content if b.type == "text")
    return {"answer": text, "source": resp.model}


COMPLETE_PREAMBLE = """You complete NVRS-CUDA input decks and NVRS_CUDA_RESOPT YAML configs inline, \
like an editor's ghost text. You are given the text before the cursor and the text after it. \
Reply with only the characters to insert at the cursor: no explanation, no code fences, no \
repetition of text already before the cursor. Keep it short: finish the current line, or at most \
one keyword block (a keyword, its record lines and its closing slash). Use only keywords and \
values in the database below; respect the deck's units. If nothing useful fits, reply with an \
empty string.

KEYWORD DATABASE (JSON):
"""


def complete(before: str, after: str = "", kind: str = "deck") -> dict:
    """Inline completion for the editor: {'text', 'source'}.  Empty text when no LLM."""
    client = _client()
    if client is None:
        return {"text": "", "source": "no LLM credentials"}
    import anthropic

    system = [{
        "type": "text",
        "text": COMPLETE_PREAMBLE + json.dumps(keyword_db(), separators=(",", ":")),
        "cache_control": {"type": "ephemeral"},
    }]
    user = (f"File type: {'NVRS deck' if kind == 'deck' else 'resopt YAML'}\n"
            f"<before>\n{before[-6000:]}</before>\n<after>\n{after[:1500]}</after>")
    try:
        resp = client.beta.messages.create(
            model=MODEL,
            max_tokens=4000,
            system=system,
            messages=[{"role": "user", "content": user}],
            output_config={"effort": "low"},
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
        )
    except anthropic.APIConnectionError:
        return {"text": "", "source": "API unreachable"}
    except TypeError:  # credentials not resolvable after all
        return {"text": "", "source": "no LLM credentials"}
    except anthropic.APIStatusError as e:
        return {"text": "", "source": f"API error {e.status_code}"}
    if resp.stop_reason == "refusal":
        return {"text": "", "source": "refusal"}
    text = "".join(b.text for b in resp.content if b.type == "text")
    text = text.strip("\n") if text.strip() else ""
    if text.startswith("```"):
        text = "\n".join(l for l in text.splitlines() if not l.startswith("```"))
    return {"text": text, "source": resp.model}
