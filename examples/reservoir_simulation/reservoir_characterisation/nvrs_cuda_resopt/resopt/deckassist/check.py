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

"""Lint NVRS decks and resopt YAML configs, and write the editor schemas.

    python -m resopt.deckassist.check decks/NORNE.DATA config/resopt.yaml   # lint, exit 1 on errors
    python -m resopt.deckassist.check --all                                  # every deck and config
    python -m resopt.deckassist.check --editor                               # schemas + VS Code setup

A deck is checked against the keyword database built from the NVRS parser (unknown
keywords, values outside the admissible set, lists and arrays not closed by '/').
A YAML config is checked against the reference config it follows: every key must exist
there, a value must have the same type, and a key with a known choice set must take one
of its values.  The same reference configs give the JSON schemas, so an editor with a
YAML language server (VS Code: Red Hat YAML) completes keys and values and shows each
key's comment as hover help.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from ruamel.yaml import YAML

from resopt import paths
from resopt.app.config_schema import BOOL_PAIRS, CHOICES, CHOICES_BY_PATH, _leading_comments


def _choices(key: str, path: str):
    """The choice set of a key at a dotted path (a path-specific set wins)."""
    return CHOICES_BY_PATH.get(path) or CHOICES.get(key)
from resopt.deckassist.lint import lint as lint_deck
from resopt.deckassist.llm_help import keyword_db

ROOT = paths.ROOT
SCHEMAS = ROOT / "schemas"
# reference config -> (schema file, files it governs, as VS Code globs relative to ROOT)
# The resopt reference is the union of the shipped configs: resopt.yaml first (its values and
# comments win), then the keys only the SMALL3P and Norne placement configs use.
RESOPT_EXTRA = [ROOT / "config" / "small3p.yaml", ROOT / "runs" / "norne_wf" / "placement.yaml"]
REFERENCES = {
    "resopt": (ROOT / "config" / "resopt.yaml", "resopt.schema.json",
               ["config/*.yaml", "runs/norne_wf/placement.yaml"]),
    "norne": (ROOT / "surrogate" / "src" / "conf" / "DECK_CONFIG.yaml", "norne_deck_config.schema.json",
              ["surrogate/src/conf/DECK_CONFIG.yaml"]),
}


def _load(p: Path):
    return YAML(typ="safe").load(p.read_text(encoding="utf-8"))


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in (b or {}).items():
        if k not in out:
            out[k] = v
        elif isinstance(out[k], dict) and isinstance(v, dict):
            out[k] = _merge(out[k], v)
    return out


def _reference(ref: Path):
    """(merged data, help by dotted path) of a reference config."""
    data, lead = _load(ref), _leading_comments(ref)
    if ref == REFERENCES["resopt"][0]:
        for x in RESOPT_EXTRA:
            if x.exists():
                data = _merge(data, _load(x))
                for k, v in _leading_comments(x).items():
                    lead.setdefault(k, v)
    return data, lead


def _type_schema(key: str, v, help_: str, path: str = "") -> dict:
    s: dict = {"description": help_} if help_ else {}
    ch = _choices(key, path)
    if ch and str(v) in [str(o) for o in ch]:
        s["enum"] = ch
        return s
    if isinstance(v, bool):
        s["type"] = "boolean"
    elif isinstance(v, str):
        for on, off in BOOL_PAIRS:
            if v in (on, off):
                s["enum"] = [on, off]
                return s
        s["type"] = "string"
    elif isinstance(v, int):
        s["type"] = "integer"
    elif isinstance(v, float):
        s["type"] = "number"
    elif isinstance(v, list):
        s["type"] = "array"
    elif v is None:
        pass
    return s


def make_schema(ref: Path) -> dict:
    data, lead = _reference(ref)

    def node(d, prefix):
        props = {}
        for k, v in d.items():
            p = f"{prefix}.{k}" if prefix else str(k)
            if isinstance(v, dict):
                props[str(k)] = {"type": "object", "description": lead.get(p, ""), **node(v, p)}
            else:
                props[str(k)] = _type_schema(str(k), v, lead.get(p, ""), p)
        return {"properties": props}

    return {"$schema": "http://json-schema.org/draft-07/schema#", "title": ref.name, "type": "object",
            **node(data, "")}


def check_yaml(p: Path, ref: Path) -> tuple[list[str], list[str]]:
    """(errors, warnings) of config p against the reference config ref."""
    errs, warns = [], []
    try:
        data = _load(p)
    except Exception as e:  # YAML syntax
        return [f"{p}: YAML syntax: {e}"], []
    refd = _reference(ref)[0]

    def walk(d, r, prefix):
        for k, v in (d or {}).items():
            path = f"{prefix}.{k}" if prefix else str(k)
            if k not in r:
                warns.append(f"{p}: key '{path}' is in no shipped config; check the spelling (the pipeline ignores keys it does not read)")
                continue
            rv = r[k]
            if isinstance(rv, dict):
                if not isinstance(v, dict):
                    errs.append(f"{p}: '{path}' must be a section")
                else:
                    walk(v, rv, path)
                continue
            ch = _choices(str(k), path)
            if ch and str(rv) in [str(o) for o in ch] and str(v) not in [str(o) for o in ch]:
                errs.append(f"{p}: '{path}' = {v!r}; allowed: {', '.join(map(str, ch))}")
            elif isinstance(rv, bool) != isinstance(v, bool) or \
                    (isinstance(rv, (int, float)) and not isinstance(rv, bool) and not isinstance(v, (int, float))) or \
                    (isinstance(rv, list) and not isinstance(v, list)):
                errs.append(f"{p}: '{path}' = {v!r} should be a {type(rv).__name__} like {rv!r}")
    walk(data, refd, "")
    return errs, warns


def ref_for(p: Path) -> Path:
    return REFERENCES["norne"][0] if p.name == "DECK_CONFIG.yaml" else REFERENCES["resopt"][0]


def write_editor_files() -> list[Path]:
    """JSON schemas, VS Code settings and NVRS deck snippets."""
    out = []
    SCHEMAS.mkdir(exist_ok=True)
    yaml_map = {}
    for _, (ref, name, globs) in REFERENCES.items():
        f = SCHEMAS / name
        f.write_text(json.dumps(make_schema(ref), indent=1), encoding="utf-8")
        out.append(f)
        yaml_map[f"./schemas/{name}"] = globs
    snippets = {}
    for k, e in sorted(keyword_db().items()):
        vals = sorted({v.upper() for v in (e.get("values") or [])})
        if e.get("kind") == "nvrs":
            body = f"{k} " + ("${1|" + ",".join(vals) + "|}" if vals else "${1:" + str(e.get("default") or "") + "}")
        elif "\n" in (e.get("syntax") or ""):
            body = [k, "  $0", "/"]
        else:
            body = k
        snippets[k] = {"prefix": k, "body": body, "description": (e.get("description") or "")[:300],
                       "scope": "nvrs-deck"}
    vs = ROOT / ".vscode"
    vs.mkdir(exist_ok=True)
    (vs / "nvrs-deck.code-snippets").write_text(json.dumps(snippets, indent=1), encoding="utf-8")
    settings = {
        "yaml.schemas": yaml_map,
        "files.associations": {"*.DATA": "nvrs-deck", "*.INC": "nvrs-deck"},
        "editor.quickSuggestions": {"other": True, "comments": False, "strings": True},
    }
    (vs / "settings.json").write_text(json.dumps(settings, indent=1), encoding="utf-8")
    (vs / "extensions.json").write_text(json.dumps({"recommendations": ["redhat.vscode-yaml"]}, indent=1),
                                        encoding="utf-8")
    out += [vs / "nvrs-deck.code-snippets", vs / "settings.json", vs / "extensions.json"]
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("files", nargs="*", type=Path)
    ap.add_argument("--all", action="store_true", help="every deck in decks/ and every config")
    ap.add_argument("--editor", action="store_true", help="write schemas/ and .vscode/ for completion")
    a = ap.parse_args(argv)
    if a.editor:
        for f in write_editor_files():
            print(f"  wrote {f.relative_to(ROOT)}")
    files = list(a.files)
    if a.all:
        files += sorted(paths.DECKS.glob("*.DATA")) + sorted((ROOT / "config").glob("*.yaml"))
        files += [ROOT / "runs" / "norne_wf" / "placement.yaml", REFERENCES["norne"][0]]
    n_err = n_warn = 0
    for f in files:
        f = Path(f)
        if f.suffix.upper() == ".DATA":
            for d in lint_deck(paths.deck_text(f) if f.exists() else ""):
                tag = d["severity"].upper()
                print(f"{f}:{d['line']}:{d['col']}: {tag}: {d['message']}")
                n_err += tag == "ERROR"
                n_warn += tag != "ERROR"
        elif f.suffix.lower() in (".yaml", ".yml"):
            ref = ref_for(f)
            errs, warns = check_yaml(f, ref)
            for e in errs:
                print(f"{e}: ERROR")
            for w in warns:
                print(f"{w}: WARNING")
            n_err += len(errs)
            n_warn += len(warns)
        else:
            print(f"{f}: skipped (not .DATA or .yaml)")
    if files:
        print(f"{len(files)} file(s): {n_err} error(s), {n_warn} warning(s)")
    return 1 if n_err else 0


if __name__ == "__main__":
    sys.exit(main())
