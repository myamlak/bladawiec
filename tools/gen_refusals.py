#!/usr/bin/env python3
"""Reads every module's refusals.def, checks the rows and renders docs/refusals.md.

Each module declares its named refusals once, as X-macro rows:

    QcxRefusal(Name, "module.slug", kCode, kPhaseN | kContract | kOutOfScope, "summary")

The C++ constants come from the X-macro itself (<module>/include/qcx/<module>/
refusals.hpp), so nothing C++ is generated. This script is the table's gate and
its renderer:

  * every id is unique across the tree and starts with its module's name;
  * every Name is unique within its module and PascalCase;
  * the code is one of qcx::ErrorCode's enumerators;
  * the phase is a qcx::OwningPhase enumerator: kPhase2..kPhase8, kContract
    (a refusal that is correct behaviour: an invalid input, a gate, a stale
    state) or kOutOfScope (ruled out of the programme). A kUnimplemented row
    is debt and must not be kContract (every debt carries a
    phase). The C++ expansion static_asserts the same rule
    (qcx::IsWellFormedRefusal), so this is the table's second gate, not its
    only one;
  * the summary is one non-empty line.

  python tools/gen_refusals.py --root .            # write docs/refusals.md
  python tools/gen_refusals.py --root . --check    # fail if the committed file differs
  python tools/gen_refusals.py --root . --json out.json   # the catalog, for the record

Regeneration is local-only (CONTRIBUTING rule 6); CI runs --check.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

MODULES = [
    "core", "backend", "memory", "linalg", "tensorstore", "molecule", "symmetry", "basisset", "grid",
    "dispersion", "integrals", "scf", "response", "storage", "io", "properties", "driver",
]
CODES = {"kInvalidArgument", "kConvergenceFailure", "kIOError", "kUnimplemented",
         "kDeviceError", "kOutOfMemory", "kInternalError"}
PHASES = {f"kPhase{n}": f"Phase {n}" for n in range(2, 9)}
PHASES.update({"kContract": "contract", "kOutOfScope": "out of scope"})
ROW = re.compile(
    r'QcxRefusal\(\s*(?P<name>\w+)\s*,\s*"(?P<id>[^"]+)"\s*,\s*(?P<code>\w+)\s*,\s*'
    r'(?P<phase>\w+)\s*,\s*(?P<summary>(?:"(?:\\.|[^"\\])*"\s*)+)\)',
    re.S,
)
ID = re.compile(r"^[a-z0-9]+(\.[a-z0-9]+(-[a-z0-9]+)*)+$")
PASCAL = re.compile(r"^[A-Z][A-Za-z0-9]*$")


def strip_comments(text: str) -> str:
    return re.sub(r"//[^\n]*", "", text)


def read_rows(root: Path) -> tuple[list[dict], list[str]]:
    rows, errors = [], []
    for module in MODULES:
        path = root / module / "include" / "qcx" / module / "refusals.def"
        if not path.is_file():
            continue
        text = strip_comments(path.read_text(encoding="utf-8"))
        consumed = 0
        for m in ROW.finditer(text):
            consumed += 1
            summary = "".join(re.findall(r'"((?:\\.|[^"\\])*)"', m.group("summary")))
            rows.append({
                "module": module, "name": m.group("name"), "id": m.group("id"),
                "code": m.group("code"), "phase": m.group("phase"), "summary": summary,
                "file": path.relative_to(root).as_posix(),
            })
        if text.count("QcxRefusal(") != consumed:
            errors.append(f"{path}: {text.count('QcxRefusal(') - consumed} row(s) do not parse")
    return rows, errors


def check(rows: list[dict]) -> list[str]:
    errors, ids, names = [], {}, {}
    for r in rows:
        where = f"{r['file']}: {r['name']}"
        if not ID.match(r["id"]) or not r["id"].startswith(r["module"] + "."):
            errors.append(f"{where}: id '{r['id']}' must be '{r['module']}.<slug>' in lower-case dotted/hyphenated form")
        if r["id"] in ids:
            errors.append(f"{where}: id '{r['id']}' already used by {ids[r['id']]}")
        ids[r["id"]] = where
        key = (r["module"], r["name"])
        if not PASCAL.match(r["name"]):
            errors.append(f"{where}: Name must be PascalCase (the constant is k{r['name']})")
        if key in names:
            errors.append(f"{where}: Name repeated in the module")
        names[key] = where
        if r["code"] not in CODES:
            errors.append(f"{where}: code '{r['code']}' is not a qcx::ErrorCode")
        if r["phase"] not in PHASES:
            errors.append(f"{where}: phase '{r['phase']}' must be kPhase2..kPhase8, kContract or kOutOfScope")
        if r["code"] == "kUnimplemented" and r["phase"] == "kContract":
            errors.append(f"{where}: a kUnimplemented refusal is debt and must name its phase")
        if not r["summary"].strip() or "\n" in r["summary"]:
            errors.append(f"{where}: the summary must be one non-empty line")
    return errors


def render(rows: list[dict]) -> str:
    digest = hashlib.sha256(json.dumps(rows, sort_keys=True).encode()).hexdigest()
    out = [
        "# Named refusals",
        "",
        "Every refused run reports a stable id in `qcx::Error::id`; tests match that id, never the",
        "prose. The code column is the `qcx::ErrorCode` category carried beside the id.",
        "",
        "Generated by `tools/gen_refusals.py` from the modules' `refusals.def`; do not edit by hand.",
        "",
        f"Catalog digest: `{digest[:16]}` ({len(rows)} refusals)",
        "",
    ]
    for module in MODULES:
        sel = [r for r in rows if r["module"] == module]
        if not sel:
            continue
        out += [f"## {module}", "", "| Id | Constant | Code | Summary |", "|---|---|---|---|"]
        for r in sel:
            out.append(f"| `{r['id']}` | `refusal::k{r['name']}` | `{r['code']}` | "
                       f"{r['summary'].replace('|', '\\|')} |")
        out.append("")
    return "\n".join(out)


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args(argv)
    rows, errors = read_rows(args.root)
    errors += check(rows)
    if errors:
        print("\n".join(errors), file=sys.stderr)
        return 1
    text = render(rows)
    target = args.root / "docs" / "refusals.md"
    if args.json:
        args.json.write_text(json.dumps(rows, indent=1))
    if args.check:
        if not target.is_file() or target.read_text(encoding="utf-8") != text:
            print(f"{target} is stale: run python tools/gen_refusals.py", file=sys.stderr)
            return 1
        print(f"refusals: {len(rows)} rows, {target} is current")
        return 0
    target.write_text(text, encoding="utf-8")
    print(f"wrote {target} ({len(rows)} refusals)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
