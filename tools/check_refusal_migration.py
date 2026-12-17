#!/usr/bin/env python3
"""The refusal-id migration's ratchet: unconverted kUnimplemented sites may only fall.

A kUnimplemented error is debt, so every one must become a
named refusal with an owning phase: a row in its module's refusals.def and a
`qcx::Refuse(refusal::kName, ...)` at the site. The migration is mechanical and
runs one module per maintenance PR in DAG order (tools/refusal_codemod.py writes
the worklist). Until it is finished, this check holds the line: it counts the
`ErrorCode::kUnimplemented` tokens left in each module's src/ and include/
(tests excluded; the refusals.def tables name the code without the prefix) and
fails when a module's count rises above tools/refusal_migration_baseline.txt.
The registry's own IsWellFormedRefusal predicate compares refusal.code ==
ErrorCode::kUnimplemented to reject a malformed kUnimplemented+contract row;
that comparison in core/include/qcx/refusal.hpp is not an unconverted site and
is excluded from the count.

  python tools/check_refusal_migration.py --root .            # check
  python tools/check_refusal_migration.py --root . --update   # lower the baseline after a migration PR

--update refuses to RAISE a count: a new unnamed kUnimplemented site is the
thing this exists to stop.
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

MODULES = [
    "core", "backend", "memory", "linalg", "tensorstore", "molecule", "symmetry", "basisset", "grid",
    "dispersion", "integrals", "scf", "response", "storage", "io", "properties", "driver",
]
TOKEN = re.compile(r"ErrorCode::kUnimplemented\b")
COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
BASELINE = Path("tools/refusal_migration_baseline.txt")


def count(root: Path) -> dict[str, int]:
    counts = {}
    # The registry's own predicate compares refusal.code == ErrorCode::kUnimplemented
    # to reject a malformed kUnimplemented+kContract row. That comparison is the
    # registry's machinery, not an unconverted refusal site, so the count skips it.
    registry_predicate = (root / "core" / "include" / "qcx" / "refusal.hpp").resolve()
    for module in MODULES:
        total = 0
        for sub in ("src", "include"):
            base = root / module / sub
            if not base.is_dir():
                continue
            for path in base.rglob("*"):
                if path.suffix in {".cpp", ".hpp", ".cu", ".cuh", ".h"}:
                    if path.resolve() == registry_predicate:
                        continue
                    text = COMMENT.sub("", path.read_text(encoding="utf-8", errors="replace"))
                    total += len(TOKEN.findall(text))
        counts[module] = total
    return counts


def read_baseline(path: Path) -> dict[str, int]:
    out = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line:
            module, value = line.split()
            out[module] = int(value)
    return out


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--root", type=Path, default=Path("."))
    ap.add_argument("--update", action="store_true")
    args = ap.parse_args(argv)
    counts = count(args.root)
    path = args.root / BASELINE
    baseline = read_baseline(path) if path.is_file() else {}
    risen = [m for m in MODULES if counts[m] > baseline.get(m, 0)]

    if args.update:
        if risen and baseline:
            print("refusing to raise the baseline for: " + ", ".join(risen), file=sys.stderr)
            return 1
        lines = ["# Unconverted ErrorCode::kUnimplemented tokens per module (src/ + include/).",
                 "# Written by tools/check_refusal_migration.py --update; may only fall."]
        lines += [f"{m} {counts[m]}" for m in MODULES]
        path.write_text("\n".join(lines) + "\n", encoding="utf-8")
        print(f"baseline written: {sum(counts.values())} unconverted sites")
        return 0

    for m in risen:
        print(f"{m}: {counts[m]} unconverted kUnimplemented sites, baseline {baseline.get(m, 0)}: "
              f"name the new refusal in {m}/include/qcx/{m}/refusals.def and return qcx::Refuse(...)",
              file=sys.stderr)
    print(f"refusal migration: {sum(counts.values())} unconverted kUnimplemented sites remain "
          f"({sum(1 for m in MODULES if counts[m] == 0)} of {len(MODULES)} modules done)")
    return 1 if risen else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
