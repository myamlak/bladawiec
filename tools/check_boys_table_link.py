#!/usr/bin/env python3
"""Check that every Boys coefficient data reference in a shared-avx2 consumer
object has a definition in the consumer-side table archive.

Why: in the MSVC shared, non-dispatch AVX2 image an executable's precompiled
header can instantiate an inline Boys body that refers to a coefficient table's
data symbol. An import library cannot serve a direct data reference whose
declaration carries no __declspec(dllimport), so the consumer link needs the
definitions from qcx-boys-table-definitions.lib. This check reads the consumer
objects' symbol tables, collects the externally undefined Boys coefficient data
names, reads the archive's defined names, and asserts every reference is
covered. The successful link of the executable is the final authority; this
check names the missing decorated symbol when a link would fail for this class
of reason.

The archive's own anchor symbols (qcx_boys_table_anchor_*) and the table data
are data, not function bodies; nothing here judges the tier-object rule.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

# MSVC decoration for a Boys coefficient table: a data symbol in namespace
# boys::detail or boys::detail::f32, named k*. Both the declared group arrays
# (kCoeffs, kFlatCoeffs, ...) and no other Boys name matches this family.
BOYS_DATA = re.compile(r"^\?k[A-Za-z0-9_]*@(?:f32@)?detail@boys@@")


def run_symbols(tool: str, path: Path) -> str:
    result = subprocess.run(
        [tool, "-dump", "-symbols", str(path)]
        if Path(tool).name.lower().startswith("link")
        else [tool, "/symbols", str(path)],
        capture_output=True,
        text=True,
        errors="replace",
        check=False,
    )
    if result.returncode != 0:
        raise SystemExit(f"{tool} failed on {path}: {result.stderr.strip()[:400]}")
    return result.stdout


def boys_symbols(text: str) -> tuple[set[str], set[str]]:
    """Return (undefined, defined) Boys data names in one symbol dump."""
    undefined: set[str] = set()
    defined: set[str] = set()
    for line in text.splitlines():
        if "|" not in line:
            continue
        name = line.rsplit("|", 1)[1].strip()
        if not BOYS_DATA.match(name):
            continue
        body = line.rsplit("|", 1)[0]
        if "UNDEF" in body:
            undefined.add(name)
        elif "SECT" in body:
            defined.add(name)
    return undefined, defined


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", required=True)
    parser.add_argument("--target", action="append", default=[])
    parser.add_argument("--tool", default="dumpbin")
    args = parser.parse_args()

    build = Path(args.build_dir)
    targets = args.target or ["qcx-bench-fock-hot", "qcx-integrals-tests"]

    archives = list(build.rglob("qcx-boys-table-definitions.lib")) + list(
        build.rglob("libqcx-boys-table-definitions.a")
    )
    if not archives:
        print("MISSING ARCHIVE: qcx-boys-table-definitions was not built", file=sys.stderr)
        return 1

    _, archive_defined = boys_symbols(run_symbols(args.tool, archives[0]))
    print(f"archive: {archives[0]} defines {len(archive_defined)} Boys table symbol(s)")

    failures = 0
    for target in targets:
        # Ninja puts objects under CMakeFiles/<target>.dir; the Visual Studio
        # generator puts them under <target>.dir/<Config>. Match both.
        objects = (
            sorted(build.glob(f"**/CMakeFiles/{target}.dir/**/*.obj"))
            + sorted(build.glob(f"**/{target}.dir/**/*.obj"))
            + sorted(build.glob(f"**/CMakeFiles/{target}.dir/**/*.o"))
        )
        if not objects:
            print(f"FAIL {target}: no object files found under {build}", file=sys.stderr)
            failures += 1
            continue
        referenced: set[str] = set()
        for obj in objects:
            undefined, _ = boys_symbols(run_symbols(args.tool, obj))
            referenced |= undefined
        missing = referenced - archive_defined
        print(
            f"{target}: {len(objects)} object(s), {len(referenced)} Boys table "
            f"reference(s), missing {len(missing)}"
        )
        for name in sorted(missing):
            print(f"  MISSING {name}", file=sys.stderr)
        failures += 1 if missing else 0

    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
