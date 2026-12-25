#!/usr/bin/env python3
"""Checks the composed qcx shared library's export surface (seam S14, ELF).

The rule (tools/qcx_exports.map states it in full):

  * exported: the qcx:: symbols and the standard library's instantiations;
  * hidden: the instantiations of the Boys library and of the vendored header
    libraries (Eigen, nlohmann, toml++). spdlog stays exported: its
    registry is process-wide state.

The check fails when a hidden prefix is exported, or when the Calculation entry points the binding calls are missing.

  python tools/check_export_surface.py build/.../libqcx.so
"""

from __future__ import annotations

import subprocess
import sys

# Itanium-mangled prefixes. Nested names carry an optional K (const) or a
# local-entity Z prefix; both are matched by stripping them below.
HIDDEN = {
    "4boys": "a symbol of the Boys library",
    "5Eigen": "an Eigen instantiation",
    "8nlohmann": "a nlohmann::json instantiation",
    "4toml": "a toml++ instantiation",
}
REQUIRED = {
    "qcx::driver::Calculation::Create(":
        "Calculation::Create, the binding's first call",
    "qcx::driver::Calculation::MoveTo(": "Calculation::MoveTo",
    "qcx::driver::Calculation::Snapshot(": "Calculation::Snapshot",
}


def nested_body(symbol: str) -> str | None:
    """The part of a mangled name after _ZN / _ZNK / _ZZN / _ZGVZN, or None."""
    for head in ("_ZGVZNK", "_ZGVZN", "_ZZNK", "_ZZN", "_ZNK", "_ZN"):
        if symbol.startswith(head):
            return symbol[len(head):]
    return None


def defined_dynamic(path: str, demangle: bool) -> list[str]:
    args = ["nm", "-D", "--defined-only"] + (["-C"] if demangle else []) + [path]
    out = subprocess.run(args, check=True, capture_output=True, text=True).stdout
    names = []
    for line in out.splitlines():
        parts = line.split(maxsplit=2)
        if len(parts) == 3:
            names.append(parts[2])
    return names


def main(argv: list[str]) -> int:
    if len(argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2

    path = argv[1]
    mangled = defined_dynamic(path, demangle=False)
    demangled = defined_dynamic(path, demangle=True)
    failures: dict[str, int] = {}
    examples: dict[str, str] = {}

    for symbol in mangled:
        body = nested_body(symbol)
        if body is None:
            continue
        for prefix, what in HIDDEN.items():
            if body.startswith(prefix):
                failures[what] = failures.get(what, 0) + 1
                examples.setdefault(what, symbol)

    missing = [why for needle, why in REQUIRED.items()
               if not any(needle in name for name in demangled)]

    print(f"{path}: {len(mangled)} defined dynamic symbols")
    for what, count in sorted(failures.items()):
        print(f"  EXPORTED {count} x {what}, e.g. {examples[what]}")
    for why in missing:
        print(f"  MISSING {why}")

    if failures or missing:
        print("export surface: FAIL")
        return 1

    print("export surface: OK (no vendored instantiation, API present)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
