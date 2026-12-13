#!/usr/bin/env python3
"""Checks the composed qcx shared library's export surface (seam S14, ELF).

The rule (tools/qcx_exports.map states it in full):

  * exported: the qcx:: symbols, the standard library's instantiations, and the
    boys instruction-set tier guard (boys::detail::tier_guard), whose single
    registry is how a consumer compiled at another tier is refused at start-up;
  * hidden: every other boys symbol (the kernels' instantiations are compiled at
    the library's tier - a "tier token") and the vendored header libraries'
    instantiations (Eigen, nlohmann, toml++). spdlog stays exported: its
    registry is process-wide state.

The check fails when a hidden prefix is exported, when the tier guard's registry
is NOT exported (the guard would silently stop working across the image), or
when the Calculation entry points the binding calls are missing.

  python tools/check_export_surface.py build/.../libqcx.so
"""

from __future__ import annotations

import subprocess
import sys

# Itanium-mangled prefixes. Nested names carry an optional K (const) or a
# local-entity Z prefix; both are matched by stripping them below.
TIER_TOKEN = "a boys kernel instantiation or boys::detail symbol (a tier token)"
HIDDEN = {
    "5Eigen": "an Eigen instantiation",
    "8nlohmann": "a nlohmann::json instantiation",
    "4toml": "a toml++ instantiation",
}
ALLOWED = ("4boys6detail10tier_guard",)
REQUIRED = {
    "boys::detail::tier_guard::Announced()::registry":
        "the tier guard's registry (without it a mixed-tier consumer is not refused)",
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


def is_tier_token(body: str) -> bool:
    """Whether a nested name in namespace boys is one the rule hides.

    Allowed: a plain boys:: function or class member (strong code the boys
    sources define) and the tier guard. Hidden: boys::detail (kernels,
    tables, availability caches) and any template instantiation directly in
    namespace boys (mangled <len><name>I...), whose code is compiled at the
    library's instruction-set tier.
    """
    if not body.startswith("4boys") or body.startswith(ALLOWED):
        return False
    rest = body[len("4boys"):]
    digits = ""
    while rest and rest[0].isdigit():
        digits, rest = digits + rest[0], rest[1:]
    if not digits:
        return True
    name, rest = rest[: int(digits)], rest[int(digits):]
    return name == "detail" or rest.startswith("I")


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
        if body is None or body.startswith(ALLOWED):
            continue
        if is_tier_token(body):
            failures[TIER_TOKEN] = failures.get(TIER_TOKEN, 0) + 1
            examples.setdefault(TIER_TOKEN, symbol)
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

    print("export surface: OK (no tier token, no vendored instantiation, guard and API present)")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
