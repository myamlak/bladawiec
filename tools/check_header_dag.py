#!/usr/bin/env python3
"""The module DAG, checked on #include lines rather than on CMake link names.

tools/check_dag.py reads each module's CMakeLists.txt for `qcx-<module>` names.
That catches a forbidden LINK, but not a forbidden INCLUDE: a header-only use of
a module to the right (a template, an inline function, a constant) compiles
through a transitive include path and links nothing, so the CMake scan never
sees it. This check reads the includes themselves.

For every first-party module M in ORDER, every file under M/include, M/src and
M/tests is scanned for `#include "qcx/<x>/..."` and `#include <qcx/<x>/...>`;
`qcx/error.hpp` and `qcx/logging.hpp` belong to core. An include of a module
to the right of M in ORDER is a violation. ORDER is imported from
tools/check_dag.py, never copied.

Exit 0 when no module includes a module to its right, 1 otherwise.
"""

from __future__ import annotations

import importlib.util
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
_SPEC = importlib.util.spec_from_file_location("check_dag", Path(__file__).resolve().parent / "check_dag.py")
_DAG = importlib.util.module_from_spec(_SPEC)
_SPEC.loader.exec_module(_DAG)
ORDER: list[str] = _DAG.ORDER
RANK = {m: i for i, m in enumerate(ORDER)}
CORE_HEADERS = {"error.hpp", "logging.hpp", "refusal.hpp"}
INCLUDE = re.compile(r'^\s*#\s*include\s*[<"]qcx/([A-Za-z0-9_]+)(/|\.hpp)', re.MULTILINE)
SUFFIXES = {".hpp", ".h", ".cpp", ".cu", ".cuh", ".def"}


def module_of(token: str, slash: str) -> str | None:
    if slash == ".hpp":
        return "core" if f"{token}.hpp" in CORE_HEADERS else None
    return token if token in RANK else None


def main() -> int:
    violations = []

    for module in ORDER:
        for part in ("include", "src", "tests"):
            base = ROOT / module / part
            if not base.is_dir():
                continue
            for path in sorted(base.rglob("*")):
                if path.suffix not in SUFFIXES or not path.is_file():
                    continue
                text = path.read_text(encoding="utf-8", errors="replace")
                for match in INCLUDE.finditer(text):
                    target = module_of(match.group(1), match.group(2))
                    if target is not None and RANK[target] > RANK[module]:
                        line = text.count("\n", 0, match.start()) + 1
                        violations.append(f"{path.relative_to(ROOT)}:{line}: {module} includes {target}")

    if violations:
        print("Header DAG violations found:")
        for v in violations:
            print(f"  {v}")
        return 1
    print(f"Header DAG OK ({len(ORDER)} modules)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
