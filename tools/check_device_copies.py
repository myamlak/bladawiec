#!/usr/bin/env python3
"""Ratchet the host-device copy sites onto the counted copy layer.

Every host<->device copy in first-party source code must go through
AllocatorTraits<CudaTag>::CopyToHost / CopyFromHost (the counted layer of
memory/include/qcx/memory/cuda_allocator_traits.hpp), and a cuBLAS call
that returns a scalar to the host must run under device pointer mode so
the scalar lands in device scratch and comes back through that layer
instead of an uncounted synchronous copy. GEMMs remain in the default host
pointer mode because their alpha/beta arguments are host scalars.

Two rules, checked over the module sources (tests and benchmarks exempt):

  1. No raw cudaMemcpy* call and no cublasGetVector/Matrix or
     cublasSetVector/Matrix call outside cuda_allocator_traits.hpp.
  2. A scalar-returning cuBLAS call (dot, nrm2, asum, amax, amin families)
     appears only in a function that sets cublasSetPointerMode(...,
     CUBLAS_POINTER_MODE_DEVICE).

Comments and string literals are stripped before matching, so a prose
mention of cudaMemcpy is not a finding.

  python tools/check_device_copies.py --root .
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import check_dag  # noqa: E402  (the module ordering)

SOURCE_EXTENSIONS = {".c", ".cc", ".cpp", ".cxx", ".cu", ".cuh", ".h", ".hh", ".hpp", ".hxx"}

# The one file that is the counted copy layer itself.
COPY_LAYER = "memory/include/qcx/memory/cuda_allocator_traits.hpp"

RAW_COPY = re.compile(
    r"\bcudaMemcpy[A-Za-z0-9_]*\s*\("
    r"|\bcublas(?:Get|Set)(?:Vector|Matrix)(?:Async)?\s*\("
)
CUBLAS_CALL = re.compile(r"\b(cublas[A-Za-z0-9_]*)\s*\(")
SCALAR_RETURN_STEMS = ("dot", "nrm2", "asum", "amax", "amin")
POINTER_MODE_DEVICE = re.compile(
    r"\bcublasSetPointerMode\s*\([^,]+,\s*CUBLAS_POINTER_MODE_DEVICE\s*\)"
)


def strip_comments_and_strings(text: str) -> str:
    """Replaces comment and string contents with spaces, keeping newlines."""
    out = list(text)
    i = 0
    n = len(text)
    while i < n:
        c = text[i]
        nxt = text[i + 1] if i + 1 < n else ""
        if c == "/" and nxt == "/":
            while i < n and text[i] != "\n":
                out[i] = " "
                i += 1
        elif c == "/" and nxt == "*":
            out[i] = out[i + 1] = " "
            i += 2
            while i < n and not (text[i] == "*" and i + 1 < n and text[i + 1] == "/"):
                if text[i] != "\n":
                    out[i] = " "
                i += 1
            if i < n:
                out[i] = " "
                if i + 1 < n:
                    out[i + 1] = " "
                i += 2
        elif c in ('"', "'"):
            quote = c
            out[i] = " "
            i += 1
            while i < n and text[i] != quote:
                if text[i] == "\\" and i + 1 < n:
                    if text[i] != "\n":
                        out[i] = " "
                    i += 1
                if i < n and text[i] != "\n":
                    out[i] = " "
                i += 1
            if i < n:
                out[i] = " "
                i += 1
        else:
            i += 1
    return "".join(out)


def brace_pairs(text: str) -> list[tuple[int, int]]:
    pairs: list[tuple[int, int]] = []
    stack: list[int] = []
    for i, c in enumerate(text):
        if c == "{":
            stack.append(i)
        elif c == "}" and stack:
            pairs.append((stack.pop(), i))
    return pairs


def enclosing_function_block(
    text: str, pairs: list[tuple[int, int]], position: int
) -> tuple[int, int] | None:
    enclosing = [(o, c) for (o, c) in pairs if o < position < c]
    enclosing.sort(key=lambda pair: pair[0], reverse=True)
    for open_pos, close_pos in enclosing:
        j = open_pos - 1
        while j >= 0 and text[j].isspace():
            j -= 1
        if j >= 0 and text[j] == ")":
            return open_pos, close_pos
    return None


def first_party_sources(root: Path) -> list[Path]:
    files: list[Path] = []
    for module in check_dag.ORDER:
        module_dir = root / module
        if not module_dir.is_dir():
            continue
        for path in sorted(module_dir.rglob("*")):
            if not path.is_file() or path.suffix not in SOURCE_EXTENSIONS:
                continue
            relative_parts = path.relative_to(root).parts
            if "tests" in relative_parts or "benchmarks" in relative_parts:
                continue
            if path.name.endswith("_test.cpp") or path.name.startswith("test_"):
                continue
            files.append(path)
    return files


def line_of(text: str, position: int) -> int:
    return text.count("\n", 0, position) + 1


def check_file(root: Path, path: Path) -> list[str]:
    relative = path.relative_to(root).as_posix()
    raw = path.read_text(encoding="utf-8", errors="replace")
    text = strip_comments_and_strings(raw)
    findings: list[str] = []

    if relative != COPY_LAYER:
        for match in RAW_COPY.finditer(text):
            findings.append(
                f"{relative}:{line_of(text, match.start())}: raw device copy call "
                f"'{match.group(0).strip()}' bypasses the counted copy layer"
            )

    pairs = brace_pairs(text)
    for call in CUBLAS_CALL.finditer(text):
        name = call.group(1)

        if not any(stem in name.lower() for stem in SCALAR_RETURN_STEMS):
            continue

        block = enclosing_function_block(text, pairs, call.start())
        scope_start, scope_end = block if block is not None else (0, len(text))

        if not POINTER_MODE_DEVICE.search(text, scope_start, scope_end):
            findings.append(
                f"{relative}:{line_of(text, call.start())}: scalar-returning cuBLAS call "
                f"'{name}' without cublasSetPointerMode(..., CUBLAS_POINTER_MODE_DEVICE) "
                "in the same function"
            )

    return findings


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default=".", help="repository root")
    args = parser.parse_args()
    root = Path(args.root).resolve()

    findings: list[str] = []
    for path in first_party_sources(root):
        findings.extend(check_file(root, path))

    if findings:
        print("Device copy ratchet violations:")
        for finding in findings:
            print(f"  {finding}")
        return 1
    print("Device copies OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
