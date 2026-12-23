#!/usr/bin/env python3
"""Check the instruction-set tier a configured build actually compiles at.

Reads the compile database every configure writes (CMAKE_EXPORT_COMPILE_COMMANDS
is ON), so the check needs no build: it proves the flags the QCX_ISA option
promises are the flags the compiler was handed.

  --isa baseline: no first-party C++ command carries /arch:AVX2 or
      -mavx2/-mfma/-mf16c (nor an -march= spelling that implies them), and
      every GCC/Clang command keeps the -ffp-contract=off pin. MSVC keeps its
      default /fp:precise, so /fp:fast is refused there.
  --isa avx2: every first-party C++ command carries the full tier:
      /arch:AVX2 on MSVC, -mavx2 -mfma -mf16c -ffp-contract=off on GCC/Clang,
      except the named baseline units (BASELINE_UNITS), which must carry
      none of the tier and must keep the contraction pin.
  --isa dispatch: the same requirement split by unit. The tier object
      libraries (TIER_OBJECT_TARGETS, and every source under a
      TIER_DIRECTORIES directory) must carry the full tier and the
      contraction pin; every other first-party command is a baseline client
      of the dispatch image and must carry neither the tier nor /fp:fast, and
      must keep the pin on GCC/Clang. A dispatch database with no tier unit in
      it is refused as the wrong build.

First-party means the module directories in tools/check_dag.py's ORDER, plus
tests/, benchmarks/ and external/boys/ (the Boys sources compiled into
qcx-integrals). third_party/ and external/excgrid/ are vendored and are added
before the tier is stated, so they are out of scope. The tier units are
identified by the target that compiles them (the object path in the compile
command) as well as by their source directory, because a dispatch build
compiles the Boys vector support units once per tier: the same source path
appears in the database at both tiers, and only the target says which is
which.

Every first-party C++ command, under every --isa value, is also refused when
it carries an unsafe floating-point flag: -ffast-math, -Ofast,
-funsafe-math-optimizations, -fassociative-math or /fp:fast. --self-test runs
the refusal on a synthetic avx2 database.

Usage:
  python tools/check_isa_flags.py --isa baseline \
      --compile-commands build/windows-msvc-baseline/compile_commands.json
  python tools/check_isa_flags.py --self-test
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from check_dag import ORDER

TIER_FLAGS_GNU = ("-mavx2", "-mfma", "-mf16c")
TIER_FLAG_MSVC = "/arch:avx2"
PIN_FLAG_GNU = "-ffp-contract=off"
# Spellings that would silently enable the AVX2 tier at "baseline".
IMPLIED_TIER_FLAGS = ("-march=native", "-march=x86-64-v3", "-march=x86-64-v4", "-mavx512f")
FORBIDDEN_BASELINE = TIER_FLAGS_GNU + IMPLIED_TIER_FLAGS + (TIER_FLAG_MSVC,)
# Refused for every first-party command under every --isa value.
UNSAFE_FP_FLAGS = (
    "-ffast-math",
    "-Ofast",
    "-funsafe-math-optimizations",
    "-fassociative-math",
    "/fp:fast",
)

FIRST_PARTY_PREFIXES = tuple(ORDER) + ("tests", "benchmarks", "external/boys")

# The units an avx2 build compiles at the baseline tier on purpose: the Fock
# contraction's fallback body (integrals/CMakeLists.txt states each one's
# per-source override), so a processor without AVX2 can run the code the
# dispatcher selects for it. In an avx2 build each of these is checked as a
# baseline unit - no tier flag, and the contraction pin - rather than as a
# member of the tier; every other first-party command must carry the tier.
BASELINE_UNITS = ("integrals/isa_baseline/fock_contract_scalar.cpp",)

# The AVX2 tier's home. In a dispatch build every image-carried vector body
# lives under these directories, compiled at the full tier; every other
# first-party command is a baseline client. A source here is a tier unit
# whatever target compiles it, which is the rule that catches a vector body
# left in the wrong directory.
TIER_DIRECTORIES = ("integrals/isa_avx2",)

# The object libraries that ARE the tier in a dispatch build. The Boys vector
# support units (boys_simd.cpp, boys_orders_simd.cpp, ...) live in the
# submodule and are compiled once per tier, so their source path cannot say
# which tier a command belongs to; the target that compiles it can, and CMake
# writes the target into the object path of every compile command.
TIER_OBJECT_TARGETS = ("qcx-isa-avx2", "qcx-isa-avx2-backend", "qcx-boys-tier-avx2")


def compiler_of(command: str) -> str:
    """Return 'msvc' or 'gnu' from the command's own compiler spelling."""
    lowered = command.lower()
    if "cl.exe" in lowered or "clang-cl" in lowered:
        return "msvc"
    return "gnu"


def tokens_of(command: str) -> list[str]:
    """Split a compile command into flag tokens, quotes stripped."""
    return [token.strip('"') for token in command.split()]


def first_party_source(entry: dict, source_root: Path) -> str | None:
    """Return the source-root-relative posix path when the entry is first-party."""
    raw = Path(entry["file"])
    if not raw.is_absolute():
        raw = Path(entry["directory"]) / raw
    try:
        relative = raw.resolve().relative_to(source_root)
    except ValueError:
        return None
    posix = relative.as_posix()
    if not any(posix == prefix or posix.startswith(prefix + "/")
               for prefix in FIRST_PARTY_PREFIXES):
        return None
    if raw.suffix == ".cu":
        return None
    return posix


def check_baseline(path: str, command: str, compiler: str) -> list[str]:
    tokens = tokens_of(command)
    findings = []
    for flag in FORBIDDEN_BASELINE:
        # CUDA host flags arrive as -Xcompiler=..., so test the whole token.
        if any(flag in token.lower() for token in tokens):
            findings.append(f"{path}: baseline carries {flag}")
    if compiler == "gnu" and PIN_FLAG_GNU not in tokens:
        findings.append(f"{path}: baseline is missing {PIN_FLAG_GNU}")
    return findings


def check_unsafe_fp(path: str, command: str) -> list[str]:
    """Refuse unsafe floating-point flags on any first-party command."""
    tokens = tokens_of(command)
    findings = []
    for flag in UNSAFE_FP_FLAGS:
        if any(flag.lower() in token.lower() for token in tokens):
            findings.append(f"{path}: carries unsafe floating-point flag {flag}")
    return findings


def check_avx2(path: str, command: str, compiler: str) -> list[str]:
    tokens = tokens_of(command)
    findings = []
    if compiler == "msvc":
        if TIER_FLAG_MSVC not in (token.lower() for token in tokens):
            findings.append(f"{path}: avx2 is missing {TIER_FLAG_MSVC}")
    else:
        for flag in TIER_FLAGS_GNU:
            if flag not in tokens:
                findings.append(f"{path}: avx2 is missing {flag}")
        if PIN_FLAG_GNU not in tokens:
            findings.append(f"{path}: avx2 is missing {PIN_FLAG_GNU}")
    return findings


def tier_target_of(entry: dict) -> str | None:
    """Return the tier object library that compiles the entry, if any.

    CMake writes the target into the object path of every compile command
    (../CMakeFiles/<target>.dir/<source>.o), so the target identifies the
    tier of a command whose source path cannot (the Boys support units are
    compiled once per tier from the same submodule file). Both the `output`
    field and the command line are searched: the first is what CMake writes,
    the second is the same text and covers a generator that drops `output`.
    """
    haystack = " ".join(
        part for part in (entry.get("output"), entry.get("command")) if part
    ).replace("\\", "/")
    for target in TIER_OBJECT_TARGETS:
        if f"CMakeFiles/{target}.dir/" in haystack:
            return target
    return None


def is_tier_unit(entry: dict, path: str) -> bool:
    """Whether a first-party command is one of the dispatch build's tier units."""
    if any(path == directory or path.startswith(directory + "/")
           for directory in TIER_DIRECTORIES):
        return True
    return tier_target_of(entry) is not None


def self_test() -> int:
    """A synthetic avx2 command carrying -ffast-math must be refused."""
    source_root = Path(__file__).resolve().parent.parent
    with tempfile.TemporaryDirectory() as directory:
        database = Path(directory) / "compile_commands.json"
        entry = {
            "directory": str(source_root),
            "file": "integrals/src/planted_fast_math.cpp",
            "command": (
                "c++ -std=c++23 -O3 -mavx2 -mfma -mf16c -ffp-contract=off -ffast-math "
                "-c integrals/src/planted_fast_math.cpp -o planted_fast_math.o"
            ),
        }
        database.write_text(json.dumps([entry]), encoding="utf-8")
        result = subprocess.run(
            [
                sys.executable,
                str(Path(__file__).resolve()),
                "--isa",
                "avx2",
                "--compile-commands",
                str(database),
                "--source-dir",
                str(source_root),
            ],
            capture_output=True,
            text=True,
            check=False,
        )
    if result.returncode == 1 and "-ffast-math" in result.stdout:
        print("self-test OK: an avx2 command carrying -ffast-math is refused")
        return 0
    print(f"self-test FAIL: rc={result.returncode} stdout={result.stdout.strip()} "
          f"stderr={result.stderr.strip()}")
    return 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--isa", required=False, choices=("avx2", "baseline", "dispatch"))
    parser.add_argument("--compile-commands", required=False, type=Path)
    parser.add_argument("--source-dir", type=Path,
                        default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--self-test", action="store_true")
    arguments = parser.parse_args()

    if arguments.self_test:
        return self_test()

    if arguments.isa is None or arguments.compile_commands is None:
        parser.error("--isa and --compile-commands are required unless --self-test is given")

    if not arguments.compile_commands.is_file():
        print(f"no compile database at {arguments.compile_commands} - configure first")
        return 2

    entries = json.loads(arguments.compile_commands.read_text(encoding="utf-8"))
    source_root = arguments.source_dir.resolve()

    findings: list[str] = []
    checked = 0
    tier_checked = 0
    for entry in entries:
        path = first_party_source(entry, source_root)
        if path is None:
            continue
        command = entry.get("command") or " ".join(entry.get("arguments", []))
        compiler = compiler_of(command)
        findings.extend(check_unsafe_fp(path, command))
        if arguments.isa == "dispatch":
            # The tier units carry the full tier; every other first-party
            # command is a baseline client of the same image.
            if is_tier_unit(entry, path):
                findings.extend(check_avx2(path, command, compiler))
                tier_checked += 1
            else:
                findings.extend(check_baseline(path, command, compiler))
        elif arguments.isa == "avx2" and path in BASELINE_UNITS:
            findings.extend(check_baseline(path, command, compiler))
        else:
            check = check_baseline if arguments.isa == "baseline" else check_avx2
            findings.extend(check(path, command, compiler))
        checked += 1

    if checked == 0:
        print(f"no first-party C++ commands in {arguments.compile_commands} - wrong database?")
        return 2

    if arguments.isa == "dispatch" and tier_checked == 0:
        print(f"QCX_ISA=dispatch: no AVX2 tier command in {arguments.compile_commands} - "
              "a dispatch database carries at least one tier unit")
        return 2

    if findings:
        print(f"QCX_ISA={arguments.isa}: {len(findings)} finding(s) in {checked} commands")
        for finding in findings:
            print(f"  {finding}")
        return 1

    if arguments.isa == "dispatch":
        print(f"QCX_ISA=dispatch: {checked} first-party C++ commands carry the expected flags "
              f"({tier_checked} in the AVX2 tier units)")
    else:
        print(f"QCX_ISA={arguments.isa}: {checked} first-party C++ commands carry the expected flags")
    return 0


if __name__ == "__main__":
    sys.exit(main())
