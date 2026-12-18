#!/usr/bin/env python3
"""The planted host-only-call control for the CUDA compile-only leg.

Three assertions, in order, so an unrelated failure cannot be read as the
expected rejection:

  1. the positive control - the CUDA targets' include environment and flags, a
     device function calling the Boys header-only device lane - compiles;
  2. the planted translation unit - identical except one call, to a plain,
     non-constexpr host function - fails to compile;
  3. its output carries the device-compilation diagnostic naming the planted
     symbol, and no other error line (a syntax error cannot hide beside it).

The trap this closes: a flag such as --expt-relaxed-constexpr would make
constexpr host functions callable from device code; the planted function is
therefore a non-constexpr definition.  The call is host-only, so the rejection
is a compile-time diagnostic, not a device-link error; the device link is
covered by building the executable targets that link the CUDA lane.

The diagnostic shape is the version's own: NVCC 13.3 reports a user-defined
host function reached from device code as `identifier "X" is undefined in
device code` and, in the same output, as `calling a __host__ function(...) from
a __device__ function(...)` (measured 2026-12-17 with NVCC 13.3.73 and the
Visual Studio 2026 host compiler on Windows).  Both phrasings are accepted when
they name the planted symbol, so the control reads the same on a GCC host
compiler.

Implemented as a CTest rather than WILL_FAIL, which passes on any failure -
exactly the hole this closes.
"""

from __future__ import annotations

import argparse
import pathlib
import re
import subprocess
import sys

CONTROL = """\
// The positive control: the CUDA targets' include environment and flags.
#include <cuda_runtime.h>

#include <boys/boys_cuda_device.hpp>
#include <boys/boys_device_tables.hpp>

__device__ double QcxCudaNegativeProbe(double x) {
    boys::BoysDeviceTables tables{};
    double value = 0.0;
    const boys::BoysDeviceStatus status = boys::BoysDeviceSingleF64(tables, 0, x, &value);
    return status == boys::BoysDeviceStatus::kSuccess ? value : x;
}
"""

PLANTED = """\
// Identical to the control except one call: a plain, non-constexpr, __host__
// function reached from a __device__ function.  It is defined, not merely
// declared, so the rejection cannot be a missing-definition accident; it must
// be the front end's device-compilation diagnostic.
#include <cuda_runtime.h>

#include <boys/boys_cuda_device.hpp>
#include <boys/boys_device_tables.hpp>

__host__ double QcxCudaNegativeHostOnly(double value) { return value; }

__device__ double QcxCudaNegativeProbe(double x) {
    boys::BoysDeviceTables tables{};
    double value = 0.0;
    const boys::BoysDeviceStatus status = boys::BoysDeviceSingleF64(tables, 0, x, &value);
    return status == boys::BoysDeviceStatus::kSuccess ? QcxCudaNegativeHostOnly(value) : x;
}
"""

EXPECTED = re.compile(
    r'(?:identifier "QcxCudaNegativeHostOnly" is undefined in device code'
    r"|calling a __host__ function.*QcxCudaNegativeHostOnly.*from a "
    r"(?:__device__|__host__ __device__|__global__) function)")

# CUDA_ARCHITECTURES tokens that ask nvcc to choose the architecture itself;
# the control then names no -gencode, the same way the build does.
AUTO_ARCHITECTURES = frozenset({"native", "all", "all-major"})
ARCH_TOKEN = re.compile(r"^(\d+[a-z]?)(?:-(?:real|virtual))?$")


def compile_one(nvcc, source, arguments, work_dir):
    # Absolute paths: the child runs with cwd=work_dir, and a relative source
    # path would be resolved against it twice.
    command = [nvcc, str(source.resolve()), "-c", "-o",
               str(source.with_suffix(".o").resolve())]
    command += arguments
    return subprocess.run(command, capture_output=True, text=True, errors="replace",
                          cwd=work_dir, timeout=600)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--nvcc", required=True)
    parser.add_argument("--work-dir", required=True)
    parser.add_argument("--arch", required=True,
                        help="the target's CMAKE_CUDA_ARCHITECTURES value, ';' or ',' separated")
    parser.add_argument("--include", action="append", default=[])
    parser.add_argument("--compile-flag", action="append", default=[],
                        help="one extra flag of the CUDA targets (e.g. -Xcompiler=...)")
    arguments = parser.parse_args()

    work_dir = pathlib.Path(arguments.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    control = work_dir / "cuda_negative_control.cu"
    planted = work_dir / "cuda_negative_planted.cu"
    control.write_text(CONTROL, encoding="utf-8", newline="\n")
    planted.write_text(PLANTED, encoding="utf-8", newline="\n")

    flags = ["-std=c++20"] + arguments.compile_flag
    for include in arguments.include:
        flags += ["-I", include]
    for token in re.split(r"[;,]", arguments.arch):
        token = token.strip()
        if not token or token in AUTO_ARCHITECTURES:
            continue
        match = ARCH_TOKEN.match(token)
        if not match:
            print(f"cannot turn CMAKE_CUDA_ARCHITECTURES token {token!r} into a -gencode flag; "
                  "pass an explicit architecture (for example 75)", file=sys.stderr)
            return 1
        arch = match.group(1)
        flags.append(f"-gencode=arch=compute_{arch},code=sm_{arch}")

    control_result = compile_one(arguments.nvcc, control, flags, work_dir)
    if control_result.returncode != 0:
        print("the positive control did not compile, so the environment or the flags are "
              "broken and the planted rejection is not examined:", file=sys.stderr)
        print(control_result.stdout, file=sys.stderr)
        print(control_result.stderr, file=sys.stderr)
        return 1

    planted_result = compile_one(arguments.nvcc, planted, flags, work_dir)
    if planted_result.returncode == 0:
        print("the planted host-only call COMPILED; the control does not guard device code",
              file=sys.stderr)
        return 1

    errors = [line for line in (planted_result.stdout + planted_result.stderr).splitlines()
              if "error:" in line]

    if not errors:
        print("the planted TU failed without an error diagnostic; refusing to read that as "
              "the expected rejection:", file=sys.stderr)
        print(planted_result.stdout, file=sys.stderr)
        print(planted_result.stderr, file=sys.stderr)
        return 1

    unexpected = [line for line in errors if not EXPECTED.search(line)]
    if unexpected:
        print("the planted TU failed, but with an unexpected diagnostic (a syntax error "
              "cannot stand in for the host/device rejection):", file=sys.stderr)
        for line in unexpected:
            print(line, file=sys.stderr)
        return 1

    if not any(EXPECTED.search(line) for line in errors):
        print("the expected host/device diagnostic was not found", file=sys.stderr)
        return 1

    print("the control compiles, the planted host-only call is rejected, and the "
          "diagnostic names the planted symbol")
    for line in errors:
        print("  " + line)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
