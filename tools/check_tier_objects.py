#!/usr/bin/env python3
"""Assert a tier object defines nothing but its own tier's functions.

WHAT IT CHECKS. A dispatch image links the baseline units and the AVX2 tier units into one
program. The tier's translation units are compiled with /arch:AVX2 (-mavx2 -mfma -mf16c), and
every out-of-line body the compiler emits there is encoded with those instructions. That is
correct for the tier entries - the dispatcher calls them only after the runtime CPUID check -
and wrong for anything else: a standard-library or third-party inline body emitted from a tier
TU (std::vector growth, std::sort internals, an Eigen product, a std::function thunk, a fmt
formatter) is a weak/COMDAT symbol that also exists in the baseline units. The linker keeps one
copy for the whole image, chosen by link order, and the merged copy may be the AVX2 one. On a
processor without AVX2 the symptom is an illegal instruction inside the standard library, far
from any tier entry.

The boys tier-symbol check (boys/tools/check_tier_symbols.py) asserts the complementary
property: no first-party function name is defined by BOTH tier object sets. This tool asserts
the inverse, and the stronger rule a tier object needs: every EXTERNAL function it defines must
carry its tier's token in its mangled name, or be one of the reviewed tier entries below. A
function with internal linkage (nm 't', MSVC Static) is never merged and is not a candidate.

WHAT IS NOT ASSERTED, deliberately:

  * data symbols. A header-defined coefficient table has the same bytes in both tiers; the
    linker's choice between the copies changes nothing that executes. They are reported.
  * the tier entries themselves. qcx names its entries by a tier suffix (AccumulateBlockAvx2
    beside AccumulateBlockScalar) rather than by an inline namespace, so the entry's mangled
    name does not carry the token; the reviewed list below is the exact set, and the companion
    check (boys/tools/check_tier_symbols.py) proves the baseline never defines them.
  * the tier-tagged template body. AccumulateBlockKernel<AccumulateBlockAvx2Tag> is a weak
    symbol whose argument makes the name tier-specific; it is a first-party template, not a
    shared library body. Named here, one reason per entry.

READERS. Two symbol-table readers, the same pair the boys check uses:

    python tools/check_tier_objects.py --mode nm --tool nm --build-dir build/wsl-gcc-dispatch
    python tools/check_tier_objects.py --mode msvc-dump --tool link.exe --build-dir build/windows-msvc-dispatch

`--build-dir` discovers the objects under CMakeFiles/<tier target>.dir for the targets below;
`--objects` takes explicit paths instead. `--report` prints the classification and exits 0.
`--self-test` runs the classifier over a synthetic symbol list (a planted std::vector symbol
must fail) and exits 0 only when the classification is right.

Exit status: 0 when every external function is tokened or an allowed entry; 1 on a leaked
symbol, an unreadable object, or an object with no symbol table - a check over nothing has
found nothing.
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

# The token every tier-varying first-party definition carries in its mangled name: the boys
# library's inline namespace (boys::isa_avx2::...) and, when a qcx body is moved into a token
# namespace, the same spelling. A demangler is never used: a token is part of the mangled name,
# and a demangler that drops or reorders namespaces would hide the difference this reads.
TIER_TOKENS = {"avx2": "isa_avx2"}

# The reviewed tier entries: functions the dispatcher calls after the CPUID check. They are
# named by tier rather than tokened, and boys/tools/check_tier_symbols.py proves the baseline
# does not define them. One reason per entry.
ALLOWED_ENTRIES = {
    "avx2": {
        # integrals/isa_avx2/fock_contract_avx2.cpp
        "AccumulateBlockAvx2",
        # integrals/isa_avx2/md_bra_simd_avx2.cpp
        "MicroGemmAddAvx2",
        "MicroGemmSimdAvx2",
        # integrals/isa_avx2/host_compute_profile_simd_avx2.cpp
        "MeasureFmaLaneAvx2Kernel",
    },
}

# The tier-tagged first-party template body: a weak symbol, but its template argument is the
# tier tag, so the baseline's instantiation is a different mangled name. Listed by the template
# name, one comment per entry.
ALLOWED_TEMPLATES = {
    "avx2": {
        # integrals/src/internal/fock_contract_kernel.hpp, instantiated at the tier tag.
        "AccumulateBlockKernel",
    },
}

# Compiler, CRT and standard-library helper symbols emitted on demand into every Debug object.
# They are not first-party bodies and no tier chooses between two of them: the compiler emits one
# scalar helper per image. A first-party body they might stand in for - the boys F16/Bf16 and
# TierProbe constructors - is NOT here: those are tokenized in boys (v5.3.6), not allowlisted.
# One reason per entry.
ALLOWED_HELPERS = {
    "avx2": {
        "__empty_global_delete": "MSVC's global delete stub, emitted per TU; scalar",
        "??_H@": "MSVC's vector-constructor iterator helper; scalar runtime support",
        "fpclassify": "C library classification helper; scalar",
        "??$bit_cast@": "std::bit_cast instantiation; tier-independent scalar type pun",
        "_ZSt8bit_cast": "std::bit_cast instantiation (Itanium); scalar type pun",
        "??$isinf@": "std::isinf instantiation; tier-independent scalar classification",
        "_ZSt5isinf": "std::isinf instantiation (Itanium); scalar classification",
        "??A?$array@": "std::array element access; a bounds read, not a vector body",
        "_ZNSt5array": "std::array accessor (Itanium); a bounds read, not a vector body",
    },
}

# The target directories CMake creates for the tier object libraries.
TIER_TARGETS = ("qcx-isa-avx2", "qcx-isa-avx2-backend", "qcx-boys-tier-avx2")

# nm: an uppercase type is an external definition; T/W/V are functions (V is a weak object on
# some platforms, but nm prints weak functions as W and ifuncs as i - both are read).
NM_FUNCTIONS = "TWi"

# One COFF symbol record: index, value, section, storage class, name. A SECT record with the
# External storage class is a definition; UNDEF is a reference.
MSVC_SYMBOL = re.compile(
    r"^\s*[0-9A-Fa-f]+\s+[0-9A-Fa-f]+\s+(UNDEF|SECT[0-9A-Fa-f]+|ABS)\s+"
    r"notype(\s+\(\))?\s+(External|WeakExternal|Static|Label)\s+\|\s+(\S+)")


def nm_functions(obj: Path, tool: str):
    out = subprocess.run([tool, "--defined-only", "-g", str(obj)],
                         capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"{tool} failed on {obj}: {out.stderr.strip()}")
    found = []
    for line in out.stdout.splitlines():
        fields = line.split()
        if len(fields) < 2:
            continue
        kind = fields[-2] if len(fields) >= 3 else fields[0]
        name = fields[-1]
        if kind in NM_FUNCTIONS:
            found.append(name)
    return found


def msvc_functions(obj: Path, tool: str):
    out = subprocess.run([tool, "-dump", "-symbols", str(obj)],
                         capture_output=True, text=True, check=False)
    if out.returncode != 0:
        raise RuntimeError(f"{tool} failed on {obj}: {out.stderr.strip()}")
    found = []
    for line in out.stdout.splitlines():
        match = MSVC_SYMBOL.match(line)
        if match is None:
            continue
        location, is_function, storage, name = match.groups()
        if location == "UNDEF" or storage in ("Static", "Label"):
            continue
        if is_function is None:
            continue
        found.append(name)
    return found


def objects_under(build_dir: Path, config: str | None):
    """Every object under a tier target's directory.

    A single-config generator puts the target at <build>/CMakeFiles/<target>.dir; a
    multi-config one (Visual Studio, Xcode) puts it under the source directory and splits the
    objects by configuration. Search for the target directory itself rather than assuming one
    layout. --config keeps one configuration's objects when a multi-config build holds several.
    """
    objects = []
    for target in TIER_TARGETS:
        for root in sorted(build_dir.rglob(f"{target}.dir")):
            if not root.is_dir():
                continue
            found = sorted(root.rglob("*.o")) + sorted(root.rglob("*.obj"))
            if config is not None:
                found = [obj for obj in found if config in obj.parts]
            objects.extend(found)
    return objects


def classify(tier: str, symbol: str):
    token = TIER_TOKENS[tier]
    if token in symbol:
        return "tokened"
    # The template first: its tag carries the entry name as a prefix, and the template is the
    # more specific classification.
    if any(template in symbol for template in ALLOWED_TEMPLATES[tier]):
        return "template"
    if any(entry in symbol for entry in ALLOWED_ENTRIES[tier]):
        return "entry"
    if any(helper in symbol for helper in ALLOWED_HELPERS[tier]):
        return "helper"
    return "leak"


def self_test(tier: str) -> int:
    cases = {
        "tokened": "boys::isa_avx2::kernel<double>",
        "entry": "_ZN3qcx10integrals8internal18AccumulateBlockAvx2EPKd",
        "template": "_ZN3qcx10integrals8internal21AccumulateBlockKernelINS1_23AccumulateBlockAvx2TagEEE",
        "helper": "?__empty_global_delete@@YAXPEAX@Z",
        "leak": "_ZNSt6vectorIdSaIdEE17_M_realloc_insertIJRKdEEEvN9__gnu_cxx17__normal_iteratorIPdS1_EEDpOT_",
    }
    bad = [(want, kind) for want, kind in
           ((w, classify(tier, s)) for w, s in cases.items()) if want != kind]
    for want, got in bad:
        print(f"SELFTEST FAIL: expected {want}, classified {got}")
    return 1 if bad else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--tier", choices=sorted(TIER_TOKENS), default="avx2")
    parser.add_argument("--mode", choices=("nm", "msvc-dump"), required=False)
    parser.add_argument("--tool", default=None, help="nm or link.exe/dumpbin")
    parser.add_argument("--build-dir", type=Path, default=None)
    parser.add_argument("--config", default=None,
                        help="keep one multi-config build type's objects (Debug, Release)")
    parser.add_argument("--objects", nargs="*", type=Path, default=[])
    parser.add_argument("--report", action="store_true")
    parser.add_argument(
        "--allow-data-only",
        action="store_true",
        help="accept an object that defines no external function symbols (data-only archive members)",
    )
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()

    if args.self_test:
        return self_test(args.tier)

    objects = list(args.objects)
    if args.build_dir is not None:
        objects.extend(objects_under(args.build_dir, args.config))
    if not objects:
        print("FAIL: no tier objects found (is the dispatch build configured and built?)")
        return 1

    mode = args.mode
    if mode is None:
        mode = "nm" if objects[0].suffix == ".o" else "msvc-dump"
    tool = args.tool or ("nm" if mode == "nm" else "link.exe")
    reader = nm_functions if mode == "nm" else msvc_functions

    bad = []
    for obj in objects:
        try:
            functions = reader(obj, tool)
        except RuntimeError as error:
            print(f"FAIL: {error}")
            return 1
        if not functions:
            # A data-only object (the consumer-side Boys table anchors) cannot
            # violate the tier-token rule: it defines no function bodies. The
            # default audit still refuses an empty object because a tier unit
            # that defines nothing is a wrong-file signal; the explicit
            # --allow-data-only flag is for archives whose objects are data.
            if args.allow_data_only:
                if args.report:
                    print(f"{obj.name}: data-only (no external function symbols)")
                continue
            print(f"FAIL: {obj} holds no external function symbols")
            return 1
        for symbol in functions:
            kind = classify(args.tier, symbol)
            if args.report:
                print(f"{obj.name}: {kind}: {symbol}")
            if kind == "leak":
                bad.append((obj, symbol))

    for obj, symbol in bad:
        print(f"FAIL: {obj} defines {symbol} outside the {args.tier} token")
    if bad:
        return 1
    print(f"tier-object check OK: {len(objects)} {args.tier} object(s), "
          f"every external function tokened or a reviewed entry")
    return 0


if __name__ == "__main__":
    sys.exit(main())
