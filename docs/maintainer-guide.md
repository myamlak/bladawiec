# Maintainer guide

This page is the working manual for the repository: how to build it, which tests a change
must run, how to add a module, what enforces the conventions, and what a reviewer will ask
for. The ground rules for a contribution — the module DAG, errors-as-values, do not weaken
a gate, implement from the published algorithm, state your evidence, regeneration is
local-only, small changes — are in `CONTRIBUTING.md` and are not repeated here.

## 1. Build

Requirements are CMake 3.27 or newer, a C++23 compiler, Git and the pinned submodules.
Boost and HDF5 come from a vcpkg tree, which the `windows-msvc` preset points at.

Every first-party translation unit is compiled at the AVX2 + FMA tier (`/arch:AVX2`, or
`-mavx2 -mfma -mf16c -ffp-contract=off` with GCC and Clang), stated once in the root
`CMakeLists.txt`. `QCX_ISA=baseline` selects the x86-64 baseline instead (the `-baseline`
presets): no tier flag anywhere in the tree, and the same contraction pin on GCC and Clang.
`QCX_ISA=dispatch` is the third value: one image that carries both tiers, every first-party unit
outside `integrals/isa_avx2/` compiled at the baseline tier, and the AVX2 + FMA bodies in that
directory. The default and the shipped configuration are unchanged.

```powershell
git clone --recurse-submodules <repository-url>
# or, in an existing clone:
git submodule update --init

cmake --preset windows-msvc
cmake --build build/windows-msvc
```

The presets are the supported configurations, and they are the reason a local build
matches CI:

| Preset | What it builds |
| --- | --- |
| `windows-msvc` | the primary configuration (configure preset) |
| `windows-msvc-debug`, `windows-msvc-release` | the two build presets over it |
| `windows-msvc-asan` | AddressSanitizer, MSVC only |
| `windows-msvc-cuda` | the CUDA backend, local-only preset; CI's `linux-cuda` leg compiles and device-links the CUDA targets with no GPU |
| `windows-msvc-a3c`, `windows-msvc-pf` | the narrower local configurations |
| `windows-msvc-shared` | Windows with one composed `qcx.dll`, local-only |
| `windows-msvc-shared-debug`, `windows-msvc-shared-release` | the two build presets over the shared configuration |
| `windows-msvc-baseline`, `wsl-gcc-baseline` | the x86-64 baseline tier (`QCX_ISA=baseline`), compile-only; the shipped configuration and its presets are unchanged |
| `wsl-gcc`, `wsl-clang` | the GCC and Clang parity configurations, Debug |
| `wsl-gcc-release`, `wsl-clang-release` | the same configurations in Release |
| `wsl-gcc-shared`, `wsl-clang-shared` | the same configurations with one composed `libqcx.so`, local-only |
| `wsl-gcc-shared-release`, `wsl-clang-shared-release` | the shared configurations in Release, for the link-mode comparison |

A Debug build compiles the `excgrid` submodule with optimisation (`-O2`, `/O2`) and everything else
without. Its functionals are templates of many one-line functions, and without optimisation the
functional alone takes half of the exchange-correlation time with GCC and most of it with MSVC.

The shared mode is one library per platform. The first-party modules are static
archives in the shipped configuration; with `QCX_BUILD_SHARED` each module target is an
OBJECT library and a single `qcx` shared library is composed from their objects, and
every first-party executable links that one library. Object composition, not
whole-archive linking, is what lets the export scan see the API: the `.def` is built
from the shared target's own object files. On MSVC the scan is not CMake's
auto-export, because that emits every vendored inline-template instantiation and this
tree's import library then exceeds the 65,535-member limit (LNK1189; measured
2026-11-03, 68,096 names, 36,453 of them Eigen's). `tools/gen_qcx_def.cmake` writes a
filtered list of the first-party `qcx::` symbols from `link -dump -symbols`, and the
MSVC shared build compiles the modules without a precompiled header (the ELF shared
build keeps it and uses the default visibility). One image is the mechanism,
not a packaging choice: the tree keeps process-wide mutable state and thread-local
storage behind the library (the allocation instrument's switches and counters, the CPU
scheduler's ceiling). A shared library per module would give every module its own copy,
so a writer in one module and a reader in another would disagree; one image removes
that. The executable is still a separate image, so state that the library and an
executable must share is defined in the library and reached through an exported entry:
the instrument's state is imported by shared consumers, and its thread-local tag-scope
chain and the team-size ceiling cross through exported entries (MSVC cannot import a
thread-local). The library's own paths keep the header-inline accessors, so the state
costs the same there as in the static build. Do not add a mutable header-inline variable
that both the library and an executable write or read: it is one copy per image. The vendored trees stay static, and the CUDA lane
libraries stay static in both modes — the shared contract is the CPU path, and
shared + CUDA is not composed (unverified). On MSVC the composed target's export list is
the filtered `.def` described above and `WINDOWS_EXPORT_ALL_SYMBOLS` is OFF; auto-export
cannot parse MSVC's PCH bookkeeping symbol, so the MSVC shared build compiles the
modules without a precompiled header (the ELF shared build keeps it).

Run both parity configurations before asking for review: some diagnostics are
compiler-specific, and the compiler you did not build with is the only one that reports
them.

A multi-configuration generator is in use, so a module's test binary lands under its
configuration: `build/windows-msvc/<module>/Release/qcx-<module>-tests.exe`.

The shared presets are the exception: every first-party executable and the composed
library land in `build/<preset>/bin` as `qcx.dll` (Windows) or `libqcx.so` (ELF), with
the configuration as a subdirectory on a multi-configuration generator. The static
layout above is unchanged.

The options that matter when configuring:

| Option | Default | Effect |
| --- | --- | --- |
| `QCX_BUILD_TESTS` | `ON` | builds the module test targets |
| `QCX_ENABLE_IO` | `ON` | HDF5-backed storage and checkpointing |
| `QCX_ENABLE_CUDA` | `OFF` | the CUDA backend |
| `QCX_ENABLE_MPI` | `OFF` | the MPI-backed execution context and static dispatcher; `OFF` compiles the same interface as a serial stub (rank 0, size 1). `ON` requires an MPI implementation and registers the two-rank `qcx-mpi-smoke` ctest case |
| `QCX_ASAN` | `OFF` | AddressSanitizer (MSVC only) |
| `QCX_BUILD_BENCHMARKS` | `OFF` | the scaling benchmarks, local-only |
| `QCX_ENABLE_LARGE_TESTS` | `OFF` | registers the long-running test targets (see §3) |
| `QCX_REFERENCE_REGENERATION_CHECK` | `OFF` | the local-only regeneration checks |
| `QCX_TEST_TIMEOUT_SECONDS` | `2400` | the per-test timeout |
| `QCX_INTEGRALS_LMAX` | `6` | the instantiation ceiling for the MD 2e/3c class matrix (6 is the supported bound and what CI builds; lower values build a reduced matrix for local compile-time experiments) |
| `QCX_ISA` | `avx2` | the instruction-set tier option for the first-party tree. `avx2` is the shipped AVX2 + FMA tier; `baseline` compiles the x86-64 baseline: no `/arch:AVX2`, no `-mavx2`/`-mfma`/`-mf16c`, GCC and Clang keep `-ffp-contract=off`, MSVC keeps its `/fp:precise` default. Configure either through the `-baseline` presets. Measured cost of the baseline on the Boys stream: 8.67 -> 13.99 ns per call, 1.61x (reference machine for the 2026-10-17 tier ruling; 2.8 % of the ERI span). `dispatch` builds one binary that carries both tiers and selects at run time: every first-party unit outside `integrals/isa_avx2/` compiles at the baseline tier, the AVX2 + FMA bodies — the Fock contraction, `md_bra`, and the host-profile AVX2 copy — live in `integrals/isa_avx2/`, and the Boys function comes from `boys::compiled`, which chooses by itself, so a machine without AVX2 runs the baseline bodies. Configure it with `-DQCX_ISA=dispatch`; a configure that asks for it together with `QCX_ENABLE_CUDA=ON` is refused, because the CUDA host pass is one program-wide tier. One first-party unit is exempt by name: `integrals/isa_baseline/fock_contract_scalar.cpp`, the Fock contraction's fallback body, which every build compiles without the tier so a processor without AVX2 can run the code the dispatcher selects for it; `tools/check_isa_flags.py` checks the flags a configured tree emits and requires that unit to carry none of the tier while every other unit carries it under `avx2`, and under `dispatch` only the units in `integrals/isa_avx2/` carry it |
| `QCX_BOYS_DEFAULTS` | empty | the file of default options for the Boys library, as its option probe writes it (see below). Empty takes the library's own defaults |
| `QCX_BUILD_SHARED` | `OFF` | composes one `qcx` shared library from the static first-party modules, so the process-wide state lives in one library image and consumers reach it through exported entries; every vendored tree stays static. Configure it through a `-shared` preset, which also sets PIC, ELF default visibility and the common `bin` output directory. The CUDA lane libraries stay static |

**What the tiers promise, and what is measured.** The tiers are numerically exchangeable
within the stated bounds, not merely alternative builds. The Boys function has one guarantee at
every tier, a relative error of at most 1e-14 (3e-7 in single precision). Its last bits may differ
between tiers, because a tier with FMA rounds once where the baseline rounds twice. The contraction
pin (`-ffp-contract=off`, MSVC's `/fp:precise` default) is program-wide in every tier — a dispatch
build's tier units restate it rather than inherit it. Where a reduction's order genuinely
changes between tiers — the BLAS-backed contractions, and the Fock AVX2 copy whose FMA route
differs from the scalar copy — the promise is the bound the path's test carries, not bit
identity. The dispatch
overhead is not measured yet: it is one cached load-and-compare branch at the default entry plus
one non-inlined call into the tier body, and `avx2` remains the default and the shipped
configuration until a link-mode comparison in both link modes clears its pre-registered band.
The 1.61x figure in the `QCX_ISA` row is the 2026-10-17 ruling's reading on its reference
machine at that revision and is quoted as prior art; the dispatch build's own reading against
the `avx2` build, at the revision that ships it and with its session canary beside it, is still
owed.

**The Boys function.** `external/boys` is added as a CMake subproject. A normal build compiles its
headers into the kernels and links `boys::boys`; a dispatch build links `boys::compiled`, which
carries every instruction set and chooses at run time. The integral code reaches it in one place,
`integrals/src/internal/md_boys.hpp`, and the CUDA kernels in another,
`integrals/src/internal/eri_cuda_boys.hpp`. All its options keep the same guaranteed accuracy, so
the choice between them is one of speed. To choose for a machine, build the option probe from the
submodule, run it on the calls of a kernel, and name the file it wrote:

```
cmake -S external/boys -B build/boys-probe -DCMAKE_BUILD_TYPE=Release
cmake --build build/boys-probe --config Release --target boys_probe
build/boys-probe/probe/Release/boys_probe --write boys_own_defaults.hpp
cmake --preset windows-msvc -DQCX_BOYS_DEFAULTS=<path>/boys_own_defaults.hpp
```

With a single-configuration generator, such as Ninja, the program is
`build/boys-probe/probe/boys_probe`. `external/boys/docs/choosing-an-option.md` explains the probe
and the options, and `external/boys/docs/measuring.md` the calls of a molecule. Neither is repeated
in this repository.

**The tier-object gate.** `tools/check_tier_objects.py` reads the symbol table of every object a
tier target compiles and fails when an external function is neither tokened (`isa_avx2`) nor one
of the reviewed tier entries. No
standard-library or third-party COMDAT body may be defined by a tier. A standard-library
inline body emitted from a tier unit is a weak symbol the linker may keep over the baseline
copy, and on a machine without AVX2 its symptom is an illegal instruction inside the library.
Run it on Debug and Release objects (the dispatch CI legs run it after the build; the planted
`std::vector` case must fail it), and treat a new symbol it reports as a leak to remove from the
tier unit, never as an allowlist entry to add without a review.

The link-mode comparison is `tools/bench/link_mode_comparison.py`: one hot call in a
base revision and a head revision, reported as a ratio with the session canary and a
pre-registered band. `--dry-run` prints the plan without building or launching
anything. It is a quiet-window instrument; run it on an idle machine and read the
canary beside the ratio.

**When it is required.** Any change that touches a per-call hot path — the Fock
builders, the integral kernels, the grid assembly, the XC evaluation — carries a
comparison record in its pull request. The command is

    python tools/bench/link_mode_comparison.py --base-rev <base> --head-rev HEAD \
        --link-mode shared --record <record.json>

and the record goes in the PR body with its verdict. FAIL blocks the merge; PROVISIONAL
means repeat it in a quiet window; PASS is the claim that the change did not cost
per-call time. The first run of a branch that introduces the instrument has no base
revision that can build the benchmark target — use the commit the instrument landed on
as the base from then on.

## 2. Test selection

**Run the subset the change reaches, not the whole suite.** The module DAG makes that a
derivation rather than a guess: `core → backend → memory → linalg → molecule → symmetry →
basisset → grid → dispersion → integrals → scf → storage → io → properties → driver`. A change in
module X can move X and every module to its right, and nothing to its left — so the test
binaries from X onward are the only ones that can tell you something.

```powershell
# the modules a change to integrals/ reaches
foreach ($m in 'integrals','scf','storage','io','properties','driver') {
    & "build/windows-msvc/$m/Release/qcx-$m-tests.exe"
}
```

Narrow further with the GoogleTest filter while iterating:

```powershell
& build/windows-msvc/integrals/Release/qcx-integrals-tests.exe --gtest_filter='*Schwarz*'
```

The full selection — what CI runs — is the whole `ctest` set:

```powershell
ctest --test-dir build/windows-msvc -C Release -LE large -j 8 --output-on-failure
```

The `-LE large` is not optional. `large` is the single exclusion mechanism for
long-running tests, and leaving it off puts the multi-minute cases back in a routine run.
Run the suite in Debug as well before opening a pull request.

### External numerical references

When PySCF is the oracle, feed it the basis from the vendored `data/basis` files
(`gto.basis.parse_nwchem.load`), never a PySCF built-in basis name. The built-in sets can differ
in the last digits: STO-3G O is rounded to 8 significant digits in PySCF and 10 in the vendored
file, a 3e-8 Eh shift in an STO-3G total energy that is large enough to hide an implementation
error behind a loosened pin. Print the largest exponent of each element in the oracle record so a
basis mismatch is visible from the test comment alone, and re-run an existing pin against the
qcx basis files before loosening it past 1e-8 Eh.

## 3. The `large` category

A test that takes minutes rather than seconds carries the `large` label so that a routine
`ctest` never picks it up. There are two ways a test gets that label, and the difference
matters:

- **Preferred: put the source in `<module>/tests/large/`.** It is compiled into
  `qcx-<module>-large-tests`, a target that only exists when `QCX_ENABLE_LARGE_TESTS` is
  `ON`. That absence is the fail-safe: a routine `ctest` cannot see a test that was never
  registered, so forgetting a flag cannot pull one back in.
- **When the source must stay in the normal target** — because another change owns the
  file, or its long and short cases cannot be separated — name the cases in the module's
  `qcx_mark_large_cases(...)` manifest instead. The manifest is checked at ctest time
  against the names the test target actually registered, so a renamed case fails loudly
  rather than silently rejoining the routine selection.

Large tests are excluded by the gate and the label, **never by skipping themselves**: the
category exists to run full strength, so it applies no fast-test mode.

```powershell
cmake --preset windows-msvc -DQCX_ENABLE_LARGE_TESTS=ON
cmake --build build/windows-msvc
ctest --test-dir build/windows-msvc -C Release -L large -j 8 --output-on-failure
```

Release only — never Debug, and never in the per-push CI run.

## 4. What the commit hook enforces

Enable it once per clone:

```powershell
git config core.hooksPath .githooks
```

The hook inspects the **staged** state and refuses the commit on the first failure. In
order, it checks that the index can actually describe the commit, normalizes staged text
files to LF (correcting the staged copy only — your working tree is never touched),
verifies that staged C++ is already clang-format-clean, and then runs the repository's
guards:

| Check | Enforces |
| --- | --- |
| DAG | `tools/check_dag.py` — no module depends on one to its right |
| Docs-gate coverage | the Doxyfile `INPUT` list covers every module in the DAG, and the gate is still able to fail |
| Convergence gates | no convergence tolerance was loosened past its allowed floor |
| Style guards | the blank line before and after a multi-line control statement, and the naming and raw-array scans |
| Vocabulary contract | the builder kinds, the words that spell them and the driver's wiring agree |
| Workspace grant | every driver budget site is handed the shared workspace grant |

The docs-gate coverage check is worth understanding, because it exists to close a real
failure: the Doxyfile `INPUT` list *is* the gate's coverage, so a module missing from it
is a module the gate reports zero warnings about without ever reading it. The check takes
the module list from the DAG checker rather than keeping its own copy, and reports a
missing module and a stale entry as the two different mistakes they are.

The gate's own failure mode is blunt: it builds with `WARN_AS_ERROR`, which stops at the
first warning. A green run really is zero warnings, but a red run shows you one warning at
a time — so when you are fixing several, re-run rather than assuming the first was the
only one.

## 5. Adding a module

A module is a directory plus four registrations, and the registrations are what make it a
module rather than a folder.

1. **Decide its rank, and add it to the DAG's order.** The module list has one home — the
   order table in `tools/check_dag.py`, which the docs-gate coverage check reads rather
   than copies. Adding a module means editing that one list; do not create a second.
2. **Create the layout:** `<module>/include/qcx/<module>/` for public headers,
   `<module>/src/` for the implementation, `<module>/tests/` for the tests.
3. **Write `<module>/CMakeLists.txt`** so it creates `qcx-<module>`, and link only
   modules that come before it in the order. The DAG check reads this file, so an illegal
   edge is caught by the hook rather than by a reviewer.
4. **Add `add_subdirectory(<module>)` to the root CMakeLists**, in DAG order.
5. **Add the module's include directory to the Doxyfile `INPUT` list.** The docs-gate
   check fails without it, deliberately: a module outside `INPUT` is a module the
   documentation build never reads.
6. **Give every public declaration its Doxygen comment and its `\ingroup qcx-<module>`.**
   The group is what places a declaration on the module's page in the generated reference
   and what makes it addressable by a `\ref` from another page. A documented declaration
   that omits the group is compiled and documented but has nowhere to appear, which is how
   a public function ends up invisible in the reference.
7. **Set up the precompiled header.** A precompiled header is mandatory on every
   first-party target — `target_precompile_headers(<target> PRIVATE <header>...)`, with
   angle-bracketed entries only and no `REUSE_FROM`. A bare path instead of an
   angle-bracketed one fails with C1083, and a CUDA target gets a CUDA-safe list only.
8. **Register the tests** so they compile into `qcx-<module>-tests`, and put any case that
   runs for minutes into the `large` category (§3).
9. **Cite anything derived.** An algorithm, kernel or fitted constant lands with its
   published source recorded, and the comment in the code cites it by its key from
   `CITATION.bib` — never an internal document.
10. **Keep allocation in the memory module.** A new module uses the existing tensors,
    buffers and workspace budgets rather than allocating for itself.

## 6. Style, and what catches a slip

The rules are in `CONTRIBUTING.md`; this is the enforcement behind them, so you know what
will be caught before review rather than by review.

- **Naming** — PascalCase types and functions, camelCase variables, `_camelCase` members,
  kPascalCase constants and enumerators, short lowercase namespaces, `Qcx`-prefixed
  macros, and no snake_case anywhere. The hook scans for the violations. There is one
  deliberate exemption: a public aggregate struct's fields are its API, so they are plain
  camelCase with no member underscore.
- **Formatting** — `.clang-format` is not advisory. The hook refuses staged C++ that is
  not already clean, so run it on your change rather than editing the config to suit it.
- **Static analysis** — `tools/run_clang_tidy.sh` is the sweep the clang-tidy CI job
  runs, over the same translation units, against the `wsl-clang` compile database.
  `.clang-tidy` sets `WarningsAsErrors: '*'`, so a finding reddens that job rather than
  being printed and left in the log: run it before asking for review.
- **Control statements** — always braces on their own line, never a one-liner, with a
  blank line before and after a multi-line control statement. clang-format cannot express
  the blank-line rule, which is why the hook checks it separately.
- **Headers** — `#pragma once`, and a Doxygen comment on every public declaration with
  `\param`, `\return` and `\pre` where a precondition exists.
- **Raw arrays** — `std::array<double, 3>` for coordinates and centers, `std::span` for
  pointer-plus-count APIs, and a raw array only where an ABI mandates one.
- **Comments** — brief, self-contained, why-focused, and citing published work by its
  citation key rather than an internal document.
- **Line endings** — LF everywhere.

## 7. Review conventions

A change is reviewed against these questions, so answering them in the description is the
fastest route through review.

- **Does it need a DAG edge that does not exist?** If so the change is what is wrong, not
  the DAG. Say which module the code belongs in and why it is not the one it is in.
- **What is the evidence?** A new algorithm, kernel or fitted constant names its source
  and what verified it — a paper, a finite-difference check, an analytic derivation. An
  addition with no stated evidence will be asked for one.
- **Did anything get weaker?** A moved tolerance, a relaxed gate or an adjusted expected
  value is the thing a reviewer looks for first. If a number moved, report the movement
  and say whether it was intended; do not adjust an expectation to match new output.
- **Are the numbers still pinned where they matter?** A new code path lands with the test
  that distinguishes it from the old one, and a numerical expectation lives next to the
  reasoning that produced it rather than standing as an unexplained constant.
- **Is it one logical change?** One change per pull request, small enough to review.
- **Is the public surface still honest?** A new public declaration has its comment, its
  group, and — if it is a boundary — its entry in this guide and the reference. A change
  that breaks a documented signature, unit or domain is a major-version change.
- **Does the documentation still describe the code?** The reference is generated from the
  headers, so a stale claim in prose is a defect in its own right: if this guide or the API
  guide contradicts the headers, the headers win and the page needs fixing.

Exact bitwise output is not promised across releases — it depends on the compiler, the
flags and the configuration — so a review does not ask for byte-identical results, only
for the tolerances and the convergence behaviour to be what the pages above say they are.
