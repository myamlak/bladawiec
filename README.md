# bladawiec (qcx)

**qcx** is a C++23 quantum-chemistry framework for molecular electronic structure: Gaussian
basis sets, one- and two-electron integrals, DFT integration grids, self-consistent field (SCF)
solvers, dispersion corrections, checkpointed storage, and the properties that follow from a
converged density. It is a set of independently usable libraries organised as one
dependency-enforced module DAG, plus a command-line driver (`qcx run`) that reads a TOML input,
runs the calculation, writes a JSON result to stdout and a human-readable report beside the
input.

The methods, kernels and shipped data implement published work; the sources are collected in
[`CITATION.bib`](CITATION.bib); `CITATION.cff` cites the package itself.

## What is in the box

| Area | What qcx provides |
| --- | --- |
| Molecules and basis sets | NWChem-format basis-set parsing, a validated `Molecule` type (Bohr), periodic-table lookup, bond connectivity |
| Integrals | overlap, kinetic, nuclear-attraction and dipole matrices; batched, dense and certified mixed-precision two-electron repulsion integrals |
| Fock builders | direct J/K, RI-J/K, QFMM J, incremental and lean direct builders, all sharing one accuracy ladder |
| SCF | closed-shell and unrestricted SCF drivers, DIIS acceleration, SAD/GWH initial guesses, point-group symmetry detection and symmetry-adapted combinations |
| DFT and dispersion | molecular integration grids, point-wise AO and XC evaluation; D3 and D4 dispersion through the vendored `excgrid` library |
| Storage | on-disk integral store and SCF checkpoint/restart (HDF5, optional) |
| Properties | populations, QTAIM, ETS-NOCV and ESP charges |
| Driver | `qcx run input.toml`: one TOML file in, JSON on stdout, a report and diagnostics |

Three conventions hold across the public API: errors are values (`qcx::Result<T>` and
`qcx::Error`; nothing throws); fallible types are constructed through a static `Create(...)`;
and accuracy is chosen once through the `AccuracyPreset` ladder rather than per subsystem.

## Module DAG

```
core -> backend -> memory -> linalg -> tensorstore -> molecule -> symmetry -> basisset
     -> grid -> dispersion -> integrals -> scf -> response -> storage -> io -> properties -> driver
```

Each module builds as its own library (`qcx-core`, `qcx-integrals`, ...), so a program that
needs only basis sets and integrals links those and nothing else. Upward or sideways
dependencies fail the build; `tools/check_dag.py` enforces the DAG in CI and in the pre-commit
hook.

## Dependencies

Vendored as pinned git submodules: under `third_party/` Eigen, spdlog, GoogleTest, stdexec,
nlohmann/json, toml++, Spectra, amgcl, Google Benchmark and HighFive; under `external/` the Boys
and excgrid libraries. Boost.Graph and HDF5 come from vcpkg on Windows (apt on Linux CI).
`QCX_ENABLE_IO` (HDF5) is ON by default and OFF in the CI Windows jobs. The pinned commit of each
submodule is what the tree records; see `.gitmodules`.

## Building

Prerequisites: on Windows, Visual Studio 2026 with "Desktop development with C++"; on Linux, a
C++23 compiler. Also CMake 3.30 or newer (the build sets policy CMP0167), Git, and the
submodules:

```powershell
git clone --recurse-submodules git@github.com:myamlak/bladawiec.git
# or, in an existing clone:
git submodule update --init
```

The default x86-64 build targets the AVX2 + FMA instruction-set tier: every first-party
translation unit carries `/arch:AVX2` (GCC and Clang: `-mavx2 -mfma -mf16c`, with
`-ffp-contract=off`). The tier is program-wide because the Boys kernel is header-defined and the
library refuses a program whose translation units disagree about it, so the `qcx` binary an
x86-64 build produces needs an AVX2-capable processor. `CMakePresets.json` carries a baseline
preset and a runtime-dispatch preset for other machines.

Configure, build and test (native Windows):

```powershell
cmake --preset windows-msvc
cmake --build build/windows-msvc
ctest --test-dir build/windows-msvc --output-on-failure
```

AddressSanitizer build (`QCX_ASAN`, MSVC only):

```powershell
cmake --preset windows-msvc-asan
cmake --build build/windows-msvc-asan
ctest --test-dir build/windows-msvc-asan --output-on-failure
```

CUDA backend (`QCX_ENABLE_CUDA`, off by default; requires the CUDA toolkit and is not part of
the default CPU build; the Windows preset is local-only, and CI's `linux-cuda` leg compiles and
device-links it with no GPU):

```powershell
cmake --preset windows-msvc-cuda
cmake --build build/windows-msvc-cuda
```

## Running a calculation

The build produces one command-line program, `qcx`:

```powershell
build\windows-msvc\driver\Release\qcx.exe run water.toml
```

A run reads one TOML file and writes to three places:

| Where | What |
| --- | --- |
| stdout | the result as a single JSON document |
| `<input>.out` | a human-readable report, written beside the input file |
| stderr | diagnostics, one `qcx: ` line per problem found |

So `qcx run water.toml` leaves `water.out` next to `water.toml`, and redirecting stdout still
yields the machine-readable document:

```powershell
build\windows-msvc\driver\Release\qcx.exe run water.toml > water.json
```

| Exit code | Meaning |
| --- | --- |
| 0 | success |
| 1 | the run failed, or the input was rejected — the problems are on stderr |
| 2 | the command line was malformed |

`qcx --help` lists the commands; `qcx run --help` prints the input schema.

## Documentation

- `docs/input-guide.md` — every input section and key, with a worked example.
- `docs/output-guide.md` — the report file and the JSON document.
- `docs/api-guide.md` — the API contract: errors, units, accuracy ladder, choosing a builder.
- `docs/maintainer-guide.md` — build presets, tests, the commit hook, the release process.
- `docs/refusals.md` — the catalogue of named refusals and the phase that owns each.
- `docs/qcx-run-schema.md` — the input schema reference.
- `docs/internal/` — internal planning documents: current status, working protocol and phase plans.

The API reference is generated with Doxygen, with this README as its front page:

```powershell
cmake --build build/windows-msvc --target qcx-docs
start build\doxygen\html\index.html
```

CI builds the docs on every push and uploads the HTML as the `qcx-api-docs` artifact.

## Working in this repo

See `CONTRIBUTING.md` for the house rules (naming, formatting, error handling, tests) and the
versioning policy, and [`CITATION.bib`](CITATION.bib) for the published work the algorithms,
kernels and vendored data derive from.

## License

BSD 3-Clause — see `LICENSE`.
