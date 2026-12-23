# bladawiec (qcx)

**qcx** is a C++23 quantum-chemistry framework for molecular electronic structure: Gaussian
basis sets, one- and two-electron integrals, DFT integration grids, self-consistent field (SCF)
solvers, dispersion corrections, checkpointed storage, and the properties that follow from a
converged density. It ships as a set of independently usable C++ libraries organised as one
dependency-enforced module DAG, and as a command-line driver (`qcx run`) that reads a TOML
input, runs the calculation, writes a JSON result to stdout and a human-readable report beside
the input.

New to qcx? The quick calculation below runs water in one command; the input guide
(`docs/input-guide.md`) documents every current input key.

## What you can do

| Area | What qcx provides |
| --- | --- |
| Molecules and basis sets | NWChem-format basis-set parsing, a validated `Molecule` type (Bohr), periodic-table lookup, bond connectivity |
| Integrals | overlap, kinetic, nuclear-attraction and dipole matrices; batched, dense and certified mixed-precision two-electron repulsion integrals |
| Fock builders | direct J/K, density-fitted RI-J/K, fast-multipole J (QFMM), incremental and lean direct builders, all sharing one accuracy ladder |
| SCF | closed-shell (`rhf`, `rks`), unrestricted (`uhf`, `uks`) and restricted open-shell (`rohf`, `roks`) SCF, DIIS acceleration, superposition-of-atomic-densities (SAD) and generalized Wolfsberg–Helmholz (GWH) initial guesses, point-group symmetry detection and symmetry-adapted combinations |
| DFT and dispersion | molecular integration grids, point-wise AO and exchange-correlation evaluation; D3 and D4 dispersion through the vendored `excgrid` library |
| Gradients and properties | analytic nuclear gradient and closed-shell analytic Hessian, populations, QTAIM, ETS-NOCV, ESP charges, moments, Molden export |
| Storage | on-disk tensor/integral store and SCF checkpoint/restart (HDF5, optional) |
| Driver | `qcx run input.toml`: one TOML file in, JSON on stdout, a report and diagnostics |

Three conventions hold across the public API: errors are values (`qcx::Result<T>` and
`qcx::Error`; nothing throws); fallible types are constructed through a static `Create(...)`;
and accuracy is chosen once through the `AccuracyPreset` ladder rather than per subsystem.

## Quick start

### Windows

Prerequisites: Visual Studio 2026 with "Desktop development with C++", CMake 3.27 or newer, Git,
and vcpkg. Clone the repository and its submodules:

```powershell
git clone --recurse-submodules https://github.com/myamlak/bladawiec.git
cd bladawiec
```

The `windows-msvc` preset expects vcpkg at `C:/vcpkg` and uses the Boost.Graph and HDF5 packages
from it. If vcpkg is not already installed there, install it:

```powershell
git clone https://github.com/microsoft/vcpkg C:/vcpkg
C:\vcpkg\bootstrap-vcpkg.bat
C:\vcpkg\vcpkg.exe install boost-graph:x64-windows hdf5:x64-windows
```

If vcpkg lives elsewhere, pass its toolchain file at configure time:
`-DCMAKE_TOOLCHAIN_FILE=<path>/scripts/buildsystems/vcpkg.cmake`. To skip HDF5 I/O and its
package, add `-DQCX_ENABLE_IO=OFF`.

Configure, build in Release, and run the tests:

```powershell
cmake --preset windows-msvc
cmake --build --preset windows-msvc-release
ctest --test-dir build/windows-msvc -C Release --output-on-failure
```

The command-line program is `build\windows-msvc\driver\Release\qcx.exe`.

### Linux and WSL

Prerequisites: CMake 3.27 or newer, Git and a C++23 compiler (g++ shown). Install the compiled
dependencies (Debian/Ubuntu shown), then configure and build with Ninja:

```sh
sudo apt-get install -y ninja-build g++ libboost-dev libboost-graph-dev libhdf5-dev
cmake -S . -B build/linux -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build/linux
ctest --test-dir build/linux --output-on-failure
```

The command-line program is `build/linux/driver/qcx`.

### Optional configurations

AddressSanitizer (MSVC only):

```powershell
cmake --preset windows-msvc-asan
cmake --build build/windows-msvc-asan --config Debug
ctest --test-dir build/windows-msvc-asan -C Debug --output-on-failure
```

CUDA backend (`QCX_ENABLE_CUDA`, off by default; requires the CUDA toolkit and a GPU-capable
build):

```powershell
cmake --preset windows-msvc-cuda
cmake --build build/windows-msvc-cuda --config Release
```

## Quick calculation

Save this input as `water.toml`:

```toml
[molecule]
charge = 0
multiplicity = 1
atoms = [
    ["O", 0.0,  0.0000, 0.0000],
    ["H", 0.0,  0.7570, 0.5870],
    ["H", 0.0, -0.7570, 0.5870],
]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
accuracy = "kNormal"

[scf]
max_iterations = 100
energy_tolerance = 1e-8
density_tolerance = 1e-6
use_diis = true
```

Only `[molecule]`, `[basis]` and `[method]` are required; the `[scf]` block above states the
default convergence settings explicitly. Run the calculation on Windows:

```powershell
build\windows-msvc\driver\Release\qcx.exe run water.toml
```

or on Linux and WSL:

```sh
build/linux/driver/qcx run water.toml
```

A run writes three places:

| Where | What |
| --- | --- |
| stdout | the result as a single JSON document |
| `water.out` | a human-readable report, written beside the input file |
| stderr | diagnostics, one `qcx: ` line per problem found |

The report opens with the request and the converged result:

```text
qcx run report
------------------------------------------------------------------
molecule      H2O        charge 0     multiplicity 1
basis         sto-3g     3 atoms      7 basis functions
method        rhf        accuracy kNormal
builder       direct / lean / cpu    (size ladder)

SCF
  converged          yes          8 iterations
  total energy       -74.9631 Hartree
```

Redirect stdout to keep the machine-readable result, and read `total_energy_hartree`:

```powershell
build\windows-msvc\driver\Release\qcx.exe run water.toml > water.json
```

| Exit code | Meaning |
| --- | --- |
| 0 | success |
| 1 | the run failed, or the input was rejected — the problems are on stderr |
| 2 | the command line was malformed |

`qcx --help` lists the commands; `qcx run --help` prints a summary of the input schema.
The input guide (`docs/input-guide.md`) covers every table and key, the result guide
(`docs/output-guide.md`) walks through the report and JSON, and the schema reference
(`docs/qcx-run-schema.md`) is the full technical reference.

## Using the libraries

Each module builds as its own CMake library target (`qcx-core`, `qcx-basisset`,
`qcx-integrals`, `qcx-scf`, `qcx-grid`, `qcx-dispersion`, `qcx-response`, `qcx-storage`,
`qcx-io`, `qcx-properties`, `qcx-driver`, ...), so a program that needs only basis sets and
integrals links those and nothing else. Consume the tree from source with CMake
`add_subdirectory` (there is no installed-package export yet):

```cmake
add_subdirectory(path/to/bladawiec)
target_link_libraries(myapp PRIVATE qcx-integrals qcx-basisset qcx-molecule)
```

The default x86-64 build targets AVX2 + FMA, so a consumer linked against it must compile its
own translation units at the same tier (or configure the baseline or dispatch preset). Boost.Graph
is required; HDF5 is needed only while `QCX_ENABLE_IO=ON`, so `-DQCX_ENABLE_IO=OFF` drops it.
The headers live under `<module>/include/qcx/<module>/` (for `core`, directly under
`core/include/qcx/`). The public API uses `qcx::Result<T>`
for fallible calls and static `Create(...)` factories for validated types; the
API guide (`docs/api-guide.md`) states the contract, units, accuracy ladder and builder choices,
and the generated Doxygen reference lists every entry point.

```
core -> backend -> memory -> linalg -> tensorstore -> molecule -> symmetry -> basisset
     -> grid -> dispersion -> integrals -> scf -> response -> storage -> io -> properties -> driver
```

The module order is enforced by `tools/check_dag.py`: a module may use the modules to its left
and none to its right.

## Dependencies

Vendored as pinned git submodules: under `third_party/` Eigen, spdlog, GoogleTest, stdexec,
nlohmann/json, toml++, Spectra, amgcl, Google Benchmark and HighFive; under `external/` the Boys
and excgrid libraries. Boost.Graph and HDF5 are the only required compiled external dependencies:
vcpkg on Windows, system packages on Linux. `QCX_ENABLE_IO` (HDF5) is ON by default.

## Limits and current scope

- The default x86-64 build targets the AVX2 + FMA instruction set and needs an AVX2-capable
  processor. `QCX_ISA=baseline` (the `-baseline` presets) builds for any x86-64 machine;
  `QCX_ISA=dispatch` builds one binary carrying both tiers.
- SCF supports all six method words: `rhf`, `uhf`, `rohf`, `rks`, `uks`, `roks`. Analytic nuclear
  gradients are admitted on all six methods; the closed-shell analytic Hessian (RHF and RKS
  references) is available through `qcx-properties`. Geometry optimisation and analytic Hessians
  are not yet part of the driver.
- Some property tables cover a limited element range: the SAD and Hirshfeld atomic tables stop at
  Z = 19, as do the Nalewajski–Mrozek and NOCV Aufbau tables; the D3 dispersion table covers
  Z = 1..94 and the D4 table Z = 1..85; a Becke partition needs a tabulated Bragg-Slater radius
  (Z = 1..46).
- The input reference lists the exact refusals for unsupported combinations and keys.

## Documentation

- `docs/input-guide.md` — every current TOML table and key, with a worked example.
- `docs/output-guide.md` — the report file and the JSON document.
- `docs/api-guide.md` — errors, units, accuracy ladder, choosing a builder.
- `docs/qcx-run-schema.md` — detailed input and output schema.
- `docs/refusals.md` — named error ids returned by rejected runs.
- `docs/maintainer-guide.md` — build presets, tests, the commit hook, contributing.
- `CONTRIBUTING.md` — house rules; `CITATION.bib` — published work the algorithms, kernels and
  vendored data derive from.

The API reference is generated with Doxygen, using this README as its front page:

```powershell
cmake --build build/windows-msvc --config Release --target qcx-docs
start build\doxygen\html\index.html
```

## License

BSD 3-Clause — see `LICENSE`.
