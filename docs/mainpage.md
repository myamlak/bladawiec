# qcx API reference

qcx is a C++23 quantum-chemistry framework for molecular electronic structure. It reads
Gaussian basis sets in NWChem format, evaluates the one- and two-electron Gaussian integrals
those basis sets define, detects a molecule's point-group symmetry, builds DFT integration
grids, solves the self-consistent field equations, evaluates dispersion corrections, persists
integrals and restart state, and derives post-SCF properties and analytic nuclear gradients
from a converged density.

New to qcx? Start with the [README quick start](../README.md#quick-calculation) and the
[input guide](input-guide.md). This page is the API front page: what the modules offer, the
conventions they share, and where to enter the code.

## What the library offers

- **Molecules and basis sets** — a validated `Molecule` type in Bohr, periodic-table lookup,
  connectivity, and NWChem-format basis-set parsing.
- **Integrals** — overlap, kinetic, nuclear-attraction and dipole matrices; batched, dense and
  certified mixed-precision two-electron repulsion integrals; direct, density-fitted RI-J/K,
  fast-multipole (QFMM), incremental and lean Fock builders.
- **SCF** — closed-shell (`rhf`, `rks`), unrestricted (`uhf`, `uks`) and restricted open-shell
  (`rohf`, `roks`) drivers, DIIS acceleration, SAD and GWH initial guesses, symmetry blocking.
- **DFT and dispersion** — molecular integration grids, point-wise AO and exchange-correlation
  evaluation, and D3/D4 dispersion through `excgrid`.
- **Response and gradients** — response operators, the analytic nuclear gradient and its terms.
- **Storage and properties** — on-disk tensor and integral stores, SCF checkpoints, Molden
  export, populations, moments, QTAIM, ETS-NOCV, ESP charges.
- **Driver** — `qcx run input.toml` parses and validates a TOML input and runs the calculation
  end to end.

The modules form a dependency-enforced DAG (see below), and each builds as its own CMake
library (`qcx-core`, `qcx-integrals`, ...), so a program that needs only basis sets and
integrals links those and nothing else.

## Conventions

Three conventions hold across the whole public API.

- **Errors are values.** Every fallible operation returns \ref qcx::Result — a
  `std::expected` holding either the value or a \ref qcx::Error. Nothing in the
  framework throws. \ref qcx::Error pairs a \ref qcx::ErrorCode category with a
  message, and \ref qcx::ToString names the category.
- **Construction is fallible.** A type that cannot exist without validating its inputs
  has no public constructor; it exposes a static `Create(...)` returning
  `qcx::Result<T>`. Every container, engine and builder below is created that way.
- **Accuracy is chosen once.** \ref qcx::integrals::AccuracyPreset names the one
  user-facing accuracy word (`kLoose`, `kNormal`, `kTight`), and every threshold the
  engines use is derived from it rather than set per subsystem (see the accuracy table
  in the API guide).

## Entry points

| Entry point | What it is |
| --- | --- |
| \ref qcx::io::ParseRunInputFile, \ref qcx::io::ValidateInput, \ref qcx::driver::RunDriver | the file-driven path: parse a TOML run description, check it, run it end to end |
| \ref qcx::io::RunInput, \ref qcx::io::RunResult, \ref qcx::io::SerializeRunResultJson | the input schema, the result it produces, and the JSON writer |
| \ref qcx::molecule::Molecule, \ref qcx::molecule::Atom | a molecule: validated atoms carrying Bohr coordinates |
| \ref qcx::molecule::Connectivity, \ref qcx::molecule::FindElement | bond connectivity, and the periodic-table lookup |
| \ref qcx::basisset::BasisSet, \ref qcx::basisset::Shell, \ref qcx::basisset::ParseNwchemFile | a parsed basis set, its contracted shells, and the reader |
| \ref qcx::symmetry::SymmetryAnalysis, \ref qcx::symmetry::PointGroup, \ref qcx::symmetry::SalcSet | point-group detection, the Abelian group used for computation, and symmetry-adapted combinations |
| \ref qcx::integrals::BuildOverlapMatrix, \ref qcx::integrals::BuildKineticMatrix, \ref qcx::integrals::BuildNuclearAttractionMatrix, \ref qcx::integrals::BuildDipoleMatrix | the one-electron matrices |
| \ref qcx::integrals::ComputeEriBatch, \ref qcx::integrals::BuildEriTensor, \ref qcx::integrals::ComputeEriBatchCertified | two-electron repulsion integrals: batched, dense, or through the certified mixed-precision pipeline |
| \ref qcx::integrals::DirectJkFockBuilder, \ref qcx::integrals::RiFullFockBuilder, \ref qcx::integrals::QfmmJBuilder, \ref qcx::integrals::IncrementalFockBuilder, \ref qcx::integrals::LeanDirectFockBuilder | Fock-matrix builders |
| \ref qcx::scf::RunRhfScf, \ref qcx::scf::RunUhfScf | the closed-shell and unrestricted SCF drivers |
| \ref qcx::scf::DiisExtrapolator, \ref qcx::scf::BuildSadGuess, \ref qcx::scf::BuildGwhGuess | convergence acceleration and the initial guesses |
| \ref qcx::grid::MolecularGrid, \ref qcx::grid::AoEvaluator, \ref qcx::grid::XcGridEngine | the DFT integration grid, point-wise AO evaluation, and the exchange-correlation engine |
| \ref qcx::dispersion::EvaluateDispersion, \ref qcx::dispersion::ResolveDispersion | D3/D4 dispersion energy and parameter resolution |
| \ref qcx::response::MatrixFreeEriDerivative, \ref qcx::response::SolveNuclearDisplacementResponse | matrix-free ERI derivatives and orbital-response solves |
| \ref qcx::tensorstore::BlockStore, \ref qcx::tensorstore::IndexSpace | tiled host/disk tensor storage and its index space |
| \ref qcx::storage::EriStore, \ref qcx::storage::SaveScfCheckpoint, \ref qcx::storage::LoadScfCheckpoint | on-disk integrals and SCF restart |
| \ref qcx::properties::AnalyzePopulations, \ref qcx::properties::AnalyzeQtaim, \ref qcx::properties::AnalyzeNocvEts, \ref qcx::properties::AnalyzeEspCharges | populations, QTAIM, ETS-NOCV, and ESP charges |
| \ref qcx::linalg::DenseMultiply, \ref qcx::linalg::MultiplyBatched, \ref qcx::linalg::Eigenpair | the linear-algebra seam: dense products, batched products, eigenpairs |
| \ref qcx::memory::Tensor, \ref qcx::memory::DeviceBuffer, \ref qcx::memory::WorkspaceBudget | dense storage and workspace accounting |
| \ref qcx::backend::CpuTag, \ref qcx::backend::CudaTag, \ref qcx::backend::DetectTopologyProfile | the execution backends and the machine probe |

## Accuracy

The framework has one user-facing accuracy word — \ref qcx::integrals::AccuracyPreset —
and derives every threshold the engines use from it, so accuracy is chosen once rather
than per subsystem:

| Preset | J/K energy budget | Schwarz | Density | Certified fp32 gate | QFMM theta | QFMM order |
| --- | --- | --- | --- | --- | --- | --- |
| `kLoose` | 1e-6 Eh | 1e-8 | 1e-8 | 1e-8 | 0.45 | 5 |
| `kNormal` (default) | 1e-10 Eh | 1e-10 | 1e-10 | 1e-10 | 0.3 | 5 |
| `kTight` | 1e-12 Eh | 1e-12 | 1e-12 | 0 (off) | 0.0 | 0 |

\ref qcx::integrals::SchwarzThreshold, \ref qcx::integrals::DensityThreshold and
\ref qcx::integrals::MixedPrecisionThreshold are the mappers behind those columns, and
\ref qcx::integrals::ThetaForPreset the QFMM column. A gate of zero disables the
single-precision path rather than tightening it, which is why `kTight` reproduces the
strict fp64 path. The two QFMM columns are the near/far classification and multipole order;
a theta of zero degenerates to the near-field-only path.

## Module DAG

A module may use the modules to its left and none to its right. Upward and sideways
dependencies fail the build, so the arrows below are the whole of the allowed
dependency surface.

```
core -> backend -> memory -> linalg -> tensorstore -> molecule -> symmetry -> basisset
     -> grid -> dispersion -> integrals -> scf -> response -> storage -> io -> properties -> driver
```

| Module | API group | What it provides |
| --- | --- | --- |
| `qcx-core` | \ref qcx-core, \ref qcx-log | errors as values, result types, logging |
| `qcx-backend` | \ref qcx-backend | execution backends and machine probing |
| `qcx-memory` | \ref qcx-memory | dense tensors, device buffers, workspace accounting |
| `qcx-linalg` | \ref qcx-linalg | dense and batched products, iterative eigenproblems, sparse solves |
| `qcx-tensorstore` | \ref qcx-tensorstore | tiled host/disk tensor storage, index spaces, scratch directories |
| `qcx-molecule` | \ref qcx-molecule | atoms, geometry, elements, connectivity |
| `qcx-symmetry` | \ref qcx-symmetry, \ref qcx-symmetry-salc | point-group detection, character tables, SALCs |
| `qcx-basisset` | \ref qcx-basisset | NWChem-format basis parsing |
| `qcx-grid` | \ref qcx-grid | radial and angular quadrature, Becke partitioning, XC integration |
| `qcx-dispersion` | \ref qcx-dispersion | D3 and D4 dispersion energies, gradients and Hessians |
| `qcx-integrals` | \ref qcx-integrals | one- and two-electron integrals, screening, Fock builders |
| `qcx-scf` | \ref qcx-scf | RHF, UHF and restricted open-shell drivers, DIIS, initial guesses, symmetry labelling |
| `qcx-response` | \ref qcx-response | response operators, matrix-free ERI derivatives, orbital-response solves |
| `qcx-storage` | \ref qcx-storage | on-disk integral stores and checkpoints |
| `qcx-io` | \ref qcx-io | the TOML input schema, validation, JSON results, Molden export |
| `qcx-properties` | \ref qcx-properties | population analyses, moments, QTAIM, ETS-NOCV, EDDB, ESP, gradients |
| `qcx-driver` | \ref qcx-driver | end-to-end run orchestration and builder selection |

## References

The algorithms, kernels and tabulated data in this framework derive from published work
collected in [`CITATION.bib`](../CITATION.bib), including Boys (1950), McMurchie and Davidson
(1978), Helgaker, Jørgensen and Olsen (2000), Roothaan (1951), Pulay (1980), Becke (1988),
Mitoraj, Michalak and Ziegler (2009), and the other sources listed there.

## Indexes

- [Class index](annotated.html) — every documented class and struct.
- [File index](files.html) — the headers, by module.

The companion [input guide](input-guide.md), [result guide](output-guide.md) and
[API guide](api-guide.md) cover using the driver and calling the libraries.
