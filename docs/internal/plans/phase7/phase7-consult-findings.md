Source: the consult record for Q-183 to Q-189, answered 2026-09-24; every DOI named below was resolved against Crossref by the author before it was written down.

## Phase 7 — ecosystem and interoperability

**CONFIRMED DEFECT — two comparison classes with nothing behind them, and the reviewer's verdict
is that they should be DELETED, not built or replaced.**

- **The open-source comparison class imports a submodule of a package the repository's own records
  state is not installed**, asserting `energy_diff < 1e-6`. **The package's input parser is a
  translator for a domain-specific language, not a stable API** — its own PsiAPI documentation warns
  *"the API should not be considered completely stable"*. And **ten things must all be pinned** for
  that tolerance to be attributable: version, integral engine, basis-set file, spherical-vs-Cartesian,
  both SCF thresholds, geometry units, symmetry treatment, auxiliary basis, DFT grid and functional,
  reference state.
- **The commercial comparison is not a comparison.** Its input format is documented; **its output
  format has no publicly available versioned specification**, and without a licence you cannot verify
  that a published file was produced with the settings you intend to compare against. *"It is a
  parsing exercise at best."* The class appears in the tree **only as an export format name**.

**What the minimal set should be**, ranked by value per unit of work, with what the plan omits:
**XYZ → Basis Set Exchange → QCSchema → TREXIO → cclib.** The plan names none of these. Sources:
BSE, *J. Chem. Inf. Model.* (2019), `10.1021/acs.jcim.9b00725`; TREXIO, *J. Chem. Phys.* (2023),
`10.1063/5.0148161`; cclib 2.0, *J. Chem. Phys.* **161**, 042501 (2024), `10.1063/5.0216778`.
**QCSchema v2 is current.** **QCArchive is an archive and workflow platform — not a format a code
implements.** **cclib is a consumer of legacy outputs, not an interchange format.**

**Packaging:** **nanobind is the current recommendation** — its documentation claims ~4× faster
compiles, ~5× smaller binaries and ~10× lower runtime overhead than pybind11, **and pybind11's own
author recommends migration**. HDF5's licence is permissive (SPDX `HDF5`).

**AND THE PRIORITY FINDING: no published work argues for an interoperability phase before analytic
gradients and second derivatives.** The codes that emphasise interoperability had gradients and
mature SCF already when they did. **What to build first is a correct analytic gradient for the
methods the code already supports, then second derivatives, then the minimal interoperability set.**
