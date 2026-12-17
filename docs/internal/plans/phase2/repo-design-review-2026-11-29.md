# Cross-repository design review — adopted 2026-11-29

Source: `Q-repo-design-review.md` (the external reviewer's cross-repository review, read at
`bladawiec 1ae1c7e0`, boys `v5.3.4`, excgrid `v0.7.0`, and the four auxiliary repositories). This
document records what was verified, what changes in the Phase 2 plan, and what is an owner
decision. The review's implementer-day figures are **not** plan inputs (owner ruling 2026-10-23:
cost is not a reason to defer unless the work is measured in months); the order is by dependency
and acceptance.

## 1. Verification

| Finding | Verdict |
| --- | --- |
| X1 two grids: qcx `grid/` has radial/atomic/molecular/partition plus its own Lebedev table; the XC engine uses excgrid; the population charges use `qcx::grid::MolecularGrid` | **Confirmed** (`grid/src/`, `properties/src/charges.cpp`, `grid/src/xc_grid_engine.cpp`) |
| X2 refusals are prose: `Error{ErrorCode, std::string}`, tests match substrings | **Confirmed in structure**: `core/include/qcx/error.hpp`; the review's 1,617 `HasSubstr` count did not reproduce with a `*/tests` glob (0 there), but `kUnimplemented` appears 386 times repo-wide. The hazard stands |
| X3 qcx includes boys internals | **Confirmed**: `boys_build_record.cpp`, `eri_cuda.cpp/.cu`, `integrals/f16.hpp` include `boys/boys_device_tables.hpp`, coefficient headers, `boys_cuda.hpp`, `f16.hpp` |
| X5 citation index | **Corrected**: `Qiu2015` was genuinely missing — added to `CITATION.bib`. The Luehr entry **exists** under `luehr2011dynamicprecision`; the code cited a non-existent `LuehrUfimtsevMartinez2011`, so the fix is a key correction in `precision_policy.hpp`, not a new entry |
| X7 method × builder monolith | **Confirmed**: `run_driver.cpp` 12,978 lines; `RunDriverOutcome` begins at 10,770 (2,029 lines) |
| X8 vocabulary in `io`; `properties` links `qcx-io` | **Confirmed**: `MethodType` in `io/include/qcx/io/run_input.hpp`; `properties/CMakeLists.txt` lists `qcx-io` |
| X12 stale `required-checks.txt` | **Confirmed and fixed**: the public run 44393715379 (2026-11-18, `1ae1c7e0`) reported all five required names green; the provenance now cites that run. `linux-mpi` also reported green; it becomes required with C1, not now |
| X9/X10/X11 (host-Eigen seam, two matrix vocabularies, comment history) | **Accepted as read**; no code change made in this pass |

## 2. What changes inside Phase 2 (seams laid where the code is written anyway)

| Seam | Rides on | Change to the plan |
| --- | --- | --- |
| Q-S1 stable refusal ids (`Error::id`, per-module `refusals.def`, docs table, record block) | First Wave-0 PR after A1 | Framework lands early; every new refusal is born with an id; the 1,617 prose matches migrate per module as touched |
| Q-S5 `mdspan` view + one `FockBuilder` interface (`Build` over k densities) | N9 | N9's `BuildJkMany` is born in the final shape; the device engine sits behind the same interface |
| Q-S7 two-electron kernel as data (`kCoulomb`, `kErf`, `kGaussian` seed terms) | D1 | D1's `CoulombKernel` becomes the three-form seed table; F12 and Gaussian-smeared embedding reuse it |
| Q-S7 response operator as `(A+B, A−B)` with a Davidson slot | B2b | B2b's four-block operator exposes both actions and the eigensolver slot for Phase 4 |
| Q-S7 `OneBodyTerm` list (XC as the first member) | B1 / R6 | The SCF loop sums a list; PCM and polarizable embedding plug in at Phase 8; a derivative refuses by name when a term lacks its hook |
| Q-S7 core-Hamiltonian provider (`ScalarRelativity`, `kX2C` refuses) | F1 / R6 | The ECP and embedding composers share one provider; X2C is a Phase 8 refusal |
| Q-S6 one grid | N5 | excgrid owns radial/angular/partition; qcx deletes its duplicate grid and points the population charges at excgrid's `BlockGrid`; check first whether any record pins charges on the qcx grid and report the movement |
| Boys consumer profile (`boys/consumer.hpp`, qcx drops internal includes) | Next boys release | qcx's `eri_cuda`, `boys_build_record` and `f16.hpp` use the profile only; a pin move becomes a pin move |
| excgrid SoA batch as the primary contract; `excgrid::grid`/`xc`/`dispersion` targets; SymPy cross-check | X2/X4 and X1's follow-up | The host batch path is measured before it becomes the default; the three targets are a follow-up to X1, not a rewrite of it |
| claimgate: boys' gate exports a claimgate book; retire the C++ claimgate | Lane B | One canonical gate (claimgate-python); boys keeps its measurement code and drops its verdict logic |

## 3. At the Phase 2 close, and before Phase 3

- **At the close:** Q-S2 one capability table driving `validate_input`, the planner, the record and
  the DoD matrix (it *is* DoD C1–C10 + D3 as data); Q-S4 `Calculation` library API with one SCF
  loop over builder objects and `qcx run` as a thin client; the hook guardrails (function length,
  comment length, refusal `HasSubstr`) with shrinking allowlists; Q-S9 per module as touched.
- **Before Phase 3:** Q-S3 `model` module and the DAG move `… storage → properties → io → driver`;
  retire the `Run*` mirrors per property; Q-S8 `tensorstore` below the compute modules and
  `storage` on top of it; a minimal Python binding over `Calculation` if the owner accepts §5.1.

## 4. Owner decisions this review raises

1. **Roadmap order:** move Phase 6 (geometry/TS/thermochemistry) before Phase 5 (multireference +
   F12), and start a minimal Python layer at the beginning of Phase 3 (recommended by the review).
2. **The meaning of "PBC" in Phase 8:** molecular-cluster embedding with many point charges
   (cheap) or crystalline DFT (a second program). The debt row must say which.
3. **A second PR slot per repository** for changes that move no number and no public signature
   (pin moves, citations, refusal-id migration, comment diet), with the same review and one-bump
   rule; today these queue behind feature work.
4. **Versioning:** a MINOR bump per PR (current, ≈ 0.40 by the Phase 2 close) or a version per
   release/tag with the changelog accumulating per PR.
5. **Research/product allocation:** freeze boys' option space to "finish and submit"
   until the Phase 2 close, with new boys options admitted only for a measured qcx need.
6. **Boys growth rule:** a new option ships if it serves a measured qcx need; only the
   second kind enters the consumer profile.

## 5. Owner rulings on the decisions, 2026-11-29

| # | Decision | Ruling |
| --- | --- | --- |
| 1 | Roadmap order | **Phase 6 before Phase 5**; the **minimal Python binding starts Phase 3** |
| 2 | Meaning of "PBC" in Phase 8 | **Molecular-cluster embedding only** (Ewald-summed point charges); crystalline DFT is not implied and is a separate decision if ever taken |
| 3 | Second PR slot | **Allowed**: one feature PR plus one maintenance PR per repository that moves no number and no public signature, same review and one-bump rule |
| 4 | Research/product allocation | **Keep both moving**; the review's "finish and submit" freeze is declined. New boys options continue to be admitted for a measured qcx need |

The replies to the review (2026-11-29), recorded for the release plan:

- **Consumer profile** (`boys/consumer.hpp`): a separate **v5.4.0** minor, after the **v5.3.6**
  lean-tier patch; do not fold a stability-promise header into a patch tag. The qcx include
  change follows the v5.4.0 pin.
- **Claimgate**: the snapshot is the freeze (owner 2026-11-29), so no separate
  freeze protocol or consult is needed. The rows can be exported as a claimgate book as an extra
  CI artifact now; the verdict-logic migration follows the snapshot as a later maintenance
  change.
- **boys-harness**: the ≤ 5 MB / digest / Zenodo policy applies to the **next** deposit;
  v1.0.47 and history are untouched. Zenodo is an external service, so the owner must approve it
  before the first archive.
- **Citations**: public `CITATION.bib` is the index; `CITATIONS.md` and the notices become
  generated after the review closes. Qiu2015 added; the Luehr key corrected.

## 6. Immediate actions already taken (2026-11-29)

- `Qiu2015` added to `CITATION.bib`; the two Luehr citations corrected to
  `luehr2011dynamicprecision`. Commit `17a45a26`.
- `required-checks.txt` verified against public run 44393715379 and its provenance rewritten;
  `linux-mpi` is recorded as reporting but stays out until C1 extends it.
- The boys tier-object gate work (v5.3.6) and the Fock lean contract remain separate Phase 2
  items; the review's boys consumer profile is the next boys release's content.
