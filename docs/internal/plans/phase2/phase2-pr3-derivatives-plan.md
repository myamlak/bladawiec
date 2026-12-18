# PR3 — the public derivative surface, and the tau refusal

**Chosen 2026-09-24** from a survey of Phase 2's actual state at `8361b216`, verified against the
tree rather than against the planning documents — which were written before two merges and are
wrong in six places.

## Why this chunk

**The finding that decides it: no run in the repository can produce a total nuclear gradient.**
The only gradient-adjacent input key holds the density matrix **fixed**, and PR #2 landed both
`response_gradient` and `ri_gradient` with **no consumer outside their own tests**. Under the
consumer-reachability rule, PR #2's derivative work is **undelivered**.

The binding dependency is **16 → 18**: Stage 18's own plan says the nuclear-displacement
right-hand side *consumes* Stage 16. And **Stage 16's public surface does not exist** —
`one_electron.hpp` and `two_electron.hpp` carry **no derivative entry point at all**. The internals
are complete (`md_derivative.hpp`, `md_eri_derivative.hpp`); what is missing is **promotion**.
PR2's plan said to land this surface and it did not land.

Behind it: once the surface exists, total-gradient assembly becomes writable, and behind that sit
**Milestone 8 (harmonic frequencies) and Milestone 9 (geometry optimisation)**, which today have no
consumer path at all.

---

## Part 0 — the documents, first

Six statements are false against the tree. Two are **contradictions** — two live statements that
cannot both hold — and four are **flat falsehoods** carrying a currency marker.

| File | Says | Tree says |
|---|---|---|
| `phase2-stage15-phase2-close-plan.md:63` | sequence omits Stage 19 | the master plan's authoritative line includes it |
| `phase2-master-plan.md:424` | "9–14, then 16 → 17 → 18, then 15" | same file, `:1092`/`:1138` |
| `steps_summary.md:433-435` | excgrid "carries uncommitted second-derivative work… not landed" | clean at `075b97e`; committed |
| `steps_summary.md:425-427` | tier shipped for "one functional of twenty-four" | **7 of 24** |
| `steps_summary.md:481-484` | `response_gradient.*` "untracked. Not landed" | tracked at HEAD, landed in `8361b216` |
| `phase2-work-plan.md:273-274` | "no Kohn-Sham run requests any property" | `ks_input_file_test.cpp:281-313` runs rks requesting two |

**Nothing is implemented until these are corrected**, because the plan below would inherit them.
The last row matters most: it is the premise of a **still-live** RKS/NOCV defect —
`run_driver.cpp:1983-1988` guards on `isUnrestricted` only.

---

## Block A — the public derivative surface

**One interface decision, made before any header is written**, because two lanes will produce two
headers that must compose:

> **The new entries follow the shape already landed in `ri_gradient.hpp`.**

`ComputeRiCoulombGradient` is the only public derivative entry in the tree; it is tested, reviewed
and merged. Consistency with it beats a layout invented for the new entries. The lanes read it
first and state the shape they adopted.

**Acceptance: each entry gated by a central finite difference on a small fixture.** The project's
building-block pattern — exact, cheap, no statistics.

### Lanes

| Lane | Owns (exclusive) | Produces |
|---|---|---|
| **L0 — build seam** | `integrals/CMakeLists.txt` | both test-target stanzas, landed **against absent sources**, then frozen |
| **L1 — one-electron** | `one_electron.hpp`, `one_electron*.cpp`, `internal/md_derivative.hpp`, `one_electron_gradient_test.cpp` | public S/T/V derivative entry + FD gate |
| **L2 — two-electron** | `two_electron.hpp`, `two_electron*.cpp`, `internal/md_eri_derivative.hpp`, `eri_gradient_test.cpp` | public ERI derivative entry + FD gate |

**L0 lands first and alone.** `integrals/CMakeLists.txt` is the *only* file two lanes would
otherwise both touch, and **a split with two writers in one file is not a split.** Without L0,
L1 and L2 must run sequentially.

**They share `internal/md_hermite.hpp`** — both *include* it, neither edits it. A library edge, not
a collision.

**Beyond this the chunk does not split further.** Running Stages 11, 13 or 14 alongside buys
throughput, not dependency progress — none is unblocked by this.

---

## Block B — the tau refusal

**A shipped name produces a wrong answer today, and every internal check passes it.**

`tau_x` is advertised from `FunctionalNames()`, accepted by the validation policy, and evaluated
through a positional adapter whose own documentation says it cannot carry τ. It is evaluated at
**τ = 0** for both spins, and a live run confirms it completes: `exit=0`, `converged: true`.

What that produces, read off the generated kernel:

- At σ = 0 the enhancement is exactly **13/12**, while the functional's own uniform-gas limit is
  exactly **1**. **Wrong at the one point where the functional is exact.**
- `τ_P = −σ/(8ρ)` is **negative** wherever the density is non-uniform — a Pauli kinetic-energy
  density no density can produce. The evaluation point is outside the variable's physical range.
- The τ-derivative is computed and **discarded**: `vtau` has zero occurrences in `grid/`.

**Why nothing caught it: the error is internally consistent.** The gradient leg differentiates the
same τ≡0 integrand, so a finite-difference gradient check **passes** and SCF converges cleanly to
the wrong number. The seam is *explicitly skipped* by excgrid's own contract test, which
`continue`s past every τ-reader.

**Only one of 24 names has the shape — but the shape is the class.**

### The work

1. **A refusal keyed on `RequiredMask()`, not on the string `"tau_x"`.** A string guard is exactly
   the fixture-a-name pattern this project already rejected, and would not cover the next meta-GGA.
   The message names the missing components.
2. **The registry and the unknown-name refusal must stop listing it as runnable** — the refusal is
   what makes a run honest, and the listing must say "named but not runnable here".
3. **The test that catches the next one**, which is the durable part:
   - walk `excgrid::FunctionalNames()` and assert each name **either** refuses with a named error
     **or** can supply every component its `RequiredMask()` demands — **this fails on `tau_x`
     today and catches the next meta-GGA at registration**;
   - the end-to-end half: sweep the shipped names through the driver, each must refuse or converge.

**Cost: ~15–25 lines plus two tests.** Touches no file Block A touches.

**The real fix is a commissioned feature, not a patch, and it is all-or-nothing.** τ does not exist
in `grid/` at all; supplying τ to the energy while leaving `vτ` out of the potential would be
**worse than the refusal** — a variational statement the run does not satisfy.

---

---

## Block C — the dispersion consumer

**The same gap as Block A, in a different subsystem.** D3/D4 have landed in `external/excgrid` —
D4 at 0.997913 of its reference — and **there is no consumer anywhere in the framework**: zero
`dispersion` hits across `io/`, `driver/`, `grid/`, `scf/`, `molecule/`, `properties/`,
`integrals/`. Under the consumer-reachability rule that work is **undelivered**.

**Where:** `io/` (an input key), `scf/` (the energy term), `result_json` (the result block).

**Interface decided before it writes**, exactly as Block A's was: the key name and the block shape
are settled first, so a later property does not have to be accommodated by a schema that was
guessed.

**Acceptance:** a run from an input file that requests dispersion, with its energy checked against
the excgrid reference the kernel side already carries.

---

## Block D — the second-derivative tier, 7 of 24 → 24 of 24

**Where:** `external/excgrid` — **a separate repository**, so it cannot collide with any framework
lane. Mechanical and generated rather than derived.

**It buys no dependency progress for this PR** — it is what a *later* CPKS/Hessian chunk consumes.
It is here because it parallelises for free and because the tier's own acceptance rule already
exists: the tier needs **its own** named exact condition, since the derivative of an exact relation
is exact and the energy's condition does not imply the tier's.

**Coordination cost, stated rather than discovered at merge:** this moves the excgrid pin, so the
framework's submodule pointer changes. Whoever merges last re-points it.

---

## Block E — the RKS/NOCV path

**A second live wrong-answer path, of the same class as Block B, and it is here for that reason
rather than for tidiness.**

An RKS run that requests NOCV takes a path guarded on `isUnrestricted` only
(`run_driver.cpp:1983-1988`), and `properties/include/qcx/properties/nocv.hpp:194` takes no
functional. The premise that hid it is *in the documents* — `phase2-work-plan.md:273-274` asserts
that no Kohn-Sham run requests any property, while `ks_input_file_test.cpp:281-313` runs rks
requesting two. **Part 0 corrects the document; this block corrects the code.**

**Acceptance:** an RKS run requesting NOCV either produces the functional-correct result or refuses
with a message naming what is missing — and a test that exercises the RKS path specifically, since
the existing property tests are Hartree-Fock.

**First establish which it is.** If the RKS result is silently wrong, that is a wrong-answer path and
the closure is a refusal until it is right. If it is already correct for some reason the survey did
not reach, **say so and close the block with the evidence** — do not add a guard to a path that does
not need one.

---

## File ownership across the whole PR

**The only real hazard left is one file.** `driver/src/run_driver.cpp` is plausibly touched by
**Block B** (mirroring the refusal for a validation-time message), **Block C** (wiring the term) and
**Block E** (the guard). **That is one file with three candidates, which is not a parallel split.**

Resolve it the way Block A's seam is resolved: **name a single owner for that file at kickoff**, and
have the other two blocks request their edit through it. Everything else in this PR is disjoint —
and Block D cannot even share a working tree with the rest.

---

## What deliberately does not land

- **The τ plumbing** — see above; a feature, gated on being done completely.
- **Total gradient assembly (chunk E)** — it needs Block A plus Stage 18's solver; it is the natural
  first piece of PR4.
- **CPHF core completion** — downstream of Block A, which is the point.
- **Stages 11, 13, 14, 20, and milestones 2, 4, 7, 9–14** — disjoint but unblocked by nothing here.
- **The RKS/NOCV defect** — found during the survey, still live, and it belongs with the property
  work rather than here. **Recorded, not fixed.**

---

## Risks

| Risk | Looks like | Caught by |
|---|---|---|
| L1 and L2 write `CMakeLists.txt` too | a merge conflict at the join | L0 lands first and the file is frozen |
| The two headers disagree | a composition error at the seam | the interface decision, recorded before either header |
| A derivative passes its own check and is wrong | smooth, plausible, wrong numbers | **the FD gate is central and on a low-symmetry fixture** — a symmetric molecule hides transposes |
| The refusal becomes a string guard | the next meta-GGA repeats this | keyed on `RequiredMask()`, with the walk test |
| The τ fix is half-done | energy without the potential | explicitly out of scope; all-or-nothing |
| Part 0 is skipped | the plan inherits stale premises | it is Part 0 and blocks the rest |
