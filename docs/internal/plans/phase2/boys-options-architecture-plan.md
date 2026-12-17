# Boys library — the options architecture

**This is the priority work.** Written 2026-09-24 from
measurements taken that day, all at revision `04af2b9` unless stated. Extended the same evening with
the evaluation, rational and device findings.

## The goal, in the owner's words

> *"we do not want to establish the best option. Best option depends on hardware and exact consumer
> needs. We want library that allows to choose between many fine-level parameters and
> approximations, give honest guarantees of accuracy for any choice and some measure functionality
> that would allow consumer to call it and get the picture with efficiency on his machine."*

**Three requirements, and they are the contract:**

1. **Choice at the fine level** — approximation family, evaluation scheme, interval granularity,
   multiply-add route, precision, and whatever the device path adds.
2. **An honest accuracy guarantee for *every* choice** — each combination carries its own
   **measured** bound over its own stated domain. Not for the default; for any of them.
3. **A measure function the consumer calls** — returns the efficiency picture on *their* machine,
   in *their* call shape, with its resolution stated.

**The library never ranks.** It reports cost, spread, resolution and bound per option. A
recommendation is a service; the picture is the product. **The refusal path matters more than the
recommendation path.**

## The evidence base — what was actually measured

| finding | number | where |
| --- | --- | --- |
| **Horner on monomials beats the split Clenshaw** | **+61.8% x64, +26.8% AVX2** (real call shape, stored 9) | cost ladder |
| **The ranking inverts between builds** | x64: fma forms are *worst*; AVX2: *best* | cost ladder |
| **Why** | x64 baseline compiles `std::fma` to a **CRT call** | `dumpbin /imports` |
| **The scheme in use is the most expensive of five measured** | ~2 fma + a subtract per coefficient | cost ladder |
| **The 6.6-stored crossover prediction is refuted** | x64 plain direct wins from stored 1–3; x64 fma never wins; AVX2 ≈7 | cost ladder |
| **Rational is leaner, flatly** | 1.12–1.38× across a 120× width range, **no trend** | granularity sweep |
| **Narrow intervals cut the requirement** | **19 → 7 stored** from width 17.09 to 1/7 | granularity sweep |
| **And the seed table stays L1-resident** | 4.8 KB at width 1/7; the library's own shape is 10.7 KB total | granularity sweep |
| **The multiply-add route: both certified** | fused and separate each hold every lane's bound | fma work |
| **Horner is numerically safe** | deg 18: 0.34 ULP vs Clenshaw's 1.13; deg 24: 1.22 vs 0.58 | cost ladder |
| **Rational at matched target** | region B **19 → 12 stored**, delivered 9.92e-15 → 4.46e-14 | rational lane |
| **Region A total stored** | **1320 → 891** (shipped 40/order against rational 26–28) | rational lane |
| **A rational fit for the values alone is not a seed** | region A's rational pieces hold the band's 3e-14 and **not** the lane's 1e-15; after the gain their worst is 6.01e-12, **18 of 66 pieces over the bar**, against the shipped table's 1.04e-14 and 0 of 66 | rational lane |
| **Horner certified, and at the floor** | region A 1.11e-16 against split Clenshaw's 2.22e-16 — **both one or two ULP of the returned value**, so the advantage is real and not spendable | Horner lane |
| **THE AXES ARE NOT INDEPENDENT** | the separate route costs Horner exactly ×2 on region A and costs split Clenshaw **nothing** | Horner lane |
| **The pins did not move** | `39 of 39` and `53.1%` identical across **five builds** — baseline, Release, Debug, separate, fused | verified |

**Two things measured that constrain the design:** the evaluator choice contributes only ~1 ULP
where the fit is comfortable — *"the rung's accuracy is set by the fit; the evaluator choice is
free"* — **but at the margin it is not negligible** (the direct sum passed F₀'s first piece at only
×1.50). And **no cache turn was resolvable**, because the instrument's own stream exceeds L2 — so
granularity rests on coefficient counts, not on a measured crossover.

**The axis-interaction row is the load-bearing one.** It is the first measured instance of two
option axes composing non-trivially, and it is the argument for certifying **combinations** rather
than axes: a per-axis optimum cannot be composed into a combination optimum.

## The axes

| axis | sides | state |
| --- | --- | --- |
| approximation family | Chebyshev, rational minimax | **both implemented, not yet composed** — the two branches conflict in 6 files |
| evaluation | split Clenshaw, Horner, and the **region-A matrix-product transform** (the direct-sum family, across orders) | Horner certified; **no across-orders packed lane exists** |
| granularity | several widths, each certified | **generator-time only — no consumer knob** |
| multiply-add route | fused, separate | **a build fact** (`BOYS_MULADD_SEPARATE`), not a parameter; `RouteInForce()` reports honestly |
| **precision** | fp64, double-single, fp32, fp16, bf16, native half | **family and granularity must be chosen *per precision*** — see below |
| device | host, CUDA | the device path **shares the coefficients** |

**The approximation is certified once and shared; the evaluation is selected per target.** The CUDA
path already includes the same `boys_coefficients.hpp`, so this is the existing structure rather
than a new one.

**Only two axes are true consumer choices today** — evaluation and the accuracy tier. Family exists
on a branch, granularity in the generator, and the route in the build. **Three of six are
implemented but unreachable**, which by this project's own rule is undelivered.

## Precision is a design point, not a detail

**The owner's ruling: some algorithms should be specialised for fp32, in the family sense.** So
family and granularity are chosen **per precision**, not once for the library.

- **The float lane is fitted as Chebyshev at tol 1e-7, deg ≤ 10.** At ten coefficients every term is
  felt, and rational approximation converges far faster for this family, **so the family optimum
  plausibly flips with precision.**
- **A concrete, cheap hypothesis follows from the rational lane's own defect.** That lane found a
  rational fit for the values alone is unusable *as a seed* in fp64 — region A's pieces hold 3e-14
  and not 1e-15. **At 1e-7 that objection largely evaporates**, so rational region-A seeds may be
  perfectly good in fp32 while being unusable in fp64. Decisive and measurable.
- **At f32 the fit and the format are the same size.** The half lanes already had to stop claiming
  accuracy "where the format's floor, not the lane, meets the bound". **The same accounting governs
  f32**: granularity and family are chosen against the format floor, not against an ideal target.

**So precision joins the matrix as a dimension, and the per-precision optima are measured rather
than assumed.**

## The across-orders evaluation lane — an open gap

**The packed lane vectorises over arguments, not orders.** `src/boys_simd.cpp:332` loads four
*consecutive arguments* and evaluates a *single order* (`_mm256_loadu_pd(x + i)`, one `piece`,
`Clenshaw4Split`). The library's principal entrance, `BoysAllOrders(nmax, x, out)`, computes **all
orders at one argument** — where an across-arguments lane has nothing to vectorise at all.

**And the earlier dismissal of the direct sum does not settle it.** The 1.4× figure is an
*operation-count* result: the direct sum issues about twice the multiply-adds. **Operation count
decides a throughput-bound kernel; it says nothing about a latency-bound one, and nothing about
which axis you vectorise over.** No across-orders packed lane has been written.

**So the direct sum is not ruled out — it was ruled out in the wrong shape.** The fair test is an
across-orders packed lane measured against the across-arguments split Clenshaw **on the same
workload**, and it is bounded work. It belongs in the option set rather than the reject pile.

## The combination matrix, and the allowed set

**The dimensions are: device × precision × family × evaluation × granularity × route**, with the
allowed set a **subset** rather than a product. The subsets are facts about the code, and each is
stated below — **as a statement about what a lane currently serves, which is a work item to widen,
not a verdict that the option should not exist**:

| lane | allowed |
| --- | --- |
| device (CUDA) | fp64 / fp32 × **Chebyshev only** × **split Clenshaw only** × **fused only** — the kernels use explicit `__fma_rn`, so the route axis collapses |
| packed AVX2 region A | split Clenshaw only; bypassed under Horner, which costs the accelerated path |
| half lanes (f32, f16, bf16, Half2) | their own float tables; no monomial form; **split Clenshaw only** |
| region C | no stored fit under either scheme; the entries reach it asymptotically |

**Every combination is either certified or REFUSES**, with a message naming what is not certified.
No bound is ever inherited from a neighbour.

**HARD CONSTRAINT — do not foreclose full per-combination certification.** The owner's ruling: adopt
the factorisation below now, and **discuss the possibility of measuring every combination in full
before the final cut.** So:

- the generator must be able to emit a **per-combination sweep** without a rewrite;
- the gate must be able to **grow rows per combination** without reshaping;
- the chooser's enumeration must not assume a **fixed** certified set.

**Adding a combination's own end-to-end sweep must be a data change, not a code change.** Otherwise
adopting the full policy at the cut becomes the rewrite instead of a decision. **The measured
evidence that this holds: route rows are counted apart from the lane total, so adding one costs a
row and its constants and moves neither `39 of 39` nor `53.1%`.**

## Certification

**Factorised, because our own measurements show the bound splits:**

- **A fit term**, per **(family × granularity × precision)** — expensive, once per table.
- **An evaluation term**, per **(evaluator × degree)** — cheap, reused across every table at that
  degree.
- **The combination's bound is their sum**, with a **measured correction wherever the fit sits
  marginal** — the ×1.50 case is why the sum cannot simply be added.

**The summed form is the metrological uncertainty budget, and that is now established.** A consult
identified it and the identification was **AGREED**: the normative statement is **JCGM 100:2008, the
GUM**, whose clause 5.2 says that when input quantities are **correlated** the combined variance
carries a **covariance term** and the simple sum of squares is invalid. **The measured interaction
correction is that covariance term, not an ad-hoc fudge** — and the condition that decides whether
it is needed is **dependence, not magnitude**. So the honest statement of this design is: *a bound
composed of per-axis terms, with a measured covariance term wherever the axes are dependent.*
Qualification the consult added and this document accepts: the GUM governs measurement models with
physical inputs, so the analogy is **structural, not literal**.

**AND THE INTERACTION TERM IS NOT OPTIONAL — this is the strongest case against the whole
design, and it came from the consult's attack on it.** A summed bound **without** the correction is
*worse than a smaller certified set*, because it claims a guarantee the library has not measured.
The obligation it names is not the initial certification sweep but **the ongoing duty to re-measure
the interaction whenever any axis changes — and that duty grows with the number of axes.** This plan
adopts the obligation rather than the convenience: **the interaction is measured, reported, and
re-measured on any axis change.** If the library cannot sustain that, the honest engineering answer
is the smaller permitted set, and that decision is recorded here as the fallback rather than hidden.

**No published rule was found for composing per-axis bounds into a product-of-options bound, and no
name was found for axis interaction.** Both searches returned `CANNOT DETERMINE`. Candidate concepts
were tested and each fails: catastrophic cancellation is a subtraction inside one algorithm;
condition number is a property of the problem rather than of an algorithm product; interval
dependency is repeated variables in a single expression. **So the composed-bound statement and the
axis-interaction finding appear to be unpublished under any name — which is a result, not a gap.**

## The chooser — a callable public API

Not only a CLI. **It measures in the consumer's own process, with their flags and their linkage** —
which is the only way the answer is about their program: tonight's ranking inverts between builds
precisely because of a build-time fact.

**Inputs, and the distinction that governs them:**

- **Accuracy and precision** — a *filter* narrowing the qualifying set.
- **Call shape (single, batch)** — *changes the ranking* (seed-only and whole-call differ, 1.6–2.6×
  against +61.8%), so the consumer naming it is essential.
- **Device and architecture** — **filters that REFUSE, never parameters that pretend to measure.**
  A function accepting `arm64` invites the belief that it measured arm64. It must answer *"this
  binary is CPU-only; here is what I can and cannot tell you."*
- **Threads** — the library is pure and single-threaded by deliberate design. Report per-call cost;
  optionally measure throughput under N threads as a service; **never claim a threaded ranking**,
  because that would be measuring the consumer's threading.

**Returns:** per-option cost with its **spread**, the **measured resolution**, accuracy against the
bound, the arithmetic and route that produced each figure — and **what it could not decide and
why**. Cheap by default, thorough on request: the last campaign admitted 4 passes of 45.

**Never gate on a load percentage.** A steady load scales every option alike and a ratio is what is
compared; what corrupts a comparison is load that **wanders**. Measure the wandering directly with
fixed work.

## The CI tier

**The coarse facts are deterministic, so CI needs no timing at all:**

- **Does this build contract?** A probe computes a value that differs under contraction.
- **Does `std::fma` become a call?** The import table or the object.
- **ISA level, lane widths, CPU model** — reported by the toolchain and the runner.

**Every leg of the matrix runs the probe** (`ubuntu-latest`, `ubuntu-24.04-arm`, `windows-latest`,
`windows-11-arm`, the macOS pair), and **the result is a committed generated table** — owner's
ruling. Deterministic, so committing is safe, and a diff appears when GitHub changes a runner.

**And CI must measure the combinations, not one dimension.** Today it builds the separate route on
two legs — one extra dimension. **The bar is a `matrix:` over the allowed configurations, each
building and running the gate**, so a new combination is covered by CI as part of its definition of
done rather than as a follow-up. Job count stays inside the free-tier limit of 20 concurrent jobs
shared across all repositories.

**This is the tier that resolves the effects which *invert the ranking*, and those are the large
ones.** The fine effects stay with the consumer's measurement.

**No timing in CI.** Runners are shared, ephemeral and unpinned; a CI duration is a distribution,
not a value.

## GPU

**The device lane's bounds are not measured, and the existing test cannot measure them.**
`tests/boys_cuda_test.cpp` compares **GPU against CPU** — `worst |diff| = |gpu − cpu|` against a
tolerance. **That is a cross-check between two implementations, not an accuracy bound**: two errors
can cancel, and neither number is anchored to the independent reference the CPU gate uses. **The
device contract therefore asserts bounds that no measurement carries.**

**What the device lane serves** (`src/boys_cuda.cu`, 1418 lines): `__constant__` Chebyshev tables
with `DevClenshawSplit`, built on **explicit `__fma_rn`**; four kernels — double single, double
batch, float single, float batch. It greps clean for `mma`, `wmma`, `tf32`, `__nv_bfloat16`. **So
the device admits only Chebyshev × split Clenshaw × fused**, and the route axis collapses.

**What this machine is: a Quadro T1000, compute capability 7.5** (Turing), CUDA 13.3. It runs fp64
and fp32, and it has fp16 tensor cores but **no TF32 and no bf16** — those are cc 8.0+.

**That constrains the INSTRUMENT. It does not touch the OPTION SET.** Owner's ruling, and it binds:

> *"stop eliminating options on some weak grounds, just provide them, we will measure accuracy here
> or in remote CI and we will provide tool to measure efficience for consumer and we'll be able to
> use it also for this machine both for CPU and GPU case"*

**So no mode is dropped because this laptop cannot validate it.** 3xTF32 and bf16x6 stay in the set.
Their certification is a **state of the measurement**, and a gap in it is **a work item, not a
deletion**. The way to close any gap is to measure it — here or in remote CI.

**Two instruments, and they have different owners:**

- **Accuracy — the gate, run by us, here or in remote CI.** Whichever machine can measure a
  combination measures it. The device lane's first need is exactly this: a harness running the
  device kernels against the **independent** reference over the lane's named domain, emitting
  delivered-worst and bound in the gate's format, so it becomes a gate row and stays measured
  rather than asserted.
- **Efficiency — the shipped probe, run by the consumer on their hardware — and by us on this
  machine, for CPU **and** GPU.** So **the probe gets a device path**, and our own numbers come out
  of the instrument the consumer also receives. We do not need a second opinion about a card we can
  simply measure.

**The weak grounds, named so they are not used again:** a limitation of the development machine; an
operation-count argument; a measurement taken **in a shape the option was not designed for**; and
"the difference is too small to spend". Each of those appeared in this folder's reasoning today, and
each of them is a reason to measure again, not a reason to drop an option.

**SETTLED, and it changes the gate: an idealised row must not be counted as certified.** A consult
was asked and **AGREED**: *"a claim that nothing was measured against is not a verified claim."* The
correct verdict for a row resting on a modelled accumulator is **the framework's own refuse
verdict** — it prints `uncertified — idealised accumulator model, hardware not measured`, names what
is not certified, keeps the idealisation as a comment, and **does not contribute to the certified
count**. On the general rule — *a model certifies arithmetic, a measurement certifies hardware, and
a row may not cross between them* — the consult's judgement is that **the field does not state it,
but it follows from the structure of the evidence**; we adopt it on that basis and say so.

**Owner's ruling: correct the rows before the push.** The pin invariance has already done its job —
it proved the option work is *additive* — and this is a deliberate correction rather than an
accidental disturbance. **The headline moves once, in the change that explains why.**

**And the idealisation's content is established, so what is open is narrower than it looked:**
Fasi, Higham, Mikaitis and Pranesh, `10.7717/peerj-cs.330` — resolved — characterises what
tensor-core accumulation actually does. **What may be *asserted* from a model is open, not what the
model contains.**

**And the wrong-sign finding is a DEFECT, not a domain boundary — settled by consult, and it
reversed a premise.** The library's contract is a bound per (order, argument) over the whole *named*
region; the fast device path violated it inside that region, so *"an optimisation that produces
wrong signs is not an optimisation."* **Owner's ruling: repair the seed, and derive the fast path's
valid range from the recurrence's conditioning rather than a cell-by-cell sweep.** A ULP bound on the
seed is the **wrong instrument** — it is pointwise and says nothing about the recurrence that
consumes the value; the right instrument is the **amplification factor**, and the standard reference
is **Gautschi** (`10.1137/1009002`, `10.1007/978-3-642-11027-6_3`). **So the sweep confirms a
predicted boundary rather than defining one, and a disagreement between prediction and measurement
is a finding, not a failure.**

**One qualification carried deliberately:** Gautschi's theory gives the *magnitude* bound for linear
recurrences with exact seed errors. **The sign consequence is an inference** from that bound plus the
fact that the unwanted solution eventually dominates — and it holds only when the unwanted solution
has the opposite sign at the point of domination. **We state the inference and its condition rather
than attributing the sign result to Gautschi.**

## What four further consults settled, 2026-09-24

**THE VECTORISATION AXIS — the instrument was wrong, and the right one is classical.** Consult
**AGREED** with a correction: **the roofline model is the wrong instrument**, because a pure
single-threaded in-register evaluation has no memory traffic, so a memory-versus-compute plot places
it on the compute ceiling and says nothing about which axis to pack. **The right instrument is a
critical-path latency model**: the recurrence is a serial chain of length n, the direct sum is a
tree of depth log n that issues more operations, and the choice turns on whether throughput hides
the extra count. **That is the classical parallel-prefix / Brent–Kung trade-off.** Nearest published
work on the dependency-chain side is Shou and van Engelen, `10.1145/1375527.1375564`, which
vectorises chains of recurrences across grid points rather than across the steps of one recurrence —
right in kind, not in the exact place. **No published work treats the packing axis itself as the
decision** (`CANNOT DETERMINE`), and no study measures the axis as a variable. **The across-orders
lane's own result — 1.37× over the shipped route on the principal entrance — is therefore the
measurement the field does not have, and Brent–Kung is how we explain it.**

**And the consult's attack on our framing is accepted:** the ×1.50 margin may be a property of the
**fit** rather than of the **scheme**, since fit and scheme are independent axes. **So a scheme that
fails one fit's budget may pass another's at the same cell** — the axis interaction again, arrived
at from a third direction.

**CHECKER CALIBRATION — the word is wrong and the priority is inverted.** The field's word is
**mutation testing**, not calibration: Jia and Harman `10.1109/TSE.2010.62`, Just et al.
`10.1145/2635868.2635929`, Inozemtseva and Holmes `10.1145/2568225.2568271`. **And the consult's
addition is ordered before calibration: a checker's input set is an ASSERTION, so an empty input set
must make the checker FAIL rather than pass — the fail-closed principle. It is logically prior,
because it converts an ambiguous zero into a definite failure.** Its limitation is stated as plainly:
**fail-closed does not detect silent narrowing** — a pattern that stops matching because the code
style changed — and only calibration does. **So: fail-closed first, because it is cheap and removes
the green-while-blind failure; then calibrate the catch set against known defects.** The adjacent
named concept is **vacuity** — Kupferman and Vardi, `10.1007/s100090100062` — whose shape is right
and whose mapping to a numeric comparison is an **analogy, to be stated explicitly** so a reader from
formal verification imports nothing that does not hold.

**THE DISCRIMINATING FRACTION HAS NO NAME, AND THAT IS NOW ESTABLISHED BY SEARCH.** The consult
searched extensively and **did not find it established under any name.** The nearest concepts were
tested and each fails: **statistical power** (Cohen, `10.1037/0033-2909.112.1.155`) is the
probability of detecting an effect of a given size, not the share of comparisons a bound permits to
fail; the **equivalent mutant** counts mutants, not comparisons; **assay sensitivity** is a detection
floor, a different construction. Its instruction is adopted verbatim as policy: **if we name it, we
are naming something new, and we say so explicitly rather than borrowing a term whose established
meaning is narrower.** Documentation-as-executable-artefact likewise returns `CANNOT DETERMINE` —
Ballard `10.1145/74311.74332` is documentation testing, Beaulieu-Jones and Greene `10.1038/nbt.3780`
is continuous analysis, and **the middle is empty**.

**AND THE VACUOUS CELLS ARE NOT A RESIDUAL CATEGORY — the consult's second attack, accepted.** They
are the cells that say how much of the domain the bound covers in a discriminating sense, so **they
get their own name and their own line in the output**, rather than a sentence asking the reader to
hold two numbers and choose. The consult also rejected reporting only the restricted domain, for a
reason worth keeping: **a restricted-domain figure is a true statement about a smaller domain that
does not say it is smaller — the exact failure mode this question exists about.**


- **The device path shares the coefficients** and differs only in evaluation — so the approximation
  is certified once.
- **Our GPU route is this machine** (owner's ruling). It gives **our defaults and our local bound
  measurements** — one weak device, whose numbers must never be presented as general. **A weak-double
  card is the wrong instrument for performance and the right one for bounds**: bounds depend on the
  arithmetic, not the rate.
- **The consumer measures theirs**, as with everything else. **A literature claim about what GPUs
  "reject" is not a substitute for their measurement** — that was the mistake this plan exists to
  avoid.
- **Versioned, local** — no CI route exists.

## The execution gate

**Owner's ruling, 2026-09-24: nothing runs and nothing is pushed until the prepared set is
complete.** The prepared set is:

1. **The composition** — family × evaluation reduced to one evaluation body parameterised on both
   axes, not two half-options that cannot be combined.
2. **Every axis consumer-reachable** — family and granularity as choices, not as a branch and a
   generator detail.
3. **The across-orders evaluation lane** — built and measured against the across-arguments lane on
   the same workload.
4. **Per-precision certification** — family and granularity chosen and certified per precision.
5. **The device lane measured** against the independent reference, as a gate row.
6. **The probe covers the device** — the efficiency instrument the consumer receives is the one we
   run on this machine, CPU and GPU both, so its device path exists before the push.
7. **The CI combination matrix** armed, with the job count inside the free-tier limit.
8. **The pins unmoved** — `39 of 39` and `53.1%` still printing.

**And it ships as one MAJOR version, not as a series of minor increments.** Owner's ruling,
2026-09-24: *"why MINOR, we will ship everything together and it will deserve MAJOR as a whole."* So
a lane that adds one axis does **not** take its own minor bump, and no lane's change is versioned in
isolation — **the option space is one release**, and the version reflects the whole of what a
consumer gains: choosable families, schemes, granularities, routes and precisions, each carrying its
own measured bound, plus the instrument that measures them. **The build-facts and per-lane bounds
change, which is a compatibility statement, not an increment.**

**Then one push**, to the single open pull request, with its title and description adapted to the
whole option space. **Gather many things and push once** — a push is not a way to get interim
verification of work that is not finished.

**A measurement is not prepared until it names what it measured and on what.** Every figure this
work produces carries its revision, build, route and machine.

## Standing constraints

- **Everything must run green on remote CI.** A combination is not implemented until the gate covers
  it and the matrix exercises it. **This is part of the definition of done, not a follow-up.**
- **The library stays pure** — single-threaded, no threads, a pure function of its arguments.
- **The existing certified route is not changed.** Options are *added*: the Chebyshev tables are not
  regenerated, the shipped bounds are not re-measured, and the gate keeps printing `39 of 39` and
  `53.1%` throughout.
- **Never cite an internal document, plan or decision record** in shipped code. The
  library is public and a reader must understand it with no access to anything private.

## What is deliberately not in scope

- **Threading**, per the ruling above.
- **Replacing the Chebyshev route** — it stays, certified, as one option among several.
- **Any claim of a best option**, on any axis, from any single machine.
