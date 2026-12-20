# The Boys option combination matrix

Enumerated from the source, not from any summary. Every row traces to a file and a line.

## What this is based on

`git worktree list` and `git branch -a` in `boys-integration` (13 worktrees, 40 branches). No single
branch carries every axis. Scored by how many of the feature heads a branch contains, the most
integrated is **`integrate/option-space` @ `5363e9c`** (eight heads: rational minimax `550be47`,
Horner `87466ea`, multiply-add route `753e545`, region-A piece table `de39d7f`, tensor-core harness
`1fa4d32`, option probe `fa9f26d`, build-fact probe `ec353f7`). The compose branches
(`compose/across-orders-public` @ `a477175`, `compose/combined` @ `de39d7f`) carry four heads plus the
across-orders lane, which `5363e9c` lacks.

**So the base is `integrate/option-space` @ `5363e9c`**, read from a read-only snapshot. Axes that
live only on another branch are read from that branch and named as such. The `boys-integration`
working tree was not touched and nothing was built.

| Axis source | Branch | Head |
| --- | --- | --- |
| base — everything unless stated otherwise | `integrate/option-space` | `5363e9c` |
| across-orders packed lane | `compose/across-orders-public` | `a477175` |
| CUDA device lane, `RegionBExp` | `myamlak/cuda-surface-parity` `c084407`, `cuda-device-accuracy-gate` `5435a50` | |
| tensor-core mode contract | `myamlak/boys-tc-transform` `0699cc5`, `myamlak/tc-mode-contract` `4ed5cc5` | |
| f32 fit-family experiment | `f32-family-experiment` `d91f5b9` | |
| native half lane | `myamlak/native-half-lane` `0b0f2de` | |
| run-time tier | `myamlak/runtime-accuracy-tier-v2` `2f81bb8` | |
| accuracy gate | `myamlak/accuracy-gate` `6bd191c`, and the base's own `tests/boys_accuracy_gate.cpp` | |

Line numbers below are the base snapshot's (`include/boys/boys.hpp` is 953 lines there; the same file
is 979 lines on `compose`, so a citation is only meaningful with the branch named).

**The one rule this audit applies.** A refusal is *principled* only when the combination is
impossible or incoherent. A refusal whose real reason is *work not done* is *provisional*. **A
refusal justified by our own measurement on our own machine is improper** — the correct behaviour is
to offer the option with its own measured bound and let the consumer measure. That rule is applied
without exception below, including to refusals this project currently treats as settled.

---

## 1. The axes and their members

Seven axes were named in the brief. **Nineteen are in the code.** The twelve it did not name are
marked **+**.

### A1. Device — host or CUDA

| Member | Source |
| --- | --- |
| host | every entry in `include/boys/boys.hpp` |
| CUDA device | `class BoysCuda`, `include/boys/boys_cuda.hpp:80`; option `BUILD_CUDA`, `CMakeLists.txt:36`, default **OFF**, documented "never CI" |

Ten CUDA entries: `InitializeTables` (`boys_cuda.hpp:87`), then `SingleF32/AllOrdersF32/AllNF32`
(`:104/:130/:165`), `SingleF64/AllOrdersF64/AllNF64` (`:182/:204/:227`), `SingleF16/AllOrdersF16/AllNF16`
(`:248/:265/:287`, inside `#if BoysFp16`). There is **no host fallback**: no CUDA entry dispatches to a
CPU implementation.

### A2. **+** Arithmetic engine (the "named backend")

`concept ArithmeticBackend`, `include/boys/backend.hpp:341`. Four names exist:
`scalar-fp64`, `scalar-fp32` (`backend.hpp:477-478`), `avx2-fp64` (4 lanes), `avx2-fp32` (8 lanes)
(`src/boys_backend_simd.hpp:29-30, 66-67`). Reported by `BoysBackends()` (`backend.hpp:637`).

**Correction to the brief.** There is no "double-single" *arithmetic* in this library. `kDoubleSingle`
is a `BoysRole` — the double lane's **single-order entry shape** (`include/boys/boys_effective_degrees.hpp:53-60`),
and "double, single" / "float, batch" in the contract table are lane × shape rows, not precisions.
The library carries no two-float compensated (double-single / float-float) lane. The split-precision
arithmetic it does carry is the tensor-core transform's operand formats (§A14), not a host lane.

### A3. Precision and storage format

| Member | Source |
| --- | --- |
| binary64 | `BoysSingle`/`BoysAllOrders`/`BoysAllN`/`BoysFixedN`, `boys.hpp:565/582/707/619` |
| binary32 | `BoysSingleF32`/`BoysAllOrdersF32`, `boys.hpp:750/761` |
| binary16 (I/O around the f32 engine) | `BoysSingleF16`/`BoysAllOrdersF16`, `boys.hpp:800/812` |
| bfloat16 (I/O around the f32 engine) | `BoysSingleBf16`/`BoysAllOrdersBf16`, `boys.hpp:825/836` |
| packed half2 (native binary16 arithmetic) | `BoysAllOrdersHalf2`, `boys.hpp:891`; `BoysAllNF16Native`, `boys.hpp:907` |
| transform operand formats | `ProductMode`, `boys_transform.hpp:184-195` |

`include/boys/f16.hpp` (427 lines) and `include/boys/half2.hpp` (258 lines) define the formats;
`src/boys_half_native.cpp` implements the native lane. All half entries are gated by the `BoysFp16`
macro (`CMakeLists.txt:139`, value macro, `#if BoysFp16` not `#ifdef`). **The CUDA lane carries
fp64, fp32 and fp16 only — no bf16 and no tf32 anywhere on the device path.**

**+** The half *types themselves* are a build-dependent axis: `F16`/`Bf16` are `std::float16_t` /
`std::bfloat16_t` where `<stdfloat>` exists and `__cpp_lib_stdfloat` is defined, and the library's
own self-contained classes otherwise (`f16.hpp:25-32, 45-230, 236-349, 350`). The reason is stated:
the MSVC STL ships `<stdfloat>` but declares no extended types (`f16.hpp:6-14`), and below C++23 the
header does not exist at all (`:19-24`). So the same call has two different I/O representations
depending on the toolchain, chosen by the preprocessor and reported nowhere.

**+** The half accumulator is single precision for the I/O lanes — "fp16 I/O around the certified
fp32 engine" (`boys.hpp:783-786`), accumulating into `float scratch[kMaxBoysOrder+1]`
(`boys_impl.hpp:1826, 1851`) — and **binary64 per operation, correctly rounded once to binary16**, for
the native `Half2` lane (`half2.hpp:14-22, 95-109`). The native lane widens per operation and not for
the sequence: "A lane that widens to single, evaluates, and rounds back once at the end is the I/O
lane of f16.hpp, not this one" (`half2.hpp:8-12`).

### A4. Entry shape

| Shape | Host entry | CUDA entry |
| --- | --- | --- |
| one order at one argument | `BoysSingle` `boys.hpp:567` | `SingleF64/F32/F16` |
| all orders at one argument | `BoysAllOrders` `boys.hpp:584` | `AllOrdersF64/F32/F16` |
| all orders at every argument | `BoysAllN` `boys.hpp:709`, sorted `:736` | `AllNF64/F32/F16` |
| one order at every argument | `BoysFixedN` `boys.hpp:619` | — |
| region-A matrix-product transform | `BoysRegionAProduct` `boys_transform.hpp:241` | — |

### A5. **+** Argument-order declaration

`struct BoysSortedArgs`, `boys.hpp:635`; the sorted overload `boys.hpp:736`. A caller that states
non-decreasing order skips the sort.

### A6. **+** Workspace ownership

`BoysAllNWorkspaceSize(count)`, `boys.hpp:644`; the `std::size_t* workspace` parameter,
`boys.hpp:713`. Caller-supplied or internally allocated.

### A7. Fit route

`enum class FitRoute : int { kChebyshev = 0, kRationalMinimax }`, `backend.hpp:99-105`;
default `kDefaultFitRoute = kChebyshev`, `backend.hpp:108`.

### A8. Evaluation scheme

`enum class EvalScheme : std::uint8_t { kSplitClenshaw = 0, kHorner = 1 }`, `backend.hpp:135-142`;
default `kDefaultEvalScheme = kSplitClenshaw`, `backend.hpp:149`.

**+** The across-orders lane carries a **wider** scheme enum of its own: `OrdersScheme`
`{ kSplitClenshaw, kDirectSum, kHorner }` (`compose/src/boys_orders_simd.hpp:32-43`). `kDirectSum`
has no public counterpart.

### A9. **+** Single-precision engine budget

`enum class BoysBudget : std::uint8_t { kFloat = 0, kFp16 = 1 }`, `backend.hpp:159-165`. Read only by
the f32 engine (`boys_impl.hpp:1000`, `:1117`).

### A10. **+** The policy carrier

`EvalPolicy<FitRoute, EvalScheme, BoysBudget>`, `backend.hpp:271-288`; constraint `EvalPolicyLike`,
`backend.hpp:298-304`. The one parameter the entries take instead of one per axis.

### A11. Accuracy multiplier and tier

| Member | Source |
| --- | --- |
| compile-time `kAccuracyMultiplier >= 1.0`, default `1.0` | `include/boys/accuracy.hpp:22`; on every template entry |
| run-time `AccuracyTier`, 7 rungs m = 1, 64, 256, 1024, 4096, 16384, 65536 | `boys.hpp:178-193`, `:225-245` |
| CUDA multiplier set {1, 2, 10, 100, 1e4, 1e8} | `boys_cuda.hpp:52-62`; instantiated `src/boys_cuda.cpp:430-515` |

The device ladder is **not** the CPU ladder — "a finer set than the CPU's at the low end, coarser at
the top" (`boys_cuda.hpp:52-62`).

### A12. Arithmetic (multiply-add) route

`enum class MulAddRoute : std::uint8_t { kFused, kSeparate }`, `backend.hpp:314-323`. It is a **build**
axis: `BOYS_MULADD_SEPARATE` (`CMakeLists.txt:163`) selects `detail::kSelectedRoute`
(`backend.hpp:420-424`), and `detail::RouteInForce<T>()` (`backend.hpp:443-450`) reports the fused
route when the build contracts the bare form even though the separate one was asked for.

### A13. Region and band

`AccuracyRegion { kA, kB, kC }`, `boys.hpp:199-203`. `EvalLane { kRegionA, kRegionB, kExtendedBand }`,
`boys.hpp:255-259`. Transform bands `RegionABand { kA1, kA2 }`, `boys_transform.hpp:159-162`, with
`kRegionA1Edge = 5.94992407605424223` (`:167`) and `kRegionAEnd = 11.899848152108484` (`:173`).

### A14. Transform arithmetic mode (**+** the tensor-core member)

`enum class ProductMode : int { kFp64 = 0, kTf32x3, kBf16x6 }`, `boys_transform.hpp:184-195`. Three
members; the doc comment states the single-pass narrow modes are absent by decision: "their error is
ten to twelve orders past every budget this library states for the lanes they would serve, and a mode
nobody can use is not a mode" (`boys_transform.hpp:175-183`). The Python instrument
`tools_tc/modes.py:60-95` simulates ten modes — `fp16`, `bf16`, `bf16x3`, single-pass `tf32`, `bf16`,
`fp16acc16` and generated part-splits — that the C++ enum does not carry.

### A15. Region-A granularity

Not an entry parameter anywhere. It is a property of the generated fit tables:

| Cover | Source |
| --- | --- |
| shipped double: 2 pieces per order, degree 20/18 | `boys_coefficients.hpp:955-986`, `kPieceStart` `:987` |
| shipped f32: **order-dependent** piece count (2 to 4 per order), degree 10 at the top orders | `boys_coefficients.hpp:1920-1955`, `kPieceStart` `:1956` |
| transform: 2 shared bands, one degree per band per order | `SharedBandTable()`, `boys_transform.hpp:374-402` |
| generator knobs | `tools/gen_boys_coefficients.py:371` (`degs` overrides the degree ladder); the f32 count ladder `F32_COUNT_MIN/MAX`, `F32_K_MAX` (`tools/experiment_f32_fit_family.py:56-62`) |
| transform band width, selectable | `BandDegreeAtMultiplier<kIndex>(m)`, `boys_transform.hpp:422-447` |

**The granularity trade is measured, and the measurement is not in the repository.** A scratch tree at
`_boys_granularity` (source revision `04af2b9`, taken with `git archive`, repository unmodified;
`REVISION.txt`) generated interval-width tables `w` = 1/7, 1/4, 1/2, 1, 2, 4, 8, 17.089 and recorded
per table the interval counts, the maximum degrees and the byte sizes (`out/tables.json`), then swept
Chebyshev against rational at each (`out/sweep_cheb.json`, `out/sweep_rat.json`). The trade it records
is monotone and large: the finest cover (w = 1/7) needs `row_maxdeg` 6 and 248,424 bytes, the
coarsest (w = 17.089) needs `row_maxdeg` 24 and 10,096 bytes — a factor of twenty-four in table size
against eighteen degrees of fit. Nothing of this is in the library: no entry takes a width, and the
shipped tables are one point on that curve.

### A16. **+** CUDA region-B exponential

`enum class RegionBExp : int { kAccurate = 0, kFast }` — exists **only** on
`cuda-device-accuracy-gate`, `boys_cuda.hpp:94-101`. A second template parameter on `SingleF32` and on
nothing else.

### A17. **+** Device stream

`void* stream`, an argument of every CUDA entry; `nullptr` is the default stream.

### A18. **+** Build options

`BOYS_BUILD_TESTS`, `BUILD_BENCHMARKS`, `BUILD_CUDA`, `BOYS_WERROR`, `BOYS_MULADD_SEPARATE`,
`BOYS_EXPECT_AVX2` (`CMakeLists.txt:30, 33, 36, 46, 163, 424`).

### A19. **+** Half-lane gate

`BoysFp16` (`CMakeLists.txt:139` on `boys`, `:506` on `boys-cuda`).

---

## 2. The accepted set

Accepted means: the combination compiles, is reachable from a public entry, and the option is
actually read.

### 2.1 Host double, policy-carrying entries

`BoysSingle`, `BoysAllOrders`, `BoysAllN`, `BoysAllN(sorted)`, `BoysFixedN` — five entries taking
`EvalPolicyLike`. Per entry:

| Route | Scheme | Multiplier | Honoured by | State |
| --- | --- | --- | --- | --- |
| Chebyshev | split Clenshaw | m = 1..65536 (7 rungs) | all five | accepted |
| Chebyshev | Horner | m = 1..65536 | all five | accepted |
| Rational | split Clenshaw | m = 1 | `BoysSingle`, `BoysAllOrders` | accepted |
| Rational | Horner | m = 1 | `BoysSingle`, `BoysAllOrders` | accepted |
| Rational | either | m > 1 | none | refused (§3) |

The route is read through `Policy::Fit` in `AllOrdersBody` (`boys_impl.hpp:481-586`, `Fit::RegionBSeed`
`:562`) and `SingleOrder` (`boys_impl.hpp:586-635`, `Fit::RegionBSeed` `:616`, `Fit::BandSource` `:610`).
Measured figures the library itself reports (`src/boys.cpp:165-209`, constants
`boys_coefficients.hpp:1436-1460`):

| Route | Region | Stored | Delivered | Bar |
| --- | --- | --- | --- | --- |
| Chebyshev | A | 1320 | 1.736e-16 | 3e-14 |
| Rational | A | 891 | 2.459e-14 | 3e-14 |
| Chebyshev | B | 19 | 9.920e-15 | 5e-14 |
| Rational | B | 12 | 4.458e-14 | 5e-14 |

**This is the precedent that decides the f32 question.** The double lane already ships a rational
route that is *worse in delivered error* than the Chebyshev route at the same bar, and 32% cheaper in
stored coefficients, and reports both figures so the consumer chooses. The library's own design says
a measured trade is offered, not refused.

### 2.2 Run-time selectors

| Entry | Axis | Accepted members | Source |
| --- | --- | --- | --- |
| `BoysAllOrdersWithRoute(route, …)` | route | 2 | `boys.hpp:468`, `src/boys.cpp:214-216` |
| `BoysAllOrdersWithRoute(route, scheme, …)` | route × scheme | 4 | `boys.hpp:494`, `src/boys.cpp:218-258` |
| `BoysAllOrdersAtTier(tier, …)` | tier | 7 | `boys.hpp:525`, `src/boys.cpp:138-140` |
| `BoysAllOrdersAtTier(tier, scheme, …)` | tier × scheme | 14 | `boys.hpp:542`, `src/boys.cpp:142-151` |
| `QueryTier(tier, region, tol)` / `(tier, x, tol)` | tier | 7 each | `boys.hpp:363/382` |
| `BoysFitRoutes()`, `BoysEvalSchemes()`, `BoysEvalSchemeFits()`, `BoysEvalSchemeDelivered()`, `BoysBackends()`, `BoysAvx2Available()` | report | — | `boys.hpp:438/316/323/338`, `backend.hpp:637`, `boys.hpp:778` |

**+** The run-time route entries are fixed at m = 1 by design — "The multiplier is the reference one:
this entry selects a fit, not a rung" (`boys.hpp:454`). So (route × tier) is not expressible at run
time: `BoysAllOrdersAtTier` has no route parameter, `BoysAllOrdersWithRoute` has no tier parameter.

### 2.3 Single-precision and half lanes

| Entry | Multiplier | Route/scheme/budget |
| --- | --- | --- |
| `BoysSingleF32`, `BoysAllOrdersF32` | 7 rungs | **no parameter — hard-coded `EvalPolicy<>`** (`boys_impl.hpp:1798, 1802`) |
| `BoysSingleF16`, `BoysAllOrdersF16`, `BoysSingleBf16`, `BoysAllOrdersBf16` | 7 rungs | **no parameter — hard-coded** `EvalPolicy<kDefaultFitRoute, kDefaultEvalScheme, BoysBudget::kFp16>` (`boys_impl.hpp:1813-1860`) |
| `BoysAllOrdersHalf2`, `BoysAllNF16Native` | none | none — region C only, no truncatable resource (`boys.hpp:86-88`) |

### 2.4 Transform lane

`BoysRegionAProduct<kMode, kAccuracyMultiplier>`, `boys_transform.hpp:241-246`. Accepted: 3 modes ×
any m ≥ 1 (7 named rungs) × 2 bands (run-time `band` argument, `:668-674`). The library instantiates
m = 1 (`src/boys_transform.cpp:16-21`); other multipliers instantiate at the call site
(`boys_transform.hpp:261-263`).

Bounds the header states (`boys_transform.hpp:68-72`):

| Mode | Bound | Delivered, worst over region A |
| --- | --- | --- |
| `kFp64` | m·1e-15 | 1.110e-16 |
| `kTf32x3` | m·1e-15 + 2.5e-7 | 1.916e-07 |
| `kBf16x6` | m·1e-15 + 2.5e-7 | 1.946e-07 |

### 2.5 CUDA lane

9 value entries × 6 multipliers = **54** instantiations on the base
(`src/boys_cuda.cpp:430-515`); + 6 more `SingleF32<m, RegionBExp::kFast>` on
`cuda-device-accuracy-gate` (`src/boys_cuda.cpp:453, 469, 486, 503, 519, 535`) = **60**. Device
bounds (`boys_cuda.hpp`): f32 `m·1.5e-7` (`:95-96`), f64 `≤ 5.5e-14` (`:170`), f16 `m·1e-7 + ½ULP`
(`:240`); on the bounds branch, `kAccurate` `m·1.5e-7` and `kFast` `m·1.5e-7 + 8e-8`.

### 2.6 Accuracy gate

`tests/boys_accuracy_gate.cpp`: a standalone verdict book, one verdict per claim, `Verified` /
`MetOverDomain` / `Exceeded` / `Vacuous` / `EvidenceAbsent`; only the first two count as met; any
unmet claim exits 1. It holds the multiplier, tier, transform and native-half claim rows and a per-
(scheme, stored fit) row.

---

## 3. The refused set

"Mechanism" is what actually happens when a consumer names the combination.

| # | Combination | Mechanism | Reason in the code's own terms | Class | What it would take |
| --- | --- | --- | --- | --- | --- |
| R1 | any entry × m < 1.0 | `static_assert` ×7 + transform | `"kAccuracyMultiplier must be >= 1.0 (1.0 = full static accuracy)"` (`boys_impl.hpp:664, 718, 819, 951, 1044, 1648, 1725`; `boys_transform.hpp:461`) | **principled** | — m < 1 would promise less than full accuracy while delivering the shipped fits |
| R2 | route value outside the `FitRoute` enumeration, compile time | `static_assert` in `detail::RouteFit` | `"a fit route outside the FitRoute enumeration is not a route the library carries"` (`backend.hpp:225-227`) | **principled** | — a value that is not an enumerator is not an option |
| R3 | any double policy entry × `kRationalMinimax` × m > 1 | `static_assert` (`RequireShippedRoute` `boys_impl.hpp:656` at `:674`; inline `:729`; `:1390`, `:1459`) | `"a relaxed rung truncates the shipped fits to their certified effective degrees, and the rational minimax fits carry no such degree table: the multiplier selects a rung of the shipped route only"` | **provisional** | derive an effective-degree table for the rational family — the truncation is `Δ(d')·A ≤ (m−1)·B_region` (`boys.hpp:122-124`), which needs a dropped-coefficient tail for a num/den pair rather than a Chebyshev tail. The mechanism already names *why* the table is missing, which is closer to honest than most; it still reads as a design decision and not as a work item |
| R4 | `BoysSingleF32` / `BoysAllOrdersF32` × `kRationalMinimax` | `static_assert` (`boys_impl.hpp:953-956`, `:1046-1049`) | `"the single-precision lanes evaluate the shipped Chebyshev fits by the split Clenshaw recurrence: the monomial and rational coefficient sets are the double lane's"` | **provisional, and — on the owner's corrected position — improper as a permanent refusal** | see §6.1. Also note: this assertion is **not reachable from the public surface**, because `BoysSingleF32`/`BoysAllOrdersF32` hard-code `EvalPolicy<>` (`boys_impl.hpp:1798, 1802`). It fires only for a caller who names a policy on the internal engine (`boys::detail::BoysSingleF32Impl`). So the f32 lane's route refusal is currently *dead defence*, not a consumer-facing refusal |
| R5 | `BoysSingleF32` / `BoysAllOrdersF32` × `kHorner` | same `static_assert` as R4 | same message | **provisional** | an f32 monomial table. `detail::f32` carries `kCoeffs`, `kPieces`, `kBcoeffs`, `kBDeg` and nothing else — no `kMono*`, no `kRat*`; every monomial table is `double` (`boys_coefficients.hpp:464, 1341, 1380`) |
| R6 | any half I/O lane (`F16`, `Bf16`) × any route or scheme | **nothing at all** — the entries take no policy parameter | — | **principled as to the parameter's absence, provisional as to the capability** | the same work as R4/R5: the half lanes round once around the f32 engine, so honouring Horner needs the f32 monomial table. There is nothing to refuse today because there is nothing to name |
| R7 | device × `kSeparate` | **nothing at all** — no CUDA entry takes a `MulAddRoute` | — | **principled** | none. The device kernels call `__fmaf_rn` explicitly (16 sites, `src/boys_cuda.cu:126-163` and the seed/reduction code), so a separate-rounding selection could not be honoured without a second kernel |
| R8 | device × `kRationalMinimax`, and device × `kHorner` | **nothing at all** — no CUDA entry takes a policy | `"the device kernels carry the Chebyshev tables only"` (`docs/lane-contract.md`, the scheme section) | **provisional** | upload the rational/monomial tables as additional `__constant__` symbols and add the kernel variants. The `.cu` already uploads per-multiplier degree tables (`boys_cuda.cu:1325, 1331`), so the machinery for a second table set exists |
| R9 | device × CPU tier ladder | **nothing at all** — the device has no tier parameter | `"a call is fixed at the m its instantiation was built with (1, 2, 10, 100, 1e4, 1e8 …), the entry cannot be handed a tier at run time, and nothing here reports what an m delivers"` (`boys_cuda.hpp:50-62`) | **provisional** | a run-time tier on the device is implementable — upload seven table sets and index by a kernel argument. The message presents the narrowing as deliberate; the honest version says it is work not done. Meanwhile the doc does tell the caller how to map (name the largest instantiated m whose bound does not exceed the tier's own) |
| R10 | `BoysAllOrdersAtTier` × any route | not reachable | the entry has no route parameter (`src/boys.cpp:138-151`) | **provisional** — this is the one place the "tier is reference-route-only" coupling is not even nameable | a fourth `EvalPolicy` instantiation set in `AllOrdersAtTier` plus a route parameter |
| R11 | single-pass narrow transform modes (`tf32`, `bf16`, `fp16` in fp32 accumulate) | **nothing at all** — the enumerators do not exist | `"their error is ten to twelve orders past every budget this library states for the lanes they would serve, and a mode nobody can use is not a mode"` (`boys_transform.hpp:175-183`) | **improper — refused on our own measurement** | see §6.2 |
| R12 | `kDirectSum` on any public entry | not reachable — `OrdersScheme` is `boys::detail` | — | **provisional** | widen the public `EvalScheme` or expose the across-orders lane (see S5) |
| R13 | CUDA multiplier outside {1, 2, 10, 100, 1e4, 1e8} | **nothing at all** — the template is unconstrained; the declaration compiles and the symbol does not exist | `"the call sites in other TUs link only the instantiations spelled out here"` (`src/boys_cuda.cpp:425-428`) | **principled as a mechanism, badly reported** | none needed; the failure is a link error with no diagnostic naming the instantiated set. A `static_assert` or a constrained template parameter would name the six |
| R14 | *(not consumer-facing)* a build whose rational table does not cover every piece, or whose route boundary has drifted from the tier table | `static_assert` | `"the rational region-A route must cover every piece"` (`boys_coefficients.hpp:1308-1311`); `"the rational region-A route takes over at the lowest per-order end of region A"` (`:1405-1407`, tying `kRatARouteLo` to `kTierThresholds[0]`) | **principled** | — these are generator invariants, and they are what lets §2.1 claim the two routes are comparable over region A |

**Not refused anywhere, and worth stating because the brief expected a refusal:**

- **Scheme × multiplier.** `kHorner` is accepted at *every* multiplier on the double lanes. Only
  `Policy::kRoute` is asserted in the relaxed branches; the relaxed bodies forward
  `ChebyshevValueWithDegrees<Policy::kScheme>` (`boys_impl.hpp:687, 750, 903, 1393`) and
  `RegionBSeedWithDegrees<Policy::kScheme>` (`:691, 780, 911, 1462`). There is no assertion that a
  non-default scheme only exists at m = 1.
- **Route × scheme.** Every pair of the two enumerations is carried (`backend.hpp:204-210`):
  "every pair of the two enumerations is carried, and the only value rejected here is one outside the
  route enumeration."
- **Out-of-enum values at run time.** A tier, route or scheme outside its enumeration evaluates at
  the reference one. Documented and deliberate — "a value that arrives at run time is not a caller's
  compile-time claim that the option exists" (`backend.hpp:220-222`) — and the fallback direction is
  never coarser than a named option. **Principled.**

---

## 4. The silently degraded set

This is the important table. Every row neither works fully nor refuses.

### S1. `BoysFixedN` × `kRationalMinimax` — **documented refusal that does not exist**

`boys.hpp:608-611` promises: *"The fixed-order entry evaluates the shipped Chebyshev fits: the
rational route is carried on the all-orders entries, not on this one, so **a policy naming it is
rejected there** rather than answered with the other route's values."*

`BoysFixedNImpl` (`boys_impl.hpp:816-936`) reads `Policy::kScheme` at `:843, 855, 859, 903, 911` and
**never reads `Policy::kRoute`.** It calls `ChebyshevValue<Policy::kScheme>` (`:855`),
`RegionBExtendedSeed<Policy::kScheme>` (`:843`), `RegionBSeed<Policy::kScheme>` (`:859`) — all the
**shipped** family. `BoysFixedN<1.0, EvalPolicy<kRationalMinimax>>` compiles and returns Chebyshev
values, silently, at every multiplier (the relaxed branch `:883-936` also has no route check).

**This is an oversight.** The contract promises a refusal; the code delivers a wrong-route value. It
is the only row in this table where the documentation is *more* careful than the code.

### S2. `BoysAllN` (and the sorted overload) × `kRationalMinimax` at m = 1 — silent

`BoysAllNBodyRegionADown` at m = 1 calls `ChebyshevValue<Policy::kScheme>` (`boys_impl.hpp:1379`);
`BoysAllNBodyRegionB` at m = 1 calls `RegionBSeed<Policy::kScheme>` (`:1445`). Both are the shipped
family; neither reads `Policy::Fit`. The m > 1 branches **do** call `RequireShippedRoute<Policy>()`
(`:1390`, `:1459`), so the refusal exists at m > 1 and vanishes at m = 1 — the one multiplier where
the rational route is otherwise available.

**Oversight.** Correct behaviour: refuse, as `BoysFixedN`'s documentation already promises for its own
case, or honour the route the way `AllOrdersBody` does.

### S3. The packed AVX2 region-A lane under Horner — silent, and the brief's suspicion is confirmed

`BoysAllNRun`, `boys_impl.hpp:1575-1589`:

```cpp
// The packed region-A lane holds the shipped route's Chebyshev
// coefficients and its split Clenshaw recurrence, so another route or
// another scheme takes the scalar body here rather than the lane's values.
if constexpr (kAccuracyMultiplier == 1.0 && Policy::kRoute == kDefaultFitRoute &&
              Policy::kScheme == EvalScheme::kSplitClenshaw)
{
    if (vectorTier && nmax <= kBoysAllNLaneMaxOrder && ...) { BoysAllNRunGrouped(...); return; }
}
```

No `static_assert`, no run-time message, no report field. A caller who names `kHorner` and expects the
packed lane gets the scalar body.

**It is disclosed in prose and nowhere else:** `docs/lane-contract.md`, the scheme section — "the
packed region-A lane's kernel is bypassed under Horner, **which costs the accelerated path and not the
value**." The value is preserved (the scheme is honoured by the scalar body), so this is an
accuracy-neutral, performance-only degradation — but the consumer learns about it only by reading the
documentation, never from the build or the call.

**Classification: oversight of reporting, not of behaviour.** The correct behaviour is a report field
(the probe already reports cost per option) or a doc-anchored diagnostic; the value is correct and the
refusal would be wrong.

### S4. `BoysBudget` on any non-f32 lane — inert

`Policy::kBudget` is read at exactly two sites: `boys_impl.hpp:1000` and `:1117`, the two f32 engine
bodies. Naming `BoysBudget::kFp16` on `BoysSingle`, `BoysAllOrders`, `BoysAllN`, `BoysFixedN`, the
transform lane, any CUDA entry or — because they take no policy — any half entry changes nothing and
says nothing.

### S5. `BoysBudget::kFp16` is unreachable for the lanes that could use it

The f32 public entries hard-code `EvalPolicy<>` — `BoysSingleF32` (`boys_impl.hpp:1798`) and
`BoysAllOrdersF32` (`:1802`). The `kFp16` budget therefore reaches only the f16/bf16 I/O lanes, which
hard-code it themselves (`:1813-1860`). **A consumer of the f32 lane cannot select the tighter budget
the engine implements.** The header for `BoysSingleF32` documents only `\tparam kAccuracyMultiplier`
(`boys.hpp:739-748`) — the axis is undocumented as well as unreachable.

This is the project's own "implemented but unreachable is undelivered" case, on the axis the f32
lane's own engine was generalised to serve.

### S6. The across-orders packed lane is consumer-unreachable

`compose/src/boys_orders_simd.hpp:61, 78` declares `BoysAllOrdersSimd` and
`BoysAllOrdersSimdComposed` in `namespace boys::detail`. Their only callers are
`tests/boys_across_orders_test.cpp` and `benchmarks/boys_across_orders_benchmark.cpp`. **The public
`BoysAllOrders` never dispatches to them.** So the lane — its three schemes, its two coefficient
fetches and the whole across-orders axis — is an internal experiment, not an offer. Its
`kDirectSum` scheme has no public counterpart (A8).

Also inside it: `static bool Eligible(...)` returns
`!(x >= kX0) && BoysAvx2Available() && UniformPieces()` (`compose/src/boys_orders_simd.cpp:341`), so
outside region A, without AVX2, or with non-uniform pieces the lane silently runs the certified
scalar lanes one order at a time — documented (`boys_orders_simd.hpp:58-60`), and accuracy-neutral.

### S7. Transform: an out-of-range band value silently becomes `kA1`

`boys_transform.hpp:668-674` is `if (band == RegionABand::kA2) {...} else {...}` — every other value,
including a cast-in integer, evaluates band A1. The only membership enforcement is
`assert(xi >= kBand.a && xi < kBand.b)` at `:525`, which is gone under `NDEBUG`. Compared with the
route/scheme/tier enumerations, which all fall back to a *named default* deliberately, this fallback
is not stated anywhere. **Oversight** of the same class as the out-of-enum handling it does not match.

### S8. Transform: the relaxed width is scanned against one role's budget for every mode

`boys_transform.hpp:436-437` uses `(m - 1.0) * RegionABudget(BoysRole::kDoubleSingle)` regardless of
`kMode`. The split modes' own floor (`+ 2.5e-7`, `:170`) does not enter the width scan, yet the header
declares the multiplier "inert for the two split modes across the documented range and live for
`kFp64`" (`:227-230`). The *effect* is claimed benign; the mechanism is a silent cross-mode use of a
constant, and nothing verifies the claim for a caller who names an m outside the documented range
where the width scan starts to move.

### S9. Half lanes past their argument ceiling — disclosed, not silent

The 16-bit lanes stop claiming accuracy past the arguments where the returned value stops being a
normal half; `BoysAllOrdersHalf2`/`BoysAllNF16Native` return a subnormal and then exactly zero by
design, past orders 9+ having no argument at all. Every one of these ceilings is stated in the entry
doc (`boys.hpp:838-890`) with a principled reason (`2^15` is the largest power of two binary16 holds).
**Principled and disclosed** — listed here only to record that it is a domain limit and not a refusal.

### S10. `BoysAllN` allocation failure — documented, bounded

`boys.hpp:687-691`: if the internal workspace allocation fails the entry falls back to the
per-argument path, "at the same bound and without the grouped-path speed-up". Documented,
accuracy-neutral, no message at run time.

### S11. F16C absent — every half SIMD region entry falls back per entry, with no message

`F16cAvailable()` (`src/boys_simd.cpp:754-759`) is a run-time CPUID query with a comment that it is
"defensive and routes to the certified scalar lane if it ever fires". When it fires, each of the six
half region entries (`boys_simd.cpp:762, 780, 805, 823, 841, 866`) returns early into
`BoysSingleF16` / `BoysAllOrdersF16` / the bf16 equivalent — accuracy-neutral, and the caller is told
nothing. Note the bf16 entries consult the **F16C** bit even though their I/O is the RNE bit trick
(`boys_simd.cpp:526-527`), so an FP16-capable-but-different machine would take the scalar path for no
reason. **Oversight of reporting**; the values are the certified lane's, so no refusal is wanted.

### S12. AVX2 absent on x86 — the vector tier goes quiet, and the packed backends leave the report

`BoysAvx2Available()` is a run-time CPUID test (`boys_simd.cpp:121-129, 152-155`). On a non-x86 target
the region entries are *redefined* against the certified scalar lanes with the doc's own reasoning
("the region entry points below are then defined against the certified scalar lanes rather than being
unavailable", `boys.hpp:770-777`); on an x86 machine without AVX2+FMA the vector entries exist but
each begins `assert(BoysAvx2Available())` (`boys_simd.cpp:764, 782, 807, 825, 843`). The packed
backends then simply do not appear in `BoysBackends()` — `(void)out;` at `boys_simd.cpp:1094` — which
is documented as intended (`src/boys_backend_registry.hpp:24`).

The macro `BOYS_SIMD_X86` is mandatory rather than optional: `#error "BOYS_SIMD_X86 is unset and this
is not x86_64: define it (1 on x86_64, 0 elsewhere)"` (`src/boys_simd.cpp:60-63`), with a stated
reason — "the failure this guard exists to prevent is a vector tier that goes silently dead"
(`:35-42`). **Principled and well-handled**; recorded here because the consumer's experience of it is
a build failure with no mention of which entry points are affected.

### S13. The native half lane has no ISA backend — disclosed as a decision, and it is a work item

`half2.hpp:24-30` states plainly that on a target with packed binary16 the operations *are* the packed
instructions, that this tree carries no ISA-specific backend, and why: "a branch no leg of its test
matrix can execute would be a claim with no artifact behind it — so the portable body above is what
runs". There is no `#if defined(__AVX512FP16__)`, no CPUID check and no such flag in `CMakeLists.txt`.
So a CPU with AVX512-FP16 runs the binary64-widening portable body. **Correctly disclosed, and still a
work item**: the packed instruction path is the entire reason `Half2` exists as a packed type rather
than a pair of `F16`.

### S14. The across-orders lane discards the scheme on a non-x86 target

`compose/src/boys_orders_simd.cpp:420` is `static_cast<void>(scheme);` in the non-x86 definition of
`BoysAllOrdersSimd`, and `BoysAllOrdersSimdComposed` forwards to it (`:428-431`) — so both the
`OrdersScheme` choice and the gathered/composed fetch distinction vanish there. And `ScalarOrders`
(`:344-349`) never reads `scheme`, so for `x >= kX0`, without AVX2, or when `UniformPieces()` fails,
the requested scheme is dropped and the certified scalar values are returned. The fallback is
documented (`boys_orders_simd.hpp:58-60`); the dropping of the requested scheme is not called out.
**Oversight of reporting** — and moot for a consumer today, since the lane is unreachable (S6).

### S15. An out-of-range `RegionABand` silently becomes `kA1`

Already stated as S7; kept separate there because S7 is the fallback and this is its consequence for
the contract: `boys_transform.hpp:203-205` says the entry "does not sort, group, classify or fall
back", and `:155-157` says membership is asserted — so the code *claims* no fallback and *has* one.

---

## 5. The count

Definitions, so the number can be checked: a **cell** is one (entry, axis-member-set) configuration
that a consumer can name and that the code actually reads. Spellings that change nothing (S4) are not
counted; degraded cells (S1, S2) are counted once each and flagged.

| Family | Cells | Firm? |
| --- | --- | --- |
| Double policy entries, route × scheme × 7 rungs (5 entries × 16) | 80 | firm — 74 honoured, 6 degraded (S1 ×2, S2 ×4 for the two AllN overloads) |
| Run-time route entries (`WithRoute` ×2 overloads) | 6 | firm |
| Run-time tier entries (`AtTier` ×2 overloads) | 21 | firm |
| `QueryTier` ×2, report functions | 8 (2 queries + 6 reports) | firm |
| f32 lanes × 7 rungs (2 entries) | 14 | firm |
| Half I/O lanes × 7 rungs (4 entries) | 28 | firm |
| Native half lane (2 entries, no multiplier) | 2 | firm |
| Transform: 3 modes × 7 rungs × 2 bands | 42 | firm |
| CUDA: 9 entries × 6 multipliers | 54 | firm on the base |
| CUDA `SingleF32` × `RegionBExp` | +6 | **in flight** — exists only on `cuda-device-accuracy-gate` |
| **Total, base tree only** | **255** (80 + 6 + 21 + 8 + 14 + 28 + 2 + 42 + 54) | |

Counting the bands and `QueryTier`/report functions as one cell each rather than per-argument, the
base tree offers **≈255 consumer-reachable configuration cells**, of which **6 are degraded** (S1, S2)
and **10 are inert** (S4: two budget spellings × five double policy entries).

The remaining degraded rows (S3, S5–S15) are **lane-level or build-level, not cell-level** and are not
in the 255: they describe what happens to a cell under a condition (the shell's AVX2 or F16C is
absent, the argument leaves region A, the tabulated piece shapes differ, the band value is out of
range) rather than a cell a consumer selects. Counting them as cells would double-count.

**What depends on work in flight:**

| In flight | Effect on the count |
| --- | --- |
| f32 × rational, and f32 × Horner (R4, R5, R6) | +2 to +14 (two f32 entries × 1–2 members), plus 4 half entries sharing the same tables |
| device × route (R8) | +6 to +12 |
| device × run-time tier (R9) | +7 on each of 9 device entries |
| run-time route × tier (R10) | +14 |
| across-orders lane exposed (S6, R12) | +2 entries × 3 schemes × 2 fetches |
| single-pass transform modes (R11) | +3 modes × 7 rungs × 2 bands |
| `BoysBudget` reachable on f32 (S5) | doubles the f32 rows to 28 |
| granularity exposed as a width (A15) | +8 covers × (every region-A-carrying entry), the curve already measured |

**Firm today: 255 cells on the base tree.** The number is firm because every row was read out of the
source; it is *not* firm as a statement about the library a month from now, and it does not include
the six `RegionBExp` cells, which are on an unmerged branch.

**On the numbers I was given.** They separate cleanly, and the separation matters:

- **1067 is real and is in the tree.** It is the literal count of `detail::f32::kCoeffs`
  (`boys_coefficients.hpp:1488`, up to `kPieces` at `:1853`) — counted, 1067 float literals. The
  same counting method over the double table gives 1320, which is exactly the published
  `kRegionAFitChebStored = 1320` (`:1457`), so the method is calibrated against a number the code
  states. **1067 is the shipped f32 Chebyshev region-A stored count.**
- **525 is not in the tree.** No f32 rational table exists in any snapshot — `detail::f32` carries
  `kCoeffs`, `kPieces`, `kBcoeffs`, `kBDeg` and nothing else. 525 is the experiment's own output;
  `f32-family-experiment/tools/experiment_f32_fit_family.py` computes it at run time and prints it
  (`:1243-1248`, `:1267-1284`) but no summary or table is committed, and a tree-wide grep for `525`,
  `531` and `1078` returns zero hits in all thirteen snapshots.
- **21,285 is in the tree** — `compose/tests/boys_across_orders_test.cpp:371` pins the reference
  grid's region-A cell count with the message "the reference grid's region-A cells moved". The grid
  size is corroborated. **56,694 and the 82-of-21,285 result are not recorded anywhere**; they are the
  experiment's figures and live in conversation only.

The only coefficient counts the code states as constants are the double lane's
(`boys_coefficients.hpp:1436-1460`: 1320/891 region A, 19/12 region B).

**Uncertainty that is not about work in flight.** The accuracy gate's verdicts are the library's own
claim test, and the gate in the tree is not the whole surface: the tier rows and the native-half rows
are behind a CMake `check_cxx_source_compiles` probe (`CMakeLists.txt:277-324`) and report
`EvidenceAbsent` — counted as *not met* — in any tree that lacks the headers. So a green gate means
"every claim this tree carries was measured", never "every row in the table above is certified".

---

## 6. Refusals I judged improper

### 6.1 f32 × rational (R4) — refuse for lack of a table, in the language of a design decision

The message is `"the single-precision lanes evaluate the shipped Chebyshev fits by the split Clenshaw
recurrence: the monomial and rational coefficient sets are the double lane's"`. That is a true
statement about the current tables and a false framing of the decision: `detail::f32` carries no
`kMono*` and no `kRat*` (`boys_coefficients.hpp:1488-1985`), every monomial and rational table in the
library is `double`, and nothing in the message or the code says the table is *work* rather than a
*design boundary*.

The library's own precedent contradicts it. The double lane ships both routes over region A at the
same bar with materially different delivered error — 1.736e-16 for 1320 stored, 2.459e-14 for 891
stored — and reports both figures so the consumer picks (`src/boys.cpp:165-209`). The same library
also ships a transform mode whose bound carries a `+ 2.5e-7` floor term three orders past the target
it would serve, with a doc paragraph telling the reader to read it before relying on it. **Refusing a
lane 51% cheaper in stored coefficients because it is currently 5% worse in the single lane and 2.5×
worse in the batch is a refusal the library's own design rejects.**

The honest behaviour, per the owner's corrected position:

1. The refusal's reason becomes a work item — "the f32 rational and monomial tables are not generated
   yet" — not a design statement.
2. `tools/experiment_f32_fit_family.py` already fits both families at the lane's own target and emits
   a probe that measures both against the gate's reference. Its output is the table generator.
3. Ship the f32 rational route with its own measured bound and the `BoysFitRoutes`-style row, as the
   double lane does.
4. **Any acceptance criterion must round to the storage format first.** The experiment states why in
   its own source: *"A float lane stores binary32, so the rounding of each solved coefficient is part
   of the fit a caller receives: at the 1e-7 target that rounding is a material term, not a last-digit
   detail, and a fit accepted on its unrounded coefficients is not a fit for this lane"*
   (`f32-family-experiment/tools/experiment_f32_fit_family.py:156-160`). The same tool documents that
   its own count search reads a coarse grid and re-solves every count it accepts on the dense grid
   (`:63-73`), because "a count the search grid accepts and the dense grid rejects is the search
   grid's error rather than the fit's".

**The same correction applies to R6.** The half I/O lanes' inability to name a route or a scheme is
the same missing f32 table, and it should be recorded as that work item rather than as a property of
the half lanes.

### 6.2 The single-pass narrow transform modes (R11) — refused on our own measurement

`boys_transform.hpp:175-183` refuses `tf32`, `bf16` and `fp16` single-pass modes on the ground that
*"their error is ten to twelve orders past every budget this library states for the lanes they would
serve, and a mode nobody can use is not a mode."*

That is a measurement, made here, on this machine, against a model — and the same paragraph admits the
model cannot settle a card: *"The idealisation therefore cannot be used to argue a mode in; it can
only overstate how good one is, and hardware is the only way to settle an fp32-accumulate row"*
(`boys_transform.hpp:107-118`). A rule that cannot argue a mode *in* is being used to argue three modes
*out*.

The library's own principle is the opposite: offer both sides with certified bounds and a tool to
choose. It already does exactly this for `kTf32x3` and `kBf16x6`, whose bounds are an order of
magnitude past the budget of the lane they feed.

The measurement infrastructure exists and is broader than the enum — `tools_tc/modes.py:60-95`
simulates `fp16`, `bf16`, `bf16x3`, single-pass `tf32`, `bf16`, `fp16acc16` and generated
part-splits. **Correct behaviour:** carry the single-pass enumerators with their own reported bounds
(e.g. `m·1e-15 + ~1e-3` for single-pass fp16) and let the consumer decide against them; the modes are
the natural choice for a caller who needs a seed at screening accuracy and has a card that computes
them at tensor-core rate.

### 6.3 `BoysFixedN` × rational (S1) — the refusal is documented and absent

Not a refusal classification but an improper *state*: `boys.hpp:608-611` promises a rejection the code
does not perform. This is the strongest single finding in the audit, because it is the one place where
the library's contract and the library's behaviour disagree and the disagreement is silent. **Correct
behaviour:** either the `static_assert` the doc promises, or honour `Policy::Fit` the way
`AllOrdersBody` does.

### 6.4 `BoysAllN` × rational at m = 1 (S2) — a refusal that exists only on the wrong side of a rung

`RequireShippedRoute` is called at `boys_impl.hpp:1390` and `:1459`, inside the m > 1 branches. At
m = 1 — the only multiplier at which the rational route is otherwise accepted anywhere — the same
entries accept the policy and return the shipped family's values. A consumer testing at the reference
rung gets Chebyshev numbers believing they asked for rational. **Correct behaviour:** the same
assertion on both branches, or a route-aware region-A body.

### 6.5 Device × tier (R9) — a work item presented as a narrowing

`boys_cuda.hpp:50-62` is honest about what a caller gets and even tells them how to map a CPU tier. It
is presented as *"the one place the device surface is narrower than the CPU's"* — but a run-time tier
on the device is not blocked by anything except uploading seven table sets and indexing them. The
correct framing is a work item, and the correct behaviour is a device tier that accepts an
`AccuracyTier`.

### 6.6 Granularity — the axis is absent, and the absence was reported as a verdict

No entry takes a width, so there is nothing to refuse; but the question "does granularity buy
anything" was answered in the negative, and the measurement behind that answer shows the opposite
shape: a factor of twenty-four in table size across the width range (`_boys_granularity`,
`out/tables.json`). This is not a refusal in the code at all — it is a refusal *in the reporting*, and
it is the one item on this list that no line of source supports. If the owner wants it honoured, the
work is: expose the width (or a small enumerated cover: coarse / shipped / fine) as a fit-family
parameter, generate the tables, and let the tool that already exists measure it. Adding a region-B
width is already done — the tables exist in `_boys_granularity/gen/`.

---

## 7. What in the code contradicts what I was told

1. **"The host scalar lanes (fp64, double-single, fp32)."** There is no double-single arithmetic.
   `kDoubleSingle` is the double lane's single-order *shape* (`boys_effective_degrees.hpp:53-60`), and
   the contract table's "double, single" is a lane × shape row. The library carries no compensated
   two-float lane. (A2)

2. **"fp32 × rational is offered."** In the code on the most integrated branch it is **refused by
   `static_assert`** (`boys_impl.hpp:953-956`, `:1046-1049`), and the refusal is unreachable from the
   public f32 entries anyway, which hard-code `EvalPolicy<>`. The f32 family experiment lives on the
   `f32-family-experiment` branch, which is **not** a descendant of the base and which *removes* the
   policy machinery rather than extending it (it deletes `FitSum`, `HornerMono` and the whole
   `EvalPolicy` plumbing from `boys_impl.hpp`). So the decision exists in conversation and in a Python
   tool, not in the library. (R4, §6.1)

3. **"The shipped f32 lane is not fit-limited: its region-A fit is exact in binary64."** I checked this
   one and could neither confirm nor refute it from the source, and I am flagging my own earlier
   wording as too strong. What the code does record, and what a decision made on certification grounds
   needs to notice, is this: *"The certified table is the double recursion's; the float band is
   measured, not certified"* (`boys_impl.hpp:938-945`). That sentence is about the **carved band
   `[kExtendedBX0, kX0)`** — the float lane's coverage of the extended band — not about region A, so it
   neither supports nor contradicts the "exact in binary64" reading, and the same comment does
   corroborate one half of it: the float band is "double-seeded in the batch form (ChebyshevValue's
   double evaluation)". So the honest position is that one span of the f32 lane's domain carries a
   measured rather than certified figure, and the claim that the region-A fit is exact in binary64 is
   not established by anything I read. If the f32 × rational decision rests on it, it needs its own
   artefact.

4. **"Every refusal must be re-evaluated one by one"** — agreed, and the outcome is that the refusals
   the brief expected to be principled are the *minority*. Of fourteen refusal rows, four are
   principled (R1, R2, R7, R14), seven are provisional (R3, R4, R5, R8, R9, R10, R12), one is
   improper (R11), one is a principled mechanism badly reported (R13), and one is mixed (R6). The two
   the brief named as principled are principled for different reasons than expected: device × separate
   is principled because `__fmaf_rn` is written into the kernels (16 sites), which is an impossibility
   argument; but it is not a *refusal* — no CUDA entry takes the parameter. (R7)

5. **"The tensor-core rows are ruled UNCERTIFIED … they must print as uncertified and not count toward
   the certified total."** No such distinction exists in the code. The token `uncertified` appears
   nowhere in any tree. `kTf32x3` and `kBf16x6` are public, carry header bounds and green claim rows
   in the accuracy gate (`transform.tf32x3.bound`, `transform.bf16x6.bound`, `transform.fp64.bound`),
   and are counted as met alongside every other row. The closest thing to the ruling is a prose caveat
   string the gate appends to those rows — *"A green row here is not evidence that a card is inside the
   bound"* (`tests/boys_accuracy_gate.cpp:3806-3813`) — and the header's idealisation paragraph
   (`boys_transform.hpp:107-118`). **The ruling is not implemented**: there is no machine-readable
   uncertified flag and no separate total.

6. **"the across-orders packed lane"** is an axis in the sense that it is implemented; it is not an
   axis a consumer is offered. It is `boys::detail`, called only by its own test and benchmark. (S6)

7. **`compose/src/boys_orders_simd.cpp:30`** carries an unconditional `#error` on a non-x86_64 target
   where `BOYS_SIMD_X86` is unset — the across-orders lane makes the platform macro mandatory rather
   than optional.

8. **A defect the base tree has already fixed and the tier branches have not.** `src/boys.cpp:122-133`
   and the two `WithRoute` overloads fall back to the reference rung/enumeration for a value outside
   the enum ("the selector must not fall through and leave the caller's buffer unwritten"). Both
   `myamlak/runtime-accuracy-tier` and `myamlak/runtime-accuracy-tier-v2` have **no `default:` arm**:
   a tier outside the enumeration returns with `out` **unwritten**. The fix is in
   `integrate/option-space` only.

9. **The device f32 single-order exponential is the unlabelled fast approximation on the base tree.**
   `BoysSingleF32Kernel` computes `0.5f * __expf(-xx)` (`src/boys_cuda.cu:295`) and
   `BoysSingleF32KernelEff` does the same (`:794`), while every batch kernel uses `expf` and says why
   in a comment — *"expf, not __expf: the downward recursion amplifies the e^{-x} rounding error;
   2 ulp of __expf would eat most of the 1.5e-7 budget"* (`:326-329`). The single-order entry carries
   that 2-ulp term under a bound of `m·1.5e-7` with no term for it (`boys_cuda.hpp:95-96`). The
   `cuda-device-accuracy-gate` branch repairs exactly this: `kAccurate` becomes `expf`, and `kFast`
   becomes the approximation with its argument-scaling residual removed, carrying its own
   `+ 8e-8` — 0.41 of the lane's budget. **That repair is on an unmerged branch and is not on the
   base.**

---

## 8. Refusals I should have caught and did not

From the earlier partial answer I gave the owner, in the order of how much they matter:

1. **`BoysFixedN` promises a rejection it does not perform.** I listed "rejected" from the header
   comment without reading `BoysFixedNImpl`. The header is not the mechanism. (§4 S1)
2. **`BoysAllN` ignores the fit route at m = 1** and refuses it at m > 1. I would have reported the
   entry as route-aware. (§4 S2)
3. **The GPU was one row when it is five axes**: precision (fp64/fp32/fp16), six multipliers that are
   not the CPU rungs, `RegionBExp` on one entry, no route and no scheme at all, and a stream handle.
   The device × tier ladder mismatch alone is a consumer-facing gap I omitted. (§1 A1, A3, A11, A16,
   A17; §3 R9)
4. **`BoysBudget` is an axis with one reachable member.** I did not notice that the public f32 entries
   hard-code the policy, so the tighter budget the engine implements cannot be asked for. (§4 S5)
5. **The across-orders lane is not on the public surface** — I treated it as an option. It is an
   internal experiment with a three-member scheme enum that the public enum does not reflect. (§4 S6)
6. **Granularity is not a consumer-facing axis at all** — and that is the defect, not the answer. It is
   a property of the generated tables plus one selectable knob, the transform's band width via the
   multiplier; no entry takes a width. The measurement in `_boys_granularity` shows a factor of
   twenty-four in table size across the width range, so "granularity buys nothing at f32" was
   answering a question no consumer can ask *and* asserting a conclusion the measurement does not
   support: a consumer whose bottleneck is table size has a real curve to choose on and no way to
   reach it. The axis belongs on the not-yet-offered list, not the not-useful list. (§1 A15)
7. **The tensor-core "uncertified" ruling is not implemented** — the rows count as certified in the
   gate. (§7.5)
8. **The f32 refusal is provisional and the library's own precedent argues against it**: the double
   lane already ships both routes with different delivered error and reports both figures. (§6.1)
9. **The device f32 single-order conversion defect** (`__expf` under a bound with no term for it) and
   its repair, which exist only on separate branches. (§7.9)
10. **The tier branches return with the output buffer unwritten** for an out-of-enum tier, and the fix
    is on the base only. (§7.8)
11. **F16C absent sends every half SIMD region entry to the scalar lane silently** (§4 S11), and the
    native half lane has no ISA backend at all, which the header discloses and which is a work item
    (§4 S13).
12. **The half type itself is a build axis** — `std::float16_t` or the library's own class, chosen by
    `__cpp_lib_stdfloat` (§1 A3). I had treated "f16" as one format; it is two representations with the
    same semantics.
13. **The across-orders lane drops the scheme on a non-x86 target and whenever the lane does not
    apply** (§4 S14) — the same class of silent drop as the packed region-A lane under Horner, which
    the brief did name.
14. **1067 is real and countable**; 525, 56,694 and the 82-of-21,285 result are not in the tree. I
    would have reported all of them as unverified or all of them as verified; the honest split is
    per-number. (§5)
