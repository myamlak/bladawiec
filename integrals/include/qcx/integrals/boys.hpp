#pragma once

/// \defgroup qcx-integrals Integrals module
///
/// One- and two-electron molecular integrals over Gaussian-type orbitals.
/// Everything here is measured against the Boys kernel's published bound -
/// the larger of `1e-13 * F_n(x)` and `1e-13 * F_0(x)` per value in double
/// precision, and the larger of `2^-22 * F_n(x)` and `1.5e-7` in single
/// precision, plus `1e-7` under the plain reciprocal - which is the accuracy
/// bottleneck of all subsequent integral recursions.

// The Boys kernel is built from the boys submodule's sources into
// qcx-integrals; this header forwards the submodule's public API into
// namespace qcx::integrals.
//
// The per-region SIMD entries stay internal: a caller cannot name the
// library's regions, so the many-argument entry (BoysAllN) is the public shape
// that reaches the vector lanes.
//
// The fp16/bf16 entries sit behind the submodule's BoysFp16 seam, which the
// build mirrors onto QCX_INTEGRALS_FP16 as an INTERFACE definition on
// qcx-boys-route - the target every translation unit that includes this header
// links, because the library refuses a program whose units disagree about the
// seam. The F16/Bf16 types plus the qcx::integrals::detail alias come from the
// f16.hpp shim included below.
//
// The CUDA lane is not forwarded: CUDA consumers use the upstream namespace
// directly.

#include "boys/boys.hpp"
#include "qcx/integrals/f16.hpp"

#include <string>

// The multiply-add route, and the one axis of the library's option space this
// header pins rather than inherits.
//
// It is a property of the build and not of a call: the library selects it with
// its own CMake option (BOYS_MULADD_SEPARATE, off by default, which is the
// fused route every published bound on this surface is stated for), the
// selection travels as a public compile definition because the kernels are
// header-defined, and no call site can name it. So it is the axis an
// inheritance would move silently, and the tree that consumes the kernel is
// where that has to be caught.
//
// This build states the route in QCX_INTEGRALS_BOYS_MULADD_SEPARATE
// (integrals/CMakeLists.txt) and passes that statement here as
// QcxBoysMulAddSeparate. The two are checked against each other before anything
// else is compiled, so a library revision that flips its own default, or a flag
// that fails to reach one translation unit, is a build failure and not a
// different arithmetic. The three refusals below are the three ways that can
// happen: a unit that includes this header without the build's statement, a unit
// that asked for the separate route whose kernel is compiled fused, and a unit
// that asked for the fused route whose kernel is compiled separate.
//
// What the arithmetic is actually delivered by is a separate question and it is
// the library's to answer - a compiler flag is a licence rather than an
// instruction - so it is read back from BoysBackends at run time and reported
// by BoysBuildRecord below.
#if !defined(QcxBoysMulAddSeparate)
#error "qcx/integrals/boys.hpp: QcxBoysMulAddSeparate is undefined"
#endif

#if QcxBoysMulAddSeparate
#if !defined(BOYS_MULADD_SEPARATE)
#error "qcx/integrals/boys.hpp: separate route asked for, BOYS_MULADD_SEPARATE absent"
#endif
#else
#if defined(BOYS_MULADD_SEPARATE)
#error "qcx/integrals/boys.hpp: fused route asked for, BOYS_MULADD_SEPARATE defined"
#endif
#endif

namespace qcx::integrals {

// The many-argument entries: one call for a whole array of arguments, in the
// order the caller holds them, and the same call with the arguments declared
// already sorted (BoysSortedArgs, the precondition-checked overload that skips
// the sort).
//
// **This framework calls neither, and the choice is a structural one rather
// than a preference.** Its hot path forms one argument per primitive quadruple
// inside the recursion that consumes it - `x = p q / (p + q) * |P - Q|^2`, then
// the ladder, then the transform - and never holds a second argument at that
// point. A batched shape therefore costs the caller a gather of every
// (order, argument) pair before the loop, an arena of `count * (order + 1)`
// seeds, and a second pass to read them back, which is engine work this tree
// has not done rather than a substitution at the call site.
//
// **What that work would buy is claimed by two measurements taken in this tree,
// and they do not agree.** Neither supports the factor of three once recorded
// for the batched shape, a figure from two runs on a uniform argument stream at
// one order whose fast arm was a pre-partitioned region kernel rather than an
// entry a caller takes.
//
// The first is a replay harness, timed, 2026-09-22, MSVC release: it enumerates
// the screened-in quartets of real alkane builds at def2-SVP in the engine's own
// emission order, counting-sorts them by region and order, and runs the
// library's per-region lanes once per bucket, the sort inside the timed span
// because a sorted path that wins only when the sort is free is not a win a
// batch entry delivers. c12h26 replayed at 57.1 ns per call the per-argument way
// against 25.9 ns sorted (2.20x), c24h50 at 40.0 ns against 20.5 ns (1.95x),
// both arms agreeing to 2.2e-16 - against rounds that carried 34% to 53% of
// spread.
//
// The second counts instead of timing, 2026-09-25, over the same workload and
// the same three fp64 call shapes: the per-argument entry did the least work at
// orders 16 and 32, the batched entry at orders 4 and 8, and the spread across
// rounds ran from 12.6% to 97%. A count is the load-immune instrument and a time
// is not, so this is not one instrument being noisier than the other: the two
// ran different groupings - the replay's fast arm buckets by region *and* order,
// the counted one groups by order alone - on different days on the same laptop.
//
// The honest state is therefore that this tree does not know which shape wins on
// its own workload, and the per-argument call stands until a measurement
// separates them. It is also the reason adopting the batched shape is not a
// call-site substitution here: it is a two-pass restructuring of the VRR, and it
// would be made against a contested number.
using boys::BoysAllN;
using boys::BoysAllNWorkspaceSize;

/// F_0(x)..F_nmax(x) in double precision, one argument, every order up to
/// `nmax`: the entry this framework's Boys kernel calls.
///
/// The shape is the per-argument one described above the many-argument entries,
/// and the note there carries the measurement of what the batched alternative
/// is worth on this engine's own quartets. This entry is the other side of that
/// decision: it is what the engine calls today, once per primitive quadruple,
/// in the MD engine's `MdBoysBatch`, in the derivative kernels and in the
/// one-electron recursion.
///
/// **The choice was measured on the development machine, and it is that
/// machine's.** 12 logical processors with the AVX2+FMA tier present, MSVC 14.51
/// release build of the submodule at the revision the measurement was taken at,
/// the library's
/// option probe (`boys::RunOptionProbe`, the CPU-lane probe), 16384 arguments
/// log-uniform on [1e-3, 40] with each argument's highest order drawn as the
/// sum of two shell angular momenta over 0..16. Over eleven runs in which all
/// three shapes produced a figure, this entry was the fastest in ten, by 1.0%
/// to 6.9% over the next.
///
/// **The probe did not separate them, and the default rests on that refusal
/// rather than on a ranking.** Each run's resolution - the wider of its
/// fixed-work canary's own disagreement inside an admitted pass and the leading
/// option's disagreement across its admitted passes - came out between 5.2% and
/// 56.2%, never tighter than the margin it was asked to order. Every run
/// therefore reported that it could not determine a winner: nothing here places
/// this entry ahead of the other two. It is the entry the probe never placed
/// behind either of them, and so the one not worse than they are within the
/// resolution this machine could measure. It is also the shape already in force,
/// so the measurement confirms the default rather than moving it.
///
/// None of this is a claim about another machine. The probe is run where its
/// numbers are used, and a host with a steadier clock may separate the three.
/// The resolution moved with how steady the machine was rather than with how
/// busy it was, and on this laptop in both directions: the same protocol gave
/// 5.2% to 32.7% while a second job held the machine and 35.9% to 56.2% once it
/// had ended, because the term that dominated was the leading option's own
/// spread across its admitted passes, and an idle machine's clock state differs
/// from pass to pass.
///
/// Several options the library exposes are not defaulted here. The fit route,
/// the evaluation scheme, the interval granularity, the engine budget and the
/// packing axis are the library's compile-time option space: this tree
/// compiles and links every unit that serves them, and expresses no default
/// among them, so the calls above take the library's own.
/// The defaults moved with the revision this tree pins, and so did the
/// accuracy contract: each lane now states its bound as a fraction of the
/// value rather than as one absolute figure - the larger of `1e-13 * F_n(x)`
/// and `1e-13 * F_0(x)` for the double lane, and the larger of
/// `2^-22 * F_n(x)` and `1.5e-7` (plus `1e-7` under the plain reciprocal) for
/// the float lane. A caller that names none of the five axes therefore
/// compiles a different kernel than it did before. That is the exposure this
/// tree accepts in exchange for not maintaining a seam of its own, and
/// BoysBuildRecord is where the combination in force is written down, so the
/// next such move is read rather than discovered.
///
/// The multiply-add route is the exception, and it is pinned: it is a property
/// of the build rather than of a call, so no call site can name it. The build
/// states it (QCX_INTEGRALS_BOYS_MULADD_SEPARATE), the guards above refuse a
/// translation unit that does not carry the statement, and the record prints
/// the route the library reports the values were computed at beside the route
/// this build asked for.
///
/// The CUDA engine evaluates Boys through the library's device lane: its
/// kernels call `BoysDeviceAllNF64` / `BoysDeviceAllNF32` from the handle
/// `BoysCuda::DeviceTables` fills at Create, and Create refuses an engine the
/// lane cannot serve. The engine's own former port of the arithmetic is kept
/// as the second arm of the swap probe, one process on one fixture and behind
/// `QCX_BOYS_SWAP_INSTRUMENT` (benchmarks/boys_cuda_swap_probe.cpp, default
/// OFF), so a production build carries the library's lane only, and the two
/// are compared without a second build.
///
/// \ingroup qcx-integrals
using boys::BoysAllOrders;

using boys::BoysAllOrdersF32;
using boys::BoysAvx2Available;
using boys::BoysSingle;
using boys::BoysSingleF32;
using boys::BoysSortedArgs;
using boys::kBoysFullAccuracyMultiplier;
using boys::kMaxBoysOrder;

// The build's own tier statement, read back rather than assumed. The report
// keeps three answers apart that one flag would merge: the tier the program's
// entries run on, the tiers the image carries, and the processor's AVX2
// capability. That is the fact a consumer compares with the instruction-set
// mode its build asked for, and the only place the three are inspectable at
// run time.
//
// The forcing hook belongs to the tier-forcing gate: it exists only in a
// dispatch build that asked for it (BOYS_ISA_DISPATCH and
// BOYS_ISA_TIER_FORCING), and the guard below mirrors the library's own
// declaration.
using boys::BoysActiveTier;
using boys::BoysIsaTier;
using boys::BoysTierReport;

#if BOYS_ISA_DISPATCH && BOYS_ISA_TIER_FORCING
using boys::BoysClearForcedTier;
using boys::BoysForceTier;
#endif

// The library's accuracy vocabulary, for a caller that reads what a fit
// serves: a region names where in x the fit applies, and a component names
// the term that limits it. Neither selects a looser arithmetic; every entry
// above is evaluated at the lane's one published bound.
using boys::AccuracyComponent;
using boys::AccuracyRegion;

// The five structural axes. This tree names them so a caller can pin a
// combination where the library's default would move under it; nothing in the
// engine does, and the entries above take the library's own.
using boys::BoysBudget;
using boys::EvalScheme;
using boys::FitGranularity;
using boys::FitRoute;
using boys::PackAxis;
using boys::SeamPolicy;

// The multiply-add route, read back rather than assumed.
//
// The guards above pin the route this build asks for, and a request is all a
// compile definition is: the library measures what a build actually does with a
// bare product-plus-add, per translation unit, and reports the route the values
// were computed at, which is not always the route that was selected. So the
// request is stated once (kBoysMulAddRouteAskedFor) and the library's own
// answer is read from BoysBackends, whose rows carry the route each arithmetic
// was delivered at, and printed beside it by BoysBuildRecord. The two
// disagreeing is a fact about a build, not a miscompilation: this tree's job is
// to make it visible rather than silent, and the suite's is to fail on it.
using boys::VersionString;
using boys::backend::BackendInfo;
using boys::backend::BoysBackends;
using boys::backend::MulAddRoute;
using boys::backend::MulAddRouteName;

#if QcxBoysMulAddSeparate
inline constexpr MulAddRoute kBoysMulAddRouteAskedFor = MulAddRoute::kSeparate;
#else
inline constexpr MulAddRoute kBoysMulAddRouteAskedFor = MulAddRoute::kFused;
#endif

/// What this build's Boys kernel actually is: the library revision, the
/// multiply-add route this build asked for beside the route the library reports
/// the values were computed at, the arithmetic backends this build carries, the
/// class rows the library's own entries resolve to (seven axes per class, read
/// through `boys::DefaultPolicyFor`), and the seam's seven fallback names beside
/// them, named as the fallback the class rows replace.
///
/// Every fact in it is read from the library's own accessors at the moment of
/// the call - `boys::VersionString`, `boys::backend::BoysBackends`,
/// `BoysFitRoutes`, `boys::DefaultPolicyFor` and the policy names - so a
/// library revision that moves a default moves this text, which is the point: an
/// inherited default that moves between revisions is otherwise visible only to a
/// reader diffing two coefficient tables. The record prints the class row an
/// unnamed call runs, not `boys::SeamPolicy<>`, because the two are different
/// combinations: the entries default to `DefaultPolicy<Precision, Shape>`, which
/// the table's row resolves, and `SeamPolicy<>` is what a build that carries no
/// row list composes every class from. The one fact that does not come from the
/// library is the submodule revision, which is a property of this tree's build
/// and is captured from it (QcxBoysPin, configure time).
///
/// The record is a report and not a gate: it states what is, and the suite's
/// `boys_build_record_test` is where a route that is not the one this build
/// asked for fails.
///
/// \returns the record as text, one fact per line
///
/// \ingroup qcx-integrals
std::string BoysBuildRecord();

#if BoysFp16
using boys::BoysAllOrdersBf16;
using boys::BoysAllOrdersF16;
using boys::BoysSingleBf16;
using boys::BoysSingleF16;
#endif // BoysFp16

} // namespace qcx::integrals
