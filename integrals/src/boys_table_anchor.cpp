// Consumer-side definitions for the non-dispatch MSVC shared AVX2 image.
// CMake compiles this file once per generated Boys coefficient group. Each
// resulting object is one member of qcx-boys-table-definitions.lib, so the
// linker extracts only the groups a consumer actually references.
//
// Why this exists: an MSVC import library can satisfy imported FUNCTIONS
// through their thunks, but a consumer that refers to exported DATA without a
// __declspec(dllimport) declaration gets a direct data reference the import
// library cannot serve. The Boys coefficient declarations carry no such macro,
// and a consumer PCH that instantiates an inline Boys body emits exactly that
// reference. These objects give the consumer link a normal definition of the
// data symbol its declaration asks for. The tables are immutable; the DLL
// keeps its own copy, and both must come from the same pinned Boys revision.
//
// The definition is the generated group header's own inline table, odr-used
// through a direct data-pointer read so this object file emits it.

#if !defined(QCX_BOYS_TABLE_GROUP)
#error "QCX_BOYS_TABLE_GROUP must name one Boys coefficient group"
#elif QCX_BOYS_TABLE_GROUP == 0
#include <boys/boys_coefficients_d_coarse_cheb.hpp>
#elif QCX_BOYS_TABLE_GROUP == 1
#include <boys/boys_coefficients_d_coarse_mono.hpp>
#elif QCX_BOYS_TABLE_GROUP == 2
#include <boys/boys_coefficients_d_coarse_rat.hpp>
#elif QCX_BOYS_TABLE_GROUP == 3
#include <boys/boys_coefficients_d_far.hpp>
#elif QCX_BOYS_TABLE_GROUP == 4
#include <boys/boys_coefficients_d_narrow_cheb.hpp>
#elif QCX_BOYS_TABLE_GROUP == 5
#include <boys/boys_coefficients_d_narrow_mono.hpp>
#elif QCX_BOYS_TABLE_GROUP == 6
#include <boys/boys_coefficients_d_narrow_rat.hpp>
#elif QCX_BOYS_TABLE_GROUP == 7
#include <boys/boys_coefficients_d_uniform_cheb.hpp>
#elif QCX_BOYS_TABLE_GROUP == 8
#include <boys/boys_coefficients_d_uniform_cheb_transposed.hpp>
#elif QCX_BOYS_TABLE_GROUP == 9
#include <boys/boys_coefficients_d_uniform_mono.hpp>
#elif QCX_BOYS_TABLE_GROUP == 10
#include <boys/boys_coefficients_d_uniform_mono_transposed.hpp>
#elif QCX_BOYS_TABLE_GROUP == 11
#include <boys/boys_coefficients_d_uniform_rat.hpp>
#elif QCX_BOYS_TABLE_GROUP == 12
#include <boys/boys_coefficients_f32_coarse_cheb.hpp>
#elif QCX_BOYS_TABLE_GROUP == 13
#include <boys/boys_coefficients_f32_coarse_mono.hpp>
#elif QCX_BOYS_TABLE_GROUP == 14
#include <boys/boys_coefficients_f32_coarse_rat.hpp>
#elif QCX_BOYS_TABLE_GROUP == 15
#include <boys/boys_coefficients_f32_narrow_cheb.hpp>
#elif QCX_BOYS_TABLE_GROUP == 16
#include <boys/boys_coefficients_f32_narrow_mono.hpp>
#elif QCX_BOYS_TABLE_GROUP == 17
#include <boys/boys_coefficients_f32_narrow_rat.hpp>
#elif QCX_BOYS_TABLE_GROUP == 18
#include <boys/boys_coefficients_f32_uniform_cheb.hpp>
#elif QCX_BOYS_TABLE_GROUP == 19
#include <boys/boys_coefficients_f32_uniform_mono.hpp>
#elif QCX_BOYS_TABLE_GROUP == 20
#include <boys/boys_coefficients_f32_uniform_rat.hpp>
#else
#error "unknown QCX_BOYS_TABLE_GROUP"
#endif

// The anchor reads the table's data pointer directly. isa_tiers.hpp is
// deliberately NOT included: its namespace-scope tier probe would register the
// AVX2 tier in this object and emit the guard's diagnostics (whose inline
// UCRT fprintf is an untokenized function body), which is exactly the
// tier-object leak this archive must not carry. The table is the payload; the
// constructor-free const initializer below is a direct relocation to it.

#if QCX_BOYS_TABLE_GROUP == 0
extern const void* const kQcxBoysTableAnchorCoarseCheb = boys::detail::kCoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 1
extern const void* const kQcxBoysTableAnchorCoarseMono = boys::detail::kMonoCoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 2
extern const void* const kQcxBoysTableAnchorCoarseRat = boys::detail::kRatACoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 3
extern const void* const kQcxBoysTableAnchorFar = boys::detail::kScaledFarCoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 4
extern const void* const kQcxBoysTableAnchorNarrowCheb = boys::detail::kNarrowACoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 5
extern const void* const kQcxBoysTableAnchorNarrowMono = boys::detail::kNarrowAMonoCoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 6
extern const void* const kQcxBoysTableAnchorNarrowRatA = boys::detail::kNarrowRatACoeffs.data();
extern const void* const kQcxBoysTableAnchorNarrowRatB = boys::detail::kNarrowRatBCoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 7
extern const void* const kQcxBoysTableAnchorUniformCheb = boys::detail::kFlatCoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 8
extern const void* const kQcxBoysTableAnchorUniformChebTransposed =
    boys::detail::kFlatTransposedCoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 9
extern const void* const kQcxBoysTableAnchorUniformMono = boys::detail::kFlatMonoCoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 10
extern const void* const kQcxBoysTableAnchorUniformMonoTransposed =
    boys::detail::kFlatTransposedMonoCoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 11
extern const void* const kQcxBoysTableAnchorUniformRat = boys::detail::kFlatRatCoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 12
extern const void* const kQcxBoysTableAnchorF32CoarseCheb = boys::detail::f32::kCoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 13
extern const void* const kQcxBoysTableAnchorF32CoarseMono = boys::detail::f32::kMonoCoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 14
extern const void* const kQcxBoysTableAnchorF32CoarseRat = boys::detail::f32::kRatACoeffs.data();
#elif QCX_BOYS_TABLE_GROUP == 15
extern const void* const kQcxBoysTableAnchorF32NarrowCheb =
    boys::detail::f32::kNarrowACoeffsF32.data();
#elif QCX_BOYS_TABLE_GROUP == 16
extern const void* const kQcxBoysTableAnchorF32NarrowMono =
    boys::detail::f32::kNarrowAMonoCoeffsF32.data();
#elif QCX_BOYS_TABLE_GROUP == 17
extern const void* const kQcxBoysTableAnchorF32NarrowRatA =
    boys::detail::f32::kNarrowRatACoeffsF32.data();
extern const void* const kQcxBoysTableAnchorF32NarrowRatB =
    boys::detail::f32::kNarrowRatBCoeffsF32.data();
#elif QCX_BOYS_TABLE_GROUP == 18
extern const void* const kQcxBoysTableAnchorF32UniformCheb =
    boys::detail::f32::kFlatCoeffsF32.data();
#elif QCX_BOYS_TABLE_GROUP == 19
extern const void* const kQcxBoysTableAnchorF32UniformMono =
    boys::detail::f32::kFlatMonoCoeffsF32.data();
#elif QCX_BOYS_TABLE_GROUP == 20
extern const void* const kQcxBoysTableAnchorF32UniformRat =
    boys::detail::f32::kFlatRatCoeffsF32.data();
#endif
