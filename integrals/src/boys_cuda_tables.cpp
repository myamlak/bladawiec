// The Boys coefficient tables the CUDA lane uploads to the device.
//
// The device translation unit (boys_cuda.cu, pinned to a CUDA-safe C++20
// include list) reads the coefficient arrays through the extern declarations
// in boys/boys_coefficients.hpp; the tables themselves are inline variables
// defined in the per-group headers, so a program that links the CUDA lane
// needs at least one host translation unit that opens each group and odr-uses
// each table. This unit is that one for qcx-integrals-cuda: one data-pointer
// initialiser per table, the same direct relocation the shared-image anchor
// (boys_table_anchor.cpp) uses; the tables are the payload and no constructor
// or inline body is emitted here.

#include <boys/boys_coefficients_d_coarse_cheb.hpp>
#include <boys/boys_coefficients_d_coarse_mono.hpp>
#include <boys/boys_coefficients_d_coarse_rat.hpp>
#include <boys/boys_coefficients_d_far.hpp>
#include <boys/boys_coefficients_d_narrow_cheb.hpp>
#include <boys/boys_coefficients_d_narrow_mono.hpp>
#include <boys/boys_coefficients_d_narrow_rat.hpp>
#include <boys/boys_coefficients_d_uniform_cheb.hpp>
#include <boys/boys_coefficients_d_uniform_cheb_transposed.hpp>
#include <boys/boys_coefficients_d_uniform_mono.hpp>
#include <boys/boys_coefficients_d_uniform_mono_transposed.hpp>
#include <boys/boys_coefficients_d_uniform_rat.hpp>
#include <boys/boys_coefficients_f32_coarse_cheb.hpp>
#include <boys/boys_coefficients_f32_coarse_mono.hpp>
#include <boys/boys_coefficients_f32_coarse_rat.hpp>
#include <boys/boys_coefficients_f32_narrow_cheb.hpp>
#include <boys/boys_coefficients_f32_narrow_mono.hpp>
#include <boys/boys_coefficients_f32_narrow_rat.hpp>
#include <boys/boys_coefficients_f32_uniform_cheb.hpp>
#include <boys/boys_coefficients_f32_uniform_mono.hpp>
#include <boys/boys_coefficients_f32_uniform_rat.hpp>

extern const void* const kQcxBoysCudaTableCoarseCheb = boys::detail::kCoeffs.data();
extern const void* const kQcxBoysCudaTableCoarseMono = boys::detail::kMonoCoeffs.data();
extern const void* const kQcxBoysCudaTableCoarseRat = boys::detail::kRatACoeffs.data();
extern const void* const kQcxBoysCudaTableFar = boys::detail::kScaledFarCoeffs.data();
extern const void* const kQcxBoysCudaTableNarrowCheb = boys::detail::kNarrowACoeffs.data();
extern const void* const kQcxBoysCudaTableNarrowMono = boys::detail::kNarrowAMonoCoeffs.data();
extern const void* const kQcxBoysCudaTableNarrowRatA = boys::detail::kNarrowRatACoeffs.data();
extern const void* const kQcxBoysCudaTableNarrowRatB = boys::detail::kNarrowRatBCoeffs.data();
extern const void* const kQcxBoysCudaTableUniformCheb = boys::detail::kFlatCoeffs.data();
extern const void* const kQcxBoysCudaTableUniformChebTransposed =
    boys::detail::kFlatTransposedCoeffs.data();
extern const void* const kQcxBoysCudaTableUniformMono = boys::detail::kFlatMonoCoeffs.data();
extern const void* const kQcxBoysCudaTableUniformMonoTransposed =
    boys::detail::kFlatTransposedMonoCoeffs.data();
extern const void* const kQcxBoysCudaTableUniformRat = boys::detail::kFlatRatCoeffs.data();
extern const void* const kQcxBoysCudaTableF32CoarseCheb = boys::detail::f32::kCoeffs.data();
extern const void* const kQcxBoysCudaTableF32CoarseMono = boys::detail::f32::kMonoCoeffs.data();
extern const void* const kQcxBoysCudaTableF32CoarseRat = boys::detail::f32::kRatACoeffs.data();
extern const void* const kQcxBoysCudaTableF32NarrowCheb =
    boys::detail::f32::kNarrowACoeffsF32.data();
extern const void* const kQcxBoysCudaTableF32NarrowMono =
    boys::detail::f32::kNarrowAMonoCoeffsF32.data();
extern const void* const kQcxBoysCudaTableF32NarrowRatA =
    boys::detail::f32::kNarrowRatACoeffsF32.data();
extern const void* const kQcxBoysCudaTableF32NarrowRatB =
    boys::detail::f32::kNarrowRatBCoeffsF32.data();
extern const void* const kQcxBoysCudaTableF32UniformCheb = boys::detail::f32::kFlatCoeffsF32.data();
extern const void* const kQcxBoysCudaTableF32UniformMono =
    boys::detail::f32::kFlatMonoCoeffsF32.data();
extern const void* const kQcxBoysCudaTableF32UniformRat =
    boys::detail::f32::kFlatRatCoeffsF32.data();
