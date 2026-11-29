// The Boys coefficient tables' definition anchor.
//
// boys/boys_coefficients.hpp declares the stored tables `extern const` and
// names the generated header that defines each one. The option probe is the
// unit that includes those headers in the library's own build, and qcx does
// not compile the probe, so nothing in this image defines `kFlatCoeffs` while
// `BoysFitGranularities` reads its extent at run time. An optimized build
// folds that read away; a Debug build carries it and fails at link.
//
// One odr-use is enough. `kFlatCoeffs.data()` makes this unit emit the inline
// definition its header carries, and the archive pulls this member when the
// library unit's reference is resolved. Baseline code: it belongs to no tier.
//
// Remove this unit when the boys revision qcx pins defines the table in a
// unit qcx compiles.

#include "boys/boys_coefficients_d_uniform_cheb.hpp"

namespace {

[[maybe_unused]] const double* const kFlatCoeffsAnchor = boys::detail::kFlatCoeffs.data();

} // namespace
