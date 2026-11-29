// The host compute-profile probe's AVX2 lane dispatch.
//
// The measurement body is integrals/isa_avx2/host_compute_profile_simd_avx2.cpp,
// compiled at the AVX2 tier in a directory of its own. A dispatch build
// compiles this unit at the baseline while the image still carries the lane,
// so the entry answers for the IMAGE and the machine together:
// QcxIsaCarriesAvx2 is 1 where the build carries the lane (QCX_ISA=avx2 and a
// dispatch build) and 0 at QCX_ISA=baseline, where the lane is not linked.
// QcxIsaAvx2Fma - this unit's own flags - is the wrong half in a dispatch
// build, where every caller is baseline while the image still carries both.
//
// A build that does not carry the lane returns the scalar reference lane's own
// reading: a measurement of this machine, made by the lane the build does
// have, rather than a fabricated 8-lane against 4-lane ratio.

#include "host_compute_profile_detail.hpp"

// The build states whether the image carries the vector arm: 1 at
// QCX_ISA=avx2 and in a dispatch build, 0 at QCX_ISA=baseline. It is a build
// statement rather than a derivation from this unit's flags, because a
// dispatch build compiles every first-party unit at the baseline while the
// image still carries both tiers. A build that does not state it is refused
// here rather than compiled silently as the baseline.
#if !defined(QcxIsaCarriesAvx2)
#error "QcxIsaCarriesAvx2 is undefined: the build must state the tier this image carries"
#endif

namespace qcx::backend::internal {

#if QcxIsaCarriesAvx2

// The AVX2 lane's body (integrals/isa_avx2/host_compute_profile_simd_avx2.cpp).
FmaLaneReading MeasureFmaLaneAvx2Kernel() noexcept;

#endif

FmaLaneReading MeasureFmaLaneAvx2() noexcept {
#if QcxIsaCarriesAvx2
    return MeasureFmaLaneAvx2Kernel();
#else
    // No AVX2 lane is in this image, so there is no 8-lane against 4-lane pair
    // to time. The scalar lane's own reading is the honest answer: it is a
    // measurement of this machine, made by the lane this build does have.
    return MeasureFmaLaneScalar();
#endif
}

} // namespace qcx::backend::internal
