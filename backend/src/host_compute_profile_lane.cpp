// The baseline home of the host FMA-lane estimator's function-pointer entry.
//
// The AVX2 tier unit passes its two lane bodies here instead of instantiating
// the estimator template itself: the template carries <chrono> and the
// standard-library timing bodies, and a Debug build emits those as weak symbols
// inside the AVX2 object. Compiled here, at the baseline, they are the
// baseline's bodies and the tier object carries only its own lanes.

#include "host_compute_profile_lane.hpp"

#include "host_compute_profile_detail.hpp"

namespace qcx::backend::internal {

FmaLaneReading EstimateFmaLanePointers(int fp32Lanes,
                                       int fp64Lanes,
                                       void (*runFp32)(int),
                                       void (*runFp64)(int)) noexcept {
    return EstimateFmaLane(fp32Lanes, fp64Lanes, runFp32, runFp64);
}

} // namespace qcx::backend::internal
