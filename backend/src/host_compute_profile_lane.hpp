#pragma once

// The lean bridge between the host compute-profile probe's AVX2 tier unit and
// the baseline estimator. The tier unit must not include
// host_compute_profile_detail.hpp: that header carries the chrono-based
// estimator and its <algorithm>/<chrono> dependencies, and a Debug build emits
// those standard-library bodies as weak symbols inside the AVX2 object, where
// the tier-object check refuses them. This header carries only the reading and
// one function-pointer entry, whose definition lives in the baseline unit
// host_compute_profile_lane.cpp.

namespace qcx::backend::internal {

/// One host FMA-lane measurement: both precisions' throughput, the ratio
/// between them, and the noise of that ratio. `ok = false` means no usable
/// reading (the caller falls back to the documented unknown profile); every
/// other member is then meaningless.
struct FmaLaneReading {
    double fp32Gflops = 0.0; ///< fp32 FMA throughput (scalar FLOP/s, 1e9).
    double fp64Gflops = 0.0; ///< fp64 FMA throughput (scalar FLOP/s, 1e9).
    double ratio = 1.0; ///< fp32Gflops / fp64Gflops.
    double ratioSpread = 0.0; ///< The per-pair ratios' spread (max - min).
    int pairs = 0; ///< The timed pairs the estimate came from.
    bool ok = false; ///< False when no usable reading was produced.
};

/// The estimator's function-pointer entry, defined in the baseline unit: size
/// each lane's rep budget, take one untimed warmup pair, then the interleaved
/// timed pairs, and return the ratio. The tier unit passes its two lane bodies
/// here and compiles no timing code itself.
/// \param fp32Lanes The fp32 lane width (8 under AVX2, 1 scalar).
/// \param fp64Lanes The fp64 lane width (4 under AVX2, 1 scalar).
/// \param runFp32 The fp32 lane body, taking a rep count.
/// \param runFp64 The fp64 lane body, taking a rep count.
/// \returns The reading; `ok = false` when no usable measurement was made.
FmaLaneReading EstimateFmaLanePointers(int fp32Lanes,
                                       int fp64Lanes,
                                       void (*runFp32)(int),
                                       void (*runFp64)(int)) noexcept;

} // namespace qcx::backend::internal
