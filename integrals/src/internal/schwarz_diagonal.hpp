#pragma once

// The diagonal Schwarz sweep over an already-built pair store: the shared
// body of ComputeSchwarzBounds' chunk loop and the direct J/K builder's
// kernel bound for an attenuated exchange kernel.

#include "internal/md_batch.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"

#include <cstddef>
#include <limits>
#include <vector>

namespace qcx::integrals::internal {

/// The upward inflation applied to a combined-kernel Schwarz bound: 64 ulp
/// covers the rounding of the majorant diagonal evaluation below.
inline constexpr double kCombinedSchwarzBoundInflation =
    1.0 + 64.0 * std::numeric_limits<double>::epsilon();

/// Evaluates the diagonal (ab|ab) quartet of every listed pair through the
/// fp64 batch pipeline with \p kernel (null is pure Coulomb) and writes
/// Q_ab = sqrt(max diagonal) into \p bounds at the pair's canonical index.
/// For a combined Coulomb-plus-erf kernel K = A/r + B erf(w r)/r inside the
/// admitted cone the bound is computed from the pointwise majorant
/// M/r with M = max(A, A + B) (A >= 0, A + B >= 0 makes M/r >= K(r) for
/// every r, and every channel's rounding rides under the positive M/r
/// diagonal), inflated by kCombinedSchwarzBoundInflation; a cancellation
/// between channels can therefore never under-bound the true diagonal.
/// \param pairList The shell/pair list.
/// \param store The pair data store (the listed pairs' transforms built).
/// \param pairIndices The canonical pair indices to sweep.
/// \param kernel The interaction kernel, or null for pure Coulomb.
/// \param maxBatchBytes The per-class batch cap for the sweep.
/// \param bounds The per-pair output vector (sized by the caller).
/// \returns Success, or an Error from batch assembly or the batch run.
qcx::Result<void> ComputeDiagonalSchwarzBounds(const ShellPairList& pairList,
                                               const std::vector<MdPairData>& store,
                                               const std::vector<std::size_t>& pairIndices,
                                               const TwoElectronKernel* kernel,
                                               std::size_t maxBatchBytes,
                                               std::vector<double>& bounds);

} // namespace qcx::integrals::internal
