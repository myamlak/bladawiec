#pragma once

// The diagonal Schwarz sweep over an already-built pair store: the shared
// body of ComputeSchwarzBounds' chunk loop and the direct J/K builder's
// kernel bound for an attenuated exchange kernel.

#include "internal/md_batch.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"

#include <cstddef>
#include <vector>

namespace qcx::integrals::internal {

/// The upward inflation applied to a combined-kernel Schwarz bound: a
/// practical cover for the rounding of the majorant diagonal evaluation
/// below, not a derived ulp count.
inline constexpr double kSchwarzRelativeInflation = 1e-10;

/// Evaluates the diagonal (ab|ab) quartet of every listed pair through the
/// fp64 batch pipeline with \p kernel (null is pure Coulomb) and writes
/// Q_ab = sqrt(max diagonal) into \p bounds at the pair's canonical index.
/// For a combined Coulomb-plus-erf kernel K = A/r + B erf(w r)/r inside the
/// admitted cone the bound is computed from the majorant M/r with
/// M = max(A, A + B). The Fourier multiplier of K is at most M times that
/// of 1/r, so (f|K|f) <= M (f|1/r|f) for every real density f and the
/// Cauchy-Schwarz inequality holds for the majorant (a pointwise kernel
/// inequality alone does not bound a sign-changing charge distribution).
/// The diagonal is inflated by kSchwarzRelativeInflation; a non-finite
/// diagonal is refused.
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
