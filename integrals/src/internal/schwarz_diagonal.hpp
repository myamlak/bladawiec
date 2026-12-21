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

/// Evaluates the diagonal (ab|ab) quartet of every listed pair through the
/// fp64 batch pipeline with \p kernel (null is pure Coulomb) and writes
/// Q_ab = sqrt(max diagonal) into \p bounds at the pair's canonical index.
/// A combined Coulomb-plus-erf kernel inflates every bound by 64 ulp upward
/// so the bound stays conservative against the dual-channel rounding.
/// \param pairList The shell/pair list.
/// \param store The pair data store (the listed pairs' transforms built).
/// \param pairIndices The canonical pair indices to sweep.
/// \param kernel The interaction kernel, or null for pure Coulomb.
/// \param bounds The per-pair output vector (sized by the caller).
/// \returns Success, or an Error from batch assembly or the batch run.
qcx::Result<void> ComputeDiagonalSchwarzBounds(const ShellPairList& pairList,
                                               const std::vector<MdPairData>& store,
                                               const std::vector<std::size_t>& pairIndices,
                                               const TwoElectronKernel* kernel,
                                               std::vector<double>& bounds);

} // namespace qcx::integrals::internal
