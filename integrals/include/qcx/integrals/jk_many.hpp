#pragma once

/// \file
/// The many-density J/K request and its result (DirectJkFockBuilder::BuildJkMany).
///
/// One call contracts ONE screened quartet pass against k densities: each
/// request names its density, the density's symmetry, and which of J and K it
/// wants. The integrals are evaluated once per quartet of the union of the
/// requests' screened lists and contracted into every request whose own
/// screen kept that quartet, so each request's J and K are the ones a
/// one-density call of the same request produces, and the counters carried
/// by the result say how many quartets were evaluated - which is how "one
/// pass" is asserted, not by a clock.
///
/// Conventions (the direct builder's): for a density P,
///   J(P)_mn = sum_ls (mn|ls) P_ls,   K(P)_mn = sum_ls (ml|ns) P_ls,
/// so the closed-shell Fock matrix of BuildFock is H + 2J(rho) - K(rho).
/// Real AO densities only: a Hermitian density is a symmetric one here.

#include "qcx/backend/tags.hpp"
#include "qcx/memory/tensor.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

namespace qcx::integrals {

/// The symmetry a request asserts for its density. The assertion is checked
/// (BuildJkMany refuses a density that does not hold it), and it decides the
/// contraction: a symmetric density takes the BuildFock kernel unchanged, a
/// non-symmetric one the general exchange kernel that reads both
/// orientations of every density block.
/// \ingroup qcx-integrals
enum class DensitySymmetry : std::uint8_t {
    kSymmetric = 0, ///< P = P^T (the SCF densities; Hermitian for real P).
    kAntisymmetric = 1, ///< P = -P^T (imaginary/magnetic response); J(P) = 0 exactly.
    kAsymmetric = 2, ///< No relation (transition densities, non-Hermitian response).
};

/// One density of a many-density J/K build.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct JkRequest {
    /// The density, n x n, host-canonical. Not owned: it must outlive the call.
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>* density = nullptr;
    /// The asserted symmetry (checked).
    DensitySymmetry symmetry = DensitySymmetry::kSymmetric;
    /// Whether J(P) is wanted.
    bool coulomb = true;
    /// Whether K(P) is wanted.
    bool exchange = true;
};

/// One request's matrices: each engaged exactly when the request asked for it.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct JkMatrices {
    /// J(P), n x n.
    std::optional<qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>> coulomb;
    /// K(P), n x n.
    std::optional<qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>> exchange;
};

/// What one many-density build counted. With the null or pure Coulomb
/// exchange kernel, "one pass" reads off these: quartetsEvaluated ==
/// unionQuartets, and quartetPasses == 1. With a combined Coulomb-plus-erf
/// exchange kernel and any J part, the call runs two walks (Coulomb for J,
/// the combined kernel for K, each on its own Schwarz pair bounds): the
/// scalar counters are the two walks' sums and partQuartets stays in request
/// order (J before K within a request); K-only calls still run one walk.
///
/// Under a distributed build (an execution context with more than one rank)
/// the screening counters (densities, parts, candidateQuartets, partQuartets,
/// unionQuartets, quartetPasses) are the replicated full-call values on every
/// rank, while the contraction-side counters (quartetsEvaluated, batches,
/// blockVisits) describe this rank's slice of the single walk: their sum over
/// the ranks is the serial call's value, every union quartet evaluated by
/// exactly one rank.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct JkManyStats {
    std::size_t densities = 0; ///< Requests in the call.
    /// The exchange kernel fingerprint the call ran (TwoElectronKernel::
    /// Fingerprint); zero when no exchange kernel was passed.
    std::uint64_t exchangeKernelFingerprint = 0;
    /// Canonical pairs in the Coulomb Schwarz bound table (kernel walk only).
    std::size_t coulombPairBoundCount = 0;
    /// Canonical pairs in the combined-kernel Q^K Schwarz bound table.
    std::size_t exchangePairBoundCount = 0;
    std::size_t parts = 0; ///< Screened (request, J-or-K) parts: one screen each.
    /// The density parts requesting J: one per J part built, so
    /// coulombParts + exchangeParts == parts. An antisymmetric density's J is
    /// exact zero and builds no part. Parts, not builder calls.
    std::size_t coulombParts = 0;
    /// The density parts requesting K: one per exchange part built. Parts, not
    /// builder calls (one BuildJkMany call can build many parts).
    std::size_t exchangeParts = 0;
    std::size_t candidateQuartets = 0; ///< The Schwarz neighbor list's quartets (per screen).
    /// Per part, the quartets its own density-weighted screen kept, in part
    /// order (request order; J before K within a request).
    std::vector<std::size_t> partQuartets;
    /// Per part, the LinK walk's loop visits (loop terminating tests
    /// included); zero for parts screened by the neighbor list or the exact
    /// reference. Parallel to partQuartets.
    std::vector<std::size_t> partWalkVisits;
    /// Per part, the LinK walk's emitted tuples before the dedupe; zero for
    /// non-LinK parts. Parallel to partQuartets.
    std::vector<std::size_t> partWalkEmitted;
    /// The number of exchange parts screened by the LinK walk.
    std::size_t linkParts = 0;
    std::size_t unionQuartets = 0; ///< Distinct quartets over all parts.
    std::size_t quartetPasses = 0; ///< Cursor walks over the union (1 when any part is non-empty).
    std::size_t quartetsEvaluated = 0; ///< Integral blocks evaluated (assembled).
    std::size_t batches = 0; ///< Class batches the single walk emitted.
    std::size_t blockVisits = 0; ///< Kernel contractions: one per (quartet, part that kept it).
    /// The attenuated kernel walk's distinct canonical pairs in the union
    /// (zero on the pure path).
    std::size_t significantPairCount = 0;
    /// The attenuated kernel walk's primitive-pair product summed over the
    /// evaluated quartets (zero on the pure path).
    std::size_t primitiveProductSum = 0;
    /// True when the builder's options engage the certified fp32 lane: this
    /// entry runs every quartet in fp64 (the lane's per-quartet routing is a
    /// per-density decision, and the union pass evaluates each quartet once).
    bool certifiedLaneDemoted = false;
};

/// The result of one many-density build: the matrices in request order and
/// the call's counters.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct JkManyResult {
    std::vector<JkMatrices> matrices; ///< One entry per request, in request order.
    JkManyStats stats; ///< The call's counters.
};

} // namespace qcx::integrals
