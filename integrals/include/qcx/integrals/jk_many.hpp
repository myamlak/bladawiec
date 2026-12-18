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

/// What one many-density build counted. "One pass" reads off these:
/// quartetsEvaluated == unionQuartets, and quartetPasses == 1.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct JkManyStats {
    std::size_t densities = 0; ///< Requests in the call.
    std::size_t parts = 0; ///< Screened (request, J-or-K) parts: one screen each.
    std::size_t candidateQuartets = 0; ///< The Schwarz neighbor list's quartets (per screen).
    /// Per part, the quartets its own density-weighted screen kept, in part
    /// order (request order; J before K within a request).
    std::vector<std::size_t> partQuartets;
    std::size_t unionQuartets = 0; ///< Distinct quartets over all parts.
    std::size_t quartetPasses = 0; ///< Cursor walks over the union (1 when any part is non-empty).
    std::size_t quartetsEvaluated = 0; ///< Integral blocks evaluated (assembled).
    std::size_t batches = 0; ///< Class batches the single walk emitted.
    std::size_t blockVisits = 0; ///< Kernel contractions: one per (quartet, part that kept it).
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

/// One density of a device-resident many-density J/K build
/// (BuildJkMany(GpuJkFockBuilder&, std::span<const JkRequestDevice>)).
///
/// Mirrors JkRequest with a device tensor: the matrices stay device-resident
/// and the result is a device tensor, so no result matrix crosses the bus.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct JkRequestDevice {
    /// The device density, n x n. Not owned: it must outlive the call.
    const qcx::memory::Tensor<double, 2, qcx::backend::CudaTag>* density = nullptr;
    /// The asserted symmetry (checked; the symmetry fixes the exchange
    /// contraction, and an antisymmetric density's J is the exact zero).
    DensitySymmetry symmetry = DensitySymmetry::kSymmetric;
    /// Whether J(P) is wanted.
    bool coulomb = true;
    /// Whether K(P) is wanted.
    bool exchange = true;
};

/// One device many-density build's matrices, indexed by request position;
/// each slot is engaged exactly when its request asked for that matrix.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct JkResultDevice {
    /// J(P) per request, in request order.
    std::vector<std::optional<qcx::memory::Tensor<double, 2, qcx::backend::CudaTag>>> j;
    /// K(P) per request, in request order.
    std::vector<std::optional<qcx::memory::Tensor<double, 2, qcx::backend::CudaTag>>> k;
    /// The call's counters (same meaning as JkManyStats).
    JkManyStats stats;
};

} // namespace qcx::integrals
