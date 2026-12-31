#pragma once

/// \file
/// The paired response operator seam: the data a response at a reference
/// state needs, the rotation space its vectors live in, and the operator
/// interface the solvers apply.
///
/// The interface is a seam for the consumers (orbital-Hessian solves for
/// Hessians and polarisabilities, the Tamm-Dancoff and RPA excitation
/// problems, the spin-coupled stability and excited-gradient problems): a
/// consumer asks for one of the three combinations of the orbital-rotation
/// blocks, `(A + B)`, `(A - B)` or `A`, on a batch of trial vectors, and the
/// operator answers with the same combination applied to every trial in one
/// pass. The operator currently served is the closed-shell singlet `(A + B)`
/// action; the other combinations and couplings are the declared interface
/// for later consumers and are refused by the current operator.

#include "qcx/error.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/response/response_gradient.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace qcx::response {

/// \ingroup qcx-response
/// Which combination of the orbital-rotation blocks is applied.
enum class ResponseSymmetry : std::uint8_t {
    kPlus = 0, ///< (A + B): real (time-even) perturbations.
    kMinus = 1, ///< (A - B): imaginary (time-odd) perturbations.
    kTamm = 2, ///< A alone: Tamm-Dancoff excitations.
};

/// \ingroup qcx-response
/// How the alpha and beta rotations are coupled.
enum class SpinCoupling : std::uint8_t {
    kSinglet = 0, ///< Closed-shell reference, singlet-adapted rotations.
    kTriplet = 1, ///< Closed-shell reference, triplet-adapted rotations.
    kUnrestricted = 2, ///< Separate alpha and beta rotations.
    kSpinFlip = 3, ///< Alpha-to-beta rotations on a high-spin reference.
};

/// \ingroup qcx-response
/// The exact exchange the response builds: c_x K[1/r] + c_lr K[erf(omega r)/r].
///
/// The physical cone is SR = c_x in [0, 1] and LR = c_x + c_lr in [0, 1],
/// both finite; a nonzero long-range part requires a positive finite omega and
/// is built as the weighted combined kernel. The full-range fraction c_x is
/// the functional's ExchangeFraction.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExactExchangeSplit {
    double fullRange = 1.0; ///< c_x, the full-range exact-exchange fraction.
    double longRange = 0.0; ///< c_lr, the long-range fraction; nonzero requires omega > 0.
    double omega = 0.0; ///< Range-separation parameter omega, bohr^-1.
};

/// Checks an exact-exchange split against the physical cone: finite parts,
/// SR = fullRange and LR = fullRange + longRange both in [0, 1], and omega > 0
/// when longRange is nonzero.
/// \param exchange The split to validate.
/// \returns Success, or kInvalidArgument naming the violated condition.
/// \ingroup qcx-response
inline qcx::Result<void> ValidateExactExchangeSplit(const ExactExchangeSplit& exchange) {
    if (!std::isfinite(exchange.fullRange) || !std::isfinite(exchange.longRange) ||
        !std::isfinite(exchange.omega))
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "the exact-exchange fractions and omega must be finite"});
    }

    const double shortRange = exchange.fullRange;
    const double longRangeTotal = exchange.fullRange + exchange.longRange;

    if (!(shortRange >= 0.0 && shortRange <= 1.0) ||
        !(longRangeTotal >= 0.0 && longRangeTotal <= 1.0))
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "the exact-exchange fractions must lie in [0, 1]: "
                                          "fullRange and fullRange + longRange"});
    }

    if (exchange.longRange != 0.0 && !(exchange.omega > 0.0))
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "a range-separated exact-exchange part needs omega > 0"});
    }

    return {};
}

/// \ingroup qcx-response
/// One spin's orbitals and Fock blocks: the data A and B are built from.
///
/// The blocks are full Fock blocks in this spin's MO basis, not orbital
/// energies: the reference orbitals need not diagonalise F, so the operator's
/// diagonal term is the full F_aa and F_ii and the off-diagonal blocks enter
/// the action directly.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct SpinBlocks {
    Eigen::MatrixXd occupied; ///< C_occ, n x o (active occupied orbitals only).
    Eigen::MatrixXd virtuals; ///< C_vir, n x v.
    Eigen::MatrixXd fockOcc; ///< F_oo in this spin's MO basis, o x o.
    Eigen::MatrixXd fockVir; ///< F_vv in this spin's MO basis, v x v.
};

/// \ingroup qcx-response
/// The reference a paired operator acts at.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ResponseReference {
    SpinBlocks alpha; ///< Alpha (or the closed-shell spatial) blocks.
    std::optional<SpinBlocks> beta; ///< Beta; empty for a closed-shell reference.
    Eigen::MatrixXd densityAlpha; ///< The alpha AO density, n x n.
    Eigen::MatrixXd densityBeta; ///< The beta AO density, n x n.
    ExactExchangeSplit exchange; ///< The exact-exchange split the functional requires.
    double stationarityResidual = 0.0; ///< The reference's occupied-virtual residual, Hartree.
    ResponseReferenceIdentity identity; ///< The identity digest of the reference state.
};

/// \ingroup qcx-response
/// The space of orbital rotations a response vector lives in.
///
/// Vector layout, occupied-major inside each block:
///   - kSinglet and kTriplet: index `i * virtualAlpha + a`, the active occupied
///     orbitals (the lowest `frozenCore` excluded) times the virtuals.
///   - kUnrestricted: the alpha block (active occupied alpha x virtual alpha)
///     first, then the beta block (active occupied beta x virtual beta).
///   - kSpinFlip: index `i * virtualBeta + a`, the active alpha-occupied
///     orbitals times the beta virtuals.
///
/// A frozen core is reserved for excitation spaces (kTamm, and the RPA
/// pair); the current closed-shell singlet operator refuses a nonzero one
/// along with every coupling other than kSinglet.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct RotationSpace {
    std::size_t occupiedAlpha = 0; ///< Alpha occupied orbitals, frozen ones included.
    std::size_t virtualAlpha = 0; ///< Alpha virtual orbitals.
    std::size_t occupiedBeta = 0; ///< Beta occupied orbitals; ignored by kSinglet/kTriplet.
    std::size_t virtualBeta = 0; ///< Beta virtual orbitals; ignored by kSinglet/kTriplet.
    SpinCoupling coupling = SpinCoupling::kSinglet; ///< The spin coupling.
    std::size_t frozenCore = 0; ///< Lowest occupied orbitals excluded from the space.
    /// The irreducible representation the space is restricted to: a row of the
    /// computational (Abelian) group's character table. Unset for the full space.
    std::optional<int> irrep;
    /// The active rotation indices into the full flattened layout, in
    /// increasing order, when the space is restricted to one symmetry block;
    /// empty means every pair is active. The full layout is the one described
    /// above for the coupling: `i * virtualAlpha + a` for kSinglet and
    /// kTriplet, the alpha and beta blocks concatenated for kUnrestricted,
    /// and `i * virtualBeta + a` for kSpinFlip. When present, a trial vector
    /// holds the listed entries in this order and the dimension is the list's
    /// size. An irrep-restricted space without the list is refused by the
    /// operator.
    std::vector<std::size_t> activeIndices;

    /// \returns The flattened vector dimension of the space.
    [[nodiscard]] std::size_t Dimension() const noexcept {
        const std::size_t activeAlpha = occupiedAlpha > frozenCore ? occupiedAlpha - frozenCore : 0;
        std::size_t full = 0;

        switch (coupling)
        {
        case SpinCoupling::kSinglet:
        case SpinCoupling::kTriplet:
            full = activeAlpha * virtualAlpha;
            break;
        case SpinCoupling::kUnrestricted: {
            const std::size_t activeBeta =
                occupiedBeta > frozenCore ? occupiedBeta - frozenCore : 0;
            full = activeAlpha * virtualAlpha + activeBeta * virtualBeta;
            break;
        }

        case SpinCoupling::kSpinFlip:
            full = activeAlpha * virtualBeta;
            break;
        }

        return activeIndices.empty() ? full : activeIndices.size();
    }

    /// \returns The full flattened dimension before any active-index
    /// restriction.
    [[nodiscard]] std::size_t FullDimension() const noexcept {
        const std::size_t activeAlpha = occupiedAlpha > frozenCore ? occupiedAlpha - frozenCore : 0;

        switch (coupling)
        {
        case SpinCoupling::kSinglet:
        case SpinCoupling::kTriplet:
            return activeAlpha * virtualAlpha;
        case SpinCoupling::kUnrestricted: {
            const std::size_t activeBeta =
                occupiedBeta > frozenCore ? occupiedBeta - frozenCore : 0;
            return activeAlpha * virtualAlpha + activeBeta * virtualBeta;
        }

        case SpinCoupling::kSpinFlip:
            return activeAlpha * virtualBeta;
        }

        return 0;
    }
};

/// \ingroup qcx-response
/// Counted work of one batched application.
///
/// `builderCalls` is the number of two-electron builder calls the application
/// made (one is the target for a batch), `quartetPasses` the integral walk's
/// passes over its quartets, `kernelCalls` the exchange-correlation kernel
/// applications, and `gridPasses` their grid walks. `jk` carries the
/// two-electron build's own counters.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct PairedApplyStats {
    std::size_t builderCalls = 0; ///< Two-electron builder calls; one is the target.
    std::size_t densities = 0; ///< AO densities passed to the builder.
    std::size_t quartetPasses = 0; ///< Walks over the builder's quartet list.
    std::size_t kernelCalls = 0; ///< Exchange-correlation kernel applications.
    std::size_t gridPasses = 0; ///< Walks over the grid blocks.
    integrals::JkManyStats jk; ///< The two-electron build's counters.
};

/// \ingroup qcx-response
/// The interface every paired response operator implements.
///
/// A solver sees only this: the rotation space it works in, the batched
/// application of one of the three block combinations, and the diagonal
/// preconditioner `F_aa - F_ii`. The action on a trial vector is never
/// assembled into a dense matrix by a consumer; the operator may answer it by
/// direct integral builds and grid walks.
class PairedResponseOperator {
public:
    virtual ~PairedResponseOperator() = default;

    /// \returns The rotation space the operator acts in.
    [[nodiscard]] virtual const RotationSpace& Space() const noexcept = 0;

    /// Applies the requested combination to every trial vector in one batch.
    /// \param symmetry The block combination to apply.
    /// \param trial The trial vectors, Space().Dimension() entries each.
    /// \param sigma Output, one entry per trial; each is resized to
    /// Space().Dimension() and overwritten with the action on the matching
    /// trial.
    /// \returns The counted work, or the operator's error: an unsupported
    /// combination is a named refusal, never a zero answer.
    [[nodiscard]] virtual qcx::Result<PairedApplyStats> ApplyMany(
        ResponseSymmetry symmetry,
        std::span<const std::vector<double>> trial,
        std::span<std::vector<double>> sigma) const = 0;

    /// The diagonal preconditioner of the requested combination, flattened in
    /// the space's own layout: the Fock-block difference `F_aa - F_ii`.
    /// \param symmetry The block combination (the diagonal is the same for the
    /// three combinations).
    /// \returns The diagonal, Space().Dimension() entries, or an error.
    [[nodiscard]] virtual qcx::Result<std::vector<double>> Diagonal(
        ResponseSymmetry symmetry) const = 0;
};

} // namespace qcx::response
