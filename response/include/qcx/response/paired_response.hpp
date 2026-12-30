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
/// A nonzero long-range part is refused until a long-range exchange builder
/// exists; the full-range fraction c_x is the functional's ExchangeFraction.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExactExchangeSplit {
    double fullRange = 1.0; ///< c_x, the full-range exact-exchange fraction.
    double longRange = 0.0; ///< c_lr, the long-range fraction; nonzero is refused.
    double omega = 0.0; ///< Range-separation parameter omega, bohr^-1.
};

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
    /// Optional symmetry block label for each trial-vector component, in the
    /// same active layout and of length Dimension(); components with different
    /// labels are decoupled blocks of the operator. Empty when the block
    /// partition is unknown. The excitation solver seeds deterministic
    /// directions in every declared block that the diagonal guesses do not
    /// fully cover (all uncovered coordinate units for small blocks, otherwise
    /// a dense probe) and keeps each declared block's lowest Ritz root in the
    /// convergence and correction set, so a symmetry-blocked low root cannot
    /// hide behind the diagonal guess count.
    std::vector<int> blockLabels;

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

    /// Applies the `(A + B)` action to the plus trials and the `(A - B)`
    /// action to the minus trials in one request.
    ///
    /// The default implementation calls ApplyMany twice and sums the counted
    /// work; an operator whose two-electron builder batches the two symmetries
    /// overrides it to issue one builder call for the combined request.
    /// \param plusTrial The trial vectors for ResponseSymmetry::kPlus.
    /// \param plusSigma Output, one entry per plus trial.
    /// \param minusTrial The trial vectors for ResponseSymmetry::kMinus.
    /// \param minusSigma Output, one entry per minus trial.
    /// \returns The counted work summed over both actions, or the first
    /// action's error.
    [[nodiscard]] virtual qcx::Result<PairedApplyStats> ApplyPairMany(
        std::span<const std::vector<double>> plusTrial,
        std::span<std::vector<double>> plusSigma,
        std::span<const std::vector<double>> minusTrial,
        std::span<std::vector<double>> minusSigma) const {
        auto plus = ApplyMany(ResponseSymmetry::kPlus, plusTrial, plusSigma);

        if (!plus.has_value())
        {
            return std::unexpected(plus.error());
        }

        auto minus = ApplyMany(ResponseSymmetry::kMinus, minusTrial, minusSigma);

        if (!minus.has_value())
        {
            return std::unexpected(minus.error());
        }

        PairedApplyStats total = *plus;
        total.builderCalls += minus->builderCalls;
        total.densities += minus->densities;
        total.quartetPasses += minus->quartetPasses;
        total.kernelCalls += minus->kernelCalls;
        total.gridPasses += minus->gridPasses;
        total.jk.densities += minus->jk.densities;
        total.jk.parts += minus->jk.parts;
        total.jk.candidateQuartets += minus->jk.candidateQuartets;
        total.jk.partQuartets.insert(total.jk.partQuartets.end(),
                                     minus->jk.partQuartets.begin(),
                                     minus->jk.partQuartets.end());
        total.jk.unionQuartets += minus->jk.unionQuartets;
        total.jk.quartetPasses += minus->jk.quartetPasses;
        total.jk.quartetsEvaluated += minus->jk.quartetsEvaluated;
        total.jk.batches += minus->jk.batches;
        total.jk.blockVisits += minus->jk.blockVisits;
        total.jk.certifiedLaneDemoted =
            total.jk.certifiedLaneDemoted || minus->jk.certifiedLaneDemoted;
        return total;
    }

    /// The diagonal preconditioner of the requested combination, flattened in
    /// the space's own layout: the Fock-block difference `F_aa - F_ii`.
    /// \param symmetry The block combination (the diagonal is the same for the
    /// three combinations).
    /// \returns The diagonal, Space().Dimension() entries, or an error.
    [[nodiscard]] virtual qcx::Result<std::vector<double>> Diagonal(
        ResponseSymmetry symmetry) const = 0;
};

} // namespace qcx::response
