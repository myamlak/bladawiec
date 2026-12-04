#pragma once

/// \file
/// The converged SCF state a total gradient differentiates, resolved by spin,
/// and the Lagrangian that carries the orbitals' coordinate response.
///
/// One shape covers the four open-shell methods and the closed shell: a
/// determinant (or the restricted open-shell pair of determinants) is the
/// pair of spin densities `D_alpha = C_alpha,occ C_alpha,occ^T` and
/// `D_beta = C_beta,occ C_beta,occ^T`, and its energy is
///
///     E = Tr(D_t h) + 1/2 Tr(D_t J[D_t]) - c_HF 1/2 sum_s Tr(D_s K[D_s])
///         + E_xc[D_alpha, D_beta] + E_nuc,      D_t = D_alpha + D_beta.
///
/// At a reference stationary in every rotation its orbitals may make, the
/// orbitals' response to a displaced nucleus enters the gradient only through
/// the orthonormality constraint, as `-Tr(W dS/dR)` with
///
///     W = sum_s D_s F_s D_s
///
/// [Pople1979; Helgaker2000]. For a restricted closed shell (`D_s = D/2`,
/// `F_s = F`) that is `1/2 D F D`; for an unrestricted reference it is each
/// spin's `C_s,occ eps_s C_s,occ^T`; and for a restricted open-shell one,
/// whose shared orbitals are stationary when the Roothaan blocks
/// `(F_alpha + F_beta)_dv`, `(F_alpha)_sv` and `(F_beta)_ds` vanish, the
/// blocks `W` reads are exactly the ones those conditions leave, so the same
/// sum is the restricted open-shell Lagrangian. No coupling operator between
/// the spins and no response solve is needed for any of them.

#include "qcx/error.hpp"
#include "qcx/scf/gradient_reference.hpp"
#include "qcx/scf/rhf.hpp"
#include "qcx/scf/uhf.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <utility>

namespace qcx::scf {

/// Which orbital constraint the reference's determinant satisfies. It fixes
/// the rotations the stationarity residual is measured over and nothing else:
/// the Lagrangian and the skeleton terms are one formula for all three.
/// \ingroup qcx-scf
enum class SpinReferenceKind : std::uint8_t {
    /// One set of doubly occupied orbitals, `D_alpha = D_beta = D/2`.
    kRestrictedClosedShell,
    /// Independent alpha and beta orbitals.
    kUnrestricted,
    /// One spatial set ordered [closed, open, virtual], alpha occupying the
    /// closed and open blocks and beta the closed block.
    kRestrictedOpenShell,
};

/// The record's word for a reference kind: `"closed_shell"`,
/// `"unrestricted"` or `"restricted_open_shell"`.
/// \param kind The kind.
/// \returns The word.
/// \ingroup qcx-scf
inline const char* SpinReferenceKindName(SpinReferenceKind kind) {
    switch (kind)
    {
    case SpinReferenceKind::kRestrictedClosedShell:
        return "closed_shell";
    case SpinReferenceKind::kUnrestricted:
        return "unrestricted";
    case SpinReferenceKind::kRestrictedOpenShell:
        return "restricted_open_shell";
    }

    return "closed_shell";
}

/// The converged state a total gradient differentiates, by spin.
///
/// Shapes are the AO dimension \c numBasisFunctions. The alpha occupied
/// orbitals are the first \c numAlpha columns of \c coefficientsAlpha and the
/// beta ones the first \c numBeta columns of \c coefficientsBeta; on a
/// restricted reference the two coefficient matrices are the same matrix.
/// Public aggregate: the fields are the API (the aggregate-struct exemption).
/// \ingroup qcx-scf
struct SpinGradientReference {
    SpinReferenceKind kind = SpinReferenceKind::kRestrictedClosedShell; ///< The constraint.
    std::size_t numBasisFunctions = 0; ///< The AO dimension n.
    std::size_t numAlpha = 0; ///< Occupied alpha orbitals.
    std::size_t numBeta = 0; ///< Occupied beta orbitals.
    double totalEnergy = 0.0; ///< Electronic plus nuclear repulsion, Hartree.
    double electronicEnergy = 0.0; ///< The run's electronic energy, Hartree.
    int iterations = 0; ///< The SCF iterations the state cost.
    double achievedEnergyDelta = 0.0; ///< The convergence gate's energy leg at the stop.
    double achievedRmsDensityChange = 0.0; ///< The convergence gate's density leg at the stop.
    /// `<S^2>` of the determinant; empty on a closed-shell reference, where
    /// it is zero by construction and the run computed none.
    std::optional<double> spinSquared;
    Eigen::MatrixXd coefficientsAlpha; ///< Alpha MO coefficients, n x n.
    Eigen::MatrixXd coefficientsBeta; ///< Beta MO coefficients, n x n.
    Eigen::MatrixXd densityAlpha; ///< `D_alpha = C_alpha,occ C_alpha,occ^T`, n x n.
    Eigen::MatrixXd densityBeta; ///< `D_beta = C_beta,occ C_beta,occ^T`, n x n.
    /// The digest of the one-body term list assembled into the Hamiltonian
    /// this state was converged with (OneBodyAssembly::digest); 0 for none.
    std::uint64_t oneBodyTermDigest = 0;

    /// \returns `D_alpha + D_beta`, the spin-summed density.
    Eigen::MatrixXd TotalDensity() const {
        return densityAlpha + densityBeta;
    }
};

/// The rounding bound on `||D_s - C_s,occ C_s,occ^T||_F` the extraction
/// accepts: the same bound the closed-shell extraction applies to its
/// spin-summed density.
/// \ingroup qcx-scf
inline constexpr double kSpinDensityConsistencyTolerance = 1e-8;

/// The bound on `max|C_alpha - C_beta|` a restricted open-shell result must
/// meet: its two channels carry one spatial set, written once per channel.
/// \ingroup qcx-scf
inline constexpr double kRestrictedOrbitalTolerance = 1e-12;

/// Views a validated closed-shell reference by spin: `D_alpha = D_beta = D/2`
/// and one coefficient matrix in both channels. The halving is exact, so the
/// spin-resolved formula reads the closed-shell numbers to the bit.
/// \param reference The closed-shell reference (ExtractGradientReference).
/// \returns The spin-resolved reference of kind kRestrictedClosedShell.
/// \ingroup qcx-scf
inline SpinGradientReference ToSpinGradientReference(const ScfGradientReference& reference) {
    SpinGradientReference spin;
    spin.kind = SpinReferenceKind::kRestrictedClosedShell;
    spin.numBasisFunctions = reference.numBasisFunctions;
    spin.numAlpha = reference.numOccupied;
    spin.numBeta = reference.numOccupied;
    spin.totalEnergy = reference.totalEnergy;
    spin.electronicEnergy = reference.electronicEnergy;
    spin.iterations = reference.iterations;
    spin.achievedEnergyDelta = reference.achievedEnergyDelta;
    spin.achievedRmsDensityChange = reference.achievedRmsDensityChange;
    spin.coefficientsAlpha = reference.coefficients;
    spin.coefficientsBeta = reference.coefficients;
    spin.densityAlpha = 0.5 * reference.density;
    spin.densityBeta = 0.5 * reference.density;
    spin.oneBodyTermDigest = reference.oneBodyTermDigest;
    return spin;
}

/// Extracts the spin-resolved gradient reference from a converged RHF
/// result: ExtractGradientReference's validation, viewed by spin.
/// \param result The RHF result.
/// \param numOccupied The occupied spatial orbitals (electrons / 2).
/// \returns The reference of kind kRestrictedClosedShell, or
/// ExtractGradientReference's refusal.
/// \ingroup qcx-scf
inline qcx::Result<SpinGradientReference> ExtractSpinGradientReference(const HfResult& result,
                                                                       std::size_t numOccupied) {
    auto closed = ExtractGradientReference(result, numOccupied);

    if (!closed.has_value())
    {
        return std::unexpected(closed.error());
    }

    return ToSpinGradientReference(*closed);
}

/// Extracts the spin-resolved gradient reference from a converged
/// unrestricted or restricted open-shell result.
///
/// The two methods share one result type (RohfResult is UhfResult), so the
/// kind is stated by the caller rather than read off an overload. The
/// extraction refuses what a gradient cannot use:
/// - a non-converged result;
/// - a shape mismatch: square n x n coefficients and densities, with n >= 2;
/// - occupied counts outside [0, n], or `numAlpha < numBeta`, or no electron;
/// - a density that is not its channel's occupied-orbital product,
///   `||D_s - C_s,occ C_s,occ^T||_F` above kSpinDensityConsistencyTolerance;
/// - for kRestrictedOpenShell, channels that do not carry one spatial set
///   (`max|C_alpha - C_beta|` above kRestrictedOrbitalTolerance);
/// - kRestrictedClosedShell, which belongs to the HfResult overload.
/// \param result The UHF or ROHF result.
/// \param kind kUnrestricted or kRestrictedOpenShell.
/// \param numAlpha Occupied alpha orbitals.
/// \param numBeta Occupied beta orbitals.
/// \returns The validated reference, or kInvalidArgument naming the refusal.
/// \ingroup qcx-scf
inline qcx::Result<SpinGradientReference> ExtractSpinGradientReference(const UhfResult& result,
                                                                       SpinReferenceKind kind,
                                                                       std::size_t numAlpha,
                                                                       std::size_t numBeta) {
    const auto refuse = [](std::string message) {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "scf: the spin gradient reference " + std::move(message)});
    };

    if (kind == SpinReferenceKind::kRestrictedClosedShell)
    {
        return refuse("of a closed shell is extracted from the restricted result, not from a "
                      "per-spin one");
    }

    if (!result.converged)
    {
        return refuse("must be a converged SCF result; this one reports converged = false after " +
                      std::to_string(result.iterations) +
                      " iterations, so its last iterate is not the energy's stationary point");
    }

    const Eigen::Index basis = result.coefficientsAlpha.rows();

    if (basis < 2 || result.coefficientsAlpha.cols() != basis ||
        result.coefficientsBeta.rows() != basis || result.coefficientsBeta.cols() != basis ||
        result.densityAlpha.rows() != basis || result.densityAlpha.cols() != basis ||
        result.densityBeta.rows() != basis || result.densityBeta.cols() != basis)
    {
        return refuse("needs square n x n coefficients and densities in both channels with "
                      "n >= 2; the result's alpha coefficients are " +
                      std::to_string(result.coefficientsAlpha.rows()) + " x " +
                      std::to_string(result.coefficientsAlpha.cols()));
    }

    const std::size_t n = static_cast<std::size_t>(basis);

    if (numAlpha > n || numBeta > numAlpha || numAlpha == 0)
    {
        return refuse("needs 0 <= numBeta <= numAlpha <= n = " + std::to_string(n) +
                      " with at least one alpha electron; the request states " +
                      std::to_string(numAlpha) + " alpha and " + std::to_string(numBeta) + " beta");
    }

    if (kind == SpinReferenceKind::kRestrictedOpenShell)
    {
        const double spread =
            (result.coefficientsAlpha - result.coefficientsBeta).cwiseAbs().maxCoeff();

        if (spread > kRestrictedOrbitalTolerance)
        {
            return refuse("of a restricted open shell must carry one spatial set in both "
                          "channels; max|C_alpha - C_beta| = " +
                          std::to_string(spread));
        }
    }

    const std::array<std::pair<const Eigen::MatrixXd*, std::size_t>, 2> channels = {
        std::pair{&result.coefficientsAlpha, numAlpha},
        std::pair{&result.coefficientsBeta, numBeta}};
    const std::array<const Eigen::MatrixXd*, 2> densities = {&result.densityAlpha,
                                                             &result.densityBeta};

    for (std::size_t spin = 0; spin < 2; ++spin)
    {
        const Eigen::MatrixXd occupied =
            channels[spin].first->leftCols(static_cast<Eigen::Index>(channels[spin].second));
        const double residual = (occupied * occupied.transpose() - *densities[spin]).norm();

        if (residual > kSpinDensityConsistencyTolerance)
        {
            return refuse(std::string(spin == 0 ? "alpha" : "beta") +
                          " density is not its occupied orbitals' product (||D - C_occ "
                          "C_occ^T||_F = " +
                          std::to_string(residual) +
                          "); the returned density and orbitals describe different states");
        }
    }

    SpinGradientReference reference;
    reference.kind = kind;
    reference.numBasisFunctions = n;
    reference.numAlpha = numAlpha;
    reference.numBeta = numBeta;
    reference.totalEnergy = result.totalEnergy;
    reference.electronicEnergy = result.electronicEnergy;
    reference.iterations = result.iterations;
    reference.achievedEnergyDelta = result.achievedEnergyDelta;
    reference.achievedRmsDensityChange = result.achievedRmsDensityChange;
    reference.spinSquared = result.spinSquared;
    reference.coefficientsAlpha = result.coefficientsAlpha;
    reference.coefficientsBeta = result.coefficientsBeta;
    reference.densityAlpha = result.densityAlpha;
    reference.densityBeta = result.densityBeta;
    return reference;
}

/// Assembles the energy-weighted density `W = sum_s D_s F_s D_s`.
///
/// \p fockAlpha and \p fockBeta are the reference's own spin Focks at its
/// densities, `F_s = h + J[D_t] - c_HF K[D_s] + V_xc,s`. The sum is the
/// Lagrangian of all three kinds at a stationary reference (the file comment
/// gives the block argument), so the caller chooses no formula by kind. On a
/// closed shell, where `D_s = D/2` and `F_s = F`, every product is a power of
/// two times `D F D`, and the result is `1/2 D F D` to the bit.
/// \param reference The spin-resolved reference.
/// \param fockAlpha The alpha Fock, n x n.
/// \param fockBeta The beta Fock, n x n.
/// \returns W, n x n.
/// \pre Both Focks are n x n and symmetric.
/// \ingroup qcx-scf
inline Eigen::MatrixXd AssembleLagrangian(const SpinGradientReference& reference,
                                          const Eigen::MatrixXd& fockAlpha,
                                          const Eigen::MatrixXd& fockBeta) {
    return reference.densityAlpha * fockAlpha * reference.densityAlpha +
           reference.densityBeta * fockBeta * reference.densityBeta;
}

/// The reference's stationarity residual: the largest derivative of the
/// energy with respect to a rotation the reference's orbitals may make, per
/// spin-orbital the rotation moves.
///
/// With `F^s_pq = (C_s^T F_s C_s)_pq`:
/// - kRestrictedClosedShell: `max |2 F_ai|`, the closed-shell gate's own
///   measure;
/// - kUnrestricted: `max_s max |2 F^s_ai|` over each spin's
///   occupied-virtual block;
/// - kRestrictedOpenShell: over the closed-virtual rotations
///   `|F^a_dv + F^b_dv|`, the open-virtual ones `|2 F^a_sv|` and the
///   closed-open ones `|2 F^b_ds|` - each rotation's energy derivative,
///   `2 sum_s (n_ps - n_qs) F^s_qp`, divided by the number of spin-orbitals
///   it moves, so that a closed shell read as either restricted kind gives
///   the closed-shell number.
///
/// \param reference The spin-resolved reference.
/// \param fockAlpha The alpha Fock, n x n.
/// \param fockBeta The beta Fock, n x n.
/// \returns The residual, Hartree.
/// \ingroup qcx-scf
inline double SpinStationarityResidual(const SpinGradientReference& reference,
                                       const Eigen::MatrixXd& fockAlpha,
                                       const Eigen::MatrixXd& fockBeta) {
    const Eigen::Index n = static_cast<Eigen::Index>(reference.numBasisFunctions);
    const Eigen::Index alpha = static_cast<Eigen::Index>(reference.numAlpha);
    const Eigen::Index beta = static_cast<Eigen::Index>(reference.numBeta);
    const Eigen::MatrixXd moAlpha =
        reference.coefficientsAlpha.transpose() * fockAlpha * reference.coefficientsAlpha;
    const Eigen::MatrixXd moBeta =
        reference.coefficientsBeta.transpose() * fockBeta * reference.coefficientsBeta;
    double residual = 0.0;

    if (reference.kind == SpinReferenceKind::kRestrictedOpenShell)
    {
        for (Eigen::Index virtualOrbital = alpha; virtualOrbital < n; ++virtualOrbital)
        {
            for (Eigen::Index closed = 0; closed < beta; ++closed)
            {
                residual = std::max(
                    residual,
                    std::abs(moAlpha(virtualOrbital, closed) + moBeta(virtualOrbital, closed)));
            }

            for (Eigen::Index open = beta; open < alpha; ++open)
            {
                residual = std::max(residual, std::abs(2.0 * moAlpha(virtualOrbital, open)));
            }
        }

        for (Eigen::Index open = beta; open < alpha; ++open)
        {
            for (Eigen::Index closed = 0; closed < beta; ++closed)
            {
                residual = std::max(residual, std::abs(2.0 * moBeta(open, closed)));
            }
        }

        return residual;
    }

    for (Eigen::Index virtualOrbital = alpha; virtualOrbital < n; ++virtualOrbital)
    {
        for (Eigen::Index occupied = 0; occupied < alpha; ++occupied)
        {
            residual = std::max(residual, std::abs(2.0 * moAlpha(virtualOrbital, occupied)));
        }
    }

    for (Eigen::Index virtualOrbital = beta; virtualOrbital < n; ++virtualOrbital)
    {
        for (Eigen::Index occupied = 0; occupied < beta; ++occupied)
        {
            residual = std::max(residual, std::abs(2.0 * moBeta(virtualOrbital, occupied)));
        }
    }

    return residual;
}

} // namespace qcx::scf
