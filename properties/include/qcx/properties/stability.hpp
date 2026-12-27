#pragma once

/// \file
/// Orbital-Hessian stability analysis: the lowest eigenvalue of a paired
/// response operator at a converged closed-shell or unrestricted reference.
///
/// The lowest eigenvalue of the real orbital Hessian `(A + B)` and, for the
/// time-odd rotations, `(A - B)` tells whether a reference is a minimum of the
/// energy in its orbital-rotation space. A negative eigenvalue is an
/// instability: the RHF -> UHF triplet channel on stretched H2 is the
/// canonical example. The eigenvalue problem is solved by a block Davidson
/// iteration (`response::SolveLowestEigenpairs`) whose operator applications
/// go through the paired response operator in the requested spin coupling.

#include "qcx/error.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/response/paired_response.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <optional>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::scf {
struct ScfGradientReference;
struct SpinGradientReference;
} // namespace qcx::scf

namespace qcx::properties {

/// Stability-analysis settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-properties
struct StabilityOptions {
    /// The two-electron settings for the reference Fock rebuild and the
    /// response operator.
    integrals::EriDenseOptions eri;
    /// Exchange-correlation settings; empty is Hartree-Fock.
    std::optional<TotalGradientXcOptions> xc;
    /// Stationarity gate on the rebuilt reference Fock residual.
    double stationarityTolerance = 1e-7;
    /// Eigenpair residual tolerance.
    double eigenvalueTolerance = 1e-8;
    /// Davidson iteration budget.
    std::size_t maxIterations = 100;
    /// Davidson subspace dimension cap before a restart keeps the lowest Ritz
    /// vectors.
    std::size_t maxSubspace = 64;
    /// Initial unit guesses on the lowest diagonal entries.
    std::size_t initialGuessCount = 8;
};

/// The lowest eigenpair of one stability channel and the counted work.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-properties
struct StabilityResult {
    /// The analyzed spin coupling.
    qcx::response::SpinCoupling coupling = qcx::response::SpinCoupling::kSinglet;
    /// The analyzed Hessian combination (`kPlus` or `kMinus`).
    qcx::response::ResponseSymmetry symmetry = qcx::response::ResponseSymmetry::kPlus;
    /// The lowest eigenvalue of the channel's orbital Hessian, Hartree.
    double lowestEigenvalue = 0.0;
    /// The corresponding normalized eigenvector in the rotation-space layout.
    Eigen::VectorXd lowestEigenvector;
    /// Residual norm `||A v - lambda v||` at convergence.
    double residual = 0.0;
    /// Davidson iterations taken.
    std::size_t iterations = 0;
    /// Two-electron builder calls counted in the solve.
    std::size_t builderCalls = 0;
    /// Trial densities built in the solve.
    std::size_t densities = 0;
    /// XC kernel calls counted in the solve.
    std::size_t kernelCalls = 0;
    /// Grid passes made by the kernel calls.
    std::size_t gridPasses = 0;

    /// \returns True when the lowest eigenvalue is non-negative.
    [[nodiscard]] bool Stable() const noexcept {
        return lowestEigenvalue >= 0.0;
    }
};

/// Computes the lowest eigenvalue of a stability channel at a converged
/// spin-resolved reference.
///
/// The coupling selects the rotation space: `kSinglet` or `kTriplet` on a
/// closed-shell reference (the singlet- and triplet-adapted real orbital
/// Hessians), and `kUnrestricted` (the spin-resolved alpha/beta Hessian, also
/// accepted on a closed-shell reference). The reference needs at least one
/// beta electron (0 < numBeta <= numAlpha < numBasis); an all-alpha
/// unrestricted reference with an empty beta occupied block (numBeta = 0) is
/// refused by name (`properties.empty-beta-block`). `kSpinFlip` and `kTamm`
/// are refused by the paired operator's `response.combination-unserved`
/// refusal. The
/// symmetry selects `kPlus` for `(A + B)` (real stability) or `kMinus` for
/// `(A - B)` (time-odd stability).
/// \param molecule The molecule, coordinates in Bohr.
/// \param basisSet The basis set.
/// \param reference The converged spin-resolved reference.
/// \param coupling The spin coupling of the analyzed rotation space.
/// \param symmetry Which Hessian combination to diagonalize.
/// \param options The two-electron, exchange-correlation, gate and Davidson
/// settings.
/// \returns The lowest eigenpair and counted work, or an Error.
/// \ingroup qcx-properties
qcx::Result<StabilityResult> AnalyzeStability(const qcx::molecule::Molecule& molecule,
                                              const qcx::basisset::BasisSet& basisSet,
                                              const qcx::scf::SpinGradientReference& reference,
                                              qcx::response::SpinCoupling coupling,
                                              qcx::response::ResponseSymmetry symmetry,
                                              const StabilityOptions& options = {});

/// Computes the lowest eigenvalue of a stability channel at a converged
/// closed-shell reference (viewed by spin).
/// \param molecule The molecule, coordinates in Bohr.
/// \param basisSet The basis set.
/// \param reference The converged RHF or RKS reference.
/// \param coupling The spin coupling of the analyzed rotation space.
/// \param symmetry Which Hessian combination to diagonalize.
/// \param options The two-electron, exchange-correlation, gate and Davidson
/// settings.
/// \returns The lowest eigenpair and counted work, or an Error.
/// \ingroup qcx-properties
qcx::Result<StabilityResult> AnalyzeStability(const qcx::molecule::Molecule& molecule,
                                              const qcx::basisset::BasisSet& basisSet,
                                              const qcx::scf::ScfGradientReference& reference,
                                              qcx::response::SpinCoupling coupling,
                                              qcx::response::ResponseSymmetry symmetry,
                                              const StabilityOptions& options = {});

} // namespace qcx::properties
