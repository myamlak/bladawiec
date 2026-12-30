#pragma once

/// \file
/// The analytic nuclear gradient of an excited state.
///
/// The excitation energy is not stationary in the orbitals, so its derivative
/// needs their response to the displacement. One linear equation replaces the
/// 3N responses: the Lagrangian
///
///     L = w[X, Y, C] + sum_ia Z_ia F_ia - Tr W (C^T S C - 1)
///
/// is made stationary in every variable, and dw/dR is its explicit derivative
/// at fixed X, Y, C, Z, W. With per-spin AO densities
///
///     P = T + Z   relaxed difference density,
///     S = sym  C_occ (X + Y) C_vir^T,
///     A = anti C_occ (X - Y) C_vir^T,
///
/// the explicit derivative is
///
///     Tr P h^R + (P|D)^R + (S|S)^R - c [ (P,D)_K^R + (S,S)_K^R + (A,A)_K^R ]
///     - Tr W S^R
///
/// with the two-electron contractions in the exact weights of
/// integrals::TwoElectronDensityPair. S and A go through the walk as separate
/// pairs: their cross terms vanish, and a transition density is neither.
///
/// A Kohn-Sham reference adds the derivative of
///
///     d/dt E_xc[D + t P] + d2/dt2 E_xc[D + t S]   at t = 0
///
/// at fixed D, P and S, with the motion of the grid points and weights
/// (grid::EvaluateXcTransitionDensity), and c is the functional's fraction of
/// exact exchange.
///
/// Tamm-Dancoff states are the case Y = 0. Everything is spin-resolved, so
/// closed-shell singlets and triplets (X_beta = +-X_alpha) and unrestricted
/// states take one path.

#include "qcx/error.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/properties/excited_states.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <optional>
#include <string_view>
#include <vector>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::properties {

/// \ingroup qcx-properties
/// The excited-state gradient settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitedGradientOptions {
    /// The settings of the ground-state gradient, which is part of the total:
    /// the two-electron settings, the functional, the dispersion correction
    /// and the gates. The excitation part reads the same `eri`, `xc`,
    /// `useDensityScreening` and `stationarityTolerance`.
    TotalGradientOptions ground;
    /// Residual norm at which the Z-vector equation has converged.
    double zVectorTolerance = 1e-9;
    /// Iteration budget of the Z-vector equation.
    std::size_t zVectorIterations = 100;
    /// Smallest distance, Hartree, to the neighbouring computed roots. A
    /// degenerate state has no gradient of its own: its energy is one of the
    /// eigenvalues of a matrix whose eigenvectors turn with the displacement.
    double minimumRootGap = 1e-5;
    /// Largest accepted difference between the excitation energy the
    /// derivative walks rebuild and the state's own, Hartree.
    double energyTolerance = 1e-6;
};

/// \ingroup qcx-properties
/// The excitation energy's derivative, term by term, Hartree/Bohr, 3N entries.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitedGradientTerms {
    Eigen::VectorXd oneElectron; ///< Tr P h^R.
    Eigen::VectorXd coulomb; ///< The Coulomb pairs.
    Eigen::VectorXd exchange; ///< The exchange pairs times -c.
    Eigen::VectorXd exchangeCorrelation; ///< The functional on the moving grid; zero without one.
    /// The part of exchangeCorrelation from the motion of the quadrature
    /// weights.
    Eigen::VectorXd gridWeights;
    Eigen::VectorXd energyWeighted; ///< -Tr W S^R.
};

/// \ingroup qcx-properties
/// An excited state's gradient and one-particle properties.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitedStateGradient {
    std::size_t root = 0; ///< Zero-based root index.
    double excitationEnergy = 0.0; ///< The state's excitation energy, Hartree.
    double totalEnergy = 0.0; ///< Ground-state total energy plus excitationEnergy, Hartree.
    Eigen::VectorXd gradient; ///< Total gradient of the excited state.
    Eigen::VectorXd groundGradient; ///< Ground-state part.
    Eigen::VectorXd excitationGradient; ///< Derivative of the excitation energy.
    ExcitedGradientTerms terms; ///< The parts of excitationGradient.
    /// P_sigma in the AO basis: excited-state density minus ground-state
    /// density, orbital response included. Traceless with the overlap.
    Eigen::MatrixXd relaxedDifferenceAlpha;
    Eigen::MatrixXd relaxedDifferenceBeta; ///< The beta part.
    /// T_sigma in the AO basis: the same without orbital response.
    Eigen::MatrixXd unrelaxedDifferenceAlpha;
    Eigen::MatrixXd unrelaxedDifferenceBeta; ///< The beta part.
    Eigen::Vector3d groundDipole = Eigen::Vector3d::Zero(); ///< Ground state, atomic units.
    /// Dipole moment of the excited state from the relaxed density: the
    /// derivative of its energy with respect to a field, atomic units.
    Eigen::Vector3d relaxedDipole = Eigen::Vector3d::Zero();
    Eigen::Vector3d unrelaxedDipole = Eigen::Vector3d::Zero(); ///< From T instead of P.
    double reconstructedEnergy = 0.0; ///< Excitation energy rebuilt by the walks, Hartree.
    /// Largest difference between the two triangles of the Lagrangian's
    /// orbital derivative after the Z-vector solve, Hartree: zero when every
    /// orbital rotation is stationary.
    double lagrangianAsymmetry = 0.0;
    std::size_t zVectorIterations = 0; ///< Iterations of the Z-vector solve.
    double zVectorResidual = 0.0; ///< Its final residual norm.
    std::size_t builderCalls = 0; ///< Many-density J/K builds.
};

/// \ingroup qcx-properties
/// Whether a functional has everything the gradient reads: second and third
/// derivatives in all its variables, and no long-range exchange. It costs
/// nothing, so a run can ask it before the SCF.
/// \param functional A functional name of excgrid.
/// \returns Success, `properties.excited-gradient-functional-unserved`, or
/// kInvalidArgument for an unknown name.
[[nodiscard]] qcx::Result<void> CheckExcitedGradientFunctional(std::string_view functional);

/// \ingroup qcx-properties
/// Computes the gradient of one state of a spectrum.
///
/// The spectrum must come from ComputeExcitedStates on this molecule, basis
/// and reference; its recorded identity is checked. Closed-shell singlet and
/// triplet spectra and unrestricted ones are served, by the Tamm-Dancoff
/// method and the random phase approximation. For an accurate gradient solve
/// the spectrum tightly: the error of the gradient is of first order in the
/// amplitudes' residual.
/// \param molecule The molecule.
/// \param basisSet The basis set.
/// \param reference The converged reference.
/// \param spectrum The spectrum.
/// \param root The zero-based index of the state.
/// \param options The settings.
/// \returns The gradient, or an Error: `properties.excited-gradient-reference-mismatch`,
/// `properties.excited-gradient-degenerate-root`,
/// `properties.excited-gradient-functional-unserved`,
/// `properties.excited-gradient-one-body-terms`, the ground-state gradient's
/// refusals, `response.cphf-stagnated`, or kInvalidArgument for a root outside
/// the spectrum and for an energy the walks do not reproduce.
[[nodiscard]] qcx::Result<ExcitedStateGradient> ComputeExcitedStateGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const ExcitedStatesResult& spectrum,
    std::size_t root,
    const ExcitedGradientOptions& options = {});

/// \ingroup qcx-properties
/// One geometry's spectrum, as the state matching reads it. Nothing is owned.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct SpectrumPoint {
    const qcx::molecule::Molecule* molecule = nullptr; ///< The geometry.
    const qcx::scf::SpinGradientReference* reference = nullptr; ///< Its reference.
    const ExcitedStatesResult* spectrum = nullptr; ///< Its spectrum.
};

/// \ingroup qcx-properties
/// The state of a new geometry that continues a state of an old one.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitedStateMatch {
    std::size_t root = 0; ///< Zero-based root in the new spectrum.
    double overlap = 0.0; ///< |overlap| of the two states, at most one.
    std::vector<double> overlaps; ///< |overlap| with every state of the new spectrum.
};

/// \ingroup qcx-properties
/// Finds the state that continues another one after a small displacement.
///
/// Roots are ordered by energy, so a state changes its number where two states
/// cross. The states are compared through their transition densities in the
/// symmetrically orthogonalised basis of each geometry, S^(1/2) P S^(1/2);
/// this neglects the change of the atomic orbitals themselves and suits the
/// steps of an optimisation or of a finite difference, not distant geometries.
/// \param basisSet The basis set of both geometries.
/// \param from The old geometry.
/// \param root The zero-based state of the old spectrum.
/// \param to The new geometry.
/// \param minimumOverlap Smallest accepted overlap.
/// \returns The match, `properties.excited-state-match-ambiguous` when no state
/// reaches the minimum, or kInvalidArgument for spectra that cannot be
/// compared.
[[nodiscard]] qcx::Result<ExcitedStateMatch> MatchExcitedState(
    const qcx::basisset::BasisSet& basisSet,
    const SpectrumPoint& from,
    std::size_t root,
    const SpectrumPoint& to,
    double minimumOverlap = 0.7);

} // namespace qcx::properties
