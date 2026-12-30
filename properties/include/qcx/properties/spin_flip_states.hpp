#pragma once

/// \file
/// Spin-flip Tamm-Dancoff states of a high-spin reference.
///
/// A diradical, a broken bond or a conical intersection with the ground state
/// has a low-spin state no single determinant describes, while its high-spin
/// neighbour is one determinant. The spin-flip method takes that high-spin
/// state as the reference and reaches the low-spin states by moving one alpha
/// electron into a beta orbital. The ground state is then one of the roots,
/// on the same footing as the excited ones.

#include "qcx/error.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/properties/response_route.hpp"
#include "qcx/response/excitation_solver.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/response/transition_properties.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::properties {

/// \ingroup qcx-properties
/// The spin-flip settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct SpinFlipOptions {
    /// The two-electron settings of the reference Fock and the operator.
    integrals::EriDenseOptions eri;
    /// The exchange-correlation settings; empty is Hartree-Fock. The
    /// functional must contain exact exchange.
    std::optional<TotalGradientXcOptions> xc;
    /// Stationarity gate on the rebuilt reference Fock, Hartree.
    double stationarityTolerance = 1e-7;
    /// The method. Only kTda is served.
    response::ExcitationMethod method = response::ExcitationMethod::kTda;
    /// Roots wanted, counted from the lowest, which is usually the low-spin
    /// ground state.
    std::size_t roots = 4;
    /// Alpha occupied orbitals kept out of the rotations, lowest first.
    std::size_t frozenCore = 0;
    /// Extra roots the solver carries.
    std::size_t guardRoots = 3;
    double residualTolerance = 1e-6; ///< Residual norm per root, Hartree.
    double energyTolerance = 1e-8; ///< Energy change per root, Hartree.
    std::size_t maxIterations = 100; ///< Solver iterations.
    std::size_t maxSubspace = 120; ///< Subspace cap before a restart.
    double degenerateTolerance = 1e-8; ///< Energy spread of a degenerate shell, Hartree.
    /// Largest distance of <S^2> from a value S(S + 1) for which a state gets
    /// a spin label.
    double spinLabelTolerance = 0.2;
    /// The builders of the response and the place of its trial vectors. The
    /// Coulomb family serves the reference Fock alone.
    ResponseRouteOptions route;
};

/// \ingroup qcx-properties
/// One spin-flip state.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct SpinFlipState {
    double energy = 0.0; ///< Energy relative to the reference, Hartree; may be negative.
    double relativeEnergy = 0.0; ///< Energy above the lowest computed root, Hartree.
    double totalEnergy = 0.0; ///< The reference's total energy plus energy, Hartree.
    std::vector<double> x; ///< Amplitudes in the rotation space's layout, normalised.
    double residual = 0.0; ///< Residual norm, Hartree.
    double spinSquared = 0.0; ///< Exact <S^2> of the state the amplitudes define.
    /// 2S + 1 of the nearest spin state when <S^2> lies within the label
    /// tolerance of it; empty for a mixed state.
    std::optional<int> multiplicity;
    /// Natural transition orbitals of the flip: holes are alpha orbitals,
    /// particles are beta orbitals.
    response::NaturalTransitionOrbitals nto;
    /// Pairs with weight at least 0.1, descending. The occupied index counts
    /// all alpha occupied orbitals, the virtual index the beta virtual ones;
    /// the spin entry is the hole's and is always 0.
    std::vector<response::DominantPair> dominantPairs;
    std::string irrepLabel; ///< Irrep of the state's wavefunction; empty when undetermined.
    std::string irrepSubgroup; ///< The Abelian group of the label.
    std::optional<std::size_t> degenerateGroupId; ///< Shell of a degenerate root.
    bool completedByDegeneracy = false; ///< Added to complete a degenerate shell.
    /// Electronic transition dipole from the lowest computed root, atomic
    /// units, electron charge -1. Zero for the lowest root itself.
    Eigen::Vector3d transitionDipole = Eigen::Vector3d::Zero();
    /// (2/3) relativeEnergy |transitionDipole|^2.
    double oscillatorStrength = 0.0;
};

/// \ingroup qcx-properties
/// A spin-flip spectrum with its counted work.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct SpinFlipResult {
    std::vector<SpinFlipState> states; ///< Ascending in energy.
    response::RotationSpace space; ///< The space the amplitudes live in.
    std::vector<response::DegenerateRootGroup> degenerateGroups; ///< Degenerate shells.
    std::size_t iterations = 0; ///< Solver iterations.
    double stationarityResidual = 0.0; ///< Of the rebuilt reference Fock, Hartree.
    double referenceSpinSquared = 0.0; ///< <S^2> of the reference determinant.
    std::size_t builderCalls = 0; ///< Exchange builds of the solve.
    std::size_t densities = 0; ///< Transition densities contracted.
    ResponseRouteRecord route; ///< The builder families, their work and the vectors' traffic.
};

/// \ingroup qcx-properties
/// Computes the lowest spin-flip states.
///
/// The reference is a converged high-spin ROHF, UHF, ROKS or UKS state with at
/// least two unpaired electrons. A closed shell and a doublet are refused: a
/// flip on them leads to states of the reference's own spin manifold, not to
/// lower spin.
/// \param molecule The molecule at the reference's multiplicity.
/// \param basisSet The basis of the reference.
/// \param reference The converged reference.
/// \param options The settings.
/// \returns The states, or an Error: `properties.spin-flip-reference-spin`,
/// `response.spin-flip-tamm-dancoff-only`, `response.spin-flip-pure-functional`,
/// `properties.response-reference-not-stationary`, the solver's refusals, or
/// kInvalidArgument for unusable settings.
[[nodiscard]] qcx::Result<SpinFlipResult> ComputeSpinFlipStates(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const SpinFlipOptions& options = {});

} // namespace qcx::properties
