#pragma once

/// \file
/// Excited states at a converged closed-shell or unrestricted reference:
/// Tamm-Dancoff (CIS for Hartree-Fock, TDA for Kohn-Sham) and random phase
/// approximation (TDHF/TDDFT) excitation energies, the excitation vectors,
/// and the transition properties of every state (length and velocity
/// transition dipoles, oscillator strengths, natural transition orbitals,
/// `<S^2>` and dominant-pair labels).
///
/// A closed-shell reference (RHF or RKS) serves the singlet-adapted and
/// triplet-adapted channels (`SpinCoupling::kSinglet` and `kTriplet`) as well
/// as the unrestricted channel. An unrestricted reference (UHF or UKS)
/// serves the unrestricted channel only; one solve gives the spin-mixed
/// states and each Tamm-Dancoff state's `<S^2>` is recorded. The excitation
/// method selects the Tamm-Dancoff approximation (`ExcitationMethod::kTda`)
/// or the random phase approximation (`ExcitationMethod::kRpa`). A
/// restricted open-shell reference is refused by name
/// (`properties.excitation-restricted-open-shell`), and spin-flip rotations
/// are refused by the paired operator (`response.combination-unserved`).

#include "qcx/error.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/response/excitation_solver.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/response/transition_properties.hpp"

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

namespace qcx::scf {
struct ScfGradientReference;
struct SpinGradientReference;
} // namespace qcx::scf

namespace qcx::properties {

/// \ingroup qcx-properties
/// The excited-state settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitedStatesOptions {
    /// The two-electron settings of the reference Fock builder and the
    /// response operator.
    integrals::EriDenseOptions eri;
    /// The exchange-correlation settings; empty is Hartree-Fock.
    std::optional<TotalGradientXcOptions> xc;
    /// Stationarity gate on the rebuilt reference Fock residual.
    double stationarityTolerance = 1e-7;
    /// The excitation method: Tamm-Dancoff or random phase approximation.
    response::ExcitationMethod method = response::ExcitationMethod::kTda;
    /// Number of roots wanted.
    std::size_t roots = 5;
    /// Extra roots carried in the subspace to protect the wanted ones.
    std::size_t guardRoots = 3;
    /// The excitation solver's residual and energy-change tolerances
    /// (Hartree), its iteration budget and its subspace cap.
    double residualTolerance = 1e-6;
    double energyTolerance = 1e-8;
    std::size_t maxIterations = 100;
    std::size_t maxSubspace = 120;
    /// Whether the transition properties are computed for every state.
    bool transitionProperties = true;
};

/// \ingroup qcx-properties
/// One excited state of the computed spectrum.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitedStateRecord {
    /// Excitation energy, Hartree.
    double energy = 0.0;
    /// The X amplitudes in the rotation space's layout.
    std::vector<double> x;
    /// The Y amplitudes; empty for the Tamm-Dancoff method.
    std::vector<double> y;
    /// Residual norm at convergence, Hartree.
    double residual = 0.0;
    /// The transition properties; empty (all zero, no pairs) when
    /// transitionProperties is false.
    response::TransitionProperties transition;
    /// The state's irrep label in the Abelian subgroup the computational
    /// group reduces to ("A1", "B2", ...); empty when symmetry is not
    /// available or the dominant pairs do not determine one irrep.
    std::string irrepLabel;
    /// The Abelian subgroup the irrep label is stated in (for example
    /// "C2v"); empty when irrepLabel is empty.
    std::string irrepSubgroup;
};

/// \ingroup qcx-properties
/// The excited-state spectrum and its counted work.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitedStatesResult {
    /// The converged states, ascending in energy.
    std::vector<ExcitedStateRecord> states;
    /// The excitation method the spectrum was solved with.
    response::ExcitationMethod method = response::ExcitationMethod::kTda;
    /// The spin coupling the spectrum was solved in.
    response::SpinCoupling coupling = response::SpinCoupling::kSinglet;
    /// Davidson iterations taken.
    std::size_t iterations = 0;
    /// The initial guess count and the dropped correction count.
    std::size_t guesses = 0;
    std::size_t droppedVectors = 0;
    /// The reference's `max|2 F_ai|` at the rebuilt Fock.
    double stationarityResidual = 0.0;
    /// The counted operator work: two-electron builder calls, densities,
    /// exchange-correlation kernel applications and grid passes.
    std::size_t builderCalls = 0;
    std::size_t densities = 0;
    std::size_t kernelCalls = 0;
    std::size_t gridPasses = 0;
};

/// \ingroup qcx-properties
/// Computes the lowest Tamm-Dancoff or random phase approximation excitations
/// at a converged closed-shell reference.
///
/// The reference is the closed-shell RHF or RKS state; the coupling selects
/// the spin-adapted singlet (`kSinglet`) or triplet (`kTriplet`) channel, or
/// the unrestricted channel (`kUnrestricted`, the spin-orbital states with
/// the two spin blocks of the closed-shell reference); the method selects
/// the Tamm-Dancoff approximation (`kTda`) or the random phase approximation
/// (`kRpa`). `kSpinFlip` is refused by the paired operator. A non-stationary
/// reference is refused by name (`properties.response-reference-not-stationary`).
/// \param molecule The reference molecule, coordinates in Bohr.
/// \param basisSet The basis the reference was run in.
/// \param reference The converged closed-shell reference.
/// \param coupling The spin coupling of the excitation space.
/// \param options The two-electron, exchange-correlation, stationarity and
/// solver settings.
/// \returns The spectrum and its counted work, or an Error: the reference
/// validation and stationarity refusals, the grid engine's and the paired
/// operator's refusals, `response.reference-unstable`,
/// `response.excitation-not-converged`, and the transition properties'
/// shape and energy errors.
qcx::Result<ExcitedStatesResult> ComputeExcitedStates(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    qcx::response::SpinCoupling coupling,
    const ExcitedStatesOptions& options = {});

/// \ingroup qcx-properties
/// Computes the lowest Tamm-Dancoff or random phase approximation excitations
/// at a converged spin-resolved reference.
///
/// An unrestricted reference (UHF or UKS) is solved in the unrestricted
/// coupling; the closed-shell singlet and triplet couplings need one spatial
/// orbital set and are refused (`response.combination-unserved`). A
/// closed-shell reference viewed by spin accepts the same couplings as the
/// closed-shell overload. A restricted open-shell reference is refused by
/// name (`properties.excitation-restricted-open-shell`), and an all-alpha
/// unrestricted reference with an empty beta occupied block is refused
/// (`properties.empty-beta-block`). Each Tamm-Dancoff state's `<S^2>` is
/// recorded; an unrestricted RPA state carries Y amplitudes and leaves
/// `spinSquaredComputed` false.
/// \param molecule The reference molecule, coordinates in Bohr.
/// \param basisSet The basis the reference was run in.
/// \param reference The converged spin-resolved reference.
/// \param coupling The spin coupling of the excitation space.
/// \param options The two-electron, exchange-correlation, stationarity and
/// solver settings.
/// \returns The spectrum and its counted work, or an Error.
qcx::Result<ExcitedStatesResult> ComputeExcitedStates(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    qcx::response::SpinCoupling coupling,
    const ExcitedStatesOptions& options = {});

} // namespace qcx::properties
