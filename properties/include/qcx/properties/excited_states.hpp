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
#include "qcx/properties/response_route.hpp"
#include "qcx/response/excitation_solver.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/response/transition_properties.hpp"

#include <cstddef>
#include <optional>
#include <span>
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
    /// Extra roots carried in the subspace at a restart to protect the wanted
    /// ones from root flipping, and the number of lookahead roots converged
    /// above the boundary shell under the same tolerances (at least one is
    /// always converged).
    std::size_t guardRoots = 3;
    /// The excitation solver's residual and energy-change tolerances
    /// (Hartree), its iteration budget and its subspace cap.
    double residualTolerance = 1e-6;
    double energyTolerance = 1e-8;
    std::size_t maxIterations = 100;
    std::size_t maxSubspace = 120;
    /// Absolute energy tolerance, Hartree, defining a final degenerate shell
    /// on converged Ritz values by total spread; a requested root cut from a
    /// shell is returned with the whole shell.
    double degenerateTolerance = 1e-8;
    /// Whether the transition properties are computed for every state.
    bool transitionProperties = true;
    /// The builders of the response and the place of its trial vectors.
    ResponseRouteOptions route;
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
    /// The result-level degenerate group this state belongs to, when it lies
    /// in a group of two or more states.
    std::optional<std::size_t> degenerateGroupId;
    /// True when this state was added beyond the requested root count to
    /// complete a degenerate shell cut by that count.
    bool completedByDegeneracy = false;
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
    /// The rotation space the spectrum was solved in.
    response::RotationSpace space;
    /// Davidson iterations taken.
    std::size_t iterations = 0;
    /// The initial guess count and the dropped correction count.
    std::size_t guesses = 0;
    std::size_t droppedVectors = 0;
    /// The requested root count, the returned state count (requested roots
    /// plus completed degenerate partners), and the number of partners added.
    std::size_t rootsRequested = 0;
    std::size_t rootsReturned = 0;
    std::size_t rootsCompleted = 0;
    /// Every multi-state degenerate shell in the returned spectrum.
    std::vector<response::DegenerateRootGroup> degenerateGroups;
    /// True when the returned shell reached the full rotation-space dimension.
    bool reachedRotationSpaceEnd = false;
    /// The reference's `max|2 F_ai|` at the rebuilt Fock.
    double stationarityResidual = 0.0;
    /// The geometry and density the spectrum belongs to; the excited-state
    /// gradient refuses a spectrum of another reference by it.
    response::ResponseReferenceIdentity referenceIdentity;
    /// The counted operator work: two-electron builder calls, densities,
    /// exchange-correlation kernel applications and grid passes.
    std::size_t builderCalls = 0;
    std::size_t densities = 0;
    std::size_t kernelCalls = 0;
    std::size_t gridPasses = 0;
    /// The builder families, their work and the traffic of the trial vectors.
    ResponseRouteRecord route;
};

/// \ingroup qcx-properties
/// The numerical and symmetry settings of the state-averaged NTO average.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct StateAveragedNtoOptions {
    /// Averaged orbital weights below this numerical floor are discarded before
    /// each spectrum is normalized; the 0.12 active-space threshold is a
    /// separate method-level cut applied after this floor.
    double numericalWeightFloor = 1e-12;
    /// Whether the averaged hole and particle densities are block-projected
    /// onto the Abelian orbital-irrep blocks before diagonalization.
    bool blockByIrrep = true;
    /// Whether a selected state set must contain every member of each recorded
    /// degenerate group it intersects.
    bool requireCompleteDegenerateGroups = true;
    /// Relative Frobenius norm removed by the irrep projection above which the
    /// result is refused as a symmetry-leakage diagnostic.
    double symmetryLeakageTolerance = 1e-8;
};

/// \ingroup qcx-properties
/// State-averaged natural transition orbitals of a selected set of states.
/// Each state's spatial transition amplitude is the canonical solver
/// amplitude `M = X` for TDA and `M = X + Y` for RPA, without independent
/// Frobenius normalization. The equal-state averages of `M M^T` (occupied
/// block) and `M^T M` (virtual block) are diagonalized independently, block by
/// block in the Abelian irrep labelling of the active reference orbitals when
/// symmetry and the option allow it, so the returned orbitals keep pure
/// symmetry. The occupied and virtual spectra are normalized separately to
/// sum one and sorted descending; weights below `numericalWeightFloor` are
/// dropped before that normalization. Frozen-core occupied orbitals are
/// excluded from the active spectrum. The occupied and virtual lists are
/// independent spectra, not matched hole-particle column pairs.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct AveragedTransitionOrbitals {
    /// Occupied orbital weights, descending, sum one.
    std::vector<double> occupiedWeights;
    /// Virtual orbital weights, descending, sum one.
    std::vector<double> virtualWeights;
    /// Occupied AO coefficient columns, numBasisFunctions x occupiedWeights.size().
    Eigen::MatrixXd occupied;
    /// Virtual AO coefficient columns, numBasisFunctions x virtualWeights.size().
    Eigen::MatrixXd virtuals;
    /// Irrep label of every occupied column (empty when symmetry was not
    /// available, block projection was disabled, or the orbital's irrep was
    /// undetermined).
    std::vector<std::string> occupiedIrreps;
    /// Irrep label of every virtual column (empty under the same conditions).
    std::vector<std::string> virtualIrreps;
    /// The Abelian subgroup the orbital labels are stated in; empty when no
    /// irrep block projection was applied.
    std::string irrepSubgroup;
    /// Relative Frobenius norm removed from the averaged occupied density by
    /// the irrep projection (zero when no projection was applied).
    double occupiedSymmetryLeakage = 0.0;
    /// Relative Frobenius norm removed from the averaged virtual density by
    /// the irrep projection (zero when no projection was applied).
    double virtualSymmetryLeakage = 0.0;
};

/// \ingroup qcx-properties
/// Averages the natural transition orbitals of a set of states.
///
/// The states must belong to the closed-shell singlet or triplet channel of
/// a closed-shell reference; an open-shell or spin-flip request is refused
/// by name (`properties.averaged-nto-open-shell`). Each state carries its X
/// amplitudes (and optionally Y for RPA) in the rotation space's layout.
/// \param molecule The reference molecule, coordinates in Bohr.
/// \param basisSet The basis the reference was run in.
/// \param reference The converged closed-shell reference.
/// \param space The rotation space of the states.
/// \param states The converged states to average; at least one.
/// \param options The numerical floor, irrep block, completeness and leakage settings.
/// \returns The averaged orbitals and weights, or an Error.
qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const qcx::response::RotationSpace& space,
    std::span<const qcx::response::ExcitedState> states,
    const StateAveragedNtoOptions& options = {});

/// \ingroup qcx-properties
/// Averages the natural transition orbitals of every state in a spectrum.
/// \param molecule The reference molecule, coordinates in Bohr.
/// \param basisSet The basis the reference was run in.
/// \param reference The converged closed-shell reference.
/// \param spectrum The spectrum and the rotation space it was solved in.
/// \param options The numerical floor, irrep block, completeness and leakage settings.
/// \returns The averaged orbitals and weights, or an Error.
qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const ExcitedStatesResult& spectrum,
    const StateAveragedNtoOptions& options = {});

/// \ingroup qcx-properties
/// Averages the natural transition orbitals of an explicitly selected set of
/// states in a spectrum. When `options.requireCompleteDegenerateGroups` is
/// set, a selection intersecting a recorded degenerate group must contain the
/// whole group.
/// \param molecule The reference molecule, coordinates in Bohr.
/// \param basisSet The basis the reference was run in.
/// \param reference The converged closed-shell reference.
/// \param spectrum The spectrum and the rotation space it was solved in.
/// \param stateIndices The zero-based state indices to average; unique,
/// in range.
/// \param options The numerical floor, irrep block and completeness settings.
/// \returns The averaged orbitals and weights, or an Error.
qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const ExcitedStatesResult& spectrum,
    std::span<const std::size_t> stateIndices,
    const StateAveragedNtoOptions& options = {});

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

/// \ingroup qcx-properties
/// Averages the natural transition orbitals of a set of states at a
/// closed-shell reference.
/// \param molecule The reference molecule, coordinates in Bohr.
/// \param basisSet The basis the reference was run in.
/// \param reference The converged closed-shell reference.
/// \param space The rotation space of the states.
/// \param states The converged states to average; at least one.
/// \param options The numerical floor, irrep block, completeness and leakage settings.
/// \returns The averaged orbitals and weights, or an Error.
qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const qcx::response::RotationSpace& space,
    std::span<const qcx::response::ExcitedState> states,
    const StateAveragedNtoOptions& options = {});

/// \ingroup qcx-properties
/// Averages the natural transition orbitals of every state in a spectrum at
/// a closed-shell reference.
/// \param molecule The reference molecule, coordinates in Bohr.
/// \param basisSet The basis the reference was run in.
/// \param reference The converged closed-shell reference.
/// \param spectrum The spectrum and the rotation space it was solved in.
/// \param options The numerical floor, irrep block, completeness and leakage settings.
/// \returns The averaged orbitals and weights, or an Error.
qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const ExcitedStatesResult& spectrum,
    const StateAveragedNtoOptions& options = {});

/// \ingroup qcx-properties
/// Averages the natural transition orbitals of an explicitly selected set of
/// states in a spectrum at a closed-shell reference.
/// \param molecule The reference molecule, coordinates in Bohr.
/// \param basisSet The basis the reference was run in.
/// \param reference The converged closed-shell reference.
/// \param spectrum The spectrum and the rotation space it was solved in.
/// \param stateIndices The zero-based state indices to average; unique,
/// in range.
/// \param options The numerical floor, irrep block and completeness settings.
/// \returns The averaged orbitals and weights, or an Error.
qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const ExcitedStatesResult& spectrum,
    std::span<const std::size_t> stateIndices,
    const StateAveragedNtoOptions& options = {});

} // namespace qcx::properties
