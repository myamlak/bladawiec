#pragma once

/// \file
/// The total analytic nuclear gradient at a converged closed-shell reference:
/// the electronic terms, the nuclear repulsion and the dispersion correction,
/// kept apart in the result so a consumer can read each one.
///
/// The electronic gradient is the density's skeleton terms plus the
/// orthonormality term of the energy-weighted density, `dE_elec/dR =
/// dTr(D h)/dR + dE_J/dR - (1/2) dE_K/dR - Tr(W dS/dR)` with
/// `W = 1/2 D F D` for a Hartree-Fock reference [Pople1979], with the
/// exchange carried by the functional's exact-exchange operator - the scalar
/// `c_HF` fraction on a global hybrid, the weighted combined kernel on a
/// range-separated functional - and the exchange-correlation skeleton
/// `dE_xc/dR` added for a restricted Kohn-Sham one (whose `F` is the
/// Kohn-Sham Fock). At a stationary reference the
/// orbitals' response to a displacement enters only through `W`, so no
/// coupled-perturbed equation is solved and no dense two-electron tensor is
/// built. Every derivative integral comes from the integrals module's
/// derivative tier and the reference Fock from its direct builder, the grid
/// term from the grid module's own gradient walk, so this module adds the
/// term algebra and nothing else. The one thing it forms itself is the
/// nuclear-repulsion derivative: `molecule` exposes the repulsion ENERGY and
/// no derivative of it, and the pair sum differentiates in closed form.
///
/// The response state's builder below is a separate public entry: the
/// response module's consumers build their state through it, and the
/// gradient no longer reads one.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/dispersion/dispersion.hpp"
#include "qcx/error.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/response/response_kernel.hpp"
#include "qcx/response/response_solver.hpp"
#include "qcx/response/response_state.hpp"
#include "qcx/scf/gradient_densities.hpp"
#include "qcx/scf/gradient_reference.hpp"
#include "qcx/scf/one_body_term.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace qcx::properties {

/// The total gradient's terms, each a 3N vector in Hartree/Bohr,
/// atom-major: entry `3 * a + d` differentiates with respect to the `d`-th
/// Cartesian component of atom `a`, the ordering the nuclear coordinates use.
///
/// One vector per term rather than a sum and a note, because the failure a
/// gradient assembly can hide is a term that is silently absent: a term that
/// can be read on its own can be checked on its own.
/// Public aggregate: the fields are the API (aggregate-struct exemption, G3).
/// \ingroup qcx-properties
struct TotalGradientTerms {
    /// `d Tr(D h)/dR` at the fixed reference density, `h = T + V`.
    Eigen::VectorXd oneElectron;
    /// `dE_nuc/dR`, the analytic pair sum.
    Eigen::VectorXd nuclearRepulsion;
    /// `dE_J/dR`, `E_J = 1/2 sum D D (uv|ls)`.
    Eigen::VectorXd coulomb;
    /// `-(1/2) c_HF dE_K/dR`, `E_K = 1/2 sum D D (ul|vs)` - the exchange as the
    /// closed-shell energy subtracts it, scaled by the exact-exchange fraction
    /// the functional carries (c_HF = 1 on the Hartree-Fock route).
    Eigen::VectorXd exchange;
    /// `dE_xc/dR` at the fixed reference density, the exchange-correlation
    /// skeleton term. Empty on the Hartree-Fock route, where no functional is
    /// integrated; a reference that integrates one always has it, so an empty
    /// vector means "not a Kohn-Sham calculation", never a computed zero.
    Eigen::VectorXd xc;
    /// The orthonormality term `-Tr(W dS/dR)`, `W = 1/2 D F D` the
    /// energy-weighted density at the reference's own Fock (the Kohn-Sham
    /// Fock on that route). At a stationary reference it equals the solved
    /// orbital response's `Tr(F D(1))`, which it replaces.
    Eigen::VectorXd energyWeighted;
    /// `dE_disp/dR`; empty when no dispersion correction was requested (an
    /// absent term stays absent rather than being a zero that a consumer
    /// could read as a computed one).
    Eigen::VectorXd dispersion;
    /// The one-body terms' gradient (external charges and fields): the
    /// basis-center and Hellmann-Feynman derivatives of Tr(V D) and the
    /// nuclei's classical interaction with the sources. Empty when the run has
    /// no term; their orbital response is inside `energyWeighted`, whose Fock
    /// carries V.
    Eigen::VectorXd oneBody;
};

/// The energies the gradient's terms belong to, in Hartree.
/// Public aggregate: the fields are the API (aggregate-struct exemption, G3).
/// \ingroup qcx-properties
struct TotalGradientEnergies {
    /// The reference's own electronic energy, `1/2 Tr[D (H + F[D])]`, as the
    /// SCF reported it.
    double electronic = 0.0;
    /// The electronic energy the derivative walks' contractions rebuild -
    /// `Tr(DT) + Tr(DV) + E_J - (1/2) c_HF E_K`, plus `E_xc` when a density
    /// functional is integrated. It exists to be compared with `electronic`:
    /// the residual is one of the gates this entry refuses on.
    double reconstructedElectronic = 0.0;
    /// The nuclear repulsion at the reference geometry.
    double nuclearRepulsion = 0.0;
    /// The dispersion correction; zero when none was requested.
    double dispersion = 0.0;
    /// The one-body terms' Tr(V D), already inside `electronic`; zero without terms.
    double oneBodyElectronic = 0.0;
    /// The one-body terms' density-free energy (nuclei in the external
    /// potential); zero without terms.
    double oneBodyConstant = 0.0;
    /// `electronic + nuclearRepulsion + dispersion + oneBodyConstant`.
    double total = 0.0;
};

/// What the underlying walks counted, kept so the cost of a gradient stays
/// readable.
/// Public aggregate: the fields are the API (aggregate-struct exemption, G3).
/// \ingroup qcx-properties
struct TotalGradientCounts {
    /// The one-electron derivative walk's counts.
    integrals::OneElectronGradientCounts oneElectron;
    /// The two-electron skeleton walk's counts.
    integrals::TwoElectronFockDerivativeCounts twoElectron;
};

/// A converged reference's total analytic gradient, term by term.
/// Public aggregate: the fields are the API (aggregate-struct exemption, G3).
/// \ingroup qcx-properties
struct TotalGradient {
    /// The total gradient: the terms summed in the order oneElectron,
    /// nuclearRepulsion, coulomb, exchange, xc (when a density functional is
    /// integrated), energyWeighted, dispersion. It is that sum and not an
    /// independently assembled number, so the decomposition and the total can
    /// never disagree.
    Eigen::VectorXd gradient;
    /// The decomposition.
    TotalGradientTerms terms;
    /// The energies the gradient belongs to.
    TotalGradientEnergies energies;
    /// The walks' counted cost.
    TotalGradientCounts counts;
    /// Atoms in the reference molecule.
    std::size_t atomCount = 0;
    /// Basis functions.
    std::size_t numBasisFunctions = 0;
    /// Occupied spatial orbitals.
    std::size_t numOccupied = 0;
    /// Virtual spatial orbitals; on a spin-resolved reference, the alpha
    /// channel's.
    std::size_t numVirtual = 0;
    /// Occupied beta orbitals of a spin-resolved reference; on the
    /// closed-shell entry, equal to \c numOccupied.
    std::size_t numOccupiedBeta = 0;
    /// The constraint the reference's orbitals satisfy.
    qcx::scf::SpinReferenceKind referenceKind = qcx::scf::SpinReferenceKind::kRestrictedClosedShell;
    /// `<S^2>` of an open-shell reference; empty on a closed shell.
    std::optional<double> spinSquared;
    /// The reference's stationarity measure, `max|2 F_ai|` in the MO basis on
    /// a closed shell, and SpinStationarityResidual's per-spin-orbital
    /// rotation gradient on a spin-resolved reference. The entry refuses when
    /// it exceeds TotalGradientOptions' stationarityTolerance.
    double stationarityResidual = 0.0;
    /// `|reconstructedElectronic - electronic|`. The entry refuses when it
    /// exceeds TotalGradientOptions' energyTolerance.
    double energyResidual = 0.0;
    /// The derivative with respect to the one-body terms' own coordinates (3
    /// per point charge), term by term in list order: the force on the
    /// environment, which a QM/MM driver adds to its own. Empty without terms.
    Eigen::VectorXd externalGradient;
};

/// The exchange-correlation inputs a restricted Kohn-Sham total gradient
/// needs.
///
/// A Kohn-Sham reference's energy carries `E_xc[D]` and its Fock carries the
/// potential `V_xc[D]`. The gradient differentiates both at the reference
/// density, and both have to be formed on the grid the SCF integrated over:
/// a walk that re-derived the grid settings or the screening tolerance would
/// be the derivative of a different energy, and every number in it would
/// still look reasonable. These are therefore the run's own keys, resolved by
/// the caller exactly as the energy path resolved them.
/// Public aggregate: the fields are the API (aggregate-struct exemption, G3).
/// \ingroup qcx-properties
struct TotalGradientXcOptions {
    /// A shipped excgrid functional name (excgrid::FunctionalNames()). The
    /// exact-exchange fraction is read off it, the same way the SCF seam read
    /// it.
    std::string functional;
    /// The grid settings the SCF's engine was created with.
    grid::XcGridSettings grid;
    /// The screening tolerance the energy path passed to the engine: the
    /// potential, the gradient walk and the kernel action all screen at it.
    double screeningTolerance = 0.0;
    /// The batch granularity the energy path was handed. It moves no number
    /// but the summation order; the walk's energy is compared with the energy
    /// path's, so the two walks take it from the same place.
    grid::XcBatchSettings batch;
};

/// Which two-electron energy the gradient differentiates: the one the SCF's
/// Fock builder evaluated. A gradient of a different energy than the one the
/// reference converged is wrong at the size of the difference (the RI fit
/// error, 1e-5 to 1e-4 Hartree/Bohr), and no gate downstream of the terms can
/// tell which energy was meant, so the route is stated, never inferred.
/// \ingroup qcx-properties
enum class TwoElectronGradientRoute : std::uint8_t {
    kExact, ///< Four-index J and K: the direct family (direct, lean).
    kRiJLink, ///< RI-J Coulomb and four-index exchange (`ri_j_link`).
    kRiJk, ///< RI-J Coulomb and RI-K exchange (`ri_jk`, the composed full-RI builder).
};

/// The fitted routes' auxiliary set and the settings the SCF's RI builder
/// used, so the gradient's metric inverse is the energy's.
/// Public aggregate: the fields are the API (aggregate-struct exemption, G3).
/// \ingroup qcx-properties
struct TotalGradientRiOptions {
    /// The auxiliary basis the SCF's builder fitted with. Not owned: it must
    /// outlive the ComputeTotalGradient call.
    const qcx::basisset::BasisSet* auxBasis = nullptr;
    /// The relative floor of the metric's eigen-inverse, the builder's own.
    double metricFloorEpsilon = 1e-10;
};

/// Total-gradient settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption, G3).
/// \ingroup qcx-properties
struct TotalGradientOptions {
    /// The two-electron settings. `accuracy` is the ONE screening preset of
    /// the calculation: the reference Fock's direct builder takes its Schwarz
    /// threshold and the two-electron skeleton walk screens at it. `screen`
    /// turns the builder's density and per-element screening on (off is the
    /// exact contraction), and `maxBatchBytes` caps its batches.
    /// `maxTensorBytes` is not read: the gradient builds no dense tensor.
    integrals::EriDenseOptions eri;
    /// Whether the two-electron skeleton walk screens its quartets. Off is
    /// the exact contraction and costs accordingly.
    bool useDensityScreening = true;
    /// The exchange-correlation correction. Empty is the Hartree-Fock route:
    /// no functional is integrated and `TotalGradientTerms::xc` stays empty.
    /// Present, the reference is a restricted Kohn-Sham one and the entry
    /// evaluates the potential and the exchange-correlation energy on this
    /// grid, reconstructs the Kohn-Sham Fock the energy-weighted density and
    /// the stationarity gate read, and adds the exchange-correlation skeleton
    /// term.
    std::optional<TotalGradientXcOptions> xc;
    /// The dispersion correction to add. Empty adds no term and leaves
    /// `TotalGradientTerms::dispersion` empty. A D4 request takes the
    /// dispersion module's charge-relaxed analytic tier; that entry's
    /// refusals (an uncovered element, a kernel-level refusal) are propagated.
    std::optional<dispersion::ResolvedDispersion> dispersion;
    /// The gate on `max|2 F_ai|`: a reference above it is not a stationary
    /// point of the energy the gradient differentiates, so its gradient is
    /// refused before it is emitted.
    double stationarityTolerance = 1e-6;
    /// The gate on `|E_reconstructed - E_reference|`: the derivative walks'
    /// own energies must agree with the reference's electronic energy.
    double energyTolerance = 1e-8;
    /// The one-body terms the reference was converged with, or null for none.
    /// Their digest must equal the reference's oneBodyTermDigest; otherwise the
    /// entry refuses by name (kRefusalOneBodyTermNotInScf,
    /// kRefusalOneBodyTermMissingFromGradient, kRefusalOneBodyTermMismatch).
    const qcx::scf::OneBodyTermList* oneBodyTerms = nullptr;
    /// The two-electron energy the SCF evaluated. kExact (the default) is the
    /// four-index route this entry has always taken, unchanged; the fitted
    /// routes rebuild the reference Fock with the SCF's own RI builder and
    /// differentiate the fitted terms, and require `ri`.
    TwoElectronGradientRoute route = TwoElectronGradientRoute::kExact;
    /// The fitted routes' auxiliary set and settings; read only when `route`
    /// is not kExact, and refused (kInvalidArgument) when absent there.
    std::optional<TotalGradientRiOptions> ri;
};

/// Refused: a term in the gradient's list that the reference's SCF did not
/// assemble.
inline constexpr std::string_view kRefusalOneBodyTermNotInScf = "gradient.one-body-term-not-in-scf";

/// Refused: a reference converged with terms, differentiated without them.
inline constexpr std::string_view kRefusalOneBodyTermMissingFromGradient =
    "gradient.one-body-term-missing-from-gradient";

/// Refused: both sides carry terms, but not the same ones (parameters or order).
inline constexpr std::string_view kRefusalOneBodyTermMismatch = "gradient.one-body-term-mismatch";

/// The Kohn-Sham half of the reference a response state is built for.
///
/// The Hartree-Fock route reads the Roothaan Fock as the SCF module's
/// evaluator returns it. A restricted Kohn-Sham reference's Fock is
///     `F_KS = (H + J) + V_xc - c_HF ((H + J) - F_RHF)`,
/// whose parenthesised difference is `K/2`, the exchange the functional
/// scales. `BuildResponseState` forms it from the evaluator's Coulomb-only
/// Fock, the potential below and the evaluator's full Fock, so the state's
/// operator reads the matrix the reference was converged against. A functional
/// with `c_HF = 0` needs no exchange at all,
/// and the entry then never builds the full Fock.
///
/// The exchange fraction and the kernel are the two values
/// `ResponseState::Create` takes for a Kohn-Sham operator. This struct carries
/// a scalar fraction, so it serves Hartree-Fock and global-hybrid full-range
/// exact exchange only; a range-separated functional's long-range part is not
/// represented here and must not be passed through it. The state copies the
/// callback but not what it captures, so the caller keeps the grid engine
/// and the kernel action the callback reads alive for as long as the state is
/// used.
/// Public aggregate: the fields are the API (aggregate-struct exemption, G3).
/// \ingroup qcx-properties
struct TotalGradientKohnShamRoute {
    /// The exact-exchange fraction `c_HF` the functional carries, in [0, 1].
    double exchangeFraction = 1.0;
    /// The restricted potential `V = (V_alpha + V_beta) / 2` at the reference
    /// density, `numBasisFunctions x numBasisFunctions`, in the AO order the
    /// reference's matrices use.
    Eigen::MatrixXd potential;
    /// The functional's kernel term for the orbital-Hessian action.
    response::KohnShamKernelTerm kernel;
};

/// Resolves the automatic operator-band policy.
///
/// The dense tensor's a-priori estimate - DenseEriTensorEstimateBytes at the
/// basis' shell-pair count, the same estimate and cap BuildEriTensorGeneral
/// checks before it enumerates anything - chooses the band: kDenseTensor when
/// the estimate is at most eriOptions.maxTensorBytes, kMatrixFree otherwise.
/// The dense band is the faster per-application representation where it fits,
/// so the automatic policy prefers it; the matrix-free band is the one that
/// runs when the tensor cannot be admitted.
/// \param molecule The reference molecule.
/// \param basisSet The basis the reference was run in.
/// \param eriOptions The dense build settings; maxTensorBytes is the active
/// admission cap.
/// \returns kDenseTensor or kMatrixFree, or the shell-pair build's error
/// (kInvalidArgument for an atom without a basis entry, kUnimplemented for a
/// shell beyond the parser cap).
/// \ingroup qcx-properties
qcx::Result<response::ResponseOperatorBand> ResolveOperatorBand(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const integrals::EriDenseOptions& eriOptions = {});

/// Builds a solved-response state. The total-gradient entry no longer solves a
/// response - its orbital term is the energy-weighted `-Tr(W dS/dR)` - so this
/// factory has no library caller: the response matvec benchmark's arms and the
/// gradient tests' independent oracle read it.
///
/// The state owns copies of everything its operator reads, so the heavy work
/// happens here once. The band is kAuto by default: the entry resolves it
/// through ResolveOperatorBand first, so a run whose dense tensor is admitted
/// takes the dense band and a run past the cap takes the matrix-free one. On
/// the dense-tensor band the AO ERI tensor is built through the dense
/// reference builder (admission-capped) and transformed to the MO basis by
/// four quarter-transforms. On the matrix-free band no tensor is built at
/// all: the entry creates a MatrixFreeEriDerivative, whose direct screened
/// Fock engine supplies both the reference Fock and every operator
/// application, and the state holds no n^4 array.
///
/// On either band the AO Fock is evaluated at the reference density by the
/// module that owns the contraction - the SCF module's own evaluator
/// (`EvaluateRhfDensityEnergy` - the Roothaan Fock, not a second integral
/// path) on the dense band, the derivative's builder on the matrix-free one,
/// which runs the same closed-shell algebra - and the screening structure is
/// stamped with the reference geometry's digest.
///
/// On the Kohn-Sham route the evaluator's Fock is not the reference's: the
/// entry rebuilds it from the Coulomb-only Fock, the evaluated potential and,
/// when the functional carries exact exchange, the full Fock, in the algebra
/// TotalGradientKohnShamRoute documents. The rebuilt matrix is what the state
/// owns and what its operator reads.
///
/// The screening structure is at AO-pair granularity, one entry per pair
/// `mu <= nu`, because that is the shape the response state declares. Each
/// AO pair carries the bound of its containing shell pair, which is the
/// shell pair's own maximum over the block - the conservative direction. The
/// state carries and guards these bounds; it does not interpret them.
///
/// The reference is re-validated here for what this entry reads: its arrays
/// must be square and shaped by the same basis-function count the basis set
/// gives, the molecule must be closed shell, and its electron count must be
/// twice the stated occupied count. The state's own factory then refuses a
/// non-converged reference, a density that is not `2 C_occ C_occ^T` for the
/// stated occupied count, an asymmetric Fock, and a screening digest from
/// another geometry.
/// \param molecule The reference molecule, coordinates in Bohr.
/// \param basisSet The basis set the reference was run in.
/// \param reference The converged SCF state to differentiate (scf::
/// ExtractGradientReference).
/// \param eriOptions The dense tensor's build settings, and on the
/// matrix-free band the direct builder's screen and batch settings.
/// \param solverOptions The settings every per-coordinate solver starts with.
/// \param kohnSham The Kohn-Sham route's potential, exchange fraction and
/// kernel term. Absent (the default), the reference's own Fock is the
/// operator's and the state is the Hartree-Fock one; present, the Fock is
/// reconstructed and the state carries the Kohn-Sham operator. The kernel
/// callback's capture must outlive the returned state.
/// \param band Which representation the operator reads its two-electron term
/// from. kAuto (the default) resolves through ResolveOperatorBand; kMatrixFree
/// builds no dense tensor; kDenseTensor is the admission-capped tensor path,
/// kept reachable for the agreement test.
/// \returns The state, or an Error: kInvalidArgument naming the shape, count
/// or consistency refusal; kUnimplemented for a non-closed-shell molecule;
/// the tensor build's own kOutOfMemory or admission refusal (dense band) or
/// the direct builder's refusal (matrix-free band); the response module's
/// refusal otherwise.
/// \ingroup qcx-properties
qcx::Result<response::ResponseState> BuildResponseState(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const integrals::EriDenseOptions& eriOptions = {},
    const response::ResponseSolveOptions& solverOptions = {},
    std::optional<TotalGradientKohnShamRoute> kohnSham = std::nullopt,
    response::ResponseOperatorBand band = response::ResponseOperatorBand::kAuto);

/// The Kohn-Sham inputs a paired response reference is built with when the
/// reference is a restricted Kohn-Sham one rather than Hartree-Fock.
///
/// The potential is the restricted potential `V = (V_alpha + V_beta) / 2` at
/// the reference density, evaluated on the run's own grid, and the exchange
/// fraction is the functional's `c_HF`. The scalar fraction serves
/// Hartree-Fock and global-hybrid full-range exact exchange only; a
/// range-separated functional must not be passed through this struct because
/// its long-range part would be dropped. The struct carries the evaluated
/// potential and fraction by value; no grid engine or kernel action is stored.
/// Public aggregate: the fields are the API (aggregate-struct exemption, G3).
/// \ingroup qcx-properties
struct ResponseReferenceKohnSham {
    /// The exact-exchange fraction `c_HF` the functional carries, in [0, 1].
    double exchangeFraction = 1.0;
    /// The restricted potential, `numBasisFunctions x numBasisFunctions`, in
    /// the AO order the reference's matrices use.
    Eigen::MatrixXd potential;
};

/// Builds the paired-response reference at a converged closed-shell state.
///
/// The reference carries the full Fock blocks in the MO basis, not orbital
/// energies: the SCF results carry no Fock matrix, so the reference Fock is
/// rebuilt from the density by the direct screened builder (`BuildReferenceFock`)
/// - the Hartree-Fock matrix on the Hartree-Fock route (`kohnSham` absent), and
/// on the Kohn-Sham route
///     `F_KS = (H + J) + V_xc - c_HF ((H + J) - F_RHF)`
/// from the supplied restricted potential and exchange fraction. The blocks are
/// `F_oo = C_occ^T F C_occ` and `F_vv = C_vir^T F C_vir` for the reference's own
/// coefficients, full matrices that need not be diagonal.
///
/// The stationarity residual is `max|2 F_ai|` in the rebuilt Fock's MO basis.
/// A reference above `options.stationarityTolerance` is refused by name
/// (`kResponseReferenceNotStationary`) before any block is returned: the forced
/// response at a non-stationary point is not the derivative of the energy the
/// Hessian differentiates. Only the exact two-electron route is served; a
/// fitted route is refused (`kResponseReferenceRouteUnserved`).
/// \param molecule The reference molecule, coordinates in Bohr.
/// \param basisSet The basis set the reference was run in.
/// \param reference The converged SCF state (scf::ExtractGradientReference).
/// \param options The two-electron settings, the optional Kohn-Sham route
/// settings, the one-body term list and the stationarity gate; `xc`,
/// `dispersion` and `energyTolerance` are not read.
/// \param kohnSham The restricted potential and exchange fraction on the
/// Kohn-Sham route; absent, the reference is Hartree-Fock.
/// \returns The reference, or an Error: the closed-shell validation refusal
/// (kInvalidArgument shape errors prefixed "paired response reference:",
/// kResponseReferenceOpenShell for an open-shell reference), the one-body term
/// refusal, the direct builder's refusal, the stationarity refusal
/// (kInvalidArgument, kResponseReferenceNotStationary), the unserved-route
/// refusal (kResponseReferenceRouteUnserved), or the identity digest's error.
/// \ingroup qcx-properties
qcx::Result<response::ResponseReference> BuildResponseReference(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const TotalGradientOptions& options = {},
    std::optional<ResponseReferenceKohnSham> kohnSham = std::nullopt);

/// Assembles the total analytic gradient at a converged closed-shell
/// reference.
///
/// The terms, in the order the result's gradient accumulates them:
///
/// 1. `dTr(D h)/dR` from the one-electron derivative walk;
/// 2. `dE_nuc/dR`, the analytic pair sum;
/// 3. `dE_J/dR` and the exchange derivative from the two-electron skeleton
///    walk (one call covers every displacement): `-(1/2) c_HF dE_K/dR`,
///    with `c_HF = 1` on the Hartree-Fock route and the functional's
///    full-range exact-exchange fraction on a global hybrid, or the
///    `-(1/2) dE_Kernel/dR` of the weighted combined exchange kernel on a
///    range-separated functional;
/// 4. `dE_xc/dR` when a density functional is integrated, from the grid
///    module's exchange-correlation gradient walk at the fixed reference
///    density;
/// 5. `-Tr(W dS/dR)`, `W = 1/2 D F D` [Pople1979], from the same one-electron
///    walk, whose overlap blocks are contracted with `W`;
/// 6. `dE_disp/dR` when a dispersion correction was requested.
///
/// `F` is the reference's own Fock at its density, rebuilt by the direct
/// screened builder (the Kohn-Sham Fock on that route); no dense ERI tensor
/// is built and no response is solved, so the cost is the reference Fock and
/// the two skeleton walks, and the memory is a few n x n matrices.
///
/// Two gates run before anything is emitted, because both failures produce a
/// plausible-looking gradient from a reference the gradient does not belong
/// to: the reference must be stationary (`max|2 F_ai|` within the option,
/// against the Kohn-Sham Fock when a functional is integrated) and the
/// derivative walks' own energies must reproduce the reference's electronic
/// energy (within the option; the reconstruction adds `E_xc` and subtracts
/// `(1/2) c_HF E_K` on the Hartree-Fock and global-hybrid routes, or the
/// weighted combined exchange kernel's `(1/2) E_Kernel` on a range-separated
/// one). The first gate is the
/// orbital term's own precondition: `-Tr(W dS/dR)` stands for the orbital
/// response only at a stationary point, with an error first order in the
/// residual it reads. A refused call returns no partial result.
/// \param molecule The reference molecule (its coordinates are the geometry
/// the gradient is taken at).
/// \param basisSet The basis set the reference was run in.
/// \param reference The converged SCF state to differentiate.
/// \param options The screening, exchange-correlation, dispersion and gate
/// settings.
/// \returns The gradient with its decomposition, energies and counts, or an
/// Error: kInvalidArgument for a reference whose shapes, counts or basis do
/// not match the molecule and basis, kUnimplemented for an open-shell
/// molecule, the direct builder's, the exchange-correlation engine's or the
/// derivative walks' own errors, the stationarity or energy-reconstruction
/// refusal (kInvalidArgument, naming the residual and the tolerance), or the
/// dispersion entry's refusal (kUnimplemented for a charged D4 molecule or an
/// element its table does not cover).
/// \ingroup qcx-properties
qcx::Result<TotalGradient> ComputeTotalGradient(const qcx::molecule::Molecule& molecule,
                                                const qcx::basisset::BasisSet& basisSet,
                                                const qcx::scf::ScfGradientReference& reference,
                                                const TotalGradientOptions& options = {});

/// The total analytic nuclear gradient at a converged spin-resolved
/// reference: UHF, ROHF, and their Kohn-Sham forms, and a closed shell
/// viewed by spin.
///
/// The same terms as the closed-shell entry, in the same order, with every
/// density resolved by spin:
/// 1. `dTr(D_t h)/dR`, `D_t = D_alpha + D_beta`;
/// 2. `dE_nuc/dR`;
/// 3. `dE_J[D_t]/dR` and the exchange derivative from one two-electron
///    skeleton walk, both spins' exchange contracted on each differentiated
///    quartet: `-c_HF d/dR sum_s 1/2 Tr(D_s K[D_s])` for Hartree-Fock and a
///    global hybrid, or `-d/dR sum_s 1/2 Tr(D_s K_weighted[D_s])` for the
///    weighted combined exchange kernel of a range-separated functional;
/// 4. `dE_xc[D_alpha, D_beta]/dR` when a density functional is integrated;
/// 5. `-Tr(W dS/dR)`, `W = sum_s D_s F_s D_s` (AssembleLagrangian) - the
///    Lagrangian of all three kinds at a stationary reference, so no
///    response is solved and no coupling operator is formed;
/// 6. `dE_disp/dR` when requested.
///
/// The spin Focks are the reference's own at its spin densities, by the
/// direct builder's Coulomb-only and exchange-only modes, with the weighted
/// combined kernel in place of the unit-Coulomb exchange on a range-separated
/// functional. The stationarity gate reads SpinStationarityResidual over the
/// rotations the reference's kind allows, and the energy gate rebuilds the
/// electronic energy with the same exchange operator the reference used;
/// either refusal returns no partial result. A closed shell passed through this entry gives the
/// closed-shell entry's gradient to rounding: the spin halves are exact, but
/// the Fock is assembled from split builds rather than the fused one.
/// \param molecule The reference molecule; its electron count and
/// multiplicity must match the reference's alpha and beta counts.
/// \param basisSet The basis set the reference was run in.
/// \param reference The converged spin-resolved state
/// (ExtractSpinGradientReference).
/// \param options The screening, exchange-correlation, dispersion and gate
/// settings, read as the closed-shell entry reads them.
/// \returns The gradient with its decomposition, energies and counts, or the
/// closed-shell entry's errors, with kInvalidArgument for a reference whose
/// shapes, counts or spin do not match the molecule and basis.
/// \ingroup qcx-properties
qcx::Result<TotalGradient> ComputeTotalGradient(const qcx::molecule::Molecule& molecule,
                                                const qcx::basisset::BasisSet& basisSet,
                                                const qcx::scf::SpinGradientReference& reference,
                                                const TotalGradientOptions& options = {});

/// The two-electron skeleton gradient of a density list:
/// every pair of \p densities through one walk
/// (integrals::ComputeTwoElectronPairSkeletonGradient), at the screening and
/// accuracy \p options name.
///
/// The spin-resolved ComputeTotalGradient runs its two-electron term through
/// this entry with qcx::scf::SpinGradientDensities, so the open-shell gradient
/// already reads a pair list; a correlated gradient adds pairs. The
/// non-separable RI slot is refused by name - `properties.gradient-ri-two-
/// particle`, owning phase 3 - because the three-index walk that contracts it
/// does not exist before the Phase 3 RI-MP2 gradient, and a four-index pair
/// walk cannot stand in for it.
/// \param molecule The molecule.
/// \param basisSet The basis set.
/// \param densities The pairs and the RI slot.
/// \param screenCoefficients Every channel's orbital coefficients, row-major
/// nBasis x screenColumns, read by the screen alone.
/// \param screenColumns The columns in \p screenCoefficients.
/// \param options Read for `eri.accuracy` and `useDensityScreening`.
/// \returns The weighted skeletons and energies (see
/// integrals::TwoElectronDensityPair), or kUnimplemented for a filled RI
/// slot, kInvalidArgument for an empty or mis-shaped list, or the walk's
/// errors.
/// \ingroup qcx-properties
qcx::Result<qcx::integrals::TwoElectronSkeletonGradient> ComputeTwoElectronGradientSkeleton(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::GradientDensities& densities,
    std::span<const double> screenCoefficients,
    std::size_t screenColumns,
    const TotalGradientOptions& options = {});

} // namespace qcx::properties
