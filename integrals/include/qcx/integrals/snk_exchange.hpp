#pragma once

#include "qcx/backend/tags.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

/// \file
/// Semi-numerical exchange (sn-K / chain-of-spheres exchange) on a fixed
/// quadrature point set: the symmetric-overlap-fit collocation, the
/// exchange matrix as evaluated, and the per-point analytic potential blocks.
///
/// The method integrates one electron's coordinate on the grid and contracts
/// the other analytically:
///     (ml|ns) ~ sum_g w_g Y_gm Y_gl A_ns(g),
///     A_ns(g) = int chi_n(r) chi_s(r) / |r - r_g| dr.
/// With X_gm = chi_m(r_g), S_num = X^T W X and S the analytic overlap, the
/// symmetric fit is Y = X Q_s with Q_s = (I + S_num^{-1} S) / 2. It makes the
/// exchange energy a quadratic form in the density,
///     E_x = -1/4 c_x sum_g w_g F_g^T A(g) F_g,  F = Y D,
/// whose derivative is the symmetrised exchange matrix
///     dE_x/dD = -1/4 c_x [K_sn(D) + K_sn(D)^T],
/// K_sn(D) = Y^T W G with G_g = A(g) F_g. The raw (unfitted) collocation is
/// Y = X.
///
/// The grid may be supplied by the caller or built from the sn-K level
/// catalogue (BuildSnkGrid); the derivative provider supplies the grid's
/// geometric motion for a moving-grid gradient. The potential blocks use the
/// same point-source McMurchie-Davidson machinery as the external point-charge
/// builder.

namespace qcx::integrals {

/// The overlap fit used by the semi-numerical exchange collocation.
/// \ingroup qcx-integrals
enum class SnkOverlapFit : std::uint8_t {
    kNone = 0, ///< Y = X: the variational raw quadrature.
    kSymmetric =
        1, ///< Y = X Q_s, Q_s = (I + S_num^{-1} S)/2: the variational, closed-form-gradient fit.
};

/// The floor on the smallest eigenvalue of S^{-1/2} S_num S^{-1/2} below
/// which the symmetric overlap fit is refused as too coarse. Measured on the
/// catalogue: level 1/2/3 on butane/def2-SVP give 0.887 / 0.995 / 0.996; the
/// fitted level-1 butane grid is coarser than the first-order fit tolerates.
inline constexpr double kSnkFitMetricFloor = 0.92;

/// A fixed quadrature point set for the semi-numerical exchange.
///
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct SnkGrid {
    std::vector<std::array<double, 3>> points; ///< Point coordinates in Bohr.
    std::vector<double> weights; ///< Quadrature weights (including r^2 and any partition weight).
    /// The atom each point rides on, when known (needed by a grid-response
    /// gradient); empty leaves the ownership unstated.
    std::vector<std::size_t> pointAtoms;
};

/// The grid's geometric motion with respect to the 3N nuclear coordinates:
/// the excgrid derivative provider's first-order arrays, flattened to the
/// grid's point order.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct SnkGridMotion {
    std::size_t nuclearCoordinateCount = 0; ///< 3N, atom-major like the gradient.
    /// d(position)/dR, shape {points, 3, 3N}: element (p*3 + c)*3N + q is
    /// d r_{p,c} / d R_q.
    std::vector<double> pointDerivative;
    /// d(weight)/dR, shape {points, 3N}: element p*3N + q is d w_p / d R_q.
    std::vector<double> weightDerivative;
};

/// One atom's row of a built sn-K grid: its logical level and the point
/// counts the excgrid build record states for it.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct SnkAtomGridRecord {
    std::size_t atomIndex = 0; ///< Molecule atom index.
    std::uint16_t level = 0; ///< Logical sn-K catalogue level.
    std::size_t radialPoints = 0; ///< Radial points the level gave it.
    std::size_t angularPoints = 0; ///< Maximum angular points the level gave it.
    std::size_t retainedPoints = 0; ///< Final points of this atom in the grid.
};

/// Opaque retained sn-K grid state: the original excgrid blocks and their
/// block-local derivative provider, used to stream a moving-grid gradient
/// without dense per-coordinate motion arrays.
class SnkGridContext;

/// Options for building an sn-K grid from the level catalogue.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct SnkGridBuildOptions {
    std::uint16_t level = 2; ///< Catalogue level (1 coarse, 2 default, 3 fine).
    /// The excgrid weight trim; zero keeps every point (use zero for a
    /// finite-difference gradient so a point never crosses the trim).
    double trimWeight = 0.0;
    double alpha = 0.5; ///< Radial mapping scale, Bohr.
    std::size_t radialExponent = 2; ///< Radial mapping exponent.
    std::size_t blockTarget = 1024; ///< Spatial block target.
    /// Retain the grid blocks and excgrid derivative provider in
    /// SnkGridBuild::context for a moving-grid gradient; use the context
    /// gradient overload. A caller-supplied custom grid passes SnkGridMotion
    /// directly to the motion overload.
    bool includeMotion = false;
    /// Require the built full grid to be invariant under the detected Abelian
    /// computational point group in the current molecular frame (the S5
    /// symmetry frame). False (the default) skips the symmetry check, so
    /// displaced finite-difference geometries and qualification grids with
    /// arbitrary orientations stay allowed. When true, the grid's points,
    /// weights, owners and owner-partition sums must map onto themselves under
    /// every non-identity computational-group operation; a non-invariant grid
    /// is refused with `integrals.snk-grid-not-invariant`. No symmetry
    /// reduction is applied.
    bool requireSymmetryInvariance = false;
};

/// A grid built from the sn-K level catalogue, with its per-atom records and,
/// when requested, its retained geometric-motion context.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct SnkGridBuild {
    SnkGrid grid; ///< Points, weights and owning atoms in block order.
    std::vector<SnkAtomGridRecord> atoms; ///< One row per atom.
    std::uint16_t level = 0; ///< The logical level requested.
    /// Retained blocks and derivative provider when includeMotion was set.
    std::shared_ptr<const SnkGridContext> context;
};

/// Builds an sn-K quadrature grid from the sn-K level catalogue.
/// \param molecule Molecule (Bohr).
/// \param options Level, trim, radial settings, whether to retain the grid
/// context for motion and whether to require symmetry-frame invariance.
/// \returns The grid, its per-atom records and optional retained context, or
/// an Error (kInvalidArgument for an unknown level or a grid-build failure;
/// `integrals.snk-grid-not-invariant` when requireSymmetryInvariance is set
/// and the full grid does not map onto itself under the detected Abelian
/// computational point group in the current frame).
/// \ingroup qcx-integrals
qcx::Result<SnkGridBuild> BuildSnkGrid(const qcx::molecule::Molecule& molecule,
                                       const SnkGridBuildOptions& options = {});

/// Options for the semi-numerical exchange builder.
/// The nuclear gradient consumes the same screen plan and active sets as the
/// energy build when given the same options; membership is held fixed locally
/// (the derivative is within a fixed active-set region, not at a screen
/// boundary). Finite-difference qualification uses screen-off options
/// (`trimWeight=0`, all four thresholds zero, `pointBatch=128`).
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct SnkOptions {
    SnkOverlapFit overlapFit = SnkOverlapFit::kSymmetric; ///< The collocation fit.
    /// Drop points whose |weight| is below this threshold before the build;
    /// zero (the default) keeps every point. A trimmed energy is not smooth
    /// across the threshold, so a finite-difference call uses zero.
    double trimWeight = 0.0;
    /// AO shell screen: at a point, a shell whose largest |AO value| is at
    /// or below this threshold contributes no density-screen weight. Zero
    /// (the default) disables the screen.
    double aoThreshold = 0.0;
    /// The density (F) screen: a shell s is active at a point when the
    /// shell-max bound sum_l |X_gl|max B_ls (with B_ls the shell block bound
    /// of Q_s P) exceeds this threshold. Zero (the default) disables the
    /// screen. The screen is evaluated per point batch with batch maxima,
    /// then confirmed against the computed F maxima.
    double densityThreshold = 0.0;
    /// Points per spatial batch of the point loop. Affects only the
    /// batching/screen granularity and cost records, never the definition of
    /// the exchange matrix; a batch is one compact spatial group.
    std::size_t pointBatch = 128;
    /// Potential-block bound below which a canonical shell pair is not
    /// evaluated at all. A rigorous Gaussian-envelope bound on
    /// |A_ns(g)| decides the list, so same-centre pairs of different angular
    /// momentum (zero overlap, non-zero potential) are retained.
    double pairThreshold = 1e-10;
    /// K-contribution screen: a pair block whose weighted contribution bound
    /// is at most this threshold is skipped. Zero (the default) disables it.
    double kThreshold = 0.0;
};

/// What one semi-numerical exchange build counted.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct SnkExchangeStats {
    std::size_t gridPoints = 0; ///< Points supplied by the caller.
    std::size_t keptPoints = 0; ///< Points used after the weight trim.
    /// Canonical (point, {n, s}) potential blocks evaluated, each once.
    std::size_t potentialBlocks = 0;
    /// livePoints * pairCount - potentialBlocks: the canonical blocks the
    /// AO/density/K screens skipped among live points.
    std::size_t skippedPotentialBlocks = 0;
    /// The smallest eigenvalue of S^{-1/2} S_num S^{-1/2}: the fit metric that
    /// measures how far the grid is from reproducing the analytic overlap.
    /// Present when the symmetric fit ran and S_num factored.
    std::optional<double> fitMetricMinEigenvalue;
    /// The largest |Q_s - I| element when the symmetric fit ran (zero for the
    /// unfitted collocation): how far the fit moved the collocation.
    double fitMaxAbsDeviation = 0.0;
    /// Kept points with at least one shell above the AO screen threshold.
    std::size_t livePoints = 0;
    /// Point batches handed to the screening/kernel pass.
    std::size_t pointBatches = 0;
    /// Ordered block-times-F contractions: one per active side of an
    /// evaluated block (one for a diagonal pair), summed over panels.
    std::size_t densityContractions = 0;
    /// Grid points dropped by the weight trim.
    std::size_t trimmedPoints = 0;
    /// Full canonical shell pairs before the pair-list threshold.
    std::size_t candidatePairs = 0;
    /// Canonical shell pairs dropped by the pair-list threshold.
    std::size_t pairListExcludedPairs = 0;
    /// (point, shell) decisions skipped by the AO screen.
    std::size_t aoSkippedShellPoints = 0;
    /// Per-batch, per-panel shell decisions skipped by the density (F) screen.
    std::size_t densitySkippedShells = 0;
    /// Per-batch pair slots dropped by the K-contribution screen.
    std::size_t kSkippedPairSlots = 0;
    /// Canonical (point, pair) derivative blocks evaluated (bra, ket and
    /// point-source derivative arrays together).
    std::size_t potentialDerivativeBlocks = 0;
    /// Scalar derivative components evaluated across those blocks.
    std::size_t potentialDerivativeComponents = 0;
    /// Canonical shell-pair blocks differentiated for the analytic overlap.
    std::size_t overlapDerivativePairBlocks = 0;
    /// Centre-derivative blocks passed to BuildOverlapPairDerivative.
    std::size_t overlapDerivativeCenterBlocks = 0;
    /// Kept-point x AO rows replayed in the fit-adjoint AO pass.
    std::size_t fitAdjointAoRows = 0;
    /// Grid point-motion derivative entries contracted (dense provider
    /// entries until a sparse derivative view lands).
    std::size_t gridPointMotionEntries = 0;
    /// Grid weight-motion derivative entries contracted (same caveat).
    std::size_t gridWeightDerivativeEntries = 0;
    /// High-water workspace estimate in bytes for the core batch/chunk
    /// buffers and gradient pass-3/context buffers (not process RSS; the
    /// two phases are compared and the larger estimate is reported).
    std::size_t peakWorkspaceBytes = 0;
    /// Minimum |bound - aoThreshold| over evaluated AO screen decisions;
    /// empty when the AO screen is off or no decision was evaluated.
    std::optional<double> minAoScreenMargin;
    /// Minimum |bound - densityThreshold| over evaluated F-screen decisions;
    /// empty when the density screen is off or no decision was evaluated.
    std::optional<double> minDensityScreenMargin;
    /// Minimum |bound - pairThreshold| over candidate pairs; empty when the
    /// pair-list screen is off or no candidate pair was evaluated.
    std::optional<double> minPairListMargin;
    /// Minimum |contributionBound - kThreshold| over K-screen decisions;
    /// empty when the K-contribution screen is off or no pair slot was
    /// evaluated.
    std::optional<double> minKScreenMargin;
    /// Conservative aggregate bound on the exchange energy omitted by the
    /// pair-list and K-contribution potential-block screens, from the stored
    /// pair potential bounds and the per-batch F-shell upper bounds. It
    /// excludes AO and density (F) screen skips and any other omission;
    /// empty when both pair-list and K-contribution screens are off, or when
    /// the dry counting pass has no F-shell bounds to evaluate the term.
    std::optional<double> omittedPotentialEnergyBound;
};

/// Counts the screened potential work of an sn-K build without evaluating
/// the potential integrals.
///
/// The count is the dry screening pass: it applies the same point trim, AO
/// shell screen, density (F) screen, K-contribution screen and potential-bound
/// pair list as an evaluation, streaming compact point batches so it never
/// materialises the grid-by-AO matrix or evaluates a potential integral. The
/// returned stats carry the same six work counters as a build: gridPoints,
/// keptPoints, livePoints, pointBatches, canonical potentialBlocks,
/// skippedPotentialBlocks = livePoints * pairCount - potentialBlocks, and
/// ordered densityContractions.
/// \param molecule Molecule (Bohr).
/// \param basisSet Basis set.
/// \param density The n x n AO density.
/// \param grid The quadrature point set.
/// \param options The overlap fit (unused for counting), trim and screens.
/// \returns The counted stats, or an Error for invalid input.
/// \ingroup qcx-integrals
qcx::Result<SnkExchangeStats> CountSnkPotentialBlocks(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    const SnkGrid& grid,
    const SnkOptions& options = {});

/// Builds the semi-numerical exchange matrix K_sn(P) as evaluated (not
/// symmetrised) on the given point set.
///
/// The density is the spatial density the exchange kernel contracts (the
/// same convention as BuildJkMany's request density); general non-symmetric
/// densities are accepted without symmetrisation.
/// \param molecule Molecule providing the basis centres (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= 6.
/// \param density The n x n AO density in the exchange kernel's convention.
/// \param grid The quadrature point set (points, weights).
/// \param options The overlap fit and point trim.
/// \param statsOut Null, or receives the counted work and fit metric.
/// \returns The n x n exchange matrix K_sn(P), or an Error: kInvalidArgument
/// for a shape mismatch or non-positive-definite S_num under the fit.
/// \ingroup qcx-integrals
qcx::Result<qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>> BuildSnkExchangeMatrix(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    const SnkGrid& grid,
    const SnkOptions& options = {},
    SnkExchangeStats* statsOut = nullptr);

/// Builds the energy-consistent exchange matrix K_hat(P) used by every
/// response consumer: 1/2 [K_sn(P) + K_sn(P^T)^T].
///
/// K_sn(P) as evaluated is not symmetric for a general density; the response
/// derivatives require the operator that differentiates the sn-K energy
/// functional, which is K_hat. For a symmetric density K_hat is the
/// symmetrised SCF Fock matrix; for an asymmetric density it equals neither
/// K_sn(P) nor its transpose alone.
/// \param molecule Molecule providing the basis centres (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= 6.
/// \param density The n x n AO density P (general, not symmetrised).
/// \param grid The quadrature point set (points, weights).
/// \param options The overlap fit and point trim.
/// \param statsOut Null, or receives the work of the two builds combined.
/// \returns The n x n matrix K_hat(P), or an Error as BuildSnkExchangeMatrix.
/// \ingroup qcx-integrals
qcx::Result<qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>> BuildSnkExchangeKHatMatrix(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    const SnkGrid& grid,
    const SnkOptions& options = {},
    SnkExchangeStats* statsOut = nullptr);

/// The fixed-grid nuclear gradient of the semi-numerical exchange energy
/// E_x = -1/4 Tr[D K_sn(D)] at fixed density.
///
/// The derivative holds the quadrature points and weights fixed in space and
/// differentiates the basis functions and the analytic potential A(g) through
/// their nuclear centres (the collocation-fit response included). The grid's
/// own point and weight motion is NOT in this derivative; a moving-grid
/// gradient adds the grid-response term through the grid derivative provider
/// and is a separate surface.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct SnkExchangeGradient {
    /// dE_x/dR, 3N entries in Hartree/Bohr, atom-major: entry 3*i + d is
    /// direction d of atom i.
    Eigen::VectorXd gradient;
    /// The energy this derivative differentiates: -1/4 Tr[D K_sn(D)].
    double exchangeEnergy = 0.0;
    /// The counted work of the underlying exchange build.
    SnkExchangeStats stats;
};

/// Assembles the fixed-grid nuclear gradient of the semi-numerical exchange
/// energy at fixed density.
/// \param molecule Molecule providing the basis centres (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= 6.
/// \param density The n x n symmetric AO density in the exchange kernel's
/// convention; an asymmetric density is refused because the nuclear gradient
/// uses the symmetric-density response formula (K_hat remains the response
/// operator for asymmetric densities).
/// \param grid The fixed quadrature point set (points, weights).
/// \param options The overlap fit, point trim and screens. Pass the same
/// options object to the energy build and the gradient: the gradient reuses
/// the energy build's screen plan and active sets (frozen locally, with
/// membership indicators not differentiated at a screen boundary). The
/// screen margins and skip counters are reported in the returned stats.
/// \returns The fixed-grid gradient, its energy and the counted work, or an
/// Error (kInvalidArgument for a shape mismatch, an asymmetric density,
/// invalid options, or non-positive-definite S_num).
/// \ingroup qcx-integrals
qcx::Result<SnkExchangeGradient> ComputeSnkExchangeGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    const SnkGrid& grid,
    const SnkOptions& options = {});

/// Assembles the full moving-grid nuclear gradient of the semi-numerical
/// exchange energy at fixed density: the fixed-grid basis and collocation
/// derivative plus the grid response (point motion and Becke weight motion
/// from \p motion, including their collocation-fit response).
/// \param molecule Molecule providing the basis centres (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= 6.
/// \param density The n x n symmetric AO density in the exchange kernel's
/// convention; asymmetric densities are refused as for the fixed-grid
/// overload.
/// \param grid The fixed quadrature point set the grid was built from.
/// \param options The overlap fit, point trim and screens; the gradient uses
/// the same screen plan and frozen-local active sets as the energy build with
/// these options.
/// \param motion The grid's point and weight derivatives for the same point
/// order, shape and geometry as \p grid.
/// \returns The moving-grid gradient, its energy and the counted work, or an
/// Error (kInvalidArgument for a shape mismatch, asymmetric density, invalid
/// options or invalid motion; or a non-positive-definite S_num).
/// \ingroup qcx-integrals
qcx::Result<SnkExchangeGradient> ComputeSnkExchangeGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    const SnkGrid& grid,
    const SnkOptions& options,
    const SnkGridMotion& motion);

/// Assembles the moving-grid nuclear gradient of the semi-numerical exchange
/// energy at fixed density using a retained catalogue grid context: the
/// excgrid block derivative provider is evaluated block by block and
/// contracted immediately, without dense per-coordinate motion arrays.
/// \param molecule Molecule providing the basis centres (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= 6.
/// \param density The n x n symmetric AO density in the exchange kernel's
/// convention.
/// \param grid The same point set that was built with \p context.
/// \param options The overlap fit, point trim and screens; the gradient uses
/// the same screen plan and frozen-local active sets as the energy build with
/// these options.
/// \param context The retained grid blocks and provider from BuildSnkGrid
/// with includeMotion set.
/// \returns The moving-grid gradient, its energy and the counted work, or an
/// Error (kInvalidArgument for a shape or grid mismatch, an asymmetric
/// density, invalid options or a provider refusal; or a non-positive-definite
/// S_num).
/// \ingroup qcx-integrals
qcx::Result<SnkExchangeGradient> ComputeSnkExchangeGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    const SnkGrid& grid,
    const SnkOptions& options,
    const SnkGridContext& context);

} // namespace qcx::integrals
