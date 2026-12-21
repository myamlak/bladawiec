#pragma once

/// \file
/// The closed-shell analytic nuclear Hessian for RHF and RKS references.
///
/// The assembly uses the first-order identity
///     H_xy = E_xy|_D - Tr(W S^xy) + 1/2 (T_xy + T_yx),
///     T_xy = Tr(F^x D^(y)) - Tr(W^(y) S^x),
/// where E_xy|_D is the fixed-density second derivative of the electronic
/// energy (the one- and two-electron second-derivative walks with the overlap
/// weight W = 1/2 D F D, the exchange-correlation grid-motion Hessian, nuclear
/// repulsion and the dispersion Hessian), D^(y) is the first-order AO density
/// response from the coupled-perturbed equations
///     A U^y_vo = -(F^y_vo - S^y_vo F_oo + R^y_vo),
///     R^y = FockResponse(-2 C_o S^y_oo C_o^T),
/// and W^(y) is the occupied-occupied response block; no second-order density
/// derivative is needed. FockResponse(D) = J(D) - 1/2 c_HF K(D) + kern(D)
/// owns every density-to-Fock factor, including the restricted XC kernel
/// convention. The response uses the symmetric occupied-occupied rotation
/// U_oo = -1/2 S_oo and the reference's non-canonical F_oo/F_vv blocks, never
/// orbital energies. The symmetry-adapted path runs the response per
/// computational-group irrep block in a Cartesian SALC basis; it refuses an
/// RKS grid whose operations are not axis-aligned with the Lebedev grid
/// (`properties.hessian-grid-not-symmetric`) and an orbital whose irrep label
/// is not determined (`properties.hessian-orbital-irrep-unknown`).

#include "qcx/error.hpp"
#include "qcx/properties/gradient.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <optional>
#include <string>
#include <vector>

namespace qcx::molecule {
class Molecule;
}

namespace qcx::properties {

/// Total-Hessian settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption, G3).
/// \ingroup qcx-properties
struct TotalHessianOptions {
    /// The two-electron settings: the direct derivative walks and the
    /// reference Fock builder read the accuracy preset and the screen flag.
    integrals::EriDenseOptions eri;
    /// Whether the two-electron walks screen their quartets. Off is the exact
    /// contraction.
    bool useDensityScreening = true;
    /// The exchange-correlation keys (functional, grid, screening tolerance,
    /// batch). Empty is the Hartree-Fock route; present, the reference is a
    /// restricted Kohn-Sham one and the grid-motion Hessian, kernel action and
    /// potential-derivative block are built on the run's own grid.
    std::optional<TotalGradientXcOptions> xc;
    /// The dispersion correction to add; empty adds no term.
    std::optional<dispersion::ResolvedDispersion> dispersion;
    /// The gate on the reference's occupied-virtual Fock residual
    /// (`max|2 F_ai|`); a reference above it is refused before any term is
    /// built.
    double stationarityTolerance = 1e-7;
    /// The coupled-perturbed solver's per-column residual tolerance, the
    /// iteration cap and the column batch cap.
    double responseTolerance = 1e-8;
    std::size_t responseMaxIterations = 64;
    std::size_t responseBatchSize = 16;
    /// Whether the symmetry-adapted per-irrep path is used when the molecule
    /// has a detected non-C1 computational group. False forces the Cartesian
    /// path. An RKS symmetry path additionally requires the group operations
    /// to be axis-aligned with the Lebedev grid and refuses otherwise.
    bool symmetryAdapted = true;
};

/// The counted work of one Hessian assembly.
/// Public aggregate: the fields are the API (aggregate-struct exemption, G3).
/// \ingroup qcx-properties
struct TotalHessianCounts {
    /// One-electron and two-electron second-derivative walk counters.
    std::size_t oneElectronPairs = 0; ///< Canonical shell pairs differentiated.
    std::size_t twoElectronQuartets = 0; ///< Quartets differentiated.
    /// Coupled-perturbed solve counters, summed over the column chunks.
    std::size_t responseBuilderCalls = 0; ///< Two-electron build calls in the solve.
    std::size_t responseQuartetPasses = 0; ///< Quartet passes over the solve.
    std::size_t responseDensities = 0; ///< Trial densities built.
    std::size_t responseKernelCalls = 0; ///< Kernel calls (A + B) applied.
    std::size_t responseGridPasses = 0; ///< Grid passes of those kernel calls.
};

/// The closed-shell analytic Hessian and its record.
/// Public aggregate: the fields are the API (aggregate-struct exemption, G3).
/// \ingroup qcx-properties
struct TotalHessian {
    /// The (3N) x (3N) Hessian, Hartree/Bohr^2, atom-major: entry
    /// (3*a + d, 3*b + e) differentiates the total energy with respect to
    /// Cartesian directions d of atom a and e of atom b.
    Eigen::MatrixXd hessian;
    /// The response part of the Hessian: 1/2 (T + T^T) with
    /// T_xy = Tr(F^x D^(y)) - Tr(W^(y) S^x), the density-response terms the
    /// coupled-perturbed solve contributes. The explicit fixed-density walk
    /// terms E_xy|_D are `hessian - responseContraction`; a Hessian that drops
    /// the response is this matrix's complement.
    Eigen::MatrixXd responseContraction;
    /// `max|T - T^T|` of the response matrix before symmetrisation: linear in
    /// the CPHF residual and a free convergence diagnostic (about 1e-8 times
    /// the right-hand-side scale at the default tolerance).
    double responseAsymmetry = 0.0;
    /// The path taken: "c1" for the Cartesian path, "irrep" for the
    /// symmetry-adapted one.
    std::string path = "c1";
    /// Whether the symmetry-adapted path's grid is invariant under the
    /// computational group: true for Hartree-Fock (no grid) and for an
    /// axis-aligned Lebedev grid; false on the Cartesian path.
    bool gridSymmetric = false;
    /// The SALC-basis Hessian on the symmetry-adapted path (columns grouped by
    /// irrep); empty on the Cartesian path.
    Eigen::MatrixXd hessianSalc;
    /// The computational group's irrep label and block size per irrep row, on
    /// the symmetry-adapted path.
    std::vector<std::string> irrepLabels;
    std::vector<std::size_t> irrepBlockSizes;
    /// The reference's `max|2 F_ai|` at the rebuilt reference Fock.
    double stationarityResidual = 0.0;
    /// The largest column two-norm of each named right-hand-side contribution
    /// (skeleton, overlap_orbital, overlap_density) before the solve.
    double rightHandSideSkeletonNorm = 0.0;
    double rightHandSideOrbitalNorm = 0.0;
    double rightHandSideDensityNorm = 0.0;
    /// Per column (3N), the coupled-perturbed iterations and final residual
    /// norm; the response amplitudes are solved to responseTolerance.
    std::vector<std::size_t> responseIterations;
    std::vector<double> responseResiduals;
    /// The counted work.
    TotalHessianCounts counts;
};

/// Assembles the closed-shell analytic nuclear Hessian at a converged
/// reference.
///
/// The reference must be a converged closed-shell RHF or RKS state whose
/// coefficients, density and orbital energies match the molecule and basis,
/// and whose rebuilt Fock residual is below `options.stationarityTolerance`;
/// a non-stationary reference is refused by name
/// (`properties.hessian-reference-not-stationary`); an open-shell molecule is
/// refused by the closed-shell entry (`properties.hessian-open-shell`), and
/// an unrestricted reference uses the spin-resolved overload below.
/// \param molecule The reference molecule, coordinates in Bohr.
/// \param basisSet The basis set the reference was run in.
/// \param reference The converged closed-shell reference
/// (scf::ExtractGradientReference).
/// \param options The two-electron, exchange-correlation, dispersion and
/// solver settings.
/// \returns The Hessian and its record, or an Error: the reference validation
/// and stationarity refusals, the walks' and the grid engine's own errors, the
/// dispersion entry's refusal, and the response module's unstable/stagnated
/// refusals.
/// \ingroup qcx-properties
qcx::Result<TotalHessian> ComputeTotalHessian(const qcx::molecule::Molecule& molecule,
                                              const qcx::basisset::BasisSet& basisSet,
                                              const qcx::scf::ScfGradientReference& reference,
                                              const TotalHessianOptions& options = {});

/// Assembles the analytic nuclear Hessian at a converged spin-resolved
/// reference (UHF or UKS; a restricted closed-shell reference viewed by spin
/// is accepted and reproduces the closed-shell entry).
///
/// The reference needs at least one beta electron (0 < numBeta <= numAlpha <
/// numBasis); an all-alpha unrestricted reference with an empty beta occupied
/// block (numBeta = 0, such as a one-electron system) is not served and is
/// refused by name (`properties.empty-beta-block`).
///
/// The spin-resolved form of the first-order identity
///     H_xy = E_xy|_D - Tr(W S^xy) + 1/2 (T_xy + T_yx),
///     T_xy = sum_s (Tr(F_s^x D_s^(y)) - Tr(W_s^(y) S_s^x)),
///     W = sum_s D_s F_s D_s,
/// uses the three spin-density pairs of the two-electron walk
/// (D_t, D_alpha, D_beta), the spin-resolved grid-motion Hessian and
/// potential-derivative blocks of the grid module, and the unrestricted
/// coupled-perturbed equations
///     A U^y_vo = -(F_s^y_vo - S_s^y_vo F_s,oo + R_s^y_vo),
///     R_s^y = G_s(Dsym_alpha^y, Dsym_beta^y),
/// solved through the paired response operator with SpinCoupling::kUnrestricted.
/// The Cartesian path is used; the symmetry-adapted option is not applied to
/// this entry.
///
/// A restricted open-shell reference is refused
/// (`properties.hessian-restricted-open-shell`), as is a reference whose spin
/// Fock residual exceeds `options.stationarityTolerance`
/// (`properties.hessian-reference-not-stationary`). Shape, count and spin
/// mismatches with the molecule and basis are kInvalidArgument.
/// \param molecule The reference molecule, coordinates in Bohr.
/// \param basisSet The basis set the reference was run in.
/// \param reference The converged spin-resolved reference
/// (scf::ExtractSpinGradientReference).
/// \param options The two-electron, exchange-correlation, dispersion and
/// solver settings.
/// \returns The Hessian and its record, or an Error.
/// \ingroup qcx-properties
qcx::Result<TotalHessian> ComputeTotalHessian(const qcx::molecule::Molecule& molecule,
                                              const qcx::basisset::BasisSet& basisSet,
                                              const qcx::scf::SpinGradientReference& reference,
                                              const TotalHessianOptions& options = {});

} // namespace qcx::properties
