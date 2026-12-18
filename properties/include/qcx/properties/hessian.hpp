#pragma once

/// \file
/// The closed-shell analytic nuclear Hessian for RHF and RKS references.
///
/// The assembly follows the exact identity
///     H_xy = E_xy|_D
///          + Tr(F^x D^y) + Tr(F^y D^x)
///          + Tr(D^x K D^y)
///          + Tr(F D^xy),
/// where E_xy|_D is the fixed-density second derivative of the electronic
/// energy (the one- and two-electron second-derivative walks, the
/// exchange-correlation grid-motion Hessian, nuclear repulsion and the
/// dispersion Hessian), F^x is the fixed-density derivative Fock matrix, D^x
/// the total AO density derivative from the coupled-perturbed equations and
/// K the linearised Fock response (Coulomb, exchange and the XC kernel). The
/// coupled-perturbed equations include the symmetric overlap-rotation terms
/// of the moving AO basis:
///     (A + B) X = -(B_x + G(D_sym) + G_xc(D_sym) + symOrb),
/// with U_sym = -1/2 C^T S^x C, D_sym the density of U_sym, and
/// symOrb = -1/2 (S_vo F_oo + F_vv S_vo). The reference Fock blocks are the
/// rebuilt reference Fock's full occupied and virtual blocks, never orbital
/// energies.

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
    /// path.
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
    /// The response part of the Hessian: Tr(F^x D^y) + Tr(F^y D^x) +
    /// Tr(D^x K D^y) + Tr(F D^xy), the density-response terms the coupled-
    /// perturbed solve contributes. The explicit fixed-density walk terms are
    /// `hessian - responseContraction`; a Hessian that drops the response is
    /// this matrix's complement.
    Eigen::MatrixXd responseContraction;
    /// The analytic derivatives of the molecular dipole moment with respect
    /// to the nuclear coordinates, 3 x 3N: entry (axis, 3*atom + direction)
    /// differentiates the dipole component along the Cartesian axis with
    /// respect to that nuclear coordinate, including the coupled-perturbed
    /// density response. Its contraction with the normal modes gives the
    /// infrared intensities.
    Eigen::MatrixXd dipoleDerivative;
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
/// (`response-reference-not-stationary`).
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

} // namespace qcx::properties
