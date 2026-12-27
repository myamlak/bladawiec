#pragma once

/// \file
/// The static electric-dipole polarizability at a converged closed-shell or
/// unrestricted reference.
///
/// The applied uniform field enters as H(F) = H0 + sum_k F_k D_k with D_k
/// the dipole-integral matrix along axis k. The orbital response solves
///     A X^(j) = -B^(j),   B_s^(j) = C_{s,v}^T D_j C_{s,o},
/// on the paired response operator's (A + B) combination (singlet-adapted on
/// a closed shell, unrestricted on a UHF/UKS reference), and the tensor is
///     alpha_ij = -2 sum_s B_s^(i) . X_s^(j)
/// (the closed-shell singlet branch carries the closed-shell factor -4 on
/// its single block). A non-stationary reference and a restricted open-shell
/// reference are refused by name. The entry evaluates the static coupled-
/// perturbed response at the given stationary reference and does not run a
/// stability preflight; use AnalyzeStability when the curvature of the
/// reference is in question.

#include "qcx/error.hpp"
#include "qcx/properties/gradient.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <optional>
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

/// Static polarizability settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-properties
struct StaticPolarizabilityOptions {
    /// The two-electron settings for the reference Fock rebuild and the
    /// response operator.
    integrals::EriDenseOptions eri;
    /// Exchange-correlation settings; empty is Hartree-Fock.
    std::optional<TotalGradientXcOptions> xc;
    /// Stationarity gate on the rebuilt reference Fock residual.
    double stationarityTolerance = 1e-7;
    /// The response solver's residual tolerance.
    double responseTolerance = 1e-8;
    /// The response solver's iteration budget.
    std::size_t responseMaxIterations = 64;
    /// The response solver's batch cap (right-hand sides per batch).
    std::size_t responseBatchSize = 16;
};

/// The static polarizability tensor and the response's counted work.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-properties
struct StaticPolarizability {
    /// alpha_ij, atomic units (dipole^2 / energy); row i is the dipole
    /// component of the perturbation and column j the responding field.
    Eigen::Matrix3d tensor = Eigen::Matrix3d::Zero();
    /// max|alpha_ij - alpha_ji| before any symmetrisation (a free convergence
    /// diagnostic of the three response solves).
    double responseAsymmetry = 0.0;
    /// The response solver's per-field-component iterations.
    std::vector<std::size_t> responseIterations;
    /// The response solver's per-field-component residuals.
    std::vector<double> responseResiduals;
    /// Two-electron builder calls counted in the response solves.
    std::size_t responseBuilderCalls = 0;
    /// Trial densities built in the response solves.
    std::size_t responseDensities = 0;
    /// XC kernel calls counted in the response solves.
    std::size_t responseKernelCalls = 0;
    /// Grid passes made by the kernel calls.
    std::size_t responseGridPasses = 0;
};

/// Computes the static polarizability at a converged closed-shell reference.
/// \param molecule The molecule, coordinates in Bohr.
/// \param basisSet The basis set.
/// \param reference The converged RHF or RKS reference.
/// \param options The two-electron, exchange-correlation, stationarity and
/// solver settings.
/// \returns The tensor and diagnostics, or an Error.
/// \ingroup qcx-properties
qcx::Result<StaticPolarizability> ComputeStaticPolarizability(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const StaticPolarizabilityOptions& options = {});

/// Computes the static polarizability at a converged spin-resolved reference
/// (UHF or UKS; a restricted closed-shell reference viewed by spin is
/// accepted and uses the closed-shell singlet path). The reference needs at
/// least one beta electron (0 < numBeta <= numAlpha < numBasis); an all-alpha
/// unrestricted reference with an empty beta occupied block (numBeta = 0) is
/// refused by name (`properties.empty-beta-block`).
/// \param molecule The molecule, coordinates in Bohr.
/// \param basisSet The basis set.
/// \param reference The converged spin-resolved reference.
/// \param options The two-electron, exchange-correlation, stationarity and
/// solver settings.
/// \returns The tensor and diagnostics, or an Error.
/// \ingroup qcx-properties
qcx::Result<StaticPolarizability> ComputeStaticPolarizability(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const StaticPolarizabilityOptions& options = {});

} // namespace qcx::properties
