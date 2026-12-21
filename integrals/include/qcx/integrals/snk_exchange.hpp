#pragma once

#include "qcx/backend/tags.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <array>
#include <cstddef>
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
/// The grid is supplied by the caller: the sn-K level catalogue and its
/// derivative provider are the driver-side policy, while this surface owns
/// the point arithmetic. The potential blocks use the same point-source
/// McMurchie-Davidson machinery as the external point-charge builder.

namespace qcx::integrals {

/// The overlap fit used by the semi-numerical exchange collocation.
/// \ingroup qcx-integrals
enum class SnkOverlapFit : std::uint8_t {
    kNone = 0, ///< Y = X: the variational raw quadrature.
    kSymmetric =
        1, ///< Y = X Q_s, Q_s = (I + S_num^{-1} S)/2: the variational, closed-form-gradient fit.
};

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

/// Options for the semi-numerical exchange builder.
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
    /// shell-max bound sum_l n_l |Y_gl|max |P|_ls,shell exceeds this
    /// threshold (a conservative upper bound on max_s |F_gs|). Zero (the
    /// default) disables the screen.
    double densityThreshold = 0.0;
};

/// What one semi-numerical exchange build counted.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct SnkExchangeStats {
    std::size_t gridPoints = 0; ///< Points supplied by the caller.
    std::size_t keptPoints = 0; ///< Points used after the weight trim.
    std::size_t potentialBlocks = 0; ///< Canonical shell-pair point blocks evaluated.
    /// Canonical shell-pair point blocks the AO/density/overlap screens
    /// skipped (zero when every screen is disabled).
    std::size_t skippedPotentialBlocks = 0;
    /// The smallest eigenvalue of S^{-1/2} S_num S^{-1/2}: the fit metric that
    /// measures how far the grid is from reproducing the analytic overlap.
    /// Present when the symmetric fit ran and S_num factored.
    std::optional<double> fitMetricMinEigenvalue;
    /// The largest |Q_s - I| element when the symmetric fit ran (zero for the
    /// unfitted collocation): how far the fit moved the collocation.
    double fitMaxAbsDeviation = 0.0;
};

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
/// \param density The n x n AO density in the exchange kernel's convention.
/// \param grid The fixed quadrature point set (points, weights).
/// \param options The overlap fit and point trim. AO and density screening
/// must be zero (the screened gradient is not composed yet); a positive
/// screening threshold is refused with kInvalidArgument.
/// \returns The fixed-grid gradient, its energy and the counted work, or an
/// Error (kInvalidArgument for a shape mismatch, a non-positive-definite
/// S_num, or a screening request).
/// \ingroup qcx-integrals
qcx::Result<SnkExchangeGradient> ComputeSnkExchangeGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    const SnkGrid& grid,
    const SnkOptions& options = {});

} // namespace qcx::integrals
