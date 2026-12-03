#pragma once

/// \file
/// The densities a nuclear gradient's two-electron skeleton contracts, as a
/// list of bilinear pairs plus the slot for a non-separable RI term, so the
/// correlated gradient adds entries rather than reopening the walks.
///
/// The two-electron energy of every SCF reference and of a separable
/// correlated correction is a sum of bilinear terms
///
///     E_2e = sum_p [ w^J_p J(L_p, R_p) - c_HF w^K_p K(L_p, R_p) ],
///
/// with `J(L, R) = 1/2 sum (uv|ls) 1/2 (L_uv R_ls + R_uv L_ls)` and
/// `K(L, R) = 1/2 sum (ul|vs) 1/2 (L_uv R_ls + R_uv L_ls)`. A closed shell is
/// the one pair `(D, D, 1, 1/2)`; a spin-resolved determinant the three pairs
/// SpinGradientDensities lists; an MP2 gradient adds the separable pair
/// `(D, P^corr)`. The non-separable RI term `sum (uv|P)^x Gamma^P_uv - 1/2
/// sum (P|Q)^x Gamma_PQ` is not a pair - it contracts three-index and metric
/// derivatives - so it has its own slot, which only the Phase 3 RI walk can
/// fill and which is refused by name until then
/// (`properties.gradient-ri-two-particle`).
///
/// The one-electron density and the energy-weighted density are not listed:
/// the one-electron walk already takes any (density, overlap weight) pair of
/// matrices, so a correlated gradient adds to those two matrices without a
/// new seam.

#include "qcx/scf/spin_gradient_reference.hpp"

#include <Eigen/Core>
#include <optional>
#include <vector>

namespace qcx::scf {

/// One bilinear two-electron term (see the file comment for the weights).
/// \ingroup qcx-scf
struct GradientDensityPair {
    Eigen::MatrixXd left; ///< L, n x n, symmetric.
    Eigen::MatrixXd right; ///< R, n x n, symmetric; EMPTY means R = L (a diagonal pair).
    double coulombWeight = 0.0; ///< w^J.
    double exchangeWeight = 0.0; ///< w^K, without the exact-exchange fraction.
};

/// The non-separable RI two-particle density of a correlated gradient
/// (Phase 3). Declared now so the slot has a name; no Phase 2 entry reads it.
/// \ingroup qcx-scf
struct RiTwoParticleDensity {
    Eigen::MatrixXd threeIndex; ///< Gamma^P_uv, n^2 x naux.
    Eigen::MatrixXd twoIndex; ///< Gamma_PQ, naux x naux.
};

/// Everything a gradient's two-electron skeleton contracts.
/// \ingroup qcx-scf
struct GradientDensities {
    std::vector<GradientDensityPair> pairs; ///< At least one.
    std::optional<RiTwoParticleDensity> ri; ///< Refused by name until Phase 3.
};

/// The pair list of a spin-resolved SCF reference: the spin-summed density as
/// the one Coulomb pair and each spin as a unit exchange pair,
/// `(D_t, D_t, 1, 0)`, `(D_alpha, D_alpha, 0, 1)`, `(D_beta, D_beta, 0, 1)`.
/// \param reference The converged spin-resolved reference.
/// \returns The three diagonal pairs and an empty RI slot.
/// \ingroup qcx-scf
inline GradientDensities SpinGradientDensities(const SpinGradientReference& reference) {
    GradientDensities densities;
    densities.pairs.reserve(3);
    densities.pairs.push_back(GradientDensityPair{reference.TotalDensity(), {}, 1.0, 0.0});
    densities.pairs.push_back(GradientDensityPair{reference.densityAlpha, {}, 0.0, 1.0});
    densities.pairs.push_back(GradientDensityPair{reference.densityBeta, {}, 0.0, 1.0});
    return densities;
}

} // namespace qcx::scf
