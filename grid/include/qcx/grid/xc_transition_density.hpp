#pragma once

/// \file
/// The exchange-correlation part of an excited state's energy at a fixed
/// ground state, with its derivatives.

#include "qcx/error.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_action.hpp"

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <excgrid/grid_derivatives.hpp>

namespace qcx::grid {

/// The three density matrices of the functional below, by spin. All are
/// symmetric and AOCount() x AOCount().
///
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-grid
struct XcTransitionDensities {
    std::array<const Eigen::MatrixXd*, 2> ground{}; ///< D, alpha and beta.
    std::array<const Eigen::MatrixXd*, 2> difference{}; ///< P, enters linearly.
    std::array<const Eigen::MatrixXd*, 2> transition{}; ///< S, enters quadratically.
};

/// What one evaluation is asked for.
///
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-grid
struct XcTransitionRequest {
    /// Form dG/dD and dG/dS.
    bool potentials = false;
    /// Form dG/dR at fixed density matrices with this provider, which must be
    /// the one of the engine's geometry and grid parameters. Null: no gradient.
    const excgrid::GridDerivativeProvider* provider = nullptr;
    XcKernelSettings settings; ///< Shell screening, as in the kernel actions.
};

/// One evaluation.
///
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-grid
struct XcTransitionEvaluation {
    double linear = 0.0; ///< d/dt E_xc[D + t P] at t = 0, Hartree.
    double quadratic = 0.0; ///< d2/dt2 E_xc[D + t S] at t = 0, Hartree.
    /// dG/dD by spin, symmetric; empty unless potentials were asked for.
    std::array<Eigen::MatrixXd, 2> groundPotential;
    /// dG/dS by spin, symmetric; empty unless potentials were asked for.
    std::array<Eigen::MatrixXd, 2> transitionPotential;
    /// dG/dR at fixed D, P and S, 3N entries, atom-major, Hartree/Bohr; empty
    /// without a provider.
    Eigen::VectorXd gradient;
    /// The part of `gradient` that comes from the motion of the quadrature
    /// weights. Reported because a gradient without it still looks plausible.
    Eigen::VectorXd weightGradient;
    std::size_t points = 0; ///< Points visited.
    std::size_t thirdDerivativeCalls = 0; ///< Third-derivative contractions issued.
};

/// Admits a functional whose second and third derivatives cover all the
/// components it reads. Costs nothing: it can be asked before an SCF.
/// \param functional The functional.
/// \returns Success, or kUnimplemented with the grid.xc.tier-refused id.
/// \ingroup qcx-grid
qcx::Result<void> CheckXcTransitionTiers(const excgrid::XcFunctional& functional);

/// Evaluates
///
///     G[D, P, S] = d/dt E_xc[D + t P] + d2/dt2 E_xc[D + t S]   at t = 0
///
/// and, on request, its derivatives. With P the relaxed difference density and
/// S the symmetric transition density of a TDDFT root, G is all of the
/// exchange-correlation part of the excitation energy's Lagrangian.
///
/// In the components q of the functional (spin densities, gradient invariants,
/// kinetic-energy densities) the integrand is
///
///     g = e_a (p_a + s2_a) + e_ab s_a s_b,
///
/// with p and s the first-order change of q by P and S, and s2 the second-order
/// change of the gradient invariants by S. Its derivative with respect to q
/// reads the third derivatives of the functional, contracted with (s, s) by
/// excgrid. The nuclear gradient has the motion of the weights, of the points
/// and of the atomic orbitals.
/// \param engine The grid, the evaluator and the functional. A grid reduced by
/// symmetry is refused: a transition density need not be totally symmetric.
/// \param densities The matrices.
/// \param request What to form.
/// \returns The evaluation; kInvalidArgument for shapes, a reduced grid or a
/// provider refusal; kUnimplemented for a functional without the tiers.
/// \ingroup qcx-grid
qcx::Result<XcTransitionEvaluation> EvaluateXcTransitionDensity(
    const XcGridEngine& engine,
    const XcTransitionDensities& densities,
    const XcTransitionRequest& request);

} // namespace qcx::grid
