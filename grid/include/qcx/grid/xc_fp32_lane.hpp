#pragma once

/// \file
/// The CPU fp32 exchange-correlation lane: a closed-shell LDA/GGA integration
/// whose AO values, density contraction, kernel output handling and potential
/// assembly run in binary32 in spatial blocks, with the excgrid functional
/// kernel itself still evaluated in double precision and an fp64 reduction at
/// the end of every block.
///
/// The lane evaluates the same closed-shell energy and restricted potential as
/// the engine's dense closed-shell entry point (the D/2 spin split and the
/// V = (V_alpha + V_beta) / 2 chain rule, with the restricted potential
/// dE/dD for the spin-summed density). Its certified assembly bound covers the
/// floating-point rounding of the binary32 arithmetic after the point's kernel
/// values are taken as data: the kernel output casts, every arithmetic step of
/// the restricted-potential assembly, the energy and potential multiplications
/// and block accumulations, and the per-block reduction into double. The
/// rounding of the point quantities that feed the kernel (the binary32 AO
/// values, density contraction and density gradients) is reported as a
/// separate per-point estimate (pointQuantityBound); its propagation through a
/// general functional kernel is not certified, because that needs a bound of
/// the kernel's second derivative over the point-input neighbourhood (the
/// interval tier-2 build). The density matrix is taken as given input.

#include "qcx/error.hpp"
#include "qcx/grid/xc_grid_engine.hpp"

#include <Eigen/Core>
#include <cstddef>

namespace qcx::grid {

/// The fp32 XC lane's result.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-grid
struct XcFp32LaneResult {
    /// The XC energy, Hartree, fp64 reduced.
    double energy = 0.0;
    /// The restricted potential dE/dD (spin-summed density), n x n, fp64
    /// reduced.
    Eigen::MatrixXd potential;
    /// Certified bound on the energy's binary32 assembly rounding (the kernel
    /// values taken as data).
    double energyAssemblyBound = 0.0;
    /// Certified bound on each potential element's binary32 assembly rounding
    /// (the kernel values taken as data).
    double potentialAssemblyBound = 0.0;
    /// The maximum over the grid points of a per-point a-priori estimate of
    /// the binary32 rounding of the point quantities fed to the kernel (the
    /// contracted density and the squared gradient invariant, against the
    /// same binary32 AO values and gradients contracted in double). It is an
    /// estimate, not a certified bound, and it is not a potential-element or
    /// total-energy bound: it must not be added to the assembly bounds and does
    /// not account for the kernel's response to the perturbed inputs.
    double pointQuantityBound = 0.0;
    /// Grid points visited.
    std::size_t points = 0;
};

/// Integrates a closed-shell LDA/GGA functional through the CPU binary32
/// assembly lane.
///
/// Walks the engine's dense grid blocks; at every point the AO values and
/// gradients (when the functional uses them) come from the engine's evaluator,
/// are cast to binary32 and contracted with the binary32 half density; the
/// kernel is called in double through excgrid::XcFunctional::EvaluatePoint;
/// its outputs are cast to binary32 and the energy and restricted potential
/// are accumulated in binary32 within the block, then reduced into fp64.
/// \param engine The engine whose grid, evaluator and functional are used.
/// \param density The spin-summed closed-shell density, AOCount() x
/// AOCount(), symmetric and finite; split as D_alpha = D_beta = D / 2.
/// \returns The energy, restricted potential and bounds, or an Error:
/// kInvalidArgument for a mis-shaped, non-finite or non-symmetric density;
/// kUnimplemented for a functional that reads the kinetic-energy density
/// (tau) or whose kernel refuses the point inputs.
/// \ingroup qcx-grid
qcx::Result<XcFp32LaneResult> EvaluateClosedShellXcFp32Lane(const XcGridEngine& engine,
                                                            const Eigen::MatrixXd& density);

} // namespace qcx::grid
