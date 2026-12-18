#pragma once

/// \file
/// Device XC kernels around the AO evaluator: the per-point collinear
/// density components (spin densities, density-gradient invariants, kinetic
/// energy densities) contracted from the device AO values and gradients, and
/// the XC potential accumulated from the kernel's first derivatives into
/// device potential matrices.
///
/// The formulas are the host XcGridEngine's (grid/src/xc_grid_engine.cpp
/// ContractSpinDensity and AccumulatePotential): the same factorised
/// contraction and the same rank-1 plus rank-3 potential terms. Every
/// pointer is device memory; the functions launch asynchronously on the
/// stream given and report only launch failures, so a device-side fault
/// surfaces on the stream's next synchronisation.
/// \ingroup qcx-grid

#include "qcx/error.hpp"

#include <cstddef>

namespace qcx::grid {

/// Device pointers of one point batch's contracted density components.
///
/// Every array holds PointCount() doubles in point order, except the two
/// gradient arrays which hold PointCount() * 3 doubles in point-major order
/// (x, y, z per point). Public aggregate: the fields are the API.
/// \ingroup qcx-grid
struct XcDeviceComponentView {
    double* rhoAlpha = nullptr; ///< Alpha spin density per point.
    double* rhoBeta = nullptr; ///< Beta spin density per point.
    double* sigmaAa = nullptr; ///< grad(rhoAlpha) . grad(rhoAlpha) per point.
    double* sigmaAb = nullptr; ///< grad(rhoAlpha) . grad(rhoBeta) per point.
    double* sigmaBb = nullptr; ///< grad(rhoBeta) . grad(rhoBeta) per point.
    double* tauAlpha = nullptr; ///< Alpha kinetic-energy density per point.
    double* tauBeta = nullptr; ///< Beta kinetic-energy density per point.
    double* gradientAlpha = nullptr; ///< grad(rhoAlpha), pointCount * 3.
    double* gradientBeta = nullptr; ///< grad(rhoBeta), pointCount * 3.
};

/// Device pointers of the XC kernel's per-point first derivatives (the
/// eight-value excgrid batch output without the energy density).
/// Public aggregate: the fields are the API.
/// \ingroup qcx-grid
struct XcDevicePointDerivativesView {
    const double* vrhoAlpha = nullptr; ///< d(exc)/d(rhoAlpha) per point.
    const double* vrhoBeta = nullptr; ///< d(exc)/d(rhoBeta) per point.
    const double* vsigmaAa = nullptr; ///< d(exc)/d(sigmaAa) per point.
    const double* vsigmaAb = nullptr; ///< d(exc)/d(sigmaAb) per point.
    const double* vsigmaBb = nullptr; ///< d(exc)/d(sigmaBb) per point.
    const double* vtauAlpha = nullptr; ///< d(exc)/d(tauAlpha) per point.
    const double* vtauBeta = nullptr; ///< d(exc)/d(tauBeta) per point.
};

/// Contracts both spin density matrices with a device AO batch and writes
/// the per-point density components.
///
/// For each point i and spin s the kernel computes, exactly as the host
/// ContractSpinDensity,
///     rho_s       = sum_mu nu D_s(mu, nu) phi_mu(i) phi_nu(i)
///     grad rho_s  = sum_mu nu D_s(mu, nu) (grad phi_mu(i) phi_nu(i)
///                                          + phi_mu(i) grad phi_nu(i))
///     tau_s       = 1/2 sum_mu nu D_s(mu, nu) grad phi_mu(i) . grad phi_nu(i)
/// and then the three sigma invariants from the two gradients. Both
/// density matrices are read in the caller's row-major AO order. The host
/// expression is exact for a non-symmetric density matrix, and so is this.
/// \param deviceValues Device AO values, pointCount * aoCount doubles,
/// point-major (value of AO mu at point i at i * aoCount + mu).
/// \param deviceGradients Device AO gradients, pointCount * aoCount * 3
/// doubles, mu-major per point ((i * aoCount + mu) * 3 + axis).
/// \param deviceDensityAlpha Device alpha spin density, aoCount x aoCount
/// doubles, row-major: D(mu, nu) at mu * aoCount + nu.
/// \param deviceDensityBeta Device beta spin density, same shape and order.
/// \param pointCount Number of points; zero is a no-op.
/// \param aoCount Number of AO functions; must be positive.
/// \param outputs Device arrays receiving the components (see
/// XcDeviceComponentView).
/// \param stream Optional CUDA stream (nullptr = the default stream).
/// \returns Nothing, or kInvalidArgument for a null pointer or a zero
/// aoCount, kDeviceError for a launch failure.
/// \ingroup qcx-grid
qcx::Result<void> ContractXcDensities(const double* deviceValues,
                                      const double* deviceGradients,
                                      const double* deviceDensityAlpha,
                                      const double* deviceDensityBeta,
                                      std::size_t pointCount,
                                      std::size_t aoCount,
                                      const XcDeviceComponentView& outputs,
                                      void* stream = nullptr);

/// Accumulates the XC potential of one point batch into device potential
/// matrices, one per spin.
///
/// For each point i and spin s the kernel adds, exactly as the host
/// AccumulatePotential,
///     V_s(mu, nu) += weight_i [ (vrho_s phi_mu + G_s . grad phi_mu) phi_nu
///                              + phi_mu (G_s . grad phi_nu)
///                              + 1/2 vtau_s grad phi_mu . grad phi_nu ]
/// with G_s = 2 vsigma_ss grad rho_s + vsigma_ab grad rho_other. The term is
/// symmetric in (mu, nu) by construction; a zero vtau_s skips the tau term
/// exactly as the host does. The sums wait on the caller: the potential
/// matrices must hold their previous content on entry (zeroed for a fresh
/// integration) and are updated with device double atomic additions, so the
/// addition order across points is not fixed.
/// \param deviceValues Device AO values, pointCount * aoCount doubles.
/// \param deviceGradients Device AO gradients, pointCount * aoCount * 3
/// doubles, mu-major per point.
/// \param deviceGradientAlpha Device alpha density gradient, pointCount * 3
/// doubles, point-major (the contracted component).
/// \param deviceGradientBeta Device beta density gradient, same layout.
/// \param derivatives Device pointers of the kernel's per-point first
/// derivatives (see XcDevicePointDerivativesView).
/// \param deviceWeights Device quadrature weights, pointCount doubles.
/// \param pointCount Number of points; zero is a no-op.
/// \param aoCount Number of AO functions; must be positive.
/// \param devicePotentialAlpha Device alpha potential, aoCount x aoCount
/// doubles, row-major; accumulated into.
/// \param devicePotentialBeta Device beta potential, same shape and order;
/// accumulated into.
/// \param stream Optional CUDA stream (nullptr = the default stream).
/// \returns Nothing, or kInvalidArgument for a null pointer or a zero
/// aoCount, kDeviceError for a launch failure. Requires compute capability
/// 6.0 or later (hardware double atomicAdd).
/// \ingroup qcx-grid
qcx::Result<void> AccumulateXcPotential(const double* deviceValues,
                                        const double* deviceGradients,
                                        const double* deviceGradientAlpha,
                                        const double* deviceGradientBeta,
                                        const XcDevicePointDerivativesView& derivatives,
                                        const double* deviceWeights,
                                        std::size_t pointCount,
                                        std::size_t aoCount,
                                        double* devicePotentialAlpha,
                                        double* devicePotentialBeta,
                                        void* stream = nullptr);

} // namespace qcx::grid
