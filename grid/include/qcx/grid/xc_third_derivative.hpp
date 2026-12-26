#pragma once

#include "qcx/error.hpp"

#include <excgrid/kernel.hpp>
#include <span>

namespace qcx::grid {

/// Evaluates one point through excgrid's third-derivative seam.
///
/// excgrid 0.36.0 ships the tier for a tranche of 31 functionals (the LDA and
/// GGA kernels and composites listed in the seam test, including the
/// range-separated cam_b3lyp recipe); every other functional keeps the seam's
/// default refusal. qcx's full-range engine still refuses cam_b3lyp as
/// range-separated before this seam is reached. This tree contributes no
/// contraction arithmetic of its own: a refusal is an error, never a zero-filled
/// contraction. The layout is excgrid's pair form: `rightHandSide`
/// holds K pairs (u_k, v_k) back to back, each of length m (the active
/// components), and `contracted` receives K*m values; any other size is
/// refused by excgrid as kRefusedUnsupportedCombination.
/// \param functional The functional kernel. It must outlive the call.
/// \param inputs The point's components and the mask naming them.
/// \param rightHandSide The vector to contract with, by active component.
/// \param result Filled on success; untouched otherwise.
/// \param contracted Filled on success; untouched otherwise.
/// \returns Success when the seam answers kOk; kUnimplemented carrying the
/// refusal's description otherwise.
/// \ingroup qcx-grid
qcx::Result<void> EvaluateXcKernelThirdDerivativeContraction(
    const excgrid::XcFunctional& functional,
    const excgrid::PointInputs& inputs,
    std::span<const double> rightHandSide,
    excgrid::PointResult& result,
    std::span<double> contracted);

} // namespace qcx::grid
