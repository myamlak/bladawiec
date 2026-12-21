#pragma once

#include "qcx/error.hpp"
#include "qcx/grid/refusals.hpp"
#include "qcx/grid/xc_grid_engine.hpp"

#include <excgrid/grid_derivatives.hpp>
#include <string>
#include <string_view>

namespace qcx::grid::internal {

inline qcx::Result<void> CheckKernelDerivativeProvider(
    const excgrid::GridDerivativeProvider& provider, std::string_view label) {
    if (provider.MaxOrder() < excgrid::DerivativeOrder::kFirst)
    {
        return std::unexpected(
            qcx::Refuse(qcx::grid::refusal::kXcDerivativeProvider,
                        std::string(label) + ": the provider supplies no first-order derivatives"));
    }

    return {};
}

inline qcx::Result<void> CheckKernelDerivativeTier(const excgrid::XcFunctional& functional,
                                                   std::string_view label,
                                                   const std::string& refusal) {
    if (!refusal.empty())
    {
        return std::unexpected(
            qcx::Refuse(qcx::grid::refusal::kXcTierRefused, std::string(label) + ": " + refusal));
    }

    (void)functional;
    return {};
}

} // namespace qcx::grid::internal
