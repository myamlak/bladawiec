#pragma once

// The tier admission and component helpers the AO XC kernel actions share
// (xc_kernel_action.cpp, xc_kernel_many.cpp): the same required-mask list,
// the same refusal text and the same kUnimplemented answer for a functional
// whose second-derivative tier cannot serve its required mask.

#include "qcx/error.hpp"
#include "qcx/grid/refusals.hpp"

#include <cstdint>
#include <excgrid/kernel.hpp>
#include <string>
#include <vector>

namespace qcx::grid::internal {

/// The second-derivative tier answers for the components the functional reads,
/// so the active set is the required mask in identifier order.
/// \param required The functional's required mask.
/// \returns The components, identifier order.
inline std::vector<excgrid::Component> RequiredComponents(const excgrid::ComponentMask& required) {
    std::vector<excgrid::Component> active;

    for (std::uint8_t bit = 0; bit < excgrid::kComponentCapacity; ++bit)
    {
        const auto id = static_cast<excgrid::Component>(bit);

        if (required.Test(id))
        {
            active.push_back(id);
        }
    }

    return active;
}

/// The component names a refusal lists, in identifier order.
/// \param mask The mask.
/// \returns The names, comma separated.
inline std::string ComponentNames(const excgrid::ComponentMask& mask) {
    std::string names;

    for (std::uint8_t bit = 0; bit < excgrid::kComponentCapacity; ++bit)
    {
        const auto id = static_cast<excgrid::Component>(bit);

        if (!mask.Test(id))
        {
            continue;
        }

        if (!names.empty())
        {
            names += ", ";
        }

        names += std::string(excgrid::Describe(id).name);
    }

    return names;
}

/// The refusal a functional without a usable tier earns, or an empty string.
/// \param functional The functional kernel.
/// \returns The refusal text, or empty when the tier serves the mask.
inline std::string TierRefusal(const excgrid::XcFunctional& functional) {
    const excgrid::ComponentMask required = functional.RequiredMask();
    const excgrid::ComponentMask spanned = functional.SecondDerivativeMask();

    if (required.bits == 0)
    {
        return "the functional reads no components";
    }

    const excgrid::KernelStatus status =
        excgrid::SecondDerivativeStatus(required, required, spanned);

    if (status == excgrid::KernelStatus::kRefusedUnsupportedCapability)
    {
        return "the functional has no second-derivative tier";
    }

    if (status == excgrid::KernelStatus::kRefusedSecondDerivativeCoverage)
    {
        const excgrid::ComponentMask missing =
            excgrid::UnspannedRequestComponents(required, required, spanned);

        return "the second-derivative tier does not span " + ComponentNames(missing);
    }

    // A functional naming a component outside the collinear supply cannot be
    // handed its inputs, whatever its tier covers.
    const excgrid::ComponentMask outside =
        excgrid::ComponentMask{required.bits & ~excgrid::ComponentMask::Collinear().bits};

    if (outside.bits != 0)
    {
        return "the functional reads a component outside the collinear supply: " +
               ComponentNames(outside);
    }

    return {};
}

/// Admits a functional's second-derivative tier or builds its refusal error.
/// \param functional The functional kernel.
/// \param action The entry's name for the message ("XcKernelAction", ...).
/// \returns Success, or kUnimplemented carrying the named refusal.
inline qcx::Result<void> CheckKernelTier(const excgrid::XcFunctional& functional,
                                         const char* action) {
    const std::string refusal = TierRefusal(functional);

    if (!refusal.empty())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kXcTierRefused, std::string(action) + ": " + refusal));
    }

    return {};
}

} // namespace qcx::grid::internal
