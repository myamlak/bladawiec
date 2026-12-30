#pragma once

// The value-engine kernel admission: the one home of the Coulomb-plus-erf
// family test and the refusal, shared by the batched ERI entry points, the
// Schwarz sweep and the direct J/K builder so every entry names the same
// supported set.

#include "qcx/error.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"

namespace qcx::integrals::internal {

/// True when the kernel's terms are at most one Coulomb term and at most one
/// erf term - the family the dual-channel VRR evaluates. The cone is a
/// separate query (TwoElectronKernel::IsPositiveDefinite).
/// \param kernel The kernel to classify.
/// \returns True for the Coulomb-plus-erf family.
inline bool IsCoulombErfFamily(const TwoElectronKernel& kernel) noexcept {
    int coulombTerms = 0;
    int erfTerms = 0;

    for (const KernelTerm& term : kernel.Terms())
    {
        if (term.kind == KernelKind::kCoulomb)
        {
            ++coulombTerms;
        } else if (term.kind == KernelKind::kErf)
        {
            ++erfTerms;
        } else
        {
            return false;
        }
    }

    return coulombTerms <= 1 && erfTerms <= 1;
}

/// The admission of one non-pure kernel by the value engine: the
/// Coulomb-plus-erf family inside the exact positive-semidefinite cone
/// A >= 0, A + B >= 0. Anything else refuses by name with
/// [integrals.kernel-kind-unserved].
/// \param kernel The kernel to admit.
/// \returns Success, or the named refusal.
inline qcx::Result<void> ValidateServedKernel(const TwoElectronKernel& kernel) {
    if (kernel.IsPureCoulomb())
    {
        return {};
    }

    if (!IsCoulombErfFamily(kernel))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kKernelKindUnserved,
            "the batched ERI value engine serves the Coulomb-plus-erf kernel family only"));
    }

    if (!kernel.IsPositiveDefinite())
    {
        return std::unexpected(qcx::Refuse(
            refusal::kKernelKindUnserved,
            "the batched ERI value engine serves the Coulomb-plus-erf kernel family inside the "
            "positive-semidefinite cone A >= 0, A + B >= 0"));
    }

    return {};
}

} // namespace qcx::integrals::internal
