#include "qcx/integrals/two_electron_kernel.hpp"

#include <bit>
#include <cmath>
#include <string>
#include <utility>

namespace qcx::integrals {

TwoElectronKernel::TwoElectronKernel(std::vector<KernelTerm> terms) : _terms(std::move(terms)) {}

TwoElectronKernel TwoElectronKernel::Coulomb() {
    return TwoElectronKernel({KernelTerm{KernelKind::kCoulomb, 1.0, 0.0}});
}

qcx::Result<TwoElectronKernel> TwoElectronKernel::Create(std::vector<KernelTerm> terms) {
    if (terms.empty())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "a kernel needs at least one term"});
    }

    for (const KernelTerm& term : terms)
    {
        if (static_cast<int>(term.kind) > static_cast<int>(KernelKind::kGaussianR2))
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument, "unknown kernel kind"});
        }

        if (!std::isfinite(term.coefficient))
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument, "kernel coefficient is not finite"});
        }

        if (term.kind != KernelKind::kCoulomb &&
            !(std::isfinite(term.parameter) && term.parameter > 0.0))
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "kernel parameter must be positive and finite"});
        }
    }

    return TwoElectronKernel(std::move(terms));
}

std::span<const KernelTerm> TwoElectronKernel::Terms() const noexcept {
    return _terms;
}

bool TwoElectronKernel::IsPureCoulomb() const noexcept {
    return _terms.size() == 1 && _terms[0].kind == KernelKind::kCoulomb &&
           _terms[0].coefficient == 1.0;
}

bool TwoElectronKernel::IsPositiveDefinite() const noexcept {
    for (const KernelTerm& term : _terms)
    {
        if (term.kind == KernelKind::kGaussianR2 || term.coefficient < 0.0)
        {
            return false;
        }
    }

    return true;
}

std::uint64_t TwoElectronKernel::Fingerprint() const noexcept {
    // FNV-1a over the bit patterns: equal kernels hash equal, and a parameter that differs
    // in the last bit is a different kernel (its Schwarz bounds differ too).
    std::uint64_t hash = 1469598103934665603ULL;
    const auto mix = [&hash](std::uint64_t word) {
        for (int byte = 0; byte < 8; ++byte)
        {
            hash ^= (word >> (8 * byte)) & 0xFFU;
            hash *= 1099511628211ULL;
        }
    };

    for (const KernelTerm& term : _terms)
    {
        mix(static_cast<std::uint64_t>(term.kind));
        mix(std::bit_cast<std::uint64_t>(term.coefficient));
        mix(std::bit_cast<std::uint64_t>(term.parameter));
    }

    return hash;
}

} // namespace qcx::integrals
