// The two-electron kernel type (two_electron_kernel.hpp).

#include "qcx/integrals/two_electron_kernel.hpp"

#include <bit>
#include <cmath>
#include <string>
#include <utility>

namespace qcx::integrals {

namespace {

/// One FNV-1a step over the eight bytes of a 64-bit word.
/// \param hash The running hash.
/// \param word The word.
/// \returns The updated hash.
std::uint64_t MixWord(std::uint64_t hash, std::uint64_t word) noexcept {
    constexpr std::uint64_t kPrime = 1099511628211ULL;

    for (int byte = 0; byte < 8; ++byte)
    {
        hash ^= (word >> (8 * byte)) & 0xffU;
        hash *= kPrime;
    }

    return hash;
}

} // namespace

TwoElectronKernel::TwoElectronKernel(std::vector<KernelTerm> terms) : _terms(std::move(terms)) {}

TwoElectronKernel TwoElectronKernel::Coulomb() {
    return TwoElectronKernel(std::vector<KernelTerm>{KernelTerm{}});
}

qcx::Result<TwoElectronKernel> TwoElectronKernel::Create(std::vector<KernelTerm> terms) {
    if (terms.empty())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "a two-electron kernel needs a term"});
    }

    for (std::size_t t = 0; t < terms.size(); ++t)
    {
        const KernelTerm& term = terms[t];

        if (!std::isfinite(term.coefficient))
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "kernel term " + std::to_string(t) + " has a non-finite coefficient"});
        }

        if (term.kind != KernelKind::kCoulomb &&
            (!std::isfinite(term.parameter) || !(term.parameter > 0.0)))
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "kernel term " + std::to_string(t) +
                                                  " needs a positive finite parameter"});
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
        if (term.kind == KernelKind::kGaussianR2)
        {
            return false;
        }
    }

    return true;
}

std::uint64_t TwoElectronKernel::Fingerprint() const noexcept {
    std::uint64_t hash = 14695981039346656037ULL;

    for (const KernelTerm& term : _terms)
    {
        hash = MixWord(hash, static_cast<std::uint64_t>(term.kind));
        hash = MixWord(hash, std::bit_cast<std::uint64_t>(term.coefficient));
        hash = MixWord(hash,
                       term.kind == KernelKind::kCoulomb
                           ? 0ULL
                           : std::bit_cast<std::uint64_t>(term.parameter));
    }

    return hash;
}

} // namespace qcx::integrals
