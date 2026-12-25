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
    // Zero-weight terms carry no operator: drop them before the parameter
    // validation, so a zeroed entry cannot demand a parameter it never uses,
    // and refuse a list that is empty after the canonicalisation.
    std::vector<KernelTerm> active;
    active.reserve(terms.size());

    for (const KernelTerm& term : terms)
    {
        if (!std::isfinite(term.coefficient))
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "a two-electron kernel term has a non-finite coefficient"});
        }

        if (term.coefficient != 0.0)
        {
            active.push_back(term);
        }
    }

    if (active.empty())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "a two-electron kernel needs a non-zero term"});
    }

    for (std::size_t t = 0; t < active.size(); ++t)
    {
        const KernelTerm& term = active[t];

        if (term.kind != KernelKind::kCoulomb &&
            (!std::isfinite(term.parameter) || !(term.parameter > 0.0)))
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "kernel term " + std::to_string(t) +
                                                  " needs a positive finite parameter"});
        }
    }

    int coulombTerms = 0;
    int erfTerms = 0;
    double coulombCoefficient = 0.0;
    double erfCoefficient = 0.0;
    bool otherKind = false;

    for (const KernelTerm& term : active)
    {
        if (term.kind == KernelKind::kCoulomb)
        {
            ++coulombTerms;
            coulombCoefficient = term.coefficient;
        } else if (term.kind == KernelKind::kErf)
        {
            ++erfTerms;
            erfCoefficient = term.coefficient;
        } else
        {
            otherKind = true;
        }
    }

    if (!otherKind && coulombTerms <= 1 && erfTerms <= 1 &&
        !std::isfinite(coulombCoefficient + erfCoefficient))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "a two-electron kernel's endpoint coefficient sum is not finite"});
    }

    return TwoElectronKernel(std::move(active));
}

std::span<const KernelTerm> TwoElectronKernel::Terms() const noexcept {
    return _terms;
}

bool TwoElectronKernel::IsPureCoulomb() const noexcept {
    return _terms.size() == 1 && _terms[0].kind == KernelKind::kCoulomb &&
           _terms[0].coefficient == 1.0;
}

bool TwoElectronKernel::IsPositiveDefinite() const noexcept {
    // The exact cone for the Coulomb-plus-erf family K(r) = A/r + B erf(w r)/r
    // is A >= 0 and A + B >= 0: the Fourier multiplier is
    // (4 pi / k^2) (A + B exp(-k^2/(4 w^2))), a linear function of
    // x = exp(-k^2/(4 w^2)) in (0, 1) whose infimum is at an endpoint. Any
    // longer or signed list outside that one-Coulomb-plus-one-erf family is
    // not certified positive definite and answers false - a mixed list such
    // as a negative Coulomb or erf term beside a positive Gaussian term can
    // turn the multiplier negative at large k.
    int coulombTerms = 0;
    int erfTerms = 0;
    double coulombCoefficient = 0.0;
    double erfCoefficient = 0.0;

    for (const KernelTerm& term : _terms)
    {
        if (term.kind == KernelKind::kCoulomb)
        {
            ++coulombTerms;
            coulombCoefficient = term.coefficient;

            continue;
        }

        if (term.kind == KernelKind::kErf)
        {
            ++erfTerms;
            erfCoefficient = term.coefficient;

            continue;
        }

        return false;
    }

    if (coulombTerms > 1 || erfTerms > 1)
    {
        return false;
    }

    return std::isfinite(coulombCoefficient + erfCoefficient) && coulombCoefficient >= 0.0 &&
           coulombCoefficient + erfCoefficient >= 0.0;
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
