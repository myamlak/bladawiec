#pragma once
/// \file
/// The two-electron interaction as data (the S6 seam of D1): a linear combination of
/// radial kernel terms. The MD engine reaches a kernel through one seed hook - each term
/// contributes its engine-normalised derivative ladder g_n = (2 d/ds)^n f(s) / (-2 alpha)^n
/// to the Hermite seeds, and the existing recursion (md_vrr.hpp) runs unchanged. For
/// kCoulomb g_n is the Boys ladder K F_n(alpha s) - today's seed - so the pure-Coulomb
/// kernel takes today's code path and no existing number moves (witnessed by
/// qcx-eri-digest, tools/eri_digest).
///
/// No Eigen in this header (integrals public headers keep Eigen implementation-only).

#include "qcx/error.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace qcx::integrals {

/// A radial interaction kind. Values are stable: new kinds are appended, never renumbered.
/// \ingroup qcx-integrals
enum class KernelKind : std::uint8_t {
    kCoulomb = 0, ///< 1/r.
    kErf = 1, ///< erf(w r)/r; parameter = w.
    kErfc = 2, ///< erfc(w r)/r; parameter = w.
    kGaussian = 3, ///< exp(-g r^2); parameter = g.
    kGaussianCoulomb = 4, ///< exp(-g r^2)/r; parameter = g.
    kGaussianR2 = 5, ///< r^2 exp(-g r^2); parameter = g.
};

/// One term c * k(r; parameter) of a kernel.
/// \ingroup qcx-integrals
struct KernelTerm {
    KernelKind kind = KernelKind::kCoulomb; ///< The radial form.
    double coefficient = 1.0; ///< The linear coefficient c.
    double parameter = 0.0; ///< w (erf, erfc) or g (Gaussian kinds); ignored for kCoulomb.
};

/// A linear combination of kernel terms: the operator as data.
/// \ingroup qcx-integrals
class TwoElectronKernel {
public:
    /// The bare Coulomb operator 1/r12.
    /// \returns The one-term Coulomb kernel.
    static TwoElectronKernel Coulomb();

    /// Builds a kernel from its terms.
    /// \param terms The terms; non-empty, every coefficient finite, and a positive finite
    /// parameter for every kind that takes one.
    /// \returns The kernel, or an Error (kInvalidArgument).
    static qcx::Result<TwoElectronKernel> Create(std::vector<KernelTerm> terms);

    /// The terms, in the order given.
    /// \returns The term list.
    std::span<const KernelTerm> Terms() const noexcept;

    /// True for exactly one kCoulomb term of coefficient 1: the kernel the engine serves
    /// through its unchanged Coulomb path.
    /// \returns Whether the kernel is the bare Coulomb operator.
    bool IsPureCoulomb() const noexcept;

    /// False when any kGaussianR2 term is present (or any coefficient is negative): the
    /// Cauchy-Schwarz bound does not hold and screening must not assume it.
    /// \returns Whether the operator is positive definite by construction.
    bool IsPositiveDefinite() const noexcept;

    /// A stable 64-bit key over (kind, coefficient bits, parameter bits) of every term:
    /// keys per-kernel Schwarz bounds and caches.
    /// \returns The fingerprint.
    std::uint64_t Fingerprint() const noexcept;

private:
    explicit TwoElectronKernel(std::vector<KernelTerm> terms);
    std::vector<KernelTerm> _terms;
};

} // namespace qcx::integrals
