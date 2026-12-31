#pragma once

/// \file
/// The two-electron interaction as data: a linear combination of radial
/// kernel terms. A kernel names WHICH operator an integral entry evaluates -
/// 1/r, erf(w r)/r, erfc(w r)/r, and the Gaussian kinds explicitly correlated
/// methods need - so an entry that takes one either serves the whole term
/// list or refuses it by name; it never evaluates a different operator under
/// the caller's request.
///
/// The type is the interface; which kinds an entry serves is the entry's own
/// statement. The pure Coulomb kernel is the one every existing entry serves.

#include "qcx/error.hpp"

#include <cstdint>
#include <span>
#include <vector>

namespace qcx::integrals {

/// A radial interaction kind. The values are stable: new kinds are appended.
/// \ingroup qcx-integrals
enum class KernelKind : std::uint8_t {
    kCoulomb = 0, ///< 1/r.
    kErf = 1, ///< erf(w r)/r; parameter = w.
    kErfc = 2, ///< erfc(w r)/r; parameter = w.
    kGaussian = 3, ///< exp(-g r^2); parameter = g.
    kGaussianCoulomb = 4, ///< exp(-g r^2)/r; parameter = g.
    kGaussianR2 = 5, ///< r^2 exp(-g r^2); parameter = g.
};

/// One term of a kernel: coefficient * kind(parameter).
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct KernelTerm {
    KernelKind kind = KernelKind::kCoulomb; ///< The radial kind.
    double coefficient = 1.0; ///< The term's weight.
    double parameter = 0.0; ///< w or g; ignored for kCoulomb.
};

/// A linear combination of kernel terms: the two-electron operator as data.
/// \ingroup qcx-integrals
class TwoElectronKernel {
public:
    /// The bare Coulomb operator, 1/r.
    /// \returns The one-term Coulomb kernel.
    static TwoElectronKernel Coulomb();

    /// Builds a kernel from its terms. Zero-coefficient terms carry no operator
    /// and are removed before the remaining terms are validated.
    /// \param terms The terms, in the caller's order; zero-coefficient terms
    /// are omitted from the kernel.
    /// \returns The kernel, or an Error (kInvalidArgument) for an empty list
    /// after zero terms are removed, a non-finite coefficient, a non-positive
    /// or non-finite parameter on a kind that takes one, or a non-finite
    /// endpoint coefficient sum on a single-Coulomb/single-erf kernel.
    static qcx::Result<TwoElectronKernel> Create(std::vector<KernelTerm> terms);

    /// The active terms.
    /// \returns The non-zero terms, in the caller's order.
    std::span<const KernelTerm> Terms() const noexcept;

    /// True for one kCoulomb term of coefficient exactly 1.
    /// \returns Whether the kernel is the bare Coulomb operator.
    bool IsPureCoulomb() const noexcept;

    /// For the Coulomb-plus-erf family K(r) = A/r + B erf(w r)/r (at most one
    /// term of each kind) the exact positive-semidefinite cone is A >= 0 and
    /// A + B >= 0 (the Fourier multiplier (4 pi / k^2)(A + B exp(-k^2/(4
    /// w^2))) has its infimum at an endpoint of exp(-k^2/(4 w^2)) in (0, 1)).
    /// Any other term list - a second Coulomb or erf term, or any other kind
    /// such as a Gaussian - is not certified positive definite and answers
    /// false.
    /// \returns Whether the Schwarz inequality bounds this kernel's integrals.
    bool IsPositiveDefinite() const noexcept;

    /// A stable 64-bit fingerprint of the term list (FNV-1a over the kinds and
    /// the bit patterns of the coefficients and parameters), the key a
    /// per-kernel bound or cache is filed under.
    /// \returns The fingerprint.
    std::uint64_t Fingerprint() const noexcept;

private:
    explicit TwoElectronKernel(std::vector<KernelTerm> terms);
    std::vector<KernelTerm> _terms;
};

} // namespace qcx::integrals
