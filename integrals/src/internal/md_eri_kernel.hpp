#pragma once

// The internal hot-loop descriptor of a served two-electron kernel and the
// stable kappa evaluation shared by the derivative kernel builders. The
// public TwoElectronKernel owns the term semantics, admission and fingerprint;
// this descriptor carries only the coefficients and the range-separation
// parameter each primitive quadruple reads.

#include "kernel_validation.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"

#include <algorithm>
#include <cmath>
#include <utility>

namespace qcx::integrals::internal {

/// The Coulomb-plus-erf kernel K(r) = A/r + B erf(omega r)/r in the derivative
/// builders' form, after the served-family admission.
struct MdEriKernel {
    double fullCoulomb = 1.0; ///< A, the 1/r coefficient.
    double erfCoefficient = 0.0; ///< B, the erf(omega r)/r coefficient.
    double omega = 0.0; ///< omega in bohr^-1; ignored when B == 0.

    /// True when the erf channel carries a non-zero coefficient.
    /// \returns Whether the erf channel is present.
    bool HasErf() const noexcept {
        return erfCoefficient != 0.0;
    }

    /// True for the unit-Coulomb kernel the legacy derivative path serves.
    /// \returns Whether the kernel is exactly 1/r.
    bool IsPureCoulomb() const noexcept {
        return fullCoulomb == 1.0 && !HasErf();
    }

    /// The positive-operator majorant M = max(A, A + B) of the Fourier
    /// multiplier (4 pi / k^2)(A + B exp(-k^2/(4 omega^2))).
    /// \returns The majorant coefficient.
    double Majorant() const noexcept {
        return std::max(fullCoulomb, fullCoulomb + erfCoefficient);
    }
};

/// Builds the internal descriptor of a public kernel after the served-family
/// admission (the Coulomb-plus-erf family in the cone A >= 0, A + B >= 0).
/// \param kernel The public two-electron kernel.
/// \returns The descriptor, or the admission or endpoint-validation error.
inline qcx::Result<MdEriKernel> MakeMdEriKernel(const TwoElectronKernel& kernel) {
    const auto admitted = ValidateServedKernel(kernel);

    if (!admitted.has_value())
    {
        return std::unexpected(admitted.error());
    }

    MdEriKernel out;
    out.fullCoulomb = 0.0;

    for (const KernelTerm& term : kernel.Terms())
    {
        if (term.kind == KernelKind::kCoulomb)
        {
            out.fullCoulomb = term.coefficient;
        } else if (term.kind == KernelKind::kErf)
        {
            out.erfCoefficient = term.coefficient;
            out.omega = term.parameter;
        }
    }

    if (!std::isfinite(out.fullCoulomb) || !std::isfinite(out.erfCoefficient) ||
        !std::isfinite(out.fullCoulomb + out.erfCoefficient) || !std::isfinite(out.Majorant()))
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "integrals: the two-electron kernel's endpoint coefficients are not finite"});
    }

    return out;
}

/// Evaluates kappa = omega^2/(omega^2 + rho) without squaring the larger of
/// omega and sqrt(rho). For finite positive omega and rho the result lies in
/// [0, 1]; an underflow to zero is the small-omega zero limit.
/// \param rho The pair-pair exponent p q / (p + q).
/// \param omega The range-separation parameter in bohr^-1.
/// \returns kappa in [0, 1].
inline double StableKappa(double rho, double omega) noexcept {
    const double rootRho = std::sqrt(rho);

    if (omega >= rootRho)
    {
        const double ratio = rootRho / omega;
        return 1.0 / (1.0 + ratio * ratio);
    }

    const double ratio = omega / rootRho;
    return (ratio * ratio) / (1.0 + ratio * ratio);
}

} // namespace qcx::integrals::internal
