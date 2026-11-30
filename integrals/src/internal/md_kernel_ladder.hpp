#pragma once

// The S6 seed hook of the MD engine: the engine-normalised derivative ladder of a kernel.
//
// For a radial kernel with base integral f(s), s = |P-Q|^2, the Hermite integrals obey the
// kernel-independent recursion R^(n)_{t+e} = X R^(n+1)_t + t R^(n+1)_{t-e} with seeds
// f_n = (2 d/ds)^n f. The engine writes that recursion with the factor -2 alpha pulled out
// ([t]^(m) = R^(m)_t / (-2 alpha)^m, md_vrr.hpp), so it consumes the seeds
//
//     g_n = f_n / (-2 alpha)^n,     alpha = p q / (p + q).
//
// Every kind's g_n is closed form and every ratio in it is in [0, 1], so no kind divides by
// a power of alpha (the conditioning is the Coulomb ladder's):
//
//   kCoulomb          K F_n(a s)
//   kErf              K sqrt(w^2/(a+w^2)) (a_w/a)^n F_n(a_w s),  a_w = a w^2/(a+w^2)
//   kErfc             kCoulomb - kErf
//   kGaussian         K' (a/(a+g))^{3/2} (b/a)^n e^{-b s},  b = a g/(a+g),  K' = K sqrt(pi/a)/2
//   kGaussianCoulomb  K a/(a+g) e^{-b s} sum_k C(n,k) (b/a)^{n-k} (k_/a)^k F_k(k_ s),
//                     k_ = a^2/(a+g)  (b + k_ = a: a binomial mean of Boys values)
//   kGaussianR2       K' (a/(a+g))^{3/2} e^{-b s} [(b/a)^n (c0 + c1 s) - (n/a)(b/a)^{n-1} c1],
//                     c0 = 3/(2(a+g)), c1 = a^2/(a+g)^2   (= -d/dg of the kGaussian row)
//
// K = 2 pi^{5/2}/(p q sqrt(p+q)) E_ab E_cd is the caller's existing prefactor. Derivation
// and an independent check (Gauss-Hermite + t-quadrature, s..d quartets, all six kinds to
// <= 1.6e-13 relative): Q-627 scripts/kernel_ladders.py.

#include "qcx/integrals/boys.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"

#include <cmath>
#include <numbers>

namespace qcx::integrals::internal {

/// Adds coefficient * g_0..g_nmax / K of one term into \p ratio (the caller multiplies by K).
inline void AddKernelTermLadder(const KernelTerm& term,
                                double alpha,
                                double s,
                                int nmax,
                                double* ratio) noexcept {
    double boysValues[kMaxBoysOrder + 1];
    const double c = term.coefficient;

    switch (term.kind)
    {
    case KernelKind::kCoulomb:
        BoysAllOrders(nmax, alpha * s, boysValues);
        for (int n = 0; n <= nmax; ++n)
        {
            ratio[n] += c * boysValues[n];
        }
        return;
    case KernelKind::kErf:
    case KernelKind::kErfc: {
        const double w2 = term.parameter * term.parameter;
        const double aw = alpha * w2 / (alpha + w2);
        const double scale = std::sqrt(w2 / (alpha + w2));
        const double step = aw / alpha;
        BoysAllOrders(nmax, aw * s, boysValues);
        double erfPart[kMaxBoysOrder + 1];
        double power = 1.0;
        for (int n = 0; n <= nmax; ++n)
        {
            erfPart[n] = scale * power * boysValues[n];
            power *= step;
        }
        if (term.kind == KernelKind::kErf)
        {
            for (int n = 0; n <= nmax; ++n)
            {
                ratio[n] += c * erfPart[n];
            }
            return;
        }
        BoysAllOrders(nmax, alpha * s, boysValues);
        for (int n = 0; n <= nmax; ++n)
        {
            ratio[n] += c * (boysValues[n] - erfPart[n]);
        }
        return;
    }
    case KernelKind::kGaussian:
    case KernelKind::kGaussianR2: {
        const double g = term.parameter;
        const double beta = alpha * g / (alpha + g);
        const double step = beta / alpha;
        const double base = 0.5 * std::sqrt(std::numbers::pi / alpha) *
                            std::pow(alpha / (alpha + g), 1.5) * std::exp(-beta * s);
        if (term.kind == KernelKind::kGaussian)
        {
            double power = 1.0;
            for (int n = 0; n <= nmax; ++n)
            {
                ratio[n] += c * base * power;
                power *= step;
            }
            return;
        }
        const double c0 = 1.5 / (alpha + g);
        const double c1 = alpha * alpha / ((alpha + g) * (alpha + g));
        double power = 1.0; // step^n
        double powerBelow = 0.0; // step^(n-1), 0 at n = 0
        for (int n = 0; n <= nmax; ++n)
        {
            const double value =
                power * (c0 + c1 * s) - static_cast<double>(n) / alpha * powerBelow * c1;
            ratio[n] += c * base * value;
            powerBelow = power;
            power *= step;
        }
        return;
    }
    case KernelKind::kGaussianCoulomb: {
        const double g = term.parameter;
        const double beta = alpha * g / (alpha + g);
        const double kappa = alpha * alpha / (alpha + g);
        const double amp = alpha / (alpha + g) * std::exp(-beta * s);
        const double u = beta / alpha; // u + v == 1
        const double v = kappa / alpha;
        BoysAllOrders(nmax, kappa * s, boysValues);
        // sum_k C(n,k) u^(n-k) v^k F_k, row by row of Pascal's triangle: b_k^(n) holds the
        // weight of F_k at order n, b^(n+1)_k = u b^(n)_k + v b^(n)_{k-1}.
        double weights[kMaxBoysOrder + 2] = {};
        weights[0] = 1.0;
        for (int n = 0; n <= nmax; ++n)
        {
            double sum = 0.0;
            for (int k = 0; k <= n; ++k)
            {
                sum += weights[k] * boysValues[k];
            }
            ratio[n] += c * amp * sum;
            for (int k = n + 1; k >= 1; --k)
            {
                weights[k] = u * weights[k] + v * weights[k - 1];
            }
            weights[0] *= u;
        }
        return;
    }
    }
}

/// The engine seeds of a whole kernel: seeds[n] = K * sum_terms c_t g_n(t) / K, n = 0..nmax.
inline void KernelLadderSeeds(const TwoElectronKernel& kernel,
                              double alpha,
                              double s,
                              double prefactor,
                              int nmax,
                              double* seeds) noexcept {
    double ratio[kMaxBoysOrder + 1] = {};

    for (const KernelTerm& term : kernel.Terms())
    {
        AddKernelTermLadder(term, alpha, s, nmax, ratio);
    }

    for (int n = 0; n <= nmax; ++n)
    {
        seeds[n] = prefactor * ratio[n];
    }
}

} // namespace qcx::integrals::internal
