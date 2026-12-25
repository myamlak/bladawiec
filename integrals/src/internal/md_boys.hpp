#pragma once

// The one place where the integral code calls the Boys library (external/boys).
//
// The library is header-only and compiles into the kernel at the program's
// instruction set. A build with QCX_ISA=dispatch has kernels for the x86-64
// baseline alone, so there the calls go to boys::compiled, which carries every
// instruction set and chooses at run time.
//
// The certified fp32 pipeline takes double precision values too and rounds each
// one once. With an argument rounded to float, F_n(x) at large x would already
// carry an error of (n + 1/2) 2^-24, which grows with the order.

#if QcxIsaDispatch
#include <boys/compiled.hpp>
#else
#include <boys/boys.hpp>
#endif

#include <type_traits>

namespace qcx::integrals::internal {

/// F_0(x)..F_nmax(x) into \p out, for an order known at run time.
/// \tparam T double or float, the working type of the pipeline. The relative
/// error of every normal value is at most 1e-14 (the library's guarantee in
/// double), and in float one rounding (2^-24) more.
/// \param nmax The highest order, 0..boys::kMaxOrder.
/// \param x The argument, zero or positive.
/// \param out The nmax + 1 values.
template <typename T> inline void BoysOrders(int nmax, double x, T* out) noexcept {
    static_assert(std::is_same_v<T, double> || std::is_same_v<T, float>);

    if constexpr (std::is_same_v<T, double>)
    {
#if QcxIsaDispatch
        boys::compiled::AllOrders(nmax, x, out);
#else
        boys::AllOrders(nmax, x, out);
#endif
    } else
    {
        double values[boys::kMaxOrder + 1];
        BoysOrders(nmax, x, values);

        for (int n = 0; n <= nmax; ++n)
        {
            out[n] = static_cast<T>(values[n]);
        }
    }
}

/// The same for an order known at compile time.
/// \tparam kMax The highest order.
/// \tparam T double or float.
/// \param x The argument, zero or positive.
/// \param out The kMax + 1 values.
template <int kMax, typename T> inline void BoysOrders(double x, T* out) noexcept {
    static_assert(std::is_same_v<T, double> || std::is_same_v<T, float>);

    if constexpr (std::is_same_v<T, double>)
    {
#if QcxIsaDispatch
        boys::compiled::AllOrders(kMax, x, out);
#else
        boys::AllOrders<kMax>(x, out);
#endif
    } else
    {
        double values[kMax + 1];
        BoysOrders<kMax>(x, values);

        for (int n = 0; n <= kMax; ++n)
        {
            out[n] = static_cast<T>(values[n]);
        }
    }
}

/// F_0(x).
/// \param x The argument, zero or positive.
/// \returns The value.
inline double BoysZero(double x) noexcept {
#if QcxIsaDispatch
    return boys::compiled::Single(0, x);
#else
    return boys::Single<0>(x);
#endif
}

} // namespace qcx::integrals::internal
