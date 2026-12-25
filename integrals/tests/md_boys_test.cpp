#include "internal/md_boys.hpp"

#include <array>
#include <boys/options.hpp>
#include <boys/reference.hpp>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>

// The Boys library tests its own accuracy. What is tested here is this
// program's way into it: the calls of internal/md_boys.hpp, at the instruction
// set that this build compiles or chooses.

namespace {

// Both sides of the places where the library changes its method, and zero.
constexpr std::array kArguments{
    0.0, 1e-9, 0.03, 0.5, 3.7, 11.9, 31.99, 32.0, 57.3, 105.9, 106.0, 940.0};
constexpr int kTop = 24;

// The guarantee holds where F_n(x) is a normal number of the type.
template <typename T> void ExpectValue(T value, boys::reference::Pair exact, double bound) {
    if (exact.high >= static_cast<double>(std::numeric_limits<T>::min()))
    {
        EXPECT_LE(boys::reference::Error(value, exact), bound);
    }
}

template <typename T> void ExpectWithin(double bound) {
    for (const double x : kArguments)
    {
        boys::reference::Pair exact[boys::reference::kTop + 1];
        boys::reference::AllOrders(x, exact);

        for (int nmax = 0; nmax <= kTop; ++nmax)
        {
            std::array<T, kTop + 1> values{};
            qcx::integrals::internal::BoysOrders(nmax, x, values.data());

            for (int n = 0; n <= nmax; ++n)
            {
                SCOPED_TRACE(testing::Message()
                             << "x = " << x << ", highest order " << nmax << ", order " << n);
                ExpectValue(values[static_cast<std::size_t>(n)], exact[n], bound);
            }
        }

        std::array<T, 9> known{};
        qcx::integrals::internal::BoysOrders<8>(x, known.data());

        for (int n = 0; n <= 8; ++n)
        {
            SCOPED_TRACE(testing::Message() << "x = " << x << ", order " << n << " of 8");
            ExpectValue(known[static_cast<std::size_t>(n)], exact[n], bound);
        }
    }
}

} // namespace

TEST(MdBoysTest, DoubleKeepsTheGuaranteeOfTheLibrary) {
    ExpectWithin<double>(boys::kRelativeBound);
}

TEST(MdBoysTest, SinglePrecisionAddsOneRounding) {
    ExpectWithin<float>(boys::kRelativeBound + 0x1p-24);
}

TEST(MdBoysTest, OrderZeroAlone) {
    for (const double x : kArguments)
    {
        boys::reference::Pair exact[boys::reference::kTop + 1];
        boys::reference::AllOrders(x, exact);
        EXPECT_LE(boys::reference::Error(qcx::integrals::internal::BoysZero(x), exact[0]),
                  boys::kRelativeBound)
            << "x = " << x;
    }
}
