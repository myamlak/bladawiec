// The tier-local index copies versus the public definitions.
//
// The Fock contraction's AVX2 unit must not define qcx::integrals::EriBlockIndex
// or PairIndexOf externally, so it carries constexpr copies in
// internal/fock_contract_index.hpp. These tests pin the copies against the
// public functions: a drift is a wrong Fock element, and the consteval corner
// sweep in fock_contract_simd.cpp catches only the corners at build time.

#include "internal/fock_contract_index.hpp"
#include "qcx/integrals/eri_block_layout.hpp"
#include "qcx/integrals/shell_pairs.hpp"

#include <cstddef>
#include <gtest/gtest.h>

namespace {

TEST(FockContractBodyTest, PairIndexCopyAgreesWithPairIndexOf) {
    for (const std::size_t n : {1, 2, 3, 4, 8, 16, 64, 256})
    {
        qcx::integrals::ShellPairList list;
        list.shells.resize(n);

        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = i; j < n; ++j)
            {
                const std::size_t expected = qcx::integrals::PairIndexOf(i, j, list);

                EXPECT_EQ(qcx::integrals::internal::BodyPairIndex(i, j, n), expected)
                    << i << "," << j << " n=" << n;
                EXPECT_EQ(qcx::integrals::internal::BodyPairIndex(j, i, n), expected)
                    << j << "," << i << " n=" << n;
            }
        }
    }
}

TEST(FockContractBodyTest, BlockIndexCopyAgreesAtTheExtremes) {
    constexpr std::size_t kSizes[] = {1, 2, 3, 6, 10, 15, 21, 28, 42, 84};

    for (const std::size_t nI : kSizes)
    {
        for (const std::size_t nJ : kSizes)
        {
            for (const std::size_t nK : kSizes)
            {
                for (const std::size_t nL : kSizes)
                {
                    const std::size_t fi[] = {0, nI / 2, nI - 1};
                    const std::size_t fj[] = {0, nJ / 2, nJ - 1};
                    const std::size_t fk[] = {0, nK / 2, nK - 1};
                    const std::size_t fl[] = {0, nL / 2, nL - 1};

                    for (const std::size_t a : fi)
                    {
                        for (const std::size_t b : fj)
                        {
                            for (const std::size_t c : fk)
                            {
                                for (const std::size_t d : fl)
                                {
                                    EXPECT_EQ(
                                        qcx::integrals::internal::BodyEriBlockIndex(
                                            a, b, c, d, nI, nJ, nK, nL),
                                        qcx::integrals::EriBlockIndex(a, b, c, d, nI, nJ, nK, nL))
                                        << a << "," << b << "," << c << "," << d << " / " << nI
                                        << "," << nJ << "," << nK << "," << nL;
                                }
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace
