// LinK exchange screen unit tests (internal/link_walk.hpp): the first-
// qualifying-block dedupe rule, the list construction and sort orders, the
// walk's set identity with the exchange-only QuartetDensityGate, the
// asymmetric-density table, and the ScreenAllLink routing partition.

#include "h2o_sto3g.hpp"
#include "internal/fock_screen.hpp"
#include "internal/link_walk.hpp"
#include "qcx/integrals/accuracy.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/screening.hpp"
#include "qcx/integrals/shell_pairs.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <gtest/gtest.h>
#include <utility>
#include <vector>

namespace {

using qcx::integrals::AccuracyPreset;
using qcx::integrals::BuildShellPairs;
using qcx::integrals::ComputeSchwarzBounds;
using qcx::integrals::DensityThreshold;
using qcx::integrals::FockBuildOptions;
using qcx::integrals::ShellPairList;
using qcx::integrals::internal::BuildLinkLists;
using qcx::integrals::internal::BuildLinkStaticLists;
using qcx::integrals::internal::BuildShellPairMaxDensity;
using qcx::integrals::internal::CanonicalPairIndexOf;
using qcx::integrals::internal::ComputeQuartetDensityWeights;
using qcx::integrals::internal::kCertifiedEpsilon;
using qcx::integrals::internal::kClassAmplification;
using qcx::integrals::internal::kLinkThresholdGuard;
using qcx::integrals::internal::LinkLists;
using qcx::integrals::internal::LinkStaticLists;
using qcx::integrals::internal::LinkWalkCounters;
using qcx::integrals::internal::MdPairData;
using qcx::integrals::internal::QuartetDensityGate;
using qcx::integrals::internal::ScreenAllLink;
using qcx::integrals::internal::ScreeningContext;
using qcx::integrals::internal::WalkLinkCandidates;

struct WaterFixture {
    ShellPairList pairList;
    std::vector<double> schwarz;
    std::size_t nFunctions = 0;
};

qcx::Result<WaterFixture> MakeWaterFixture() {
    auto molecule = qcx::testing::MakeH2oSto3g();

    if (!molecule.has_value())
    {
        return std::unexpected(molecule.error());
    }

    auto basis = qcx::testing::MakeH2oSto3gBasis();

    if (!basis.has_value())
    {
        return std::unexpected(basis.error());
    }

    auto pairs = BuildShellPairs(*molecule, *basis);

    if (!pairs.has_value())
    {
        return std::unexpected(pairs.error());
    }

    auto schwarz = ComputeSchwarzBounds(*molecule, *basis);

    if (!schwarz.has_value())
    {
        return std::unexpected(schwarz.error());
    }

    const std::size_t nFunctions = pairs->functionCount;
    return WaterFixture{std::move(*pairs), std::move(*schwarz), nFunctions};
}

// A symmetric positive-semidefinite density with three localised occupied
// orbitals over the seven water STO-3G functions: some shell pairs carry no
// density weight, so the exchange-only gate both keeps and drops quartets.
Eigen::MatrixXd MakeLocalisedDensity(std::size_t n) {
    Eigen::MatrixXd density =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    const std::vector<std::vector<std::pair<std::size_t, double>>> orbitals = {
        {{0, 1.0}, {1, 0.25}},
        {{2, 0.9}, {3, 0.3}, {4, 0.2}},
        {{5, 0.8}, {6, 0.1}},
    };

    for (const auto& orbital : orbitals)
    {
        for (const auto& [i, vi] : orbital)
        {
            for (const auto& [j, vj] : orbital)
            {
                density(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) +=
                    2.0 * vi * vj;
            }
        }
    }

    return density;
}

// An asymmetric density with all of its weight in the strictly lower
// triangle (i > j) of the AO matrix.
Eigen::MatrixXd MakeOneSidedDensity(std::size_t n) {
    Eigen::MatrixXd density =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < i; ++j)
        {
            density(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                0.1 + 0.05 * static_cast<double>((i + j) % 3);
        }
    }

    return density;
}

// The screenOn pair-weight table of an asymmetric density: elementwise
// max(|P|, |P^T|), the table BuildJkMany forms for non-symmetric requests.
std::vector<double> MakeScreenOnPairMax(const Eigen::MatrixXd& density,
                                        const ShellPairList& pairList) {
    const Eigen::MatrixXd screenOn = density.cwiseAbs().cwiseMax(density.transpose().cwiseAbs());
    return BuildShellPairMaxDensity(screenOn, pairList);
}

// The brute-force exchange-only gate set over all canonical pair pairs,
// sorted by (bra, ket).
std::vector<std::pair<std::size_t, std::size_t>> BruteForceKept(const ShellPairList& pairList,
                                                                const std::vector<double>& schwarz,
                                                                const std::vector<double>& pairMax,
                                                                double densityThreshold) {
    std::vector<std::pair<std::size_t, std::size_t>> kept;

    for (std::size_t bra = 0; bra < pairList.pairs.size(); ++bra)
    {
        for (std::size_t ket = 0; ket <= bra; ++ket)
        {
            const std::size_t a = pairList.pairs[bra].i;
            const std::size_t b = pairList.pairs[bra].j;
            const std::size_t c = pairList.pairs[ket].i;
            const std::size_t d = pairList.pairs[ket].j;
            auto pairOf = [&](std::size_t x, std::size_t y) {
                return CanonicalPairIndexOf(x, y, pairList);
            };
            const std::array<double, 6> bounds = {pairMax[bra],
                                                  pairMax[ket],
                                                  pairMax[pairOf(a, c)],
                                                  pairMax[pairOf(b, d)],
                                                  pairMax[pairOf(a, d)],
                                                  pairMax[pairOf(b, c)]};
            const std::array<double, 6> q = {schwarz[bra],
                                             schwarz[ket],
                                             schwarz[pairOf(a, c)],
                                             schwarz[pairOf(b, d)],
                                             schwarz[pairOf(a, d)],
                                             schwarz[pairOf(b, c)]};

            if (QuartetDensityGate(bounds, q, true, false, densityThreshold))
            {
                kept.emplace_back(bra, ket);
            }
        }
    }

    return kept;
}

// The walk's emitted pair set, sorted by (bra, ket); duplicates are kept in
// the vector so a size comparison exposes any dedupe failure.
std::vector<std::pair<std::size_t, std::size_t>> WalkSet(const ShellPairList& pairList,
                                                         const LinkLists& lists,
                                                         LinkWalkCounters* counters) {
    std::vector<std::pair<std::size_t, std::size_t>> emitted;
    WalkLinkCandidates(
        pairList,
        lists,
        [&](std::size_t bra, std::size_t ket) { emitted.emplace_back(bra, ket); },
        counters);
    std::sort(emitted.begin(), emitted.end());
    return emitted;
}

std::vector<MdPairData> MakePairStore(const ShellPairList& pairList) {
    std::vector<MdPairData> pairStore(pairList.pairs.size());

    for (std::size_t p = 0; p < pairList.pairs.size(); ++p)
    {
        pairStore[p].la = pairList.shells[pairList.pairs[p].i].angularMomentum;
        pairStore[p].lb = pairList.shells[pairList.pairs[p].j].angularMomentum;
    }

    return pairStore;
}

TEST(LinkWalkTest, FirstQualifyingBlockIsUnique) {
    auto fixture = MakeWaterFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    const ShellPairList& pairList = fixture->pairList;
    const std::size_t nShells = pairList.shells.size();
    const Eigen::MatrixXd density = MakeLocalisedDensity(fixture->nFunctions);
    const std::vector<double> pairMax = BuildShellPairMaxDensity(density, pairList);
    const LinkStaticLists base = BuildLinkStaticLists(pairList, fixture->schwarz);
    const double tau = DensityThreshold(AccuracyPreset::kNormal);
    const LinkLists lists = BuildLinkLists(pairList, base, pairMax, tau);
    const double cutoff = lists.walkThreshold;
    EXPECT_DOUBLE_EQ(cutoff, 0.25 * tau);
    std::size_t qualifyingQuartets = 0;
    std::size_t emptyQuartets = 0;

    for (std::size_t p1 = 0; p1 < pairList.pairs.size(); ++p1)
    {
        for (std::size_t p2 = 0; p2 <= p1; ++p2)
        {
            const auto [first, second] =
                qcx::integrals::internal::FirstQualifyingBlock(lists, p1, p2, pairList);
            const qcx::integrals::ShellPairIndex bra = pairList.pairs[p1];
            const qcx::integrals::ShellPairIndex ket = pairList.pairs[p2];
            std::vector<std::pair<std::size_t, std::size_t>> braOrders{{bra.i, bra.j}};

            if (bra.i != bra.j)
            {
                braOrders.emplace_back(bra.j, bra.i);
            }

            std::vector<std::pair<std::size_t, std::size_t>> ketOrders{{ket.i, ket.j}};

            if (ket.i != ket.j)
            {
                ketOrders.emplace_back(ket.j, ket.i);
            }

            std::size_t qualifyingOrientations = 0;
            std::size_t matchedDedupe = 0;

            for (const auto& [a, b] : braOrders)
            {
                for (const auto& [c, e] : ketOrders)
                {
                    const double qab = base.schwarzSym[a * nShells + b];
                    const double w = qab * lists.densitySym[b * nShells + e];
                    const double term = w * base.schwarzSym[c * nShells + e];

                    if (term >= cutoff)
                    {
                        ++qualifyingOrientations;
                    }

                    if (b == first && e == second)
                    {
                        ++matchedDedupe;
                        EXPECT_GE(term, cutoff) << "the first qualifying block's tuple is below "
                                                   "the walk threshold";
                    }
                }
            }

            if (first == static_cast<std::size_t>(-1))
            {
                EXPECT_EQ(qualifyingOrientations, 0u);
                EXPECT_EQ(matchedDedupe, 0u);
                ++emptyQuartets;
            } else
            {
                EXPECT_GE(qualifyingOrientations, 1u);
                EXPECT_EQ(matchedDedupe, 1u)
                    << "a canonical quartet must match the first-qualifying block once";
                ++qualifyingQuartets;
            }
        }
    }

    EXPECT_GT(qualifyingQuartets, 0u);
    EXPECT_GT(emptyQuartets, 0u);
}

TEST(LinkWalkTest, KeptSetEqualsExchangeQuartetGateOnWater) {
    auto fixture = MakeWaterFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    const ShellPairList& pairList = fixture->pairList;
    const Eigen::MatrixXd density = MakeLocalisedDensity(fixture->nFunctions);
    const std::vector<double> pairMax = BuildShellPairMaxDensity(density, pairList);
    const LinkStaticLists base = BuildLinkStaticLists(pairList, fixture->schwarz);
    std::size_t previousKept = 0;

    for (const AccuracyPreset preset :
         {AccuracyPreset::kLoose, AccuracyPreset::kNormal, AccuracyPreset::kTight})
    {
        const double tau = DensityThreshold(preset);
        const LinkLists lists = BuildLinkLists(pairList, base, pairMax, tau);
        LinkWalkCounters counters;
        const auto walked = WalkSet(pairList, lists, &counters);
        const auto expected = BruteForceKept(pairList, fixture->schwarz, pairMax, tau);
        EXPECT_EQ(walked, expected);
        EXPECT_GE(counters.emitted, walked.size());
        EXPECT_GE(counters.visits, counters.emitted);
        EXPECT_GE(walked.size(), previousKept);
        previousKept = walked.size();
    }

    EXPECT_GT(previousKept, 0u);
}

TEST(LinkWalkTest, ListsAreSortedAndComplete) {
    auto fixture = MakeWaterFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    const ShellPairList& pairList = fixture->pairList;
    const std::size_t nShells = pairList.shells.size();
    const Eigen::MatrixXd density = MakeLocalisedDensity(fixture->nFunctions);
    const std::vector<double> pairMax = BuildShellPairMaxDensity(density, pairList);
    const LinkStaticLists base = BuildLinkStaticLists(pairList, fixture->schwarz);
    const double tau = DensityThreshold(AccuracyPreset::kNormal);
    const LinkLists lists = BuildLinkLists(pairList, base, pairMax, tau);
    const double cutoff = lists.walkThreshold * kLinkThresholdGuard;

    for (std::size_t x = 0; x < nShells; ++x)
    {
        for (std::size_t y = 0; y < nShells; ++y)
        {
            EXPECT_DOUBLE_EQ(base.schwarzSym[x * nShells + y], base.schwarzSym[y * nShells + x]);
            EXPECT_DOUBLE_EQ(lists.densitySym[x * nShells + y], lists.densitySym[y * nShells + x]);
        }
    }

    std::size_t expectedEntries = 0;

    for (std::size_t e = 0; e < nShells; ++e)
    {
        const auto& row = base.mc[e];

        for (std::size_t c = 0; c < row.size(); ++c)
        {
            EXPECT_GT(base.schwarzSym[e * nShells + row[c]], 0.0);

            if (c > 0)
            {
                EXPECT_GE(base.schwarzSym[e * nShells + row[c - 1]],
                          base.schwarzSym[e * nShells + row[c]]);
            }
        }

        expectedEntries += row.size();
        EXPECT_EQ(row.size(),
                  static_cast<std::size_t>(std::count_if(
                      std::begin(base.schwarzSym) + static_cast<std::ptrdiff_t>(e * nShells),
                      std::begin(base.schwarzSym) + static_cast<std::ptrdiff_t>((e + 1) * nShells),
                      [](double q) { return q > 0.0; })));
    }

    for (std::size_t a = 0; a < nShells; ++a)
    {
        const auto& row = lists.la[a];
        std::size_t expectedRow = 0;

        for (std::size_t b = 0; b < nShells; ++b)
        {
            const double key = base.schwarzSym[a * nShells + b] * lists.pMax[b];

            if (key * base.qGlobal >= cutoff)
            {
                ++expectedRow;
                EXPECT_NE(std::find(row.begin(), row.end(), static_cast<std::uint32_t>(b)),
                          row.end());
            }
        }

        EXPECT_EQ(row.size(), expectedRow);
        expectedEntries += row.size();

        for (std::size_t k = 1; k < row.size(); ++k)
        {
            const double previous =
                base.schwarzSym[a * nShells + row[k - 1]] * lists.pMax[row[k - 1]];
            const double current = base.schwarzSym[a * nShells + row[k]] * lists.pMax[row[k]];
            EXPECT_GE(previous, current);
        }
    }

    for (std::size_t b = 0; b < nShells; ++b)
    {
        const auto& row = lists.sb[b];
        std::size_t expectedRow = 0;

        for (std::size_t e = 0; e < nShells; ++e)
        {
            const double key = lists.densitySym[b * nShells + e] * base.qMax[e];

            if (key * base.qGlobal >= cutoff)
            {
                ++expectedRow;
                EXPECT_NE(std::find(row.begin(), row.end(), static_cast<std::uint32_t>(e)),
                          row.end());
            }
        }

        EXPECT_EQ(row.size(), expectedRow);
        expectedEntries += row.size();

        for (std::size_t k = 1; k < row.size(); ++k)
        {
            const double previous =
                lists.densitySym[b * nShells + row[k - 1]] * base.qMax[row[k - 1]];
            const double current = lists.densitySym[b * nShells + row[k]] * base.qMax[row[k]];
            EXPECT_GE(previous, current);
        }
    }

    EXPECT_EQ(lists.listEntries, expectedEntries);
}

TEST(LinkWalkTest, OneSidedDensityUsesBothOrientations) {
    auto fixture = MakeWaterFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    const ShellPairList& pairList = fixture->pairList;
    const Eigen::MatrixXd density = MakeOneSidedDensity(fixture->nFunctions);
    const std::vector<double> canonicalPairMax = BuildShellPairMaxDensity(density, pairList);
    const std::vector<double> screenOnPairMax = MakeScreenOnPairMax(density, pairList);
    EXPECT_NE(canonicalPairMax, screenOnPairMax);
    const LinkStaticLists base = BuildLinkStaticLists(pairList, fixture->schwarz);
    const double tau = DensityThreshold(AccuracyPreset::kNormal);
    const LinkLists lists = BuildLinkLists(pairList, base, screenOnPairMax, tau);
    LinkWalkCounters counters;
    const auto walked = WalkSet(pairList, lists, &counters);
    const auto expected = BruteForceKept(pairList, fixture->schwarz, screenOnPairMax, tau);
    EXPECT_EQ(walked, expected);
    EXPECT_FALSE(walked.empty());
    EXPECT_GT(counters.visits, 0u);
    const auto canonicalOnly = BruteForceKept(pairList, fixture->schwarz, canonicalPairMax, tau);
    EXPECT_LT(canonicalOnly.size(), expected.size());
}

TEST(LinkWalkTest, TinyDensityEmitsNothing) {
    auto fixture = MakeWaterFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    const ShellPairList& pairList = fixture->pairList;
    const Eigen::MatrixXd density = MakeLocalisedDensity(fixture->nFunctions) * 1e-15;
    const std::vector<double> pairMax = BuildShellPairMaxDensity(density, pairList);
    const LinkStaticLists base = BuildLinkStaticLists(pairList, fixture->schwarz);
    const double tau = DensityThreshold(AccuracyPreset::kNormal);
    const LinkLists lists = BuildLinkLists(pairList, base, pairMax, tau);
    LinkWalkCounters counters;
    const auto walked = WalkSet(pairList, lists, &counters);
    EXPECT_TRUE(walked.empty());
    EXPECT_EQ(counters.emitted, 0u);
    EXPECT_EQ(counters.visits, 0u);
    EXPECT_TRUE(BruteForceKept(pairList, fixture->schwarz, pairMax, tau).empty());
}

TEST(LinkWalkTest, ScreenAllLinkKeepsAndRoutesTheGateSet) {
    auto fixture = MakeWaterFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    const ShellPairList& pairList = fixture->pairList;
    const Eigen::MatrixXd density = MakeLocalisedDensity(fixture->nFunctions);
    const std::vector<double> pairMax = BuildShellPairMaxDensity(density, pairList);
    const LinkStaticLists base = BuildLinkStaticLists(pairList, fixture->schwarz);
    const double tau = DensityThreshold(AccuracyPreset::kNormal);
    const LinkLists lists = BuildLinkLists(pairList, base, pairMax, tau);
    const auto expected = BruteForceKept(pairList, fixture->schwarz, pairMax, tau);
    ASSERT_FALSE(expected.empty());
    const std::vector<MdPairData> pairStore = MakePairStore(pairList);
    FockBuildOptions options;
    options.buildExchangeOnly = true;
    options.useDensityScreening = true;
    options.maxParallelChunks = 1;
    const ScreeningContext context{pairList, fixture->schwarz, pairStore, options, &pairMax};
    std::vector<qcx::integrals::internal::MdQuartetTask> fp64;
    std::vector<qcx::integrals::internal::MdQuartetTask> fp32;
    std::vector<double> fp32Weights;
    const LinkWalkCounters serialCounters =
        ScreenAllLink(context, density, lists, tau, 0.0, false, fp64, fp32, fp32Weights);
    EXPECT_TRUE(fp32.empty());
    EXPECT_TRUE(fp32Weights.empty());
    std::vector<std::pair<std::size_t, std::size_t>> kept;

    for (const auto& task : fp64)
    {
        kept.emplace_back(task.braPair, task.ketPair);
    }

    std::sort(kept.begin(), kept.end());
    EXPECT_EQ(kept, expected);
    EXPECT_GE(serialCounters.emitted, kept.size());
    EXPECT_GE(serialCounters.visits, serialCounters.emitted);

    // The certified lane: choose a threshold between the smallest and the
    // largest routing gate over the kept set, so both lists are non-empty.
    double minimumGate = 1.0e300;
    double maximumGate = 0.0;

    for (const auto& [bra, ket] : expected)
    {
        const auto weights = ComputeQuartetDensityWeights(bra, ket, context, density);
        const int lBra = pairStore[bra].la + pairStore[bra].lb;
        const int lKet = pairStore[ket].la + pairStore[ket].lb;
        const double gate = kClassAmplification[lBra][lKet] * kCertifiedEpsilon *
                            fixture->schwarz[bra] * fixture->schwarz[ket] * weights.dMax;
        minimumGate = std::min(minimumGate, gate);
        maximumGate = std::max(maximumGate, gate);
    }

    ASSERT_LT(minimumGate, maximumGate);
    const double mixedThreshold = std::sqrt(minimumGate * maximumGate);
    fp64.clear();
    fp32.clear();
    fp32Weights.clear();
    ScreenAllLink(context, density, lists, tau, mixedThreshold, true, fp64, fp32, fp32Weights);
    ASSERT_EQ(fp32.size(), fp32Weights.size());
    EXPECT_FALSE(fp64.empty());
    EXPECT_FALSE(fp32.empty());
    std::vector<std::pair<std::size_t, std::size_t>> routed;

    for (const auto& task : fp64)
    {
        const auto weights =
            ComputeQuartetDensityWeights(task.braPair, task.ketPair, context, density);
        const int lBra = pairStore[task.braPair].la + pairStore[task.braPair].lb;
        const int lKet = pairStore[task.ketPair].la + pairStore[task.ketPair].lb;
        const double gate = kClassAmplification[lBra][lKet] * kCertifiedEpsilon *
                            fixture->schwarz[task.braPair] * fixture->schwarz[task.ketPair] *
                            weights.dMax;
        EXPECT_GT(gate, mixedThreshold);
        routed.emplace_back(task.braPair, task.ketPair);
    }

    for (std::size_t k = 0; k < fp32.size(); ++k)
    {
        const auto& task = fp32[k];
        const auto weights =
            ComputeQuartetDensityWeights(task.braPair, task.ketPair, context, density);
        const int lBra = pairStore[task.braPair].la + pairStore[task.braPair].lb;
        const int lKet = pairStore[task.ketPair].la + pairStore[task.ketPair].lb;
        const double gate = kClassAmplification[lBra][lKet] * kCertifiedEpsilon *
                            fixture->schwarz[task.braPair] * fixture->schwarz[task.ketPair] *
                            weights.dMax;
        EXPECT_LE(gate, mixedThreshold);
        EXPECT_DOUBLE_EQ(fp32Weights[k], weights.dMax);
        routed.emplace_back(task.braPair, task.ketPair);
    }

    std::sort(routed.begin(), routed.end());
    EXPECT_EQ(routed, expected);

    // The chunked walk makes the same decisions and counts the same work.
    options.maxParallelChunks = 2;
    const ScreeningContext parallelContext{
        pairList, fixture->schwarz, pairStore, options, &pairMax};
    fp64.clear();
    fp32.clear();
    fp32Weights.clear();
    const LinkWalkCounters parallelCounters =
        ScreenAllLink(parallelContext, density, lists, tau, 0.0, false, fp64, fp32, fp32Weights);
    std::vector<std::pair<std::size_t, std::size_t>> parallelKept;

    for (const auto& task : fp64)
    {
        parallelKept.emplace_back(task.braPair, task.ketPair);
    }

    std::sort(parallelKept.begin(), parallelKept.end());
    EXPECT_EQ(parallelKept, expected);
    EXPECT_EQ(parallelCounters.visits, serialCounters.visits);
    EXPECT_EQ(parallelCounters.emitted, serialCounters.emitted);
}

} // namespace
