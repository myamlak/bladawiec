// The LinK counted scaling CI-lite row (model_banded variant only): the kept
// exchange quartets and the walk visits on a deterministic local banded density
// increment grow as O(N) over the all-trans alkanes C10, C20, C40, C80 in
// STO-3G at kNormal, while the Schwarz-only control count grows quadratically.
// The physical G6/G7 gates require precomputed SCF density-pair fixtures
// (D_{k-1}, D_k) replayed through IncrementalFockBuilder and are pending a
// separate fixture PR; this row is never converged-SCF evidence.
//
// The increment density is a deterministic local model: a symmetric banded
// matrix over the AO order (which follows the chain: each carbon followed by
// its hydrogens), max element 1e-6 and geometric decay 0.55 per function
// index, the locality an SCF increment near convergence has at the 1e-10
// density threshold. The full-density counterpart is the same shape at
// max element 1.0 and decay 0.75 (recorded beside, not gated). C10 also runs
// the model increment through IncrementalFockBuilder and asserts the recorded
// stats match the direct walk, so the counters are the record's own; the
// converged-SCF increment is not driven here because the C10-C80 SCF points
// exceed the routine test budget. Every printed row carries
// link_density_kind=model_banded: it is a synthetic density record, never
// converged-SCF evidence. The driver's SCF trace labels its own rows
// scf-full / scf-increment.

#include "alkane_sto3g.hpp"
#include "internal/link_walk.hpp"
#include "qcx/integrals/accuracy.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/incremental_fock.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/screening.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <iostream>
#include <string_view>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using qcx::integrals::AccuracyPreset;
using qcx::integrals::BuildShellPairs;
using qcx::integrals::ComputeSchwarzBounds;
using qcx::integrals::DensityThreshold;
using qcx::integrals::ShellPairList;
using qcx::integrals::internal::BuildLinkLists;
using qcx::integrals::internal::BuildLinkStaticLists;
using qcx::integrals::internal::BuildShellPairMaxDensity;
using qcx::integrals::internal::LinkStaticLists;
using qcx::integrals::internal::LinkWalkCounters;
using qcx::integrals::internal::WalkLinkKeptQuartets;
using qcx::testing::ToTensor;

constexpr std::string_view kLinkDensityKind = "model_banded";

Eigen::MatrixXd MakeLocalModelDensity(std::size_t n,
                                      double amplitude,
                                      double decay,
                                      std::size_t bandwidth) {
    Eigen::MatrixXd density =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = i; j < n && j - i <= bandwidth; ++j)
        {
            const double distance = static_cast<double>(j - i);
            const double value = amplitude * std::pow(decay, distance) *
                                 (i == j ? 1.0 : ((i + j) % 2 == 0 ? 0.5 : -0.5));
            density(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = value;
            density(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(i)) = value;
        }
    }

    return density;
}

std::size_t CountSchwarzControl(const std::vector<double>& schwarz, double tau) {
    std::vector<double> sorted = schwarz;
    std::sort(sorted.begin(), sorted.end(), std::greater<double>());
    const std::size_t n = sorted.size();
    std::size_t ordered = 0;
    std::size_t diagonal = 0;

    for (std::size_t i = 0; i < n; ++i)
    {
        if (sorted[i] <= 0.0)
        {
            continue;
        }

        std::size_t low = 0;
        std::size_t high = n;

        while (low < high)
        {
            const std::size_t mid = (low + high) / 2;

            if (sorted[mid] * sorted[i] >= tau)
            {
                low = mid + 1;
            } else
            {
                high = mid;
            }
        }

        ordered += low;

        if (sorted[i] * sorted[i] >= tau)
        {
            ++diagonal;
        }
    }

    return (ordered - diagonal) / 2 + diagonal;
}

double FitSlope(const std::array<std::size_t, 4>& carbons, const std::array<double, 4>& counts) {
    double meanX = 0.0;
    double meanY = 0.0;

    for (std::size_t i = 0; i < carbons.size(); ++i)
    {
        meanX += std::log(static_cast<double>(carbons[i]));
        meanY += std::log(counts[i]);
    }

    meanX /= static_cast<double>(carbons.size());
    meanY /= static_cast<double>(counts.size());
    double covariance = 0.0;
    double variance = 0.0;

    for (std::size_t i = 0; i < carbons.size(); ++i)
    {
        const double x = std::log(static_cast<double>(carbons[i])) - meanX;
        const double y = std::log(counts[i]) - meanY;
        covariance += x * y;
        variance += x * x;
    }

    return covariance / variance;
}

struct ScreenCounts {
    std::size_t kept = 0;
    std::size_t visits = 0;
    std::size_t emitted = 0;
    std::size_t control = 0;
};

ScreenCounts CountOnDensity(const ShellPairList& pairList,
                            const std::vector<double>& schwarz,
                            const LinkStaticLists& base,
                            const Eigen::MatrixXd& density,
                            double tau) {
    const std::vector<double> pairMax = BuildShellPairMaxDensity(density, pairList);
    const qcx::integrals::internal::LinkLists lists = BuildLinkLists(pairList, base, pairMax, tau);
    ScreenCounts counts;
    LinkWalkCounters counters;
    const qcx::integrals::PairPairRestriction unrestricted;
    WalkLinkKeptQuartets(
        pairList,
        lists,
        tau,
        unrestricted,
        [&](std::size_t, std::size_t) { ++counts.kept; },
        &counters);
    counts.visits = counters.visits;
    counts.emitted = counters.emitted;
    counts.control = CountSchwarzControl(schwarz, tau);
    return counts;
}

qcx::Result<CpuTensor2> MakeCoreHamiltonian(const qcx::molecule::Molecule& molecule,
                                            const qcx::basisset::BasisSet& basis) {
    auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basis);

    if (!kinetic.has_value())
    {
        return std::unexpected(kinetic.error());
    }

    auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basis);

    if (!nuclear.has_value())
    {
        return std::unexpected(nuclear.error());
    }

    const std::size_t n = kinetic->Shape()[0];

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            (*kinetic)(i, j) += (*nuclear)(i, j);
        }
    }

    return kinetic;
}

void CheckIncrementalRecordMatchesScreen(const qcx::molecule::Molecule& molecule,
                                         const qcx::basisset::BasisSet& basis,
                                         const Eigen::MatrixXd& increment,
                                         const ScreenCounts& direct) {
    auto core = MakeCoreHamiltonian(molecule, basis);
    ASSERT_TRUE(core.has_value()) << core.error().message;
    qcx::integrals::FockBuildOptions options;
    options.accuracy = AccuracyPreset::kNormal;
    options.buildExchangeOnly = true;
    options.exchangeScreen = qcx::integrals::ExchangeScreen::kLink;
    options.useCertifiedMixedPrecision = false;
    options.maxParallelChunks = 1;
    auto builder = qcx::integrals::DirectJkFockBuilder::Create(molecule, basis, *core, options);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;
    const std::size_t n = static_cast<std::size_t>(increment.rows());
    qcx::integrals::IncrementalFockBuilder incremental(std::move(*builder), n);
    auto zeroTensor =
        ToTensor(Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
    ASSERT_TRUE(zeroTensor.has_value()) << zeroTensor.error().message;
    qcx::integrals::FockBuildStats zeroStats;
    auto zeroFock = incremental.BuildFock(*zeroTensor, nullptr, &zeroStats);
    ASSERT_TRUE(zeroFock.has_value()) << zeroFock.error().message;
    EXPECT_FALSE(zeroStats.linkDensityIncrement);
    auto incrementTensor = ToTensor(increment);
    ASSERT_TRUE(incrementTensor.has_value()) << incrementTensor.error().message;
    qcx::integrals::FockBuildStats incrementStats;
    auto incrementFock = incremental.BuildFock(*incrementTensor, nullptr, &incrementStats);
    ASSERT_TRUE(incrementFock.has_value()) << incrementFock.error().message;
    EXPECT_TRUE(incrementStats.linkDensityIncrement);
    EXPECT_EQ(incrementStats.exchangeScreen, qcx::integrals::ExchangeScreen::kLink);
    EXPECT_EQ(incrementStats.linkQuartets, direct.kept);
    EXPECT_EQ(incrementStats.linkWalkVisits, direct.visits);
    EXPECT_EQ(incrementStats.linkEmitted, direct.emitted);
    EXPECT_GT(incrementStats.linkListEntries, 0u);
    std::cout << "[link scale] link_density_kind=" << kLinkDensityKind
              << " incremental record check: link_rebuild_kind="
              << (incrementStats.linkDensityIncrement ? "increment" : "full")
              << " (model density through IncrementalFockBuilder, not converged-SCF increment)\n";
}

TEST(LinkScaleTest, ModelBandedCountedSlopeOnSto3gAlkanes) {
    const std::array<std::size_t, 4> carbons = {10, 20, 40, 80};
    std::array<double, 4> deltaKept{};
    std::array<double, 4> deltaVisits{};
    std::array<double, 4> control{};
    std::array<double, 4> fullKept{};
    const double tau = DensityThreshold(AccuracyPreset::kNormal);

    for (std::size_t index = 0; index < carbons.size(); ++index)
    {
        auto molecule = qcx::testing::MakeAlkaneSto3g(carbons[index]);
        ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
        auto basis = qcx::testing::MakeAlkaneSto3gBasis();
        ASSERT_TRUE(basis.has_value()) << basis.error().message;
        auto pairList = BuildShellPairs(*molecule, *basis);
        ASSERT_TRUE(pairList.has_value()) << pairList.error().message;
        auto schwarz = ComputeSchwarzBounds(*molecule, *basis);
        ASSERT_TRUE(schwarz.has_value()) << schwarz.error().message;
        const LinkStaticLists base = BuildLinkStaticLists(*pairList, *schwarz);
        const std::size_t n = pairList->functionCount;
        const Eigen::MatrixXd increment = MakeLocalModelDensity(n, 1e-6, 0.55, 24);
        const Eigen::MatrixXd full = MakeLocalModelDensity(n, 1.0, 0.75, 60);
        const ScreenCounts delta = CountOnDensity(*pairList, *schwarz, base, increment, tau);
        const ScreenCounts fullCounts = CountOnDensity(*pairList, *schwarz, base, full, tau);
        std::cout << "[link scale] link_density_kind=" << kLinkDensityKind << " C" << carbons[index]
                  << ": functions " << n << " kept " << delta.kept << " visits " << delta.visits
                  << " control " << delta.control << " full kept " << fullCounts.kept
                  << " full visits " << fullCounts.visits << "\n";

        if (index == 0)
        {
            CheckIncrementalRecordMatchesScreen(*molecule, *basis, increment, delta);
        }

        deltaKept[index] = static_cast<double>(delta.kept);
        deltaVisits[index] = static_cast<double>(delta.visits);
        control[index] = static_cast<double>(delta.control);
        fullKept[index] = static_cast<double>(fullCounts.kept);
        EXPECT_GT(delta.kept, 0u);
    }

    const double keptFit = FitSlope(carbons, deltaKept);
    const double visitsFit = FitSlope(carbons, deltaVisits);
    const double controlFit = FitSlope(carbons, control);
    const double keptLocal = std::log(deltaKept[3] / deltaKept[2]) / std::log(80.0 / 40.0);
    const double visitsLocal = std::log(deltaVisits[3] / deltaVisits[2]) / std::log(80.0 / 40.0);
    const double controlLocal = std::log(control[3] / control[2]) / std::log(80.0 / 40.0);
    const double fullFit = FitSlope(carbons, fullKept);
    std::cout << "[link scale] link_density_kind=" << kLinkDensityKind << " fit slopes: kept "
              << keptFit << " visits " << visitsFit << " control " << controlFit << " full kept "
              << fullFit << "\n";
    std::cout << "[link scale] link_density_kind=" << kLinkDensityKind
              << " local C40-C80 slopes: kept " << keptLocal << " visits " << visitsLocal
              << " control " << controlLocal << "\n";
    EXPECT_LE(keptFit, 1.15) << "LinK kept-quartet fit slope " << keptFit;
    EXPECT_LE(visitsFit, 1.15) << "LinK walk-visit fit slope " << visitsFit;
    EXPECT_GE(controlFit, 1.8) << "Schwarz-control fit slope " << controlFit;
    EXPECT_LT(deltaKept[3], control[3])
        << "the LinK kept count must sit below the Schwarz-only control at C80";
}

} // namespace
