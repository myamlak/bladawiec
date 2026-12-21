// The LinK exchange screen on the direct builder: set identity with the
// exchange-only quartet screen, asymmetric and exact-reference checks, the
// many-density union pass, and the named refusals.

#include "alkane_sto3g.hpp"
#include "h2o_sto3g.hpp"
#include "hf_sto3g.hpp"
#include "internal/link_walk.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/gpu_fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/screening.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <gtest/gtest.h>
#include <iostream>
#include <span>
#include <utility>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using CpuTensor4 = qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>;
using qcx::integrals::AccuracyPreset;
using qcx::integrals::BuildEriTensorGeneral;
using qcx::integrals::BuildShellPairs;
using qcx::integrals::ComputeSchwarzBounds;
using qcx::integrals::DensitySymmetry;
using qcx::integrals::DensityThreshold;
using qcx::integrals::DirectJkFockBuilder;
using qcx::integrals::EriDenseOptions;
using qcx::integrals::ExchangeScreen;
using qcx::integrals::FockBuildOptions;
using qcx::integrals::FockBuildStats;
using qcx::integrals::JkManyResult;
using qcx::integrals::JkRequest;
using qcx::integrals::ShellPairList;
using qcx::testing::ToMatrix;
using qcx::testing::ToTensor;

struct System {
    qcx::molecule::Molecule molecule;
    qcx::basisset::BasisSet basis;
    CpuTensor2 core;
    std::size_t nFunctions = 0;
};

qcx::Result<CpuTensor2> MakeCore(const qcx::molecule::Molecule& molecule,
                                 const qcx::basisset::BasisSet& basisSet) {
    auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basisSet);

    if (!kinetic.has_value())
    {
        return std::unexpected(kinetic.error());
    }

    auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basisSet);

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

qcx::Result<System> MakeWaterSystem() {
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

    auto core = MakeCore(*molecule, *basis);

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    return System{std::move(*molecule), std::move(*basis), std::move(*core), 7};
}

qcx::Result<System> MakeWaterSix31StarSystem() {
    auto molecule = qcx::testing::MakeH2oSto3g();

    if (!molecule.has_value())
    {
        return std::unexpected(molecule.error());
    }

    auto basis = qcx::basisset::ParseNwchemDirectory(std::string(QcxBasisDataDir) + "/6-31g-star");

    if (!basis.has_value())
    {
        return std::unexpected(basis.error());
    }

    auto core = MakeCore(*molecule, *basis);

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    auto pairs = BuildShellPairs(*molecule, *basis);

    if (!pairs.has_value())
    {
        return std::unexpected(pairs.error());
    }

    return System{std::move(*molecule), std::move(*basis), std::move(*core), pairs->functionCount};
}

qcx::Result<System> MakeHfSystem() {
    auto molecule = qcx::testing::MakeHfSto3g();

    if (!molecule.has_value())
    {
        return std::unexpected(molecule.error());
    }

    auto basis = qcx::testing::MakeHfSto3gBasis();

    if (!basis.has_value())
    {
        return std::unexpected(basis.error());
    }

    auto core = MakeCore(*molecule, *basis);

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    auto pairs = BuildShellPairs(*molecule, *basis);

    if (!pairs.has_value())
    {
        return std::unexpected(pairs.error());
    }

    return System{std::move(*molecule), std::move(*basis), std::move(*core), pairs->functionCount};
}

// A symmetric density with localised occupied orbitals (the spatial
// density rho = D / 2): decays across the shell order so the screening gate
// keeps and drops quartets.
Eigen::MatrixXd MakeLocalisedDensity(std::size_t n) {
    Eigen::MatrixXd density =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (std::size_t i = 0; i < n; i += 2)
    {
        Eigen::VectorXd orbital = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n));
        orbital(static_cast<Eigen::Index>(i)) = 1.0;

        if (i + 1 < n)
        {
            orbital(static_cast<Eigen::Index>(i + 1)) = 0.35;
        }

        if (i + 2 < n)
        {
            orbital(static_cast<Eigen::Index>(i + 2)) = 0.1;
        }

        density += 0.5 * orbital * orbital.transpose();
    }

    return density;
}

// An asymmetric transition-like density: a rank-1 outer product of two
// localised vectors.
Eigen::MatrixXd MakeTransitionDensity(std::size_t n) {
    Eigen::VectorXd left = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n));
    Eigen::VectorXd right = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(n));
    left(0) = 0.8;
    left(1) = 0.3;
    right(static_cast<Eigen::Index>(n - 1)) = 0.9;
    right(static_cast<Eigen::Index>(n - 2)) = 0.2;
    right(static_cast<Eigen::Index>(n / 2)) = 0.15;
    return left * right.transpose();
}

// An asymmetric density whose weight sits in the strictly lower triangle of
// the AO matrix (a one-sided density the canonical-block-only screen loses).
Eigen::MatrixXd MakeOneSidedDensity(std::size_t n) {
    Eigen::MatrixXd density =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < i; ++j)
        {
            density(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                0.15 + 0.05 * static_cast<double>((i + 2 * j) % 4);
        }
    }

    return density;
}

// The screenOn pair-weight table of a density: elementwise max(|P|, |P^T|).
std::vector<double> MakeScreenOnPairMax(const Eigen::MatrixXd& density,
                                        const ShellPairList& pairList) {
    const Eigen::MatrixXd screenOn = density.cwiseAbs().cwiseMax(density.transpose().cwiseAbs());
    return qcx::integrals::internal::BuildShellPairMaxDensity(screenOn, pairList);
}

std::vector<std::size_t> SortedKeys(std::vector<std::size_t> keys) {
    std::sort(keys.begin(), keys.end());
    return keys;
}

double MaxAbsDiff(const Eigen::MatrixXd& left, const Eigen::MatrixXd& right) {
    return (left - right).cwiseAbs().maxCoeff();
}

qcx::Result<JkManyResult> RunKOnly(const DirectJkFockBuilder& builder,
                                   const CpuTensor2& density,
                                   DensitySymmetry symmetry) {
    const JkRequest request{&density, symmetry, false, true};
    return builder.BuildJkMany(std::span<const JkRequest>(&request, 1));
}

double DenseK(const CpuTensor4& eri,
              const Eigen::MatrixXd& density,
              Eigen::Index i,
              Eigen::Index j) {
    const Eigen::Index n = density.rows();
    double value = 0.0;

    for (Eigen::Index k = 0; k < n; ++k)
    {
        for (Eigen::Index l = 0; l < n; ++l)
        {
            value += eri(static_cast<std::size_t>(i),
                         static_cast<std::size_t>(k),
                         static_cast<std::size_t>(l),
                         static_cast<std::size_t>(j)) *
                     density(k, l);
        }
    }

    return value;
}

Eigen::MatrixXd DenseKMatrix(const CpuTensor4& eri, const Eigen::MatrixXd& density) {
    const Eigen::Index n = density.rows();
    Eigen::MatrixXd k = Eigen::MatrixXd::Zero(n, n);

    for (Eigen::Index i = 0; i < n; ++i)
    {
        for (Eigen::Index j = 0; j < n; ++j)
        {
            k(i, j) = DenseK(eri, density, i, j);
        }
    }

    return k;
}

// The K contribution of a kept canonical-quartet set, contracted from the
// dense tensor: every function quartet whose canonical shell pair-pair is in
// the set contributes (i k | l j) P_kl.
Eigen::MatrixXd KFromKeptSet(const CpuTensor4& eri,
                             const Eigen::MatrixXd& density,
                             const ShellPairList& pairList,
                             std::vector<std::pair<std::size_t, std::size_t>> kept) {
    std::sort(kept.begin(), kept.end());
    const Eigen::Index n = density.rows();
    std::vector<std::size_t> shellOf(static_cast<std::size_t>(n), 0);

    for (std::size_t s = 0; s < pairList.shells.size(); ++s)
    {
        const std::size_t offset = pairList.shells[s].functionOffset;
        const std::size_t count = qcx::integrals::ShellFunctionCount(pairList.shells[s]);

        for (std::size_t f = 0; f < count; ++f)
        {
            shellOf[offset + f] = s;
        }
    }

    Eigen::MatrixXd k = Eigen::MatrixXd::Zero(n, n);

    for (Eigen::Index i = 0; i < n; ++i)
    {
        const std::size_t shellI = shellOf[static_cast<std::size_t>(i)];

        for (Eigen::Index j = 0; j < n; ++j)
        {
            const std::size_t shellJ = shellOf[static_cast<std::size_t>(j)];
            double value = 0.0;

            for (Eigen::Index kk = 0; kk < n; ++kk)
            {
                const std::size_t shellK = shellOf[static_cast<std::size_t>(kk)];

                for (Eigen::Index l = 0; l < n; ++l)
                {
                    const std::size_t shellL = shellOf[static_cast<std::size_t>(l)];
                    const std::size_t p1 =
                        qcx::integrals::internal::CanonicalPairIndexOf(shellI, shellK, pairList);
                    const std::size_t p2 =
                        qcx::integrals::internal::CanonicalPairIndexOf(shellL, shellJ, pairList);
                    const std::pair<std::size_t, std::size_t> key{std::max(p1, p2),
                                                                  std::min(p1, p2)};

                    if (std::binary_search(kept.begin(), kept.end(), key))
                    {
                        value += eri(static_cast<std::size_t>(i),
                                     static_cast<std::size_t>(kk),
                                     static_cast<std::size_t>(l),
                                     static_cast<std::size_t>(j)) *
                                 density(kk, l);
                    }
                }
            }

            k(i, j) = value;
        }
    }

    return k;
}

TEST(LinkExchangeTest, BuildFockLinkKeepsTheQuartetScreenSet) {
    std::vector<qcx::Result<System>> systems;
    systems.push_back(MakeWaterSystem());
    systems.push_back(MakeHfSystem());
    systems.push_back(MakeWaterSix31StarSystem());

    for (qcx::Result<System>& systemResult : systems)
    {
        ASSERT_TRUE(systemResult.has_value()) << systemResult.error().message;
        System& system = *systemResult;
        const Eigen::MatrixXd density = MakeLocalisedDensity(system.nFunctions);
        auto densityTensor = ToTensor(density);
        ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;

        for (const AccuracyPreset preset :
             {AccuracyPreset::kLoose, AccuracyPreset::kNormal, AccuracyPreset::kTight})
        {
            FockBuildOptions quartetOptions;
            quartetOptions.accuracy = preset;
            quartetOptions.buildExchangeOnly = true;
            quartetOptions.useCertifiedMixedPrecision = false;
            quartetOptions.maxParallelChunks = 1;
            FockBuildOptions linkOptions = quartetOptions;
            linkOptions.exchangeScreen = ExchangeScreen::kLink;

            auto quartetBuilder = DirectJkFockBuilder::Create(
                system.molecule, system.basis, system.core, quartetOptions);
            ASSERT_TRUE(quartetBuilder.has_value()) << quartetBuilder.error().message;
            auto linkBuilder = DirectJkFockBuilder::Create(
                system.molecule, system.basis, system.core, linkOptions);
            ASSERT_TRUE(linkBuilder.has_value()) << linkBuilder.error().message;

            std::vector<std::size_t> quartetKeys;
            std::vector<std::size_t> linkKeys;
            FockBuildStats quartetStats;
            FockBuildStats linkStats;
            quartetStats.quartetKeysOut = &quartetKeys;
            linkStats.quartetKeysOut = &linkKeys;
            auto quartetFock = quartetBuilder->BuildFock(*densityTensor, nullptr, &quartetStats);
            ASSERT_TRUE(quartetFock.has_value()) << quartetFock.error().message;
            auto linkFock = linkBuilder->BuildFock(*densityTensor, nullptr, &linkStats);
            ASSERT_TRUE(linkFock.has_value()) << linkFock.error().message;

            EXPECT_EQ(SortedKeys(linkKeys), SortedKeys(quartetKeys));
            EXPECT_FALSE(quartetKeys.empty());
            EXPECT_EQ(linkStats.exchangeScreen, ExchangeScreen::kLink);
            EXPECT_EQ(quartetStats.exchangeScreen, ExchangeScreen::kQuartet);
            EXPECT_EQ(linkStats.linkQuartets, linkKeys.size());
            EXPECT_GT(linkStats.linkWalkVisits, 0u);
            EXPECT_GE(linkStats.linkEmitted, linkStats.linkQuartets);
            EXPECT_GT(linkStats.linkListEntries, 0u);
            EXPECT_EQ(MaxAbsDiff(ToMatrix(*linkFock), ToMatrix(*quartetFock)), 0.0);
        }
    }
}

TEST(LinkExchangeTest, BuildJkManyLinkMatchesQuartetForAsymmetricDensities) {
    auto systemResult = MakeWaterSystem();
    ASSERT_TRUE(systemResult.has_value()) << systemResult.error().message;
    System& system = *systemResult;
    const std::size_t n = system.nFunctions;
    const Eigen::MatrixXd symmetric = MakeLocalisedDensity(n);
    const Eigen::MatrixXd transition = MakeTransitionDensity(n);
    const Eigen::MatrixXd oneSided = MakeOneSidedDensity(n);
    const Eigen::MatrixXd antisymmetric = transition - transition.transpose();
    const std::vector<std::pair<Eigen::MatrixXd, DensitySymmetry>> densities = {
        {symmetric, DensitySymmetry::kSymmetric},
        {transition, DensitySymmetry::kAsymmetric},
        {oneSided, DensitySymmetry::kAsymmetric},
        {antisymmetric, DensitySymmetry::kAntisymmetric},
    };

    FockBuildOptions quartetOptions;
    quartetOptions.useCertifiedMixedPrecision = false;
    quartetOptions.maxParallelChunks = 1;
    FockBuildOptions linkOptions = quartetOptions;
    linkOptions.exchangeScreen = ExchangeScreen::kLink;
    auto quartetBuilder =
        DirectJkFockBuilder::Create(system.molecule, system.basis, system.core, quartetOptions);
    ASSERT_TRUE(quartetBuilder.has_value()) << quartetBuilder.error().message;
    auto linkBuilder =
        DirectJkFockBuilder::Create(system.molecule, system.basis, system.core, linkOptions);
    ASSERT_TRUE(linkBuilder.has_value()) << linkBuilder.error().message;

    for (const auto& entry : densities)
    {
        const Eigen::MatrixXd& density = entry.first;
        auto densityTensor = ToTensor(density);
        ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;
        auto quartetResult = RunKOnly(*quartetBuilder, *densityTensor, entry.second);
        ASSERT_TRUE(quartetResult.has_value()) << quartetResult.error().message;
        auto linkResult = RunKOnly(*linkBuilder, *densityTensor, entry.second);
        ASSERT_TRUE(linkResult.has_value()) << linkResult.error().message;

        ASSERT_EQ(linkResult->stats.partQuartets.size(), 1u);
        EXPECT_EQ(linkResult->stats.partQuartets[0], quartetResult->stats.partQuartets[0]);
        EXPECT_EQ(linkResult->stats.unionQuartets, quartetResult->stats.unionQuartets);
        EXPECT_EQ(linkResult->stats.linkParts, 1u);
        EXPECT_GE(linkResult->stats.partWalkVisits[0] > 0, linkResult->stats.partQuartets[0] > 0);
        EXPECT_GE(linkResult->stats.partWalkEmitted[0], linkResult->stats.partQuartets[0]);
        ASSERT_TRUE(linkResult->matrices[0].exchange.has_value());
        ASSERT_TRUE(quartetResult->matrices[0].exchange.has_value());
        EXPECT_EQ(MaxAbsDiff(ToMatrix(*linkResult->matrices[0].exchange),
                             ToMatrix(*quartetResult->matrices[0].exchange)),
                  0.0);
    }
}

TEST(LinkExchangeTest, LinkErrorIsWithinThePresetBound) {
    std::vector<qcx::Result<System>> systems;
    systems.push_back(MakeWaterSystem());
    systems.push_back(MakeHfSystem());

    for (qcx::Result<System>& systemResult : systems)
    {
        ASSERT_TRUE(systemResult.has_value()) << systemResult.error().message;
        System& system = *systemResult;
        auto densityTensor = ToTensor(MakeLocalisedDensity(system.nFunctions));
        ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;

        for (const AccuracyPreset preset : {AccuracyPreset::kNormal, AccuracyPreset::kTight})
        {
            FockBuildOptions linkOptions;
            linkOptions.accuracy = preset;
            linkOptions.exchangeScreen = ExchangeScreen::kLink;
            linkOptions.useCertifiedMixedPrecision = false;
            FockBuildOptions noneOptions;
            noneOptions.accuracy = preset;
            noneOptions.exchangeScreen = ExchangeScreen::kNone;
            noneOptions.useCertifiedMixedPrecision = false;
            auto linkBuilder = DirectJkFockBuilder::Create(
                system.molecule, system.basis, system.core, linkOptions);
            ASSERT_TRUE(linkBuilder.has_value()) << linkBuilder.error().message;
            auto noneBuilder = DirectJkFockBuilder::Create(
                system.molecule, system.basis, system.core, noneOptions);
            ASSERT_TRUE(noneBuilder.has_value()) << noneBuilder.error().message;
            auto linkResult = RunKOnly(*linkBuilder, *densityTensor, DensitySymmetry::kSymmetric);
            ASSERT_TRUE(linkResult.has_value()) << linkResult.error().message;
            auto noneResult = RunKOnly(*noneBuilder, *densityTensor, DensitySymmetry::kSymmetric);
            ASSERT_TRUE(noneResult.has_value()) << noneResult.error().message;
            ASSERT_TRUE(linkResult->matrices[0].exchange.has_value());
            ASSERT_TRUE(noneResult->matrices[0].exchange.has_value());
            const double difference = MaxAbsDiff(ToMatrix(*linkResult->matrices[0].exchange),
                                                 ToMatrix(*noneResult->matrices[0].exchange));
            const double tau = DensityThreshold(preset);
            const double bound = preset == AccuracyPreset::kTight ? 1e-10 : 10.0 * tau;
            EXPECT_LE(difference, bound)
                << "preset " << static_cast<int>(preset) << " difference " << difference;
        }
    }
}

TEST(LinkExchangeTest, AsymmetricLinkMatchesTheDenseKernel) {
    auto systemResult = MakeWaterSystem();
    ASSERT_TRUE(systemResult.has_value()) << systemResult.error().message;
    System& system = *systemResult;
    EriDenseOptions eriOptions;
    eriOptions.screen = false;
    auto eri = BuildEriTensorGeneral(system.molecule, system.basis, eriOptions);
    ASSERT_TRUE(eri.has_value()) << eri.error().message;

    FockBuildOptions linkOptions;
    linkOptions.accuracy = AccuracyPreset::kTight;
    linkOptions.exchangeScreen = ExchangeScreen::kLink;
    linkOptions.useCertifiedMixedPrecision = false;
    FockBuildOptions noneOptions;
    noneOptions.accuracy = AccuracyPreset::kTight;
    noneOptions.exchangeScreen = ExchangeScreen::kNone;
    noneOptions.useCertifiedMixedPrecision = false;
    auto linkBuilder =
        DirectJkFockBuilder::Create(system.molecule, system.basis, system.core, linkOptions);
    ASSERT_TRUE(linkBuilder.has_value()) << linkBuilder.error().message;
    auto noneBuilder =
        DirectJkFockBuilder::Create(system.molecule, system.basis, system.core, noneOptions);
    ASSERT_TRUE(noneBuilder.has_value()) << noneBuilder.error().message;

    for (const Eigen::MatrixXd& density :
         {MakeTransitionDensity(system.nFunctions), MakeOneSidedDensity(system.nFunctions)})
    {
        const Eigen::MatrixXd reference = DenseKMatrix(*eri, density);
        auto densityTensor = ToTensor(density);
        ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;
        auto noneResult = RunKOnly(*noneBuilder, *densityTensor, DensitySymmetry::kAsymmetric);
        ASSERT_TRUE(noneResult.has_value()) << noneResult.error().message;
        auto linkResult = RunKOnly(*linkBuilder, *densityTensor, DensitySymmetry::kAsymmetric);
        ASSERT_TRUE(linkResult.has_value()) << linkResult.error().message;
        ASSERT_TRUE(noneResult->matrices[0].exchange.has_value());
        ASSERT_TRUE(linkResult->matrices[0].exchange.has_value());
        const double noneDifference =
            MaxAbsDiff(ToMatrix(*noneResult->matrices[0].exchange), reference);
        const double linkDifference =
            MaxAbsDiff(ToMatrix(*linkResult->matrices[0].exchange), reference);
        EXPECT_LE(noneDifference, 1e-12) << "none vs dense " << noneDifference;
        EXPECT_LE(linkDifference, 1e-10) << "link vs dense " << linkDifference;
    }
}

TEST(LinkExchangeTest, GeneralExchangeOnlyPanelDoesNotSymmetrizeTheDensity) {
    auto systemResult = MakeWaterSystem();
    ASSERT_TRUE(systemResult.has_value()) << systemResult.error().message;
    System& system = *systemResult;
    const Eigen::MatrixXd density = MakeTransitionDensity(system.nFunctions);
    const Eigen::MatrixXd symmetrized = 0.5 * (density + density.transpose());
    EXPECT_GT(MaxAbsDiff(density, density.transpose()), 1e-3)
        << "the general transition density fixture must be non-symmetric";

    EriDenseOptions eriOptions;
    eriOptions.screen = false;
    auto eri = BuildEriTensorGeneral(system.molecule, system.basis, eriOptions);
    ASSERT_TRUE(eri.has_value()) << eri.error().message;
    const Eigen::MatrixXd reference = DenseKMatrix(*eri, density);
    const Eigen::MatrixXd symmetrizedReference = DenseKMatrix(*eri, symmetrized);
    EXPECT_GE(MaxAbsDiff(symmetrizedReference, reference), 1e-3)
        << "negative control: symmetrizing P must move K(P) by more than 1e-3";

    FockBuildOptions linkOptions;
    linkOptions.accuracy = AccuracyPreset::kTight;
    linkOptions.exchangeScreen = ExchangeScreen::kLink;
    linkOptions.useCertifiedMixedPrecision = false;
    linkOptions.maxParallelChunks = 1;
    auto builder =
        DirectJkFockBuilder::Create(system.molecule, system.basis, system.core, linkOptions);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;
    auto densityTensor = ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;

    constexpr std::size_t kPanel = 32;
    std::vector<JkRequest> requests(
        kPanel, JkRequest{&*densityTensor, DensitySymmetry::kAsymmetric, false, true});
    auto result = builder->BuildJkMany(requests);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    EXPECT_EQ(result->stats.densities, kPanel);
    EXPECT_EQ(result->stats.parts, kPanel);
    EXPECT_EQ(result->stats.coulombParts, 0U);
    EXPECT_EQ(result->stats.exchangeParts, kPanel);
    EXPECT_EQ(result->stats.linkParts, kPanel);
    EXPECT_EQ(result->stats.quartetPasses, 1u);
    EXPECT_EQ(result->stats.quartetsEvaluated, result->stats.unionQuartets);
    ASSERT_EQ(result->matrices.size(), kPanel);

    for (const qcx::integrals::JkMatrices& matrices : result->matrices)
    {
        EXPECT_FALSE(matrices.coulomb.has_value())
            << "coulomb_builds must be zero on an exchange-only panel";
        ASSERT_TRUE(matrices.exchange.has_value());
        EXPECT_LE(MaxAbsDiff(ToMatrix(*matrices.exchange), reference), 1e-10)
            << "the general exchange contraction must match K(P) with P unsymmetrized";
    }

    std::cout << "[general exchange] density_symmetry=general coulomb_builds=0 trials=" << kPanel
              << " passes=" << result->stats.quartetPasses
              << " union=" << result->stats.unionQuartets
              << " max_diff=" << MaxAbsDiff(ToMatrix(*result->matrices[0].exchange), reference)
              << "\n";
}

TEST(LinkExchangeTest, CanonicalBlockOnlyScreenIsTheNegativeControl) {
    auto systemResult = MakeWaterSystem();
    ASSERT_TRUE(systemResult.has_value()) << systemResult.error().message;
    System& system = *systemResult;
    const Eigen::MatrixXd density = MakeOneSidedDensity(system.nFunctions);
    auto pairList = BuildShellPairs(system.molecule, system.basis);
    ASSERT_TRUE(pairList.has_value()) << pairList.error().message;
    auto schwarz = ComputeSchwarzBounds(system.molecule, system.basis);
    ASSERT_TRUE(schwarz.has_value()) << schwarz.error().message;
    EriDenseOptions eriOptions;
    eriOptions.screen = false;
    auto eri = BuildEriTensorGeneral(system.molecule, system.basis, eriOptions);
    ASSERT_TRUE(eri.has_value()) << eri.error().message;
    const double tau = DensityThreshold(AccuracyPreset::kNormal);
    const qcx::integrals::internal::LinkStaticLists base =
        qcx::integrals::internal::BuildLinkStaticLists(*pairList, *schwarz);
    const std::vector<double> fullPairMax = MakeScreenOnPairMax(density, *pairList);
    const std::vector<double> canonicalPairMax =
        qcx::integrals::internal::BuildShellPairMaxDensity(density, *pairList);
    const qcx::integrals::internal::LinkLists fullLists =
        qcx::integrals::internal::BuildLinkLists(*pairList, base, fullPairMax, tau);
    // The negative control: the walk's gate reads the stored canonical block of
    // the one-sided density instead of max(|P|, |P^T|).
    const qcx::integrals::internal::LinkLists badLists =
        qcx::integrals::internal::BuildLinkLists(*pairList, base, canonicalPairMax, tau);
    const qcx::integrals::PairPairRestriction unrestricted;
    std::vector<std::pair<std::size_t, std::size_t>> fullKept;
    std::vector<std::pair<std::size_t, std::size_t>> badKept;
    qcx::integrals::internal::WalkLinkKeptQuartets(
        *pairList, fullLists, tau, unrestricted, [&](std::size_t bra, std::size_t ket) {
            fullKept.emplace_back(bra, ket);
        });
    qcx::integrals::internal::WalkLinkKeptQuartets(
        *pairList, badLists, tau, unrestricted, [&](std::size_t bra, std::size_t ket) {
            badKept.emplace_back(bra, ket);
        });
    EXPECT_LT(badKept.size(), fullKept.size());
    const Eigen::MatrixXd reference = DenseKMatrix(*eri, density);
    const Eigen::MatrixXd fullK = KFromKeptSet(*eri, density, *pairList, fullKept);
    const Eigen::MatrixXd badK = KFromKeptSet(*eri, density, *pairList, badKept);
    EXPECT_LE(MaxAbsDiff(fullK, reference), 1e-9);
    EXPECT_GE(MaxAbsDiff(badK, reference), 1e-3);
}

TEST(LinkExchangeTest, MixedRequestsRunOneUnionPassWithLinkParts) {
    auto systemResult = MakeWaterSystem();
    ASSERT_TRUE(systemResult.has_value()) << systemResult.error().message;
    System& system = *systemResult;
    const std::size_t n = system.nFunctions;
    const Eigen::MatrixXd symmetric = MakeLocalisedDensity(n);
    const Eigen::MatrixXd symmetricSecond = 1.3 * MakeLocalisedDensity(n);
    const Eigen::MatrixXd transition = MakeTransitionDensity(n);
    const Eigen::MatrixXd antisymmetric = transition - transition.transpose();
    std::vector<CpuTensor2> tensors;
    tensors.push_back(std::move(*ToTensor(symmetric)));
    tensors.push_back(std::move(*ToTensor(transition)));
    tensors.push_back(std::move(*ToTensor(antisymmetric)));
    tensors.push_back(std::move(*ToTensor(symmetricSecond)));
    std::vector<JkRequest> requests = {
        JkRequest{&tensors[0], DensitySymmetry::kSymmetric, false, true},
        JkRequest{&tensors[1], DensitySymmetry::kAsymmetric, false, true},
        JkRequest{&tensors[2], DensitySymmetry::kAntisymmetric, false, true},
        JkRequest{&tensors[3], DensitySymmetry::kSymmetric, true, false},
        JkRequest{&tensors[0], DensitySymmetry::kSymmetric, true, false},
        JkRequest{&tensors[1], DensitySymmetry::kAsymmetric, false, true},
    };

    FockBuildOptions options;
    options.exchangeScreen = ExchangeScreen::kLink;
    options.useCertifiedMixedPrecision = false;
    options.maxParallelChunks = 1;
    auto builder = DirectJkFockBuilder::Create(system.molecule, system.basis, system.core, options);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;
    const JkRequest probes[] = {
        requests[0], requests[1], requests[2], requests[3], requests[4], requests[5]};
    std::vector<std::size_t> singlePartCounts;

    for (const JkRequest& probe : probes)
    {
        auto single = builder->BuildJkMany(std::span<const JkRequest>(&probe, 1));
        ASSERT_TRUE(single.has_value()) << single.error().message;
        ASSERT_EQ(single->stats.partQuartets.size(), 1u);
        singlePartCounts.push_back(single->stats.partQuartets[0]);
    }

    for (std::size_t count = 1; count <= requests.size(); ++count)
    {
        auto result = builder->BuildJkMany(std::span<const JkRequest>(&requests[0], count));
        ASSERT_TRUE(result.has_value()) << "k = " << count << ": " << result.error().message;
        EXPECT_EQ(result->stats.quartetPasses, 1u);
        EXPECT_EQ(result->stats.quartetsEvaluated, result->stats.unionQuartets);
        ASSERT_EQ(result->stats.partQuartets.size(), result->stats.parts);
        ASSERT_EQ(result->stats.partWalkVisits.size(), result->stats.parts);
        ASSERT_EQ(result->stats.partWalkEmitted.size(), result->stats.parts);
        std::size_t expectedLinkParts = 0;

        for (std::size_t r = 0; r < count; ++r)
        {
            const std::size_t partIndex = r;

            if (requests[r].exchange)
            {
                ++expectedLinkParts;
                EXPECT_GE(result->stats.partWalkVisits[partIndex] > 0, singlePartCounts[r] > 0);
                EXPECT_GE(result->stats.partWalkEmitted[partIndex], singlePartCounts[r]);
            }
        }

        EXPECT_EQ(result->stats.linkParts, expectedLinkParts);
        EXPECT_EQ(result->stats.partQuartets,
                  std::vector<std::size_t>(singlePartCounts.begin(),
                                           singlePartCounts.begin() +
                                               static_cast<std::ptrdiff_t>(count)));
    }
}

TEST(LinkExchangeTest, ExchangeOnlyBuilderSkipsTheNeighbourList) {
    auto systemResult = MakeWaterSystem();
    ASSERT_TRUE(systemResult.has_value()) << systemResult.error().message;
    System& system = *systemResult;
    auto densityTensor = ToTensor(MakeLocalisedDensity(system.nFunctions));
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;
    FockBuildOptions options;
    options.buildExchangeOnly = true;
    options.exchangeScreen = ExchangeScreen::kLink;
    options.useCertifiedMixedPrecision = false;
    options.maxParallelChunks = 1;
    auto builder = DirectJkFockBuilder::Create(system.molecule, system.basis, system.core, options);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;
    auto result = RunKOnly(*builder, *densityTensor, DensitySymmetry::kSymmetric);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    EXPECT_EQ(result->stats.candidateQuartets, 0u);
    EXPECT_GT(result->stats.linkParts, 0u);
    EXPECT_GT(result->stats.partQuartets[0], 0u);
}

TEST(LinkExchangeTest, LinkRefusesFusedBuildsAndUnservedKernels) {
    auto systemResult = MakeWaterSystem();
    ASSERT_TRUE(systemResult.has_value()) << systemResult.error().message;
    System& system = *systemResult;
    auto densityTensor = ToTensor(MakeLocalisedDensity(system.nFunctions));
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;
    FockBuildOptions fusedOptions;
    fusedOptions.exchangeScreen = ExchangeScreen::kLink;
    auto fusedBuilder =
        DirectJkFockBuilder::Create(system.molecule, system.basis, system.core, fusedOptions);
    ASSERT_TRUE(fusedBuilder.has_value()) << fusedBuilder.error().message;
    auto fusedFock = fusedBuilder->BuildFock(*densityTensor);
    ASSERT_FALSE(fusedFock.has_value());
    EXPECT_EQ(fusedFock.error().code, qcx::ErrorCode::kInvalidArgument);
    EXPECT_EQ(fusedFock.error().id, qcx::integrals::refusal::kLinkCoulombUnserved.id);
    const JkRequest fusedRequest{&*densityTensor, DensitySymmetry::kSymmetric, true, true};
    auto fusedMany = fusedBuilder->BuildJkMany(std::span<const JkRequest>(&fusedRequest, 1));
    ASSERT_FALSE(fusedMany.has_value());
    EXPECT_EQ(fusedMany.error().id, qcx::integrals::refusal::kLinkCoulombUnserved.id);

    FockBuildOptions exchangeOnly;
    exchangeOnly.buildExchangeOnly = true;
    exchangeOnly.exchangeScreen = ExchangeScreen::kLink;
    exchangeOnly.useCertifiedMixedPrecision = false;
    auto exchangeBuilder =
        DirectJkFockBuilder::Create(system.molecule, system.basis, system.core, exchangeOnly);
    ASSERT_TRUE(exchangeBuilder.has_value()) << exchangeBuilder.error().message;
    auto attenuated = qcx::integrals::TwoElectronKernel::Create(
        {qcx::integrals::KernelTerm{qcx::integrals::KernelKind::kErf, 1.0, 0.33}});
    ASSERT_TRUE(attenuated.has_value());
    const JkRequest kOnlyRequest{&*densityTensor, DensitySymmetry::kSymmetric, false, true};
    auto kernelRefused =
        exchangeBuilder->BuildJkMany(std::span<const JkRequest>(&kOnlyRequest, 1), &*attenuated);
    ASSERT_FALSE(kernelRefused.has_value());
    EXPECT_EQ(kernelRefused.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(kernelRefused.error().id, qcx::integrals::refusal::kLinkKernelUnserved.id);

    auto weakBudget = qcx::memory::WorkspaceBudget::Create(std::size_t{64} * 1024 * 1024);
    ASSERT_TRUE(weakBudget.has_value()) << weakBudget.error().message;
    FockBuildOptions lightOptions = exchangeOnly;
    lightOptions.workspaceBudget = &*weakBudget;
    lightOptions.lightPathChunkPairs = 5;
    auto lightBuilder =
        DirectJkFockBuilder::Create(system.molecule, system.basis, system.core, lightOptions);
    ASSERT_FALSE(lightBuilder.has_value());
    EXPECT_EQ(lightBuilder.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(lightBuilder.error().id, qcx::integrals::refusal::kLinkRouteUnserved.id);

#if defined(QcxHasCuda)
    auto device = qcx::integrals::GpuJkFockBuilder::Create(
        system.molecule, system.basis, system.core, exchangeOnly);
    ASSERT_FALSE(device.has_value());
    EXPECT_EQ(device.error().id, qcx::integrals::refusal::kLinkDeviceUnserved.id);
#endif
}

} // namespace
