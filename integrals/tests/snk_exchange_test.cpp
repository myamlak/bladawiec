// Semi-numerical exchange (sn-K / COSX) on a fixed grid: the symmetric
// overlap fit reaches the exact exchange limit as the grid is refined, the
// fit metric is reported, and the raw K_sn is distinct from its symmetrised
// Fock matrix.

#include "alkane_sto3g.hpp"
#include "h2o_ccpvdz.hpp"
#include "h2o_sto3g.hpp"
#include "internal/md_batch.hpp"
#include "internal/md_derivative.hpp"
#include "internal/md_one_electron.hpp"
#include "internal/snk_kernel_probe.hpp"
#include "qcx/backend/cpu_backend.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/grid/ao_evaluator.hpp"
#include "qcx/grid/molecular_grid.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/snk_exchange.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <optional>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using CpuTensor4 = qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>;
using qcx::integrals::SnkExchangeStats;
using qcx::integrals::SnkGrid;
using qcx::integrals::SnkOptions;
using qcx::integrals::SnkOverlapFit;
using qcx::testing::ToMatrix;
using qcx::testing::ToTensor;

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

Eigen::MatrixXd DenseK(const CpuTensor4& eri, const Eigen::MatrixXd& density) {
    const Eigen::Index n = density.rows();
    Eigen::MatrixXd k = Eigen::MatrixXd::Zero(n, n);

    for (Eigen::Index i = 0; i < n; ++i)
    {
        for (Eigen::Index j = 0; j < n; ++j)
        {
            double value = 0.0;

            for (Eigen::Index l = 0; l < n; ++l)
            {
                for (Eigen::Index s = 0; s < n; ++s)
                {
                    value += eri(static_cast<std::size_t>(i),
                                 static_cast<std::size_t>(l),
                                 static_cast<std::size_t>(s),
                                 static_cast<std::size_t>(j)) *
                             density(l, s);
                }
            }

            k(i, j) = value;
        }
    }

    return k;
}

SnkGrid MakeGrid(const qcx::molecule::Molecule& molecule,
                 std::size_t radialPoints,
                 std::size_t angularPoints) {
    auto grid = qcx::grid::MolecularGrid::Create(molecule, radialPoints, angularPoints, 0.5);
    EXPECT_TRUE(grid.has_value());
    SnkGrid snkGrid;
    snkGrid.points.reserve(grid->Size());
    snkGrid.weights.reserve(grid->Size());
    snkGrid.pointAtoms.reserve(grid->Size());

    for (std::size_t p = 0; p < grid->Size(); ++p)
    {
        snkGrid.points.push_back(grid->Point(p));
        snkGrid.weights.push_back(grid->Weight(p));
        snkGrid.pointAtoms.push_back(grid->AtomIndex(p));
    }

    return snkGrid;
}

SnkOptions ScreenOffOptions() {
    SnkOptions options;
    options.trimWeight = 0.0;
    options.aoThreshold = 0.0;
    options.densityThreshold = 0.0;
    options.pointBatch = 128;
    options.pairThreshold = 0.0;
    options.kThreshold = 0.0;
    return options;
}

double ExchangeEnergy(const Eigen::MatrixXd& density, const Eigen::MatrixXd& k) {
    return -0.25 * density.cwiseProduct(k).sum();
}

TEST(SnkExchangeTest, SymmetricFitMatchesDenseExchangeOnAWaterGrid) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const std::size_t n = 7;
    const Eigen::MatrixXd density = MakeLocalisedDensity(n);
    auto densityTensor = ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;

    qcx::integrals::EriDenseOptions eriOptions;
    eriOptions.screen = false;
    auto eri = qcx::integrals::BuildEriTensorGeneral(*molecule, *basis, eriOptions);
    ASSERT_TRUE(eri.has_value()) << eri.error().message;
    const Eigen::MatrixXd exactK = DenseK(*eri, density);
    const double exactEnergy = ExchangeEnergy(density, exactK);

    const SnkGrid grid = MakeGrid(*molecule, 30, 170);
    SnkOptions options;
    options.overlapFit = SnkOverlapFit::kSymmetric;
    SnkExchangeStats stats;
    auto fitted = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid, options, &stats);
    ASSERT_TRUE(fitted.has_value()) << fitted.error().message;
    const Eigen::MatrixXd raw = ToMatrix(*fitted);
    const Eigen::MatrixXd fittedSym = 0.5 * (raw + raw.transpose());
    const double fittedEnergy = ExchangeEnergy(density, raw);
    const double fittedKError = (fittedSym - exactK).cwiseAbs().maxCoeff();
    const double rawAsymmetry = (raw - raw.transpose()).cwiseAbs().maxCoeff();

    SnkOptions noFit;
    noFit.overlapFit = SnkOverlapFit::kNone;
    SnkExchangeStats noFitStats;
    auto unfitted = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid, noFit, &noFitStats);
    ASSERT_TRUE(unfitted.has_value()) << unfitted.error().message;
    const Eigen::MatrixXd rawUnfitted = ToMatrix(*unfitted);
    const Eigen::MatrixXd unfittedSym = 0.5 * (rawUnfitted + rawUnfitted.transpose());
    const double unfittedEnergy = ExchangeEnergy(density, rawUnfitted);
    const double unfittedKError = (unfittedSym - exactK).cwiseAbs().maxCoeff();

    std::cout << "[snk] points " << stats.keptPoints << " blocks " << stats.potentialBlocks
              << " fit metric min " << stats.fitMetricMinEigenvalue.value_or(0.0)
              << " fit deviation " << stats.fitMaxAbsDeviation << " fitted energy error "
              << std::abs(fittedEnergy - exactEnergy) << " fitted K error " << fittedKError
              << " raw asymmetry " << rawAsymmetry << " unfitted energy error "
              << std::abs(unfittedEnergy - exactEnergy) << " unfitted K error " << unfittedKError
              << "\n";

    auto pairList = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairList.has_value()) << pairList.error().message;
    EXPECT_EQ(stats.gridPoints, grid.points.size());
    EXPECT_EQ(stats.keptPoints, grid.points.size());
    EXPECT_EQ(stats.potentialBlocks, grid.points.size() * pairList->pairs.size());
    ASSERT_TRUE(stats.fitMetricMinEigenvalue.has_value());
    EXPECT_GT(*stats.fitMetricMinEigenvalue, 0.99);
    EXPECT_GT(stats.fitMaxAbsDeviation, 0.0);
    EXPECT_FALSE(noFitStats.fitMetricMinEigenvalue.has_value());
    EXPECT_DOUBLE_EQ(noFitStats.fitMaxAbsDeviation, 0.0);
    EXPECT_GT(rawAsymmetry, 0.0);
    EXPECT_LE(std::abs(fittedEnergy - exactEnergy), 1e-5);
    EXPECT_LE(fittedKError, 1e-4);
    EXPECT_LE(std::abs(unfittedEnergy - exactEnergy), 5e-5);
    EXPECT_LE(unfittedKError, 5e-4);
    EXPECT_LT(fittedKError, unfittedKError);
}

TEST(SnkExchangeTest, GeneralDensityIsNotSymmetrized) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const std::size_t n = 7;
    Eigen::MatrixXd density = Eigen::MatrixXd::Zero(7, 7);

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < i; ++j)
        {
            density(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                0.15 + 0.05 * static_cast<double>((i + 2 * j) % 4);
        }
    }

    const Eigen::MatrixXd transposed = density.transpose();
    const Eigen::MatrixXd symmetrized = 0.5 * (density + transposed);
    auto densityTensor = ToTensor(density);
    auto transposedTensor = ToTensor(transposed);
    auto symmetrizedTensor = ToTensor(symmetrized);
    ASSERT_TRUE(densityTensor.has_value());
    ASSERT_TRUE(transposedTensor.has_value());
    ASSERT_TRUE(symmetrizedTensor.has_value());

    const SnkGrid grid = MakeGrid(*molecule, 12, 50);
    SnkOptions options;
    auto kp =
        qcx::integrals::BuildSnkExchangeMatrix(*molecule, *basis, *densityTensor, grid, options);
    auto kt =
        qcx::integrals::BuildSnkExchangeMatrix(*molecule, *basis, *transposedTensor, grid, options);
    auto ks = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *symmetrizedTensor, grid, options);
    ASSERT_TRUE(kp.has_value()) << kp.error().message;
    ASSERT_TRUE(kt.has_value()) << kt.error().message;
    ASSERT_TRUE(ks.has_value()) << ks.error().message;
    const Eigen::MatrixXd matrixP = ToMatrix(*kp);
    const Eigen::MatrixXd matrixT = ToMatrix(*kt);
    const Eigen::MatrixXd matrixS = ToMatrix(*ks);

    const double unsymmetrized = (matrixP - matrixS).cwiseAbs().maxCoeff();
    const double linearity = (matrixP + matrixT - 2.0 * matrixS).cwiseAbs().maxCoeff();
    std::cout << "[snk general] unsymmetrized " << unsymmetrized << " linearity " << linearity
              << "\n";
    EXPECT_GT(unsymmetrized, 1e-4)
        << "K_sn(P) must not equal K_sn((P + P^T)/2): P is not symmetrised internally";
    EXPECT_LE(linearity, 1e-12) << "K_sn must be linear in its density argument";
}

TEST(SnkExchangeTest, PointTrimDropsZeroWeightPointsWithoutChangingK) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto densityTensor = ToTensor(MakeLocalisedDensity(7));
    ASSERT_TRUE(densityTensor.has_value());

    const SnkGrid rawGrid = MakeGrid(*molecule, 12, 50);
    SnkGrid grid;
    double minPositiveWeight = 1.0;
    bool anyPositive = false;

    for (std::size_t p = 0; p < rawGrid.points.size(); ++p)
    {
        if (rawGrid.weights[p] == 0.0)
        {
            continue;
        }

        grid.points.push_back(rawGrid.points[p]);
        grid.weights.push_back(rawGrid.weights[p]);
        grid.pointAtoms.push_back(rawGrid.pointAtoms[p]);

        if (rawGrid.weights[p] > 0.0)
        {
            minPositiveWeight =
                anyPositive ? std::min(minPositiveWeight, rawGrid.weights[p]) : rawGrid.weights[p];
            anyPositive = true;
        }
    }

    ASSERT_TRUE(anyPositive);
    const std::size_t basePoints = grid.points.size();
    grid.points.push_back({0.0, 0.0, 0.0});
    grid.weights.push_back(0.0);
    grid.pointAtoms.push_back(0);

    SnkOptions trimmed;
    trimmed.trimWeight = 0.5 * minPositiveWeight;
    SnkExchangeStats trimmedStats;
    auto trimmedK = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid, trimmed, &trimmedStats);
    ASSERT_TRUE(trimmedK.has_value()) << trimmedK.error().message;

    SnkOptions keepAll;
    SnkExchangeStats allStats;
    auto allK = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid, keepAll, &allStats);
    ASSERT_TRUE(allK.has_value()) << allK.error().message;

    EXPECT_EQ(trimmedStats.gridPoints, basePoints + 1);
    EXPECT_EQ(trimmedStats.keptPoints, basePoints);
    EXPECT_EQ(trimmedStats.trimmedPoints, 1u);
    EXPECT_EQ(allStats.trimmedPoints, 0u);
    EXPECT_EQ(allStats.keptPoints, basePoints + 1);
    EXPECT_LT(trimmedStats.potentialBlocks, allStats.potentialBlocks);
    EXPECT_GT(trimmedStats.peakWorkspaceBytes, 0u);
    EXPECT_LE((ToMatrix(*trimmedK) - ToMatrix(*allK)).cwiseAbs().maxCoeff(), 1e-12);
}

TEST(SnkExchangeTest, DensityScreenPrunesPotentialBlocksWithinTolerance) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto densityTensor = ToTensor(MakeLocalisedDensity(7));
    ASSERT_TRUE(densityTensor.has_value());
    const SnkGrid grid = MakeGrid(*molecule, 20, 110);

    SnkOptions full;
    SnkExchangeStats fullStats;
    auto fullK = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid, full, &fullStats);
    ASSERT_TRUE(fullK.has_value()) << fullK.error().message;

    SnkOptions screened;
    screened.aoThreshold = 1e-10;
    screened.densityThreshold = 1e-8;
    SnkExchangeStats screenedStats;
    auto screenedK = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid, screened, &screenedStats);
    ASSERT_TRUE(screenedK.has_value()) << screenedK.error().message;
    const double difference = (ToMatrix(*screenedK) - ToMatrix(*fullK)).cwiseAbs().maxCoeff();

    auto pairList = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairList.has_value()) << pairList.error().message;
    const std::size_t pairCount = pairList->pairs.size();
    std::cout << "[snk screen] blocks " << fullStats.potentialBlocks << " -> "
              << screenedStats.potentialBlocks << " skipped "
              << screenedStats.skippedPotentialBlocks << " live " << screenedStats.livePoints
              << " K diff " << difference << "\n";
    EXPECT_GT(screenedStats.skippedPotentialBlocks, 0u);
    EXPECT_LT(screenedStats.potentialBlocks, fullStats.potentialBlocks);
    EXPECT_EQ(screenedStats.potentialBlocks + screenedStats.skippedPotentialBlocks,
              screenedStats.livePoints * pairCount);
    EXPECT_EQ(fullStats.skippedPotentialBlocks, 0u);
    EXPECT_EQ(screenedStats.trimmedPoints, 0u);
    EXPECT_EQ(screenedStats.candidatePairs, pairCount);
    EXPECT_GT(screenedStats.aoSkippedShellPoints, 0u);
    EXPECT_GT(screenedStats.densitySkippedShells, 0u);
    EXPECT_TRUE(screenedStats.minAoScreenMargin.has_value());
    EXPECT_TRUE(screenedStats.minDensityScreenMargin.has_value());
    EXPECT_GE(*screenedStats.minAoScreenMargin, 0.0);
    EXPECT_GE(*screenedStats.minDensityScreenMargin, 0.0);
    EXPECT_FALSE(fullStats.minAoScreenMargin.has_value());
    EXPECT_FALSE(fullStats.minDensityScreenMargin.has_value());
    EXPECT_GT(screenedStats.peakWorkspaceBytes, 0u);
    EXPECT_LE(difference, 1e-6);

    // With the AO screen off, no point or shell is dropped; the density
    // screen alone leaves K unchanged when the threshold is below all F
    // entries.
    SnkOptions aoOnly;
    aoOnly.aoThreshold = 1e-10;
    SnkExchangeStats aoStats;
    auto aoK = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid, aoOnly, &aoStats);
    ASSERT_TRUE(aoK.has_value()) << aoK.error().message;
    EXPECT_EQ(aoStats.potentialBlocks + aoStats.skippedPotentialBlocks,
              aoStats.livePoints * pairCount);
    EXPECT_LE((ToMatrix(*aoK) - ToMatrix(*fullK)).cwiseAbs().maxCoeff(), 1e-9);
}

TEST(SnkExchangeTest, ScreenDiagnosticsCoverPairAndKScreens) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto densityTensor = ToTensor(MakeLocalisedDensity(7));
    ASSERT_TRUE(densityTensor.has_value());
    const SnkGrid grid = MakeGrid(*molecule, 10, 26);
    auto pairList = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairList.has_value()) << pairList.error().message;

    SnkOptions pairOptions;
    pairOptions.overlapFit = qcx::integrals::SnkOverlapFit::kNone;
    pairOptions.pairThreshold = 1.0;
    SnkExchangeStats pairStats;
    auto pairK = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid, pairOptions, &pairStats);
    ASSERT_TRUE(pairK.has_value()) << pairK.error().message;
    EXPECT_EQ(pairStats.candidatePairs, pairList->pairs.size());
    EXPECT_GT(pairStats.pairListExcludedPairs, 0u);
    EXPECT_LE(pairStats.pairListExcludedPairs, pairStats.candidatePairs);
    EXPECT_TRUE(pairStats.minPairListMargin.has_value());
    EXPECT_GE(*pairStats.minPairListMargin, 0.0);
    EXPECT_FALSE(pairStats.minAoScreenMargin.has_value());
    EXPECT_FALSE(pairStats.minDensityScreenMargin.has_value());
    EXPECT_FALSE(pairStats.minKScreenMargin.has_value());
    EXPECT_TRUE(pairStats.omittedPotentialEnergyBound.has_value());
    EXPECT_GT(*pairStats.omittedPotentialEnergyBound, 0.0);

    SnkOptions kOptions;
    kOptions.overlapFit = qcx::integrals::SnkOverlapFit::kNone;
    kOptions.pairThreshold = 0.0;
    kOptions.kThreshold = 1e30;
    SnkExchangeStats kStats;
    auto kMatrix = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid, kOptions, &kStats);
    ASSERT_TRUE(kMatrix.has_value()) << kMatrix.error().message;
    EXPECT_GT(kStats.kSkippedPairSlots, 0u);
    EXPECT_TRUE(kStats.minKScreenMargin.has_value());
    EXPECT_GE(*kStats.minKScreenMargin, 0.0);
    EXPECT_FALSE(kStats.minAoScreenMargin.has_value());
    EXPECT_FALSE(kStats.minDensityScreenMargin.has_value());
    EXPECT_EQ(kStats.potentialBlocks, 0u);
    EXPECT_FALSE(kStats.minPairListMargin.has_value());
    EXPECT_TRUE(kStats.omittedPotentialEnergyBound.has_value());
    EXPECT_GT(*kStats.omittedPotentialEnergyBound, 0.0);
}

qcx::Result<qcx::molecule::Molecule> DisplacedMolecule(const qcx::molecule::Molecule& molecule,
                                                       std::size_t atom,
                                                       std::size_t axis,
                                                       double delta);

TEST(SnkExchangeTest, ScreenedGradientMatchesFixedGridFiniteDifference) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const Eigen::MatrixXd density = MakeLocalisedDensity(7);
    auto densityTensor = ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value());
    const SnkGrid grid = MakeGrid(*molecule, 10, 26);
    const SnkOptions screenOff = ScreenOffOptions();
    auto baseGradient = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *densityTensor, grid, screenOff);
    ASSERT_TRUE(baseGradient.has_value()) << baseGradient.error().message;

    auto checkCase = [&](const char* label, SnkOptions options, bool checkScreenOffAgreement) {
        auto gradient = qcx::integrals::ComputeSnkExchangeGradient(
            *molecule, *basis, *densityTensor, grid, options);
        ASSERT_TRUE(gradient.has_value()) << label << ": " << gradient.error().message;
        auto explicitK = qcx::integrals::BuildSnkExchangeMatrix(
            *molecule, *basis, *densityTensor, grid, options);
        ASSERT_TRUE(explicitK.has_value()) << label << ": " << explicitK.error().message;
        EXPECT_NEAR(gradient->exchangeEnergy, ExchangeEnergy(density, ToMatrix(*explicitK)), 1e-12)
            << label;

        if (options.aoThreshold > 0.0)
        {
            EXPECT_TRUE(gradient->stats.minAoScreenMargin.has_value()) << label;
        }

        if (options.densityThreshold > 0.0)
        {
            EXPECT_TRUE(gradient->stats.minDensityScreenMargin.has_value()) << label;
        }

        if (options.pairThreshold > 0.0)
        {
            EXPECT_TRUE(gradient->stats.minPairListMargin.has_value()) << label;
        } else
        {
            EXPECT_FALSE(gradient->stats.minPairListMargin.has_value()) << label;
        }

        if (options.kThreshold > 0.0)
        {
            EXPECT_TRUE(gradient->stats.minKScreenMargin.has_value()) << label;
        }

        const double gradientDifference =
            (gradient->gradient - baseGradient->gradient).cwiseAbs().maxCoeff();
        const double energyDifference =
            std::abs(gradient->exchangeEnergy - baseGradient->exchangeEnergy);

        if (checkScreenOffAgreement)
        {
            EXPECT_LE(gradientDifference, 1e-6) << label;
            EXPECT_LE(energyDifference, 1e-6) << label;
        }

        constexpr double kStep = 1e-4;
        double worst = 0.0;
        auto sameMembership = [](const SnkExchangeStats& left, const SnkExchangeStats& right) {
            return left.livePoints == right.livePoints &&
                   left.potentialBlocks == right.potentialBlocks &&
                   left.skippedPotentialBlocks == right.skippedPotentialBlocks &&
                   left.aoSkippedShellPoints == right.aoSkippedShellPoints &&
                   left.densitySkippedShells == right.densitySkippedShells &&
                   left.kSkippedPairSlots == right.kSkippedPairSlots &&
                   left.pairListExcludedPairs == right.pairListExcludedPairs;
        };

        for (std::size_t atom = 0; atom < molecule->AtomCount(); ++atom)
        {
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                double energies[2] = {};
                std::array<SnkExchangeStats, 2> displacedStats{};

                for (std::size_t side = 0; side < 2; ++side)
                {
                    auto displaced =
                        DisplacedMolecule(*molecule, atom, axis, side == 0 ? kStep : -kStep);
                    ASSERT_TRUE(displaced.has_value()) << displaced.error().message;
                    auto k = qcx::integrals::BuildSnkExchangeMatrix(
                        *displaced, *basis, *densityTensor, grid, options, &displacedStats[side]);
                    ASSERT_TRUE(k.has_value()) << k.error().message;
                    energies[side] = ExchangeEnergy(density, ToMatrix(*k));
                }

                EXPECT_TRUE(sameMembership(displacedStats[0], displacedStats[1])) << label;
                EXPECT_TRUE(sameMembership(displacedStats[0], gradient->stats)) << label;
                const double difference = (energies[0] - energies[1]) / (2.0 * kStep);
                const std::size_t entry = 3 * atom + axis;
                worst = std::max(
                    worst,
                    std::abs(gradient->gradient(static_cast<Eigen::Index>(entry)) - difference));
            }
        }

        std::cout << "[snk screened gradient " << label << "] h = " << kStep << " worst = " << worst
                  << " vsOff = " << gradientDifference << " energyVsOff = " << energyDifference
                  << " pairExcluded = " << gradient->stats.pairListExcludedPairs
                  << " skippedBlocks = " << gradient->stats.skippedPotentialBlocks
                  << " aoSkips = " << gradient->stats.aoSkippedShellPoints
                  << " fSkips = " << gradient->stats.densitySkippedShells
                  << " kSkips = " << gradient->stats.kSkippedPairSlots << "\n";
        EXPECT_LE(worst, 1e-8) << label;
    };

    SnkOptions pairOptions = ScreenOffOptions();
    pairOptions.pairThreshold = 1.0;
    checkCase("pair", pairOptions, false);

    SnkOptions pairProduction = ScreenOffOptions();
    pairProduction.pairThreshold = 1e-10;
    checkCase("pair-production", pairProduction, true);

    SnkOptions aoOptions = ScreenOffOptions();
    aoOptions.aoThreshold = 1e-10;
    checkCase("ao", aoOptions, true);

    SnkOptions densityOptions = ScreenOffOptions();
    densityOptions.densityThreshold = 1e-8;
    checkCase("density", densityOptions, true);

    SnkOptions kOptions = ScreenOffOptions();
    kOptions.kThreshold = 1e-10;
    checkCase("k", kOptions, true);

    SnkOptions combined = ScreenOffOptions();
    combined.pairThreshold = 1e-10;
    combined.aoThreshold = 1e-10;
    combined.densityThreshold = 1e-8;
    combined.kThreshold = 1e-10;
    checkCase("combined", combined, true);
}

TEST(SnkExchangeTest, GradientStatsCountDerivativeWork) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const Eigen::MatrixXd density = MakeLocalisedDensity(7);
    auto densityTensor = ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value());
    const SnkGrid grid = MakeGrid(*molecule, 10, 26);
    const SnkOptions options = ScreenOffOptions();

    auto gradient = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *densityTensor, grid, options);
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    const SnkExchangeStats& stats = gradient->stats;
    EXPECT_EQ(stats.potentialDerivativeBlocks, stats.potentialBlocks);
    EXPECT_GT(stats.potentialDerivativeComponents, 0u);
    EXPECT_GT(stats.overlapDerivativePairBlocks, 0u);
    EXPECT_GT(stats.overlapDerivativeCenterBlocks, 0u);
    EXPECT_EQ(stats.fitAdjointAoRows, stats.keptPoints * 7);
    EXPECT_EQ(stats.gridPointMotionEntries, 0u);
    EXPECT_EQ(stats.gridWeightDerivativeEntries, 0u);
    EXPECT_GT(stats.peakWorkspaceBytes, 0u);
}

qcx::Result<qcx::molecule::Molecule> DisplacedMolecule(const qcx::molecule::Molecule& molecule,
                                                       std::size_t atom,
                                                       std::size_t axis,
                                                       double delta) {
    auto coordinates = CpuTensor2::Create({molecule.AtomCount(), 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    for (std::size_t a = 0; a < molecule.AtomCount(); ++a)
    {
        for (std::size_t d = 0; d < 3; ++d)
        {
            (*coordinates)(a, d) = molecule.CoordinatesBohr()(a, d);
        }
    }

    (*coordinates)(atom, axis) += delta;
    coordinates->MarkHostDirty();
    return qcx::molecule::Molecule::Create(molecule.Atoms(), std::move(*coordinates), 0, 1);
}

TEST(SnkExchangeTest, FixedGridGradientMatchesFrozenGridFiniteDifference) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const Eigen::MatrixXd density = MakeLocalisedDensity(7);
    auto densityTensor = ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value());
    const SnkGrid grid = MakeGrid(*molecule, 10, 26);

    SnkOptions testOptions = ScreenOffOptions();
    auto gradient = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *densityTensor, grid, testOptions);
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    ASSERT_EQ(gradient->gradient.size(), 9);

    SnkOptions screenedOptions = ScreenOffOptions();
    screenedOptions.densityThreshold = 1e-8;
    auto screenedGradient = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *densityTensor, grid, screenedOptions);
    ASSERT_TRUE(screenedGradient.has_value()) << screenedGradient.error().message;
    auto screenedK = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid, screenedOptions);
    ASSERT_TRUE(screenedK.has_value()) << screenedK.error().message;
    EXPECT_NEAR(
        screenedGradient->exchangeEnergy, ExchangeEnergy(density, ToMatrix(*screenedK)), 1e-12);

    auto explicitK = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid, testOptions);
    ASSERT_TRUE(explicitK.has_value()) << explicitK.error().message;
    const double explicitEnergy = ExchangeEnergy(density, ToMatrix(*explicitK));
    EXPECT_NEAR(gradient->exchangeEnergy, explicitEnergy, 1e-12);

    constexpr double kStep = 1e-4;
    double worst = 0.0;

    for (std::size_t atom = 0; atom < molecule->AtomCount(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            double energies[2] = {};

            for (std::size_t side = 0; side < 2; ++side)
            {
                auto displaced =
                    DisplacedMolecule(*molecule, atom, axis, side == 0 ? kStep : -kStep);
                ASSERT_TRUE(displaced.has_value()) << displaced.error().message;
                auto k = qcx::integrals::BuildSnkExchangeMatrix(
                    *displaced, *basis, *densityTensor, grid, testOptions);
                ASSERT_TRUE(k.has_value()) << k.error().message;
                energies[side] = ExchangeEnergy(density, ToMatrix(*k));
            }

            const double difference = (energies[0] - energies[1]) / (2.0 * kStep);
            const std::size_t entry = 3 * atom + axis;
            worst = std::max(
                worst, std::abs(gradient->gradient(static_cast<Eigen::Index>(entry)) - difference));
        }
    }

    std::cout << "[snk gradient] h = " << kStep
              << " Bohr worst |analytic fixed-grid - FD| = " << worst << " Hartree/Bohr\n";
    EXPECT_LE(worst, 1e-8);
}

TEST(SnkExchangeTest, UnfittedGradientMatchesFrozenGridFiniteDifference) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const Eigen::MatrixXd density = MakeLocalisedDensity(7);
    auto densityTensor = ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;
    const SnkGrid grid = MakeGrid(*molecule, 10, 26);
    SnkOptions testOptions = ScreenOffOptions();
    testOptions.overlapFit = qcx::integrals::SnkOverlapFit::kNone;

    auto gradient = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *densityTensor, grid, testOptions);
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    ASSERT_EQ(gradient->gradient.size(), 9);
    auto explicitK = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid, testOptions);
    ASSERT_TRUE(explicitK.has_value()) << explicitK.error().message;
    EXPECT_NEAR(gradient->exchangeEnergy, ExchangeEnergy(density, ToMatrix(*explicitK)), 1e-12);

    constexpr double kStep = 1e-4;
    double worst = 0.0;

    for (std::size_t atom = 0; atom < molecule->AtomCount(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            double energies[2] = {};

            for (std::size_t side = 0; side < 2; ++side)
            {
                auto displaced =
                    DisplacedMolecule(*molecule, atom, axis, side == 0 ? kStep : -kStep);
                ASSERT_TRUE(displaced.has_value()) << displaced.error().message;
                auto k = qcx::integrals::BuildSnkExchangeMatrix(
                    *displaced, *basis, *densityTensor, grid, testOptions);
                ASSERT_TRUE(k.has_value()) << k.error().message;
                energies[side] = ExchangeEnergy(density, ToMatrix(*k));
            }

            const double difference = (energies[0] - energies[1]) / (2.0 * kStep);
            const std::size_t entry = 3 * atom + axis;
            worst = std::max(
                worst, std::abs(gradient->gradient(static_cast<Eigen::Index>(entry)) - difference));
        }
    }

    std::cout << "[snk unfitted gradient] h = " << kStep
              << " Bohr worst |analytic fixed-grid - FD| = " << worst << " Hartree/Bohr\n";
    EXPECT_LE(worst, 1e-8);
}

TEST(SnkExchangeTest, ScreenedMovingGridGradientMatchesMovingGridFiniteDifference) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const Eigen::MatrixXd density = MakeLocalisedDensity(7);
    auto densityTensor = ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value());

    qcx::integrals::SnkGridBuildOptions gridOptions;
    gridOptions.level = 1;
    gridOptions.includeMotion = true;
    auto built = qcx::integrals::BuildSnkGrid(*molecule, gridOptions);
    ASSERT_TRUE(built.has_value()) << built.error().message;
    ASSERT_NE(built->context, nullptr);

    SnkOptions testOptions = ScreenOffOptions();
    testOptions.pairThreshold = 1.0;
    testOptions.aoThreshold = 1e-10;
    testOptions.densityThreshold = 1e-8;
    testOptions.kThreshold = 1e-10;
    auto gradient = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *densityTensor, built->grid, testOptions, *built->context);
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;

    constexpr double kStep = 1e-4;
    double worst = 0.0;
    double maxGradient = 0.0;

    for (std::size_t atom = 0; atom < molecule->AtomCount(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            double energies[2] = {};

            for (std::size_t side = 0; side < 2; ++side)
            {
                auto displaced =
                    DisplacedMolecule(*molecule, atom, axis, side == 0 ? kStep : -kStep);
                ASSERT_TRUE(displaced.has_value()) << displaced.error().message;
                qcx::integrals::SnkGridBuildOptions displacedGridOptions;
                displacedGridOptions.level = gridOptions.level;
                auto displacedGrid = qcx::integrals::BuildSnkGrid(*displaced, displacedGridOptions);
                ASSERT_TRUE(displacedGrid.has_value()) << displacedGrid.error().message;
                auto k = qcx::integrals::BuildSnkExchangeMatrix(
                    *displaced, *basis, *densityTensor, displacedGrid->grid, testOptions);
                ASSERT_TRUE(k.has_value()) << k.error().message;
                energies[side] = ExchangeEnergy(density, ToMatrix(*k));
            }

            const double difference = (energies[0] - energies[1]) / (2.0 * kStep);
            const std::size_t entry = 3 * atom + axis;
            maxGradient = std::max(maxGradient, std::abs(difference));
            worst = std::max(
                worst, std::abs(gradient->gradient(static_cast<Eigen::Index>(entry)) - difference));
        }
    }

    std::cout << "[snk screened moving gradient] points " << built->grid.points.size()
              << " h = " << kStep << " worst = " << worst << " maxGradient = " << maxGradient
              << "\n";
    EXPECT_LE(worst, 1e-6);
}

TEST(SnkExchangeTest, CatalogueBuildsLevelsWithRecordsAndContext) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    qcx::integrals::SnkGridBuildOptions coarse;
    coarse.level = 1;
    auto coarseBuild = qcx::integrals::BuildSnkGrid(*molecule, coarse);
    ASSERT_TRUE(coarseBuild.has_value()) << coarseBuild.error().message;
    EXPECT_EQ(coarseBuild->level, 1u);
    EXPECT_EQ(coarseBuild->grid.points.size(), coarseBuild->grid.weights.size());
    EXPECT_EQ(coarseBuild->grid.points.size(), coarseBuild->grid.pointAtoms.size());
    ASSERT_EQ(coarseBuild->atoms.size(), molecule->AtomCount());
    EXPECT_EQ(coarseBuild->context, nullptr);
    std::size_t retainedSum = 0;

    for (std::size_t atom = 0; atom < coarseBuild->atoms.size(); ++atom)
    {
        const auto& record = coarseBuild->atoms[atom];
        EXPECT_EQ(record.atomIndex, atom);
        EXPECT_EQ(record.level, 1u);
        EXPECT_GT(record.retainedPoints, 0u);
        retainedSum += record.retainedPoints;
    }

    EXPECT_EQ(retainedSum, coarseBuild->grid.points.size());

    qcx::integrals::SnkGridBuildOptions fine;
    fine.level = 3;
    auto fineBuild = qcx::integrals::BuildSnkGrid(*molecule, fine);
    ASSERT_TRUE(fineBuild.has_value()) << fineBuild.error().message;
    EXPECT_GT(fineBuild->grid.points.size(), coarseBuild->grid.points.size());
    EXPECT_EQ(fineBuild->atoms.size(), molecule->AtomCount());

    qcx::integrals::SnkGridBuildOptions moved;
    moved.level = 1;
    moved.includeMotion = true;
    auto movedBuild = qcx::integrals::BuildSnkGrid(*molecule, moved);
    ASSERT_TRUE(movedBuild.has_value()) << movedBuild.error().message;
    const std::size_t points = movedBuild->grid.points.size();
    EXPECT_NE(movedBuild->context, nullptr);
    EXPECT_EQ(movedBuild->grid.points.size(), points);

    qcx::integrals::SnkGridBuildOptions invalid;
    invalid.level = 4;
    auto refused = qcx::integrals::BuildSnkGrid(*molecule, invalid);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kInvalidArgument);
}

TEST(SnkExchangeTest, MovingGridGradientMatchesMovingGridFiniteDifference) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const Eigen::MatrixXd density = MakeLocalisedDensity(7);
    auto densityTensor = ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value());

    qcx::integrals::SnkGridBuildOptions gridOptions;
    gridOptions.level = 1;
    gridOptions.includeMotion = true;
    auto built = qcx::integrals::BuildSnkGrid(*molecule, gridOptions);
    ASSERT_TRUE(built.has_value()) << built.error().message;

    ASSERT_NE(built->context, nullptr);
    SnkOptions testOptions = ScreenOffOptions();
    auto gradient = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *densityTensor, built->grid, testOptions, *built->context);
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    ASSERT_EQ(gradient->gradient.size(), 9);

    auto explicitK = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, built->grid, testOptions);
    ASSERT_TRUE(explicitK.has_value()) << explicitK.error().message;
    const double explicitEnergy = ExchangeEnergy(density, ToMatrix(*explicitK));
    EXPECT_NEAR(gradient->exchangeEnergy, explicitEnergy, 1e-12);

    constexpr double kStep = 1e-4;
    double worst = 0.0;

    for (std::size_t atom = 0; atom < molecule->AtomCount(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            double energies[2] = {};

            for (std::size_t side = 0; side < 2; ++side)
            {
                auto displaced =
                    DisplacedMolecule(*molecule, atom, axis, side == 0 ? kStep : -kStep);
                ASSERT_TRUE(displaced.has_value()) << displaced.error().message;
                qcx::integrals::SnkGridBuildOptions displacedGridOptions;
                displacedGridOptions.level = gridOptions.level;
                auto displacedGrid = qcx::integrals::BuildSnkGrid(*displaced, displacedGridOptions);
                ASSERT_TRUE(displacedGrid.has_value()) << displacedGrid.error().message;
                auto k = qcx::integrals::BuildSnkExchangeMatrix(
                    *displaced, *basis, *densityTensor, displacedGrid->grid, testOptions);
                ASSERT_TRUE(k.has_value()) << k.error().message;
                energies[side] = ExchangeEnergy(density, ToMatrix(*k));
            }

            const double difference = (energies[0] - energies[1]) / (2.0 * kStep);
            const std::size_t entry = 3 * atom + axis;
            worst = std::max(
                worst, std::abs(gradient->gradient(static_cast<Eigen::Index>(entry)) - difference));
        }
    }

    std::cout << "[snk moving gradient] level 1 points " << built->grid.points.size()
              << " h = " << kStep << " Bohr worst |analytic moving-grid - FD| = " << worst
              << " Hartree/Bohr\n";
    EXPECT_LE(worst, 1e-6);
}

TEST(SnkExchangeTest, GradientMatchesEnergyOptionsAndRejectsInvalidInputs) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const Eigen::MatrixXd density = MakeLocalisedDensity(7);
    auto densityTensor = ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;
    const SnkGrid grid = MakeGrid(*molecule, 10, 26);

    auto checkEnergyIdentity = [&](const SnkOptions& options) {
        auto gradient = qcx::integrals::ComputeSnkExchangeGradient(
            *molecule, *basis, *densityTensor, grid, options);
        ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
        auto energyMatrix = qcx::integrals::BuildSnkExchangeMatrix(
            *molecule, *basis, *densityTensor, grid, options);
        ASSERT_TRUE(energyMatrix.has_value()) << energyMatrix.error().message;
        EXPECT_NEAR(
            gradient->exchangeEnergy, ExchangeEnergy(density, ToMatrix(*energyMatrix)), 1e-12);
        EXPECT_EQ(gradient->stats.gridPoints, grid.points.size());
    };

    const SnkOptions defaults;
    ASSERT_GT(defaults.pairThreshold, 0.0);
    checkEnergyIdentity(defaults);

    SnkOptions options = ScreenOffOptions();
    checkEnergyIdentity(options);
    options.aoThreshold = 1e-10;
    checkEnergyIdentity(options);
    options = ScreenOffOptions();
    options.densityThreshold = 1e-8;
    checkEnergyIdentity(options);
    options = ScreenOffOptions();
    options.pairThreshold = 1e-10;
    checkEnergyIdentity(options);
    options = ScreenOffOptions();
    options.kThreshold = 1e-10;
    checkEnergyIdentity(options);

    SnkOptions invalid = ScreenOffOptions();
    invalid.pairThreshold = -1.0;
    auto invalidGradient = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *densityTensor, grid, invalid);
    ASSERT_FALSE(invalidGradient.has_value());
    EXPECT_EQ(invalidGradient.error().code, qcx::ErrorCode::kInvalidArgument);

    SnkOptions invalidBatch = ScreenOffOptions();
    invalidBatch.pointBatch = 0;
    auto invalidBatchGradient = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *densityTensor, grid, invalidBatch);
    ASSERT_FALSE(invalidBatchGradient.has_value());
    EXPECT_EQ(invalidBatchGradient.error().code, qcx::ErrorCode::kInvalidArgument);

    Eigen::MatrixXd asymmetricDensity = density;
    asymmetricDensity(0, 1) += 1e-3;
    auto asymmetricTensor = ToTensor(asymmetricDensity);
    ASSERT_TRUE(asymmetricTensor.has_value()) << asymmetricTensor.error().message;
    auto asymmetricGradient = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *asymmetricTensor, grid, ScreenOffOptions());
    ASSERT_FALSE(asymmetricGradient.has_value());
    EXPECT_EQ(asymmetricGradient.error().code, qcx::ErrorCode::kInvalidArgument);
}

} // namespace

namespace {

double OverlapFitMetricMinEigenvalue(const qcx::molecule::Molecule& molecule,
                                     const qcx::basisset::BasisSet& basis,
                                     const SnkGrid& grid) {
    auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basis);
    EXPECT_TRUE(overlap.has_value());
    const Eigen::MatrixXd s = ToMatrix(*overlap);
    const Eigen::Index n = s.rows();
    auto evaluator = qcx::grid::AoEvaluator::Create(molecule, basis);
    EXPECT_TRUE(evaluator.has_value());
    Eigen::MatrixXd x(static_cast<Eigen::Index>(grid.points.size()), n);
    Eigen::VectorXd weights(static_cast<Eigen::Index>(grid.points.size()));
    std::vector<double> row(static_cast<std::size_t>(n));

    for (std::size_t p = 0; p < grid.points.size(); ++p)
    {
        evaluator->Evaluate(grid.points[p], row);

        for (Eigen::Index m = 0; m < n; ++m)
        {
            x(static_cast<Eigen::Index>(p), m) = row[static_cast<std::size_t>(m)];
        }

        weights(static_cast<Eigen::Index>(p)) = grid.weights[p];
    }

    const Eigen::MatrixXd weighted = x.transpose() * weights.asDiagonal() * x;
    const Eigen::MatrixXd sn = 0.5 * (weighted + weighted.transpose());
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> overlapSolver(s);
    Eigen::MatrixXd inverseSqrt = Eigen::MatrixXd::Zero(n, n);

    for (Eigen::Index a = 0; a < n; ++a)
    {
        if (overlapSolver.eigenvalues()(a) > 0.0)
        {
            inverseSqrt += overlapSolver.eigenvectors().col(a) *
                           overlapSolver.eigenvectors().col(a).transpose() /
                           std::sqrt(overlapSolver.eigenvalues()(a));
        }
    }

    const Eigen::MatrixXd metric = inverseSqrt * sn * inverseSqrt;
    return Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(metric).eigenvalues().minCoeff();
}

} // namespace

TEST(SnkExchangeTest, CataloguePointCountsAndFitMetricsAreMeasured) {
    auto water = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(water.has_value()) << water.error().message;
    auto waterBasis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(waterBasis.has_value()) << waterBasis.error().message;
    auto butane = qcx::testing::MakeAlkaneSto3g(4);
    ASSERT_TRUE(butane.has_value()) << butane.error().message;
    const std::array<int, 2> elements{6, 1};
    auto butaneBasis = qcx::basisset::ParseNwchemDirectoryFiltered(
        std::string(QcxBasisDataDir) + "/def2-svp", elements);
    ASSERT_TRUE(butaneBasis.has_value()) << butaneBasis.error().message;

    double level1Butane = 0.0;
    double level2Butane = 0.0;
    double level3Butane = 0.0;

    for (std::uint16_t level = 1; level <= 3; ++level)
    {
        qcx::integrals::SnkGridBuildOptions options;
        options.level = level;
        auto waterGrid = qcx::integrals::BuildSnkGrid(*water, options);
        ASSERT_TRUE(waterGrid.has_value()) << waterGrid.error().message;
        auto butaneGrid = qcx::integrals::BuildSnkGrid(*butane, options);
        ASSERT_TRUE(butaneGrid.has_value()) << butaneGrid.error().message;
        const double waterMetric =
            OverlapFitMetricMinEigenvalue(*water, *waterBasis, waterGrid->grid);
        const double butaneMetric =
            OverlapFitMetricMinEigenvalue(*butane, *butaneBasis, butaneGrid->grid);
        std::cout << "[snk catalogue] level " << level << " water points "
                  << waterGrid->grid.points.size() << " metric " << waterMetric << " butane points "
                  << butaneGrid->grid.points.size() << " metric " << butaneMetric << "\n";
        EXPECT_TRUE(std::isfinite(waterMetric));
        EXPECT_TRUE(std::isfinite(butaneMetric));

        if (level == 1)
        {
            level1Butane = butaneMetric;
        } else if (level == 2)
        {
            level2Butane = butaneMetric;
        } else
        {
            level3Butane = butaneMetric;
        }

        for (const auto& record : butaneGrid->atoms)
        {
            EXPECT_EQ(record.level, level);
            EXPECT_GT(record.retainedPoints, 0u);
        }
    }

    EXPECT_LT(level1Butane, qcx::integrals::kSnkFitMetricFloor);
    EXPECT_GT(level2Butane, qcx::integrals::kSnkFitMetricFloor);
    EXPECT_GT(level3Butane, level2Butane);

    for (const auto [radial, angular] : {std::pair<std::size_t, std::size_t>{10, 26},
                                         std::pair<std::size_t, std::size_t>{12, 50},
                                         std::pair<std::size_t, std::size_t>{20, 74}})
    {
        const SnkGrid grid = MakeGrid(*water, radial, angular);
        std::cout << "[snk catalogue] test grid " << radial << "x" << angular << " points "
                  << grid.points.size() << " metric "
                  << OverlapFitMetricMinEigenvalue(*water, *waterBasis, grid) << "\n";
    }
}

TEST(SnkExchangeTest, CoarseButaneGridIsRefusedByFitMetric) {
    auto molecule = qcx::testing::MakeAlkaneSto3g(4);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const std::array<int, 2> elements{6, 1};
    auto basis = qcx::basisset::ParseNwchemDirectoryFiltered(
        std::string(QcxBasisDataDir) + "/def2-svp", elements);
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    ASSERT_TRUE(overlap.has_value()) << overlap.error().message;
    const std::size_t n = overlap->Shape()[0];
    auto densityTensor = ToTensor(MakeLocalisedDensity(n));
    ASSERT_TRUE(densityTensor.has_value());

    qcx::integrals::SnkGridBuildOptions gridOptions;
    gridOptions.level = 1;
    auto grid = qcx::integrals::BuildSnkGrid(*molecule, gridOptions);
    ASSERT_TRUE(grid.has_value()) << grid.error().message;

    SnkOptions options;
    auto k = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid->grid, options);
    ASSERT_FALSE(k.has_value());
    EXPECT_EQ(k.error().code, qcx::ErrorCode::kInvalidArgument);
    EXPECT_EQ(k.error().id, qcx::integrals::refusal::kSnkGridTooCoarse.id);
}

TEST(SnkExchangeTest, CatalogueExchangeErrorAgainstDenseOnWater) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const Eigen::MatrixXd density = MakeLocalisedDensity(7);
    auto densityTensor = ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value());
    qcx::integrals::EriDenseOptions eriOptions;
    eriOptions.screen = false;
    auto eri = qcx::integrals::BuildEriTensorGeneral(*molecule, *basis, eriOptions);
    ASSERT_TRUE(eri.has_value()) << eri.error().message;
    const Eigen::MatrixXd exactK = DenseK(*eri, density);
    const double exactEnergy = ExchangeEnergy(density, exactK);
    double level1Symmetric = 0.0;
    double level2Symmetric = 0.0;
    double level3Symmetric = 0.0;
    double level2Unfitted = 0.0;

    for (std::uint16_t level = 1; level <= 3; ++level)
    {
        for (const SnkOverlapFit fit : {SnkOverlapFit::kSymmetric, SnkOverlapFit::kNone})
        {
            qcx::integrals::SnkGridBuildOptions gridOptions;
            gridOptions.level = level;
            auto grid = qcx::integrals::BuildSnkGrid(*molecule, gridOptions);
            ASSERT_TRUE(grid.has_value()) << grid.error().message;
            SnkOptions options;
            options.overlapFit = fit;
            SnkExchangeStats stats;
            auto k = qcx::integrals::BuildSnkExchangeMatrix(
                *molecule, *basis, *densityTensor, grid->grid, options, &stats);

            if (!k.has_value())
            {
                std::cout << "[snk accuracy] level " << level << " fit "
                          << (fit == SnkOverlapFit::kSymmetric ? "symmetric" : "none")
                          << " refused id=" << k.error().id << "\n";
                continue;
            }

            const Eigen::MatrixXd raw = ToMatrix(*k);
            const Eigen::MatrixXd sym = 0.5 * (raw + raw.transpose());
            const double energyError = std::abs(ExchangeEnergy(density, raw) - exactEnergy);
            std::cout << "[snk accuracy] level " << level << " fit "
                      << (fit == SnkOverlapFit::kSymmetric ? "symmetric" : "none") << " points "
                      << stats.keptPoints << " energy error " << energyError << " K error "
                      << (sym - exactK).cwiseAbs().maxCoeff() << "\n";

            if (fit == SnkOverlapFit::kSymmetric)
            {
                if (level == 1)
                {
                    level1Symmetric = energyError;
                } else if (level == 2)
                {
                    level2Symmetric = energyError;
                } else
                {
                    level3Symmetric = energyError;
                }
            } else if (level == 2)
            { level2Unfitted = energyError; }
        }
    }

    EXPECT_LE(level2Symmetric, 1e-5);
    EXPECT_LE(level3Symmetric, 1e-6);
    EXPECT_LT(level3Symmetric, level1Symmetric);
    EXPECT_LT(level2Symmetric, level2Unfitted);
}

TEST(SnkExchangeTest, KHatUsesBothDensityOrientations) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const std::size_t n = 7;
    Eigen::MatrixXd density = Eigen::MatrixXd::Zero(7, 7);

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < i; ++j)
        {
            density(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                0.15 + 0.05 * static_cast<double>((i + 2 * j) % 4);
        }
    }

    const Eigen::MatrixXd transposed = density.transpose();
    const Eigen::MatrixXd symmetrized = 0.5 * (density + transposed);
    auto densityTensor = ToTensor(density);
    auto transposedTensor = ToTensor(transposed);
    auto symmetrizedTensor = ToTensor(symmetrized);
    ASSERT_TRUE(densityTensor.has_value());
    ASSERT_TRUE(transposedTensor.has_value());
    ASSERT_TRUE(symmetrizedTensor.has_value());
    const SnkGrid grid = MakeGrid(*molecule, 12, 50);
    SnkOptions options;
    SnkExchangeStats stats;
    auto kHat = qcx::integrals::BuildSnkExchangeKHatMatrix(
        *molecule, *basis, *densityTensor, grid, options, &stats);
    auto kHatTransposed = qcx::integrals::BuildSnkExchangeKHatMatrix(
        *molecule, *basis, *transposedTensor, grid, options);
    auto raw =
        qcx::integrals::BuildSnkExchangeMatrix(*molecule, *basis, *densityTensor, grid, options);
    auto rawTransposed =
        qcx::integrals::BuildSnkExchangeMatrix(*molecule, *basis, *transposedTensor, grid, options);
    auto kHatSym = qcx::integrals::BuildSnkExchangeKHatMatrix(
        *molecule, *basis, *symmetrizedTensor, grid, options);
    auto rawSym = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *symmetrizedTensor, grid, options);
    ASSERT_TRUE(kHat.has_value()) << kHat.error().message;
    ASSERT_TRUE(kHatTransposed.has_value()) << kHatTransposed.error().message;
    ASSERT_TRUE(raw.has_value()) << raw.error().message;
    ASSERT_TRUE(rawTransposed.has_value()) << rawTransposed.error().message;
    ASSERT_TRUE(kHatSym.has_value()) << kHatSym.error().message;
    ASSERT_TRUE(rawSym.has_value()) << rawSym.error().message;

    const Eigen::MatrixXd kh = ToMatrix(*kHat);
    const Eigen::MatrixXd kht = ToMatrix(*kHatTransposed);
    const Eigen::MatrixXd kr = ToMatrix(*raw);
    const Eigen::MatrixXd krt = ToMatrix(*rawTransposed);
    const Eigen::MatrixXd khs = ToMatrix(*kHatSym);
    const Eigen::MatrixXd krs = ToMatrix(*rawSym);
    const Eigen::MatrixXd expected = 0.5 * (kr + krt.transpose());
    const Eigen::MatrixXd expectedSym = 0.5 * (krs + krs.transpose());
    std::cout << "[snk khat] transpose identity " << (kht - kh.transpose()).cwiseAbs().maxCoeff()
              << " formula " << (kh - expected).cwiseAbs().maxCoeff() << " raw difference "
              << (kh - kr).cwiseAbs().maxCoeff() << " symmetric formula "
              << (khs - expectedSym).cwiseAbs().maxCoeff() << "\n";
    EXPECT_LE((kht - kh.transpose()).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LE((kh - expected).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LE((khs - expectedSym).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_GT((kh - kr).cwiseAbs().maxCoeff(), 1e-4);
    EXPECT_EQ(stats.gridPoints, grid.points.size());
    EXPECT_GT(stats.potentialBlocks, 0u);
    EXPECT_EQ(stats.potentialBlocks % 2, 0u);
}

namespace {

struct SnkOracleFixture {
    SnkGrid grid;
    Eigen::MatrixXd density;
    Eigen::MatrixXd k;
};

std::optional<SnkOracleFixture> ReadSnkOracleFixture(const std::string& fileName) {
    const std::string path = std::string(QcxIntegralsDataDir) + "/" + fileName;
    std::ifstream stream(path, std::ios::binary);

    if (!stream)
    {
        return std::nullopt;
    }

    char magic[8] = {};
    stream.read(magic, 8);

    if (!stream || std::string(magic, 8) != "QCXSNK01")
    {
        return std::nullopt;
    }

    std::uint64_t nao = 0;
    std::uint64_t pointCount = 0;
    stream.read(reinterpret_cast<char*>(&nao), sizeof(nao));
    stream.read(reinterpret_cast<char*>(&pointCount), sizeof(pointCount));

    if (!stream)
    {
        return std::nullopt;
    }

    SnkOracleFixture fixture;
    fixture.grid.points.resize(static_cast<std::size_t>(pointCount));
    fixture.grid.weights.resize(static_cast<std::size_t>(pointCount));

    for (std::size_t p = 0; p < fixture.grid.points.size(); ++p)
    {
        stream.read(reinterpret_cast<char*>(fixture.grid.points[p].data()), 3 * sizeof(double));
    }

    stream.read(reinterpret_cast<char*>(fixture.grid.weights.data()),
                static_cast<std::streamsize>(fixture.grid.weights.size() * sizeof(double)));

    if (!stream)
    {
        return std::nullopt;
    }

    const auto n = static_cast<Eigen::Index>(nao);
    fixture.density.resize(n, n);
    fixture.k.resize(n, n);

    for (Eigen::Index i = 0; i < n; ++i)
    {
        for (Eigen::Index j = 0; j < n; ++j)
        {
            stream.read(reinterpret_cast<char*>(&fixture.density(i, j)), sizeof(double));
        }
    }

    for (Eigen::Index i = 0; i < n; ++i)
    {
        for (Eigen::Index j = 0; j < n; ++j)
        {
            stream.read(reinterpret_cast<char*>(&fixture.k(i, j)), sizeof(double));
        }
    }

    if (!stream)
    {
        return std::nullopt;
    }

    return fixture;
}

void CheckSnkOracleFixture(const std::string& fileName,
                           const qcx::molecule::Molecule& molecule,
                           const qcx::basisset::BasisSet& basis) {
    const auto fixtureOption = ReadSnkOracleFixture(fileName);
    ASSERT_TRUE(fixtureOption.has_value()) << fileName;
    const SnkOracleFixture& fixture = *fixtureOption;
    ASSERT_EQ(fixture.density.rows(), fixture.k.rows());
    auto density = ToTensor(fixture.density);
    ASSERT_TRUE(density.has_value()) << density.error().message;
    SnkOptions options;
    SnkExchangeStats stats;
    auto k = qcx::integrals::BuildSnkExchangeMatrix(
        molecule, basis, *density, fixture.grid, options, &stats);
    ASSERT_TRUE(k.has_value()) << k.error().message;
    const Eigen::MatrixXd value = ToMatrix(*k);
    ASSERT_EQ(value.rows(), fixture.k.rows());
    const double maxError = (value - fixture.k).cwiseAbs().maxCoeff();
    const double referenceScale = fixture.k.cwiseAbs().maxCoeff();
    std::cout << "[snk oracle] " << fileName << ": points=" << fixture.grid.points.size()
              << " max|K-K_pyscf|=" << maxError << " max|K_pyscf|=" << referenceScale
              << " fit_metric=" << stats.fitMetricMinEigenvalue.value_or(-1.0) << "\n";
    EXPECT_LE(maxError, 1e-11);
    ASSERT_TRUE(stats.fitMetricMinEigenvalue.has_value());
    EXPECT_GT(*stats.fitMetricMinEigenvalue, 0.0);
}

struct SnkAlkaneFixture {
    std::size_t nao = 0;
    std::size_t carbonCount = 0;
    double exactExchange = 0.0;
    Eigen::MatrixXd density;
};

SnkAlkaneFixture ReadSnkAlkaneFixture(const std::string& fileName) {
    const std::string path = std::string(QcxIntegralsDataDir) + "/" + fileName;
    std::ifstream stream(path, std::ios::binary);
    EXPECT_TRUE(stream.good()) << path;

    if (!stream)
    {
        return {};
    }

    char magic[8] = {};
    stream.read(magic, 8);
    EXPECT_EQ(std::string(magic, 8), "QCXSNKAL");

    std::uint64_t nao = 0;
    std::uint64_t carbonCount = 0;
    double exactExchange = 0.0;
    stream.read(reinterpret_cast<char*>(&nao), sizeof(nao));
    stream.read(reinterpret_cast<char*>(&carbonCount), sizeof(carbonCount));
    stream.read(reinterpret_cast<char*>(&exactExchange), sizeof(exactExchange));
    SnkAlkaneFixture fixture;
    fixture.nao = static_cast<std::size_t>(nao);
    fixture.carbonCount = static_cast<std::size_t>(carbonCount);
    fixture.exactExchange = exactExchange;
    fixture.density.resize(static_cast<Eigen::Index>(nao), static_cast<Eigen::Index>(nao));

    for (std::size_t i = 0; i < fixture.nao; ++i)
    {
        for (std::size_t j = 0; j < fixture.nao; ++j)
        {
            stream.read(reinterpret_cast<char*>(&fixture.density(static_cast<Eigen::Index>(i),
                                                                 static_cast<Eigen::Index>(j))),
                        sizeof(double));
        }
    }

    EXPECT_TRUE(stream.good()) << path;
    return fixture;
}

qcx::Result<qcx::basisset::BasisSet> MakeDef2SvpChBasis() {
    const std::array<int, 2> elements{6, 1};
    return qcx::basisset::ParseNwchemDirectoryFiltered(std::string(QcxBasisDataDir) + "/def2-svp",
                                                       elements);
}

} // namespace

TEST(SnkExchangeTest, PyscfSgxSymmetricFitOracleMatchesWithin1eMinus11) {
    auto waterMolecule = qcx::testing::MakeH2oCcpvdz();
    ASSERT_TRUE(waterMolecule.has_value()) << waterMolecule.error().message;
    auto waterBasis = qcx::testing::MakeH2oCcpvdzBasis();
    ASSERT_TRUE(waterBasis.has_value()) << waterBasis.error().message;

    for (int level = 0; level <= 3; ++level)
    {
        CheckSnkOracleFixture("snk_oracle_water_ccpvdz_l" + std::to_string(level) + ".bin",
                              *waterMolecule,
                              *waterBasis);
    }

    auto butane = qcx::testing::MakeAlkaneSto3g(4);
    ASSERT_TRUE(butane.has_value()) << butane.error().message;
    auto butaneBasis = qcx::testing::MakeAlkaneSto3gBasis();
    ASSERT_TRUE(butaneBasis.has_value()) << butaneBasis.error().message;
    CheckSnkOracleFixture("snk_oracle_butane_sto3g_l0.bin", *butane, *butaneBasis);
}

namespace {

Eigen::MatrixXd BuildPointwiseSnkReference(const qcx::molecule::Molecule& molecule,
                                           const qcx::basisset::BasisSet& basis,
                                           const Eigen::MatrixXd& density,
                                           const SnkGrid& grid) {
    auto pairList = qcx::integrals::BuildShellPairs(molecule, basis);
    EXPECT_TRUE(pairList.has_value());

    if (!pairList.has_value())
    {
        return {};
    }

    auto shells = qcx::integrals::internal::FlattenShells(molecule, basis, *pairList);
    EXPECT_TRUE(shells.has_value());

    if (!shells.has_value())
    {
        return {};
    }

    auto store = qcx::integrals::internal::BuildPairData(molecule, basis, *pairList);
    EXPECT_TRUE(store.has_value());

    if (!store.has_value())
    {
        return {};
    }

    auto evaluator = qcx::grid::AoEvaluator::Create(molecule, basis);
    EXPECT_TRUE(evaluator.has_value());

    if (!evaluator.has_value())
    {
        return {};
    }

    const std::size_t n = pairList->functionCount;
    const std::size_t pointCount = grid.points.size();
    Eigen::MatrixXd x(static_cast<Eigen::Index>(pointCount), static_cast<Eigen::Index>(n));
    std::vector<double> row(n);

    for (std::size_t p = 0; p < pointCount; ++p)
    {
        evaluator->Evaluate(grid.points[p], row);

        for (std::size_t m = 0; m < n; ++m)
        {
            x(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(m)) = row[m];
        }
    }

    const Eigen::MatrixXd f = x * density;
    Eigen::MatrixXd k =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    std::size_t maxPairFuncs = 0;

    for (const qcx::integrals::internal::MdPairData& pair : *store)
    {
        maxPairFuncs = std::max(maxPairFuncs, pair.nFuncs);
    }

    std::vector<double> block(maxPairFuncs, 0.0);
    std::vector<double> g(n, 0.0);

    for (std::size_t p = 0; p < pointCount; ++p)
    {
        std::fill(g.begin(), g.end(), 0.0);

        for (std::size_t pairIdx = 0; pairIdx < store->size(); ++pairIdx)
        {
            const qcx::integrals::ShellPairIndex& pairIndex = pairList->pairs[pairIdx];
            const qcx::integrals::internal::MdPairData& pair = (*store)[pairIdx];
            const std::size_t oI = pairList->shells[pairIndex.i].functionOffset;
            const std::size_t oJ = pairList->shells[pairIndex.j].functionOffset;
            qcx::integrals::internal::BuildNuclearPairPoint(
                pair, grid.points[p][0], grid.points[p][1], grid.points[p][2], block.data());

            if (pairIndex.i == pairIndex.j)
            {
                for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                {
                    double sum = 0.0;

                    for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                    {
                        sum += block[fa * pair.nFuncsB + fb] *
                               f(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(oJ + fb));
                    }

                    g[oI + fa] -= sum;
                }

                continue;
            }

            for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
            {
                double sum = 0.0;

                for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                {
                    sum += block[fa * pair.nFuncsB + fb] *
                           f(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(oJ + fb));
                }

                g[oI + fa] -= sum;
            }

            for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
            {
                double sum = 0.0;

                for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                {
                    sum += block[fa * pair.nFuncsB + fb] *
                           f(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(oI + fa));
                }

                g[oJ + fb] -= sum;
            }
        }

        Eigen::Map<const Eigen::VectorXd> gMap(g.data(), static_cast<Eigen::Index>(n));
        k.noalias() +=
            grid.weights[p] * (x.row(static_cast<Eigen::Index>(p)).transpose() * gMap.transpose());
    }

    return k;
}

} // namespace

TEST(SnkExchangeTest, SameCentreZeroOverlapPairsAreKeptOnMethane) {
    auto molecule = qcx::testing::MakeAlkaneSto3g(1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = MakeDef2SvpChBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const SnkAlkaneFixture fixture = ReadSnkAlkaneFixture("snk_alkane_c1_def2svp.bin");
    const Eigen::MatrixXd& density = fixture.density;
    auto densityTensor = ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value());

    const auto& coords = molecule->CoordinatesBohr();
    SnkGrid grid;
    grid.points = {{coords(0, 0), coords(0, 1), coords(0, 2)},
                   {0.5 * (coords(0, 0) + coords(4, 0)),
                    0.5 * (coords(0, 1) + coords(4, 1)),
                    0.5 * (coords(0, 2) + coords(4, 2))},
                   {coords(4, 0) + 0.1, coords(4, 1), coords(4, 2)},
                   {8.0, -6.0, 5.0}};
    grid.weights = {0.8, -0.3, 1.2, 0.5};
    ASSERT_EQ(static_cast<std::size_t>(density.rows()), 34u);

    SnkOptions options;
    options.overlapFit = SnkOverlapFit::kNone;
    SnkExchangeStats countStats;
    auto counted =
        qcx::integrals::CountSnkPotentialBlocks(*molecule, *basis, *densityTensor, grid, options);
    ASSERT_TRUE(counted.has_value()) << counted.error().message;
    const std::size_t shellCount = 18;
    const std::size_t pairCount = shellCount * (shellCount + 1) / 2;
    ASSERT_EQ(pairCount, 171u);
    EXPECT_EQ(counted->livePoints, grid.points.size());
    EXPECT_EQ(counted->potentialBlocks, grid.points.size() * pairCount);
    EXPECT_EQ(counted->densityContractions, grid.points.size() * shellCount * shellCount);
    EXPECT_EQ(counted->skippedPotentialBlocks, 0u);

    SnkExchangeStats buildStats;
    auto k = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid, options, &buildStats);
    ASSERT_TRUE(k.has_value()) << k.error().message;
    EXPECT_EQ(buildStats.potentialBlocks, counted->potentialBlocks);
    EXPECT_EQ(buildStats.densityContractions, counted->densityContractions);

    SnkOptions allPairs = options;
    allPairs.pairThreshold = 0.0;
    auto kAll =
        qcx::integrals::BuildSnkExchangeMatrix(*molecule, *basis, *densityTensor, grid, allPairs);
    ASSERT_TRUE(kAll.has_value()) << kAll.error().message;
    EXPECT_LE((ToMatrix(*k) - ToMatrix(*kAll)).cwiseAbs().maxCoeff(), 1e-13);
}

TEST(SnkExchangeTest, CounterMatchesBuilderCountsOnWaterAndButaneBatch) {
    auto water = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(water.has_value()) << water.error().message;
    auto waterBasis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(waterBasis.has_value()) << waterBasis.error().message;
    auto densityTensor = ToTensor(MakeLocalisedDensity(7));
    ASSERT_TRUE(densityTensor.has_value());
    const SnkGrid grid = MakeGrid(*water, 12, 50);

    for (const double kThreshold : {0.0, 1e-10})
    {
        SnkOptions options;
        options.aoThreshold = 1e-10;
        options.densityThreshold = 1e-8;
        options.kThreshold = kThreshold;
        SnkExchangeStats countStats;
        auto counted = qcx::integrals::CountSnkPotentialBlocks(
            *water, *waterBasis, *densityTensor, grid, options);
        ASSERT_TRUE(counted.has_value()) << counted.error().message;
        SnkExchangeStats buildStats;
        auto k = qcx::integrals::BuildSnkExchangeMatrix(
            *water, *waterBasis, *densityTensor, grid, options, &buildStats);
        ASSERT_TRUE(k.has_value()) << k.error().message;
        EXPECT_EQ(counted->gridPoints, buildStats.gridPoints);
        EXPECT_EQ(counted->keptPoints, buildStats.keptPoints);
        EXPECT_EQ(counted->livePoints, buildStats.livePoints);
        EXPECT_EQ(counted->pointBatches, buildStats.pointBatches);
        EXPECT_EQ(counted->potentialBlocks, buildStats.potentialBlocks);
        EXPECT_EQ(counted->skippedPotentialBlocks, buildStats.skippedPotentialBlocks);
        EXPECT_EQ(counted->densityContractions, buildStats.densityContractions);
        const std::size_t pairCount = 15;
        EXPECT_EQ(buildStats.potentialBlocks + buildStats.skippedPotentialBlocks,
                  buildStats.livePoints * pairCount);
        EXPECT_GE(buildStats.densityContractions, buildStats.potentialBlocks);
        EXPECT_LE(buildStats.densityContractions, 2 * buildStats.potentialBlocks);
    }
}

TEST(SnkExchangeTest, ButaneDefaultScreensMatchTheUnscreenedExchange) {
    auto molecule = qcx::testing::MakeAlkaneSto3g(4);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = MakeDef2SvpChBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const SnkAlkaneFixture fixture = ReadSnkAlkaneFixture("snk_alkane_c4_def2svp.bin");
    ASSERT_EQ(fixture.nao, 106u);
    auto densityTensor = ToTensor(fixture.density);
    ASSERT_TRUE(densityTensor.has_value());
    qcx::integrals::SnkGridBuildOptions gridOptions;
    gridOptions.level = 2;
    gridOptions.trimWeight = 1e-15;
    auto grid = qcx::integrals::BuildSnkGrid(*molecule, gridOptions);
    ASSERT_TRUE(grid.has_value()) << grid.error().message;

    SnkOptions full;
    SnkExchangeStats fullStats;
    const auto startFull = std::chrono::steady_clock::now();
    auto kFull = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid->grid, full, &fullStats);
    const auto stopFull = std::chrono::steady_clock::now();
    ASSERT_TRUE(kFull.has_value()) << kFull.error().message;

    SnkOptions screened;
    screened.aoThreshold = 1e-10;
    screened.densityThreshold = 1e-8;
    screened.kThreshold = 1e-10;
    SnkExchangeStats screenedStats;
    const auto startScreen = std::chrono::steady_clock::now();
    auto kScreened = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid->grid, screened, &screenedStats);
    const auto stopScreen = std::chrono::steady_clock::now();
    ASSERT_TRUE(kScreened.has_value()) << kScreened.error().message;
    const Eigen::MatrixXd difference = ToMatrix(*kFull) - ToMatrix(*kScreened);
    const double maxDifference = difference.cwiseAbs().maxCoeff();
    const double energyFull = -0.25 * fixture.density.cwiseProduct(ToMatrix(*kFull)).sum();
    const double energyScreened = -0.25 * fixture.density.cwiseProduct(ToMatrix(*kScreened)).sum();
    std::cout
        << "[snk butane screens] blocks " << fullStats.potentialBlocks << " -> "
        << screenedStats.potentialBlocks << " full ms "
        << std::chrono::duration_cast<std::chrono::milliseconds>(stopFull - startFull).count()
        << " screened ms "
        << std::chrono::duration_cast<std::chrono::milliseconds>(stopScreen - startScreen).count()
        << " max|dK| " << maxDifference << " dE " << (energyScreened - energyFull) << "\n";
    EXPECT_LE(maxDifference, 1e-7);
    EXPECT_LE(std::abs(energyScreened - energyFull) / static_cast<double>(molecule->AtomCount()),
              1e-8);
    EXPECT_GT(screenedStats.skippedPotentialBlocks, 0u);
    EXPECT_LT(screenedStats.potentialBlocks, fullStats.potentialBlocks);
}

TEST(SnkExchangeTest, ThreadsAndBatchSizesGiveTheSameExchangeMatrix) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto densityTensor = ToTensor(MakeLocalisedDensity(7));
    ASSERT_TRUE(densityTensor.has_value());
    const SnkGrid grid = MakeGrid(*molecule, 10, 26);
    SnkOptions options;
    options.overlapFit = SnkOverlapFit::kNone;

    qcx::backend::SetOmpThreadCeiling(1);
    auto kOne =
        qcx::integrals::BuildSnkExchangeMatrix(*molecule, *basis, *densityTensor, grid, options);
    qcx::backend::SetOmpThreadCeiling(4);
    auto kFour =
        qcx::integrals::BuildSnkExchangeMatrix(*molecule, *basis, *densityTensor, grid, options);
    qcx::backend::SetOmpThreadCeiling(0);
    ASSERT_TRUE(kOne.has_value()) << kOne.error().message;
    ASSERT_TRUE(kFour.has_value()) << kFour.error().message;
    EXPECT_DOUBLE_EQ((ToMatrix(*kOne) - ToMatrix(*kFour)).cwiseAbs().maxCoeff(), 0.0);

    SnkOptions batch64 = options;
    batch64.pointBatch = 64;
    auto kBatch =
        qcx::integrals::BuildSnkExchangeMatrix(*molecule, *basis, *densityTensor, grid, batch64);
    ASSERT_TRUE(kBatch.has_value()) << kBatch.error().message;
    const double scale = std::max(1.0, ToMatrix(*kOne).cwiseAbs().maxCoeff());
    EXPECT_LE((ToMatrix(*kOne) - ToMatrix(*kBatch)).cwiseAbs().maxCoeff(), 1e-13 * scale);
}

TEST(SnkExchangeTest, KernelMatchesPointwiseReferenceByPairClass) {
    auto molecule = qcx::testing::MakeAlkaneSto3g(1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = MakeDef2SvpChBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const SnkAlkaneFixture fixture = ReadSnkAlkaneFixture("snk_alkane_c1_def2svp.bin");
    auto densityTensor = ToTensor(fixture.density);
    ASSERT_TRUE(densityTensor.has_value());
    const auto& coords = molecule->CoordinatesBohr();
    SnkGrid grid;
    grid.points = {{coords(0, 0), coords(0, 1), coords(0, 2)},
                   {coords(4, 0), coords(4, 1), coords(4, 2)},
                   {coords(4, 0) + 0.27, coords(4, 1) - 0.31, coords(4, 2) + 0.19},
                   {9.0, 7.0, -8.0}};
    grid.weights = {0.6, -0.4, 1.1, 0.3};

    SnkOptions options;
    options.overlapFit = SnkOverlapFit::kNone;
    auto k =
        qcx::integrals::BuildSnkExchangeMatrix(*molecule, *basis, *densityTensor, grid, options);
    ASSERT_TRUE(k.has_value()) << k.error().message;
    const Eigen::MatrixXd reference =
        BuildPointwiseSnkReference(*molecule, *basis, fixture.density, grid);
    const double maxError = (ToMatrix(*k) - reference).cwiseAbs().maxCoeff();
    std::cout << "[snk kernel reference] max|K_batch - K_pointwise|=" << maxError << "\n";
    EXPECT_LE(maxError, 1e-12);
}

TEST(SnkExchangeTest, KernelDerivativesMatchPointwiseDerivativeBlocks) {
    auto molecule = qcx::testing::MakeH2oCcpvdz();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto pairList = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairList.has_value()) << pairList.error().message;
    auto store = qcx::integrals::internal::BuildPairData(*molecule, *basis, *pairList);
    ASSERT_TRUE(store.has_value()) << store.error().message;

    const std::array<std::array<double, 3>, 3> points = {
        {{0.25, -0.35, 0.45}, {-1.1, 0.7, -0.2}, {4.2, -3.1, 2.4}}};
    const std::size_t np = points.size();
    const std::size_t nAtoms = molecule->AtomCount();
    std::vector<double> charges(nAtoms + 1, 0.0);
    charges[nAtoms] = 1.0;
    std::vector<Eigen::Vector3d> centers(nAtoms + 1, Eigen::Vector3d::Zero());

    for (std::size_t atom = 0; atom < nAtoms; ++atom)
    {
        centers[atom] = Eigen::Vector3d(molecule->CoordinatesBohr()(atom, 0),
                                        molecule->CoordinatesBohr()(atom, 1),
                                        molecule->CoordinatesBohr()(atom, 2));
    }

    std::set<std::pair<int, int>> classes;
    qcx::integrals::internal::MdDerivativeScratch scratch;
    double maxValueError = 0.0;
    double maxValueReference = 0.0;
    double maxBraError = 0.0;
    double maxBraReference = 0.0;
    double maxKetError = 0.0;
    double maxKetReference = 0.0;
    double maxPointError = 0.0;
    double maxPointReference = 0.0;
    double maxPointFdError = 0.0;
    double maxPointFdReference = 0.0;
    auto update = [](double& error, double& reference, double value, double expected) {
        error = std::max(error, std::abs(value - expected));
        reference = std::max(reference, std::abs(expected));
    };

    for (std::size_t pairIdx = 0; pairIdx < pairList->pairs.size(); ++pairIdx)
    {
        const qcx::integrals::ShellPairIndex& pairIndex = pairList->pairs[pairIdx];
        const int la = pairList->shells[pairIndex.i].angularMomentum;
        const int lb = pairList->shells[pairIndex.j].angularMomentum;
        const std::pair<int, int> key = la <= lb ? std::pair{la, lb} : std::pair{lb, la};

        if (!classes.insert(key).second)
        {
            continue;
        }

        std::vector<std::array<double, 3>> probePoints(points.begin(), points.end());
        auto probe = qcx::integrals::internal::ProbeSnkKernelDerivatives(
            *molecule, *basis, pairIndex.i, pairIndex.j, probePoints);
        ASSERT_TRUE(probe.has_value())
            << "pair class (" << la << "," << lb << "): " << probe.error().message;

        const qcx::integrals::internal::MdPairData& pair = (*store)[pairIdx];
        ASSERT_EQ(probe->nFuncsA, pair.nFuncsA);
        ASSERT_EQ(probe->nFuncsB, pair.nFuncsB);
        const std::size_t functionCount = pair.nFuncsA * pair.nFuncsB;
        const std::size_t braAtom = pairList->shells[pairIndex.i].atomIndex;
        const std::size_t ketAtom = pairList->shells[pairIndex.j].atomIndex;
        std::vector<double> block(pair.nFuncs, 0.0);
        std::vector<double> blockPlus(pair.nFuncs, 0.0);
        std::vector<double> blockMinus(pair.nFuncs, 0.0);

        for (std::size_t g = 0; g < np; ++g)
        {
            qcx::integrals::internal::BuildNuclearPairPoint(
                pair, points[g][0], points[g][1], points[g][2], block.data());

            for (std::size_t f = 0; f < functionCount; ++f)
            {
                update(maxValueError, maxValueReference, probe->value[f * np + g], -block[f]);
            }

            std::vector<std::size_t> coordinates;

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                coordinates.push_back(3 * braAtom + axis);
            }

            if (ketAtom != braAtom)
            {
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    coordinates.push_back(3 * ketAtom + axis);
                }
            }

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                coordinates.push_back(3 * nAtoms + axis);
            }

            centers[nAtoms] = Eigen::Vector3d(points[g][0], points[g][1], points[g][2]);
            std::vector<double> derivativeBlocks(coordinates.size() * pair.nFuncs, 0.0);
            auto derivative = qcx::integrals::internal::BuildNuclearPairDerivative(pair,
                                                                                   braAtom,
                                                                                   ketAtom,
                                                                                   charges,
                                                                                   centers,
                                                                                   1,
                                                                                   coordinates,
                                                                                   derivativeBlocks,
                                                                                   scratch);
            ASSERT_TRUE(derivative.has_value()) << derivative.error().message;

            for (std::size_t t = 0; t < coordinates.size(); ++t)
            {
                const std::size_t atom = coordinates[t] / 3;
                const std::size_t axis = coordinates[t] % 3;
                const double* derivativeBlock = derivativeBlocks.data() + t * pair.nFuncs;

                for (std::size_t f = 0; f < functionCount; ++f)
                {
                    const double expected = -derivativeBlock[f];
                    const std::size_t row = (axis * functionCount + f) * np + g;

                    if (atom == nAtoms)
                    {
                        update(maxPointError,
                               maxPointReference,
                               probe->pointDerivative[row],
                               expected);
                    } else if (atom == braAtom && atom == ketAtom)
                    {
                        update(maxBraError,
                               maxBraReference,
                               probe->braDerivative[row] + probe->ketDerivative[row],
                               expected);
                    } else if (atom == braAtom)
                    {
                        update(maxBraError, maxBraReference, probe->braDerivative[row], expected);
                    } else if (atom == ketAtom)
                    { update(maxKetError, maxKetReference, probe->ketDerivative[row], expected); }
                }
            }

            constexpr double kPointStep = 1e-5;

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                std::array<double, 3> plus = points[g];
                std::array<double, 3> minus = points[g];
                plus[axis] += kPointStep;
                minus[axis] -= kPointStep;
                qcx::integrals::internal::BuildNuclearPairPoint(
                    pair, plus[0], plus[1], plus[2], blockPlus.data());
                qcx::integrals::internal::BuildNuclearPairPoint(
                    pair, minus[0], minus[1], minus[2], blockMinus.data());

                for (std::size_t f = 0; f < functionCount; ++f)
                {
                    const double fd = (-blockPlus[f] + blockMinus[f]) / (2.0 * kPointStep);
                    const std::size_t row = (axis * functionCount + f) * np + g;
                    update(maxPointFdError, maxPointFdReference, probe->pointDerivative[row], fd);
                }
            }
        }
    }

    std::cout << "[snk kernel derivatives] classes " << classes.size() << " value error "
              << maxValueError << "/" << maxValueReference << " bra " << maxBraError << "/"
              << maxBraReference << " ket " << maxKetError << "/" << maxKetReference << " point "
              << maxPointError << "/" << maxPointReference << " point FD " << maxPointFdError << "/"
              << maxPointFdReference << "\n";
    EXPECT_LE(maxValueError, 1e-11 * std::max(1.0, maxValueReference));
    EXPECT_LE(maxBraError, 1e-10 * std::max(1.0, maxBraReference));
    EXPECT_LE(maxKetError, 1e-10 * std::max(1.0, maxKetReference));
    EXPECT_LE(maxPointError, 1e-10 * std::max(1.0, maxPointReference));
    EXPECT_LE(maxPointFdError, 1e-7 * std::max(1.0, maxPointFdReference));
}

TEST(SnkExchangeTest, CoreGradientAdjointsMatchPointwiseDerivatives) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const Eigen::MatrixXd density = MakeLocalisedDensity(7);
    SnkGrid grid;
    grid.points = {{0.1, -0.2, 0.3}, {1.2, 0.8, -0.4}, {-0.9, 0.6, 0.2}, {2.3, -1.1, 0.8}};
    grid.weights = {0.7, -0.4, 1.2, 0.5};
    SnkOptions options = ScreenOffOptions();
    options.overlapFit = qcx::integrals::SnkOverlapFit::kNone;

    auto probe = qcx::integrals::internal::ProbeSnkCoreGradientAdjoints(
        *molecule, *basis, grid, options, density);
    ASSERT_TRUE(probe.has_value()) << probe.error().message;
    auto densityTensor = ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;
    auto k =
        qcx::integrals::BuildSnkExchangeMatrix(*molecule, *basis, *densityTensor, grid, options);
    ASSERT_TRUE(k.has_value()) << k.error().message;
    EXPECT_LE((probe->rawT - ToMatrix(*k)).cwiseAbs().maxCoeff(), 1e-12);

    auto pairList = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairList.has_value()) << pairList.error().message;
    auto store = qcx::integrals::internal::BuildPairData(*molecule, *basis, *pairList);
    ASSERT_TRUE(store.has_value()) << store.error().message;
    auto evaluator = qcx::grid::AoEvaluator::Create(*molecule, *basis);
    ASSERT_TRUE(evaluator.has_value()) << evaluator.error().message;

    const std::size_t n = pairList->functionCount;
    const std::size_t np = grid.points.size();
    const std::size_t nAtoms = molecule->AtomCount();
    Eigen::MatrixXd x(static_cast<Eigen::Index>(np), static_cast<Eigen::Index>(n));
    std::vector<double> row(n, 0.0);

    for (std::size_t p = 0; p < np; ++p)
    {
        evaluator->Evaluate(grid.points[p], row);

        for (std::size_t m = 0; m < n; ++m)
        {
            x(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(m)) = row[m];
        }
    }

    const Eigen::MatrixXd f = x * density;
    std::vector<double> charges(nAtoms + 1, 0.0);
    charges[nAtoms] = 1.0;
    std::vector<Eigen::Vector3d> centers(nAtoms + 1, Eigen::Vector3d::Zero());

    for (std::size_t atom = 0; atom < nAtoms; ++atom)
    {
        centers[atom] = Eigen::Vector3d(molecule->CoordinatesBohr()(atom, 0),
                                        molecule->CoordinatesBohr()(atom, 1),
                                        molecule->CoordinatesBohr()(atom, 2));
    }

    std::size_t maxPairFuncs = 0;

    for (const qcx::integrals::internal::MdPairData& pair : *store)
    {
        maxPairFuncs = std::max(maxPairFuncs, pair.nFuncs);
    }

    std::vector<double> block(maxPairFuncs, 0.0);
    std::vector<double> g(n, 0.0);
    Eigen::VectorXd atomReference = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * nAtoms));
    std::vector<double> pointReference(np * 3, 0.0);
    std::vector<double> weightReference(np, 0.0);
    qcx::integrals::internal::MdDerivativeScratch scratch;

    for (std::size_t p = 0; p < np; ++p)
    {
        std::fill(g.begin(), g.end(), 0.0);
        centers[nAtoms] = Eigen::Vector3d(grid.points[p][0], grid.points[p][1], grid.points[p][2]);

        for (std::size_t pairIdx = 0; pairIdx < pairList->pairs.size(); ++pairIdx)
        {
            const qcx::integrals::ShellPairIndex& pairIndex = pairList->pairs[pairIdx];
            const qcx::integrals::internal::MdPairData& pair = (*store)[pairIdx];
            const std::size_t oI = pairList->shells[pairIndex.i].functionOffset;
            const std::size_t oJ = pairList->shells[pairIndex.j].functionOffset;
            const bool diagonal = pairIndex.i == pairIndex.j;
            qcx::integrals::internal::BuildNuclearPairPoint(
                pair, grid.points[p][0], grid.points[p][1], grid.points[p][2], block.data());

            if (diagonal)
            {
                for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                {
                    double sum = 0.0;

                    for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                    {
                        sum += block[fa * pair.nFuncsB + fb] *
                               f(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(oJ + fb));
                    }

                    g[oI + fa] -= sum;
                }
            } else
            {
                for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                {
                    double sum = 0.0;

                    for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                    {
                        sum += block[fa * pair.nFuncsB + fb] *
                               f(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(oJ + fb));
                    }

                    g[oI + fa] -= sum;
                }

                for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                {
                    double sum = 0.0;

                    for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                    {
                        sum += block[fa * pair.nFuncsB + fb] *
                               f(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(oI + fa));
                    }

                    g[oJ + fb] -= sum;
                }
            }

            const std::size_t braAtom = pairList->shells[pairIndex.i].atomIndex;
            const std::size_t ketAtom = pairList->shells[pairIndex.j].atomIndex;
            std::vector<std::size_t> coordinates;

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                coordinates.push_back(3 * braAtom + axis);
            }

            if (ketAtom != braAtom)
            {
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    coordinates.push_back(3 * ketAtom + axis);
                }
            }

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                coordinates.push_back(3 * nAtoms + axis);
            }

            std::vector<double> derivativeBlocks(coordinates.size() * pair.nFuncs, 0.0);
            auto derivative = qcx::integrals::internal::BuildNuclearPairDerivative(pair,
                                                                                   braAtom,
                                                                                   ketAtom,
                                                                                   charges,
                                                                                   centers,
                                                                                   1,
                                                                                   coordinates,
                                                                                   derivativeBlocks,
                                                                                   scratch);
            ASSERT_TRUE(derivative.has_value()) << derivative.error().message;

            for (std::size_t t = 0; t < coordinates.size(); ++t)
            {
                const std::size_t atom = coordinates[t] / 3;
                const std::size_t axis = coordinates[t] % 3;
                const double* derivativeBlock = derivativeBlocks.data() + t * pair.nFuncs;
                double contraction = 0.0;

                for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                {
                    for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                    {
                        contraction +=
                            f(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(oI + fa)) *
                            f(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(oJ + fb)) *
                            derivativeBlock[fa * pair.nFuncsB + fb];
                    }
                }

                if (!diagonal)
                {
                    contraction *= 2.0;
                }

                if (atom < nAtoms)
                {
                    atomReference(static_cast<Eigen::Index>(3 * atom + axis)) +=
                        0.25 * grid.weights[p] * contraction;
                } else if (atom == nAtoms)
                { pointReference[p * 3 + axis] += 0.25 * grid.weights[p] * contraction; }
            }
        }

        double dot = 0.0;

        for (std::size_t m = 0; m < n; ++m)
        {
            dot += f(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(m)) * g[m];
        }

        weightReference[p] = -0.25 * dot;
    }

    const double atomError = (probe->atomPotentialGradient - atomReference).cwiseAbs().maxCoeff();
    double pointError = 0.0;
    double weightError = 0.0;

    for (std::size_t p = 0; p < np; ++p)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            pointError = std::max(pointError,
                                  std::abs(probe->pointPotentialGradient[p * 3 + axis] -
                                           pointReference[p * 3 + axis]));
        }

        weightError = std::max(weightError, std::abs(probe->weightAdjoint[p] - weightReference[p]));
    }

    std::cout << "[snk core adjoints] atom error " << atomError << " point error " << pointError
              << " weight error " << weightError << "\n";
    EXPECT_LE(atomError, 1e-11);
    EXPECT_LE(pointError, 1e-11);
    EXPECT_LE(weightError, 1e-11);
}

namespace {

qcx::Result<qcx::molecule::Molecule> MakeGeometryMolecule(
    std::vector<qcx::molecule::Atom> atoms,
    const std::vector<std::array<double, 3>>& coordinatesBohr) {
    auto coordinates = CpuTensor2::Create({atoms.size(), 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    for (std::size_t atom = 0; atom < atoms.size(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            (*coordinates)(atom, axis) = coordinatesBohr[atom][axis];
        }
    }

    coordinates->MarkHostDirty();
    return qcx::molecule::Molecule::Create(std::move(atoms), std::move(*coordinates), 0, 1);
}

Eigen::Matrix3d GenericRotation() {
    return (Eigen::AngleAxisd(0.41, Eigen::Vector3d::UnitX()) *
            Eigen::AngleAxisd(0.73, Eigen::Vector3d::UnitY()) *
            Eigen::AngleAxisd(0.19, Eigen::Vector3d::UnitZ()))
        .toRotationMatrix();
}

qcx::Result<qcx::molecule::Molecule> RotateMolecule(const qcx::molecule::Molecule& molecule) {
    auto coordinates = CpuTensor2::Create({molecule.AtomCount(), 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    const Eigen::Matrix3d rotation = GenericRotation();
    const auto& source = molecule.CoordinatesBohr();

    for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
    {
        const Eigen::Vector3d point(source(atom, 0), source(atom, 1), source(atom, 2));
        const Eigen::Vector3d rotated = rotation * point;

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            (*coordinates)(atom, axis) = rotated(static_cast<Eigen::Index>(axis));
        }
    }

    coordinates->MarkHostDirty();
    return qcx::molecule::Molecule::Create(
        molecule.Atoms(), std::move(*coordinates), molecule.Charge(), molecule.Multiplicity());
}

qcx::Result<qcx::molecule::Molecule> MakeNh3Sto3g() {
    const double pi = std::acos(-1.0);
    const double bond = 1.012 * qcx::molecule::kAngstromToBohr;
    const double angle = 107.0 * pi / 180.0;
    const double cosPolar = std::sqrt((std::cos(angle) + 0.5) / 1.5);
    const double sinPolar = std::sqrt(1.0 - cosPolar * cosPolar);
    const double rho = bond * sinPolar;
    const double z = bond * cosPolar;
    std::vector<qcx::molecule::Atom> atoms{
        {"N", 7, 0.0}, {"H", 1, 0.0}, {"H", 1, 0.0}, {"H", 1, 0.0}};
    std::vector<std::array<double, 3>> coordinates;
    coordinates.reserve(4);
    coordinates.push_back({0.0, 0.0, 0.0});

    for (int hydrogen = 0; hydrogen < 3; ++hydrogen)
    {
        const double phi = 0.35 + 2.0 * pi * static_cast<double>(hydrogen) / 3.0;
        coordinates.push_back({rho * std::cos(phi), rho * std::sin(phi), -z});
    }

    return MakeGeometryMolecule(std::move(atoms), coordinates);
}

qcx::Result<qcx::molecule::Molecule> MakeFormaldehydeSto3g() {
    const double pi = std::acos(-1.0);
    const double co = 1.21 * qcx::molecule::kAngstromToBohr;
    const double ch = 1.11 * qcx::molecule::kAngstromToBohr;
    const double halfAngle = 59.0 * pi / 180.0;
    const double x = ch * std::sin(halfAngle);
    const double z = -ch * std::cos(halfAngle);
    std::vector<qcx::molecule::Atom> atoms{
        {"C", 6, 0.0}, {"O", 8, 0.0}, {"H", 1, 0.0}, {"H", 1, 0.0}};
    const std::vector<std::array<double, 3>> coordinates{
        {0.0, 0.0, 0.0}, {0.0, 0.0, co}, {x, 0.0, z}, {-x, 0.0, z}};
    auto planar = MakeGeometryMolecule(std::move(atoms), coordinates);

    if (!planar.has_value())
    {
        return std::unexpected(planar.error());
    }

    return RotateMolecule(*planar);
}

qcx::Result<qcx::molecule::Molecule> MakeRotatedButaneSto3g() {
    auto butane = qcx::testing::MakeAlkaneSto3g(4);

    if (!butane.has_value())
    {
        return std::unexpected(butane.error());
    }

    return RotateMolecule(*butane);
}

template <std::size_t N>
qcx::Result<qcx::basisset::BasisSet> MakeSto3gBasis(const std::array<int, N>& atomicNumbers) {
    return qcx::basisset::ParseNwchemDirectoryFiltered(std::string(QcxBasisDataDir) + "/sto-3g",
                                                       atomicNumbers);
}

void ExpectCanonicalOrderStable(const qcx::molecule::Molecule& molecule, double step) {
    const auto& coordinates = molecule.CoordinatesBohr();

    for (std::size_t a = 0; a < molecule.AtomCount(); ++a)
    {
        for (std::size_t b = a + 1; b < molecule.AtomCount(); ++b)
        {
            if (molecule.Atoms()[a].atomicNumber == molecule.Atoms()[b].atomicNumber)
            {
                EXPECT_GT(std::abs(coordinates(a, 0) - coordinates(b, 0)), 2.0 * step)
                    << "same-element atoms " << a << " and " << b << " share x";
            }
        }
    }
}

std::size_t FirstHeavyAtom(const qcx::molecule::Molecule& molecule) {
    for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
    {
        if (molecule.Atoms()[atom].atomicNumber > 1)
        {
            return atom;
        }
    }

    return 0;
}

std::vector<std::size_t> AllComponents(const qcx::molecule::Molecule& molecule) {
    std::vector<std::size_t> components;
    components.reserve(3 * molecule.AtomCount());

    for (std::size_t entry = 0; entry < 3 * molecule.AtomCount(); ++entry)
    {
        components.push_back(entry);
    }

    return components;
}

std::vector<std::size_t> HeavyAtomComponents(const qcx::molecule::Molecule& molecule) {
    const std::size_t atom = FirstHeavyAtom(molecule);
    return {3 * atom, 3 * atom + 1, 3 * atom + 2};
}

double FixedGridComponentFiniteDifference(const qcx::molecule::Molecule& molecule,
                                          const qcx::basisset::BasisSet& basis,
                                          const Eigen::MatrixXd& density,
                                          const CpuTensor2& densityTensor,
                                          const SnkGrid& grid,
                                          const SnkOptions& options,
                                          std::size_t component,
                                          double step) {
    const std::size_t atom = component / 3;
    const std::size_t axis = component % 3;
    double energies[2] = {};

    for (std::size_t side = 0; side < 2; ++side)
    {
        auto displaced = DisplacedMolecule(molecule, atom, axis, side == 0 ? step : -step);
        EXPECT_TRUE(displaced.has_value()) << displaced.error().message;

        if (!displaced.has_value())
        {
            return std::numeric_limits<double>::infinity();
        }

        auto k =
            qcx::integrals::BuildSnkExchangeMatrix(*displaced, basis, densityTensor, grid, options);
        EXPECT_TRUE(k.has_value()) << k.error().message;

        if (!k.has_value())
        {
            return std::numeric_limits<double>::infinity();
        }

        energies[side] = ExchangeEnergy(density, ToMatrix(*k));
    }

    return (energies[0] - energies[1]) / (2.0 * step);
}

double FixedGridFiniteDifferenceError(const qcx::molecule::Molecule& molecule,
                                      const qcx::basisset::BasisSet& basis,
                                      const Eigen::MatrixXd& density,
                                      const CpuTensor2& densityTensor,
                                      const SnkGrid& grid,
                                      const SnkOptions& options,
                                      const Eigen::VectorXd& analytic,
                                      double step,
                                      const std::vector<std::size_t>& components) {
    double worst = 0.0;

    for (const std::size_t component : components)
    {
        const double difference = FixedGridComponentFiniteDifference(
            molecule, basis, density, densityTensor, grid, options, component, step);
        worst =
            std::max(worst, std::abs(analytic(static_cast<Eigen::Index>(component)) - difference));
    }

    return worst;
}

double MovingGridComponentFiniteDifference(const qcx::molecule::Molecule& molecule,
                                           const qcx::basisset::BasisSet& basis,
                                           const Eigen::MatrixXd& density,
                                           const CpuTensor2& densityTensor,
                                           std::uint16_t level,
                                           const SnkOptions& options,
                                           std::size_t component,
                                           double step) {
    const std::size_t atom = component / 3;
    const std::size_t axis = component % 3;
    double energies[2] = {};

    for (std::size_t side = 0; side < 2; ++side)
    {
        auto displaced = DisplacedMolecule(molecule, atom, axis, side == 0 ? step : -step);
        EXPECT_TRUE(displaced.has_value()) << displaced.error().message;

        if (!displaced.has_value())
        {
            return std::numeric_limits<double>::infinity();
        }

        qcx::integrals::SnkGridBuildOptions gridOptions;
        gridOptions.level = level;
        auto grid = qcx::integrals::BuildSnkGrid(*displaced, gridOptions);
        EXPECT_TRUE(grid.has_value()) << grid.error().message;

        if (!grid.has_value())
        {
            return std::numeric_limits<double>::infinity();
        }

        auto k = qcx::integrals::BuildSnkExchangeMatrix(
            *displaced, basis, densityTensor, grid->grid, options);
        EXPECT_TRUE(k.has_value()) << k.error().message;

        if (!k.has_value())
        {
            return std::numeric_limits<double>::infinity();
        }

        energies[side] = ExchangeEnergy(density, ToMatrix(*k));
    }

    return (energies[0] - energies[1]) / (2.0 * step);
}

double MovingGridFiniteDifferenceError(const qcx::molecule::Molecule& molecule,
                                       const qcx::basisset::BasisSet& basis,
                                       const Eigen::MatrixXd& density,
                                       const CpuTensor2& densityTensor,
                                       std::uint16_t level,
                                       const SnkOptions& options,
                                       const Eigen::VectorXd& analytic,
                                       double step,
                                       const std::vector<std::size_t>& components) {
    double worst = 0.0;

    for (const std::size_t component : components)
    {
        const double difference = MovingGridComponentFiniteDifference(
            molecule, basis, density, densityTensor, level, options, component, step);
        worst =
            std::max(worst, std::abs(analytic(static_cast<Eigen::Index>(component)) - difference));
    }

    return worst;
}

} // namespace

TEST(SnkExchangeTest, SmallMoleculeFixedGridGradientsMatchFiniteDifferenceSteps) {
    auto water = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(water.has_value()) << water.error().message;
    auto waterBasis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(waterBasis.has_value()) << waterBasis.error().message;
    auto nh3 = MakeNh3Sto3g();
    ASSERT_TRUE(nh3.has_value()) << nh3.error().message;
    const std::array<int, 2> nhElements{1, 7};
    auto nh3Basis = MakeSto3gBasis(nhElements);
    ASSERT_TRUE(nh3Basis.has_value()) << nh3Basis.error().message;
    auto formaldehyde = MakeFormaldehydeSto3g();
    ASSERT_TRUE(formaldehyde.has_value()) << formaldehyde.error().message;
    const std::array<int, 3> h2coElements{1, 6, 8};
    auto h2coBasis = MakeSto3gBasis(h2coElements);
    ASSERT_TRUE(h2coBasis.has_value()) << h2coBasis.error().message;
    auto butane = MakeRotatedButaneSto3g();
    ASSERT_TRUE(butane.has_value()) << butane.error().message;
    const std::array<int, 2> chElements{1, 6};
    auto butaneBasis = MakeSto3gBasis(chElements);
    ASSERT_TRUE(butaneBasis.has_value()) << butaneBasis.error().message;

    auto runCase = [&](const char* label,
                       const qcx::molecule::Molecule& molecule,
                       const qcx::basisset::BasisSet& basis,
                       std::size_t radial,
                       std::size_t angular,
                       const std::vector<double>& steps,
                       bool allStepsFull,
                       bool firstStepFull) {
        const double maxStep = *std::max_element(steps.begin(), steps.end());
        ExpectCanonicalOrderStable(molecule, maxStep);
        const SnkGrid grid = MakeGrid(molecule, radial, angular);
        auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basis);
        ASSERT_TRUE(overlap.has_value()) << label << ": " << overlap.error().message;
        const Eigen::MatrixXd density = MakeLocalisedDensity(overlap->Shape()[0]);
        auto densityTensor = ToTensor(density);
        ASSERT_TRUE(densityTensor.has_value()) << label;
        const SnkOptions options = ScreenOffOptions();
        auto gradient = qcx::integrals::ComputeSnkExchangeGradient(
            molecule, basis, *densityTensor, grid, options);
        ASSERT_TRUE(gradient.has_value()) << label << ": " << gradient.error().message;
        auto k =
            qcx::integrals::BuildSnkExchangeMatrix(molecule, basis, *densityTensor, grid, options);
        ASSERT_TRUE(k.has_value()) << label << ": " << k.error().message;
        EXPECT_NEAR(gradient->exchangeEnergy, ExchangeEnergy(density, ToMatrix(*k)), 1e-12)
            << label;
        const std::vector<std::size_t> all = AllComponents(molecule);
        const std::vector<std::size_t> heavy = HeavyAtomComponents(molecule);

        for (std::size_t index = 0; index < steps.size(); ++index)
        {
            const std::vector<std::size_t>& components =
                (allStepsFull || (firstStepFull && index == 0)) ? all : heavy;
            const double worst = FixedGridFiniteDifferenceError(molecule,
                                                                basis,
                                                                density,
                                                                *densityTensor,
                                                                grid,
                                                                options,
                                                                gradient->gradient,
                                                                steps[index],
                                                                components);
            std::cout << "[snk validation fixed] " << label << " step " << steps[index]
                      << " components " << components.size() << " worst " << worst << "\n";
            EXPECT_LE(worst, 1e-8) << label << " step " << steps[index];
        }
    };

    runCase("H2O/STO-3G", *water, *waterBasis, 10, 26, {2e-4, 1e-4, 5e-5}, true, true);
    runCase("NH3/STO-3G", *nh3, *nh3Basis, 10, 26, {1e-4, 2e-4, 5e-5}, false, true);
    runCase("H2CO/STO-3G", *formaldehyde, *h2coBasis, 12, 50, {1e-4, 2e-4, 5e-5}, false, true);
    runCase("butane/STO-3G", *butane, *butaneBasis, 10, 26, {2e-4, 1e-4, 5e-5}, false, false);
}

TEST(SnkExchangeTest, SmallMoleculeMovingGridGradientsMatchFiniteDifferenceSteps) {
    auto water = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(water.has_value()) << water.error().message;
    auto waterBasis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(waterBasis.has_value()) << waterBasis.error().message;
    auto nh3 = MakeNh3Sto3g();
    ASSERT_TRUE(nh3.has_value()) << nh3.error().message;
    const std::array<int, 2> nhElements{1, 7};
    auto nh3Basis = MakeSto3gBasis(nhElements);
    ASSERT_TRUE(nh3Basis.has_value()) << nh3Basis.error().message;
    auto formaldehyde = MakeFormaldehydeSto3g();
    ASSERT_TRUE(formaldehyde.has_value()) << formaldehyde.error().message;
    const std::array<int, 3> h2coElements{1, 6, 8};
    auto h2coBasis = MakeSto3gBasis(h2coElements);
    ASSERT_TRUE(h2coBasis.has_value()) << h2coBasis.error().message;

    auto runCase = [&](const char* label,
                       const qcx::molecule::Molecule& molecule,
                       const qcx::basisset::BasisSet& basis,
                       const std::vector<double>& steps,
                       bool fullFirst) {
        const double maxStep = *std::max_element(steps.begin(), steps.end());
        ExpectCanonicalOrderStable(molecule, maxStep);
        qcx::integrals::SnkGridBuildOptions gridOptions;
        gridOptions.level = 1;
        gridOptions.includeMotion = true;
        auto built = qcx::integrals::BuildSnkGrid(molecule, gridOptions);
        ASSERT_TRUE(built.has_value()) << label << ": " << built.error().message;
        ASSERT_NE(built->context, nullptr);
        auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basis);
        ASSERT_TRUE(overlap.has_value()) << label << ": " << overlap.error().message;
        const Eigen::MatrixXd density = MakeLocalisedDensity(overlap->Shape()[0]);
        auto densityTensor = ToTensor(density);
        ASSERT_TRUE(densityTensor.has_value()) << label;
        const SnkOptions options = ScreenOffOptions();
        auto gradient = qcx::integrals::ComputeSnkExchangeGradient(
            molecule, basis, *densityTensor, built->grid, options, *built->context);
        ASSERT_TRUE(gradient.has_value()) << label << ": " << gradient.error().message;
        auto k = qcx::integrals::BuildSnkExchangeMatrix(
            molecule, basis, *densityTensor, built->grid, options);
        ASSERT_TRUE(k.has_value()) << label << ": " << k.error().message;
        EXPECT_NEAR(gradient->exchangeEnergy, ExchangeEnergy(density, ToMatrix(*k)), 1e-12)
            << label;
        const std::vector<std::size_t> all = AllComponents(molecule);
        const std::vector<std::size_t> heavy = HeavyAtomComponents(molecule);

        for (std::size_t index = 0; index < steps.size(); ++index)
        {
            const std::vector<std::size_t>& components = (fullFirst && index == 0) ? all : heavy;
            const double worst = MovingGridFiniteDifferenceError(molecule,
                                                                 basis,
                                                                 density,
                                                                 *densityTensor,
                                                                 1,
                                                                 options,
                                                                 gradient->gradient,
                                                                 steps[index],
                                                                 components);
            std::cout << "[snk validation moving] " << label << " points "
                      << built->grid.points.size() << " step " << steps[index] << " components "
                      << components.size() << " worst " << worst << "\n";
            EXPECT_LE(worst, 1e-6) << label << " step " << steps[index];
        }
    };

    runCase("H2O/STO-3G", *water, *waterBasis, {2e-4, 1e-4, 5e-5}, false);
    runCase("NH3/STO-3G", *nh3, *nh3Basis, {1e-4, 2e-4, 5e-5}, true);
    runCase("H2CO/STO-3G", *formaldehyde, *h2coBasis, {1e-4, 2e-4, 5e-5}, true);
}

TEST(SnkExchangeTest, FitResponseNegativeControlOnButane) {
    auto molecule = MakeRotatedButaneSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    ExpectCanonicalOrderStable(*molecule, 1e-4);
    const std::array<int, 2> elements{1, 6};
    auto basis = MakeSto3gBasis(elements);
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const SnkGrid grid = MakeGrid(*molecule, 10, 26);
    const double fitMetric = OverlapFitMetricMinEigenvalue(*molecule, *basis, grid);
    std::cout << "[snk validation fit] butane points " << grid.points.size() << " metric "
              << fitMetric << "\n";
    EXPECT_GT(fitMetric, qcx::integrals::kSnkFitMetricFloor);
    auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    ASSERT_TRUE(overlap.has_value()) << overlap.error().message;
    const Eigen::MatrixXd density = MakeLocalisedDensity(overlap->Shape()[0]);
    auto densityTensor = ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value());
    SnkOptions fittedOptions = ScreenOffOptions();
    auto fitted = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *densityTensor, grid, fittedOptions);
    ASSERT_TRUE(fitted.has_value()) << fitted.error().message;
    ASSERT_TRUE(fitted->stats.fitMetricMinEigenvalue.has_value());
    EXPECT_NEAR(*fitted->stats.fitMetricMinEigenvalue, fitMetric, 1e-9);
    EXPECT_GT(fitted->stats.fitAdjointAoRows, 0u);
    EXPECT_GT(fitted->stats.fitMaxAbsDeviation, 0.0);
    SnkOptions unfittedOptions = fittedOptions;
    unfittedOptions.overlapFit = SnkOverlapFit::kNone;
    auto unfitted = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *densityTensor, grid, unfittedOptions);
    ASSERT_TRUE(unfitted.has_value()) << unfitted.error().message;

    double maxDifference = 0.0;
    std::size_t entry = 0;

    for (std::size_t component = 0; component < static_cast<std::size_t>(fitted->gradient.size());
         ++component)
    {
        const double difference =
            std::abs(fitted->gradient(static_cast<Eigen::Index>(component)) -
                     unfitted->gradient(static_cast<Eigen::Index>(component)));

        if (difference > maxDifference)
        {
            maxDifference = difference;
            entry = component;
        }
    }

    constexpr double kStep = 1e-4;
    const double finiteDifference = FixedGridComponentFiniteDifference(
        *molecule, *basis, density, *densityTensor, grid, fittedOptions, entry, kStep);
    const double fittedError =
        std::abs(fitted->gradient(static_cast<Eigen::Index>(entry)) - finiteDifference);
    const double unfittedError =
        std::abs(unfitted->gradient(static_cast<Eigen::Index>(entry)) - finiteDifference);
    std::cout << "[snk validation fit] max |fitted - unfitted| " << maxDifference << " component "
              << entry << " fitted error " << fittedError << " unfitted error " << unfittedError
              << "\n";
    EXPECT_GT(maxDifference, 5e-3);
    EXPECT_LE(fittedError, 1e-8);
    EXPECT_GT(unfittedError, 5e-3);
    EXPECT_GT(unfittedError, 0.5 * maxDifference);
}

TEST(SnkExchangeTest, SymmetryInvarianceCheckAcceptsAlignedFramesAndC1) {
    qcx::integrals::SnkGridBuildOptions options;
    options.level = 1;
    options.requireSymmetryInvariance = true;

    auto water = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(water.has_value()) << water.error().message;
    auto waterGrid = qcx::integrals::BuildSnkGrid(*water, options);
    ASSERT_TRUE(waterGrid.has_value()) << waterGrid.error().message;

    auto butane = qcx::testing::MakeAlkaneSto3g(4);
    ASSERT_TRUE(butane.has_value()) << butane.error().message;
    auto butaneGrid = qcx::integrals::BuildSnkGrid(*butane, options);
    ASSERT_TRUE(butaneGrid.has_value()) << butaneGrid.error().message;

    auto alignedNh3 = []() {
        const double pi = std::acos(-1.0);
        const double bond = 1.012 * qcx::molecule::kAngstromToBohr;
        const double angle = 107.0 * pi / 180.0;
        const double cosPolar = std::sqrt((std::cos(angle) + 0.5) / 1.5);
        const double sinPolar = std::sqrt(1.0 - cosPolar * cosPolar);
        const double rho = bond * sinPolar;
        const double z = bond * cosPolar;
        std::vector<qcx::molecule::Atom> atoms{
            {"N", 7, 0.0}, {"H", 1, 0.0}, {"H", 1, 0.0}, {"H", 1, 0.0}};
        std::vector<std::array<double, 3>> coordinates{{0.0, 0.0, 0.0}};

        for (int hydrogen = 0; hydrogen < 3; ++hydrogen)
        {
            const double phi = 2.0 * pi * static_cast<double>(hydrogen) / 3.0;
            coordinates.push_back({rho * std::cos(phi), rho * std::sin(phi), -z});
        }

        return MakeGeometryMolecule(std::move(atoms), coordinates);
    };
    auto nh3 = alignedNh3();
    ASSERT_TRUE(nh3.has_value()) << nh3.error().message;
    auto nh3Grid = qcx::integrals::BuildSnkGrid(*nh3, options);
    ASSERT_TRUE(nh3Grid.has_value()) << nh3Grid.error().message;

    auto alignedFormaldehyde = []() {
        const double pi = std::acos(-1.0);
        const double co = 1.21 * qcx::molecule::kAngstromToBohr;
        const double ch = 1.11 * qcx::molecule::kAngstromToBohr;
        const double halfAngle = 59.0 * pi / 180.0;
        const double x = ch * std::sin(halfAngle);
        const double z = -ch * std::cos(halfAngle);
        std::vector<qcx::molecule::Atom> atoms{
            {"C", 6, 0.0}, {"O", 8, 0.0}, {"H", 1, 0.0}, {"H", 1, 0.0}};
        std::vector<std::array<double, 3>> coordinates{
            {0.0, 0.0, 0.0}, {0.0, 0.0, co}, {x, 0.0, z}, {-x, 0.0, z}};
        return MakeGeometryMolecule(std::move(atoms), coordinates);
    };
    auto h2co = alignedFormaldehyde();
    ASSERT_TRUE(h2co.has_value()) << h2co.error().message;
    auto h2coGrid = qcx::integrals::BuildSnkGrid(*h2co, options);
    ASSERT_TRUE(h2coGrid.has_value()) << h2coGrid.error().message;

    const double pi = std::acos(-1.0);
    std::vector<qcx::molecule::Atom> benzeneAtoms;
    std::vector<std::array<double, 3>> benzeneCoordinates;

    for (int spoke = 0; spoke < 6; ++spoke)
    {
        const double phi = 2.0 * pi * static_cast<double>(spoke) / 6.0;
        benzeneAtoms.push_back({"C", 6, 0.0});
        benzeneCoordinates.push_back({2.636168 * std::cos(phi), 2.636168 * std::sin(phi), 0.0});
    }

    for (int spoke = 0; spoke < 6; ++spoke)
    {
        const double phi = 2.0 * pi * static_cast<double>(spoke) / 6.0;
        benzeneAtoms.push_back({"H", 1, 0.0});
        benzeneCoordinates.push_back({4.686530 * std::cos(phi), 4.686530 * std::sin(phi), 0.0});
    }

    auto benzene = MakeGeometryMolecule(std::move(benzeneAtoms), benzeneCoordinates);
    ASSERT_TRUE(benzene.has_value()) << benzene.error().message;
    auto benzeneGrid = qcx::integrals::BuildSnkGrid(*benzene, options);
    ASSERT_TRUE(benzeneGrid.has_value()) << benzeneGrid.error().message;

    auto c1 = MakeGeometryMolecule(
        {{"H", 1, 0.0}, {"C", 6, 0.0}, {"N", 7, 0.0}, {"O", 8, 0.0}},
        {{0.0, 0.0, 0.0}, {1.1, 0.4, -0.2}, {0.3, 1.3, 0.7}, {-0.5, 0.2, 1.1}});
    ASSERT_TRUE(c1.has_value()) << c1.error().message;
    auto c1Grid = qcx::integrals::BuildSnkGrid(*c1, options);
    ASSERT_TRUE(c1Grid.has_value()) << c1Grid.error().message;
}

TEST(SnkExchangeTest, SymmetryInvarianceCheckRefusesNonAlignedFrames) {
    auto water = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(water.has_value()) << water.error().message;
    auto rotated = RotateMolecule(*water);
    ASSERT_TRUE(rotated.has_value()) << rotated.error().message;

    qcx::integrals::SnkGridBuildOptions checked;
    checked.level = 1;
    checked.requireSymmetryInvariance = true;
    auto refused = qcx::integrals::BuildSnkGrid(*rotated, checked);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(refused.error().id, qcx::integrals::refusal::kSnkGridNotInvariant.id);

    qcx::integrals::SnkGridBuildOptions unchecked;
    unchecked.level = 1;
    auto allowed = qcx::integrals::BuildSnkGrid(*rotated, unchecked);
    ASSERT_TRUE(allowed.has_value()) << allowed.error().message;

    auto displaced = DisplacedMolecule(*water, 1, 2, 0.05);
    ASSERT_TRUE(displaced.has_value()) << displaced.error().message;
    auto displacedAllowed = qcx::integrals::BuildSnkGrid(*displaced, unchecked);
    ASSERT_TRUE(displacedAllowed.has_value()) << displacedAllowed.error().message;
    auto displacedRefused = qcx::integrals::BuildSnkGrid(*displaced, checked);
    ASSERT_FALSE(displacedRefused.has_value());
    EXPECT_EQ(displacedRefused.error().id, qcx::integrals::refusal::kSnkGridNotInvariant.id);
}

TEST(SnkExchangeTest, MovingGradientTrimCountsOnlyKeptRows) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto densityTensor = ToTensor(MakeLocalisedDensity(7));
    ASSERT_TRUE(densityTensor.has_value());

    qcx::integrals::SnkGridBuildOptions gridOptions;
    gridOptions.level = 1;
    gridOptions.includeMotion = true;
    auto built = qcx::integrals::BuildSnkGrid(*molecule, gridOptions);
    ASSERT_TRUE(built.has_value()) << built.error().message;
    ASSERT_NE(built->context, nullptr);

    std::vector<double> magnitudes;

    for (const double weight : built->grid.weights)
    {
        magnitudes.push_back(std::abs(weight));
    }

    std::sort(magnitudes.begin(), magnitudes.end());
    std::vector<double> thresholds;

    for (std::size_t index = 1; index < magnitudes.size() && thresholds.size() < 16; ++index)
    {
        if (magnitudes[index] > magnitudes[index - 1])
        {
            thresholds.push_back(0.5 * (magnitudes[index - 1] + magnitudes[index]));
        }
    }

    ASSERT_FALSE(thresholds.empty());
    std::optional<qcx::integrals::SnkExchangeGradient> chosen;

    for (const double threshold : thresholds)
    {
        SnkOptions options = ScreenOffOptions();
        options.trimWeight = threshold;
        auto gradient = qcx::integrals::ComputeSnkExchangeGradient(
            *molecule, *basis, *densityTensor, built->grid, options, *built->context);

        if (!gradient.has_value() || gradient->stats.trimmedPoints == 0 ||
            gradient->stats.keptPoints == 0)
        {
            continue;
        }

        chosen = std::move(*gradient);
        break;
    }

    ASSERT_TRUE(chosen.has_value()) << "no trim threshold produced a retained gradient";
    const std::size_t nuclearCoordinates = 3 * molecule->AtomCount();
    EXPECT_LT(chosen->stats.keptPoints, chosen->stats.gridPoints);
    EXPECT_EQ(chosen->stats.gridPointMotionEntries,
              chosen->stats.keptPoints * 3 * nuclearCoordinates);
    EXPECT_EQ(chosen->stats.gridWeightDerivativeEntries,
              chosen->stats.keptPoints * nuclearCoordinates);
    EXPECT_EQ(chosen->stats.fitAdjointAoRows, chosen->stats.keptPoints * 7);
    EXPECT_EQ(chosen->stats.potentialDerivativeBlocks, chosen->stats.potentialBlocks);
    EXPECT_GT(chosen->stats.potentialDerivativeComponents, 0u);
    EXPECT_GT(chosen->stats.overlapDerivativePairBlocks, 0u);
    EXPECT_GT(chosen->stats.overlapDerivativeCenterBlocks, 0u);
    EXPECT_GT(chosen->stats.peakWorkspaceBytes, 0u);
}

TEST(SnkExchangeTest, ScreenedGradientMatchesFiniteDifferenceOnSmallMolecules) {
    auto nh3 = MakeNh3Sto3g();
    ASSERT_TRUE(nh3.has_value()) << nh3.error().message;
    const std::array<int, 2> nhElements{1, 7};
    auto nh3Basis = MakeSto3gBasis(nhElements);
    ASSERT_TRUE(nh3Basis.has_value()) << nh3Basis.error().message;
    auto formaldehyde = MakeFormaldehydeSto3g();
    ASSERT_TRUE(formaldehyde.has_value()) << formaldehyde.error().message;
    const std::array<int, 3> h2coElements{1, 6, 8};
    auto h2coBasis = MakeSto3gBasis(h2coElements);
    ASSERT_TRUE(h2coBasis.has_value()) << h2coBasis.error().message;
    auto butane = MakeRotatedButaneSto3g();
    ASSERT_TRUE(butane.has_value()) << butane.error().message;
    const std::array<int, 2> chElements{1, 6};
    auto butaneBasis = MakeSto3gBasis(chElements);
    ASSERT_TRUE(butaneBasis.has_value()) << butaneBasis.error().message;

    auto sameMembership = [](const SnkExchangeStats& left, const SnkExchangeStats& right) {
        return left.livePoints == right.livePoints &&
               left.potentialBlocks == right.potentialBlocks &&
               left.skippedPotentialBlocks == right.skippedPotentialBlocks &&
               left.aoSkippedShellPoints == right.aoSkippedShellPoints &&
               left.densitySkippedShells == right.densitySkippedShells &&
               left.kSkippedPairSlots == right.kSkippedPairSlots &&
               left.pairListExcludedPairs == right.pairListExcludedPairs;
    };

    auto runCase = [&](const char* label,
                       const qcx::molecule::Molecule& molecule,
                       const qcx::basisset::BasisSet& basis,
                       std::size_t radial,
                       std::size_t angular) {
        ExpectCanonicalOrderStable(molecule, 1e-4);
        const SnkGrid grid = MakeGrid(molecule, radial, angular);
        auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basis);
        ASSERT_TRUE(overlap.has_value()) << label << ": " << overlap.error().message;
        const Eigen::MatrixXd density = MakeLocalisedDensity(overlap->Shape()[0]);
        auto densityTensor = ToTensor(density);
        ASSERT_TRUE(densityTensor.has_value()) << label;
        const SnkOptions screenOff = ScreenOffOptions();
        auto base = qcx::integrals::ComputeSnkExchangeGradient(
            molecule, basis, *densityTensor, grid, screenOff);
        ASSERT_TRUE(base.has_value()) << label << ": " << base.error().message;
        SnkOptions screened = ScreenOffOptions();
        screened.pairThreshold = 1e-10;
        screened.aoThreshold = 1e-10;
        screened.densityThreshold = 1e-8;
        screened.kThreshold = 1e-10;
        auto gradient = qcx::integrals::ComputeSnkExchangeGradient(
            molecule, basis, *densityTensor, grid, screened);
        ASSERT_TRUE(gradient.has_value()) << label << ": " << gradient.error().message;
        auto explicitK =
            qcx::integrals::BuildSnkExchangeMatrix(molecule, basis, *densityTensor, grid, screened);
        ASSERT_TRUE(explicitK.has_value()) << label << ": " << explicitK.error().message;
        EXPECT_NEAR(gradient->exchangeEnergy, ExchangeEnergy(density, ToMatrix(*explicitK)), 1e-12)
            << label;
        EXPECT_TRUE(gradient->stats.minPairListMargin.has_value()) << label;
        EXPECT_TRUE(gradient->stats.minAoScreenMargin.has_value()) << label;
        EXPECT_TRUE(gradient->stats.minDensityScreenMargin.has_value()) << label;
        EXPECT_TRUE(gradient->stats.minKScreenMargin.has_value()) << label;
        const double gradientDifference =
            (gradient->gradient - base->gradient).cwiseAbs().maxCoeff();
        const double energyDifference = std::abs(gradient->exchangeEnergy - base->exchangeEnergy);
        constexpr double kStep = 1e-4;
        double worst = 0.0;

        for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
        {
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                double energies[2] = {};
                std::array<SnkExchangeStats, 2> displacedStats{};

                for (std::size_t side = 0; side < 2; ++side)
                {
                    auto displaced =
                        DisplacedMolecule(molecule, atom, axis, side == 0 ? kStep : -kStep);
                    ASSERT_TRUE(displaced.has_value()) << displaced.error().message;
                    auto k = qcx::integrals::BuildSnkExchangeMatrix(
                        *displaced, basis, *densityTensor, grid, screened, &displacedStats[side]);
                    ASSERT_TRUE(k.has_value()) << k.error().message;
                    energies[side] = ExchangeEnergy(density, ToMatrix(*k));
                }

                EXPECT_TRUE(sameMembership(displacedStats[0], displacedStats[1])) << label;
                EXPECT_TRUE(sameMembership(displacedStats[0], gradient->stats)) << label;
                const double difference = (energies[0] - energies[1]) / (2.0 * kStep);
                const std::size_t entry = 3 * atom + axis;
                worst = std::max(
                    worst,
                    std::abs(gradient->gradient(static_cast<Eigen::Index>(entry)) - difference));
            }
        }

        std::cout << "[snk screened small] " << label << " points " << grid.points.size()
                  << " worst " << worst << " vsOff " << gradientDifference << " energyVsOff "
                  << energyDifference << " skippedBlocks " << gradient->stats.skippedPotentialBlocks
                  << " aoSkips " << gradient->stats.aoSkippedShellPoints << " fSkips "
                  << gradient->stats.densitySkippedShells << " kSkips "
                  << gradient->stats.kSkippedPairSlots << "\n";
        EXPECT_LE(worst, 1e-8) << label;
        EXPECT_LE(gradientDifference, 1e-6) << label;
        EXPECT_LE(energyDifference, 1e-6) << label;
    };

    runCase("NH3/STO-3G", *nh3, *nh3Basis, 10, 26);
    runCase("H2CO/STO-3G", *formaldehyde, *h2coBasis, 12, 50);
    runCase("butane/STO-3G", *butane, *butaneBasis, 10, 26);
}
