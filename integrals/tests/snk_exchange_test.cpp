// Semi-numerical exchange (sn-K / COSX) on a fixed grid: the symmetric
// overlap fit reaches the exact exchange limit as the grid is refined, the
// fit metric is reported, and the raw K_sn is distinct from its symmetrised
// Fock matrix.

#include "alkane_sto3g.hpp"
#include "h2o_ccpvdz.hpp"
#include "h2o_sto3g.hpp"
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
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <fstream>
#include <gtest/gtest.h>
#include <iostream>
#include <limits>
#include <optional>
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
    EXPECT_EQ(allStats.keptPoints, basePoints + 1);
    EXPECT_LT(trimmedStats.potentialBlocks, allStats.potentialBlocks);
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

    std::cout << "[snk screen] blocks " << fullStats.potentialBlocks << " -> "
              << screenedStats.potentialBlocks << " skipped "
              << screenedStats.skippedPotentialBlocks << " K diff " << difference << "\n";
    EXPECT_GT(screenedStats.skippedPotentialBlocks, 0u);
    EXPECT_LT(screenedStats.potentialBlocks, fullStats.potentialBlocks);
    EXPECT_EQ(screenedStats.potentialBlocks + screenedStats.skippedPotentialBlocks,
              fullStats.potentialBlocks);
    EXPECT_LE(difference, 1e-6);

    // The AO threshold feeds the density-screen bound; without the density
    // screen it prunes nothing.
    SnkOptions aoOnly;
    aoOnly.aoThreshold = 1e-10;
    SnkExchangeStats aoStats;
    auto aoK = qcx::integrals::BuildSnkExchangeMatrix(
        *molecule, *basis, *densityTensor, grid, aoOnly, &aoStats);
    ASSERT_TRUE(aoK.has_value()) << aoK.error().message;
    EXPECT_EQ(aoStats.skippedPotentialBlocks, 0u);
    EXPECT_DOUBLE_EQ((ToMatrix(*aoK) - ToMatrix(*fullK)).cwiseAbs().maxCoeff(), 0.0);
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

    SnkOptions testOptions;
    auto gradient = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *densityTensor, grid, testOptions);
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    ASSERT_EQ(gradient->gradient.size(), 9);

    SnkOptions screenedOptions;
    screenedOptions.densityThreshold = 1e-8;
    auto screenedGradient = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *densityTensor, grid, screenedOptions);
    ASSERT_FALSE(screenedGradient.has_value());
    EXPECT_EQ(screenedGradient.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(screenedGradient.error().id, qcx::integrals::refusal::kSnkGradientScreenUnserved.id);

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

TEST(SnkExchangeTest, CatalogueBuildsLevelsWithRecordsAndMotion) {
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
    EXPECT_TRUE(coarseBuild->motion.pointDerivative.empty());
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
    const std::size_t coordinates = 3 * molecule->AtomCount();
    EXPECT_EQ(movedBuild->motion.nuclearCoordinateCount, coordinates);
    EXPECT_EQ(movedBuild->motion.pointDerivative.size(), points * 3 * coordinates);
    EXPECT_EQ(movedBuild->motion.weightDerivative.size(), points * coordinates);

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

    SnkOptions testOptions;
    auto gradient = qcx::integrals::ComputeSnkExchangeGradient(
        *molecule, *basis, *densityTensor, built->grid, testOptions, built->motion);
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
