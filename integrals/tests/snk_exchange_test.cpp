// Semi-numerical exchange (sn-K / COSX) on a fixed grid: the symmetric
// overlap fit reaches the exact exchange limit as the grid is refined, the
// fit metric is reported, and the raw K_sn is distinct from its symmetrised
// Fock matrix.

#include "h2o_sto3g.hpp"
#include "qcx/grid/molecular_grid.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/snk_exchange.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <iostream>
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

} // namespace
