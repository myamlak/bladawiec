// The Kohn-Sham energy and potentials from a grid reduced by the symmetry of the
// molecule are those from the full grid.

#include "benzene_sto3g.hpp"
#include "h2o_ccpvdz.hpp"
#include "internal/ks_grid.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/scf/symmetry_reduction.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <string_view>

namespace {

using qcx::driver::internal::CreateKsGrid;
using qcx::driver::internal::EngineForDensity;

constexpr double kScreen = 1e-10;

qcx::grid::XcSymmetry SymmetryOf(const qcx::molecule::Molecule& molecule,
                                 const qcx::basisset::BasisSet& basis) {
    const auto reduction = qcx::scf::BuildSymmetryReduction(molecule, basis);
    EXPECT_TRUE(reduction.has_value());
    qcx::grid::XcSymmetry symmetry;
    symmetry.operations.operations = reduction->operations;
    symmetry.operations.center = reduction->center;
    symmetry.operations.tolerance = 1e-4;
    symmetry.permutation = reduction->permutation;
    symmetry.sign = reduction->sign;

    return symmetry;
}

// A positive semidefinite matrix with the symmetry of the molecule: the average
// of the images of one without.
Eigen::MatrixXd SymmetricDensity(const qcx::grid::XcSymmetry& symmetry, double seed) {
    const Eigen::Index n = static_cast<Eigen::Index>(symmetry.permutation.front().size());
    Eigen::MatrixXd factor(n, 3);

    for (Eigen::Index i = 0; i < n; ++i)
    {
        for (Eigen::Index j = 0; j < 3; ++j)
        {
            factor(i, j) = 0.4 * std::sin(seed + 1.7 * static_cast<double>(i) +
                                          2.3 * static_cast<double>(j * i + j));
        }
    }

    const Eigen::MatrixXd matrix = factor * factor.transpose();
    Eigen::MatrixXd average = Eigen::MatrixXd::Zero(n, n);

    for (std::size_t g = 0; g < symmetry.permutation.size(); ++g)
    {
        for (Eigen::Index i = 0; i < n; ++i)
        {
            for (Eigen::Index j = 0; j < n; ++j)
            {
                const auto row = static_cast<std::size_t>(i);
                const auto column = static_cast<std::size_t>(j);
                average(i, j) += symmetry.sign[g][row] * symmetry.sign[g][column] *
                                 matrix(static_cast<Eigen::Index>(symmetry.permutation[g][row]),
                                        static_cast<Eigen::Index>(symmetry.permutation[g][column]));
            }
        }
    }

    return average / static_cast<double>(symmetry.permutation.size());
}

void ExpectSameResults(const qcx::molecule::Molecule& molecule,
                       const qcx::basisset::BasisSet& basis,
                       std::string_view functional,
                       double leastSaving) {
    SCOPED_TRACE(functional);
    const qcx::grid::XcSymmetry symmetry = SymmetryOf(molecule, basis);
    qcx::grid::XcGridSettings settings;
    settings.radialPoints = 30;
    settings.angularPoints = 110;
    const auto grid = CreateKsGrid(molecule, basis, functional, settings, kScreen, symmetry);
    ASSERT_TRUE(grid.has_value()) << grid.error().message;
    ASSERT_NE(grid->reducedEngine, nullptr);

    const Eigen::MatrixXd alpha = SymmetricDensity(symmetry, 0.3);
    const Eigen::MatrixXd beta = SymmetricDensity(symmetry, 1.1);
    const auto full = grid->engine->EvaluateScreened(alpha, beta, kScreen);
    const auto reduced = grid->reducedEngine->EvaluateScreened(alpha, beta, kScreen);
    ASSERT_TRUE(full.has_value()) << full.error().message;
    ASSERT_TRUE(reduced.has_value()) << reduced.error().message;

    EXPECT_NEAR(reduced->energy, full->energy, 1e-12 * std::abs(full->energy));
    EXPECT_LT((reduced->potentialAlpha - full->potentialAlpha).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((reduced->potentialBeta - full->potentialBeta).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_GT(static_cast<double>(full->counts.points),
              leastSaving * static_cast<double>(reduced->counts.points));
}

TEST(KsSymmetryTest, WaterGivesTheResultsOfTheFullGrid) {
    const auto molecule = qcx::testing::MakeH2oCcpvdz();
    const auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    ASSERT_TRUE(molecule.has_value());
    ASSERT_TRUE(basis.has_value());

    for (const std::string_view functional : {"svwn", "pbe", "r2scan"})
    {
        ExpectSameResults(*molecule, *basis, functional, 3.0);
    }
}

TEST(KsSymmetryTest, BenzeneGivesTheResultsOfTheFullGrid) {
    const auto molecule = qcx::testing::MakeBenzeneSto3g();
    const auto basis = qcx::testing::MakeBenzeneSto3gBasis();
    ASSERT_TRUE(molecule.has_value());
    ASSERT_TRUE(basis.has_value());
    ExpectSameResults(*molecule, *basis, "pbe", 6.0);
}

TEST(KsSymmetryTest, ADensityWithoutTheSymmetryUsesTheFullGrid) {
    const auto molecule = qcx::testing::MakeH2oCcpvdz();
    const auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    ASSERT_TRUE(molecule.has_value());
    ASSERT_TRUE(basis.has_value());
    const qcx::grid::XcSymmetry symmetry = SymmetryOf(*molecule, *basis);
    qcx::grid::XcGridSettings settings;
    settings.radialPoints = 10;
    settings.angularPoints = 50;
    const auto grid = CreateKsGrid(*molecule, *basis, "pbe", settings, kScreen, symmetry);
    ASSERT_TRUE(grid.has_value()) << grid.error().message;

    const Eigen::MatrixXd symmetric = SymmetricDensity(symmetry, 0.3);
    Eigen::MatrixXd broken = symmetric;
    broken(0, 0) += 0.1;
    broken(broken.rows() - 1, broken.cols() - 1) += 0.1;

    const auto choose = [&](const Eigen::MatrixXd& alpha, const Eigen::MatrixXd& beta) {
        return &EngineForDensity(*grid->engine, grid->reducedEngine.get(), alpha, beta);
    };
    EXPECT_EQ(choose(symmetric, symmetric), grid->reducedEngine.get());
    EXPECT_EQ(choose(symmetric, broken), grid->engine.get());
    EXPECT_EQ(choose(broken, symmetric), grid->engine.get());

    const auto refused = grid->reducedEngine->EvaluateScreened(broken, broken, kScreen);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kInvalidArgument);
}

} // namespace
