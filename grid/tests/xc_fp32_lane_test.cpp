// The CPU fp32 exchange-correlation assembly lane: agreement with the fp64
// closed-shell engine within the stated bounds, and its input validation.

#include "h2o_sto3g.hpp"
#include "qcx/grid/xc_fp32_lane.hpp"
#include "qcx/grid/xc_grid_engine.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <string>

namespace {

using qcx::grid::XcFp32LaneResult;
using qcx::grid::XcGridEngine;
using qcx::grid::XcGridSettings;

XcGridSettings SmallGrid() {
    XcGridSettings settings;
    settings.radialPoints = 20;
    settings.angularPoints = 110;
    settings.blockTarget = 128;
    return settings;
}

TEST(XcFp32LaneTest, ClosedShellLaneMatchesTheFp64Engine) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const std::size_t n = 7;
    const Eigen::MatrixXd density =
        0.5 * Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (const char* functional : {"slater", "pbe"})
    {
        auto engine = XcGridEngine::Create(*molecule, *basis, functional, SmallGrid());
        ASSERT_TRUE(engine.has_value()) << functional << ": " << engine.error().message;
        auto reference = engine->EvaluateClosedShell(density);
        ASSERT_TRUE(reference.has_value()) << functional << ": " << reference.error().message;
        const Eigen::MatrixXd referencePotential =
            0.5 * (reference->potentialAlpha + reference->potentialBeta);
        auto lane = qcx::grid::EvaluateClosedShellXcFp32Lane(*engine, density);
        ASSERT_TRUE(lane.has_value()) << functional << ": " << lane.error().message;
        EXPECT_EQ(lane->points, engine->PointCount());
        EXPECT_GT(lane->energyAssemblyBound, 0.0);
        EXPECT_GT(lane->potentialAssemblyBound, 0.0);
        EXPECT_GT(lane->pointQuantityBound, 0.0);
        EXPECT_TRUE(std::isfinite(lane->energyAssemblyBound));
        EXPECT_TRUE(std::isfinite(lane->potentialAssemblyBound));
        const double energyDifference = std::abs(lane->energy - reference->energy);
        const double potentialDifference =
            (lane->potential - referencePotential).cwiseAbs().maxCoeff();
        EXPECT_LE(energyDifference, lane->energyAssemblyBound + 1e-5)
            << functional << " energy difference " << energyDifference << " assembly bound "
            << lane->energyAssemblyBound;
        EXPECT_LE(potentialDifference, lane->potentialAssemblyBound + 1e-5)
            << functional << " potential difference " << potentialDifference << " assembly bound "
            << lane->potentialAssemblyBound;
    }
}

TEST(XcFp32LaneTest, InvalidInputsAreRefused) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto engine = XcGridEngine::Create(*molecule, *basis, "slater", SmallGrid());
    ASSERT_TRUE(engine.has_value()) << engine.error().message;

    auto wrongShape =
        qcx::grid::EvaluateClosedShellXcFp32Lane(*engine, Eigen::MatrixXd::Identity(2, 2));
    ASSERT_FALSE(wrongShape.has_value());
    EXPECT_EQ(wrongShape.error().code, qcx::ErrorCode::kInvalidArgument);

    Eigen::MatrixXd nonFinite = Eigen::MatrixXd::Identity(7, 7);
    nonFinite(0, 0) = std::numeric_limits<double>::quiet_NaN();
    auto nanResult = qcx::grid::EvaluateClosedShellXcFp32Lane(*engine, nonFinite);
    ASSERT_FALSE(nanResult.has_value());
    EXPECT_EQ(nanResult.error().code, qcx::ErrorCode::kInvalidArgument);

    Eigen::MatrixXd asymmetric = Eigen::MatrixXd::Identity(7, 7);
    asymmetric(0, 1) = 1e-3;
    auto asymmetricResult = qcx::grid::EvaluateClosedShellXcFp32Lane(*engine, asymmetric);
    ASSERT_FALSE(asymmetricResult.has_value());
    EXPECT_EQ(asymmetricResult.error().code, qcx::ErrorCode::kInvalidArgument);
}

} // namespace
