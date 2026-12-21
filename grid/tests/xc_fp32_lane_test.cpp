// The CPU fp32 exchange-correlation assembly lane: agreement with the fp64
// closed-shell engine within the stated bounds, and its input validation.

#include "h2o_sto3g.hpp"
#include "qcx/grid/xc_fp32_lane.hpp"
#include "qcx/grid/xc_grid_engine.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <string>
#include <vector>

namespace {

using qcx::grid::AoEvaluator;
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

// The fp64 assembly reference evaluated at the same binary32 point inputs
// the lane feeds the kernel: the kernel outputs stay double, the weight is
// the exact double grid weight, the AO values, gradients and contracted
// density gradient are the binary32 values cast back to double. The
// difference from the lane's result is therefore the binary32 assembly
// rounding alone (the lane's certified assembly bound), with none of the
// unpropagated point-quantity perturbation. It also records the largest
// point over the grid of the binary32-vs-double point-quantity difference
// (density plus squared gradient invariant) contracted from the same
// binary32 AO values, the quantity the lane's pointQuantityBound estimates.
struct SameInputReference {
    double energy = 0.0;
    Eigen::MatrixXd potential;
    double maxPointQuantityDifference = 0.0;
};

bool EvaluateSameInputReference(const XcGridEngine& engine,
                                const Eigen::MatrixXd& density,
                                SameInputReference& reference,
                                std::string& error) {
    const std::size_t n = engine.AOCount();
    const Eigen::Index nSigned = static_cast<Eigen::Index>(n);
    const bool usesGradient = engine.UsesGradient();
    const excgrid::XcFunctional& functional = engine.Functional();
    const excgrid::BlockGrid& grid = engine.Grid();
    const AoEvaluator& evaluator = engine.Evaluator();
    reference.potential = Eigen::MatrixXd::Zero(nSigned, nSigned);
    std::vector<float> halfDensity(n * n);

    for (std::size_t mu = 0; mu < n; ++mu)
    {
        for (std::size_t nu = 0; nu < n; ++nu)
        {
            halfDensity[mu * n + nu] = static_cast<float>(
                0.5 * density(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(nu)));
        }
    }

    std::vector<double> values(n, 0.0);
    std::vector<double> gradients(3 * n, 0.0);
    std::vector<float> phi(n, 0.0f);
    std::vector<float> grad(3 * n, 0.0f);
    std::vector<double> blockPotential(n * n, 0.0);
    std::vector<double> gradientDot(n, 0.0);

    for (const excgrid::Block& block : grid.Blocks())
    {
        std::fill(blockPotential.begin(), blockPotential.end(), 0.0);
        double blockEnergy = 0.0;

        for (std::size_t index = 0; index < block.pointCount; ++index)
        {
            const std::array<double, 3>& point = block.points[index];
            const double weight = block.weights[index];

            if (usesGradient)
            {
                evaluator.EvaluateGradients(point, values, gradients);
            } else
            {
                evaluator.Evaluate(point, values);
            }

            for (std::size_t mu = 0; mu < n; ++mu)
            {
                phi[mu] = static_cast<float>(values[mu]);

                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    grad[3 * mu + axis] =
                        usesGradient ? static_cast<float>(gradients[3 * mu + axis]) : 0.0f;
                }
            }

            float rho = 0.0f;
            std::array<float, 3> densityGradient{0.0f, 0.0f, 0.0f};
            double rhoDouble = 0.0;
            std::array<double, 3> densityGradientDouble{0.0, 0.0, 0.0};

            for (std::size_t mu = 0; mu < n; ++mu)
            {
                float contractedValue = 0.0f;
                std::array<float, 3> contractedGradient{0.0f, 0.0f, 0.0f};
                double contractedValueDouble = 0.0;
                std::array<double, 3> contractedGradientDouble{0.0, 0.0, 0.0};

                for (std::size_t nu = 0; nu < n; ++nu)
                {
                    const float element = halfDensity[mu * n + nu];
                    const double elementDouble = static_cast<double>(element);
                    const double phiDouble = static_cast<double>(phi[nu]);
                    contractedValue += element * phi[nu];
                    contractedValueDouble += elementDouble * phiDouble;

                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        const double gradDouble = static_cast<double>(grad[3 * nu + axis]);
                        contractedGradient[axis] += element * grad[3 * nu + axis];
                        contractedGradientDouble[axis] += elementDouble * gradDouble;
                    }
                }

                const double phiMuDouble = static_cast<double>(phi[mu]);
                rho += phi[mu] * contractedValue;
                rhoDouble += phiMuDouble * contractedValueDouble;

                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    const double gradMuDouble = static_cast<double>(grad[3 * mu + axis]);
                    densityGradient[axis] +=
                        grad[3 * mu + axis] * contractedValue + phi[mu] * contractedGradient[axis];
                    densityGradientDouble[axis] += gradMuDouble * contractedValueDouble +
                                                   phiMuDouble * contractedGradientDouble[axis];
                }
            }

            float sigma = 0.0f;
            double sigmaDouble = 0.0;

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                sigma += densityGradient[axis] * densityGradient[axis];
                sigmaDouble += densityGradientDouble[axis] * densityGradientDouble[axis];
            }

            reference.maxPointQuantityDifference =
                std::max(reference.maxPointQuantityDifference,
                         std::abs(static_cast<double>(rho) - rhoDouble) +
                             std::abs(static_cast<double>(sigma) - sigmaDouble));

            excgrid::PointInputs inputs;
            inputs.Set(excgrid::Component::RhoA, static_cast<double>(rho));
            inputs.Set(excgrid::Component::RhoB, static_cast<double>(rho));
            inputs.Set(excgrid::Component::SigmaAa, static_cast<double>(sigma));
            inputs.Set(excgrid::Component::SigmaAb, static_cast<double>(sigma));
            inputs.Set(excgrid::Component::SigmaBb, static_cast<double>(sigma));
            inputs.Set(excgrid::Component::TauA, 0.0);
            inputs.Set(excgrid::Component::TauB, 0.0);
            excgrid::PointResult result;
            const excgrid::KernelStatus status = functional.EvaluatePoint(inputs, result);

            if (status != excgrid::KernelStatus::kOk)
            {
                error = std::string(excgrid::DescribeStatus(status));
                return false;
            }

            const double vrhoRestricted =
                0.5 * (result.first[excgrid::IndexOf(excgrid::Component::RhoA)] +
                       result.first[excgrid::IndexOf(excgrid::Component::RhoB)]);
            double gradientWeight = 0.0;

            if (usesGradient)
            {
                gradientWeight = result.first[excgrid::IndexOf(excgrid::Component::SigmaAa)] +
                                 result.first[excgrid::IndexOf(excgrid::Component::SigmaAb)] +
                                 result.first[excgrid::IndexOf(excgrid::Component::SigmaBb)];
            }

            std::array<double, 3> gradientWeightVector{0.0, 0.0, 0.0};

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                gradientWeightVector[axis] =
                    gradientWeight * static_cast<double>(densityGradient[axis]);
            }

            for (std::size_t mu = 0; mu < n; ++mu)
            {
                gradientDot[mu] = gradientWeightVector[0] * static_cast<double>(grad[3 * mu + 0]) +
                                  gradientWeightVector[1] * static_cast<double>(grad[3 * mu + 1]) +
                                  gradientWeightVector[2] * static_cast<double>(grad[3 * mu + 2]);
            }

            for (std::size_t mu = 0; mu < n; ++mu)
            {
                const double valueMu = static_cast<double>(phi[mu]);
                const double vrhoPhi = vrhoRestricted * valueMu + gradientDot[mu];

                for (std::size_t nu = 0; nu < n; ++nu)
                {
                    const double term =
                        vrhoPhi * static_cast<double>(phi[nu]) + valueMu * gradientDot[nu];
                    blockPotential[mu * n + nu] += weight * term;
                }
            }

            blockEnergy += weight * result.exc;
        }

        for (std::size_t mu = 0; mu < n; ++mu)
        {
            for (std::size_t nu = 0; nu < n; ++nu)
            {
                reference.potential(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(nu)) +=
                    blockPotential[mu * n + nu];
            }
        }

        reference.energy += blockEnergy;
    }

    return true;
}

TEST(XcFp32LaneTest, ClosedShellLaneMatchesTheSameInputFp64Reference) {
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
        SameInputReference reference;
        std::string referenceError;
        ASSERT_TRUE(EvaluateSameInputReference(*engine, density, reference, referenceError))
            << functional << ": " << referenceError;
        auto lane = qcx::grid::EvaluateClosedShellXcFp32Lane(*engine, density);
        ASSERT_TRUE(lane.has_value()) << functional << ": " << lane.error().message;
        EXPECT_EQ(lane->points, engine->PointCount());
        EXPECT_GT(lane->energyAssemblyBound, 0.0);
        EXPECT_GT(lane->potentialAssemblyBound, 0.0);
        EXPECT_GT(lane->pointQuantityBound, 0.0);
        EXPECT_TRUE(std::isfinite(lane->energyAssemblyBound));
        EXPECT_TRUE(std::isfinite(lane->potentialAssemblyBound));
        EXPECT_TRUE(std::isfinite(lane->pointQuantityBound));
        const double energyDifference = std::abs(lane->energy - reference.energy);
        const double potentialDifference =
            (lane->potential - reference.potential).cwiseAbs().maxCoeff();
        EXPECT_LE(energyDifference, lane->energyAssemblyBound)
            << functional << " energy difference " << energyDifference << " assembly bound "
            << lane->energyAssemblyBound;
        EXPECT_LE(potentialDifference, lane->potentialAssemblyBound)
            << functional << " potential difference " << potentialDifference << " assembly bound "
            << lane->potentialAssemblyBound;
        EXPECT_LE(reference.maxPointQuantityDifference, lane->pointQuantityBound)
            << functional << " point-quantity difference " << reference.maxPointQuantityDifference
            << " point-quantity estimate " << lane->pointQuantityBound;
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
