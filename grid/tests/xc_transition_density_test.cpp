// The exchange-correlation part of an excited state (xc_transition_density.hpp).
// Every number is compared with central differences of an older entry of this
// module: the energy and potential of XcGridEngine, and EvaluateXcGradient.

#include "h2o_sto3g.hpp"
#include "qcx/grid/geometry_translation.hpp"
#include "qcx/grid/refusals.hpp"
#include "qcx/grid/xc_gradient.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_transition_density.hpp"

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstddef>
#include <excgrid/grid_derivatives.hpp>
#include <functional>
#include <gtest/gtest.h>
#include <memory>
#include <string_view>

namespace qcx::grid {
namespace {

using SpinPair = std::array<Eigen::MatrixXd, 2>;

constexpr double kStep = 4e-3;
constexpr double kBar = 2e-7;

// Keep every shell, so that both sides of a comparison read the same orbitals.
constexpr double kKeepAllShells = -1.0;

XcTransitionRequest Request() {
    XcTransitionRequest request;
    request.settings.screeningTolerance = kKeepAllShells;
    return request;
}

// A symmetric matrix without any structure, the same on every machine.
Eigen::MatrixXd Scattered(Eigen::Index n, double seed, double scale) {
    Eigen::MatrixXd matrix(n, n);

    for (Eigen::Index row = 0; row < n; ++row)
    {
        for (Eigen::Index column = 0; column < n; ++column)
        {
            matrix(row, column) =
                scale * std::sin(seed + 1.7 * static_cast<double>(row * n + column));
        }
    }

    return 0.5 * (matrix + matrix.transpose());
}

struct Fixture {
    XcGridEngine engine;
    std::unique_ptr<excgrid::GridDerivativeProvider> provider;
    SpinPair ground;
    SpinPair difference;
    SpinPair transition;

    [[nodiscard]] XcTransitionDensities Densities() const {
        return {{&ground[0], &ground[1]},
                {&difference[0], &difference[1]},
                {&transition[0], &transition[1]}};
    }
};

std::unique_ptr<Fixture> MakeFixture(std::string_view functional) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    XcGridSettings settings;
    settings.radialPoints = 24;
    settings.angularPoints = 50;
    settings.blockTarget = 256;
    auto engine = XcGridEngine::Create(*molecule, *basis, functional, settings);

    if (!engine.has_value())
    {
        ADD_FAILURE() << engine.error().message;
        return nullptr;
    }

    const auto geometry = ToExcgridGeometry(*molecule);
    auto provider = excgrid::CreateGridDerivativeProvider(*geometry, engine->GridParameters());

    if (!provider.has_value())
    {
        ADD_FAILURE() << "no derivative provider";
        return nullptr;
    }

    const auto n = static_cast<Eigen::Index>(engine->AOCount());
    // Positive definite ground densities, so that the difference paths stay
    // inside the functional's domain.
    SpinPair ground;
    ground[0] = 0.8 * Eigen::MatrixXd::Identity(n, n) + Scattered(n, 0.3, 0.12);
    ground[1] = 0.6 * Eigen::MatrixXd::Identity(n, n) + Scattered(n, 1.1, 0.10);
    return std::make_unique<Fixture>(Fixture{std::move(*engine),
                                             std::move(*provider),
                                             std::move(ground),
                                             {Scattered(n, 2.0, 0.3), Scattered(n, 2.9, 0.2)},
                                             {Scattered(n, 4.2, 0.3), Scattered(n, 5.5, 0.3)}});
}

SpinPair Moved(const SpinPair& start, const SpinPair& direction, double t) {
    return {start[0] + t * direction[0], start[1] + t * direction[1]};
}

template <typename Function> auto FirstDifference(const Function& f) {
    using Value = decltype(f(0.0));
    return Value((f(-2.0 * kStep) - 8.0 * f(-kStep) + 8.0 * f(kStep) - f(2.0 * kStep)) /
                 (12.0 * kStep));
}

template <typename Function> auto SecondDifference(const Function& f) {
    using Value = decltype(f(0.0));
    return Value((-1.0 * f(2.0 * kStep) + 16.0 * f(kStep) - 30.0 * f(0.0) + 16.0 * f(-kStep) -
                  f(-2.0 * kStep)) /
                 (12.0 * kStep * kStep));
}

class XcTransitionDensityTest : public ::testing::TestWithParam<const char*> {};

TEST_P(XcTransitionDensityTest, TheValuesAreDerivativesOfTheEnergy) {
    const auto fixture = MakeFixture(GetParam());
    ASSERT_NE(fixture, nullptr);
    const auto energy = [&](const SpinPair& direction, double t) {
        const SpinPair density = Moved(fixture->ground, direction, t);
        return fixture->engine.Evaluate(density[0], density[1])->energy;
    };
    const auto result =
        EvaluateXcTransitionDensity(fixture->engine, fixture->Densities(), Request());
    ASSERT_TRUE(result.has_value()) << result.error().message;
    EXPECT_NEAR(result->linear,
                FirstDifference([&](double t) { return energy(fixture->difference, t); }),
                kBar);
    EXPECT_NEAR(result->quadratic,
                SecondDifference([&](double t) { return energy(fixture->transition, t); }),
                kBar);
    EXPECT_GT(std::abs(result->quadratic), 1e-3);
    EXPECT_EQ(result->thirdDerivativeCalls, result->points);
    EXPECT_EQ(result->gradient.size(), 0);
    EXPECT_EQ(result->groundPotential[0].size(), 0);
}

TEST_P(XcTransitionDensityTest, ThePotentialsAreDerivativesOfTheValue) {
    const auto fixture = MakeFixture(GetParam());
    ASSERT_NE(fixture, nullptr);
    XcTransitionRequest request = Request();
    request.potentials = true;
    const auto result = EvaluateXcTransitionDensity(fixture->engine, fixture->Densities(), request);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    const Eigen::Index n = fixture->ground[0].rows();
    const SpinPair direction{Scattered(n, 7.0, 0.2), Scattered(n, 8.3, 0.2)};
    const auto value = [&](bool ground, double t) {
        const SpinPair moved = Moved(ground ? fixture->ground : fixture->transition, direction, t);
        XcTransitionDensities densities = fixture->Densities();
        (ground ? densities.ground : densities.transition) =
            std::array<const Eigen::MatrixXd*, 2>{&moved[0], &moved[1]};
        const auto at = EvaluateXcTransitionDensity(fixture->engine, densities, Request());
        return at->linear + at->quadratic;
    };
    const auto along = [&](const SpinPair& potential) {
        return potential[0].cwiseProduct(direction[0]).sum() +
               potential[1].cwiseProduct(direction[1]).sum();
    };
    EXPECT_NEAR(along(result->groundPotential),
                FirstDifference([&](double t) { return value(true, t); }),
                kBar);
    EXPECT_NEAR(along(result->transitionPotential),
                FirstDifference([&](double t) { return value(false, t); }),
                kBar);
    EXPECT_TRUE(result->groundPotential[0].isApprox(result->groundPotential[0].transpose()));
}

TEST_P(XcTransitionDensityTest, TheNuclearGradientIsTheDerivativeOfTheGroundStateGradient) {
    const auto fixture = MakeFixture(GetParam());
    ASSERT_NE(fixture, nullptr);
    XcTransitionRequest request = Request();
    request.provider = fixture->provider.get();
    const auto result = EvaluateXcTransitionDensity(fixture->engine, fixture->Densities(), request);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    const auto gradient = [&](const SpinPair& direction, double t) -> Eigen::VectorXd {
        const SpinPair density = Moved(fixture->ground, direction, t);
        return EvaluateXcGradient(fixture->engine,
                                  density[0],
                                  density[1],
                                  *fixture->provider,
                                  XcIntegrationThresholds{1e-15, kKeepAllShells},
                                  {})
            ->gradient;
    };
    const Eigen::VectorXd expected =
        FirstDifference([&](double t) { return gradient(fixture->difference, t); }) +
        SecondDifference([&](double t) { return gradient(fixture->transition, t); });
    EXPECT_LT((result->gradient - expected).cwiseAbs().maxCoeff(), 10.0 * kBar);
    // The motion of the weights is no small part, so its loss would be seen.
    EXPECT_GT(result->weightGradient.cwiseAbs().maxCoeff(), 1e-3);

    // The whole molecule feels no force.
    for (Eigen::Index axis = 0; axis < 3; ++axis)
    {
        EXPECT_NEAR(result->gradient(axis) + result->gradient(axis + 3) +
                        result->gradient(axis + 6),
                    0.0,
                    1e-10);
    }
}

INSTANTIATE_TEST_SUITE_P(Functionals,
                         XcTransitionDensityTest,
                         ::testing::Values("slater", "pbe", "pbe0", "tpss"));

TEST(XcTransitionDensityRefusalTest, ShapesAsymmetryAndReducedGridsAreRefused) {
    const auto fixture = MakeFixture("slater");
    ASSERT_NE(fixture, nullptr);
    const Eigen::MatrixXd small = Eigen::MatrixXd::Identity(2, 2);
    XcTransitionDensities densities = fixture->Densities();
    densities.difference[1] = &small;
    EXPECT_FALSE(EvaluateXcTransitionDensity(fixture->engine, densities, Request()).has_value());
    Eigen::MatrixXd skewed = fixture->transition[0];
    skewed(0, 1) += 0.1;
    densities = fixture->Densities();
    densities.transition[0] = &skewed;
    EXPECT_FALSE(EvaluateXcTransitionDensity(fixture->engine, densities, Request()).has_value());
    EXPECT_TRUE(CheckXcTransitionTiers(fixture->engine.Functional()).has_value());
}

} // namespace
} // namespace qcx::grid
