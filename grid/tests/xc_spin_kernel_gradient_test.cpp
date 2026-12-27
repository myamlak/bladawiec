// The fixed-density derivative of both unrestricted XC potentials in each
// spin's occupied-virtual and occupied-occupied MO blocks, against displaced-
// geometry potentials:
//   - the spin densities are held fixed in the AO basis while the nuclei move;
//   - each spin's reference MO coefficients contract its own potential, so the
//     comparison is the potential's derivative and not an orbital-relaxation
//     effect;
//   - the two spins carry different occupations and orbital sets, so the cross-
//     spin XC response is exercised rather than a closed-shell copy;
//   - every atom and axis is walked, so no explicit coordinate channel can be
//     left out silently.

#include "h2o_sto3g.hpp"
#include "qcx/grid/geometry_translation.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_gradient.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <excgrid/grid_derivatives.hpp>
#include <excgrid/kernel.hpp>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qcx::grid {
namespace {

constexpr std::size_t kRadialPoints = 20;
constexpr std::size_t kAngularPoints = 50;
constexpr double kScreeningTolerance = -1.0;
constexpr double kFiniteDifferenceStep = 1e-4;
constexpr double kFiniteDifferenceTolerance = 1e-7;

std::string Scientific(double value) {
    char buffer[32];
    std::snprintf(buffer, sizeof(buffer), "%.6e", value);
    return buffer;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): fixed size/angle order.
Eigen::MatrixXd RotationMatrix(std::size_t size, double startAngle) {
    Eigen::MatrixXd rotation =
        Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(size), static_cast<Eigen::Index>(size));
    double angle = startAngle;

    for (std::size_t left = 0; left < size; ++left)
    {
        for (std::size_t right = left + 1; right < size; ++right)
        {
            const double cosine = std::cos(angle);
            const double sine = std::sin(angle);
            angle += 0.37;

            for (std::size_t row = 0; row < size; ++row)
            {
                const double first =
                    rotation(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(left));
                const double second =
                    rotation(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(right));
                rotation(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(left)) =
                    cosine * first - sine * second;
                rotation(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(right)) =
                    sine * first + cosine * second;
            }
        }
    }

    return rotation;
}

std::optional<qcx::molecule::Molecule> DisplacedMolecule(const qcx::molecule::Molecule& reference,
                                                         std::size_t atom,
                                                         std::size_t axis,
                                                         double delta) {
    const std::size_t atomCount = reference.AtomCount();
    auto coordinates = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({atomCount, 3});

    if (!coordinates.has_value())
    {
        return std::nullopt;
    }

    for (std::size_t row = 0; row < atomCount; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            (*coordinates)(row, column) = reference.CoordinatesBohr()(row, column);
        }
    }

    (*coordinates)(atom, axis) += delta;
    coordinates->MarkHostDirty();

    auto displaced = qcx::molecule::Molecule::Create(
        reference.Atoms(), std::move(*coordinates), reference.Charge(), reference.Multiplicity());

    if (!displaced.has_value())
    {
        return std::nullopt;
    }

    if (displaced->AtomCount() != atomCount)
    {
        return std::nullopt;
    }

    for (std::size_t index = 0; index < atomCount; ++index)
    {
        if (displaced->Atoms()[index].atomicNumber != reference.Atoms()[index].atomicNumber)
        {
            return std::nullopt;
        }
    }

    return std::move(*displaced);
}

struct SpinGradientFixture {
    qcx::molecule::Molecule molecule;
    qcx::basisset::BasisSet basis;
    XcGridSettings settings;
    std::string functionalName;
    XcGridEngine engine;
    std::unique_ptr<excgrid::GridDerivativeProvider> provider;
    Eigen::MatrixXd alphaOrbitals;
    Eigen::MatrixXd betaOrbitals;
    Eigen::MatrixXd alphaDensity;
    Eigen::MatrixXd betaDensity;
    std::size_t numOccupiedAlpha = 0;
    std::size_t numVirtualAlpha = 0;
    std::size_t numOccupiedBeta = 0;
    std::size_t numVirtualBeta = 0;
};

std::optional<SpinGradientFixture> MakeSpinGradientFixture(std::string_view functionalName) {
    auto basis = qcx::testing::MakeH2oSto3gBasis();

    if (!basis.has_value())
    {
        return std::nullopt;
    }

    auto molecule = qcx::testing::MakeH2oSto3g();

    if (!molecule.has_value())
    {
        return std::nullopt;
    }

    XcGridSettings settings;
    settings.radialPoints = kRadialPoints;
    settings.angularPoints = kAngularPoints;
    settings.blockTarget = 256;

    auto engine = XcGridEngine::Create(*molecule, *basis, functionalName, settings);

    if (!engine.has_value())
    {
        return std::nullopt;
    }

    auto geometry = ToExcgridGeometry(*molecule);

    if (!geometry.has_value())
    {
        return std::nullopt;
    }

    auto provider = excgrid::CreateGridDerivativeProvider(*geometry, ToExcgridParams(settings));

    if (!provider.has_value())
    {
        return std::nullopt;
    }

    const std::size_t aoCount = engine->Evaluator().AOCount();
    const std::size_t numOccupiedAlpha = static_cast<std::size_t>(molecule->ElectronCount()) / 2;
    const std::size_t numVirtualAlpha = aoCount - numOccupiedAlpha;
    const std::size_t numOccupiedBeta = numOccupiedAlpha - 1;
    const std::size_t numVirtualBeta = aoCount - numOccupiedBeta;
    Eigen::MatrixXd alphaOrbitals = RotationMatrix(aoCount, 0.4);
    Eigen::MatrixXd betaOrbitals = RotationMatrix(aoCount, 0.9);
    const Eigen::MatrixXd alphaOccupied =
        alphaOrbitals.leftCols(static_cast<Eigen::Index>(numOccupiedAlpha));
    const Eigen::MatrixXd betaOccupied =
        betaOrbitals.leftCols(static_cast<Eigen::Index>(numOccupiedBeta));
    const Eigen::MatrixXd alphaDensity = alphaOccupied * alphaOccupied.transpose();
    const Eigen::MatrixXd betaDensity = betaOccupied * betaOccupied.transpose();

    return SpinGradientFixture{std::move(*molecule),
                               std::move(*basis),
                               settings,
                               std::string(functionalName),
                               std::move(*engine),
                               std::move(*provider),
                               std::move(alphaOrbitals),
                               std::move(betaOrbitals),
                               alphaDensity,
                               betaDensity,
                               numOccupiedAlpha,
                               numVirtualAlpha,
                               numOccupiedBeta,
                               numVirtualBeta};
}

struct DisplacedSpinBlocks {
    Eigen::MatrixXd alphaVirtualOccupied;
    Eigen::MatrixXd alphaOccupiedOccupied;
    Eigen::MatrixXd betaVirtualOccupied;
    Eigen::MatrixXd betaOccupiedOccupied;
};

std::optional<DisplacedSpinBlocks> DisplacedBlocks(const SpinGradientFixture& fixture,
                                                   std::size_t atom,
                                                   std::size_t axis,
                                                   double delta) {
    auto displaced = DisplacedMolecule(fixture.molecule, atom, axis, delta);

    if (!displaced.has_value())
    {
        return std::nullopt;
    }

    auto engine =
        XcGridEngine::Create(*displaced, fixture.basis, fixture.functionalName, fixture.settings);

    if (!engine.has_value() || engine->PointCount() != fixture.engine.PointCount())
    {
        return std::nullopt;
    }

    const auto evaluated = engine->Evaluate(fixture.alphaDensity, fixture.betaDensity);

    if (!evaluated.has_value())
    {
        return std::nullopt;
    }

    const Eigen::MatrixXd alphaMo =
        fixture.alphaOrbitals.transpose() * evaluated->potentialAlpha * fixture.alphaOrbitals;
    const Eigen::MatrixXd betaMo =
        fixture.betaOrbitals.transpose() * evaluated->potentialBeta * fixture.betaOrbitals;
    const auto occA = static_cast<Eigen::Index>(fixture.numOccupiedAlpha);
    const auto virA = static_cast<Eigen::Index>(fixture.numVirtualAlpha);
    const auto occB = static_cast<Eigen::Index>(fixture.numOccupiedBeta);
    const auto virB = static_cast<Eigen::Index>(fixture.numVirtualBeta);

    DisplacedSpinBlocks blocks;
    blocks.alphaVirtualOccupied = alphaMo.block(occA, 0, virA, occA);
    blocks.alphaOccupiedOccupied = alphaMo.topLeftCorner(occA, occA);
    blocks.betaVirtualOccupied = betaMo.block(occB, 0, virB, occB);
    blocks.betaOccupiedOccupied = betaMo.topLeftCorner(occB, occB);
    return blocks;
}

std::optional<DisplacedSpinBlocks> NumericalBlocks(const SpinGradientFixture& fixture,
                                                   std::size_t atom,
                                                   std::size_t axis) {
    const double step = kFiniteDifferenceStep;
    const auto plus = DisplacedBlocks(fixture, atom, axis, step);
    const auto minus = DisplacedBlocks(fixture, atom, axis, -step);
    const auto halfPlus = DisplacedBlocks(fixture, atom, axis, 0.5 * step);
    const auto halfMinus = DisplacedBlocks(fixture, atom, axis, -0.5 * step);

    if (!plus.has_value() || !minus.has_value() || !halfPlus.has_value() || !halfMinus.has_value())
    {
        return std::nullopt;
    }

    const auto richardson = [](const Eigen::MatrixXd& p,
                               // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
                               const Eigen::MatrixXd& m,
                               const Eigen::MatrixXd& hp,
                               const Eigen::MatrixXd& hm) -> Eigen::MatrixXd {
        const Eigen::MatrixXd coarse = (p - m) / (2.0 * kFiniteDifferenceStep);
        const Eigen::MatrixXd fine = (hp - hm) / kFiniteDifferenceStep;
        return (4.0 * fine - coarse) / 3.0;
    };
    DisplacedSpinBlocks blocks;
    blocks.alphaVirtualOccupied = richardson(plus->alphaVirtualOccupied,
                                             minus->alphaVirtualOccupied,
                                             halfPlus->alphaVirtualOccupied,
                                             halfMinus->alphaVirtualOccupied);
    blocks.alphaOccupiedOccupied = richardson(plus->alphaOccupiedOccupied,
                                              minus->alphaOccupiedOccupied,
                                              halfPlus->alphaOccupiedOccupied,
                                              halfMinus->alphaOccupiedOccupied);
    blocks.betaVirtualOccupied = richardson(plus->betaVirtualOccupied,
                                            minus->betaVirtualOccupied,
                                            halfPlus->betaVirtualOccupied,
                                            halfMinus->betaVirtualOccupied);
    blocks.betaOccupiedOccupied = richardson(plus->betaOccupiedOccupied,
                                             minus->betaOccupiedOccupied,
                                             halfPlus->betaOccupiedOccupied,
                                             halfMinus->betaOccupiedOccupied);
    return blocks;
}

void CheckFunctional(std::string_view name) {
    const auto fixture = MakeSpinGradientFixture(name);
    ASSERT_TRUE(fixture.has_value()) << name;

    const auto blocks = EvaluateXcSpinKernelDerivativeBlock(fixture->engine,
                                                            *fixture->provider,
                                                            fixture->alphaOrbitals,
                                                            fixture->betaOrbitals,
                                                            fixture->alphaDensity,
                                                            fixture->betaDensity,
                                                            fixture->numOccupiedAlpha,
                                                            fixture->numVirtualAlpha,
                                                            fixture->numOccupiedBeta,
                                                            fixture->numVirtualBeta,
                                                            XcKernelSettings{kScreeningTolerance});
    ASSERT_TRUE(blocks.has_value()) << name << ": " << blocks.error().message;
    const std::size_t coordinates = 3 * fixture->molecule.AtomCount();
    ASSERT_EQ(blocks->alphaValues.size(),
              coordinates * fixture->numOccupiedAlpha * fixture->numVirtualAlpha);
    ASSERT_EQ(blocks->alphaOccupiedOccupied.size(),
              coordinates * fixture->numOccupiedAlpha * fixture->numOccupiedAlpha);
    ASSERT_EQ(blocks->betaValues.size(),
              coordinates * fixture->numOccupiedBeta * fixture->numVirtualBeta);
    ASSERT_EQ(blocks->betaOccupiedOccupied.size(),
              coordinates * fixture->numOccupiedBeta * fixture->numOccupiedBeta);

    double maxDeviation = 0.0;

    for (std::size_t atom = 0; atom < fixture->molecule.AtomCount(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            const std::size_t coordinate = 3 * atom + axis;
            const auto numerical = NumericalBlocks(*fixture, atom, axis);
            ASSERT_TRUE(numerical.has_value()) << name << ": displacement " << coordinate;

            for (std::size_t occupied = 0; occupied < fixture->numOccupiedAlpha; ++occupied)
            {
                for (std::size_t virtualOrbital = 0; virtualOrbital < fixture->numVirtualAlpha;
                     ++virtualOrbital)
                {
                    const double value =
                        numerical->alphaVirtualOccupied(static_cast<Eigen::Index>(virtualOrbital),
                                                        static_cast<Eigen::Index>(occupied));
                    maxDeviation = std::max(
                        maxDeviation,
                        std::abs(value - blocks->AlphaAt(coordinate, occupied, virtualOrbital)));
                }

                for (std::size_t column = 0; column < fixture->numOccupiedAlpha; ++column)
                {
                    const double value = numerical->alphaOccupiedOccupied(
                        static_cast<Eigen::Index>(occupied), static_cast<Eigen::Index>(column));
                    maxDeviation = std::max(maxDeviation,
                                            std::abs(value - blocks->AlphaOccupiedOccupiedAt(
                                                                 coordinate, occupied, column)));
                }
            }

            for (std::size_t occupied = 0; occupied < fixture->numOccupiedBeta; ++occupied)
            {
                for (std::size_t virtualOrbital = 0; virtualOrbital < fixture->numVirtualBeta;
                     ++virtualOrbital)
                {
                    const double value =
                        numerical->betaVirtualOccupied(static_cast<Eigen::Index>(virtualOrbital),
                                                       static_cast<Eigen::Index>(occupied));
                    maxDeviation = std::max(
                        maxDeviation,
                        std::abs(value - blocks->BetaAt(coordinate, occupied, virtualOrbital)));
                }

                for (std::size_t column = 0; column < fixture->numOccupiedBeta; ++column)
                {
                    const double value = numerical->betaOccupiedOccupied(
                        static_cast<Eigen::Index>(occupied), static_cast<Eigen::Index>(column));
                    maxDeviation = std::max(maxDeviation,
                                            std::abs(value - blocks->BetaOccupiedOccupiedAt(
                                                                 coordinate, occupied, column)));
                }
            }
        }
    }

    ::testing::Test::RecordProperty(std::string(name) + " spin agreement (max deviation)",
                                    Scientific(maxDeviation));
    EXPECT_LT(maxDeviation, kFiniteDifferenceTolerance)
        << name << ": a spin potential derivative disagrees with the displaced potential";
}

TEST(XcSpinKernelGradientTest, TheBlocksMatchTheDisplacedSpinPotentialsForPbe) {
    CheckFunctional("pbe");
}

TEST(XcSpinKernelGradientTest, AShapeMismatchIsRefused) {
    const auto fixture = MakeSpinGradientFixture("pbe");
    ASSERT_TRUE(fixture.has_value());
    const Eigen::MatrixXd shortAlpha =
        fixture->alphaOrbitals.leftCols(static_cast<Eigen::Index>(fixture->numOccupiedAlpha));

    const auto blocks = EvaluateXcSpinKernelDerivativeBlock(fixture->engine,
                                                            *fixture->provider,
                                                            shortAlpha,
                                                            fixture->betaOrbitals,
                                                            fixture->alphaDensity,
                                                            fixture->betaDensity,
                                                            fixture->numOccupiedAlpha,
                                                            fixture->numVirtualAlpha,
                                                            fixture->numOccupiedBeta,
                                                            fixture->numVirtualBeta);
    ASSERT_FALSE(blocks.has_value());
    EXPECT_EQ(blocks.error().code, qcx::ErrorCode::kInvalidArgument);
}

} // namespace
} // namespace qcx::grid
