// The dispersion module's coordinate-Hessian acceptance: each arm's analytic
// Hessian against central finite differences of the module's own gradient
// entry, its symmetry, and the translation sum rule.
//
// The finite-difference reference is EvaluateDispersionGradient called on
// displaced molecules, not a reconstructed expression: the Hessian must be the
// derivative of the gradient the module reports, so any divergence between the
// two entries is exactly what this gate catches.

#include "dispersion_fixture.hpp"
#include "qcx/dispersion/dispersion.hpp"
#include "qcx/grid/geometry_translation.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <vector>

using namespace qcx::dispersion::testing;

namespace {

qcx::Result<qcx::dispersion::ResolvedDispersion> ResolvedWater(
    qcx::dispersion::DispersionForm form) {
    return qcx::dispersion::ResolveDispersion(PresetOptions(form, "b3lyp"), "hf");
}

// The Hessian's finite-difference check: displace each coordinate, evaluate the
// module's gradient entry, and compare the central difference with the analytic
// column. Returns through gtest assertions so a refused displaced geometry
// fails by name.
::testing::AssertionResult HessianMatchesGradientFiniteDifference(
    qcx::dispersion::DispersionForm form, double bar) {
    auto molecule = MakeMolecule(kWater, Flatten(kWater), 0, 1);

    if (!molecule.has_value())
    {
        return ::testing::AssertionFailure() << molecule.error().message;
    }

    auto resolved = ResolvedWater(form);

    if (!resolved.has_value())
    {
        return ::testing::AssertionFailure() << resolved.error().message;
    }

    auto analytic = qcx::dispersion::EvaluateDispersionHessian(*molecule, *resolved);

    if (!analytic.has_value())
    {
        return ::testing::AssertionFailure() << analytic.error().message;
    }

    auto energy = qcx::dispersion::EvaluateDispersion(*molecule, *resolved);

    if (!energy.has_value())
    {
        return ::testing::AssertionFailure() << energy.error().message;
    }

    const auto dimension = static_cast<Eigen::Index>(3 * molecule->AtomCount());

    if (analytic->hessian.rows() != dimension || analytic->hessian.cols() != dimension)
    {
        return ::testing::AssertionFailure() << "the Hessian's shape is not 3N x 3N";
    }

    if (analytic->energy != *energy)
    {
        return ::testing::AssertionFailure() << "the Hessian entry's energy is not the energy "
                                                "entry's number";
    }

    const std::vector<FixtureAtom> canonical = CanonicalAtoms(*molecule);
    const Eigen::VectorXd coordinates = CanonicalCoordinates(*molecule);
    constexpr double kStep = 1e-5;

    for (Eigen::Index coordinate = 0; coordinate < coordinates.size(); ++coordinate)
    {
        Eigen::VectorXd plus = coordinates;
        Eigen::VectorXd minus = coordinates;
        plus(coordinate) += kStep;
        minus(coordinate) -= kStep;

        auto plusMolecule = MakeMolecule(canonical, plus, 0, 1);
        auto minusMolecule = MakeMolecule(canonical, minus, 0, 1);

        if (!plusMolecule.has_value() || !minusMolecule.has_value())
        {
            return ::testing::AssertionFailure() << "a displaced geometry was refused";
        }

        auto plusGradient = qcx::dispersion::EvaluateDispersionGradient(*plusMolecule, *resolved);
        auto minusGradient = qcx::dispersion::EvaluateDispersionGradient(*minusMolecule, *resolved);

        if (!plusGradient.has_value() || !minusGradient.has_value())
        {
            return ::testing::AssertionFailure() << "a displaced gradient was refused";
        }

        const Eigen::VectorXd finiteDifference =
            (plusGradient->gradient - minusGradient->gradient) / (2.0 * kStep);

        for (Eigen::Index component = 0; component < dimension; ++component)
        {
            if (std::abs(analytic->hessian(component, coordinate) - finiteDifference(component)) >
                bar)
            {
                return ::testing::AssertionFailure()
                       << "component " << component << ", coordinate " << coordinate
                       << ": analytic " << analytic->hessian(component, coordinate)
                       << " vs finite difference " << finiteDifference(component);
            }
        }
    }

    return ::testing::AssertionSuccess();
}

} // namespace

TEST(DispersionHessianTest, D4HessianMatchesFiniteDifferenceOfTheGradient) {
    EXPECT_TRUE(HessianMatchesGradientFiniteDifference(qcx::dispersion::DispersionForm::kD4, 1e-8));
}

TEST(DispersionHessianTest, D3HessianMatchesFiniteDifferenceOfTheGradient) {
    EXPECT_TRUE(HessianMatchesGradientFiniteDifference(qcx::dispersion::DispersionForm::kD3, 1e-8));
}

TEST(DispersionHessianTest, TheD4HessianIsSymmetric) {
    auto molecule = MakeMolecule(kWater, Flatten(kWater), 0, 1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    auto resolved = ResolvedWater(qcx::dispersion::DispersionForm::kD4);
    ASSERT_TRUE(resolved.has_value()) << resolved.error().message;

    auto analytic = qcx::dispersion::EvaluateDispersionHessian(*molecule, *resolved);
    ASSERT_TRUE(analytic.has_value()) << analytic.error().message;

    const Eigen::MatrixXd asymmetry = analytic->hessian - analytic->hessian.transpose();
    EXPECT_LT(asymmetry.cwiseAbs().maxCoeff(), 1e-12) << asymmetry;
}

TEST(DispersionHessianTest, TheD4HessianSumsToZeroOverTranslations) {
    auto molecule = MakeMolecule(kWater, Flatten(kWater), 0, 1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    auto resolved = ResolvedWater(qcx::dispersion::DispersionForm::kD4);
    ASSERT_TRUE(resolved.has_value()) << resolved.error().message;

    auto analytic = qcx::dispersion::EvaluateDispersionHessian(*molecule, *resolved);
    ASSERT_TRUE(analytic.has_value()) << analytic.error().message;

    // The correction is translation-invariant, so for every atom the sum of
    // its row of 3x3 blocks over all atoms is the zero matrix.
    const auto atoms = static_cast<Eigen::Index>(molecule->AtomCount());

    for (Eigen::Index atom = 0; atom < atoms; ++atom)
    {
        Eigen::Matrix3d total = Eigen::Matrix3d::Zero();

        for (Eigen::Index other = 0; other < atoms; ++other)
        {
            total += analytic->hessian.block<3, 3>(3 * atom, 3 * other);
        }

        EXPECT_LT(total.cwiseAbs().maxCoeff(), 1e-10) << "atom " << atom << "\n" << total;
    }
}
