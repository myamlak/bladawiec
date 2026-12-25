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
#include <span>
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
    qcx::dispersion::DispersionForm form,
    double bar,
    std::span<const FixtureAtom> atoms = kWater,
    double step = 1e-5) {
    auto molecule = MakeMolecule(atoms, Flatten(atoms), 0, 1);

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
    const double kStep = step;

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

// Caffeine (Angstrom in the source, Bohr here): the canary for the three-body
// coefficient curvature excgrid 0.26.0 restored. Water carries too little of it
// to see; on caffeine the excgrid 0.23.0-0.25.0 Hessian missed the gradient's
// derivative by a step-independent 2.4e-5 Eh/Bohr^2 (measured for the 0.26.1
// pin), while the corrected Hessian meets it at 3.4e-9 at h = 1e-4 and
// shrinks as h^2. Two steps, one bar: a step-independent error fails both.
std::vector<FixtureAtom> CaffeineBohr() {
    constexpr double k = qcx::molecule::kAngstromToBohr;
    const FixtureAtom angstrom[] = {{"C", 6, -3.2668063145, -1.0612383311, 0.0019792586},
                                    {"N", 7, -2.2766003898, -0.0195172936, -0.0013208218},
                                    {"C", 6, -0.9134590858, -0.2019878522, 0.0036747135},
                                    {"C", 6, -0.3724701006, 1.0762202467, 0.0017569102},
                                    {"N", 7, -1.3526586265, 2.0066755645, -0.0051933750},
                                    {"C", 6, -2.4700895686, 1.3111433173, -0.0065911261},
                                    {"H", 1, -3.4434528448, 1.7598589152, -0.0115392456},
                                    {"N", 7, 0.9701620055, 1.2833365802, -0.0008793828},
                                    {"C", 6, 1.8257144377, 0.2028321683, -0.0007168653},
                                    {"O", 8, 3.0278876281, 0.3474912012, -0.0051812078},
                                    {"N", 7, 1.2515027114, -1.0636950051, -0.0008922263},
                                    {"C", 6, -0.1065018202, -1.3842039491, 0.0029991689},
                                    {"O", 8, -0.5015980556, -2.5366534217, 0.0044099955},
                                    {"C", 6, 2.2018357820, -2.1638123093, -0.0037185988},
                                    {"H", 1, 1.6323675079, -3.0900622488, 0.0097444448},
                                    {"H", 1, 2.8244315108, -2.1119787186, -0.8964193499},
                                    {"H", 1, 2.8450781508, -2.0977859157, 0.8731480371},
                                    {"C", 6, 1.5216365707, 2.6211569486, 0.0093869454},
                                    {"H", 1, 0.7306184352, 3.3088549484, -0.2771144995},
                                    {"H", 1, 1.8886888508, 2.8714188674, 1.0060887389},
                                    {"H", 1, 2.3551115434, 2.6687817985, -0.6902763920},
                                    {"H", 1, -2.7510404767, -2.0202634640, -0.0176576390},
                                    {"H", 1, -3.9109098848, -0.9753935259, -0.8744768432},
                                    {"H", 1, -3.8816811438, -0.9984445054, 0.9013764258}};
    std::vector<FixtureAtom> bohr;

    for (const FixtureAtom& atom : angstrom)
    {
        bohr.push_back({atom.symbol, atom.atomicNumber, atom.x * k, atom.y * k, atom.z * k});
    }

    return bohr;
}

} // namespace

TEST(DispersionHessianTest, TheD4CaffeineHessianIsTheGradientsDerivative) {
    const std::vector<FixtureAtom> caffeine = CaffeineBohr();

    for (const double step : {1e-4, 5e-5})
    {
        EXPECT_TRUE(HessianMatchesGradientFiniteDifference(
            qcx::dispersion::DispersionForm::kD4, 1e-8, caffeine, step))
            << "at h = " << step;
    }
}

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
