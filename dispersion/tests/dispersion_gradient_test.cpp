// The dispersion module's coordinate-gradient acceptance: the D3 arm's
// analytic gradient against central finite differences of the energy entry,
// the translation sum, and the D4 arm's frozen-charge gradient against central
// finite differences of the same energy expression with its pair coefficients
// held fixed.
//
// The D3 finite-difference reference is EvaluateDispersion itself, not an
// external number: the energy and gradient entries must be the same model at
// the same parameters, so a divergence between them is exactly what this gate
// catches. The D4 reference is the pair list the module differentiates, summed
// with the reference geometry's coefficients - the tier's own definition. A
// difference of the full D4 energy would measure the charge-relaxed derivative
// instead, which is a different derivative and is refused by name. The
// kernel's own suite carries the gradient-versus-displacement and
// external-reference claims; this one carries the consumer's seam.

#include "dispersion_fixture.hpp"
#include "qcx/dispersion/dispersion.hpp"
#include "qcx/grid/geometry_translation.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <vector>

using namespace qcx::dispersion::testing;

TEST(DispersionGradientTest, D3GradientMatchesFiniteDifferenceOfTheEnergyEntry) {
    auto molecule = MakeMolecule(kWater, Flatten(kWater), 0, 1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    auto resolved = qcx::dispersion::ResolveDispersion(
        PresetOptions(qcx::dispersion::DispersionForm::kD3, "b3lyp"), "hf");
    ASSERT_TRUE(resolved.has_value()) << resolved.error().message;

    auto analytic = qcx::dispersion::EvaluateDispersionGradient(*molecule, *resolved);
    ASSERT_TRUE(analytic.has_value()) << analytic.error().message;
    ASSERT_EQ(analytic->gradient.size(), static_cast<Eigen::Index>(3 * molecule->AtomCount()));
    EXPECT_LT(analytic->energy, 0.0);

    // The gradient is indexed by the molecule's atoms, so the finite
    // difference runs over the molecule's own coordinates; the fixture's
    // input order was renumbered by Create.
    const std::vector<FixtureAtom> canonical = CanonicalAtoms(*molecule);
    const Eigen::VectorXd coordinates = CanonicalCoordinates(*molecule);

    // h = 1e-4 Bohr: the central difference's truncation error at h = 1e-3
    // reaches 5.6e-5 on this geometry, above the gate; it is quadratic in h,
    // while the roundoff stays far below 1e-6.
    constexpr double kStep = 1e-4;

    for (Eigen::Index coordinate = 0; coordinate < coordinates.size(); ++coordinate)
    {
        Eigen::VectorXd plus = coordinates;
        Eigen::VectorXd minus = coordinates;
        plus(coordinate) += kStep;
        minus(coordinate) -= kStep;

        auto plusMolecule = MakeMolecule(canonical, plus, 0, 1);
        ASSERT_TRUE(plusMolecule.has_value()) << plusMolecule.error().message;
        auto minusMolecule = MakeMolecule(canonical, minus, 0, 1);
        ASSERT_TRUE(minusMolecule.has_value()) << minusMolecule.error().message;

        // The displaced frame must still be canonical: if Create renumbered
        // it, the analytic slot and the displaced row would be different
        // atoms and the comparison would be meaningless.
        const auto row = static_cast<std::size_t>(coordinate) / 3;
        const auto column = static_cast<std::size_t>(coordinate) % 3;
        ASSERT_EQ(plusMolecule->CoordinatesBohr()(row, column), plus(coordinate));
        ASSERT_EQ(minusMolecule->CoordinatesBohr()(row, column), minus(coordinate));

        auto plusEnergy = qcx::dispersion::EvaluateDispersion(*plusMolecule, *resolved);
        ASSERT_TRUE(plusEnergy.has_value()) << plusEnergy.error().message;
        auto minusEnergy = qcx::dispersion::EvaluateDispersion(*minusMolecule, *resolved);
        ASSERT_TRUE(minusEnergy.has_value()) << minusEnergy.error().message;

        const double finiteDifference = (*plusEnergy - *minusEnergy) / (2.0 * kStep);
        EXPECT_NEAR(analytic->gradient(coordinate), finiteDifference, 1e-6)
            << "coordinate " << coordinate;
    }
}

TEST(DispersionGradientTest, TheGradientEntryReportsTheEnergyEntrysOwnNumber) {
    const Eigen::VectorXd coordinates = Flatten(kWater);
    auto molecule = MakeMolecule(kWater, coordinates, 0, 1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    auto resolved = qcx::dispersion::ResolveDispersion(
        PresetOptions(qcx::dispersion::DispersionForm::kD3, "b3lyp"), "hf");
    ASSERT_TRUE(resolved.has_value()) << resolved.error().message;

    auto energy = qcx::dispersion::EvaluateDispersion(*molecule, *resolved);
    ASSERT_TRUE(energy.has_value()) << energy.error().message;
    auto gradient = qcx::dispersion::EvaluateDispersionGradient(*molecule, *resolved);
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;

    EXPECT_DOUBLE_EQ(gradient->energy, *energy);
}

TEST(DispersionGradientTest, TheAnalyticGradientSumsToZeroOverTheAtoms) {
    const Eigen::VectorXd coordinates = Flatten(kWater);
    auto molecule = MakeMolecule(kWater, coordinates, 0, 1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    auto resolved = qcx::dispersion::ResolveDispersion(
        PresetOptions(qcx::dispersion::DispersionForm::kD3, "b3lyp"), "hf");
    ASSERT_TRUE(resolved.has_value()) << resolved.error().message;

    auto gradient = qcx::dispersion::EvaluateDispersionGradient(*molecule, *resolved);
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;

    // The correction depends on interatomic distances alone, so the sum of
    // the per-atom derivatives is the derivative of a translation and
    // vanishes.
    Eigen::Vector3d total = Eigen::Vector3d::Zero();

    for (std::size_t atom = 0; atom < std::size(kWater); ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            total(static_cast<Eigen::Index>(direction)) +=
                gradient->gradient(static_cast<Eigen::Index>(3 * atom + direction));
        }
    }

    EXPECT_LT(total.cwiseAbs().maxCoeff(), 1e-10) << total.transpose();
}

// The D4 arm is the charge-relaxed derivative: every geometry dependence of
// the two-body and three-body coefficients is differentiated, through the
// coordination numbers and the EEQ charges. The reference is EvaluateDispersion
// itself, so a divergence between the two entries is exactly what this gate
// catches.
TEST(DispersionGradientTest, D4GradientMatchesFiniteDifferenceOfTheEnergyEntry) {
    const Eigen::VectorXd coordinates = Flatten(kWater);
    auto molecule = MakeMolecule(kWater, coordinates, 0, 1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    auto resolved = qcx::dispersion::ResolveDispersion(
        PresetOptions(qcx::dispersion::DispersionForm::kD4, "b3lyp"), "hf");
    ASSERT_TRUE(resolved.has_value()) << resolved.error().message;

    auto analytic = qcx::dispersion::EvaluateDispersionGradient(*molecule, *resolved);
    ASSERT_TRUE(analytic.has_value()) << analytic.error().message;
    ASSERT_EQ(analytic->gradient.size(), static_cast<Eigen::Index>(3 * molecule->AtomCount()));
    EXPECT_LT(analytic->energy, 0.0);

    // The gradient entry reports the energy entry's own number: one model.
    auto energy = qcx::dispersion::EvaluateDispersion(*molecule, *resolved);
    ASSERT_TRUE(energy.has_value()) << energy.error().message;
    EXPECT_EQ(analytic->energy, *energy);

    const std::vector<FixtureAtom> canonical = CanonicalAtoms(*molecule);
    const Eigen::VectorXd reference = CanonicalCoordinates(*molecule);

    // h = 1e-4 Bohr, the D3 row's step: the central difference's truncation
    // error is well below the 1e-6 gate at the D4 surface's scale.
    constexpr double kStep = 1e-4;

    for (Eigen::Index coordinate = 0; coordinate < reference.size(); ++coordinate)
    {
        Eigen::VectorXd plus = reference;
        Eigen::VectorXd minus = reference;
        plus(coordinate) += kStep;
        minus(coordinate) -= kStep;

        auto plusMolecule = MakeMolecule(canonical, plus, 0, 1);
        ASSERT_TRUE(plusMolecule.has_value()) << plusMolecule.error().message;
        auto minusMolecule = MakeMolecule(canonical, minus, 0, 1);
        ASSERT_TRUE(minusMolecule.has_value()) << minusMolecule.error().message;

        const auto row = static_cast<std::size_t>(coordinate) / 3;
        const auto column = static_cast<std::size_t>(coordinate) % 3;
        ASSERT_EQ(plusMolecule->CoordinatesBohr()(row, column), plus(coordinate));
        ASSERT_EQ(minusMolecule->CoordinatesBohr()(row, column), minus(coordinate));

        auto plusEnergy = qcx::dispersion::EvaluateDispersion(*plusMolecule, *resolved);
        ASSERT_TRUE(plusEnergy.has_value()) << plusEnergy.error().message;
        auto minusEnergy = qcx::dispersion::EvaluateDispersion(*minusMolecule, *resolved);
        ASSERT_TRUE(minusEnergy.has_value()) << minusEnergy.error().message;

        const double finiteDifference = (*plusEnergy - *minusEnergy) / (2.0 * kStep);
        EXPECT_NEAR(analytic->gradient(coordinate), finiteDifference, 1e-6)
            << "coordinate " << coordinate;
    }
}

TEST(DispersionGradientTest, TheD4GradientSumsToZeroOverTheAtoms) {
    const Eigen::VectorXd coordinates = Flatten(kWater);
    auto molecule = MakeMolecule(kWater, coordinates, 0, 1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    auto resolved = qcx::dispersion::ResolveDispersion(
        PresetOptions(qcx::dispersion::DispersionForm::kD4, "b3lyp"), "hf");
    ASSERT_TRUE(resolved.has_value()) << resolved.error().message;

    auto gradient = qcx::dispersion::EvaluateDispersionGradient(*molecule, *resolved);
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;

    // The correction is translation-invariant, so the sum over the atoms is
    // the derivative of a rigid translation and vanishes.
    Eigen::Vector3d total = Eigen::Vector3d::Zero();

    for (std::size_t atom = 0; atom < molecule->AtomCount(); ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            total(static_cast<Eigen::Index>(direction)) +=
                gradient->gradient(static_cast<Eigen::Index>(3 * atom + direction));
        }
    }

    EXPECT_LT(total.cwiseAbs().maxCoeff(), 1e-10) << total.transpose();
}

TEST(DispersionGradientTest, TheD4GradientIsUnchangedByRigidTranslation) {
    const Eigen::VectorXd coordinates = Flatten(kWater);
    auto molecule = MakeMolecule(kWater, coordinates, 0, 1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    auto resolved = qcx::dispersion::ResolveDispersion(
        PresetOptions(qcx::dispersion::DispersionForm::kD4, "b3lyp"), "hf");
    ASSERT_TRUE(resolved.has_value()) << resolved.error().message;

    auto reference = qcx::dispersion::EvaluateDispersionGradient(*molecule, *resolved);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    // A rigid translation moves every coordinate by the same vector: the
    // coefficients and every interatomic distance are unchanged, so the
    // gradient must be unchanged too.
    constexpr std::array<double, 3> kShift{1.7, -2.3, 4.1};
    Eigen::VectorXd shifted = coordinates;

    for (std::size_t atom = 0; atom < std::size(kWater); ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            shifted(static_cast<Eigen::Index>(3 * atom + direction)) += kShift[direction];
        }
    }

    auto shiftedMolecule = MakeMolecule(kWater, shifted, 0, 1);
    ASSERT_TRUE(shiftedMolecule.has_value()) << shiftedMolecule.error().message;

    // The canonical order must be the same on both sides, or the two vectors
    // would be indexed by different atoms.
    ASSERT_EQ(shiftedMolecule->AtomCount(), molecule->AtomCount());

    for (std::size_t atom = 0; atom < molecule->AtomCount(); ++atom)
    {
        ASSERT_EQ(shiftedMolecule->Atoms()[atom].atomicNumber,
                  molecule->Atoms()[atom].atomicNumber);
    }

    auto translated = qcx::dispersion::EvaluateDispersionGradient(*shiftedMolecule, *resolved);
    ASSERT_TRUE(translated.has_value()) << translated.error().message;

    for (Eigen::Index entry = 0; entry < reference->gradient.size(); ++entry)
    {
        EXPECT_NEAR(reference->gradient(entry), translated->gradient(entry), 1e-10)
            << "entry " << entry;
    }
}

TEST(DispersionGradientTest, AChargedD4MoleculeIsEvaluatedAtItsOwnCharge) {
    const Eigen::VectorXd coordinates = Flatten(kWater);
    auto molecule = MakeMolecule(kWater, coordinates, 1, 2);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    auto resolved = qcx::dispersion::ResolveDispersion(
        PresetOptions(qcx::dispersion::DispersionForm::kD4, "b3lyp"), "hf");
    ASSERT_TRUE(resolved.has_value()) << resolved.error().message;

    // The charge-aware kernel evaluates the EEQ model at the molecule's own
    // total charge; the request is no longer refused.
    auto energy = qcx::dispersion::EvaluateDispersion(*molecule, *resolved);
    ASSERT_TRUE(energy.has_value()) << energy.error().message;
    EXPECT_LT(*energy, 0.0);

    auto gradient = qcx::dispersion::EvaluateDispersionGradient(*molecule, *resolved);
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    EXPECT_EQ(gradient->energy, *energy);
}

TEST(DispersionGradientTest, D3RefusesAnElementAboveItsTableOnTheGradientArm) {
    constexpr FixtureAtom kAmericium[] = {{"Am", 95, 0.0, 0.0, 0.0}};
    const Eigen::VectorXd coordinates = Flatten(kAmericium);
    auto molecule = MakeMolecule(kAmericium, coordinates, 0, 2);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    auto resolved = qcx::dispersion::ResolveDispersion(
        PresetOptions(qcx::dispersion::DispersionForm::kD3, "b3lyp"), "hf");
    ASSERT_TRUE(resolved.has_value()) << resolved.error().message;

    auto gradient = qcx::dispersion::EvaluateDispersionGradient(*molecule, *resolved);
    ASSERT_FALSE(gradient.has_value());
    EXPECT_EQ(gradient.error().code, qcx::ErrorCode::kUnimplemented);
}
