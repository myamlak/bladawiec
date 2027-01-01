// VPT2/GVPT2 build-free synthetic kernels: Morse force constants, no-resonance
// equivalence, finite-difference step behaviour, Coriolis-drop control,
// thermochemistry ZPE substitution and the named refusals.

#include "internal/vibrations.hpp"
#include "qcx/driver/refusals.hpp"
#include "qcx/io/result_json.hpp"
#include "qcx/io/run_input.hpp"
#include "qcx/molecule/harmonic.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <optional>
#include <procrustics/harmonic.hpp>
#include <procrustics/status.hpp>
#include <procrustics/vpt2.hpp>
#include <string>
#include <utility>
#include <vector>

namespace {

using qcx::molecule::Atom;
using qcx::molecule::Molecule;
using Tensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

qcx::Result<Molecule> MakeWater() {
    auto coordinates = Tensor2::Create({3, 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    (*coordinates)(0, 0) = 0.0;
    (*coordinates)(0, 1) = 0.0;
    (*coordinates)(0, 2) = 0.0;
    (*coordinates)(1, 0) = 1.430428808474167;
    (*coordinates)(1, 1) = 1.107157044080814;
    (*coordinates)(1, 2) = 0.0;
    (*coordinates)(2, 0) = -1.430428808474167;
    (*coordinates)(2, 1) = 1.107157044080814;
    (*coordinates)(2, 2) = 0.0;
    coordinates->MarkHostDirty();

    return Molecule::Create(std::vector<Atom>{{"O", 8, 0.0}, {"H", 1, 0.0}, {"H", 1, 0.0}},
                            std::move(*coordinates),
                            0,
                            1);
}

qcx::Result<Molecule> MakeHydrogen() {
    auto coordinates = Tensor2::Create({2, 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    (*coordinates)(0, 0) = 0.0;
    (*coordinates)(0, 1) = 0.0;
    (*coordinates)(0, 2) = 0.0;
    (*coordinates)(1, 0) = 0.0;
    (*coordinates)(1, 1) = 0.0;
    (*coordinates)(1, 2) = 1.4;
    coordinates->MarkHostDirty();

    return Molecule::Create(
        std::vector<Atom>{{"H", 1, 0.0}, {"H", 1, 0.0}}, std::move(*coordinates), 0, 1);
}

qcx::Result<Molecule> MakeSixHydrogens() {
    auto coordinates = Tensor2::Create({6, 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    for (int atom = 0; atom < 6; ++atom)
    {
        (*coordinates)(atom, 0) = 0.7 * static_cast<double>(atom);
        (*coordinates)(atom, 1) = 0.1 * static_cast<double>(atom * atom);
        (*coordinates)(atom, 2) = 0.05 * static_cast<double>(atom);
    }

    coordinates->MarkHostDirty();

    return Molecule::Create(std::vector<Atom>{{"H", 1, 0.0},
                                              {"H", 1, 0.0},
                                              {"H", 1, 0.0},
                                              {"H", 1, 0.0},
                                              {"H", 1, 0.0},
                                              {"H", 1, 0.0}},
                            std::move(*coordinates),
                            0,
                            1);
}

qcx::io::RunInput Vpt2Input(qcx::io::RunVpt2Mode mode = qcx::io::RunVpt2Mode::kDvpt2,
                            double step = 0.4) {
    qcx::io::RunInput input;
    qcx::io::RunVpt2Input vpt2;
    vpt2.mode = mode;
    vpt2.step = step;
    input.vpt2 = vpt2;
    return input;
}

Eigen::MatrixXd DiagonalMassHessian(const Molecule& molecule, bool distinct) {
    const auto& atoms = molecule.Atoms();
    const auto dimension = static_cast<Eigen::Index>(3U * atoms.size());
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(dimension, dimension);

    for (std::size_t atom = 0; atom < atoms.size(); ++atom)
    {
        const double massElectron =
            atoms[atom].isotopicMass * qcx::molecule::kAtomicMassUnitToElectronMass;

        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            const auto index = static_cast<Eigen::Index>(3U * atom + direction);
            const double factor =
                distinct ? 0.0004 * (1.0 + 0.5 * static_cast<double>(index)) : 0.0004;
            hessian(index, index) = factor * massElectron;
        }
    }

    return hessian;
}

void ExpectRelative(double actual, double expected, double tolerance) {
    EXPECT_LE(std::abs(actual - expected), tolerance * std::abs(expected))
        << "actual " << actual << " expected " << expected;
}

struct MorseParameters {
    double dissociation = 0.1744;
    double range = 1.028;
    double equilibrium = 1.4;
};

Eigen::MatrixXd MorsePolynomialHessian(const Eigen::MatrixXd& coordinates,
                                       const MorseParameters& morse) {
    const double r = (coordinates.row(1) - coordinates.row(0)).norm();
    const double x = r - morse.equilibrium;
    const double a = morse.range;
    const double d2 = 2.0 * morse.dissociation * a * a * (1.0 - 3.0 * a * x + 3.5 * a * a * x * x);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(6, 6);
    hessian(2, 2) = d2;
    hessian(5, 5) = d2;
    hessian(2, 5) = -d2;
    hessian(5, 2) = -d2;
    return hessian;
}

qcx::driver::internal::HessianEvaluation MorsePolynomialEvaluation(
    const Eigen::MatrixXd& coordinates, const MorseParameters& morse) {
    const double r = (coordinates.row(1) - coordinates.row(0)).norm();
    const double x = r - morse.equilibrium;
    const double a = morse.range;
    const double z = a * x;
    const double energy = morse.dissociation * (z * z - z * z * z + (7.0 / 12.0) * z * z * z * z);
    return qcx::driver::internal::HessianEvaluation{energy,
                                                    MorsePolynomialHessian(coordinates, morse)};
}

qcx::driver::internal::HessianEvaluation MorseExactEvaluation(const Eigen::MatrixXd& coordinates,
                                                              const MorseParameters& morse) {
    const Eigen::Vector3d vector = (coordinates.row(1) - coordinates.row(0)).transpose();
    const double r = vector.norm();
    const Eigen::Vector3d direction = vector / r;
    const double x = r - morse.equilibrium;
    const double a = morse.range;
    const double y = std::exp(-a * x);
    const double energy = morse.dissociation * (1.0 - y) * (1.0 - y);
    const double dV = 2.0 * morse.dissociation * a * y * (1.0 - y);
    const double d2V = 2.0 * morse.dissociation * a * a * y * (2.0 * y - 1.0);
    const Eigen::Matrix3d block =
        d2V * direction * direction.transpose() +
        (dV / r) * (Eigen::Matrix3d::Identity() - direction * direction.transpose());
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(6, 6);
    hessian.block<3, 3>(0, 0) = block;
    hessian.block<3, 3>(3, 3) = block;
    hessian.block<3, 3>(0, 3) = -block;
    hessian.block<3, 3>(3, 0) = -block;
    return qcx::driver::internal::HessianEvaluation{energy, hessian};
}

double MorseExpectedFundamental(double omegaCm, double range, double reducedMassMe) {
    const double anharmonicityCm =
        qcx::molecule::kWavenumbersPerHartree * (range * range / (2.0 * reducedMassMe));
    return omegaCm - 2.0 * anharmonicityCm;
}

TEST(Vpt2, MorseAnalyticForceConstantsMatchMorseFundamental) {
    auto molecule = MakeHydrogen();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto geometry = qcx::molecule::ComputeMolecularGeometry(
        *molecule, qcx::molecule::kDefaultLinearityThreshold);
    ASSERT_TRUE(geometry.has_value()) << geometry.error().message;
    MorseParameters morse;
    const Eigen::MatrixXd centre = MorsePolynomialHessian(geometry->coordinatesBohr, morse);
    const double reducedMassMe =
        (geometry->masses[0] * geometry->masses[1] / (geometry->masses[0] + geometry->masses[1])) *
        qcx::molecule::kAtomicMassUnitToElectronMass;

    qcx::io::RunInput input = Vpt2Input();
    input.frequencies = qcx::io::RunFrequenciesInput{};
    const auto evaluator = [morse](const Eigen::MatrixXd& coordinates) {
        return qcx::Result<qcx::driver::internal::HessianEvaluation>{
            MorsePolynomialEvaluation(coordinates, morse)};
    };
    auto results = qcx::driver::internal::ComputeVibrationalResults(
        *molecule, centre, 0.0, input, evaluator, 0.0);
    ASSERT_TRUE(results.has_value()) << results.error().message;
    ASSERT_TRUE(results->frequencies.has_value());
    ASSERT_TRUE(results->vpt2.has_value());
    ASSERT_EQ(results->vpt2->fundamentalsCm.size(), 1U);
    EXPECT_EQ(results->vpt2->displacedHessianCalls, 2U);
    EXPECT_EQ(results->vpt2->totalHessianCalls, 3U);
    EXPECT_TRUE(results->vpt2->resonances.empty());
    EXPECT_DOUBLE_EQ(results->vpt2->fundamentalsCm[0], results->vpt2->fundamentalsDeperturbedCm[0]);
    const double expected =
        MorseExpectedFundamental(results->frequencies->harmonicCm[0], morse.range, reducedMassMe);
    ExpectRelative(results->vpt2->fundamentalsCm[0], expected, 1.0e-8);
}

TEST(Vpt2, MorseStepHalvingConverges) {
    auto molecule = MakeHydrogen();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto geometry = qcx::molecule::ComputeMolecularGeometry(
        *molecule, qcx::molecule::kDefaultLinearityThreshold);
    ASSERT_TRUE(geometry.has_value()) << geometry.error().message;
    MorseParameters morse;
    const Eigen::MatrixXd centre = MorseExactEvaluation(geometry->coordinatesBohr, morse).hessian;
    const double reducedMassMe =
        (geometry->masses[0] * geometry->masses[1] / (geometry->masses[0] + geometry->masses[1])) *
        qcx::molecule::kAtomicMassUnitToElectronMass;
    const auto evaluator = [morse](const Eigen::MatrixXd& coordinates) {
        return qcx::Result<qcx::driver::internal::HessianEvaluation>{
            MorseExactEvaluation(coordinates, morse)};
    };

    const auto run = [&](double step) {
        qcx::io::RunInput input = Vpt2Input(qcx::io::RunVpt2Mode::kDvpt2, step);
        input.frequencies = qcx::io::RunFrequenciesInput{};
        return qcx::driver::internal::ComputeVibrationalResults(
            *molecule, centre, 0.0, input, evaluator, 0.0);
    };
    auto coarse = run(0.4);
    auto fine = run(0.2);
    ASSERT_TRUE(coarse.has_value()) << coarse.error().message;
    ASSERT_TRUE(fine.has_value()) << fine.error().message;
    ASSERT_TRUE(coarse->vpt2.has_value());
    ASSERT_TRUE(fine->vpt2.has_value());
    ASSERT_TRUE(coarse->frequencies.has_value());
    const double expected =
        MorseExpectedFundamental(coarse->frequencies->harmonicCm[0], morse.range, reducedMassMe);
    const double coarseError = std::abs(coarse->vpt2->fundamentalsCm[0] - expected);
    const double fineError = std::abs(fine->vpt2->fundamentalsCm[0] - expected);
    EXPECT_LE(fineError, coarseError + 1.0e-9);
    EXPECT_LE(std::abs(coarse->vpt2->fundamentalsCm[0] - fine->vpt2->fundamentalsCm[0]), 5.0);
}

TEST(Vpt2, NoResonanceGvpt2EqualsDvpt2Exactly) {
    auto molecule = MakeWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const Eigen::MatrixXd hessian = DiagonalMassHessian(*molecule, true);
    const auto evaluator = [hessian](const Eigen::MatrixXd&) {
        return qcx::Result<qcx::driver::internal::HessianEvaluation>{
            qcx::driver::internal::HessianEvaluation{0.0, hessian}};
    };

    auto dvInput = Vpt2Input(qcx::io::RunVpt2Mode::kDvpt2);
    auto gvInput = Vpt2Input(qcx::io::RunVpt2Mode::kGvpt2);
    dvInput.vpt2->includeDarlingDennison = false;
    gvInput.vpt2->includeDarlingDennison = false;
    auto dv = qcx::driver::internal::ComputeVibrationalResults(
        *molecule, hessian, 0.0, dvInput, evaluator, 0.0);
    auto gv = qcx::driver::internal::ComputeVibrationalResults(
        *molecule, hessian, 0.0, gvInput, evaluator, 0.0);
    ASSERT_TRUE(dv.has_value()) << dv.error().message;
    ASSERT_TRUE(gv.has_value()) << gv.error().message;
    ASSERT_TRUE(dv->vpt2.has_value());
    ASSERT_TRUE(gv->vpt2.has_value());
    ASSERT_EQ(dv->vpt2->fundamentalsCm.size(), 3U);
    EXPECT_TRUE(dv->vpt2->resonances.empty());
    EXPECT_TRUE(gv->vpt2->resonances.empty());

    for (std::size_t index = 0; index < 3; ++index)
    {
        EXPECT_NEAR(dv->vpt2->fundamentalsCm[index], gv->vpt2->fundamentalsCm[index], 1.0e-12);
        EXPECT_NEAR(dv->vpt2->overtonesCm[index], gv->vpt2->overtonesCm[index], 1.0e-12);
    }

    EXPECT_EQ(dv->vpt2->fundamentalsCm, gv->vpt2->fundamentalsCm);
}

TEST(Vpt2, CoriolisDropControlChangesFundamentals) {
    procrustics::HarmonicData harmonic;
    harmonic.atomCount = 1;
    harmonic.totalMass = 1.0;
    harmonic.linear = false;
    harmonic.vibrationalModeCount = 2;
    harmonic.frequencies = {1000.0, 2000.0};
    harmonic.frequenciesHartree = {1000.0 / qcx::molecule::kWavenumbersPerHartree,
                                   2000.0 / qcx::molecule::kWavenumbersPerHartree};
    harmonic.eigenvalues = {0.001, 0.004};
    harmonic.imaginary = {false, false};
    // One atom, two modes along x and y: the z-axis Coriolis constant
    // zeta_z(0,1) = -1 is computed by ComputeVpt2 from these mode vectors.
    harmonic.normalModes = {1.0, 0.0, 0.0, 1.0, 0.0, 0.0};
    harmonic.principalMoments = {1.0, 2.0, 3.0};
    harmonic.principalAxes = {{{1.0, 0.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 1.0}}};
    harmonic.rotationalConstants = {30.0, 20.0, 30.0};
    harmonic.zeroPointEnergy = 0.0;

    procrustics::CubicQuarticResult forceConstants;
    forceConstants.modeCount = 2;
    forceConstants.cubic.assign(8, 0.0);
    forceConstants.quartic.assign(4, 0.0);
    forceConstants.quarticSemiDiagonal.assign(8, 0.0);

    procrustics::Vpt2Options options;
    const auto full = procrustics::ComputeVpt2(harmonic, forceConstants, options);
    ASSERT_EQ(full.status, procrustics::Status::kOk) << full.message;
    auto withoutCoriolis = harmonic;
    std::fill(withoutCoriolis.normalModes.begin(), withoutCoriolis.normalModes.end(), 0.0);
    const auto dropped = procrustics::ComputeVpt2(withoutCoriolis, forceConstants, options);
    ASSERT_EQ(dropped.status, procrustics::Status::kOk) << dropped.message;
    double maxShift = 0.0;

    for (std::size_t index = 0; index < full.fundamentals.size(); ++index)
    {
        maxShift =
            std::max(maxShift, std::abs(full.fundamentals[index] - dropped.fundamentals[index]));
    }

    EXPECT_GT(maxShift, 1.0);
}

TEST(Vpt2, ThermochemistryUsesAnharmonicZeroPointEnergy) {
    auto molecule = MakeWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const Eigen::MatrixXd hessian = DiagonalMassHessian(*molecule, true);
    const auto evaluator = [hessian](const Eigen::MatrixXd&) {
        return qcx::Result<qcx::driver::internal::HessianEvaluation>{
            qcx::driver::internal::HessianEvaluation{0.0, hessian}};
    };

    qcx::io::RunInput harmonicInput;
    harmonicInput.thermochemistry = qcx::io::RunThermochemistryInput{};
    auto harmonic = qcx::driver::internal::ComputeVibrationalResults(
        *molecule, hessian, -76.0, harmonicInput, evaluator, 0.0);
    ASSERT_TRUE(harmonic.has_value()) << harmonic.error().message;
    ASSERT_TRUE(harmonic->thermochemistry.has_value());

    qcx::io::RunInput anharmonicInput = harmonicInput;
    anharmonicInput.vpt2 = qcx::io::RunVpt2Input{};
    auto anharmonic = qcx::driver::internal::ComputeVibrationalResults(
        *molecule, hessian, -76.0, anharmonicInput, evaluator, 0.0);
    ASSERT_TRUE(anharmonic.has_value()) << anharmonic.error().message;
    ASSERT_TRUE(anharmonic->vpt2.has_value());
    ASSERT_TRUE(anharmonic->thermochemistry.has_value());

    const auto& harmonicBlock = *harmonic->thermochemistry;
    const auto& block = *anharmonic->thermochemistry;
    const double delta = anharmonic->vpt2->zeroPointEnergyAnharmonicHartree -
                         harmonicBlock.zeroPointEnergyHarmonicHartree;
    EXPECT_NEAR(block.zeroPointEnergyHarmonicHartree,
                harmonicBlock.zeroPointEnergyHarmonicHartree,
                1.0e-15);
    EXPECT_NEAR(block.zeroPointEnergyUsedHartree,
                anharmonic->vpt2->zeroPointEnergyAnharmonicHartree,
                1.0e-15);
    EXPECT_NEAR(block.enthalpyHartree - harmonicBlock.enthalpyHartree, delta, 1.0e-12);
    EXPECT_NEAR(block.internalEnergyHartree - harmonicBlock.internalEnergyHartree, delta, 1.0e-12);
    EXPECT_NEAR(
        block.gibbsFreeEnergyHartree - harmonicBlock.gibbsFreeEnergyHartree, delta, 1.0e-12);
    EXPECT_NEAR(block.entropyJPerMolK, harmonicBlock.entropyJPerMolK, 1.0e-10);
    EXPECT_NEAR(block.heatCapacityCvJPerMolK, harmonicBlock.heatCapacityCvJPerMolK, 1.0e-10);
    EXPECT_NEAR(block.heatCapacityCpJPerMolK, harmonicBlock.heatCapacityCpJPerMolK, 1.0e-10);
}

TEST(Vpt2, NamedRefusalsCoverGradientStationaritySizeAndDegeneracy) {
    auto water = MakeWater();
    ASSERT_TRUE(water.has_value()) << water.error().message;
    const Eigen::MatrixXd distinct = DiagonalMassHessian(*water, true);
    const auto constant = [&distinct](const Eigen::MatrixXd&) {
        return qcx::Result<qcx::driver::internal::HessianEvaluation>{
            qcx::driver::internal::HessianEvaluation{0.0, distinct}};
    };
    const qcx::io::RunInput input = Vpt2Input();

    auto missing =
        qcx::driver::internal::ComputeVibrationalResults(*water, distinct, 0.0, input, constant);
    ASSERT_FALSE(missing.has_value());
    EXPECT_EQ(missing.error().id, qcx::driver::refusal::kVibrationCentralGradientMissing.id);

    auto nonstationary = qcx::driver::internal::ComputeVibrationalResults(
        *water, distinct, 0.0, input, constant, 1.0e-4);
    ASSERT_FALSE(nonstationary.has_value());
    EXPECT_EQ(nonstationary.error().id, qcx::driver::refusal::kVibrationNotMinimum.id);

    auto six = MakeSixHydrogens();
    ASSERT_TRUE(six.has_value()) << six.error().message;
    const Eigen::MatrixXd sixHessian = DiagonalMassHessian(*six, true);
    const auto sixConstant = [&sixHessian](const Eigen::MatrixXd&) {
        return qcx::Result<qcx::driver::internal::HessianEvaluation>{
            qcx::driver::internal::HessianEvaluation{0.0, sixHessian}};
    };
    auto tooLarge = qcx::driver::internal::ComputeVibrationalResults(
        *six, sixHessian, 0.0, input, sixConstant, 0.0);
    ASSERT_FALSE(tooLarge.has_value());
    EXPECT_EQ(tooLarge.error().id, qcx::driver::refusal::kVibrationSizeLimit.id);

    const Eigen::MatrixXd degenerate = DiagonalMassHessian(*water, false);
    const auto degenerateConstant = [&degenerate](const Eigen::MatrixXd&) {
        return qcx::Result<qcx::driver::internal::HessianEvaluation>{
            qcx::driver::internal::HessianEvaluation{0.0, degenerate}};
    };
    auto degenerateResult = qcx::driver::internal::ComputeVibrationalResults(
        *water, degenerate, 0.0, input, degenerateConstant, 0.0);
    ASSERT_FALSE(degenerateResult.has_value());
    EXPECT_EQ(degenerateResult.error().id, qcx::driver::refusal::kVibrationDegenerateModes.id);
}

} // namespace
