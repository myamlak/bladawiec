// Harmonic frequencies and thermochemistry: the internal kernel against an
// independent NumPy RRHO reference and the named refusals, plus end-to-end
// driver runs for RHF, RKS, linear and argon fixtures.

#include "internal/vibrations.hpp"
#include "qcx/driver/refusals.hpp"
#include "qcx/driver/run_driver.hpp"
#include "qcx/io/parse_input.hpp"
#include "qcx/io/result_json.hpp"
#include "qcx/io/run_input.hpp"
#include "qcx/io/validate_input.hpp"
#include "qcx/molecule/harmonic.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/symmetry/character_tables.hpp"

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <initializer_list>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using qcx::molecule::Atom;
using qcx::molecule::Molecule;
using Tensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using qcx::symmetry::OperationKind;
using qcx::symmetry::SymmetryAnalysis;
using qcx::symmetry::SymmetryElement;

qcx::Result<Molecule> MakeWater(double secondHydrogenMass = 0.0) {
    auto coordinates = Tensor2::Create({3, 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    // The repository's water/STO-3G geometry: r(OH) = 0.9572 A, angle 104.52
    // deg, in the xy plane (Bohr).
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

    return Molecule::Create(
        std::vector<Atom>{{"O", 8, 0.0}, {"H", 1, secondHydrogenMass}, {"H", 1, 0.0}},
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

// H_ii = eigenvalue * m_i (m_i in electron masses): the mass-weighted
// Hessian is eigenvalue * I before projection, so every vibrational mode has
// the same eigenvalue and frequency sqrt(eigenvalue) Hartree.
Eigen::MatrixXd ScaledMassHessian(const Molecule& molecule, double eigenvalue) {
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
            hessian(index, index) = eigenvalue * massElectron;
        }
    }

    return hessian;
}

double EigenvalueForFrequencyCm(double frequencyCm) {
    const double ratio = frequencyCm / qcx::molecule::kWavenumbersPerHartree;
    return ratio * ratio;
}

qcx::io::RunInput MakeVibrationInput(bool frequencies, bool thermochemistry) {
    qcx::io::RunInput input;

    if (frequencies)
    {
        input.frequencies = qcx::io::RunFrequenciesInput{};
    }

    if (thermochemistry)
    {
        input.thermochemistry = qcx::io::RunThermochemistryInput{};
    }

    return input;
}

SymmetryAnalysis MakeAnalysis(std::initializer_list<SymmetryElement> elements) {
    SymmetryAnalysis analysis{};
    analysis.elements = elements;
    return analysis;
}

SymmetryElement Rotation(int order) {
    return SymmetryElement{OperationKind::kRotation, order, Eigen::Vector3d::Zero()};
}

void ExpectRelative(double actual, double expected, double tolerance) {
    const double scale = std::abs(expected);
    EXPECT_LE(std::abs(actual - expected), tolerance * scale)
        << "actual " << actual << " expected " << expected;
}

std::filesystem::path TempInputPath(std::string_view tag) {
    static int counter = 0;
    return std::filesystem::temp_directory_path() /
           ("qcx-vibrations-" + std::string(tag) + "-" + std::to_string(counter++) + ".toml");
}

qcx::Result<qcx::io::RunInput> ParseFile(const std::filesystem::path& path, std::string_view toml) {
    {
        std::ofstream stream(path, std::ios::out | std::ios::binary | std::ios::trunc);

        if (!stream)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kIOError, "cannot write " + path.string()});
        }

        stream << toml;

        if (!stream)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kIOError, "cannot write " + path.string()});
        }
    }

    return qcx::io::ParseRunInputFile(path);
}

qcx::Result<qcx::driver::RunOutcome> RunFile(const std::filesystem::path& path,
                                             std::string_view toml) {
    auto input = ParseFile(path, toml);
    std::error_code ignored;
    std::filesystem::remove(path, ignored);

    if (!input.has_value())
    {
        return std::unexpected(input.error());
    }

    const auto validation = qcx::io::ValidateInput(*input);

    if (!validation.IsValid())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "validation: " + validation.issues.front()});
    }

    return qcx::driver::RunDriverOutcome(*input);
}

std::string WaterToml(std::string_view methodBody, std::string_view trailing = {}) {
    return std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["H", 0.0, -0.757, -0.469], ["H", 0.0, 0.757, -0.469], ["O", 0.0, 0.0, 0.117]]

[basis]
orbital = "sto-3g"

[method]
)") + std::string(methodBody) +
           R"(
[scf]
energy_tolerance = 1e-10
density_tolerance = 1e-8
)" + std::string(trailing);
}

std::string HydrogenToml(std::string_view methodBody, std::string_view trailing = {}) {
    return std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]

[basis]
orbital = "sto-3g"

[method]
)") + std::string(methodBody) +
           std::string(trailing);
}

constexpr std::string_view kRhfBody = R"(type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"
)";

constexpr std::string_view kRksBody = R"(type = "rks"
functional = "pbe"
fock_builder = "direct"
accuracy = "kNormal"
)";

constexpr std::string_view kUhfBody = R"(type = "uhf"
fock_builder = "direct"
accuracy = "kNormal"
)";

} // namespace

TEST(Vibrations, RotationalSymmetryNumberCountsProperRotations) {
    // C1, C2v, D2h, Td, Oh and Ih representative elements: one plus the order
    // minus one of each maximal proper rotation yields the proper rotational
    // subgroup order.
    const SymmetryAnalysis c1 =
        MakeAnalysis({SymmetryElement{OperationKind::kIdentity, 1, Eigen::Vector3d::Zero()}});
    auto sigma = qcx::driver::internal::RotationalSymmetryNumber(c1);
    ASSERT_TRUE(sigma.has_value());
    EXPECT_EQ(*sigma, 1U);

    const SymmetryAnalysis c2v =
        MakeAnalysis({SymmetryElement{OperationKind::kIdentity, 1, Eigen::Vector3d::Zero()},
                      Rotation(2),
                      SymmetryElement{OperationKind::kSigma, 1, Eigen::Vector3d::UnitX()},
                      SymmetryElement{OperationKind::kSigma, 1, Eigen::Vector3d::UnitY()}});
    sigma = qcx::driver::internal::RotationalSymmetryNumber(c2v);
    ASSERT_TRUE(sigma.has_value());
    EXPECT_EQ(*sigma, 2U);

    SymmetryAnalysis d2h =
        MakeAnalysis({SymmetryElement{OperationKind::kIdentity, 1, Eigen::Vector3d::Zero()},
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      SymmetryElement{OperationKind::kInversion, 1, Eigen::Vector3d::Zero()}});
    sigma = qcx::driver::internal::RotationalSymmetryNumber(d2h);
    ASSERT_TRUE(sigma.has_value());
    EXPECT_EQ(*sigma, 4U);

    SymmetryAnalysis td =
        MakeAnalysis({SymmetryElement{OperationKind::kIdentity, 1, Eigen::Vector3d::Zero()},
                      Rotation(3),
                      Rotation(3),
                      Rotation(3),
                      Rotation(3),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2)});
    sigma = qcx::driver::internal::RotationalSymmetryNumber(td);
    ASSERT_TRUE(sigma.has_value());
    EXPECT_EQ(*sigma, 12U);

    SymmetryAnalysis oh =
        MakeAnalysis({SymmetryElement{OperationKind::kIdentity, 1, Eigen::Vector3d::Zero()},
                      Rotation(4),
                      Rotation(4),
                      Rotation(4),
                      Rotation(3),
                      Rotation(3),
                      Rotation(3),
                      Rotation(3),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2)});
    sigma = qcx::driver::internal::RotationalSymmetryNumber(oh);
    ASSERT_TRUE(sigma.has_value());
    EXPECT_EQ(*sigma, 24U);

    SymmetryAnalysis ih =
        MakeAnalysis({SymmetryElement{OperationKind::kIdentity, 1, Eigen::Vector3d::Zero()},
                      Rotation(5),
                      Rotation(5),
                      Rotation(5),
                      Rotation(5),
                      Rotation(5),
                      Rotation(5),
                      Rotation(3),
                      Rotation(3),
                      Rotation(3),
                      Rotation(3),
                      Rotation(3),
                      Rotation(3),
                      Rotation(3),
                      Rotation(3),
                      Rotation(3),
                      Rotation(3),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2),
                      Rotation(2)});
    sigma = qcx::driver::internal::RotationalSymmetryNumber(ih);
    ASSERT_TRUE(sigma.has_value());
    EXPECT_EQ(*sigma, 60U);

    const SymmetryAnalysis bad = MakeAnalysis(
        {SymmetryElement{OperationKind::kIdentity, 1, Eigen::Vector3d::Zero()}, Rotation(1)});
    const auto refused = qcx::driver::internal::RotationalSymmetryNumber(bad);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::driver::refusal::kThermochemistrySymmetryUnresolved.id);
}

TEST(Thermochemistry, RRHOIndependentNumpy) {
    auto molecule = MakeWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    // Every vibrational eigenvalue is k so every frequency is 1000 cm^-1.
    const Eigen::MatrixXd hessian = ScaledMassHessian(*molecule, EigenvalueForFrequencyCm(1000.0));
    const auto input = MakeVibrationInput(true, true);
    auto results =
        qcx::driver::internal::ComputeVibrationalResults(*molecule, hessian, -76.0625, input);
    ASSERT_TRUE(results.has_value()) << results.error().message;
    ASSERT_TRUE(results->frequencies.has_value());
    ASSERT_TRUE(results->thermochemistry.has_value());

    const auto& frequencies = *results->frequencies;
    ASSERT_EQ(frequencies.harmonicCm.size(), 3U);
    ASSERT_EQ(frequencies.imaginary.size(), 3U);
    EXPECT_FALSE(frequencies.linear);

    for (std::size_t mode = 0; mode < 3U; ++mode)
    {
        EXPECT_NEAR(frequencies.harmonicCm[mode], 1000.0, 1e-6);
        EXPECT_FALSE(frequencies.imaginary[mode]);
    }

    // Independent Python RRHO reference (driver/tests/vibrations_reference.py)
    // on the same masses, geometry moments, frequencies, symmetry number 2,
    // T = 298.15 K, P = 1e5 Pa and energy -76.0625 Eh.
    const auto& thermo = *results->thermochemistry;
    EXPECT_DOUBLE_EQ(thermo.temperatureK, 298.15);
    EXPECT_DOUBLE_EQ(thermo.pressurePa, 1.0e5);
    EXPECT_EQ(thermo.symmetryNumber, 2U);
    EXPECT_FALSE(thermo.quasiRrho);
    EXPECT_DOUBLE_EQ(thermo.quasiRrhoCutoffCm, 0.0);
    EXPECT_DOUBLE_EQ(thermo.quasiRrhoBavKgM2, 0.0);
    EXPECT_DOUBLE_EQ(thermo.electronicEnergyHartree, -76.0625);
    ExpectRelative(thermo.zeroPointEnergyHarmonicHartree, 0.0068345028793679059, 1e-10);
    EXPECT_NEAR(thermo.zeroPointEnergyUsedHartree, thermo.zeroPointEnergyHarmonicHartree, 1e-15);
    ExpectRelative(frequencies.zeroPointEnergyHarmonicHartree, 0.0068345028793679059, 1e-10);
    ExpectRelative(thermo.enthalpyHartree, -76.051778230816197, 1e-10);
    ExpectRelative(thermo.internalEnergyHartree, -76.052722415683846, 1e-10);
    ExpectRelative(thermo.gibbsFreeEnergyHartree, -76.073330644414796, 1e-10);
    ExpectRelative(thermo.entropyJPerMolK, 189.78988473264724, 1e-10);
    ExpectRelative(thermo.translationalEntropyJPerMolK, 144.9104577255824, 1e-10);
    ExpectRelative(thermo.rotationalEntropyJPerMolK, 43.705251331052473, 1e-10);
    ExpectRelative(thermo.vibrationalEntropyJPerMolK, 1.1741756760123421, 1e-10);
    EXPECT_DOUBLE_EQ(thermo.electronicEntropyJPerMolK, 0.0);
    ExpectRelative(thermo.heatCapacityCvJPerMolK, 29.678181701975923, 1e-10);
    ExpectRelative(thermo.heatCapacityCpJPerMolK, 37.992644320129159, 1e-10);
}

TEST(Thermochemistry, QuasiRRHOIndependentReference) {
    auto molecule = MakeWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    const Eigen::MatrixXd hessian = ScaledMassHessian(*molecule, EigenvalueForFrequencyCm(80.0));
    qcx::io::RunInput input;
    qcx::io::RunThermochemistryInput thermochemistry;
    thermochemistry.quasiRrho = true;
    thermochemistry.quasiRrhoCutoff = 100.0;
    thermochemistry.quasiRrhoBav = 1.0e-44;
    input.thermochemistry = thermochemistry;

    auto results =
        qcx::driver::internal::ComputeVibrationalResults(*molecule, hessian, -76.0625, input);
    ASSERT_TRUE(results.has_value()) << results.error().message;
    EXPECT_FALSE(results->frequencies.has_value());
    ASSERT_TRUE(results->thermochemistry.has_value());
    const auto& quasi = *results->thermochemistry;
    EXPECT_TRUE(quasi.quasiRrho);
    EXPECT_DOUBLE_EQ(quasi.quasiRrhoCutoffCm, 100.0);
    EXPECT_DOUBLE_EQ(quasi.quasiRrhoBavKgM2, 1.0e-44);
    ExpectRelative(quasi.zeroPointEnergyHarmonicHartree, 0.00054676023034943243, 1e-10);
    ExpectRelative(quasi.enthalpyHartree, -76.055855613128358, 1e-10);
    ExpectRelative(quasi.internalEnergyHartree, -76.056799797996007, 1e-10);
    ExpectRelative(quasi.gibbsFreeEnergyHartree, -76.081997073204434, 1e-10);
    ExpectRelative(quasi.entropyJPerMolK, 230.20088547787685, 1e-10);
    ExpectRelative(quasi.vibrationalEntropyJPerMolK, 41.585176421241968, 1e-10);
    ExpectRelative(quasi.heatCapacityCvJPerMolK, 49.579277787971037, 1e-10);
    ExpectRelative(quasi.heatCapacityCpJPerMolK, 57.89374040612428, 1e-10);

    // The harmonic entropy comparison from the same frozen frequencies.
    input.thermochemistry->quasiRrho = false;
    auto harmonic =
        qcx::driver::internal::ComputeVibrationalResults(*molecule, hessian, -76.0625, input);
    ASSERT_TRUE(harmonic.has_value()) << harmonic.error().message;
    ASSERT_TRUE(harmonic->thermochemistry.has_value());
    ExpectRelative(harmonic->thermochemistry->entropyJPerMolK, 237.45395433329679, 1e-10);
    EXPECT_GT(harmonic->thermochemistry->entropyJPerMolK, quasi.entropyJPerMolK);
    ExpectRelative(quasi.enthalpyHartree, harmonic->thermochemistry->enthalpyHartree, 1e-12);
    ExpectRelative(
        quasi.heatCapacityCvJPerMolK, harmonic->thermochemistry->heatCapacityCvJPerMolK, 1e-12);
}

TEST(Thermochemistry, ControlsAndPressureConversionAreRecorded) {
    auto molecule = MakeWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const Eigen::MatrixXd hessian = ScaledMassHessian(*molecule, EigenvalueForFrequencyCm(80.0));

    qcx::io::RunInput input;
    qcx::io::RunThermochemistryInput thermochemistry;
    thermochemistry.temperature = 310.5;
    thermochemistry.pressureBar = 2.0;
    thermochemistry.quasiRrho = true;
    thermochemistry.quasiRrhoCutoff = 120.0;
    thermochemistry.quasiRrhoBav = 2.0e-44;
    input.thermochemistry = thermochemistry;

    auto results =
        qcx::driver::internal::ComputeVibrationalResults(*molecule, hessian, -76.0625, input);
    ASSERT_TRUE(results.has_value()) << results.error().message;
    ASSERT_TRUE(results->thermochemistry.has_value());
    const auto& block = *results->thermochemistry;
    EXPECT_DOUBLE_EQ(block.temperatureK, 310.5);
    EXPECT_DOUBLE_EQ(block.pressurePa, 2.0e5);
    EXPECT_EQ(block.symmetryNumber, 2U);
    EXPECT_TRUE(block.quasiRrho);
    EXPECT_DOUBLE_EQ(block.quasiRrhoCutoffCm, 120.0);
    EXPECT_DOUBLE_EQ(block.quasiRrhoBavKgM2, 2.0e-44);
    EXPECT_DOUBLE_EQ(block.electronicEnergyHartree, -76.0625);
    EXPECT_NEAR(block.zeroPointEnergyUsedHartree, block.zeroPointEnergyHarmonicHartree, 1e-15);
}

TEST(Thermochemistry, LinearMoleculeRefused) {
    auto molecule = MakeHydrogen();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const Eigen::MatrixXd hessian = ScaledMassHessian(*molecule, EigenvalueForFrequencyCm(1000.0));

    const auto frequenciesInput = MakeVibrationInput(true, false);
    auto frequencies = qcx::driver::internal::ComputeVibrationalResults(
        *molecule, hessian, -1.0, frequenciesInput);
    ASSERT_TRUE(frequencies.has_value()) << frequencies.error().message;
    ASSERT_TRUE(frequencies->frequencies.has_value());
    EXPECT_TRUE(frequencies->frequencies->linear);
    ASSERT_EQ(frequencies->frequencies->harmonicCm.size(), 1U);
    EXPECT_NEAR(frequencies->frequencies->harmonicCm[0], 1000.0, 1e-6);
    EXPECT_FALSE(frequencies->thermochemistry.has_value());

    const auto thermoInput = MakeVibrationInput(false, true);
    auto refused =
        qcx::driver::internal::ComputeVibrationalResults(*molecule, hessian, -1.0, thermoInput);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::driver::refusal::kThermochemistryLinearMolecule.id);
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kInvalidArgument);
}

TEST(Thermochemistry, ImaginaryModeRefused) {
    auto molecule = MakeWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const Eigen::MatrixXd hessian = ScaledMassHessian(*molecule, -EigenvalueForFrequencyCm(1000.0));

    const auto frequenciesInput = MakeVibrationInput(true, false);
    auto frequencies = qcx::driver::internal::ComputeVibrationalResults(
        *molecule, hessian, -76.0, frequenciesInput);
    ASSERT_TRUE(frequencies.has_value()) << frequencies.error().message;
    ASSERT_TRUE(frequencies->frequencies.has_value());
    ASSERT_EQ(frequencies->frequencies->harmonicCm.size(), 3U);

    for (std::size_t mode = 0; mode < 3U; ++mode)
    {
        EXPECT_NEAR(frequencies->frequencies->harmonicCm[mode], -1000.0, 1e-6);
        EXPECT_TRUE(frequencies->frequencies->imaginary[mode]);
    }

    const auto thermoInput = MakeVibrationInput(false, true);
    auto refused =
        qcx::driver::internal::ComputeVibrationalResults(*molecule, hessian, -76.0, thermoInput);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::driver::refusal::kThermochemistryImaginaryMode.id);
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kInvalidArgument);
}

TEST(Thermochemistry, UnequalIsotopeMassesRefuseSymmetryResolution) {
    auto molecule = MakeWater(2.014101778);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const Eigen::MatrixXd hessian = ScaledMassHessian(*molecule, EigenvalueForFrequencyCm(1000.0));

    const auto input = MakeVibrationInput(false, true);
    auto refused =
        qcx::driver::internal::ComputeVibrationalResults(*molecule, hessian, -76.0, input);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::driver::refusal::kThermochemistrySymmetryUnresolved.id);
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kUnimplemented);
}

TEST(Vibrations, MalformedHessianIsRefusedByShape) {
    auto molecule = MakeWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const Eigen::MatrixXd hessian = Eigen::MatrixXd::Identity(2, 2);
    const auto input = MakeVibrationInput(true, false);
    auto refused =
        qcx::driver::internal::ComputeVibrationalResults(*molecule, hessian, -76.0, input);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::driver::refusal::kVibrationHessianNotFullCartesian.id);
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kUnimplemented);
}

TEST(Vibrations, AsymmetricHessianIsRefusedByHarmonicAnalysis) {
    auto molecule = MakeWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(9, 9);
    hessian(0, 1) = 1.0;
    const auto input = MakeVibrationInput(true, false);
    auto refused =
        qcx::driver::internal::ComputeVibrationalResults(*molecule, hessian, -76.0, input);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::driver::refusal::kVibrationHarmonicAnalysisFailed.id);
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kInvalidArgument);
}

TEST(Vibrations, DriverRunRecordsWaterFrequencies) {
    const auto path = TempInputPath("water-frequencies");
    auto outcome = RunFile(path, WaterToml(kRhfBody, "[frequencies]\n"));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;

    const auto& result = outcome->result;
    ASSERT_TRUE(result.frequencies.has_value());
    EXPECT_FALSE(result.thermochemistry.has_value());
    EXPECT_EQ(result.frequencies->harmonicCm.size(), 3U);
    EXPECT_FALSE(result.frequencies->linear);
    EXPECT_GT(result.frequencies->zeroPointEnergyHarmonicHartree, 0.0);

    for (std::size_t mode = 0; mode < 3U; ++mode)
    {
        EXPECT_GT(result.frequencies->harmonicCm[mode], 500.0);
        EXPECT_FALSE(result.frequencies->imaginary[mode]);
    }

    EXPECT_NE(outcome->json.find("\"frequencies\""), std::string::npos);
    EXPECT_EQ(outcome->json.find("\"thermochemistry\""), std::string::npos);
}

TEST(Thermochemistry, DriverRunRecordsWaterDefaults) {
    const auto path = TempInputPath("water-thermo");
    auto outcome = RunFile(path, WaterToml(kRhfBody, "[thermochemistry]\n"));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;

    const auto& result = outcome->result;
    EXPECT_FALSE(result.frequencies.has_value());
    ASSERT_TRUE(result.thermochemistry.has_value());
    const auto& thermo = *result.thermochemistry;
    EXPECT_DOUBLE_EQ(thermo.temperatureK, 298.15);
    EXPECT_DOUBLE_EQ(thermo.pressurePa, 1.0e5);
    EXPECT_EQ(thermo.symmetryNumber, 2U);
    EXPECT_FALSE(thermo.quasiRrho);
    EXPECT_DOUBLE_EQ(thermo.quasiRrhoCutoffCm, 0.0);
    EXPECT_DOUBLE_EQ(thermo.quasiRrhoBavKgM2, 0.0);
    EXPECT_DOUBLE_EQ(thermo.electronicEnergyHartree, result.totalEnergyHartree);
    EXPECT_NEAR(thermo.zeroPointEnergyUsedHartree, thermo.zeroPointEnergyHarmonicHartree, 1e-15);
    EXPECT_GT(thermo.zeroPointEnergyHarmonicHartree, 0.0);
    EXPECT_GT(thermo.entropyJPerMolK, 0.0);
    EXPECT_GT(thermo.enthalpyHartree, thermo.internalEnergyHartree);
    EXPECT_GT(thermo.internalEnergyHartree, thermo.gibbsFreeEnergyHartree);
    EXPECT_GT(thermo.heatCapacityCpJPerMolK, thermo.heatCapacityCvJPerMolK);

    EXPECT_EQ(outcome->json.find("\"frequencies\""), std::string::npos);
    EXPECT_NE(outcome->json.find("\"thermochemistry\""), std::string::npos);
}

TEST(Thermochemistry, DriverRunRefusesLinearHydrogen) {
    const auto path = TempInputPath("hydrogen-linear");
    auto outcome = RunFile(path, HydrogenToml(kRhfBody, "[thermochemistry]\n"));
    ASSERT_FALSE(outcome.has_value());
    EXPECT_EQ(outcome.error().id, qcx::driver::refusal::kThermochemistryLinearMolecule.id);
    EXPECT_EQ(outcome.error().code, qcx::ErrorCode::kInvalidArgument);
}

TEST(Vibrations, DriverRunRecordsRksFrequenciesOnHydrogen) {
    const auto path = TempInputPath("hydrogen-rks");
    auto outcome = RunFile(path,
                           HydrogenToml(kRksBody,
                                        "[frequencies]\n[scf]\nenergy_tolerance = 1e-10\n"
                                        "density_tolerance = 1e-8\n"));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    ASSERT_TRUE(outcome->result.frequencies.has_value());
    EXPECT_TRUE(outcome->result.frequencies->linear);
    ASSERT_EQ(outcome->result.frequencies->harmonicCm.size(), 1U);
    EXPECT_GT(outcome->result.frequencies->harmonicCm[0], 500.0);
}

TEST(Vibrations, DriverRunRefusesUnsupportedMethodBeforeScf) {
    const auto path = TempInputPath("hydrogen-uhf");
    auto outcome = RunFile(path, HydrogenToml(kUhfBody, "[frequencies]\n"));
    ASSERT_FALSE(outcome.has_value());
    EXPECT_EQ(outcome.error().id, qcx::driver::refusal::kVibrationReferenceUnserved.id);
    EXPECT_EQ(outcome.error().code, qcx::ErrorCode::kUnimplemented);
}

TEST(Vibrations, DriverRunRefusesAFittedBuilder) {
    const auto path = TempInputPath("hydrogen-rij");
    auto outcome = RunFile(path,
                           HydrogenToml(R"(type = "rhf"
fock_builder = "ri_j_link"
accuracy = "kNormal"
)",
                                        "[frequencies]\n"));
    ASSERT_FALSE(outcome.has_value());
    EXPECT_EQ(outcome.error().id, qcx::driver::refusal::kVibrationHessianBuilderUnserved.id);
    EXPECT_EQ(outcome.error().code, qcx::ErrorCode::kUnimplemented);
}

TEST(Vibrations, DriverRunRefusesANonConvergedCentre) {
    const auto path = TempInputPath("hydrogen-nonconverged");
    auto outcome =
        RunFile(path, HydrogenToml(kRhfBody, "[frequencies]\n[scf]\nmax_iterations = 1\n"));
    ASSERT_FALSE(outcome.has_value());
    EXPECT_EQ(outcome.error().id, qcx::driver::refusal::kVibrationCentreNotConverged.id);
    EXPECT_EQ(outcome.error().code, qcx::ErrorCode::kConvergenceFailure);
}

TEST(Thermochemistry, ArgonJANAF) {
    const auto path = TempInputPath("argon");
    auto outcome = RunFile(path, R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["Ar", 0.0, 0.0, 0.0]]

[basis]
orbital = "3-21g"

[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"

[scf]
energy_tolerance = 1e-10
density_tolerance = 1e-8

[frequencies]

[thermochemistry]
)");
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    const auto& result = outcome->result;
    ASSERT_TRUE(result.frequencies.has_value());
    ASSERT_TRUE(result.thermochemistry.has_value());
    EXPECT_FALSE(result.frequencies->linear);
    EXPECT_TRUE(result.frequencies->harmonicCm.empty());
    EXPECT_DOUBLE_EQ(result.thermochemistry->symmetryNumber, 1U);
    EXPECT_DOUBLE_EQ(result.thermochemistry->zeroPointEnergyHarmonicHartree, 0.0);
    EXPECT_NEAR(result.thermochemistry->entropyJPerMolK, 154.845, 0.01);
    EXPECT_GT(result.thermochemistry->translationalEntropyJPerMolK, 150.0);
    EXPECT_DOUBLE_EQ(result.thermochemistry->rotationalEntropyJPerMolK, 0.0);
    EXPECT_DOUBLE_EQ(result.thermochemistry->vibrationalEntropyJPerMolK, 0.0);
}
