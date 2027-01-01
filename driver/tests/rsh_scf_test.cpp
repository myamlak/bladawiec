// The range-separated Kohn-Sham path through the driver: CAM-B3LYP
// (fullRange 0.19, longRange 0.46, omega 0.33) on the direct FastPath and
// ri_j_link, the exact-exchange record block, and the named refusals of
// builders that cannot build the long-range operator yet.

#include "qcx/driver/refusals.hpp"
#include "qcx/driver/run_driver.hpp"
#include "qcx/integrals/limits.hpp"
#include "qcx/io/parse_input.hpp"
#include "qcx/io/result_json.hpp"
#include "qcx/io/run_input.hpp"
#include "qcx/io/validate_input.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <string_view>

namespace {

using qcx::io::MethodType;
using qcx::io::ParseRunInputFile;
using qcx::io::RunInput;
using qcx::io::ValidateInput;

std::filesystem::path TempInputPath(std::string_view tag) {
    static int counter = 0;
    return std::filesystem::temp_directory_path() /
           ("qcx-rsh-input-" + std::string(tag) + "-" + std::to_string(counter++) + ".toml");
}

qcx::Result<RunInput> ParseFile(const std::filesystem::path& path, std::string_view toml) {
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

    return ParseRunInputFile(path);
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

    const auto validation = ValidateInput(*input);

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
units = "bohr"
atoms = [
    ["O", 0.0, 0.0, 0.0],
    ["H", 1.430428808474167, 1.107157044080814, 0.0],
    ["H", -1.430428808474167, 1.107157044080814, 0.0],
]

[basis]
orbital = "sto-3g"

[method]
)") + std::string(methodBody) +
           R"(accuracy = "kTight"
[scf]
energy_tolerance = 1e-10
density_tolerance = 1e-8
max_iterations = 100
)" + std::string(trailing);
}

std::string CanonicalRshWaterToml(const std::array<std::array<double, 3>, 3>& positions,
                                  std::string_view trailing = {}) {
    std::ostringstream atoms;
    atoms << std::setprecision(17);
    const std::array<std::string_view, 3> symbols{"H", "H", "O"};

    for (std::size_t atom = 0; atom < symbols.size(); ++atom)
    {
        atoms << (atom == 0 ? "[\"" : ", [\"") << symbols[atom] << "\", " << positions[atom][0]
              << ", " << positions[atom][1] << ", " << positions[atom][2] << "]";
    }

    return std::string(R"(
[molecule]
charge = 0
multiplicity = 1
units = "bohr"
atoms = [)") +
           atoms.str() + R"(]

[basis]
orbital = "sto-3g"

[method]
type = "rks"
functional = "cam_b3lyp"
fock_builder = "direct"
accuracy = "kTight"
[scf]
energy_tolerance = 1e-10
density_tolerance = 1e-8
max_iterations = 100
)" + std::string(trailing);
}

std::string OhToml(const std::array<std::array<double, 3>, 2>& positions,
                   std::string_view trailing = {}) {
    std::ostringstream atoms;
    atoms << std::setprecision(17);
    const std::array<std::string_view, 2> symbols{"H", "O"};

    for (std::size_t atom = 0; atom < symbols.size(); ++atom)
    {
        atoms << (atom == 0 ? "[\"" : ", [\"") << symbols[atom] << "\", " << positions[atom][0]
              << ", " << positions[atom][1] << ", " << positions[atom][2] << "]";
    }

    return std::string(R"(
[molecule]
charge = 0
multiplicity = 2
units = "angstrom"
atoms = [)") +
           atoms.str() + R"(]

[basis]
orbital = "sto-3g"

[method]
type = "uks"
functional = "cam_b3lyp"
fock_builder = "direct"
accuracy = "kTight"
[scf]
energy_tolerance = 1e-10
density_tolerance = 1e-8
max_iterations = 150
)" + std::string(trailing);
}

std::string FormaldehydeToml(std::string_view methodBody, std::string_view trailing = {}) {
    return std::string(R"(
[molecule]
charge = 0
multiplicity = 1
units = "bohr"
atoms = [
    ["C", 0.0, 0.0, 0.0],
    ["O", 0.0, 0.0, 2.2827891585479304],
    ["H", 1.7801220093974754, 0.0, -1.1111589612799528],
    ["H", -1.7801220093974754, 0.0, -1.1111589612799528],
]

[basis]
orbital = "sto-3g"

[method]
)") + std::string(methodBody) +
           R"(accuracy = "kTight"
[scf]
energy_tolerance = 1e-10
density_tolerance = 1e-8
max_iterations = 100
)" + std::string(trailing);
}

void ExpectCamRecord(const qcx::io::RunResult& result) {
    EXPECT_EQ(result.method, MethodType::kRks);
    ASSERT_TRUE(result.functional.has_value());
    EXPECT_EQ(*result.functional, "cam_b3lyp");
    ASSERT_TRUE(result.exactExchange.has_value());
    const qcx::io::RunExactExchange& exchange = *result.exactExchange;
    EXPECT_DOUBLE_EQ(exchange.shortRangeFraction, 0.19);
    EXPECT_DOUBLE_EQ(exchange.longRangeFraction, 0.65);
    EXPECT_DOUBLE_EQ(exchange.coulombCoefficient, 0.19);
    EXPECT_DOUBLE_EQ(exchange.erfCoefficient, 0.46);
    EXPECT_DOUBLE_EQ(exchange.longRangeFraction,
                     exchange.shortRangeFraction + exchange.erfCoefficient);
    EXPECT_DOUBLE_EQ(exchange.omega, 0.33);
    EXPECT_NE(exchange.kernelFingerprint, 0u);
    EXPECT_GT(exchange.exchangePairBoundCount, 0u);
    EXPECT_EQ(exchange.coulombPairBoundCount, exchange.exchangePairBoundCount);
    EXPECT_GT(exchange.kernelWalks, 0u);
    EXPECT_GT(exchange.kQuartetsEvaluated, 0u);
    EXPECT_GT(exchange.coulombBlocksEvaluated, 0u);
    EXPECT_GT(exchange.erfBlocksEvaluated, 0u);
    EXPECT_EQ(exchange.screeningPreset, "kTight");
}

TEST(RshScfTest, CamB3LypWaterDirectMatchesPyscf) {
    const auto path = TempInputPath("water-direct");
    auto outcome = RunFile(path, WaterToml(R"(type = "rks"
functional = "cam_b3lyp"
fock_builder = "direct"
)"));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    const qcx::io::RunResult& result = outcome->result;
    ExpectCamRecord(result);
    EXPECT_TRUE(result.converged);
    // PySCF 2.14.0 (libxc CAM-B3LYP) loading the qcx STO-3G basis files
    // (never its built-in basis) on the SAME excgrid grid points: the
    // energy is -75.279537255535999 Eh. qcx: -75.279537255538, residual
    // about 2e-12 Eh. Largest qcx STO-3G exponents: H 3.425250914,
    // O 130.7093214. (PySCF's built-in STO-3G rounds O's largest exponent
    // to 8 digits against the 10-digit qcx file, a 3.05e-8 Eh shift that
    // explained the earlier apparent residual.)
    EXPECT_NEAR(result.totalEnergyHartree, -75.279537255535999, 1e-8);
}

TEST(RshScfTest, CamB3LypFormaldehydeDirectMatchesPyscf) {
    const auto path = TempInputPath("formaldehyde-direct");
    auto outcome = RunFile(path, FormaldehydeToml(R"(type = "rks"
functional = "cam_b3lyp"
fock_builder = "direct"
)"));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    const qcx::io::RunResult& result = outcome->result;
    ExpectCamRecord(result);
    EXPECT_TRUE(result.converged);
    // PySCF 2.14.0 with the qcx STO-3G basis files on the same excgrid
    // grid (79,050 points): -112.895807081098326 Eh; qcx
    // -112.895807081101, residual about 3e-12 Eh.
    EXPECT_NEAR(result.totalEnergyHartree, -112.895807081098326, 1e-8);
}

TEST(RshScfTest, CamB3LypWaterRiJLinkRunsWithTheAttenuatedExchangeHalf) {
    std::string toml = WaterToml(R"(type = "rks"
functional = "cam_b3lyp"
fock_builder = "ri_j_link"
)");
    const std::string orbital = "orbital = \"sto-3g\"";
    const auto pos = toml.find(orbital);
    ASSERT_NE(pos, std::string::npos);
    toml.insert(pos + orbital.size(), "\naux = \"sto-3g\"");
    const auto path = TempInputPath("water-rijlink");
    auto outcome = RunFile(path, toml);
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    const qcx::io::RunResult& result = outcome->result;
    ExpectCamRecord(result);
    EXPECT_TRUE(result.converged);
    EXPECT_GT(result.exactExchange->kernelWalks, 0U);
    EXPECT_EQ(result.exactExchange->jScreenedQuartets, 0U) << "RI-J contracts no screened quartets";
}

TEST(RshScfTest, CamB3LypWaterUksDirectMatchesTheRestrictedEnergy) {
    const auto path = TempInputPath("water-uks-direct");
    auto outcome = RunFile(path, WaterToml(R"(type = "uks"
functional = "cam_b3lyp"
fock_builder = "direct"
)"));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    const qcx::io::RunResult& result = outcome->result;
    EXPECT_EQ(result.method, MethodType::kUks);
    ASSERT_TRUE(result.functional.has_value());
    EXPECT_EQ(*result.functional, "cam_b3lyp");
    ASSERT_TRUE(result.exactExchange.has_value());
    EXPECT_GT(result.exactExchange->kernelWalks, 0U);
    EXPECT_GT(result.exactExchange->erfBlocksEvaluated, 0U);
    EXPECT_TRUE(result.converged);
    EXPECT_NEAR(result.totalEnergyHartree, -75.279537255535999, 1e-8);
}

TEST(RshScfTest, RangeSeparatedPrecisionAndNocvRequestsRefuseByName) {
    const auto precisionPath = TempInputPath("water-rs-precision");
    auto precision = RunFile(precisionPath, WaterToml(R"(type = "rks"
functional = "cam_b3lyp"
fock_builder = "direct"
force_certified_lane = true
)"));
    ASSERT_FALSE(precision.has_value());
    EXPECT_EQ(precision.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(precision.error().id,
              qcx::driver::refusal::kRangeSeparatedPrecisionRequestUnserved.id);

    const auto enforcePath = TempInputPath("water-rs-enforce");
    auto enforce = RunFile(enforcePath, WaterToml(R"(type = "rks"
functional = "cam_b3lyp"
fock_builder = "direct"
enforce_certified_bound = true
)"));
    ASSERT_FALSE(enforce.has_value());
    EXPECT_EQ(enforce.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(enforce.error().id, qcx::driver::refusal::kRangeSeparatedPrecisionRequestUnserved.id);

    const auto nocvPath = TempInputPath("water-rs-nocv");
    auto nocv = RunFile(nocvPath,
                        WaterToml(R"(type = "rks"
functional = "cam_b3lyp"
fock_builder = "direct"
)",
                                  "[properties]\nnocv_fragments = [[0], [1, 2]]\n"));
    ASSERT_FALSE(nocv.has_value());
    EXPECT_EQ(nocv.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(nocv.error().id, qcx::driver::refusal::kRangeSeparatedNocvUnserved.id);
}

TEST(RshScfTest, MissingFunctionalRefusesCleanlyOnExplicitKohnShamRoutes) {
    const auto directPath = TempInputPath("water-missing-direct");
    auto direct = RunFile(directPath, WaterToml(R"(type = "rks"
fock_builder = "direct"
)"));
    ASSERT_FALSE(direct.has_value());
    EXPECT_EQ(direct.error().code, qcx::ErrorCode::kInvalidArgument);
    EXPECT_NE(direct.error().message.find("needs method.functional"), std::string::npos);

    std::string toml = WaterToml(R"(type = "rks"
fock_builder = "ri_j_link"
)");
    const std::string orbital = "orbital = \"sto-3g\"";
    const auto pos = toml.find(orbital);
    ASSERT_NE(pos, std::string::npos);
    toml.insert(pos + orbital.size(), "\naux = \"sto-3g\"");
    const auto riPath = TempInputPath("water-missing-rijlink");
    auto ri = RunFile(riPath, toml);
    ASSERT_FALSE(ri.has_value());
    EXPECT_EQ(ri.error().code, qcx::ErrorCode::kInvalidArgument);
    EXPECT_NE(ri.error().message.find("needs method.functional"), std::string::npos);
}

TEST(RshScfTest, SerializedRecordCarriesTheExactExchangeForHybrids) {
    const auto camPath = TempInputPath("water-cam-json");
    auto cam = RunFile(camPath, WaterToml(R"(type = "rks"
functional = "cam_b3lyp"
fock_builder = "direct"
)"));
    ASSERT_TRUE(cam.has_value()) << cam.error().message;
    ASSERT_TRUE(cam->result.exactExchange.has_value());
    const std::string camJson = qcx::io::SerializeRunResultJson(cam->result);
    EXPECT_NE(camJson.find("\"exact_exchange\""), std::string::npos);
    EXPECT_NE(camJson.find("\"short_range_fraction\": 0.19"), std::string::npos);
    EXPECT_NE(camJson.find("\"long_range_fraction\": 0.65"), std::string::npos);
    EXPECT_NE(camJson.find("\"coulomb_coefficient\": 0.19"), std::string::npos);
    EXPECT_NE(camJson.find("\"erf_coefficient\": 0.46"), std::string::npos);
    EXPECT_EQ(camJson.find("\"full_range\""), std::string::npos);
    EXPECT_EQ(camJson.find("\"long_range\""), std::string::npos);
    EXPECT_NE(camJson.find("\"fingerprint\""), std::string::npos);

    const auto b3lypPath = TempInputPath("water-b3lyp-json");
    auto b3lyp = RunFile(b3lypPath, WaterToml(R"(type = "rks"
functional = "b3lyp"
fock_builder = "direct"
)"));
    ASSERT_TRUE(b3lyp.has_value()) << b3lyp.error().message;
    ASSERT_TRUE(b3lyp->result.exactExchange.has_value());
    const qcx::io::RunExactExchange& global = *b3lyp->result.exactExchange;
    EXPECT_DOUBLE_EQ(global.shortRangeFraction, 0.20);
    EXPECT_DOUBLE_EQ(global.longRangeFraction, 0.20);
    EXPECT_DOUBLE_EQ(global.omega, 0.0);
    EXPECT_DOUBLE_EQ(global.coulombCoefficient, 0.20);
    EXPECT_DOUBLE_EQ(global.erfCoefficient, 0.0);
    EXPECT_NE(global.kernelFingerprint, 0u);
    EXPECT_EQ(global.kernelWalks, 0u);
    const std::string b3lypJson = qcx::io::SerializeRunResultJson(b3lyp->result);
    EXPECT_NE(b3lypJson.find("\"short_range_fraction\": 0.2"), std::string::npos);
    EXPECT_NE(b3lypJson.find("\"long_range_fraction\": 0.2"), std::string::npos);
    EXPECT_NE(b3lypJson.find("\"omega\": 0.0"), std::string::npos);
    EXPECT_NE(b3lypJson.find("\"erf_coefficient\": 0.0"), std::string::npos);

    const auto pbePath = TempInputPath("water-pbe-json");
    auto pbe = RunFile(pbePath, WaterToml(R"(type = "rks"
functional = "pbe"
fock_builder = "direct"
)"));
    ASSERT_TRUE(pbe.has_value()) << pbe.error().message;
    EXPECT_FALSE(pbe->result.exactExchange.has_value());
    const std::string pbeJson = qcx::io::SerializeRunResultJson(pbe->result);
    EXPECT_EQ(pbeJson.find("\"exact_exchange\""), std::string::npos);
}

TEST(RshScfTest, CamB3LypMixedHalfAndRoksRunsConverge) {
    std::string mixedToml = WaterToml(R"(type = "rks"
functional = "cam_b3lyp"
)");
    const std::string orbital = "orbital = \"sto-3g\"";
    const auto pos = mixedToml.find(orbital);
    ASSERT_NE(pos, std::string::npos);
    mixedToml.insert(pos + orbital.size(), "\naux = \"sto-3g\"");
    mixedToml += "[builder]\ncoulomb_half = \"direct\"\nexchange_half = \"ri_j_link\"\n";
    auto mixed = RunFile(TempInputPath("water-mixed-rsh"), mixedToml);
    ASSERT_TRUE(mixed.has_value()) << mixed.error().message;
    ExpectCamRecord(mixed->result);
    EXPECT_TRUE(mixed->result.converged);
    EXPECT_GT(mixed->result.exactExchange->kernelWalks, 0U);

    auto roks = RunFile(TempInputPath("water-roks-rsh"),
                        WaterToml(R"(type = "roks"
functional = "cam_b3lyp"
fock_builder = "direct"
)",
                                  "[symmetry]\nfull_group = false\n"));
    ASSERT_TRUE(roks.has_value()) << roks.error().message;
    EXPECT_EQ(roks->result.method, MethodType::kRoks);
    ASSERT_TRUE(roks->result.exactExchange.has_value());
    EXPECT_TRUE(roks->result.converged);
    EXPECT_GT(roks->result.exactExchange->kernelWalks, 0U);
    EXPECT_NEAR(roks->result.totalEnergyHartree, -75.279537255535999, 1e-8);
}

TEST(RshScfTest, RangeSeparatedRunsRefuseBuildersWithoutTheLongRangeK) {
    const auto water = TempInputPath("water-lean");
    auto lean = RunFile(water, WaterToml(R"(type = "rks"
functional = "cam_b3lyp"
fock_builder = "lean"
)"));
    ASSERT_FALSE(lean.has_value());
    EXPECT_EQ(lean.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(lean.error().id, qcx::driver::refusal::kRangeSeparatedBuilderUnserved.id);

    const auto defaultPick = TempInputPath("water-default");
    auto defaulted = RunFile(defaultPick, WaterToml(R"(type = "rks"
functional = "cam_b3lyp"
)"));
    ASSERT_FALSE(defaulted.has_value());
    EXPECT_EQ(defaulted.error().id, qcx::driver::refusal::kRangeSeparatedBuilderUnserved.id);

    const auto qfmmPath = TempInputPath("water-qfmm");
    auto qfmm = RunFile(qfmmPath, WaterToml(R"(type = "rks"
functional = "cam_b3lyp"
fock_builder = "qfmm"
)"));
    ASSERT_FALSE(qfmm.has_value());
    EXPECT_EQ(qfmm.error().id, qcx::driver::refusal::kRangeSeparatedBuilderUnserved.id);

    const auto riJkPath = TempInputPath("water-rijkl");
    auto riJk = RunFile(riJkPath, WaterToml(R"(type = "rks"
functional = "cam_b3lyp"
fock_builder = "ri_jk"
)"));
    ASSERT_FALSE(riJk.has_value());
    EXPECT_EQ(riJk.error().id, qcx::driver::refusal::kRangeSeparatedBuilderUnserved.id);
}

TEST(RshScfTest, CamB3LypWaterTotalGradientMatchesFiniteDifference) {
    constexpr std::array<std::array<double, 3>, 3> kPositions = {
        {{-1.430428808474167, 1.107157044080814, 0.0}, {1.50, 1.02, 0.15}, {0.0, 0.0, 0.02}}};
    const auto gradientPath = TempInputPath("water-rs-gradient");
    auto gradientRun = RunFile(
        gradientPath, CanonicalRshWaterToml(kPositions, "[properties]\ntotal_gradient = true\n"));
    ASSERT_TRUE(gradientRun.has_value()) << gradientRun.error().message;
    const qcx::io::RunResult& result = gradientRun->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalGradient.has_value());
    const qcx::io::RunTotalGradient& total = *result.properties->totalGradient;
    constexpr std::size_t kCoordinates = 9;
    ASSERT_EQ(total.gradient.size(), kCoordinates);
    ASSERT_TRUE(total.terms.xc.has_value());
    ASSERT_EQ(total.terms.xc->size(), kCoordinates);

    double exchangeMagnitude = 0.0;

    for (const double value : total.terms.exchange)
    {
        exchangeMagnitude += std::abs(value);
    }

    EXPECT_GT(exchangeMagnitude, 1e-4);

    constexpr double kStep = 1e-3;
    constexpr double kAgreement = 2e-6;
    double worst = 0.0;

    for (std::size_t atom = 0; atom < kPositions.size(); ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            double energies[2] = {};

            for (std::size_t side = 0; side < 2; ++side)
            {
                auto displaced = kPositions;
                displaced[atom][direction] += side == 0 ? kStep : -kStep;
                auto energy = RunFile(TempInputPath("water-rs-energy-displaced"),
                                      CanonicalRshWaterToml(displaced));
                ASSERT_TRUE(energy.has_value()) << energy.error().message;
                energies[side] = energy->result.totalEnergyHartree;
            }

            const double difference = (energies[0] - energies[1]) / (2.0 * kStep);
            const std::size_t entry = 3 * atom + direction;
            worst = std::max(worst, std::abs(total.gradient[entry] - difference));
            EXPECT_NEAR(total.gradient[entry], difference, kAgreement)
                << "atom " << atom << ", direction " << direction;
        }
    }

    std::cout << "[cam-b3lyp gradient] h = " << kStep
              << " bohr worst |analytic - finite| = " << worst << " Hartree/Bohr\n";
}

TEST(RshScfTest, CamB3LypWaterRiJLinkTotalGradientRuns) {
    constexpr std::array<std::array<double, 3>, 3> kPositions = {
        {{-1.430428808474167, 1.107157044080814, 0.0}, {1.50, 1.02, 0.15}, {0.0, 0.0, 0.02}}};
    std::string toml = CanonicalRshWaterToml(kPositions, "[properties]\ntotal_gradient = true\n");
    const std::string orbital = "orbital = \"sto-3g\"";
    const auto pos = toml.find(orbital);
    ASSERT_NE(pos, std::string::npos);
    toml.insert(pos + orbital.size(), "\naux = \"sto-3g\"");
    const std::string builder = "fock_builder = \"direct\"";
    const auto builderPos = toml.find(builder);
    ASSERT_NE(builderPos, std::string::npos);
    toml.replace(builderPos, builder.size(), "fock_builder = \"ri_j_link\"");
    auto outcome = RunFile(TempInputPath("water-rs-rijlink-gradient"), toml);
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    const qcx::io::RunResult& result = outcome->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalGradient.has_value());
    const qcx::io::RunTotalGradient& total = *result.properties->totalGradient;
    ASSERT_EQ(total.gradient.size(), 9u);
    ASSERT_TRUE(total.terms.xc.has_value());
    double exchangeMagnitude = 0.0;

    for (const double value : total.terms.exchange)
    {
        exchangeMagnitude += std::abs(value);
    }

    EXPECT_GT(exchangeMagnitude, 1e-4);
    EXPECT_LE(total.energyResidualHartree, 1e-6);
}

TEST(RshScfTest, CamB3LypOhUksTotalGradientMatchesFiniteDifference) {
    constexpr std::array<std::array<double, 3>, 2> kPositions = {
        {{0.28, 0.11, 0.94}, {0.0, 0.0, 0.0}}};
    auto gradientRun = RunFile(TempInputPath("oh-rs-gradient"),
                               OhToml(kPositions, "[properties]\ntotal_gradient = true\n"));
    ASSERT_TRUE(gradientRun.has_value()) << gradientRun.error().message;
    const qcx::io::RunResult& result = gradientRun->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalGradient.has_value());
    const qcx::io::RunTotalGradient& total = *result.properties->totalGradient;
    constexpr std::size_t kCoordinates = 6;
    ASSERT_EQ(total.gradient.size(), kCoordinates);
    ASSERT_TRUE(total.terms.xc.has_value());
    ASSERT_EQ(total.terms.xc->size(), kCoordinates);

    constexpr double kStep = 1e-3;
    constexpr double kAgreement = 2e-5;
    double worst = 0.0;

    for (std::size_t atom = 0; atom < kPositions.size(); ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            double energies[2] = {};

            for (std::size_t side = 0; side < 2; ++side)
            {
                auto displaced = kPositions;
                displaced[atom][direction] += side == 0 ? kStep : -kStep;
                auto energy = RunFile(TempInputPath("oh-rs-energy-displaced"), OhToml(displaced));
                ASSERT_TRUE(energy.has_value()) << energy.error().message;
                energies[side] = energy->result.totalEnergyHartree;
            }

            const double difference =
                (energies[0] - energies[1]) / (2.0 * kStep * qcx::molecule::kAngstromToBohr);
            const std::size_t entry = 3 * atom + direction;
            worst = std::max(worst, std::abs(total.gradient[entry] - difference));
            EXPECT_NEAR(total.gradient[entry], difference, kAgreement)
                << "atom " << atom << ", direction " << direction;
        }
    }

    std::cout << "[cam-b3lyp OH UKS gradient] h = " << kStep
              << " Angstrom worst |analytic - finite| = " << worst << " Hartree/Bohr\n";
}

std::string RshWaterUksOracleToml(const std::array<std::array<double, 3>, 3>& positions,
                                  std::string_view trailing = {}) {
    std::ostringstream atoms;
    atoms << std::setprecision(17);
    const std::array<std::string_view, 3> symbols{"H", "H", "O"};

    for (std::size_t atom = 0; atom < symbols.size(); ++atom)
    {
        atoms << (atom == 0 ? "[\"" : ", [\"") << symbols[atom] << "\", " << positions[atom][0]
              << ", " << positions[atom][1] << ", " << positions[atom][2] << "]";
    }

    // Hessian oracle: the SCF must sit far below the 1e-7 FD bar, so this gate
    // is the tighter 1e-12/1e-11 pair rather than the kTight rung.
    return "[molecule]\ncharge = 0\nmultiplicity = 1\nunits = \"bohr\"\natoms = [" + atoms.str() +
           R"(]

[basis]
orbital = "sto-3g"

[method]
type = "uks"
functional = "cam_b3lyp"
fock_builder = "direct"
accuracy = "kTight"
screening_tolerance = 0.0
[scf]
energy_tolerance = 1e-12
density_tolerance = 1e-11
max_iterations = 300
)" + std::string(trailing);
}

// Oracle: the full water UKS Hessian against central gradients of the
// analytic total gradient at h_R = 4e-4 and 2e-4 bohr, Richardson-extrapolated.
// The XC grid runs dense (screening_tolerance = 0) and the SCF to 1e-12/1e-11.
TEST(RshScfTest, CamB3LypWaterUksHessianMatchesGradientFiniteDifference) {
    constexpr std::array<std::array<double, 3>, 3> kPositions = {
        {{-1.430428808474167, 1.107157044080814, 0.0}, {1.50, 1.02, 0.15}, {0.0, 0.0, 0.02}}};
    auto hessianRun =
        RunFile(TempInputPath("validation-water-hessian"),
                RshWaterUksOracleToml(kPositions, "[properties]\ntotal_hessian = true\n"));
    ASSERT_TRUE(hessianRun.has_value()) << hessianRun.error().message;
    const qcx::io::RunResult& result = hessianRun->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalHessian.has_value());
    const qcx::io::RunTotalHessian& total = *result.properties->totalHessian;
    constexpr std::size_t kCoordinates = 9;
    ASSERT_EQ(total.hessian.size(), kCoordinates);

    for (const auto& row : total.hessian)
    {
        ASSERT_EQ(row.size(), kCoordinates);
    }

    const auto gradientAt = [&](const std::array<std::array<double, 3>, 3>& positions) {
        auto gradientRun =
            RunFile(TempInputPath("validation-water-gradient"),
                    RshWaterUksOracleToml(positions, "[properties]\ntotal_gradient = true\n"));

        if (!gradientRun.has_value())
        {
            ADD_FAILURE() << gradientRun.error().message;
            return std::vector<double>{};
        }

        if (!gradientRun->result.properties.has_value() ||
            !gradientRun->result.properties->totalGradient.has_value())
        {
            ADD_FAILURE() << "no total gradient block";
            return std::vector<double>{};
        }

        return gradientRun->result.properties->totalGradient->gradient;
    };

    constexpr double kCoarseBohr = 4e-4;
    constexpr double kFineBohr = 2e-4;
    double worst = 0.0;

    for (std::size_t coordinate = 0; coordinate < kCoordinates; ++coordinate)
    {
        const std::size_t atom = coordinate / 3;
        const std::size_t direction = coordinate % 3;
        auto cp = kPositions;
        auto cm = kPositions;
        auto fp = kPositions;
        auto fm = kPositions;
        cp[atom][direction] += kCoarseBohr;
        cm[atom][direction] -= kCoarseBohr;
        fp[atom][direction] += kFineBohr;
        fm[atom][direction] -= kFineBohr;
        const auto gcp = gradientAt(cp);
        const auto gcm = gradientAt(cm);
        const auto gfp = gradientAt(fp);
        const auto gfm = gradientAt(fm);
        ASSERT_EQ(gcp.size(), kCoordinates);
        ASSERT_EQ(gcm.size(), kCoordinates);
        ASSERT_EQ(gfp.size(), kCoordinates);
        ASSERT_EQ(gfm.size(), kCoordinates);
        double columnWorst = 0.0;

        for (std::size_t column = 0; column < kCoordinates; ++column)
        {
            const double coarse = (gcp[column] - gcm[column]) / (2.0 * kCoarseBohr);
            const double fine = (gfp[column] - gfm[column]) / (2.0 * kFineBohr);
            const double difference = (4.0 * fine - coarse) / 3.0;
            const double error = std::abs(total.hessian[coordinate][column] - difference);
            columnWorst = std::max(columnWorst, error);
            worst = std::max(worst, error);
            EXPECT_LE(error, 1e-7)
                << "coordinate " << coordinate << " column " << column << " analytic "
                << total.hessian[coordinate][column] << " finite " << difference;
        }

        std::cout << "[cam-b3lyp water UKS hessian] coordinate " << coordinate
                  << " worst = " << columnWorst << " Hartree/Bohr^2\n";
    }

    std::cout << "[cam-b3lyp water UKS hessian] worst = " << worst << " Hartree/Bohr^2\n";
}

std::string RshNh2UksOracleToml(const std::array<std::array<double, 3>, 3>& positions,
                                std::string_view trailing = {}) {
    std::ostringstream atoms;
    atoms << std::setprecision(17);
    const std::array<std::string_view, 3> symbols{"H", "H", "N"};

    for (std::size_t atom = 0; atom < symbols.size(); ++atom)
    {
        atoms << (atom == 0 ? "[\"" : ", [\"") << symbols[atom] << "\", " << positions[atom][0]
              << ", " << positions[atom][1] << ", " << positions[atom][2] << "]";
    }

    // Radical oracle: the same tighter-than-kTight gate as the water row.
    // The positions are in angstrom, which is also the parser's default.
    return "[molecule]\ncharge = 0\nmultiplicity = 2\nunits = \"angstrom\"\natoms = [" +
           atoms.str() +
           R"(]

[basis]
orbital = "sto-3g"

[method]
type = "uks"
functional = "cam_b3lyp"
fock_builder = "direct"
accuracy = "kTight"
screening_tolerance = 0.0
[scf]
energy_tolerance = 1e-12
density_tolerance = 1e-11
max_iterations = 300
)" + std::string(trailing);
}

// Radical oracle with the NH2 doublet surrogate: same settings as the water
// Hessian row, including the dense grid and the 1e-7 Eh/bohr^2 bound.
TEST(RshScfTest, CamB3LypNh2UksHessianMatchesGradientFiniteDifference) {
    constexpr std::array<std::array<double, 3>, 3> kPositions = {
        {{-1.20, 0.80, 0.0}, {1.30, 0.70, 0.10}, {0.0, 0.0, 0.10}}};
    auto hessianRun =
        RunFile(TempInputPath("validation-nh2-hessian"),
                RshNh2UksOracleToml(kPositions, "[properties]\ntotal_hessian = true\n"));
    ASSERT_TRUE(hessianRun.has_value()) << hessianRun.error().message;
    const qcx::io::RunResult& result = hessianRun->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalHessian.has_value());
    const qcx::io::RunTotalHessian& total = *result.properties->totalHessian;
    constexpr std::size_t kCoordinates = 9;
    ASSERT_EQ(total.hessian.size(), kCoordinates);

    for (const auto& row : total.hessian)
    {
        ASSERT_EQ(row.size(), kCoordinates);
    }

    const auto gradientAt = [&](const std::array<std::array<double, 3>, 3>& positions) {
        auto gradientRun =
            RunFile(TempInputPath("validation-nh2-gradient"),
                    RshNh2UksOracleToml(positions, "[properties]\ntotal_gradient = true\n"));

        if (!gradientRun.has_value())
        {
            ADD_FAILURE() << gradientRun.error().message;
            return std::vector<double>{};
        }

        if (!gradientRun->result.properties.has_value() ||
            !gradientRun->result.properties->totalGradient.has_value())
        {
            ADD_FAILURE() << "no total gradient block";
            return std::vector<double>{};
        }

        return gradientRun->result.properties->totalGradient->gradient;
    };

    constexpr double kCoarseBohr = 4e-4;
    constexpr double kFineBohr = 2e-4;
    const double coarseAngstrom = kCoarseBohr / qcx::molecule::kAngstromToBohr;
    const double fineAngstrom = kFineBohr / qcx::molecule::kAngstromToBohr;
    double worst = 0.0;

    for (std::size_t coordinate = 0; coordinate < kCoordinates; ++coordinate)
    {
        const std::size_t atom = coordinate / 3;
        const std::size_t direction = coordinate % 3;
        auto cp = kPositions;
        auto cm = kPositions;
        auto fp = kPositions;
        auto fm = kPositions;
        cp[atom][direction] += coarseAngstrom;
        cm[atom][direction] -= coarseAngstrom;
        fp[atom][direction] += fineAngstrom;
        fm[atom][direction] -= fineAngstrom;
        const auto gcp = gradientAt(cp);
        const auto gcm = gradientAt(cm);
        const auto gfp = gradientAt(fp);
        const auto gfm = gradientAt(fm);
        ASSERT_EQ(gcp.size(), kCoordinates);
        ASSERT_EQ(gcm.size(), kCoordinates);
        ASSERT_EQ(gfp.size(), kCoordinates);
        ASSERT_EQ(gfm.size(), kCoordinates);
        double columnWorst = 0.0;

        for (std::size_t column = 0; column < kCoordinates; ++column)
        {
            const double coarse = (gcp[column] - gcm[column]) / (2.0 * kCoarseBohr);
            const double fine = (gfp[column] - gfm[column]) / (2.0 * kFineBohr);
            const double difference = (4.0 * fine - coarse) / 3.0;
            const double error = std::abs(total.hessian[coordinate][column] - difference);
            columnWorst = std::max(columnWorst, error);
            worst = std::max(worst, error);
            EXPECT_LE(error, 1e-7)
                << "coordinate " << coordinate << " column " << column << " analytic "
                << total.hessian[coordinate][column] << " finite " << difference;
        }

        std::cout << "[cam-b3lyp NH2 UKS hessian] coordinate " << coordinate
                  << " worst = " << columnWorst << " Hartree/Bohr^2" << std::endl;
    }

    std::cout << "[cam-b3lyp NH2 UKS hessian] worst = " << worst << " Hartree/Bohr^2" << std::endl;
}

TEST(RshScfTest, CamB3LypH2UksHessianIsTranslationInvariant) {
    const std::string toml = R"(
[molecule]
charge = 0
multiplicity = 1
units = "bohr"
atoms = [["H", 0.0, 0.0, 0.0], ["H", 1.4, 0.0, 0.0]]

[basis]
orbital = "sto-3g"

[method]
type = "uks"
functional = "cam_b3lyp"
fock_builder = "direct"
accuracy = "kTight"
screening_tolerance = 0.0
[grid]
radial_points = 20
angular_points = 50
[scf]
energy_tolerance = 1e-10
density_tolerance = 1e-8
max_iterations = 100
[properties]
total_hessian = true
)";
    auto outcome = RunFile(TempInputPath("h2-rs-hessian"), toml);
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    const qcx::io::RunResult& result = outcome->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalHessian.has_value());
    const qcx::io::RunTotalHessian& total = *result.properties->totalHessian;
    constexpr std::size_t kCoordinates = 6;
    ASSERT_EQ(total.hessian.size(), kCoordinates);
    Eigen::MatrixXd matrix(kCoordinates, kCoordinates);

    for (std::size_t row = 0; row < kCoordinates; ++row)
    {
        ASSERT_EQ(total.hessian[row].size(), kCoordinates);

        for (std::size_t column = 0; column < kCoordinates; ++column)
        {
            matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                total.hessian[row][column];
        }
    }

    EXPECT_LE((matrix - matrix.transpose()).cwiseAbs().maxCoeff(), 1e-7);

    for (std::size_t direction = 0; direction < 3; ++direction)
    {
        Eigen::VectorXd translation = Eigen::VectorXd::Zero(kCoordinates);

        for (std::size_t atom = 0; atom < 2; ++atom)
        {
            translation(static_cast<Eigen::Index>(3 * atom + direction)) = 1.0;
        }

        EXPECT_LT((matrix * translation).cwiseAbs().maxCoeff(), 1e-6) << "direction " << direction;
    }
}

TEST(RshScfTest, CamB3LypH2RksXcGradientMatchesTheTotalGradientGridTerm) {
    const std::string toml = R"(
[molecule]
charge = 0
multiplicity = 1
units = "bohr"
atoms = [["H", 0.0, 0.0, 0.0], ["H", 2.5, 0.0, 0.0]]

[basis]
orbital = "sto-3g"

[method]
type = "rks"
functional = "cam_b3lyp"
fock_builder = "direct"
accuracy = "kTight"
screening_tolerance = 0.0
[grid]
radial_points = 20
angular_points = 50
[scf]
energy_tolerance = 1e-10
density_tolerance = 1e-8
max_iterations = 100
[properties]
xc_gradient = true
total_gradient = true
)";
    auto outcome = RunFile(TempInputPath("h2-rs-xc-gradient"), toml);
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    const qcx::io::RunResult& result = outcome->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->xcGradient.has_value());
    ASSERT_TRUE(result.properties->totalGradient.has_value());
    const qcx::io::RunTotalGradient& total = *result.properties->totalGradient;
    ASSERT_TRUE(total.terms.xc.has_value());
    const std::vector<double>& gradient = result.properties->xcGradient->gradient;
    const std::vector<double>& gridTerm = *total.terms.xc;
    ASSERT_EQ(gradient.size(), 6u);
    ASSERT_EQ(gridTerm.size(), 6u);
    double worst = 0.0;
    double magnitude = 0.0;

    for (std::size_t coordinate = 0; coordinate < gradient.size(); ++coordinate)
    {
        worst = std::max(worst, std::abs(gradient[coordinate] - gridTerm[coordinate]));
        magnitude = std::max(magnitude, std::abs(gridTerm[coordinate]));
    }

    EXPECT_GT(magnitude, 1e-4);
    EXPECT_LE(worst, 1e-9 * std::max(1.0, magnitude));
    EXPECT_NE(result.properties->xcGradient->energyHartree, 0.0);
}

TEST(RshScfTest, CamB3LypH2RksStaticPolarizabilityAndStabilityRun) {
    const std::string toml = R"(
[molecule]
charge = 0
multiplicity = 1
units = "bohr"
atoms = [["H", 0.0, 0.0, 0.0], ["H", 1.4, 0.0, 0.0]]

[basis]
orbital = "sto-3g"

[method]
type = "rks"
functional = "cam_b3lyp"
fock_builder = "direct"
accuracy = "kTight"
screening_tolerance = 0.0
[grid]
radial_points = 20
angular_points = 50
[scf]
energy_tolerance = 1e-10
density_tolerance = 1e-8
max_iterations = 100
[properties]
static_polarizability = true
stability = true
)";
    auto outcome = RunFile(TempInputPath("h2-rs-polar-stability"), toml);
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    const qcx::io::RunResult& result = outcome->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->staticPolarizability.has_value());
    const qcx::io::RunStaticPolarizability& polar = *result.properties->staticPolarizability;
    ASSERT_EQ(polar.tensor.size(), 3u);

    for (const std::vector<double>& row : polar.tensor)
    {
        ASSERT_EQ(row.size(), 3u);

        for (const double value : row)
        {
            EXPECT_TRUE(std::isfinite(value));
        }
    }

    EXPECT_LT(polar.responseAsymmetry, 1e-7);
    EXPECT_GT(polar.responseKernelCalls, 0u);
    ASSERT_TRUE(result.properties->stability.has_value());
    const std::vector<qcx::io::RunStabilityChannel>& channels = *result.properties->stability;
    ASSERT_EQ(channels.size(), 4u);

    for (const qcx::io::RunStabilityChannel& channel : channels)
    {
        EXPECT_TRUE(channel.coupling == "singlet" || channel.coupling == "triplet");
        EXPECT_TRUE(channel.symmetry == "plus" || channel.symmetry == "minus");
        EXPECT_TRUE(std::isfinite(channel.lowestEigenvalue));
        EXPECT_TRUE(std::isfinite(channel.residual));
        EXPECT_GT(channel.builderCalls, 0u);
    }
}

} // namespace
