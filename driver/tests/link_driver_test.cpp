// The LinK driver checks: the analytic gradient against a five-point central
// finite difference of the LinK SCF energies at kNormal, and the unrestricted
// run's link_quartets total against the per-build trace rows.
//
// Water in the canonical atom order is the gradient fixture: STO-3G checks
// every Cartesian component with displaced geometries that break symmetry, and
// def2-SVP checks the symmetry-independent components along symmetry-preserving
// collective displacements (the symmetry-broken geometries take the
// unsymmetrised path and cost an order of magnitude more). The step is stated
// in Bohr, at or above 1e-3 Bohr.

#include "qcx/driver/run_driver.hpp"
#include "qcx/io/parse_input.hpp"
#include "qcx/io/run_input.hpp"
#include "qcx/io/validate_input.hpp"
#include "qcx/molecule/molecule.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iomanip>
#include <iostream>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <string_view>

namespace {

using WaterAngstromPositions = std::array<std::array<double, 3>, 3>;

// One unique .toml per call, so a row never reads another row's bytes.
std::filesystem::path TempInputPath(std::string_view tag) {
    static int counter = 0;
    return std::filesystem::temp_directory_path() /
           ("qcx-link-gradient-" + std::string(tag) + "-" + std::to_string(counter++) + ".toml");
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

// Water in canonical molecule order (H at y = -0.757, H at y = +0.757, O).
constexpr WaterAngstromPositions kCanonicalWaterAngstrom{
    {{0.0, -0.757, -0.469}, {0.0, 0.757, -0.469}, {0.0, 0.0, 0.117}}};

std::string WaterLinkToml(const WaterAngstromPositions& positions,
                          std::string_view basis,
                          bool gradient) {
    static constexpr std::array<std::string_view, 3> kSymbols{"H", "H", "O"};

    std::ostringstream text;
    text << "[molecule]\ncharge = 0\nmultiplicity = 1\natoms = [";

    for (std::size_t atom = 0; atom < kSymbols.size(); ++atom)
    {
        text << (atom == 0 ? "[\"" : ", [\"") << kSymbols[atom] << "\", " << std::setprecision(17)
             << positions[atom][0] << ", " << positions[atom][1] << ", " << positions[atom][2]
             << "]";
    }

    // The SCF gate is the kTight ladder rung (1e-10/1e-8): the finite
    // difference divides the SCF energy noise by the step, so the tighter rung
    // keeps that floor below the bar. The method accuracy stays kNormal.
    text << "]\n\n[basis]\norbital = \"" << basis << "\"\n\n[method]\ntype = \"rhf\"\n"
         << "accuracy = \"kNormal\"\n\n[builder]\nexchange_screen = \"link\"\n\n[scf]\n"
         << "energy_tolerance = 1e-10\ndensity_tolerance = 1e-8\n"
         << "max_iterations = 200\n";

    if (gradient)
    {
        text << "\n[properties]\ntotal_gradient = true\n";
    }

    return text.str();
}

// Runs the gradient and checks the record and the symmetry relations of the
// canonical water geometry (C2v: x components zero, the hydrogens' y
// components opposite, their z components equal).
qcx::Result<qcx::io::RunTotalGradient> RunWaterLinkGradient(const WaterAngstromPositions& positions,
                                                            std::string_view basis,
                                                            std::string_view tag) {
    const auto path = TempInputPath(tag);
    auto run = RunFile(path, WaterLinkToml(positions, basis, true));

    if (!run.has_value())
    {
        return std::unexpected(run.error());
    }

    const qcx::io::RunResult& result = run->result;

    if (!result.properties.has_value() || !result.properties->totalGradient.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the requested total_gradient is absent"});
    }

    const qcx::io::RunTotalGradient& total = *result.properties->totalGradient;
    const nlohmann::json document = nlohmann::json::parse(run->json);
    const nlohmann::json& axes = document.at("builder_axes");

    if (axes.at("exchange_screen").get<std::string>() != "link" ||
        axes.at("link_quartets").get<std::size_t>() == 0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "the gradient run did not record the LinK screen"});
    }

    return total;
}

TEST(LinkGradientTest, FivePointFiniteDifferenceCoversEveryComponentOnWaterSto3g) {
    auto gradient = RunWaterLinkGradient(kCanonicalWaterAngstrom, "sto-3g", "sto-gradient");
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    const qcx::io::RunTotalGradient& total = *gradient;
    const std::size_t expected = std::size_t{3} * kCanonicalWaterAngstrom.size();
    ASSERT_EQ(total.gradient.size(), expected);

    constexpr double kBohrStep = 2e-3;
    constexpr double kAgreement = 1e-6;
    const double stepAngstrom = kBohrStep / qcx::molecule::kAngstromToBohr;
    double worst = 0.0;

    for (std::size_t atom = 0; atom < kCanonicalWaterAngstrom.size(); ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            double energies[4] = {};

            for (std::size_t shift = 0; shift < 4; ++shift)
            {
                static constexpr std::array<double, 4> kOffsets{-2.0, -1.0, 1.0, 2.0};
                WaterAngstromPositions displaced = kCanonicalWaterAngstrom;
                displaced[atom][direction] += kOffsets[shift] * stepAngstrom;

                const auto path = TempInputPath("sto-energy-displaced");
                auto energy = RunFile(path, WaterLinkToml(displaced, "sto-3g", false));
                ASSERT_TRUE(energy.has_value()) << energy.error().message;
                energies[shift] = energy->result.totalEnergyHartree;
            }

            const double difference =
                (energies[0] - 8.0 * energies[1] + 8.0 * energies[2] - energies[3]) /
                (12.0 * kBohrStep);
            const std::size_t entry = 3 * atom + direction;
            worst = std::max(worst, std::abs(total.gradient[entry] - difference));

            EXPECT_NEAR(total.gradient[entry], difference, kAgreement)
                << "atom " << atom << ", direction " << direction;
        }
    }

    std::cout << "[link gradient sto-3g] h = " << kBohrStep
              << " Bohr worst |analytic - five-point| = " << worst << " Hartree/Bohr\n";
}

TEST(LinkGradientTest, FivePointFiniteDifferenceAlongSymmetryModesOnWaterDef2Svp) {
    auto gradient = RunWaterLinkGradient(kCanonicalWaterAngstrom, "def2-svp", "svp-gradient");
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    const qcx::io::RunTotalGradient& total = *gradient;
    const std::size_t expected = std::size_t{3} * kCanonicalWaterAngstrom.size();
    ASSERT_EQ(total.gradient.size(), expected);

    // The symmetry relations pin the components the collective displacements
    // cannot see: x vanishes on every atom, the hydrogens' y components are
    // opposite, and their z components equal.
    for (std::size_t atom = 0; atom < kCanonicalWaterAngstrom.size(); ++atom)
    {
        EXPECT_NEAR(total.gradient[3 * atom], 0.0, 1e-8) << "atom " << atom << " x";
    }

    EXPECT_NEAR(total.gradient[3 * 0 + 1] + total.gradient[3 * 1 + 1], 0.0, 1e-8);
    EXPECT_NEAR(total.gradient[3 * 0 + 2] - total.gradient[3 * 1 + 2], 0.0, 1e-8);
    EXPECT_NEAR(total.gradient[6 + 1], 0.0, 1e-8);
    EXPECT_NEAR(2.0 * total.gradient[3 * 0 + 2] + total.gradient[3 * 2 + 2], 0.0, 1e-8)
        << "translation invariance along z";

    // Three symmetry-preserving collective modes: the hydrogens opening
    // symmetrically in y, both hydrogens shifting in z, and oxygen shifting
    // in z. Each displaced geometry keeps the C2v symmetry, so the energy runs
    // stay on the symmetry-reduced path; the mode vectors span the
    // symmetry-allowed gradient subspace.
    static constexpr std::array<WaterAngstromPositions, 3> kModes{{
        {{{0.0, -1.0, 0.0}, {0.0, 1.0, 0.0}, {0.0, 0.0, 0.0}}},
        {{{0.0, 0.0, 1.0}, {0.0, 0.0, 1.0}, {0.0, 0.0, 0.0}}},
        {{{0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}, {0.0, 0.0, 1.0}}},
    }};

    constexpr double kBohrStep = 2e-3;
    constexpr double kAgreement = 1e-6;
    const double stepAngstrom = kBohrStep / qcx::molecule::kAngstromToBohr;
    double worst = 0.0;

    for (std::size_t modeIndex = 0; modeIndex < kModes.size(); ++modeIndex)
    {
        double energies[4] = {};

        for (std::size_t shift = 0; shift < 4; ++shift)
        {
            static constexpr std::array<double, 4> kOffsets{-2.0, -1.0, 1.0, 2.0};
            WaterAngstromPositions displaced = kCanonicalWaterAngstrom;

            for (std::size_t atom = 0; atom < kCanonicalWaterAngstrom.size(); ++atom)
            {
                for (std::size_t direction = 0; direction < 3; ++direction)
                {
                    displaced[atom][direction] +=
                        kOffsets[shift] * stepAngstrom * kModes[modeIndex][atom][direction];
                }
            }

            const auto path = TempInputPath("svp-energy-displaced");
            auto energy = RunFile(path, WaterLinkToml(displaced, "def2-svp", false));
            ASSERT_TRUE(energy.has_value()) << energy.error().message;
            energies[shift] = energy->result.totalEnergyHartree;
        }

        const double difference =
            (energies[0] - 8.0 * energies[1] + 8.0 * energies[2] - energies[3]) /
            (12.0 * kBohrStep);
        double analytic = 0.0;

        for (std::size_t atom = 0; atom < kCanonicalWaterAngstrom.size(); ++atom)
        {
            for (std::size_t direction = 0; direction < 3; ++direction)
            {
                analytic +=
                    total.gradient[3 * atom + direction] * kModes[modeIndex][atom][direction];
            }
        }

        worst = std::max(worst, std::abs(analytic - difference));
        EXPECT_NEAR(analytic, difference, kAgreement) << "mode " << modeIndex;
    }

    std::cout << "[link gradient def2-svp] h = " << kBohrStep
              << " Bohr worst |analytic - five-point| = " << worst << " Hartree/Bohr\n";
}

TEST(LinkDriverTest, QfmmCoulombHalfPairsWithDirectLinkExchange) {
    const auto path = TempInputPath("qfmm-link");
    auto outcome = RunFile(path, R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
accuracy = "kNormal"

[builder]
coulomb_half = "qfmm"
exchange_half = "direct"
exchange_screen = "link"

[scf]
energy_tolerance = 1e-8
density_tolerance = 1e-6
max_iterations = 200
use_diis = true
)");
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;

    const auto& plan = outcome->result.fockPlan;
    ASSERT_TRUE(plan.has_value());
    EXPECT_TRUE(plan->mixed);
    EXPECT_EQ(plan->coulomb.provider, "qfmm");
    ASSERT_TRUE(plan->exchange.has_value());
    EXPECT_EQ(plan->exchange->provider, "direct");
    EXPECT_NE(std::find(plan->constraints.begin(), plan->constraints.end(), "exchange_screen"),
              plan->constraints.end());
    EXPECT_TRUE(outcome->result.converged);

    const nlohmann::json document = nlohmann::json::parse(outcome->json);
    const nlohmann::json& axes = document.at("builder_axes");
    EXPECT_EQ(axes.at("exchange_screen").get<std::string>(), "link");
    EXPECT_EQ(axes.at("integral_family").get<std::string>(), "qfmm");
    EXPECT_GT(axes.at("link_quartets").get<std::size_t>(), 0u);
}

std::size_t ParseTraceQuartets(const std::string& line) {
    static constexpr std::string_view kKey = " link_quartets=";
    const std::size_t at = line.find(kKey);

    if (at == std::string::npos)
    {
        return 0;
    }

    const std::size_t start = at + kKey.size();
    const std::size_t end = line.find(' ', start);
    return static_cast<std::size_t>(
        std::stoull(line.substr(start, end == std::string::npos ? end : end - start)));
}

TEST(LinkDriverTest, UnrestrictedRunTotalMatchesTheTraceRows) {
    const std::filesystem::path tracePath = TempInputPath("uhf-trace").replace_extension(".csv");
    const std::string statsPath = tracePath.string() + ".stats";
    std::string traceName = tracePath.string();
    std::replace(traceName.begin(), traceName.end(), '\\', '/');
    std::ostringstream toml;
    toml << "[molecule]\ncharge = 0\nmultiplicity = 1\n"
         << "atoms = [[\"H\", 0.0, 0.0, 0.0], [\"H\", 0.0, 0.0, 0.74]]\n\n"
         << "[basis]\norbital = \"sto-3g\"\n\n"
         << "[method]\ntype = \"uhf\"\naccuracy = \"kNormal\"\n\n"
         << "[builder]\nexchange_screen = \"link\"\n\n"
         << "[scf]\nenergy_tolerance = 1e-8\ndensity_tolerance = 1e-6\nmax_iterations = 100\n"
         << "trace_file = \"" << traceName << "\"\n";
    const auto path = TempInputPath("uhf");
    auto outcome = RunFile(path, toml.str());
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;

    const nlohmann::json document = nlohmann::json::parse(outcome->json);
    const nlohmann::json& axes = document.at("builder_axes");
    ASSERT_EQ(axes.at("exchange_screen").get<std::string>(), "link");
    ASSERT_TRUE(axes.contains("link_quartets"));
    const std::size_t runTotal = axes.at("link_quartets").get<std::size_t>();
    EXPECT_GT(runTotal, 0u);

    std::ifstream stats(statsPath);
    ASSERT_TRUE(stats.is_open()) << "missing trace stats file " << statsPath;
    std::string line;
    std::size_t traceTotal = 0;
    std::size_t rows = 0;
    bool sawScfFull = false;
    bool sawScfIncrement = false;

    while (std::getline(stats, line))
    {
        if (line.find("call=") != 0)
        {
            continue;
        }

        ++rows;
        traceTotal += ParseTraceQuartets(line);
        const bool scfFull = line.find(" link_density_kind=scf-full") != std::string::npos;
        const bool scfIncrement =
            line.find(" link_density_kind=scf-increment") != std::string::npos;
        EXPECT_TRUE(scfFull || scfIncrement)
            << "the SCF trace row must state its scf-* density provenance";
        sawScfFull = sawScfFull || scfFull;
        sawScfIncrement = sawScfIncrement || scfIncrement;
    }

    EXPECT_GT(rows, 0u);
    EXPECT_TRUE(sawScfFull || sawScfIncrement);
    EXPECT_EQ(runTotal, traceTotal) << "the run total must equal the trace rows' sum";
    std::error_code ignored;
    std::filesystem::remove(statsPath, ignored);
    std::filesystem::remove(statsPath.substr(0, statsPath.size() - 6), ignored);
}

} // namespace
