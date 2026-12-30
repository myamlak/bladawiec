// Excited states with every builder of the SCF, and with their trial vectors in
// files. The response must be the derivative of the energy of its own SCF: the
// reference Fock is built again with the builders of the response, and the
// stationarity gate of 1e-7 Hartree fails when the two differ.

#include "qcx/driver/refusals.hpp"
#include "qcx/driver/run_driver.hpp"
#include "qcx/io/parse_input.hpp"
#include "qcx/io/validate_input.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/response/refusals.hpp"

#include <cmath>
#include <cstddef>
#include <filesystem>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <string>
#include <string_view>

namespace {

qcx::Result<qcx::io::RunResult> Calculate(const std::string& toml) {
    auto input = qcx::io::ParseRunInput(toml);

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

    auto outcome = qcx::driver::RunDriverOutcome(*input);

    if (!outcome.has_value())
    {
        return std::unexpected(outcome.error());
    }

    return std::move(outcome->result);
}

std::string Water(std::string_view method, std::string_view blocks) {
    return "[molecule]\nunits = \"bohr\"\natoms = [[\"O\", 0.0, 0.0, 0.2], "
           "[\"H\", 0.1, 1.45, -0.9], [\"H\", 0.0, -1.4, -0.95]]\n"
           "[basis]\norbital = \"sto-3g\"\n[method]\naccuracy = \"kTight\"\n" +
           std::string(method) +
           "[scf]\nmax_iterations = 200\nenergy_tolerance = 1e-10\ndensity_tolerance = 1e-8\n" +
           std::string(blocks);
}

struct Route {
    std::string_view name;
    std::string_view method;
    std::string_view builder;
    std::string_view coulomb;
    std::string_view exchange;
    double tolerance; // of the energies against the direct ones, Hartree
};

constexpr Route kRoutes[] = {
    {"ri_j_link", "fock_builder = \"ri_j_link\"\n", "", "ri_j", "direct", 5e-4},
    {"ri_jk", "fock_builder = \"ri_jk\"\n", "", "ri_j", "ri_k", 5e-4},
    {"qfmm", "fock_builder = \"qfmm\"\n", "", "qfmm", "direct", 1e-5},
    {"direct with LinK",
     "",
     "[builder]\ncoulomb_half = \"direct\"\nexchange_half = \"direct\"\n"
     "exchange_screen = \"link\"\n",
     "direct",
     "link",
     1e-7},
    {"direct and sn-K",
     "",
     "[builder]\ncoulomb_half = \"direct\"\nexchange_half = \"sn_k\"\n",
     "direct",
     "sn_k",
     5e-4},
    {"RI-J and sn-K",
     "",
     "[builder]\ncoulomb_half = \"ri_j_link\"\nexchange_half = \"sn_k\"\n",
     "ri_j",
     "sn_k",
     5e-4},
};

// A fresh directory that goes away with the test.
class TemporaryDirectory {
public:
    explicit TemporaryDirectory(std::string_view name) :
        _path(std::filesystem::temp_directory_path() / std::string("qcx-").append(name)) {
        std::filesystem::remove_all(_path);
        std::filesystem::create_directories(_path);
    }

    ~TemporaryDirectory() {
        std::error_code ignored;
        std::filesystem::remove_all(_path, ignored);
    }

    TemporaryDirectory(const TemporaryDirectory&) = delete;
    TemporaryDirectory& operator=(const TemporaryDirectory&) = delete;

    [[nodiscard]] std::string Key() const {
        return "store_directory = \"" + _path.generic_string() + "\"\n";
    }

    [[nodiscard]] bool Empty() const {
        return std::filesystem::is_empty(_path);
    }

private:
    std::filesystem::path _path;
};

} // namespace

TEST(ExcitedStatesBuildersTest, EveryBuilderOfTheScfServesItsResponse) {
    constexpr std::string_view kStates = "[excited_states]\nroots = 3\nmethod = \"rpa\"\n";
    const auto exact = Calculate(Water("type = \"rhf\"\nfock_builder = \"direct\"\n", kStates));
    ASSERT_TRUE(exact.has_value()) << exact.error().message;
    const auto& reference = *exact->properties->excitedStates;
    EXPECT_EQ(reference.response.coulomb, "direct");
    EXPECT_EQ(reference.response.exchange, "direct");
    EXPECT_GT(reference.response.quartets, 0U);

    for (const Route& route : kRoutes)
    {
        SCOPED_TRACE(route.name);
        const auto run = Calculate(Water("type = \"rhf\"\n" + std::string(route.method),
                                         std::string(route.builder) + std::string(kStates)));
        ASSERT_TRUE(run.has_value()) << run.error().message;
        const auto& excited = *run->properties->excitedStates;
        EXPECT_EQ(excited.response.coulomb, route.coulomb);
        EXPECT_EQ(excited.response.exchange, route.exchange);
        EXPECT_LT(excited.stationarityResidual, 1e-7);
        ASSERT_EQ(excited.states.size(), reference.states.size());

        for (std::size_t i = 0; i < reference.states.size(); ++i)
        {
            EXPECT_NEAR(
                excited.states[i].energyHartree, reference.states[i].energyHartree, route.tolerance)
                << i;
        }

        // The plan names the same families, and that they were no choice.
        ASSERT_TRUE(run->plan.has_value() && run->plan->response.has_value());
        const auto& axes = run->plan->response->axes;
        ASSERT_EQ(axes.size(), 4U);
        EXPECT_EQ(axes[0].value, route.coulomb);
        EXPECT_EQ(axes[1].value, route.exchange);
        EXPECT_EQ(axes[0].source, "reference");
        EXPECT_EQ(axes[1].source, "reference");
    }
}

TEST(ExcitedStatesBuildersTest, OpenShellsAndDensityFunctionalsUseTheirBuildersToo) {
    constexpr std::string_view kTriplet =
        "[molecule]\nunits = \"bohr\"\nmultiplicity = 3\n"
        "atoms = [[\"C\", 0.0, 0.0, 0.2], [\"H\", 0.1, 1.85, -0.6], [\"H\", 0.0, -1.8, -0.65]]\n"
        "[basis]\norbital = \"sto-3g\"\n[method]\naccuracy = \"kTight\"\n"
        "fock_builder = \"ri_j_link\"\n";
    constexpr std::string_view kScf =
        "[scf]\nmax_iterations = 300\nenergy_tolerance = 1e-10\ndensity_tolerance = 1e-8\n";

    struct Case {
        std::string_view method;
        std::string_view states;
    };

    // A restricted open-shell reference serves spin-flip states only.
    constexpr Case kCases[] = {
        {"type = \"uhf\"\n", ""},
        {"type = \"rohf\"\n", "coupling = \"spin_flip\"\n[symmetry]\nfull_group = false\n"},
        {"type = \"uks\"\nfunctional = \"pbe0\"\n", ""},
    };

    for (const Case& open : kCases)
    {
        SCOPED_TRACE(open.method);
        const auto run =
            Calculate(std::string(kTriplet) + std::string(open.method) + std::string(kScf) +
                      "[excited_states]\nroots = 2\n" + std::string(open.states));
        ASSERT_TRUE(run.has_value()) << run.error().message;
        const auto& excited = *run->properties->excitedStates;
        EXPECT_EQ(excited.response.coulomb, "ri_j");
        EXPECT_LT(excited.stationarityResidual, 1e-7);
        EXPECT_GE(excited.states.size(), 2U);
    }
}

TEST(ExcitedStatesBuildersTest, FilesGiveTheStatesOfMemory) {
    const TemporaryDirectory directory("excited-files");
    const std::string method = "type = \"rhf\"\nfock_builder = \"direct\"\n";
    const std::string states = "[excited_states]\nroots = 3\nbatch = 2\n";
    const auto memory = Calculate(Water(method, states + "store = \"in_memory\"\n"));
    const auto files = Calculate(Water(method, states + "store = \"disk\"\n" + directory.Key()));
    ASSERT_TRUE(memory.has_value()) << memory.error().message;
    ASSERT_TRUE(files.has_value()) << files.error().message;
    const auto& one = *memory->properties->excitedStates;
    const auto& two = *files->properties->excitedStates;
    ASSERT_EQ(one.states.size(), two.states.size());

    for (std::size_t i = 0; i < one.states.size(); ++i)
    {
        EXPECT_EQ(one.states[i].energyHartree, two.states[i].energyHartree) << i;
        EXPECT_EQ(one.states[i].oscillatorStrength, two.states[i].oscillatorStrength) << i;
    }

    EXPECT_EQ(one.iterations, two.iterations);
    EXPECT_EQ(one.response.bytesWritten, 0U);
    EXPECT_GT(two.response.bytesWritten, 0U);
    EXPECT_GT(two.response.bytesRead, 0U);
    EXPECT_EQ(two.response.batch, 2U);
    // The last iteration converges and needs no checkpoint.
    EXPECT_EQ(two.response.checkpoints + 1U, two.iterations);
    EXPECT_LT(two.response.peakMemoryBytes, one.response.peakMemoryBytes);
    EXPECT_TRUE(directory.Empty());

    // The counts of the run stay within the ones of the plan.
    const auto& planned = files->plan->response->candidates;
    ASSERT_EQ(planned.size(), 1U);
    EXPECT_LE(two.response.peakMemoryBytes, planned[0].memoryBytes);
    EXPECT_LE(two.response.peakDiskBytes, planned[0].diskBytes);
}

TEST(ExcitedStatesBuildersTest, TheDocumentCarriesPlanAndWork) {
    auto input = qcx::io::ParseRunInput(
        Water("type = \"rhf\"\nfock_builder = \"direct\"\n", "[excited_states]\nroots = 1\n"));
    ASSERT_TRUE(input.has_value()) << input.error().message;
    auto outcome = qcx::driver::RunDriverOutcome(*input);
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    const auto document = nlohmann::json::parse(SerializeRunResultJson(outcome->result));
    const auto& work = document.at("excited_states").at("response");
    EXPECT_EQ(work.at("store"), "in_memory");
    EXPECT_EQ(work.at("batch"), 32);
    const auto& plan = document.at("plan");
    EXPECT_EQ(plan.at("version"), 2);
    EXPECT_EQ(plan.at("axes").size(), 5U);
    const auto& response = plan.at("response");
    EXPECT_EQ(response.at("candidates").size(), 6U);
    EXPECT_TRUE(response.at("calibration").is_null());
    EXPECT_FALSE(response.at("candidates").at(0).contains("predictedSeconds"));
}

TEST(ExcitedStatesBuildersTest, WhatDoesNotFitIsRefusedBeforeTheScf) {
    // One iteration cannot converge: these refusals come before the SCF.
    constexpr std::string_view kMethod =
        "[molecule]\nunits = \"bohr\"\n"
        "atoms = [[\"H\", 0.0, 0.0, 0.0], [\"H\", 0.0, 0.0, 1.4]]\n"
        "[basis]\norbital = \"sto-3g\"\n[method]\n"
        "accuracy = \"kNormal\"\ntype = \"rhf\"\n";
    constexpr std::string_view kOneIteration = "[scf]\nmax_iterations = 1\n";
    const auto gradient =
        Calculate(std::string(kMethod) + "fock_builder = \"ri_j_link\"\n" +
                  std::string(kOneIteration) + "[excited_states]\nroots = 1\ngradient_root = 1\n");
    ASSERT_FALSE(gradient.has_value());
    EXPECT_EQ(gradient.error().id, qcx::properties::refusal::kResponseReferenceRouteUnserved.id);

    const TemporaryDirectory directory("excited-limit");
    const auto disk = Calculate(std::string(kMethod) + "fock_builder = \"direct\"\n" +
                                std::string(kOneIteration) +
                                "[excited_states]\nroots = 1\nstore = \"disk\"\n"
                                "disk_limit_gib = 1e-9\n" +
                                directory.Key());
    ASSERT_FALSE(disk.has_value());
    EXPECT_EQ(disk.error().id, qcx::driver::refusal::kPlanBudgetExceeded.id);
}
