// Item 2.3 properties (schema 57) started from a user's INPUT FILE: one .toml
// on disk, driven exactly as `qcx run <file.toml>` drives it, and the block
// read back both from the structured record and from its JSON text.
//
// The acceptance is four claims. First, an rhf run that asks for the analytic
// Hessian, the static polarizability and the stability channels records all
// three blocks and the JSON carries them under their schema names. Second, an
// uhf run takes the spin-resolved entries and records the spin-reference
// members and the unrestricted stability channels. Third, a run that asks for
// none of the three carries none of the blocks. Fourth, a fitted builder is
// refused by name before any exact-direct property assembly runs.

#include "qcx/driver/run_driver.hpp"
#include "qcx/io/parse_input.hpp"
#include "qcx/io/run_input.hpp"
#include "qcx/io/validate_input.hpp"
#include "qcx/properties/refusals.hpp"

#include <cmath>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace {

std::filesystem::path TempInputPath(std::string_view tag) {
    static int counter = 0;
    return std::filesystem::temp_directory_path() /
           ("qcx-spin-properties-" + std::string(tag) + "-" + std::to_string(counter++) + ".toml");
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
           R"(accuracy = "kNormal"
)" + std::string(trailing);
}

constexpr std::string_view kRhfBody = R"(type = "rhf"
fock_builder = "direct"
)";

constexpr std::string_view kUhfBody = R"(type = "uhf"
fock_builder = "direct"
)";

constexpr std::string_view kRequest = R"([properties]
total_hessian = true
static_polarizability = true
stability = true
)";

} // namespace

TEST(SpinPropertiesTest, TheRequestedBlocksAreEmittedFromAUserInputFile) {
    const auto path = TempInputPath("rhf");
    auto outcome = RunFile(path, HydrogenToml(kRhfBody, kRequest));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;

    const qcx::io::RunResult& result = outcome->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalHessian.has_value());
    ASSERT_TRUE(result.properties->staticPolarizability.has_value());
    ASSERT_TRUE(result.properties->stability.has_value());

    const qcx::io::RunTotalHessian& hessian = *result.properties->totalHessian;
    ASSERT_EQ(hessian.hessian.size(), 6u);

    for (const auto& row : hessian.hessian)
    {
        ASSERT_EQ(row.size(), 6u);
    }

    for (std::size_t row = 0; row < 6; ++row)
    {
        for (std::size_t column = 0; column < 6; ++column)
        {
            EXPECT_NEAR(hessian.hessian[row][column], hessian.hessian[column][row], 1e-8)
                << "row " << row << " column " << column;
        }
    }

    const qcx::io::RunStaticPolarizability& polar = *result.properties->staticPolarizability;
    ASSERT_EQ(polar.tensor.size(), 3u);

    for (const auto& row : polar.tensor)
    {
        ASSERT_EQ(row.size(), 3u);
    }

    EXPECT_LE(polar.responseAsymmetry, 1e-7);

    const std::vector<qcx::io::RunStabilityChannel>& channels = *result.properties->stability;
    ASSERT_EQ(channels.size(), 4u);
    int singlet = 0;
    int triplet = 0;

    for (const auto& channel : channels)
    {
        if (channel.coupling == "singlet")
        {
            ++singlet;
        } else if (channel.coupling == "triplet")
        { ++triplet; }

        EXPECT_TRUE(channel.symmetry == "plus" || channel.symmetry == "minus") << channel.symmetry;
        EXPECT_GE(channel.residual, 0.0);
    }

    EXPECT_EQ(singlet, 2);
    EXPECT_EQ(triplet, 2);

    const std::string& json = outcome->json;
    EXPECT_NE(json.find("\"total_hessian\""), std::string::npos);
    EXPECT_NE(json.find("\"static_polarizability\""), std::string::npos);
    EXPECT_NE(json.find("\"stability\""), std::string::npos);
}

TEST(SpinPropertiesTest, TheUnrestrictedBlocksAreEmittedWithSpinReferenceMembers) {
    const auto path = TempInputPath("uhf");
    auto outcome = RunFile(path, HydrogenToml(kUhfBody, kRequest));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;

    const qcx::io::RunResult& result = outcome->result;
    ASSERT_TRUE(result.properties.has_value());
    ASSERT_TRUE(result.properties->totalHessian.has_value());
    ASSERT_TRUE(result.properties->staticPolarizability.has_value());
    ASSERT_TRUE(result.properties->stability.has_value());

    const qcx::io::RunTotalHessian& hessian = *result.properties->totalHessian;
    EXPECT_EQ(hessian.referenceKind, std::optional<std::string>{"unrestricted"});
    EXPECT_TRUE(hessian.spinSquared.has_value());
    EXPECT_EQ(hessian.numOccupiedBeta, std::optional<std::size_t>{1});

    const qcx::io::RunStaticPolarizability& polar = *result.properties->staticPolarizability;
    EXPECT_EQ(polar.referenceKind, std::optional<std::string>{"unrestricted"});

    const std::vector<qcx::io::RunStabilityChannel>& channels = *result.properties->stability;
    ASSERT_EQ(channels.size(), 2u);

    for (const auto& channel : channels)
    {
        EXPECT_EQ(channel.coupling, "unrestricted");
        EXPECT_TRUE(channel.symmetry == "plus" || channel.symmetry == "minus") << channel.symmetry;
    }
}

TEST(SpinPropertiesTest, APlainRunCarriesNoneOfTheSpinPropertiesBlocks) {
    const auto path = TempInputPath("absent");
    auto outcome = RunFile(path, HydrogenToml(kRhfBody));
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
    ASSERT_TRUE(outcome->result.properties.has_value());
    EXPECT_FALSE(outcome->result.properties->totalHessian.has_value());
    EXPECT_FALSE(outcome->result.properties->staticPolarizability.has_value());
    EXPECT_FALSE(outcome->result.properties->stability.has_value());
    EXPECT_EQ(outcome->json.find("total_hessian"), std::string::npos);
    EXPECT_EQ(outcome->json.find("static_polarizability"), std::string::npos);
    EXPECT_EQ(outcome->json.find("\"stability\""), std::string::npos);
}

TEST(SpinPropertiesTest, AFittedBuilderIsRefusedByNameBeforeEachAssembly) {
    const std::pair<std::string_view, std::string_view> rows[] = {
        {"total_hessian", "properties.total_hessian"},
        {"static_polarizability", "properties.static_polarizability"},
        {"stability", "properties.stability"}};

    for (const auto& [key, messageKey] : rows)
    {
        const auto path = TempInputPath("fitted");
        auto outcome = RunFile(path,
                               HydrogenToml(R"(type = "rhf"
fock_builder = "ri_j_link"
)",
                                            "[properties]\n" + std::string(key) + " = true\n"));
        ASSERT_FALSE(outcome.has_value())
            << key << ": a fitted reference reached the exact-direct assembly";
        EXPECT_EQ(outcome.error().id, qcx::properties::refusal::kResponseReferenceRouteUnserved.id)
            << key << ": " << outcome.error().message;
        EXPECT_NE(outcome.error().message.find(messageKey), std::string::npos)
            << key << ": " << outcome.error().message;
    }
}

TEST(SpinPropertiesTest, ANonConvergedScfIsRefusedByName) {
    const auto path = TempInputPath("non-converged");
    auto outcome = RunFile(path,
                           HydrogenToml(kRhfBody,
                                        "[properties]\ntotal_hessian = true\n"
                                        "[scf]\nmax_iterations = 1\n"));
    ASSERT_FALSE(outcome.has_value()) << "a non-converged reference produced a Hessian";
    EXPECT_NE(outcome.error().message.find("properties.total_hessian:"), std::string::npos)
        << outcome.error().message;
    EXPECT_NE(outcome.error().message.find("converged = false"), std::string::npos)
        << outcome.error().message;
}
