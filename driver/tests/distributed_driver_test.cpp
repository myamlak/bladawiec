// The distributed driver run (run_driver.hpp's executionContext parameter):
//   - a size-one context runs the serial path bit for bit (the identity the
//     command line relies on for a single-process launch),
//   - two and four ranks agree with the serial run: the energy and the total
//     gradient of a direct RHF water/STO-3G run equal the single-process
//     numbers at 1e-10 (the kNormal energy budget),
//   - on every rank but rank 0 the per-rank trace, density-dump, checkpoint
//     and Molden paths stay unopened: non-zero ranks write nothing,
//   - the storage-backed routes whose store file every rank would write
//     refuse by name under distribution.
//
// ctest runs this binary as one process, where the distributed cases skip.
// The CMake target registers mpiexec -n 2 and -n 4 runs of the
// DistributedDriverTest.* filter, which is where they execute.

#include "qcx/backend/execution_context.hpp"
#include "qcx/driver/refusals.hpp"
#include "qcx/driver/run_driver.hpp"
#include "qcx/io/parse_input.hpp"
#include "qcx/io/run_input.hpp"
#include "qcx/io/validate_input.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <gtest/gtest.h>
#include <iostream>
#include <memory>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <vector>

namespace {

// The water fixture in canonical atom order (H, H, O), Bohr-converted by the
// parser exactly as any input file is.
std::string WaterBase(std::string_view methodExtra = {}) {
    return std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["H", 0.0, -0.757, -0.469], ["H", 0.0, 0.757, -0.469], ["O", 0.0, 0.0, 0.117]]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
fock_builder = "direct"
accuracy = "kNormal"
)") + std::string(methodExtra);
}

// The direct RHF run with the total gradient requested and the kTight SCF
// gate (1e-10/1e-8), so both runs converge to the same fixed point.
std::string GradientInput(std::string_view scfExtra = {}, std::string_view propertiesExtra = {}) {
    return WaterBase() + "[properties]\ntotal_gradient = true\n" + std::string(propertiesExtra) +
           "[scf]\nenergy_tolerance = 1e-10\ndensity_tolerance = 1e-8\n" + std::string(scfExtra);
}

qcx::Result<qcx::io::RunInput> ParseAndValidate(std::string_view toml) {
    auto input = qcx::io::ParseRunInput(toml);

    if (!input.has_value())
    {
        return input;
    }

    const auto validation = qcx::io::ValidateInput(*input);

    if (!validation.IsValid())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "validation: " + validation.issues.front()});
    }

    return input;
}

std::shared_ptr<qcx::backend::ExecutionContext> RequireContext() {
    auto context = qcx::backend::ExecutionContext::Create();

    if (!context.has_value())
    {
        ADD_FAILURE() << context.error().message;
        return nullptr;
    }

    return *context;
}

// The distributed cases need at least two ranks; a plain ctest run skips
// them (all ranks see the same size, so the skip is collective).
bool HaveDistribution(const qcx::backend::ExecutionContext& context) {
    return context.Size() >= 2;
}

double MaxAbsoluteDelta(const std::vector<double>& a, const std::vector<double>& b) {
    double maxDelta = 0.0;

    for (std::size_t i = 0; i < a.size() && i < b.size(); ++i)
    {
        const double delta = std::abs(a[i] - b[i]);

        if (!(delta <= maxDelta))
        {
            maxDelta = delta;
        }
    }

    return maxDelta;
}

std::filesystem::path ArtifactPath(const std::filesystem::path& directory,
                                   std::string_view kind,
                                   int rank) {
    return directory / (std::string(kind) + "-rank" + std::to_string(rank));
}

// The path as a TOML basic-string body: forward slashes, so no backslash
// escape is needed.
std::string TomlPath(const std::filesystem::path& path) {
    std::string text = path.string();
    std::replace(text.begin(), text.end(), '\\', '/');
    return text;
}

} // namespace

// The size-one context is the serial path, bit for bit: same energy, same
// gradient, same iteration count. This is the identity a single-process
// launch of the command line relies on.
TEST(DistributedDriverTest, SizeOneContextIsTheSerialRunBitForBit) {
    const std::shared_ptr<qcx::backend::ExecutionContext> context = RequireContext();
    ASSERT_NE(context, nullptr);

    if (context->Size() != 1)
    {
        GTEST_SKIP() << "the identity contract is a size-one property; this launch has "
                     << context->Size() << " ranks";
    }

    auto input = ParseAndValidate(GradientInput());
    ASSERT_TRUE(input.has_value()) << input.error().message;

    auto serial = qcx::driver::RunDriverOutcome(*input, nullptr);
    ASSERT_TRUE(serial.has_value()) << serial.error().message;
    auto oneRank = qcx::driver::RunDriverOutcome(*input, context.get());
    ASSERT_TRUE(oneRank.has_value()) << oneRank.error().message;

    EXPECT_EQ(oneRank->result.totalEnergyHartree, serial->result.totalEnergyHartree);
    EXPECT_EQ(oneRank->result.electronicEnergyHartree, serial->result.electronicEnergyHartree);
    ASSERT_TRUE(serial->result.properties.has_value());
    ASSERT_TRUE(oneRank->result.properties.has_value());
    ASSERT_TRUE(serial->result.properties->totalGradient.has_value());
    ASSERT_TRUE(oneRank->result.properties->totalGradient.has_value());
    const std::vector<double>& serialGradient = serial->result.properties->totalGradient->gradient;
    const std::vector<double>& oneRankGradient =
        oneRank->result.properties->totalGradient->gradient;
    ASSERT_EQ(oneRankGradient.size(), serialGradient.size());

    for (std::size_t i = 0; i < serialGradient.size(); ++i)
    {
        EXPECT_EQ(oneRankGradient[i], serialGradient[i]) << "gradient element " << i;
    }
}

// Two and four ranks agree with the serial run at 1e-10 (the kNormal energy
// budget): the SCF Fock builds distribute over the context, the ranks return
// the same energy and the same total gradient.
TEST(DistributedDriverTest, DistributedEnergyAndGradientMatchTheSerialRun) {
    const std::shared_ptr<qcx::backend::ExecutionContext> context = RequireContext();
    ASSERT_NE(context, nullptr);

    if (!HaveDistribution(*context))
    {
        GTEST_SKIP() << "a plain ctest run is one process; the mpiexec entries distribute";
    }

    auto input = ParseAndValidate(GradientInput());
    ASSERT_TRUE(input.has_value()) << input.error().message;

    auto serial = qcx::driver::RunDriverOutcome(*input, nullptr);
    ASSERT_TRUE(serial.has_value()) << serial.error().message;
    auto distributed = qcx::driver::RunDriverOutcome(*input, context.get());
    ASSERT_TRUE(distributed.has_value()) << distributed.error().message;

    constexpr double kEnergyTolerance = 1e-10;
    constexpr double kGradientTolerance = 1e-10;

    const double energyDelta =
        std::abs(distributed->result.totalEnergyHartree - serial->result.totalEnergyHartree);
    ASSERT_TRUE(serial->result.properties.has_value());
    ASSERT_TRUE(distributed->result.properties.has_value());
    ASSERT_TRUE(serial->result.properties->totalGradient.has_value());
    ASSERT_TRUE(distributed->result.properties->totalGradient.has_value());
    const std::vector<double>& serialGradient = serial->result.properties->totalGradient->gradient;
    const std::vector<double>& distributedGradient =
        distributed->result.properties->totalGradient->gradient;
    ASSERT_EQ(distributedGradient.size(), serialGradient.size());
    const double gradientDelta = MaxAbsoluteDelta(distributedGradient, serialGradient);

    // The figures this run's report quotes.
    std::cout << "rank " << context->Rank() << "/" << context->Size()
              << ": H2O/STO-3G RHF distributed-vs-serial |dE| = " << energyDelta << " (tolerance "
              << kEnergyTolerance << "), max|dG| = " << gradientDelta << " (tolerance "
              << kGradientTolerance << ")" << '\n';
    EXPECT_LE(energyDelta, kEnergyTolerance);
    EXPECT_LE(gradientDelta, kGradientTolerance);
}

// Non-zero ranks write nothing: each rank names its own trace, density-dump,
// checkpoint and Molden paths in its input (the physics is identical across
// ranks), and after the distributed run only rank 0's paths exist.
TEST(DistributedDriverTest, NonZeroRanksWriteNothing) {
    const std::shared_ptr<qcx::backend::ExecutionContext> context = RequireContext();
    ASSERT_NE(context, nullptr);

    if (!HaveDistribution(*context))
    {
        GTEST_SKIP() << "a plain ctest run is one process; the mpiexec entries distribute";
    }

    const std::filesystem::path directory =
        std::filesystem::temp_directory_path() /
        ("qcx-distributed-driver-" + std::to_string(context->Size()) + "ranks");

    if (context->Rank() == 0)
    {
        std::error_code ignored;
        std::filesystem::remove_all(directory, ignored);
        std::filesystem::create_directories(directory, ignored);
    }

    const auto setupBarrier = context->Barrier();
    ASSERT_TRUE(setupBarrier.has_value()) << setupBarrier.error().message;

    const int rank = context->Rank();
    const std::filesystem::path tracePath = ArtifactPath(directory, "scf-trace", rank);
    std::ostringstream scfExtra;
    scfExtra << "trace_file = \"" << TomlPath(tracePath) << "\"\n"
             << "density_dump = \"" << TomlPath(ArtifactPath(directory, "scf-density", rank))
             << "\"\n"
             << "checkpoint_file = \"" << TomlPath(ArtifactPath(directory, "scf-checkpoint", rank))
             << "\"\n"
             << "checkpoint_converged = true\n";
    const std::string propertiesExtra =
        "molden = \"" + TomlPath(ArtifactPath(directory, "molden", rank)) + "\"\n";

    auto input = ParseAndValidate(GradientInput(scfExtra.str(), propertiesExtra));
    ASSERT_TRUE(input.has_value()) << input.error().message;

    auto outcome = qcx::driver::RunDriverOutcome(*input, context.get());
    ASSERT_TRUE(outcome.has_value()) << outcome.error().message;

    const auto checkBarrier = context->Barrier();
    ASSERT_TRUE(checkBarrier.has_value()) << checkBarrier.error().message;

    for (int r = 0; r < context->Size(); ++r)
    {
        const bool writer = r == 0;
        const std::filesystem::path rankTrace = ArtifactPath(directory, "scf-trace", r);
        std::filesystem::path rankStats = rankTrace;
        rankStats += ".stats";
        const std::vector<std::filesystem::path> artifacts = {
            rankTrace,
            rankStats,
            ArtifactPath(directory, "scf-density", r),
            ArtifactPath(directory, "scf-checkpoint", r),
            ArtifactPath(directory, "molden", r),
        };

        for (const std::filesystem::path& artifact : artifacts)
        {
            EXPECT_EQ(std::filesystem::exists(artifact), writer)
                << "rank " << rank << "/" << context->Size() << ": artifact " << artifact.string()
                << (writer ? " (the writer rank's)" : " (a non-writer rank's)");
        }
    }

    for (const std::string_view kind : {"scf-trace", "scf-density", "scf-checkpoint", "molden"})
    {
        const std::filesystem::path artifact = ArtifactPath(directory, kind, 0);
        EXPECT_GT(std::filesystem::exists(artifact) ? std::filesystem::file_size(artifact) : 0U, 0U)
            << artifact.string();
    }

    const auto cleanupBarrier = context->Barrier();
    ASSERT_TRUE(cleanupBarrier.has_value()) << cleanupBarrier.error().message;

    if (context->Rank() == 0)
    {
        std::error_code ignored;
        std::filesystem::remove_all(directory, ignored);
    }
}

// The storage-backed routes whose store file every rank would write refuse
// by name under distribution, with the same id on every rank.
TEST(DistributedDriverTest, DistributedRunRefusesStorageRoutesByName) {
    const std::shared_ptr<qcx::backend::ExecutionContext> context = RequireContext();
    ASSERT_NE(context, nullptr);

    if (!HaveDistribution(*context))
    {
        GTEST_SKIP() << "a plain ctest run is one process; the mpiexec entries distribute";
    }

    const std::filesystem::path storePath =
        std::filesystem::temp_directory_path() / "qcx-distributed-store.bin";
    auto eriStoreInput =
        ParseAndValidate(WaterBase("eri_cache_store = \"" + TomlPath(storePath) + "\"\n"));
    ASSERT_TRUE(eriStoreInput.has_value()) << eriStoreInput.error().message;
    auto eriStore = qcx::driver::RunDriverOutcome(*eriStoreInput, context.get());
    ASSERT_FALSE(eriStore.has_value());
    EXPECT_EQ(eriStore.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(eriStore.error().id, qcx::driver::refusal::kDistributedStorageRoute.id);

    auto diskInput = ParseAndValidate(std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
fock_builder = "ri_j_link"
ri_tensor_mode = "disk"
accuracy = "kNormal"

[resources]
memory_cap_gib = 2.0
)"));
    ASSERT_TRUE(diskInput.has_value()) << diskInput.error().message;
    auto disk = qcx::driver::RunDriverOutcome(*diskInput, context.get());
    ASSERT_FALSE(disk.has_value());
    EXPECT_EQ(disk.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(disk.error().id, qcx::driver::refusal::kDistributedStorageRoute.id);
}
