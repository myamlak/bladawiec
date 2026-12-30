// Trial vectors in files (ExcitationStorage): the same bits as in memory, an
// interrupted solve that continues to the same bits, the bound on memory and
// disk, and every refusal of the files.

#include "qcx/response/excitation_solver.hpp"
#include "qcx/response/refusals.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <gtest/gtest.h>
#include <iterator>
#include <string>
#include <vector>

namespace qcx::response {
namespace {

// A dense paired operator with a dominant diagonal and smooth coupling. It
// fails on request after a number of calls, which stands for an interruption.
class DenseOperator final : public PairedResponseOperator {
public:
    explicit DenseOperator(std::size_t occupied, std::size_t virtuals, double shift = 0.0) {
        _space.occupiedAlpha = occupied;
        _space.virtualAlpha = virtuals;
        const auto n = static_cast<Eigen::Index>(occupied * virtuals);
        _a.resize(n, n);
        _b.resize(n, n);

        for (Eigen::Index row = 0; row < n; ++row)
        {
            for (Eigen::Index column = 0; column < n; ++column)
            {
                const double distance = std::abs(static_cast<double>(row - column));
                const double coupling =
                    0.02 * std::cos(0.7 * static_cast<double>(row + column)) / (1.0 + distance);
                _a(row, column) =
                    coupling + (row == column ? 0.4 + shift + 0.05 * static_cast<double>(row) : 0);
                _b(row, column) = 0.5 * coupling;
            }
        }
    }

    const RotationSpace& Space() const noexcept override {
        return _space;
    }

    void SetBlocks(std::vector<int> labels) {
        // Entries between different blocks vanish.
        for (Eigen::Index row = 0; row < _a.rows(); ++row)
        {
            for (Eigen::Index column = 0; column < _a.cols(); ++column)
            {
                if (labels[static_cast<std::size_t>(row)] !=
                    labels[static_cast<std::size_t>(column)])
                {
                    _a(row, column) = 0.0;
                    _b(row, column) = 0.0;
                }
            }
        }

        _space.blockLabels = std::move(labels);
    }

    void FailAfter(int calls) {
        _remaining = calls;
    }

    std::size_t LargestBatch() const {
        return _largestBatch;
    }

    qcx::Result<PairedApplyStats> ApplyMany(ResponseSymmetry symmetry,
                                            std::span<const std::vector<double>> input,
                                            std::span<std::vector<double>> output) const override {
        const Eigen::MatrixXd matrix = symmetry == ResponseSymmetry::kTamm ? Eigen::MatrixXd(_a)
                                       : symmetry == ResponseSymmetry::kPlus
                                           ? Eigen::MatrixXd(_a + _b)
                                           : Eigen::MatrixXd(_a - _b);
        return Apply(matrix, input, output);
    }

    qcx::Result<PairedApplyStats> ApplyPairMany(
        std::span<const std::vector<double>> plusInput,
        std::span<std::vector<double>> plusOutput,
        std::span<const std::vector<double>> minusInput,
        std::span<std::vector<double>> minusOutput) const override {
        auto plus = Apply(_a + _b, plusInput, plusOutput);

        if (!plus.has_value())
        {
            return plus;
        }

        ++_remaining; // The pair counts as one call.
        return Apply(_a - _b, minusInput, minusOutput);
    }

    qcx::Result<std::vector<double>> Diagonal(ResponseSymmetry) const override {
        const Eigen::VectorXd diagonal = _a.diagonal();
        return std::vector<double>(diagonal.data(), diagonal.data() + diagonal.size());
    }

private:
    qcx::Result<PairedApplyStats> Apply(const Eigen::MatrixXd& matrix,
                                        std::span<const std::vector<double>> input,
                                        std::span<std::vector<double>> output) const {
        if (_remaining-- == 0)
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError, "interrupted"});
        }

        _largestBatch = std::max(_largestBatch, input.size());

        // Plain loops, so that a result does not depend on the batch.
        for (std::size_t vector = 0; vector < input.size(); ++vector)
        {
            for (Eigen::Index row = 0; row < matrix.rows(); ++row)
            {
                double sum = 0.0;

                for (Eigen::Index column = 0; column < matrix.cols(); ++column)
                {
                    sum += matrix(row, column) * input[vector][static_cast<std::size_t>(column)];
                }

                output[vector][static_cast<std::size_t>(row)] = sum;
            }
        }

        PairedApplyStats stats;
        stats.densities = input.size();
        return stats;
    }

    RotationSpace _space;
    Eigen::MatrixXd _a;
    Eigen::MatrixXd _b;
    mutable int _remaining = -1;
    mutable std::size_t _largestBatch = 0;
};

class ExcitationStorageTest : public ::testing::Test {
protected:
    void SetUp() override {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        _directory = std::filesystem::temp_directory_path() /
                     ("qcx-excitation-storage-" + std::string(info->name()) + "-" +
                      std::to_string(::testing::UnitTest::GetInstance()->random_seed()) + "-" +
                      std::to_string(reinterpret_cast<std::uintptr_t>(this)));
    }

    void TearDown() override {
        std::error_code ignored;
        std::filesystem::remove_all(_directory, ignored);
    }

    // Settings that restart several times on a space of 96.
    ExcitationOptions Options(bool files) const {
        ExcitationOptions options;
        options.roots = 4;
        options.guardRoots = 2;
        options.maxSubspace = 16;
        options.blockVectors = 2;

        if (files)
        {
            options.storage.directory = _directory;
            options.storage.runKey = "dense operator";
        }

        return options;
    }

    std::size_t FileCount() const {
        std::error_code missing;
        const std::filesystem::directory_iterator files(_directory, missing);
        return missing ? 0 : static_cast<std::size_t>(std::distance(begin(files), end(files)));
    }

    static void ExpectSameBits(const ExcitationResult& left, const ExcitationResult& right) {
        ASSERT_EQ(left.states.size(), right.states.size());
        EXPECT_EQ(left.iterations, right.iterations);
        EXPECT_EQ(left.droppedVectors, right.droppedVectors);
        EXPECT_EQ(left.guesses, right.guesses);

        for (std::size_t state = 0; state < left.states.size(); ++state)
        {
            EXPECT_EQ(std::bit_cast<std::uint64_t>(left.states[state].energy),
                      std::bit_cast<std::uint64_t>(right.states[state].energy));
            EXPECT_EQ(left.states[state].x, right.states[state].x);
            EXPECT_EQ(left.states[state].y, right.states[state].y);
            EXPECT_EQ(left.states[state].residual, right.states[state].residual);
        }
    }

    std::filesystem::path _directory;
};

constexpr ExcitationMethod kMethods[] = {ExcitationMethod::kTda, ExcitationMethod::kRpa};

TEST_F(ExcitationStorageTest, FilesGiveTheBitsOfMemory) {
    DenseOperator op(8, 12);

    for (const bool blocks : {false, true})
    {
        if (blocks)
        {
            std::vector<int> labels(96, 0);

            for (std::size_t entry = 0; entry < labels.size(); ++entry)
            {
                labels[entry] = static_cast<int>(entry % 3);
            }

            op.SetBlocks(labels);
        }

        for (const ExcitationMethod method : kMethods)
        {
            SCOPED_TRACE(method == ExcitationMethod::kRpa ? "rpa" : "tda");
            auto memory = SolveExcitations(op, method, Options(false));
            auto files = SolveExcitations(op, method, Options(true));
            ASSERT_TRUE(memory.has_value()) << memory.error().message;
            ASSERT_TRUE(files.has_value()) << files.error().message;
            ExpectSameBits(*memory, *files);
            // The solve restarted, or the test shows less than it should.
            EXPECT_GT(files->work.densities, 16U * (method == ExcitationMethod::kRpa ? 2U : 1U));
            EXPECT_GT(files->storage.vectorsRead, 0U);
            EXPECT_EQ(files->storage.checkpoints, files->iterations);
            EXPECT_EQ(memory->storage.vectorsWritten, 0U);
            EXPECT_EQ(FileCount(), 0U);
        }
    }
}

TEST_F(ExcitationStorageTest, TheBlockChangesMemoryAndNotTheAnswer) {
    const DenseOperator op(8, 12);

    for (const ExcitationMethod method : kMethods)
    {
        // With the subspace in files the block is what is left in memory.
        ExcitationOptions whole = Options(true);
        whole.blockVectors = 0;
        auto all = SolveExcitations(op, method, whole);
        auto few = SolveExcitations(op, method, Options(true));
        ASSERT_TRUE(all.has_value() && few.has_value());
        // This operator treats every vector alone, so not even the bits move.
        ExpectSameBits(*all, *few);
        EXPECT_GT(all->storage.peakMemoryBytes, few->storage.peakMemoryBytes);
    }

    EXPECT_GT(op.LargestBatch(), 2U);
    const DenseOperator fresh(8, 12);
    ASSERT_TRUE(SolveExcitations(fresh, ExcitationMethod::kTda, Options(false)).has_value());
    EXPECT_EQ(fresh.LargestBatch(), 2U);
}

TEST_F(ExcitationStorageTest, MemoryAndDiskStayBelowTheEstimate) {
    const DenseOperator op(8, 12);

    for (const ExcitationMethod method : kMethods)
    {
        for (const std::size_t block : {1U, 2U, 5U})
        {
            for (const bool files : {false, true})
            {
                ExcitationOptions options = Options(files);
                options.blockVectors = block;
                auto solved = SolveExcitations(op, method, options);
                ASSERT_TRUE(solved.has_value()) << solved.error().message;
                const auto estimate = EstimateExcitationStorage(96, method, options);
                EXPECT_LE(solved->storage.peakMemoryBytes, estimate.memoryBytes);
                EXPECT_LE(solved->storage.peakDiskBytes, estimate.diskBytes);
                EXPECT_EQ(solved->storage.peakDiskBytes > 0, files);

                if (files && block == 1)
                {
                    // Far fewer vectors in memory than the subspace holds.
                    EXPECT_LE(solved->storage.peakMemoryBytes, 8U * 96U * sizeof(double));
                }
            }
        }
    }
}

TEST_F(ExcitationStorageTest, AnInterruptedSolveContinuesToTheSameBits) {
    for (const ExcitationMethod method : kMethods)
    {
        DenseOperator op(8, 12);
        auto whole = SolveExcitations(op, method, Options(false));
        ASSERT_TRUE(whole.has_value());
        std::size_t continued = 0;

        // Interrupted at every operator call in turn, until one solve ends.
        for (int calls = 0; calls < 200; ++calls)
        {
            op.FailAfter(calls);
            auto broken = SolveExcitations(op, method, Options(true));

            if (broken.has_value())
            {
                break;
            }

            op.FailAfter(-1);
            ExcitationOptions options = Options(true);
            options.storage.resume = true;
            auto resumed = SolveExcitations(op, method, options);
            ASSERT_TRUE(resumed.has_value()) << resumed.error().message;
            ExpectSameBits(*whole, *resumed);
            continued += resumed->resumedIterations > 0 ? 1 : 0;
            EXPECT_EQ(FileCount(), 0U);
        }

        EXPECT_GT(continued, 5U);
    }
}

TEST_F(ExcitationStorageTest, ALargerBudgetContinuesAnUnfinishedSolve) {
    const DenseOperator op(8, 12);
    auto whole = SolveExcitations(op, ExcitationMethod::kTda, Options(false));
    ASSERT_TRUE(whole.has_value());
    ExcitationOptions options = Options(true);
    options.maxIterations = 3;
    auto stopped = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_FALSE(stopped.has_value());
    EXPECT_EQ(stopped.error().id, refusal::kExcitationNotConverged.id);
    options.maxIterations = 100;
    options.storage.resume = true;
    auto resumed = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(resumed.has_value()) << resumed.error().message;
    EXPECT_EQ(resumed->resumedIterations, 3U);
    EXPECT_LT(resumed->work.densities, whole->work.densities);
    ExpectSameBits(*whole, *resumed);
}

TEST_F(ExcitationStorageTest, ACheckpointIsNotOverwrittenOrMixed) {
    const DenseOperator op(8, 12);
    ExcitationOptions options = Options(true);
    options.maxIterations = 3;
    ASSERT_FALSE(SolveExcitations(op, ExcitationMethod::kTda, options).has_value());
    const std::size_t files = FileCount();
    ASSERT_GT(files, 2U);

    auto refused = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, refusal::kSubspaceDirectoryOccupied.id);

    options.storage.resume = true;
    const auto expectForeign = [&](const PairedResponseOperator& other,
                                   ExcitationMethod method,
                                   const ExcitationOptions& settings) {
        auto foreign = SolveExcitations(other, method, settings);
        ASSERT_FALSE(foreign.has_value());
        EXPECT_EQ(foreign.error().id, refusal::kSubspaceCheckpointForeign.id);
    };
    expectForeign(op, ExcitationMethod::kRpa, options);
    expectForeign(DenseOperator(8, 12, 1e-12), ExcitationMethod::kTda, options);
    ExcitationOptions other = options;
    other.storage.runKey = "another operator with this diagonal";
    expectForeign(op, ExcitationMethod::kTda, other);
    other = options;
    other.guardRoots = 3;
    expectForeign(op, ExcitationMethod::kTda, other);
    // A refusal leaves the checkpoint as it was.
    EXPECT_EQ(FileCount(), files);
    options.maxIterations = 100;
    EXPECT_TRUE(SolveExcitations(op, ExcitationMethod::kTda, options).has_value());
}

TEST_F(ExcitationStorageTest, DamagedFilesAreRefused) {
    const DenseOperator op(8, 12);

    for (const bool checkpoint : {false, true})
    {
        for (const bool cut : {false, true})
        {
            ExcitationOptions options = Options(true);
            options.maxIterations = 3;
            ASSERT_FALSE(SolveExcitations(op, ExcitationMethod::kTda, options).has_value());

            for (const auto& entry : std::filesystem::directory_iterator(_directory))
            {
                if ((entry.path().extension() == ".txt") != checkpoint)
                {
                    continue;
                }

                if (cut)
                {
                    std::filesystem::resize_file(entry.path(),
                                                 std::filesystem::file_size(entry.path()) / 2);
                    continue;
                }

                std::fstream file(entry.path(), std::ios::in | std::ios::out | std::ios::binary);
                file.seekg(100);
                const char byte = static_cast<char>(file.get());
                file.seekp(100);
                file.put(static_cast<char>(byte ^ 1));
            }

            options.maxIterations = 100;
            options.storage.resume = true;
            auto refused = SolveExcitations(op, ExcitationMethod::kTda, options);
            ASSERT_FALSE(refused.has_value());
            EXPECT_EQ(refused.error().id, refusal::kSubspaceFileCorrupt.id);
            std::filesystem::remove_all(_directory);
        }
    }
}

TEST_F(ExcitationStorageTest, TheDiskLimitAndAnUnusableDirectoryAreRefused) {
    const DenseOperator op(8, 12);
    ExcitationOptions options = Options(true);
    options.storage.diskLimitBytes = 20 * (96 * sizeof(double) + 64);
    auto refused = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, refusal::kSubspaceDiskLimit.id);

    std::filesystem::create_directories(_directory);
    options = Options(true);
    options.storage.directory = _directory / "file";
    std::ofstream(options.storage.directory) << "not a directory";
    refused = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, refusal::kSubspaceWriteFailed.id);
}

} // namespace
} // namespace qcx::response
