// The scratch policy: one file per block named from the tensor id, the leak
// check, the crash sweep, and the disk-full refusals (preflight, quota, and a
// write that fails part-way).

#include "qcx/tensorstore/block_store.hpp"
#include "qcx/tensorstore/refusals.hpp"
#include "test_hooks.hpp"
#include "test_support.hpp"

#include <fstream>
#include <gtest/gtest.h>

#if !defined(_WIN32)
#include <sys/wait.h>
#include <unistd.h>
#endif

using namespace qcx::tensorstore;
using namespace qcx::tensorstore::testing;

namespace {

std::size_t CountFiles(const std::filesystem::path& directory, std::string_view suffix) {
    std::size_t count = 0;

    for (const auto& entry : std::filesystem::directory_iterator(directory))
    {
        count += entry.path().string().ends_with(suffix) ? 1 : 0;
    }

    return count;
}

} // namespace

TEST(ScratchDirectoryTest, OneFilePerBlockNamedFromTheIdAndRemovedWithTheStore) {
    Workspace workspace;
    {
        auto store = BlockStore<2>::Create(
            Id("ia-p"), Spec<2>({4, 6}, {2, 3}), StorageClass::kRawDisk, workspace.Context());
        ASSERT_TRUE(store.has_value());

        for (const auto& block : store->PresentBlocks())
        {
            ASSERT_TRUE(store->Write(block, Values(6, block[0] * 2 + block[1])).has_value());
        }

        ASSERT_TRUE(store->Flush().has_value());
        EXPECT_EQ(CountFiles(workspace.scratch->Path(), ".blk"), 4u);
        EXPECT_TRUE(
            std::filesystem::exists(workspace.scratch->Path() / "ia-p.0000000000000003.blk"));
        EXPECT_EQ(workspace.scratch->DiskBytes(),
                  4u * (ScratchDirectory::kHeaderBytes + 6 * sizeof(double)));
        EXPECT_EQ(store->Account().filesCreated, 4u);
    }

    EXPECT_EQ(CountFiles(workspace.scratch->Path(), ".blk"), 0u);
    EXPECT_EQ(workspace.scratch->DiskBytes(), 0u);
    EXPECT_TRUE(workspace.scratch->Close().has_value());
}

TEST(ScratchDirectoryTest, TwoLiveStoresCannotShareAnId) {
    Workspace workspace;
    auto first = BlockStore<2>::Create(
        Id("b"), Spec<2>({2, 2}, {1, 1}), StorageClass::kRawDisk, workspace.Context());
    ASSERT_TRUE(first.has_value());
    auto second = BlockStore<2>::Create(
        Id("b"), Spec<2>({2, 2}, {1, 1}), StorageClass::kRawDisk, workspace.Context());
    ASSERT_FALSE(second.has_value());
    EXPECT_EQ((second.error()).id, refusal::kDuplicateTensorId.id);
    EXPECT_FALSE(TensorId::Create("Bad_Name").has_value());
}

TEST(ScratchDirectoryTest, CloseRefusesWhileAStoreLivesAndReportsLeaks) {
    Workspace workspace;
    {
        auto store = BlockStore<2>::Create(
            Id("live"), Spec<2>({2, 2}, {1, 1}), StorageClass::kRawDisk, workspace.Context());
        ASSERT_TRUE(store.has_value());
        auto busy = workspace.scratch->Close();
        ASSERT_FALSE(busy.has_value());
        EXPECT_EQ((busy.error()).id, refusal::kStoresAlive.id);
    }

    const auto run = workspace.scratch->Path();
    std::ofstream(run / "stray.blk") << "x";
    auto leaked = workspace.scratch->Close();
    ASSERT_FALSE(leaked.has_value());
    EXPECT_EQ((leaked.error()).id, refusal::kScratchLeak.id);
    EXPECT_NE(leaked.error().message.find("stray.blk"), std::string::npos);
    EXPECT_FALSE(std::filesystem::exists(run));
}

TEST(ScratchDirectoryTest, PreflightRefusesAStoreTheQuotaCannotHold) {
    Workspace workspace(64u << 20, /*quotaBytes=*/1000);
    auto store = BlockStore<2>::Create(
        Id("big"), Spec<2>({20, 20}, {10, 10}), StorageClass::kRawDisk, workspace.Context());
    ASSERT_FALSE(store.has_value());
    EXPECT_EQ((store.error()).id, refusal::kScratchInsufficientSpace.id);
}

TEST(ScratchDirectoryTest, ADiskFullWriteFailsCleanlyAndKeepsTheOldBlock) {
    Workspace workspace;
    auto store = BlockStore<2>::Create(
        Id("full"), Spec<2>({4, 4}, {4, 4}), StorageClass::kRawDisk, workspace.Context());
    ASSERT_TRUE(store.has_value());
    const auto first = Values(16, 1);
    ASSERT_TRUE(store->Write({0, 0}, first).has_value());
    ASSERT_TRUE(store->Evict({0, 0}).has_value()); // the block is now on disk only

    ASSERT_TRUE(store->Write({0, 0}, Values(16, 2)).has_value());
    internal::SetWriteFaultAfterBytes(ScratchDirectory::kHeaderBytes +
                                      40); // dies inside the payload
    auto evicted = store->Evict({0, 0});
    internal::SetWriteFaultAfterBytes(internal::kNoWriteFault);
    ASSERT_FALSE(evicted.has_value());
    EXPECT_EQ((evicted.error()).id, refusal::kScratchWriteFailed.id);
    EXPECT_EQ(CountFiles(workspace.scratch->Path(), ".tmp"), 0u);

    // The failed write-back left the cached copy dirty and the file untouched:
    // a retry succeeds and the file holds the new block.
    ASSERT_TRUE(store->Evict({0, 0}).has_value());
    std::vector<double> out(16);
    ASSERT_TRUE(store->Read({0, 0}, out).has_value());
    EXPECT_EQ(out, Values(16, 2));
}

TEST(ScratchDirectoryTest, CorruptBlockFilesAreRefusedNotRead) {
    Workspace workspace;
    auto store = BlockStore<2>::Create(
        Id("bits"), Spec<2>({3, 3}, {3, 3}), StorageClass::kRawDisk, workspace.Context());
    ASSERT_TRUE(store.has_value());
    ASSERT_TRUE(store->Write({0, 0}, Values(9, 4)).has_value());
    ASSERT_TRUE(store->Evict({0, 0}).has_value());
    const auto file = workspace.scratch->Path() / "bits.0000000000000000.blk";
    {
        std::fstream stream(file, std::ios::in | std::ios::out | std::ios::binary);
        stream.seekp(ScratchDirectory::kHeaderBytes + 3);
        stream.put('\x5a');
    }

    std::vector<double> out(9);
    auto read = store->Read({0, 0}, out);
    ASSERT_FALSE(read.has_value());
    EXPECT_EQ((read.error()).id, refusal::kBlockFileCorrupt.id);
}

TEST(ScratchDirectoryTest, ADirectoryWithNoOwnerLockIsSwept) {
    // owner.lock is taken immediately after the run directory is made, so a
    // directory without one belongs to an owner that died in between; the
    // sweep creates and takes the lock, then removes the directory.
    const auto root = std::filesystem::temp_directory_path() / "qcx-ts-sweep-nolock";
    std::error_code ec;
    std::filesystem::remove_all(root, ec);
    std::filesystem::create_directories(root / "qcx-scratch-orphan", ec);
    {
        std::ofstream block(root / "qcx-scratch-orphan" / "block.bin");
        block << "data";
    }

    const auto report = ScratchDirectory::SweepStale(root);
    ASSERT_TRUE(report.has_value());
    EXPECT_EQ(report->removed, 1u);
    EXPECT_EQ(report->live, 0u);
    EXPECT_FALSE(std::filesystem::exists(root / "qcx-scratch-orphan"));
    std::filesystem::remove_all(root, ec);
}

#if !defined(_WIN32)
TEST(ScratchDirectoryTest, ACrashedRunsDirectoryIsSweptAndALiveOneIsKept) {
    const auto root = std::filesystem::temp_directory_path() / "qcx-ts-crash-sweep";
    std::filesystem::remove_all(root);
    const pid_t child = fork();

    if (child == 0)
    {
        ScratchOptions options;
        options.root = root;
        options.reserveFreeBytes = 0;
        auto scratch = ScratchDirectory::Create(options);
        auto pool = HostPool::Unbudgeted(1u << 20);
        StoreContext context{pool.get(), scratch->get(), 0, {}};
        auto store = BlockStore<2>::Create(
            *TensorId::Create("orphan"), Spec<2>({8, 8}, {4, 4}), StorageClass::kRawDisk, context);
        // The child crashes on purpose; the Results are deliberately dropped.
        // NOLINTNEXTLINE(bugprone-unused-return-value)
        (void)store->Write({0, 0}, Values(16, 1));
        // NOLINTNEXTLINE(bugprone-unused-return-value)
        (void)store->Flush();
        _exit(0); // no destructor runs: the crash
    }

    int status = 0;
    waitpid(child, &status, 0);
    ASSERT_EQ(std::distance(std::filesystem::directory_iterator(root), {}), 1);

    ScratchOptions options;
    options.root = root;
    options.reserveFreeBytes = 0;
    options.sweepStale = false;
    auto live = ScratchDirectory::Create(options);
    ASSERT_TRUE(live.has_value());
    auto report = ScratchDirectory::SweepStale(root);
    ASSERT_TRUE(report.has_value());
    EXPECT_EQ(report->removed, 1u);
    EXPECT_EQ(report->live, 1u);
    EXPECT_EQ(report->bytesFreed, ScratchDirectory::kHeaderBytes + 16 * sizeof(double));
    EXPECT_TRUE(std::filesystem::exists((*live)->Path()));
    EXPECT_TRUE((*live)->Close().has_value());
    std::filesystem::remove_all(root);
}
#endif
