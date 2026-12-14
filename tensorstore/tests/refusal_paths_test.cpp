// The refusal paths the module's contract names but the other suites do not
// reach: a require-write store read before writing, a frozen store's writes, a
// disk class's direct view, ForEachBlock over a populated store, and the
// block-file cap.

#include "qcx/tensorstore/block_store.hpp"
#include "test_support.hpp"

#include <algorithm>
#include <array>
#include <gtest/gtest.h>
#include <vector>

using namespace qcx::tensorstore;
using namespace qcx::tensorstore::testing;
using qcx::memory::DenseView;

namespace {

TEST(RefusalPathsTest, ARequireWriteBlockReadBeforeWritingIsRefusedByName) {
    Workspace workspace;
    auto spec = Spec<2>({4, 4}, {2, 2});
    spec.initial = InitialContent::kRequireWrite;
    auto store =
        BlockStore<2>::Create(Id("rw"), spec, StorageClass::kHostDense, workspace.Context());
    ASSERT_TRUE(store.has_value()) << store.error().message;

    std::vector<double> out(4, 0.0);
    const auto refused = store->Read({0, 0}, out);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, refusal::kBlockNeverWritten.id) << refused.error().message;
}

TEST(RefusalPathsTest, AFreezeRefusesWritesAndWritePins) {
    Workspace workspace;
    auto store = BlockStore<2>::Create(
        Id("fz"), Spec<2>({4, 4}, {2, 2}), StorageClass::kHostDense, workspace.Context());
    ASSERT_TRUE(store.has_value()) << store.error().message;
    ASSERT_TRUE(store->Write({0, 0}, Values(4, 1)).has_value());

    store->Freeze();
    const auto write = store->Write({0, 0}, Values(4, 2));
    ASSERT_FALSE(write.has_value());
    EXPECT_EQ(write.error().id, refusal::kStoreFrozen.id) << write.error().message;

    const auto pin = store->Acquire({0, 0}, Access::kWrite);
    ASSERT_FALSE(pin.has_value());
    EXPECT_EQ(pin.error().id, refusal::kStoreFrozen.id) << pin.error().message;
}

TEST(RefusalPathsTest, AViewOnADiskClassIsRefusedByName) {
    Workspace workspace;
    auto store = BlockStore<2>::Create(
        Id("dv"), Spec<2>({4, 4}, {2, 2}), StorageClass::kRawDisk, workspace.Context(64));
    ASSERT_TRUE(store.has_value()) << store.error().message;

    const auto view = store->View({0, 0});
    ASSERT_FALSE(view.has_value());
    EXPECT_EQ(view.error().id, refusal::kViewNeedsHostClass.id) << view.error().message;
}

TEST(RefusalPathsTest, ForEachBlockVisitsEveryPresentBlockInOrder) {
    Workspace workspace;
    auto store = BlockStore<2>::Create(
        Id("fe"), Spec<2>({4, 4}, {2, 2}), StorageClass::kHostDense, workspace.Context());
    ASSERT_TRUE(store.has_value()) << store.error().message;

    for (const auto& block : store->PresentBlocks())
    {
        ASSERT_TRUE(store->Write(block, Values(4, 1)).has_value());
    }

    std::vector<std::array<std::size_t, 2>> visited;
    const auto walked = store->ForEachBlock(
        [&](const std::array<std::size_t, 2>& block, DenseView<const double, 2>) {
            visited.push_back(block);
            return qcx::Result<void>{};
        });
    ASSERT_TRUE(walked.has_value()) << walked.error().message;
    EXPECT_EQ(visited.size(), 4U);
    EXPECT_TRUE(std::is_sorted(visited.begin(), visited.end()));
}

TEST(RefusalPathsTest, TheBlockFileCapIsRefusedByName) {
    Workspace workspace;
    // 1025 x 1025 unit blocks is 1,050,625 blocks, above the 2^20 cap.
    auto store = BlockStore<2>::Create(
        Id("cap"), Spec<2>({1025, 1025}, {1, 1}), StorageClass::kRawDisk, workspace.Context());
    ASSERT_FALSE(store.has_value());
    EXPECT_EQ(store.error().id, refusal::kTooManyBlockFiles.id) << store.error().message;
}

TEST(RefusalPathsTest, ABlockExtentBeyondTheHeaderFieldIsRefused) {
    Workspace workspace;
    // The raw block-file header stores each block extent in 32 bits; a block
    // of 2^32 + 1 elements would truncate it.
    const std::size_t huge = (std::size_t{1} << 32) + 1;
    auto big = IndexSpace::Uniform("huge", huge, huge);
    ASSERT_TRUE(big.has_value());
    StoreSpec<2> spec;
    spec.spaces = {*big, *IndexSpace::Uniform("small", 2, 2)};
    auto store =
        BlockStore<2>::Create(Id("big"), spec, StorageClass::kHostDense, workspace.Context());
    ASSERT_FALSE(store.has_value());
    EXPECT_EQ(store.error().id, refusal::kInvalidSpec.id) << store.error().message;
}

} // namespace
