// The disk-class cache: LRU eviction with exact counts, pins that block it,
// and data that survives every eviction bit for bit.

#include "qcx/tensorstore/block_store.hpp"
#include "qcx/tensorstore/refusals.hpp"
#include "test_support.hpp"

#include <gtest/gtest.h>

using namespace qcx::tensorstore;
using namespace qcx::tensorstore::testing;

TEST(EvictionTest, ATwoBlockCacheEvictsLeastRecentlyUsedWithExactCounts) {
    Workspace workspace;
    const std::size_t blockBytes = 16 * sizeof(double);
    auto store = BlockStore<2>::Create(Id("lru"),
                                       Spec<2>({4, 16}, {1, 16}),
                                       StorageClass::kRawDisk,
                                       workspace.Context(2 * blockBytes));
    ASSERT_TRUE(store.has_value());

    for (std::size_t i = 0; i < 4; ++i)
    {
        ASSERT_TRUE(store->Write({i, 0}, Values(16, i)).has_value());
    }

    auto account = store->Account();
    EXPECT_EQ(account.evictions, 2u); // blocks 0 and 1 made room for 2 and 3
    EXPECT_EQ(account.writeBacks, 2u);
    EXPECT_EQ(account.residentBytes, 2 * blockBytes);
    EXPECT_EQ(account.residentBytesPeak, 2 * blockBytes);

    std::vector<double> out(16);
    ASSERT_TRUE(store->Read({3, 0}, out).has_value()); // hit
    ASSERT_TRUE(store->Read({0, 0}, out).has_value()); // miss: evicts 2 (older than 3)
    EXPECT_EQ(out, Values(16, 0));
    account = store->Account();
    EXPECT_EQ(account.cacheHits, 1u);
    EXPECT_EQ(account.cacheMisses, 1u);
    EXPECT_EQ(account.evictions, 3u);
    EXPECT_EQ(account.writeBacks, 3u);
    EXPECT_EQ(account.filesCreated, 3u);
}

TEST(EvictionTest, PinnedBlocksAreNeverEvictedAndAFullyPinnedCacheRefuses) {
    Workspace workspace;
    const std::size_t blockBytes = 8 * sizeof(double);
    auto store = BlockStore<2>::Create(Id("pins"),
                                       Spec<2>({3, 8}, {1, 8}),
                                       StorageClass::kRawDisk,
                                       workspace.Context(2 * blockBytes));
    ASSERT_TRUE(store.has_value());
    auto a = store->Acquire({0, 0}, Access::kWrite);
    auto b = store->Acquire({1, 0}, Access::kRead);
    ASSERT_TRUE(a && b);
    a->MutableView()(0, 0) = 42.0;
    auto c = store->Acquire({2, 0}, Access::kRead);
    ASSERT_FALSE(c.has_value());
    EXPECT_EQ((c.error()).id, refusal::kCachePinned.id);
    EXPECT_FALSE(store->Evict({0, 0}).has_value());
    *a = BlockPin<2>{}; // release the write pin
    c = store->Acquire({2, 0}, Access::kRead);
    ASSERT_TRUE(c.has_value());
    std::vector<double> out(8);
    *c = BlockPin<2>{};
    ASSERT_TRUE(store->Read({0, 0}, out).has_value());
    EXPECT_EQ(out[0], 42.0);
}

TEST(EvictionTest, HostClassesHaveNothingToEvictAndAViewWithoutCopy) {
    Workspace workspace;
    auto store = BlockStore<2>::Create(
        Id("host"), Spec<2>({4, 4}, {2, 2}), StorageClass::kHostDense, workspace.Context());
    ASSERT_TRUE(store.has_value());
    ASSERT_TRUE(store->Write({1, 1}, Values(4, 8)).has_value());
    EXPECT_FALSE(*store->Evict({1, 1}));
    auto view = store->View({1, 1});
    ASSERT_TRUE(view.has_value());
    EXPECT_FALSE(view->IsContiguous()); // a strided window of the one dense array
    EXPECT_EQ((*view)(1, 1), Values(4, 8)[3]);
}
