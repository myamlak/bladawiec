// The memory accounting: predicted sizes equal charged sizes, the pool's peak
// is exact, the budget is charged once, and the instrument's kTensorBlock tag
// sees the same bytes the store says it holds.

#include "qcx/memory/allocation_instrument.hpp"
#include "qcx/tensorstore/block_store.hpp"
#include "qcx/tensorstore/refusals.hpp"
#include "test_support.hpp"

#include <gtest/gtest.h>

using namespace qcx::tensorstore;
using namespace qcx::tensorstore::testing;
using qcx::memory::AllocationTag;

TEST(AccountingTest, PredictionEqualsTheChargeOnEveryClass) {
    const auto spec = Spec<3>({5, 7, 9}, {2, 3, 4});

    for (StorageClass storageClass : TestedClasses())
    {
        Workspace workspace;
        auto footprint = BlockStore<3>::Predict(spec, storageClass);
        ASSERT_TRUE(footprint.has_value());
        auto store = BlockStore<3>::Create(Id("acct"), spec, storageClass, workspace.Context());
        ASSERT_TRUE(store.has_value());
        EXPECT_EQ(footprint->denseBytes, std::size_t{5} * 7 * 9 * sizeof(double));
        EXPECT_EQ(footprint->largestBlockBytes, std::size_t{2} * 3 * 4 * sizeof(double));
        EXPECT_EQ(workspace.pool->Current(), footprint->hostBytes);
        EXPECT_EQ(store->Account().hostBytesCharged, footprint->hostBytes);
    }
}

TEST(AccountingTest, ThePoolChargesTheBudgetOnceAndCountsUpAndDown) {
    auto budget = qcx::memory::WorkspaceBudget::Create(1u << 20);
    ASSERT_TRUE(budget.has_value());
    auto pool = HostPool::Create(*budget, 1000 * sizeof(double));
    ASSERT_TRUE(pool.has_value());
    EXPECT_EQ(budget->CommittedBytes(), 1000 * sizeof(double));
    StoreContext context{pool->get(), nullptr, 0, {}};
    {
        auto a = BlockStore<2>::Create(
            Id("a"), Spec<2>({20, 20}, {10, 10}), StorageClass::kHostDense, context);
        ASSERT_TRUE(a.has_value());
        auto b = BlockStore<2>::Create(
            Id("b"), Spec<2>({30, 30}, {10, 10}), StorageClass::kHostDense, context);
        ASSERT_FALSE(b.has_value());
        EXPECT_EQ((b.error()).id, refusal::kPoolExhausted.id);
    }

    auto again = BlockStore<2>::Create(
        Id("c"), Spec<2>({30, 30}, {10, 10}), StorageClass::kHostDense, context);
    ASSERT_TRUE(again.has_value()); // the 400 doubles came back to the pool
    EXPECT_EQ((*pool)->Peak(), 900 * sizeof(double));
    EXPECT_EQ(budget->CommittedBytes(), 1000 * sizeof(double)); // never charged again
    auto refused = HostPool::Create(*budget, 1u << 20);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ((refused.error()).id, refusal::kBudgetRefused.id);
}

TEST(AccountingTest, TheInstrumentSeesTheStoresBytes) {
    Workspace workspace;
    const auto spec = Spec<3>({4, 6, 10}, {2, 3, 5});
    ASSERT_TRUE(qcx::memory::AllocationInstrumentEnable({}).has_value());
    {
        auto chunked = BlockStore<3>::Create(
            Id("chunked"), spec, StorageClass::kHostChunked, workspace.Context());
        ASSERT_TRUE(chunked.has_value());
        EXPECT_EQ(qcx::memory::TagCurrentBytes(AllocationTag::kTensorBlock),
                  0u); // allocated at first write

        for (const auto& block : chunked->PresentBlocks())
        {
            ASSERT_TRUE(chunked->Write(block, Values(30, 1)).has_value());
        }

        EXPECT_EQ(qcx::memory::TagCurrentBytes(AllocationTag::kTensorBlock), 240u * sizeof(double));
        EXPECT_EQ(chunked->Account().residentBytes, 240u * sizeof(double));

        auto disk =
            BlockStore<3>::Create(Id("disk"), spec, StorageClass::kRawDisk, workspace.Context());
        ASSERT_TRUE(disk.has_value());

        for (const auto& block : disk->PresentBlocks())
        {
            ASSERT_TRUE(disk->Write(block, Values(30, 2)).has_value());
        }

        // The disk store holds at most its cache: two blocks of 30 doubles.
        EXPECT_EQ(disk->Account().residentBytesPeak, 60u * sizeof(double));
        EXPECT_EQ(qcx::memory::TagPeakBytes(AllocationTag::kTensorBlock), 300u * sizeof(double));
    }

    EXPECT_EQ(qcx::memory::TagCurrentBytes(AllocationTag::kTensorBlock), 0u);
    EXPECT_EQ(qcx::memory::TagAllocationCount(AllocationTag::kUnclassified), 0u);
    ASSERT_TRUE(qcx::memory::AllocationInstrumentDisable().has_value());
}

TEST(AccountingTest, ThePlacementRuleReadsByteCountsOnly) {
    PlacementRequest request{100, 100, 10, 1000, false};
    EXPECT_EQ(PlaceTensor(request), StorageClass::kHostDense);
    request.presentBytes = 50;
    EXPECT_EQ(PlaceTensor(request), StorageClass::kHostChunked);
    request.poolAvailableBytes = 40;
    EXPECT_EQ(PlaceTensor(request), StorageClass::kRawDisk);
    request.persist = true;
    EXPECT_EQ(PlaceTensor(request), StorageClass::kHdf5);
}
