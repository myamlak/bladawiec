// Every storage class returns exactly the bits it was given: per block, per
// region, after eviction, and across classes. Ranks 2, 3 and 4, ragged blocks.

#include "qcx/tensorstore/block_store.hpp"
#include "test_support.hpp"

#include <bit>
#include <cstdint>
#include <gtest/gtest.h>

using namespace qcx::tensorstore;
using namespace qcx::tensorstore::testing;
using qcx::memory::DenseView;

namespace {

/// Element-by-element bit equality: the storage contract is the exact bits,
/// and comparing the doubles' representations says so without the padding
/// questions of a raw memcmp.
bool SameBits(const std::vector<double>& left, const std::vector<double>& right) {
    if (left.size() != right.size())
    {
        return false;
    }

    for (std::size_t i = 0; i < left.size(); ++i)
    {
        if (std::bit_cast<std::uint64_t>(left[i]) != std::bit_cast<std::uint64_t>(right[i]))
        {
            return false;
        }
    }

    return true;
}

template <std::size_t Rank>
void RoundTrip(StorageClass storageClass,
               const std::array<std::size_t, Rank>& extents,
               const std::array<std::size_t, Rank>& blocks) {
    Workspace workspace;
    auto store = BlockStore<Rank>::Create(
        Id("rt"), Spec<Rank>(extents, blocks), storageClass, workspace.Context());
    ASSERT_TRUE(store.has_value()) << store.error().message;
    std::uint64_t seed = 1;

    for (const auto& block : store->PresentBlocks())
    {
        std::size_t count = 1;

        for (std::size_t e : store->BlockExtents(block))
        {
            count *= e;
        }

        ASSERT_TRUE(store->Write(block, Values(count, seed++)).has_value());
    }

    // Push every block out of a disk class's cache so the reads come from files.
    for (const auto& block : store->PresentBlocks())
    {
        ASSERT_TRUE(store->Evict(block).has_value());
    }

    seed = 1;

    for (const auto& block : store->PresentBlocks())
    {
        std::size_t count = 1;

        for (std::size_t e : store->BlockExtents(block))
        {
            count *= e;
        }

        const auto expected = Values(count, seed++);
        std::vector<double> out(count, -7.0);
        ASSERT_TRUE(store->Read(block, out).has_value());
        EXPECT_TRUE(SameBits(out, expected)) << StorageClassName(storageClass);
    }
}

} // namespace

TEST(RoundTripTest, EveryClassIsBitwiseForRanks2To4WithRaggedBlocks) {
    for (StorageClass storageClass : TestedClasses())
    {
        SCOPED_TRACE(std::string{StorageClassName(storageClass)});
        RoundTrip<2>(storageClass, {7, 5}, {3, 2});
        RoundTrip<3>(storageClass, {5, 4, 9}, {2, 3, 4});
        RoundTrip<4>(storageClass, {3, 4, 2, 5}, {2, 3, 1, 2});
    }
}

TEST(RoundTripTest, WholeTensorRegionIsTheSameBitsOnEveryClass) {
    const std::array<std::size_t, 3> extents{6, 5, 7};
    std::vector<double> reference;

    for (StorageClass storageClass : TestedClasses())
    {
        Workspace workspace;
        auto store = BlockStore<3>::Create(
            Id("region"), Spec<3>(extents, {4, 2, 3}), storageClass, workspace.Context());
        ASSERT_TRUE(store.has_value());
        const auto values = Values(std::size_t{6} * 5 * 7, 99);
        ASSERT_TRUE(store
                        ->WriteRegion({0, 0, 0},
                                      DenseView<const double, 3>::RowMajor(values.data(), extents))
                        .has_value());
        // Accumulate twice into one block: the sum's bits must not depend on the class.
        const auto extra = Values(std::size_t{4} * 2 * 3, 5);
        ASSERT_TRUE(store->Accumulate({0, 0, 0}, extra, 0.3).has_value());
        ASSERT_TRUE(store->Accumulate({0, 0, 0}, extra, -1.7).has_value());
        std::vector<double> out(values.size());
        ASSERT_TRUE(
            store->ReadRegion({0, 0, 0}, DenseView<double, 3>::RowMajor(out.data(), extents))
                .has_value());

        if (reference.empty())
        {
            reference = out;
        }

        EXPECT_TRUE(SameBits(out, reference)) << StorageClassName(storageClass);
    }
}

#if defined(QcxHasTensorstoreHdf5)
TEST(RoundTripTest, Hdf5BlocksPersistAcrossStores) {
    Workspace workspace;
    const auto spec = Spec<2>({5, 6}, {2, 4});
    const auto values = Values(30, 3);
    {
        auto store =
            BlockStore<2>::Create(Id("amplitudes"), spec, StorageClass::kHdf5, workspace.Context());
        ASSERT_TRUE(store.has_value());
        ASSERT_TRUE(
            store->WriteRegion({0, 0}, DenseView<const double, 2>::RowMajor(values.data(), {5, 6}))
                .has_value());
    }

    auto reopened =
        BlockStore<2>::Create(Id("amplitudes"), spec, StorageClass::kHdf5, workspace.Context());
    ASSERT_TRUE(reopened.has_value());
    std::vector<double> out(30);
    ASSERT_TRUE(reopened->ReadRegion({0, 0}, DenseView<double, 2>::RowMajor(out.data(), {5, 6}))
                    .has_value());
    EXPECT_TRUE(SameBits(out, values));
}
#else
TEST(RoundTripTest, Hdf5IsRefusedByNameWithoutIo) {
    Workspace workspace;
    auto store = BlockStore<2>::Create(
        Id("amplitudes"), Spec<2>({4, 4}, {2, 2}), StorageClass::kHdf5, workspace.Context());
    ASSERT_FALSE(store.has_value());
    EXPECT_EQ((store.error()).id, refusal::kHdf5WithoutIo.id);
}
#endif
