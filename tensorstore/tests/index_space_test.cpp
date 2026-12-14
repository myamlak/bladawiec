// IndexSpace tilings and the symmetry-allowed sparsity count.

#include "qcx/tensorstore/block_store.hpp"
#include "qcx/tensorstore/refusals.hpp"
#include "test_support.hpp"

#include <gtest/gtest.h>

using namespace qcx::tensorstore;

TEST(IndexSpaceTest, SegmentsAreCutIntoRaggedBlocks) {
    const IndexSegment segments[] = {{0, 5, 0, 0}, {5, 7, 3, 0}};
    auto space = IndexSpace::Create("occ", segments, 2);
    ASSERT_TRUE(space.has_value());
    EXPECT_EQ(space->BlockCount(), 4u); // [0,2) [2,4) [4,5) [5,7)
    EXPECT_EQ(space->BlockExtent(2), 1u);
    EXPECT_EQ(space->BlockIrrep(3), 3u);
    EXPECT_EQ(space->BlockOf(4), 2u);
    EXPECT_TRUE(space->IsBoundary(5));
    EXPECT_FALSE(space->IsBoundary(3));
}

TEST(IndexSpaceTest, BoundariesMakeTheProducersChunksTheBlocks) {
    const std::size_t boundaries[] = {0, 7, 19, 20};
    auto space = IndexSpace::FromBoundaries("aux", boundaries);
    ASSERT_TRUE(space.has_value());
    EXPECT_EQ(space->BlockCount(), 3u);
    EXPECT_EQ(space->MaxBlockExtent(), 12u);
    const std::size_t bad[] = {0, 7, 7};
    EXPECT_EQ((IndexSpace::FromBoundaries("aux", bad).error()).id, refusal::kInvalidIndexSpace.id);
}

TEST(IndexSpaceTest, SymmetryAllowedKeepsExactlyTheIrrepProductBlocks) {
    // D2h-like labels 0..7 on three spaces; the brute-force count of label
    // triples with XOR == target is what the store must keep.
    std::vector<IndexSegment> segments;
    segments.reserve(8);

    for (std::uint8_t irrep = 0; irrep < 8; ++irrep)
    {
        const std::size_t begin = static_cast<std::size_t>(irrep) * 2;
        segments.push_back({begin, begin + 2, irrep, 0});
    }

    StoreSpec<3> spec{};

    for (auto& space : spec.spaces)
    {
        space = *IndexSpace::Create("s", segments, 2);
    }

    spec.sparsity = BlockSparsity::kSymmetryAllowed;

    for (std::uint8_t target = 0; target < 8; ++target)
    {
        spec.targetIrrep = target;
        std::uint64_t expected = 0;

        for (int a = 0; a < 8; ++a)
        {
            for (int b = 0; b < 8; ++b)
            {
                for (int c = 0; c < 8; ++c)
                {
                    expected += ((a ^ b ^ c) == target) ? 1 : 0;
                }
            }
        }

        auto footprint = BlockStore<3>::Predict(spec, StorageClass::kHostChunked);
        ASSERT_TRUE(footprint.has_value());
        EXPECT_EQ(footprint->presentBlocks, expected);
        EXPECT_EQ(footprint->presentBytes, expected * 8 * sizeof(double));
    }
}
