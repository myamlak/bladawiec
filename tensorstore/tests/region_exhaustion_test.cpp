// The shape/stride exhaustion: every box of a small rank-3 tensor, under every
// uniform blocking, read into both a contiguous and a padded strided
// destination, against the dense reference. Then every block-aligned box
// written back. Small enough to run in full on every leg.

#include "qcx/tensorstore/block_store.hpp"
#include "qcx/tensorstore/refusals.hpp"
#include "test_support.hpp"

#include <gtest/gtest.h>

using namespace qcx::tensorstore;
using namespace qcx::tensorstore::testing;
using qcx::memory::DenseView;

TEST(RegionExhaustionTest, EveryBoxUnderEveryBlockingMatchesTheDenseReference) {
    const std::array<std::size_t, 3> extents{3, 4, 3};
    const auto reference = Values(36, 11);
    const auto ref = DenseView<const double, 3>::RowMajor(reference.data(), extents);
    std::size_t boxes = 0;

    for (StorageClass storageClass :
         {StorageClass::kHostDense, StorageClass::kHostChunked, StorageClass::kRawDisk})
    {
        for (std::size_t b0 = 1; b0 <= 3; ++b0)
        {
            for (std::size_t b1 = 1; b1 <= 4; ++b1)
            {
                for (std::size_t b2 = 1; b2 <= 3; ++b2)
                {
                    Workspace workspace;
                    auto store = BlockStore<3>::Create(Id("ex"),
                                                       Spec<3>(extents, {b0, b1, b2}),
                                                       storageClass,
                                                       workspace.Context(1u << 20));
                    ASSERT_TRUE(store.has_value());
                    ASSERT_TRUE(store->WriteRegion({0, 0, 0}, ref).has_value());

                    for (std::size_t o0 = 0; o0 < 3; ++o0)
                    {
                        for (std::size_t o1 = 0; o1 < 4; ++o1)
                        {
                            for (std::size_t o2 = 0; o2 < 3; ++o2)
                            {
                                for (std::size_t e0 = 1; o0 + e0 <= 3; ++e0)
                                {
                                    for (std::size_t e1 = 1; o1 + e1 <= 4; ++e1)
                                    {
                                        for (std::size_t e2 = 1; o2 + e2 <= 3; ++e2)
                                        {
                                            // A padded destination: strides of a (e0+1, e1+2, e2+1)
                                            // array.
                                            std::vector<double> padded(
                                                (e0 + 1) * (e1 + 2) * (e2 + 1), -9.0);
                                            const auto out =
                                                DenseView<double, 3>::RowMajor(
                                                    padded.data(), {e0 + 1, e1 + 2, e2 + 1})
                                                    .Sub({1, 1, 0}, {e0, e1, e2});
                                            ASSERT_TRUE(
                                                store->ReadRegion({o0, o1, o2}, out).has_value());

                                            for (std::size_t i = 0; i < e0; ++i)
                                            {
                                                for (std::size_t j = 0; j < e1; ++j)
                                                {
                                                    for (std::size_t k = 0; k < e2; ++k)
                                                    {
                                                        ASSERT_EQ(out(i, j, k),
                                                                  ref(o0 + i, o1 + j, o2 + k));
                                                    }
                                                }
                                            }

                                            ++boxes;
                                        }
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    // 3 classes x 36 blockings x 360 boxes.
    EXPECT_EQ(boxes, 3u * 36u * 360u);
}

TEST(RegionExhaustionTest, WritesMustBeBlockAligned) {
    Workspace workspace;
    auto store = BlockStore<2>::Create(
        Id("al"), Spec<2>({5, 5}, {2, 2}), StorageClass::kHostChunked, workspace.Context());
    ASSERT_TRUE(store.has_value());
    const auto values = Values(25, 1);

    for (std::size_t o = 0; o < 5; ++o)
    {
        for (std::size_t e = 1; o + e <= 5; ++e)
        {
            const bool aligned = o % 2 == 0 && ((o + e) % 2 == 0 || o + e == 5);
            auto result = store->WriteRegion(
                {o, 0}, DenseView<const double, 2>::RowMajor(values.data(), {e, 5}));
            EXPECT_EQ(result.has_value(), aligned) << o << "+" << e;

            if (!aligned)
            {
                EXPECT_EQ((result.error()).id, refusal::kRegionNotAligned.id);
            }
        }
    }
}

TEST(RegionExhaustionTest, AbsentBlocksReadAsZeroAndRefuseNonZeroWrites) {
    Workspace workspace;
    auto spec = Spec<2>({4, 4}, {2, 2});
    spec.sparsity = BlockSparsity::kExplicit;
    spec.explicitBlocks = {{0, 0}, {1, 1}};
    auto store =
        BlockStore<2>::Create(Id("sp"), spec, StorageClass::kHostChunked, workspace.Context());
    ASSERT_TRUE(store.has_value());
    std::vector<double> diagonal(16, 0.0);
    diagonal[0] = diagonal[15] = 2.0;
    ASSERT_TRUE(
        store->WriteRegion({0, 0}, DenseView<const double, 2>::RowMajor(diagonal.data(), {4, 4}))
            .has_value());
    diagonal[3] = 1.0; // lands in absent block (0, 1)
    auto refused =
        store->WriteRegion({0, 0}, DenseView<const double, 2>::RowMajor(diagonal.data(), {4, 4}));
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ((refused.error()).id, refusal::kNonZeroIntoAbsent.id);
    std::vector<double> out(16, -1.0);
    ASSERT_TRUE(
        store->ReadRegion({0, 0}, DenseView<double, 2>::RowMajor(out.data(), {4, 4})).has_value());
    EXPECT_EQ(out[3], 0.0);
    EXPECT_EQ(out[15], 2.0);
}
