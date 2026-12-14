// HostBlock: the single-copy tagged allocation the tensorstore's blocks use,
// and the instrument hook that makes tensor bytes visible.

#include "qcx/memory/allocation_instrument.hpp"
#include "qcx/memory/host_block.hpp"

#include <cstdint>
#include <gtest/gtest.h>

using qcx::memory::AllocationTag;
using qcx::memory::HostBlock;

TEST(HostBlockTest, ZeroedAlignedAndRefusesZero) {
    auto block = HostBlock<double>::Create(1000);
    ASSERT_TRUE(block.has_value());
    EXPECT_EQ(reinterpret_cast<std::uintptr_t>(block->Elements().data()) %
                  qcx::memory::kHostBlockAlignment,
              0u);

    for (double value : block->Elements())
    {
        EXPECT_EQ(value, 0.0);
    }

    EXPECT_FALSE(HostBlock<double>::Create(0).has_value());
}

TEST(HostBlockTest, TheInstrumentSeesExactlyTheBlockBytes) {
    ASSERT_TRUE(qcx::memory::AllocationInstrumentEnable({}).has_value());
    {
        auto a = HostBlock<double>::Create(1000);
        auto b = HostBlock<double>::Create(24);
        ASSERT_TRUE(a && b);
        EXPECT_EQ(qcx::memory::TagCurrentBytes(AllocationTag::kTensorBlock),
                  1024u * sizeof(double));
    }

    EXPECT_EQ(qcx::memory::TagCurrentBytes(AllocationTag::kTensorBlock), 0u);
    EXPECT_EQ(qcx::memory::TagPeakBytes(AllocationTag::kTensorBlock), 1024u * sizeof(double));
    EXPECT_EQ(qcx::memory::TagAllocationCount(AllocationTag::kTensorBlock), 2u);
    EXPECT_EQ(qcx::memory::TagAllocationCount(AllocationTag::kUnclassified), 0u);
    ASSERT_TRUE(qcx::memory::AllocationInstrumentDisable().has_value());
}

TEST(HostBlockTest, TheTagIsNamedAndUnclassifiedStaysLast) {
    EXPECT_STREQ(qcx::memory::AllocationTagName(AllocationTag::kTensorBlock), "tensor_block");
    EXPECT_EQ(static_cast<std::size_t>(AllocationTag::kUnclassified) + 1,
              qcx::memory::kAllocationTagCount);
}
