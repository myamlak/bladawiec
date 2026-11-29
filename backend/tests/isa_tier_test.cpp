// The image's ISA identity: the selected tier is one the image carries, and
// the carried set matches the configuration. The record writes both (schema
// 52), so these are the properties a consumer reads.

#include "qcx/backend/cpu_features.hpp"
#include "qcx/backend/isa_tier.hpp"

#include <algorithm>
#include <gtest/gtest.h>
#include <string_view>

TEST(IsaTierTest, TheSelectedTierIsOneTheImageCarries) {
    const auto carried = qcx::backend::CarriedIsaTiers();
    const auto selected = qcx::backend::SelectedIsaTier();

    ASSERT_FALSE(carried.empty());
    EXPECT_NE(std::find(carried.begin(), carried.end(), selected), carried.end())
        << "selected " << selected << " is not among the carried tiers";
}

TEST(IsaTierTest, TheCarriedSetIsTheConfiguration) {
#if QcxIsaDispatch
    const auto carried = qcx::backend::CarriedIsaTiers();
    ASSERT_EQ(carried.size(), 2u);
    EXPECT_EQ(carried[0], "baseline");
    EXPECT_EQ(carried[1], "avx2");

    // The dispatch answer is the host's, through the predicate the kernels
    // read - so a qemu host without AVX2 selects the baseline tier.
    EXPECT_EQ(qcx::backend::SelectedIsaTier(),
              qcx::backend::CpuHasAvx2() ? std::string_view{"avx2"} : std::string_view{"baseline"});
#elif QcxIsaCarriesAvx2
    const auto carried = qcx::backend::CarriedIsaTiers();
    ASSERT_EQ(carried.size(), 1u);
    EXPECT_EQ(carried[0], "avx2");
    EXPECT_EQ(qcx::backend::SelectedIsaTier(), "avx2");
#else
    const auto carried = qcx::backend::CarriedIsaTiers();
    ASSERT_EQ(carried.size(), 1u);
    EXPECT_EQ(carried[0], "baseline");
    EXPECT_EQ(qcx::backend::SelectedIsaTier(), "baseline");
#endif
}
