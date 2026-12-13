// DenseView (the S10 seam) and the <mdspan> probe, one answer per CI leg.

#include "qcx/memory/dense_view.hpp"

#include <gtest/gtest.h>
#include <numeric>
#include <string_view>
#include <vector>

using qcx::memory::CopyView;
using qcx::memory::DenseView;

TEST(DenseViewTest, RowMajorAddressesLayoutRight) {
    std::vector<double> data(24);
    std::iota(data.begin(), data.end(), 0.0);
    const auto view = DenseView<double, 3>::RowMajor(data.data(), {2, 3, 4});

    EXPECT_TRUE(view.IsContiguous());
    EXPECT_EQ(view.Stride(0), 12u);
    EXPECT_EQ(view.Stride(2), 1u);
    EXPECT_EQ(view(1, 2, 3), 23.0);
    EXPECT_EQ(view.Contiguous().size(), 24u);
}

TEST(DenseViewTest, SubViewIsStridedAndAddressesTheBox) {
    std::vector<double> data(24);
    std::iota(data.begin(), data.end(), 0.0);
    const auto view = DenseView<double, 3>::RowMajor(data.data(), {2, 3, 4});
    const auto box = view.Sub({1, 1, 2}, {1, 2, 2});

    EXPECT_FALSE(box.IsContiguous());
    EXPECT_EQ(box(0, 0, 0), 12.0 + 4.0 + 2.0);
    EXPECT_EQ(box(0, 1, 1), 12.0 + 8.0 + 3.0);
}

TEST(DenseViewTest, CopyViewGathersAnyStridesInRowMajorOrder) {
    std::vector<double> data(24);
    std::iota(data.begin(), data.end(), 0.0);
    const auto source =
        DenseView<const double, 3>::RowMajor(data.data(), {2, 3, 4}).Sub({0, 1, 1}, {2, 2, 3});
    std::vector<double> out(12, -1.0);
    CopyView(source, DenseView<double, 3>::RowMajor(out.data(), {2, 2, 3}));

    EXPECT_EQ(out.front(), 5.0);
    EXPECT_EQ(out.back(), 12.0 + 8.0 + 3.0);
}

TEST(MdspanProbe, MatchesTheLegsExpectation) {
#if defined(QcxHasStdMdspan)
    constexpr bool available = true;
#else
    constexpr bool available = false;
#endif
    const std::string_view expected = QcxExpectStdMdspan;
    RecordProperty("std_mdspan", available ? "ON" : "OFF");

    if (expected.empty())
    {
        GTEST_SKIP() << "no expectation set for this leg; recorded std_mdspan="
                     << (available ? "ON" : "OFF");
    }

    EXPECT_EQ(available, expected == "ON")
        << "the leg's <mdspan> answer changed: update QCX_EXPECT_STD_MDSPAN and check whether "
           "every leg now has it";
}

#if defined(QcxHasStdMdspan)
TEST(MdspanProbe, ToMdspanHasTheSameMapping) {
    std::vector<double> data(60);
    std::iota(data.begin(), data.end(), 0.0);
    const auto box =
        DenseView<double, 3>::RowMajor(data.data(), {3, 4, 5}).Sub({1, 0, 2}, {2, 3, 2});
    const auto span = box.ToMdspan();

    for (std::size_t i = 0; i < 2; ++i)
    {
        for (std::size_t j = 0; j < 3; ++j)
        {
            for (std::size_t k = 0; k < 2; ++k)
            {
                EXPECT_EQ(&(span[i, j, k]), &(box(i, j, k)));
            }
        }
    }
}
#endif
