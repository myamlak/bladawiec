// The device-resident SCF transfer budget and its per-iteration gate, in
// isolation: the phases are driven with direct TransferCounter additions
// (the counted copy layer is exercised on a real device by the CUDA test
// suite), so the checks here pin the phase filing, the steady-state maximum
// and the 4096-byte gate arithmetic.

#include "qcx/memory/transfer_counter.hpp"
#include "qcx/scf/device_transfer_budget.hpp"

#include <cstdint>
#include <gtest/gtest.h>

namespace {

using qcx::memory::TransferCounter;
using qcx::scf::DeviceTransferBudget;
using qcx::scf::kDeviceTransferPerIterationLimitBytes;

// Closes any epoch a failed test may have left open so the next test
// starts from a clean counter state.
void CloseStrayEpoch() {
    (void)TransferCounter::EndEpoch();
    TransferCounter::BeginEpoch();
    (void)TransferCounter::EndEpoch();
}

TEST(DeviceTransferBudgetTest, SetupAndFirstIterationFormTheSetupFigure) {
    CloseStrayEpoch();
    DeviceTransferBudget budget;
    budget.BeginSetup();
    TransferCounter::AddHostToDevice(5000);
    budget.EndSetup();
    budget.BeginIteration();
    TransferCounter::AddHostToDevice(1000);
    budget.EndIteration();

    EXPECT_EQ(budget.SetupBytes(), 6000u);
    EXPECT_EQ(budget.PerIterationMaxBytes(), 0u);
    EXPECT_EQ(budget.IterationCount(), 1u);
    EXPECT_TRUE(budget.PerIterationGatePasses());
}

TEST(DeviceTransferBudgetTest, SteadyStateMaxIgnoresTheFirstIteration) {
    CloseStrayEpoch();
    DeviceTransferBudget budget;
    budget.BeginIteration();
    TransferCounter::AddHostToDevice(100000);
    budget.EndIteration();
    budget.BeginIteration();
    TransferCounter::AddDeviceToHost(304);
    budget.EndIteration();
    budget.BeginIteration();
    TransferCounter::AddDeviceToHost(450);
    budget.EndIteration();

    EXPECT_EQ(budget.SetupBytes(), 100000u);
    EXPECT_EQ(budget.PerIterationMaxBytes(), 450u);
    EXPECT_EQ(budget.IterationCount(), 3u);
    EXPECT_TRUE(budget.PerIterationGatePasses());
}

TEST(DeviceTransferBudgetTest, GateFailsOneByteOverTheBar) {
    CloseStrayEpoch();
    DeviceTransferBudget budget;
    budget.BeginIteration();
    budget.EndIteration();
    budget.BeginIteration();
    TransferCounter::AddHostToDevice(2048);
    TransferCounter::AddDeviceToHost(2048);
    budget.EndIteration();

    EXPECT_EQ(budget.PerIterationMaxBytes(), kDeviceTransferPerIterationLimitBytes);
    EXPECT_TRUE(budget.PerIterationGatePasses());

    budget.BeginIteration();
    TransferCounter::AddHostToDevice(2048);
    TransferCounter::AddDeviceToHost(2048);
    TransferCounter::AddForeign(1);
    budget.EndIteration();

    EXPECT_EQ(budget.PerIterationMaxBytes(), kDeviceTransferPerIterationLimitBytes + 1);
    EXPECT_EQ(budget.ForeignBytes(), 1u);
    EXPECT_FALSE(budget.PerIterationGatePasses());
}

TEST(DeviceTransferBudgetTest, ForeignBytesJoinTheGatedTotalAndAreReported) {
    CloseStrayEpoch();
    DeviceTransferBudget budget;
    budget.BeginIteration();
    budget.EndIteration();
    budget.BeginIteration();
    TransferCounter::AddHostToDevice(100);
    TransferCounter::AddForeign(5000);
    budget.EndIteration();
    budget.BeginIteration();
    TransferCounter::AddHostToDevice(100);
    budget.EndIteration();

    EXPECT_EQ(budget.PerIterationMaxBytes(), 5100u);
    EXPECT_EQ(budget.ForeignBytes(), 5000u);
    EXPECT_FALSE(budget.PerIterationGatePasses());
}

TEST(DeviceTransferBudgetTest, PostScfAndGradientAreRecordedNotGated) {
    CloseStrayEpoch();
    DeviceTransferBudget budget;
    budget.BeginIteration();
    budget.EndIteration();
    budget.BeginIteration();
    TransferCounter::AddDeviceToHost(304);
    budget.EndIteration();
    budget.BeginPostScf();
    TransferCounter::AddDeviceToHost(5776);
    budget.EndPostScf();
    budget.BeginGradient();
    TransferCounter::AddHostToDevice(2400);
    budget.EndGradient();

    EXPECT_EQ(budget.PerIterationMaxBytes(), 304u);
    EXPECT_EQ(budget.PostScfBytes(), 5776u);
    EXPECT_EQ(budget.GradientBytes(), 2400u);
    EXPECT_TRUE(budget.PerIterationGatePasses());
}

TEST(DeviceTransferBudgetTest, PlantedDensityRoundTripAddsSixteenNSquared) {
    CloseStrayEpoch();
    // Water 6-31G*: n = 19 basis functions, so the round trip is
    // 2 * 8 * n^2 = 5776 bytes - over the 4096-byte bar.
    constexpr std::uint64_t n = 19;
    constexpr std::uint64_t kDensityBytes = n * n * sizeof(double);
    constexpr std::uint64_t kBaseline = 304;

    DeviceTransferBudget control;
    control.BeginIteration();
    control.EndIteration();
    control.BeginIteration();
    TransferCounter::AddDeviceToHost(kBaseline);
    control.EndIteration();

    DeviceTransferBudget planted;
    planted.BeginIteration();
    planted.EndIteration();
    planted.BeginIteration();
    TransferCounter::AddDeviceToHost(kBaseline);
    // The planted round trip downloads D and uploads it again.
    TransferCounter::AddDeviceToHost(kDensityBytes);
    TransferCounter::AddHostToDevice(kDensityBytes);
    planted.EndIteration();

    EXPECT_EQ(planted.PerIterationMaxBytes() - control.PerIterationMaxBytes(), 2u * kDensityBytes);
    EXPECT_EQ(2u * kDensityBytes, 16u * n * n);
    EXPECT_TRUE(control.PerIterationGatePasses());
    EXPECT_FALSE(planted.PerIterationGatePasses());
}

} // namespace
