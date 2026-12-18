// The process-wide host-device transfer counter: epoch deltas, the foreign
// bucket's place in the gated total, the restart rule and the no-epoch
// answer. The counted copy sites themselves are exercised by the CUDA tests.

#include "qcx/memory/transfer_counter.hpp"

#include <cstdint>
#include <gtest/gtest.h>

namespace {

using qcx::memory::TransferCounter;
using qcx::memory::TransferEpochTotals;

// No CUDA needed to test the counter arithmetic; the copy sites that feed it
// live behind the CUDA allocator traits and have their own device tests.

TEST(TransferCounterTest, EpochReportsBytesAddedInsideIt) {
    (void)TransferCounter::EndEpoch();
    const TransferEpochTotals before = TransferCounter::Cumulative();
    TransferCounter::BeginEpoch();
    TransferCounter::AddHostToDevice(1024);
    TransferCounter::AddDeviceToHost(256);
    TransferCounter::AddForeign(4096);
    const TransferEpochTotals epoch = TransferCounter::EndEpoch();

    EXPECT_EQ(epoch.hostToDeviceBytes, 1024u);
    EXPECT_EQ(epoch.deviceToHostBytes, 256u);
    EXPECT_EQ(epoch.foreignBytes, 4096u);
    EXPECT_EQ(epoch.Total(), 1024u + 256u + 4096u);

    const TransferEpochTotals after = TransferCounter::Cumulative();
    EXPECT_EQ(after.hostToDeviceBytes - before.hostToDeviceBytes, 1024u);
    EXPECT_EQ(after.deviceToHostBytes - before.deviceToHostBytes, 256u);
    EXPECT_EQ(after.foreignBytes - before.foreignBytes, 4096u);
}

TEST(TransferCounterTest, TrafficOutsideAnEpochIsNotInTheNextEpoch) {
    (void)TransferCounter::EndEpoch();
    TransferCounter::AddDeviceToHost(77);
    TransferCounter::BeginEpoch();
    TransferCounter::AddHostToDevice(10);
    const TransferEpochTotals epoch = TransferCounter::EndEpoch();
    EXPECT_EQ(epoch.hostToDeviceBytes, 10u);
    EXPECT_EQ(epoch.deviceToHostBytes, 0u);
    EXPECT_EQ(epoch.foreignBytes, 0u);

    TransferCounter::AddDeviceToHost(99);
    TransferCounter::BeginEpoch();
    const TransferEpochTotals empty = TransferCounter::EndEpoch();
    EXPECT_EQ(empty.Total(), 0u);
}

TEST(TransferCounterTest, EndEpochWithoutBeginEpochIsZero) {
    (void)TransferCounter::EndEpoch();
    const TransferEpochTotals epoch = TransferCounter::EndEpoch();
    EXPECT_EQ(epoch.hostToDeviceBytes, 0u);
    EXPECT_EQ(epoch.deviceToHostBytes, 0u);
    EXPECT_EQ(epoch.foreignBytes, 0u);
    EXPECT_EQ(epoch.Total(), 0u);
}

TEST(TransferCounterTest, BeginEpochAgainRestartsTheSnapshot) {
    (void)TransferCounter::EndEpoch();
    TransferCounter::BeginEpoch();
    TransferCounter::AddHostToDevice(100);
    TransferCounter::BeginEpoch();
    TransferCounter::AddDeviceToHost(8);
    const TransferEpochTotals epoch = TransferCounter::EndEpoch();
    EXPECT_EQ(epoch.hostToDeviceBytes, 0u);
    EXPECT_EQ(epoch.deviceToHostBytes, 8u);
}

TEST(TransferCounterTest, ZeroByteAddsAreNoOps) {
    (void)TransferCounter::EndEpoch();
    TransferCounter::BeginEpoch();
    TransferCounter::AddHostToDevice(0);
    TransferCounter::AddDeviceToHost(0);
    TransferCounter::AddForeign(0);
    EXPECT_EQ(TransferCounter::EndEpoch().Total(), 0u);
}

} // namespace
