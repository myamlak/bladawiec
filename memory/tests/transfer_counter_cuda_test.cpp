// The counted CUDA copy sites: DeviceBuffer syncs go through
// AllocatorTraits<CudaTag>::CopyToHost / CopyFromHost, so each real copy
// lands in the process-wide TransferCounter and a no-op sync lands nothing.
// The planted density round trip (a 19 x 19 double tensor synced down and
// back up) moves 16 n^2 = 5776 bytes.

#include "qcx/backend/tags.hpp"
#include "qcx/memory/cuda_allocator_traits.hpp"
#include "qcx/memory/device_buffer.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/memory/transfer_counter.hpp"

#include <cstddef>
#include <gtest/gtest.h>

namespace {

using CudaDoubleBuffer = qcx::memory::DeviceBuffer<double, qcx::backend::CudaTag>;
using CudaDoubleTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CudaTag>;
using qcx::memory::TransferCounter;

TEST(TransferCounterCudaTest, SyncCopiesAreCountedInBothDirections) {
    auto buffer = CudaDoubleBuffer::Create(128);
    ASSERT_TRUE(buffer.has_value()) << buffer.error().message;

    // Upload outside the measured epoch: the buffer starts host-canonical.
    ASSERT_TRUE(buffer->SyncToDevice().has_value());

    TransferCounter::BeginEpoch();
    buffer->MarkDeviceDirty();
    ASSERT_TRUE(buffer->SyncToHost().has_value());
    const auto download = TransferCounter::EndEpoch();
    EXPECT_EQ(download.hostToDeviceBytes, 0u);
    EXPECT_EQ(download.deviceToHostBytes, 128u * sizeof(double));
    EXPECT_EQ(download.foreignBytes, 0u);

    TransferCounter::BeginEpoch();
    buffer->MarkHostDirty();
    ASSERT_TRUE(buffer->SyncToDevice().has_value());
    const auto upload = TransferCounter::EndEpoch();
    EXPECT_EQ(upload.hostToDeviceBytes, 128u * sizeof(double));
    EXPECT_EQ(upload.deviceToHostBytes, 0u);
    EXPECT_EQ(upload.foreignBytes, 0u);

    // Both copies agree: either sync is a no-op and moves nothing.
    TransferCounter::BeginEpoch();
    ASSERT_TRUE(buffer->SyncToHost().has_value());
    ASSERT_TRUE(buffer->SyncToDevice().has_value());
    EXPECT_EQ(TransferCounter::EndEpoch().Total(), 0u);
}

TEST(TransferCounterCudaTest, ForeignBytesJoinTheEpochTotal) {
    TransferCounter::BeginEpoch();
    TransferCounter::AddForeign(36000000);
    const auto epoch = TransferCounter::EndEpoch();
    EXPECT_EQ(epoch.foreignBytes, 36000000u);
    EXPECT_EQ(epoch.Total(), 36000000u);
}

TEST(TransferCounterCudaTest, PlantedDensityRoundTripIsSixteenNSquared) {
    constexpr std::size_t n = 19; // water 6-31G* function count
    auto density = CudaDoubleTensor2::Create({n, n});
    ASSERT_TRUE(density.has_value()) << density.error().message;
    ASSERT_TRUE(density->ToDevice().has_value());

    // Control steady-state iteration: the device-resident density crosses
    // nothing.
    TransferCounter::BeginEpoch();
    const auto control = TransferCounter::EndEpoch();
    EXPECT_EQ(control.Total(), 0u);

    // Planted iteration: download, then force the return upload. SyncToHost
    // leaves both copies valid, so the host-dirty mark between the two
    // copies is what makes the round trip move 2 * 8 n^2 bytes.
    TransferCounter::BeginEpoch();
    density->MarkDeviceDirty();
    ASSERT_TRUE(density->ToHost().has_value());
    density->MarkHostDirty();
    ASSERT_TRUE(density->ToDevice().has_value());
    const auto planted = TransferCounter::EndEpoch();

    EXPECT_EQ(planted.deviceToHostBytes, n * n * sizeof(double));
    EXPECT_EQ(planted.hostToDeviceBytes, n * n * sizeof(double));
    EXPECT_EQ(planted.Total(), 16u * n * n);
    EXPECT_GT(planted.Total(), 4096u);
}

} // namespace
