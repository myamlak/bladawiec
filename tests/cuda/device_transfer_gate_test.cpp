// The counted copy layer against the per-iteration gate on a real device:
// the planted density round trip moves 16 n^2 bytes through
// AllocatorTraits<CudaTag> (both directions synced inside one iteration
// epoch) and must fail the gate, while the same run without the plant stays
// at zero steady-state traffic and passes. The 19 x 19 density buffer is the
// water 6-31G* function count (n = 19: 16 n^2 = 5776 > 4096).

#include "qcx/backend/tags.hpp"
#include "qcx/memory/cuda_allocator_traits.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/scf/device_transfer_budget.hpp"

#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>

namespace {

using CudaDensityTensor = qcx::memory::Tensor<double, 2, qcx::backend::CudaTag>;

constexpr std::size_t kFunctions = 19;

// Forces one full device-to-host and host-to-device round trip of the whole
// tensor inside the open epoch: the device-dirty mark forces the download
// even when both copies agree, and the host-dirty mark forces the return
// upload (SyncToHost alone leaves both copies valid, so a bare
// SyncToDevice after it is a no-op).
void PlantedRoundTrip(CudaDensityTensor& density) {
    density.MarkDeviceDirty();
    ASSERT_TRUE(density.ToHost().has_value());
    density.MarkHostDirty();
    ASSERT_TRUE(density.ToDevice().has_value());
}

TEST(DeviceTransferGateCudaTest, PlantedRoundTripFailsTheGateControlPasses) {
    auto density = CudaDensityTensor::Create({kFunctions, kFunctions});
    ASSERT_TRUE(density.has_value()) << density.error().message;

    // Setup: make the density device-resident once, before any epoch.
    auto uploaded = density->ToDevice();

    if (!uploaded.has_value())
    {
        // No usable CUDA device (kDeviceError): skip rather than pass.
        ASSERT_EQ(uploaded.error().code, qcx::ErrorCode::kDeviceError) << uploaded.error().message;
        GTEST_SKIP() << "no CUDA device: " << uploaded.error().message;
    }

    constexpr std::uint64_t kDensityBytes = kFunctions * kFunctions * sizeof(double);
    ASSERT_EQ(2u * kDensityBytes, 16u * kFunctions * kFunctions);

    // Control: the steady-state iteration touches nothing across the bus.
    qcx::scf::DeviceTransferBudget control;
    control.BeginIteration();
    control.EndIteration();
    control.BeginIteration();
    control.EndIteration();
    EXPECT_EQ(control.PerIterationMaxBytes(), 0u);
    EXPECT_TRUE(control.PerIterationGatePasses());

    // Planted: the round trip moves the density down and back up.
    qcx::scf::DeviceTransferBudget planted;
    planted.BeginIteration();
    planted.EndIteration();
    planted.BeginIteration();
    PlantedRoundTrip(*density);
    planted.EndIteration();
    EXPECT_EQ(planted.PerIterationMaxBytes(), 16u * kFunctions * kFunctions);
    EXPECT_EQ(planted.PerIterationMaxBytes() - control.PerIterationMaxBytes(), 2u * kDensityBytes);
    EXPECT_FALSE(planted.PerIterationGatePasses());

    // The loop's own per-iteration boundary carries a few hundred bytes of
    // scalars; with those added the planted run still fails by the same
    // 16 n^2 margin.
    qcx::scf::DeviceTransferBudget budgetedControl;
    budgetedControl.BeginIteration();
    budgetedControl.EndIteration();
    budgetedControl.BeginIteration();
    qcx::memory::TransferCounter::AddDeviceToHost(304);
    budgetedControl.EndIteration();

    qcx::scf::DeviceTransferBudget budgetedPlanted;
    budgetedPlanted.BeginIteration();
    budgetedPlanted.EndIteration();
    budgetedPlanted.BeginIteration();
    PlantedRoundTrip(*density);
    qcx::memory::TransferCounter::AddDeviceToHost(304);
    budgetedPlanted.EndIteration();

    EXPECT_EQ(budgetedPlanted.PerIterationMaxBytes() - budgetedControl.PerIterationMaxBytes(),
              16u * kFunctions * kFunctions);
    EXPECT_TRUE(budgetedControl.PerIterationGatePasses());
    EXPECT_FALSE(budgetedPlanted.PerIterationGatePasses());
}

} // namespace
