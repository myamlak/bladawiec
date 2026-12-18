// The process-wide host-device transfer counter. The state lives in this
// translation unit, not in a header-inline variable: a shared-library build
// has one qcx.dll image, and an inline variable would give every consumer
// image its own zeroed copy that never sees the library's copies.

#include "qcx/memory/transfer_counter.hpp"

#include <atomic>

namespace qcx::memory {
namespace {

std::atomic<std::uint64_t> gHostToDeviceBytes{0};
std::atomic<std::uint64_t> gDeviceToHostBytes{0};
std::atomic<std::uint64_t> gForeignBytes{0};

// The open epoch's baseline snapshot. The driver opens and closes one epoch
// at a time on its own thread, so plain storage is enough; the counters the
// snapshot is taken from are atomic.
std::uint64_t gEpochHostToDeviceBytes = 0;
std::uint64_t gEpochDeviceToHostBytes = 0;
std::uint64_t gEpochForeignBytes = 0;
bool gEpochOpen = false;

} // namespace

void TransferCounter::AddHostToDevice(std::uint64_t bytes) noexcept {
    if (bytes != 0)
    {
        gHostToDeviceBytes.fetch_add(bytes, std::memory_order_relaxed);
    }
}

void TransferCounter::AddDeviceToHost(std::uint64_t bytes) noexcept {
    if (bytes != 0)
    {
        gDeviceToHostBytes.fetch_add(bytes, std::memory_order_relaxed);
    }
}

void TransferCounter::AddForeign(std::uint64_t bytes) noexcept {
    if (bytes != 0)
    {
        gForeignBytes.fetch_add(bytes, std::memory_order_relaxed);
    }
}

void TransferCounter::BeginEpoch() noexcept {
    gEpochHostToDeviceBytes = gHostToDeviceBytes.load(std::memory_order_relaxed);
    gEpochDeviceToHostBytes = gDeviceToHostBytes.load(std::memory_order_relaxed);
    gEpochForeignBytes = gForeignBytes.load(std::memory_order_relaxed);
    gEpochOpen = true;
}

TransferEpochTotals TransferCounter::EndEpoch() noexcept {
    if (!gEpochOpen)
    {
        return {};
    }

    gEpochOpen = false;
    TransferEpochTotals totals;
    totals.hostToDeviceBytes =
        gHostToDeviceBytes.load(std::memory_order_relaxed) - gEpochHostToDeviceBytes;
    totals.deviceToHostBytes =
        gDeviceToHostBytes.load(std::memory_order_relaxed) - gEpochDeviceToHostBytes;
    totals.foreignBytes = gForeignBytes.load(std::memory_order_relaxed) - gEpochForeignBytes;
    return totals;
}

TransferEpochTotals TransferCounter::Cumulative() noexcept {
    TransferEpochTotals totals;
    totals.hostToDeviceBytes = gHostToDeviceBytes.load(std::memory_order_relaxed);
    totals.deviceToHostBytes = gDeviceToHostBytes.load(std::memory_order_relaxed);
    totals.foreignBytes = gForeignBytes.load(std::memory_order_relaxed);
    return totals;
}

} // namespace qcx::memory
