#pragma once

/// \file
/// The process-wide host-device transfer counter: every byte the CUDA copy
/// layer moves across the bus, plus the bytes a wrapper adds for copies a
/// third-party library performs internally, bucketed by accounting epoch.

#include <cstdint>

namespace qcx::memory {

/// The host-device bus traffic measured within one accounting epoch.
///
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-memory
struct TransferEpochTotals {
    /// Bytes copied from host memory to device memory (counted cudaMemcpy
    /// H->D plus recorded foreign traffic in this direction if any).
    std::uint64_t hostToDeviceBytes = 0;
    /// Bytes copied from device memory to host memory (counted cudaMemcpy
    /// D->H).
    std::uint64_t deviceToHostBytes = 0;
    /// Bytes a wrapper knows a third-party library moved across the bus
    /// outside this library's copy layer (for example a device batch entry
    /// that copies host spans internally); included in Total().
    std::uint64_t foreignBytes = 0;

    /// All bus traffic of the epoch, foreign bytes included - the gated total.
    /// \returns hostToDeviceBytes + deviceToHostBytes + foreignBytes.
    std::uint64_t Total() const noexcept {
        return hostToDeviceBytes + deviceToHostBytes + foreignBytes;
    }
};

/// The process-wide host-device transfer counter.
///
/// Every copy the CUDA allocator traits perform
/// (AllocatorTraits<CudaTag>::CopyToHost / CopyFromHost) adds its byte count
/// here, so the byte traffic of a code region is measured at the one layer
/// that performs the copies rather than restated at each call site. The
/// count is process-wide (one instance per image, defined in the memory
/// library) and monotone; epochs take two snapshots of it and report the
/// difference.
///
/// Only one epoch is open at a time - the SCF driver opens one at the top of
/// an iteration and closes it at the bottom - so BeginEpoch and EndEpoch are
/// meant to be called from that one driver thread. The byte counters
/// themselves are atomic, so copy calls from other threads never lose bytes.
/// \ingroup qcx-memory
class TransferCounter {
public:
    TransferCounter() = delete;

    /// Records \p bytes copied from host memory to device memory.
    /// \param bytes Bytes moved (zero is a no-op).
    static void AddHostToDevice(std::uint64_t bytes) noexcept;

    /// Records \p bytes copied from device memory to host memory.
    /// \param bytes Bytes moved (zero is a no-op).
    static void AddDeviceToHost(std::uint64_t bytes) noexcept;

    /// Records \p bytes a third-party library moved across the bus outside
    /// the counted copy layer; included in the epoch total.
    /// \param bytes Bytes moved (zero is a no-op).
    static void AddForeign(std::uint64_t bytes) noexcept;

    /// Opens an accounting epoch: the cumulative counters are snapshotted,
    /// and EndEpoch reports what was added since. Calling BeginEpoch while
    /// an epoch is already open restarts the snapshot.
    static void BeginEpoch() noexcept;

    /// Closes the open epoch and returns its traffic.
    /// \returns The bytes added since the matching BeginEpoch (all zero when
    /// no epoch is open).
    static TransferEpochTotals EndEpoch() noexcept;

    /// The cumulative traffic since process start.
    /// \returns The three running totals.
    static TransferEpochTotals Cumulative() noexcept;
};

} // namespace qcx::memory
