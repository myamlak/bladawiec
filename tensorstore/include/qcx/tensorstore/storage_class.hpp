#pragma once

#include <cstddef>
#include <cstdint>
#include <string_view>

namespace qcx::tensorstore {

/// Where a store's blocks live. The class never changes a number: every class
/// returns the same bits for the same writes (the round-trip and invariance
/// tests pin that), so placement is a cost decision only.
/// \ingroup qcx-tensorstore
enum class StorageClass : std::uint8_t {
    kHostDense, ///< One 64-byte-aligned host array for the whole tensor; a block is a strided view.
    kHostChunked, ///< One host array per present block, allocated at its first write.
    kRawDisk, ///< One raw scratch file per block, through a pinned LRU host cache.
    kHdf5, ///< One dataset per block in an HDF5 file; persists; needs QCX_ENABLE_IO.
};

/// The class's token for records and refusals.
/// \ingroup qcx-tensorstore
/// \param storageClass The class.
/// \returns "host-dense", "host-chunked", "raw-disk" or "hdf5".
constexpr std::string_view StorageClassName(StorageClass storageClass) noexcept {
    switch (storageClass)
    {
    case StorageClass::kHostDense:
        return "host-dense";
    case StorageClass::kHostChunked:
        return "host-chunked";
    case StorageClass::kRawDisk:
        return "raw-disk";
    case StorageClass::kHdf5:
        return "hdf5";
    }

    return "unknown";
}

/// What the placement rule needs to know about a store.
/// \ingroup qcx-tensorstore
struct PlacementRequest {
    std::uint64_t presentBytes = 0; ///< Bytes of the blocks the sparsity keeps.
    std::uint64_t denseBytes = 0; ///< Bytes of every block (the full tensor).
    std::uint64_t largestBlockBytes = 0; ///< The largest present block.
    std::uint64_t poolAvailableBytes = 0; ///< HostPool::Available() at planning time.
    bool persist = false; ///< A later run must reopen it (restart, checkpoint).
};

/// The placement rule, stated once. In order:
/// 1. persist -> kHdf5 (and only then: scratch never pays for self-description).
/// 2. every block present and the whole tensor fits the pool -> kHostDense
///    (one allocation; a block-aligned region is a view, no gather).
/// 3. the present blocks fit the pool -> kHostChunked (absent blocks cost nothing).
/// 4. otherwise -> kRawDisk, whose cache must hold two of its largest blocks.
/// It reads byte counts only - never the machine's free disk, never a clock -
/// so the same request places the same way on every machine.
/// \ingroup qcx-tensorstore
/// \param request The store's sizes and the pool's room.
/// \returns The class.
constexpr StorageClass PlaceTensor(const PlacementRequest& request) noexcept {
    if (request.persist)
    {
        return StorageClass::kHdf5;
    }

    if (request.presentBytes == request.denseBytes &&
        request.denseBytes <= request.poolAvailableBytes)
    {
        return StorageClass::kHostDense;
    }

    if (request.presentBytes <= request.poolAvailableBytes)
    {
        return StorageClass::kHostChunked;
    }

    return StorageClass::kRawDisk;
}

} // namespace qcx::tensorstore
