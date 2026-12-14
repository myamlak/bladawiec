// The two disk classes behind one internal interface, so BlockStore's cache,
// pin and eviction logic is written once. Not public API.

#pragma once

#include "qcx/error.hpp"
#include "qcx/tensorstore/scratch_directory.hpp"
#include "qcx/tensorstore/tensor_id.hpp"

#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace qcx::tensorstore::internal {

/// Where a disk-class block's bytes go.
class DiskBackend {
public:
    virtual ~DiskBackend() = default;
    /// Writes one block (creates or replaces).
    virtual qcx::Result<void> Write(std::uint64_t key,
                                    std::span<const std::uint32_t> extents,
                                    std::span<const double> payload) = 0;
    /// Reads one block.
    virtual qcx::Result<void> Read(std::uint64_t key,
                                   std::span<const std::uint32_t> extents,
                                   std::span<double> out) const = 0;
    /// Whether the block already exists (an HDF5 file reopened for restart).
    virtual bool Exists(std::uint64_t key) const = 0;
    /// Removes one block; a no-op for a persisting backend.
    virtual void Remove(std::uint64_t key, std::uint64_t payloadBytes) noexcept = 0;
    /// The file bytes one block of \p payloadBytes costs.
    virtual std::uint64_t FileBytes(std::uint64_t payloadBytes) const noexcept = 0;
    /// Whether blocks outlive the store.
    virtual bool Persists() const noexcept = 0;
};

/// Raw block files in a scratch directory.
std::unique_ptr<DiskBackend> MakeRawBackend(ScratchDirectory& scratch, const TensorId& id);

/// Datasets `/tensorstore/<id>/<key>` in an HDF5 file; refuses without IO.
qcx::Result<std::unique_ptr<DiskBackend>> MakeHdf5Backend(const std::filesystem::path& file,
                                                          const TensorId& id);

} // namespace qcx::tensorstore::internal
