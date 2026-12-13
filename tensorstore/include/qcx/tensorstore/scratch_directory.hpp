#pragma once

#include "qcx/error.hpp"
#include "qcx/tensorstore/tensor_id.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <span>

namespace qcx::tensorstore {

/// Where and how much scratch a run may use.
/// \ingroup qcx-tensorstore
struct ScratchOptions {
    std::filesystem::path root; ///< The scratch volume's directory; the run directory goes inside.
    std::uint64_t quotaBytes = 0; ///< Upper bound on the run's block-file bytes; 0 = no quota.
    std::uint64_t reserveFreeBytes = 256ull << 20; ///< Volume bytes a preflight leaves free.
    bool keepOnExit = false; ///< Keep the run directory after Close (debugging only).
    bool sweepStale = true; ///< Remove dead runs' directories under root at Create.
};

/// What a stale sweep did.
/// \ingroup qcx-tensorstore
struct SweepReport {
    std::size_t removed = 0; ///< Run directories whose owner was gone, removed.
    std::size_t live = 0; ///< Run directories whose lock is held by a live process, kept.
    std::uint64_t bytesFreed = 0; ///< Bytes of the removed directories' files.
};

/// One run's scratch directory: `<root>/qcx-scratch-<pid>-<nonce>/`, one raw
/// file per block, named `<tensor id>.<block key, 16 hex>.blk`.
///
/// THE POLICY.
/// - Create makes the directory and holds an OS lock on `owner.lock` inside it
///   for the run's lifetime (flock on POSIX, an exclusive-share handle on
///   Windows). The OS drops that lock when the process dies, however it dies.
/// - A block file is a 64-byte header (magic, version, tensor-id hash, block
///   key, rank, extents, element count, FNV-1a-64 of the payload) and the
///   payload in native byte order. A file is written as `<name>.tmp` and
///   renamed over the final name, so a reader sees a complete old block or a
///   complete new one, never a torn one. There is no fsync: a scratch file
///   only has to outlive its writer's next read in the same process, and a
///   crash makes the whole directory garbage anyway.
/// - Space is checked twice: a store's predicted bytes against the quota and
///   the volume's free space before it writes anything (CheckSpace), and every
///   write against the quota and the write's own result. A failed write
///   removes its .tmp, leaves the previous content of the block intact and
///   refuses with tensorstore.scratch-write-failed.
/// - Close refuses while a store is registered, then lists what is left: any
///   file but the lock is a leak (tensorstore.scratch-leak). The directory is
///   removed either way unless keepOnExit.
/// - On a crash the directory stays. The next Create on the same root with
///   sweepStale removes every `qcx-scratch-*` directory whose lock it can take
///   (its owner is dead) and keeps every one it cannot (its owner is live). A
///   network filesystem whose locks are advisory-only is out of contract: put
///   scratch on a local volume.
/// \ingroup qcx-tensorstore
class ScratchDirectory {
public:
    /// The bytes of a block file's header.
    static constexpr std::uint64_t kHeaderBytes = 64;

    /// Creates and locks the run directory (after the stale sweep, if asked).
    /// \param options Root, quota and policy.
    /// \returns The directory, or tensorstore.scratch-directory-failed.
    static qcx::Result<std::unique_ptr<ScratchDirectory>> Create(const ScratchOptions& options);

    /// Removes the run directories under \p root whose owner is gone.
    /// \param root The scratch root.
    /// \returns What was removed and kept.
    static qcx::Result<SweepReport> SweepStale(const std::filesystem::path& root);

    /// The run directory.
    /// \returns Its path.
    const std::filesystem::path& Path() const noexcept;

    /// Admission for \p bytes of new block files: the quota, then the volume.
    /// \param bytes The bytes a store will write at most (headers included).
    /// \returns Success, or tensorstore.scratch-insufficient-space.
    qcx::Result<void> CheckSpace(std::uint64_t bytes) const;

    /// Writes (creates or replaces) one block file.
    /// \param id The tensor.
    /// \param blockKey The block's linear key in its store.
    /// \param extents The block extents (rank 1..4), stamped and checked on read.
    /// \param payload The elements, row-major over extents.
    /// \returns Success, tensorstore.scratch-quota-exceeded or
    /// tensorstore.scratch-write-failed.
    qcx::Result<void> WriteBlockFile(const TensorId& id,
                                     std::uint64_t blockKey,
                                     std::span<const std::uint32_t> extents,
                                     std::span<const double> payload);

    /// Reads one block file, checking every header field and the checksum.
    /// \param id The tensor.
    /// \param blockKey The block's key.
    /// \param extents The extents the block must have.
    /// \param out Receives the elements; its size is the element count.
    /// \returns Success, or tensorstore.block-file-corrupt.
    qcx::Result<void> ReadBlockFile(const TensorId& id,
                                    std::uint64_t blockKey,
                                    std::span<const std::uint32_t> extents,
                                    std::span<double> out) const;

    /// Removes one block file (absent is not an error).
    /// \param id The tensor.
    /// \param blockKey The block's key.
    /// \param payloadBytes The payload bytes it held (to uncharge the quota).
    void RemoveBlockFile(const TensorId& id,
                         std::uint64_t blockKey,
                         std::uint64_t payloadBytes) noexcept;

    /// Claims an id for a disk-class store.
    /// \param id The tensor.
    /// \returns Success, or tensorstore.duplicate-tensor-id.
    qcx::Result<void> RegisterStore(const TensorId& id);

    /// Releases an id claimed by RegisterStore.
    /// \param id The tensor.
    void UnregisterStore(const TensorId& id) noexcept;

    /// The block-file bytes on disk now (headers included).
    /// \returns The bytes.
    std::uint64_t DiskBytes() const noexcept;

    /// The largest DiskBytes() so far.
    /// \returns The high-water mark.
    std::uint64_t PeakDiskBytes() const noexcept;

    /// The block files on disk now.
    /// \returns The count.
    std::uint64_t FileCount() const noexcept;

    /// The leak check and removal. Refuses (and changes nothing) while a store
    /// is registered; otherwise reports any leftover file as a leak, then
    /// removes the directory unless keepOnExit.
    /// \returns Success, tensorstore.scratch-stores-alive or tensorstore.scratch-leak.
    qcx::Result<void> Close();

    /// Removes the directory if Close was not called (unless keepOnExit).
    ~ScratchDirectory();

    ScratchDirectory(const ScratchDirectory&) = delete;
    /// Not copyable: one owner per run directory.
    ScratchDirectory& operator=(const ScratchDirectory&) = delete;

private:
    struct State;
    explicit ScratchDirectory(std::unique_ptr<State> state);
    std::unique_ptr<State> _state;
};

} // namespace qcx::tensorstore
