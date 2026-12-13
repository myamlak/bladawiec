#pragma once

#include "qcx/error.hpp"
#include "qcx/memory/dense_view.hpp"
#include "qcx/tensorstore/host_pool.hpp"
#include "qcx/tensorstore/index_space.hpp"
#include "qcx/tensorstore/scratch_directory.hpp"
#include "qcx/tensorstore/storage_class.hpp"
#include "qcx/tensorstore/tensor_id.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <memory>
#include <span>
#include <vector>

namespace qcx::tensorstore {

/// Which blocks exist. An absent block is zero and costs nothing.
/// \ingroup qcx-tensorstore
enum class BlockSparsity : std::uint8_t {
    kDense, ///< Every block.
    kSymmetryAllowed, ///< Blocks whose irrep labels XOR to targetIrrep (abelian groups).
    kExplicit, ///< The listed blocks.
};

/// What a present block holds before its first write.
/// \ingroup qcx-tensorstore
enum class InitialContent : std::uint8_t {
    kZero, ///< Zeros; no storage is touched until the first write.
    kRequireWrite, ///< Reading it is refused (tensorstore.block-never-written).
};

/// A store's shape, fixed at Create. The spaces are copied into the store.
/// \ingroup qcx-tensorstore
/// \tparam Rank Number of dimensions (2, 3 or 4).
template <std::size_t Rank> struct StoreSpec {
    std::array<IndexSpace, Rank> spaces; ///< One space per dimension.
    BlockSparsity sparsity = BlockSparsity::kDense; ///< Which blocks exist.
    std::uint8_t targetIrrep = 0; ///< kSymmetryAllowed only.
    std::vector<std::array<std::size_t, Rank>> explicitBlocks; ///< kExplicit only.
    InitialContent initial = InitialContent::kZero; ///< Unwritten-block policy.
};

/// What a store draws on.
/// \ingroup qcx-tensorstore
struct StoreContext {
    HostPool* pool = nullptr; ///< Required: every host byte is charged here.
    ScratchDirectory* scratch = nullptr; ///< Required for kRawDisk.
    std::size_t cacheBytes = 0; ///< kRawDisk/kHdf5 cache; 0 = two largest blocks.
    std::filesystem::path hdf5File; ///< kHdf5 only: the file (created if missing).
};

/// The sizes a store will have, known before Create (the planner's input).
/// \ingroup qcx-tensorstore
struct StoreFootprint {
    std::uint64_t presentBlocks = 0; ///< Blocks the sparsity keeps.
    std::uint64_t presentBytes = 0; ///< Their element bytes.
    std::uint64_t denseBytes = 0; ///< Every block's element bytes.
    std::uint64_t largestBlockBytes = 0; ///< The largest present block.
    std::uint64_t hostBytes = 0; ///< Pool charge for the class (data or cache).
    std::uint64_t diskBytes = 0; ///< Block-file bytes at most (headers included); 0 on host.
};

/// What a store has done: the memory record and the counted-work tests' truth.
/// \ingroup qcx-tensorstore
struct StoreAccount {
    std::uint64_t hostBytesCharged = 0; ///< Pool bytes held now.
    std::uint64_t hostBytesPeak = 0; ///< Largest pool bytes held.
    std::uint64_t residentBytes = 0; ///< Element bytes materialized in host memory now.
    std::uint64_t residentBytesPeak = 0; ///< Largest residentBytes.
    std::uint64_t diskBytes = 0; ///< This store's block-file bytes now.
    std::uint64_t diskBytesPeak = 0; ///< Largest diskBytes.
    std::uint64_t blocksWritten = 0; ///< Write and region-write blocks.
    std::uint64_t blocksRead = 0; ///< Read and region-read blocks.
    std::uint64_t accumulates = 0; ///< Accumulate calls.
    std::uint64_t cacheHits = 0; ///< Disk classes: block found in the cache.
    std::uint64_t cacheMisses = 0; ///< Disk classes: block read from its file.
    std::uint64_t evictions = 0; ///< Blocks dropped from the cache.
    std::uint64_t writeBacks = 0; ///< Dirty blocks written to their files.
    std::uint64_t filesCreated = 0; ///< Block files created.
    std::uint64_t filesRemoved = 0; ///< Block files removed.
};

/// How a pin uses its block.
/// \ingroup qcx-tensorstore
enum class Access : std::uint8_t {
    kRead, ///< Read-only; many read pins of one block may coexist.
    kWrite, ///< The pin may write; the block is dirty when the pin is released.
};

template <std::size_t Rank> class BlockStore;

/// A pinned block: while it lives, its view is valid and the block cannot be
/// evicted. Move-only; released by its destructor. It must not outlive its store.
/// \ingroup qcx-tensorstore
/// \tparam Rank The store's rank.
template <std::size_t Rank> class BlockPin {
public:
    /// An empty pin.
    BlockPin() noexcept = default;
    /// Releases the pin.
    ~BlockPin();
    /// Move construction.
    /// \param other Source; left empty.
    BlockPin(BlockPin&& other) noexcept;
    /// Move assignment.
    /// \param other Source; left empty.
    /// \returns This pin.
    BlockPin& operator=(BlockPin&& other) noexcept;
    BlockPin(const BlockPin&) = delete;
    /// Not copyable: one release per pin.
    BlockPin& operator=(const BlockPin&) = delete;

    /// The block, read-only.
    /// \returns The view.
    qcx::memory::DenseView<const double, Rank> View() const noexcept;

    /// The block, writable.
    /// \returns The view.
    /// \pre the pin was acquired with Access::kWrite.
    qcx::memory::DenseView<double, Rank> MutableView() const noexcept;

private:
    friend class BlockStore<Rank>;
    using Release = void (*)(void*, std::uint64_t, Access) noexcept;
    BlockPin(void* owner,
             Release release,
             std::uint64_t key,
             Access access,
             qcx::memory::DenseView<double, Rank> view) noexcept;
    void Reset() noexcept;

    void* _owner = nullptr;
    Release _release = nullptr;
    std::uint64_t _key = 0;
    Access _access = Access::kRead;
    qcx::memory::DenseView<double, Rank> _view;
};

/// A blocked dense tensor of doubles.
///
/// Invariants: a block's elements are row-major over its block extents; a
/// block outside the sparsity is zero and is never stored; ForEachBlock and
/// PresentBlocks visit blocks in lexicographic block order on every class, so
/// a sum over blocks is the same sum everywhere; calls on one store are
/// serialized by the store (Phase 3 holds one mutex per store; the contract
/// promised to callers is only "distinct blocks may be used concurrently", so a
/// finer lock can come later without an API change).
/// \ingroup qcx-tensorstore
/// \tparam Rank Number of dimensions (2, 3 or 4).
template <std::size_t Rank> class BlockStore {
public:
    using BlockIndex = std::array<std::size_t, Rank>; ///< Block coordinates.
    using Index = std::array<std::size_t, Rank>; ///< Element coordinates or extents.

    /// The most block files one tensor may own.
    static constexpr std::uint64_t kMaxBlockFiles = 1u << 20;

    /// The sizes a store would have.
    /// \param spec The shape.
    /// \param storageClass The class.
    /// \param cacheBytes The disk-class cache (0 = two largest blocks).
    /// \returns The footprint, or tensorstore.invalid-spec.
    static qcx::Result<StoreFootprint> Predict(const StoreSpec<Rank>& spec,
                                               StorageClass storageClass,
                                               std::size_t cacheBytes = 0);

    /// Creates a store: charges the pool (data for host classes, the cache for
    /// disk classes), and for kRawDisk registers the id and checks the space.
    /// \param id The tensor's name; block files are named from it.
    /// \param spec The shape.
    /// \param storageClass The class (PlaceTensor's answer, or the caller's).
    /// \param context Pool, scratch and cache.
    /// \returns The store, or a refusal (invalid-spec, host-pool-exhausted,
    /// cache-too-small, no-scratch-directory, too-many-block-files,
    /// scratch-insufficient-space, duplicate-tensor-id, hdf5-class-without-io).
    static qcx::Result<BlockStore> Create(TensorId id,
                                          StoreSpec<Rank> spec,
                                          StorageClass storageClass,
                                          StoreContext context);

    /// Releases host bytes to the pool and removes every block file.
    ~BlockStore();
    /// Move construction.
    /// \param other Source; left empty.
    BlockStore(BlockStore&& other) noexcept;
    /// Move assignment.
    /// \param other Source; left empty.
    /// \returns This store.
    BlockStore& operator=(BlockStore&& other) noexcept;
    BlockStore(const BlockStore&) = delete;
    /// Not copyable: a store owns its storage.
    BlockStore& operator=(const BlockStore&) = delete;

    /// The tensor's id.
    /// \returns The id.
    const TensorId& Id() const noexcept;
    /// The class.
    /// \returns The class given at Create.
    StorageClass Class() const noexcept;
    /// The tensor's extents.
    /// \returns Element extents per dimension.
    Index Extents() const noexcept;
    /// The block grid.
    /// \returns Block counts per dimension.
    BlockIndex BlockGrid() const noexcept;
    /// One dimension's index space.
    /// \param dim The dimension.
    /// \returns The space.
    const IndexSpace& Space(std::size_t dim) const noexcept;
    /// Whether a block is in the sparsity.
    /// \param block The block.
    /// \returns Whether it is stored.
    bool IsPresent(const BlockIndex& block) const noexcept;
    /// A block's extents.
    /// \param block The block.
    /// \returns Element extents.
    Index BlockExtents(const BlockIndex& block) const noexcept;
    /// A block's first element.
    /// \param block The block.
    /// \returns Element offsets.
    Index BlockOffsets(const BlockIndex& block) const noexcept;
    /// The present blocks, lexicographic.
    /// \returns The list.
    std::vector<BlockIndex> PresentBlocks() const;

    /// Copies a block out.
    /// \param block The block.
    /// \param out The block's element count, row-major.
    /// \returns Success, or block-absent, shape-mismatch, block-never-written,
    /// block-file-corrupt.
    qcx::Result<void> Read(const BlockIndex& block, std::span<double> out) const;
    /// Replaces a block.
    /// \param block The block.
    /// \param in The block's element count, row-major.
    /// \returns Success, or block-absent, shape-mismatch, store-frozen, a
    /// pool or scratch refusal.
    qcx::Result<void> Write(const BlockIndex& block, std::span<const double> in);
    /// block += scale * in, element by element in row-major order.
    /// \param block The block.
    /// \param in The block's element count.
    /// \param scale The factor.
    /// \returns As Write.
    qcx::Result<void> Accumulate(const BlockIndex& block,
                                 std::span<const double> in,
                                 double scale = 1.0);

    /// Gathers the element box [offsets, offsets + out.Extents()) into \p out,
    /// whatever its strides; absent blocks give zeros. The call an occupied
    /// batch of an RI-MP2 energy makes: all (a, P) for i in the batch.
    /// \param offsets The box's first element.
    /// \param out The destination (its extents are the box's).
    /// \returns Success, or shape-mismatch, block-never-written, block-file-corrupt.
    qcx::Result<void> ReadRegion(const Index& offsets,
                                 qcx::memory::DenseView<double, Rank> out) const;
    /// Scatters a block-aligned box into the store (whole blocks only).
    /// \param offsets The box's first element; a block boundary in every dimension.
    /// \param in The source; its far corner is also a block boundary.
    /// \returns Success, or region-not-block-aligned, nonzero-into-absent-block, as Write.
    qcx::Result<void> WriteRegion(const Index& offsets,
                                  qcx::memory::DenseView<const double, Rank> in);

    /// The block itself, without a copy (host classes only).
    /// \param block The block.
    /// \returns The view, or view-needs-host-class, block-absent, block-never-written.
    qcx::Result<qcx::memory::DenseView<const double, Rank>> View(const BlockIndex& block) const;
    /// Pins a block in host memory (every class; disk classes load it).
    /// \param block The block.
    /// \param access Read or write.
    /// \returns The pin, or block-absent, pin-conflict, cache-exhausted-by-pins, store-frozen.
    qcx::Result<BlockPin<Rank>> Acquire(const BlockIndex& block, Access access);
    /// Drops a block from host memory, writing it back first if dirty.
    /// \param block The block.
    /// \returns true when a cached copy was dropped; false on host classes and
    /// for a block not cached; an Error when the write-back fails.
    qcx::Result<bool> Evict(const BlockIndex& block);
    /// Writes every dirty cached block back.
    /// \returns Success, or a scratch refusal.
    qcx::Result<void> Flush();
    /// Makes the store read-only, so it can be shared (keepFactors, CCSD).
    void Freeze() noexcept;
    /// Whether Freeze was called.
    /// \returns The flag.
    bool IsFrozen() const noexcept;

    /// Visits every present block in lexicographic order.
    /// \param visit Called with the block and a read-only view of it.
    /// \returns The first visitor error, or a load error.
    qcx::Result<void> ForEachBlock(
        const std::function<qcx::Result<void>(
            const BlockIndex&, qcx::memory::DenseView<const double, Rank>)>& visit) const;

    /// The store's account.
    /// \returns A snapshot.
    StoreAccount Account() const;

private:
    struct State;
    explicit BlockStore(std::unique_ptr<State> state) noexcept;
    std::unique_ptr<State> _state;
};

extern template class BlockStore<2>;
extern template class BlockStore<3>;
extern template class BlockStore<4>;
extern template class BlockPin<2>;
extern template class BlockPin<3>;
extern template class BlockPin<4>;

} // namespace qcx::tensorstore
