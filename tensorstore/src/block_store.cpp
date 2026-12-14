#include "qcx/tensorstore/block_store.hpp"

#include "disk_backend.hpp"
#include "qcx/memory/host_block.hpp"
#include "qcx/tensorstore/refusals.hpp"

#include <algorithm>
#include <limits>
#include <mutex>
#include <string>
#include <utility>

namespace qcx::tensorstore {

namespace {

using qcx::memory::DenseView;
using qcx::memory::HostBlock;

std::string Text(std::uint64_t value) {
    return std::to_string(value);
}

} // namespace

// ---------------------------------------------------------------------------
// BlockPin
// ---------------------------------------------------------------------------

template <std::size_t Rank>
BlockPin<Rank>::BlockPin(void* owner,
                         Release release,
                         std::uint64_t key,
                         Access access,
                         DenseView<double, Rank> view) noexcept :
    _owner(owner), _release(release), _key(key), _access(access), _view(view) {}

template <std::size_t Rank> BlockPin<Rank>::~BlockPin() {
    Reset();
}

template <std::size_t Rank>
BlockPin<Rank>::BlockPin(BlockPin&& other) noexcept :
    _owner(std::exchange(other._owner, nullptr)), _release(other._release), _key(other._key),
    _access(other._access), _view(other._view) {}

template <std::size_t Rank> BlockPin<Rank>& BlockPin<Rank>::operator=(BlockPin&& other) noexcept {
    if (this != &other)
    {
        Reset();
        _owner = std::exchange(other._owner, nullptr);
        _release = other._release;
        _key = other._key;
        _access = other._access;
        _view = other._view;
    }

    return *this;
}

template <std::size_t Rank> void BlockPin<Rank>::Reset() noexcept {
    if (_owner != nullptr)
    {
        _release(_owner, _key, _access);
        _owner = nullptr;
    }
}

template <std::size_t Rank> DenseView<const double, Rank> BlockPin<Rank>::View() const noexcept {
    return _view;
}

template <std::size_t Rank> DenseView<double, Rank> BlockPin<Rank>::MutableView() const noexcept {
    return _view;
}

// ---------------------------------------------------------------------------
// BlockStore state
// ---------------------------------------------------------------------------

template <std::size_t Rank> struct BlockStore<Rank>::State {
    /// One block's bookkeeping. `data` is the block's host copy: always for
    /// kHostChunked once touched, the cached copy for the disk classes, unused
    /// for kHostDense (which views into `dense`).
    struct Slot {
        bool present = false;
        bool written = false;
        bool onDisk = false;
        bool dirty = false;
        bool writePinned = false;
        std::uint32_t readPins = 0;
        std::uint64_t lastUse = 0;
        std::uint64_t elements = 0;
        HostBlock<double> data;
    };

    State(TensorId tensorId,
          StoreSpec<Rank> storeSpec,
          StorageClass cls,
          StoreContext storeContext) :
        id(std::move(tensorId)), spec(std::move(storeSpec)), storageClass(cls),
        context(std::move(storeContext)) {}

    TensorId id;
    StoreSpec<Rank> spec;
    StorageClass storageClass;
    StoreContext context;
    Index extents{};
    BlockIndex grid{};
    std::vector<Slot> slots;
    HostBlock<double> dense;
    std::unique_ptr<internal::DiskBackend> disk;
    std::uint64_t poolCharge = 0;
    std::uint64_t cacheCapacity = 0;
    std::uint64_t tick = 0;
    bool frozen = false;
    bool registered = false;
    mutable std::recursive_mutex mutex;
    StoreAccount account;

    bool IsDiskClass() const noexcept {
        return storageClass == StorageClass::kRawDisk || storageClass == StorageClass::kHdf5;
    }

    std::uint64_t KeyOf(const BlockIndex& block) const noexcept {
        std::uint64_t key = 0;

        for (std::size_t d = 0; d < Rank; ++d)
        {
            key = key * grid[d] + block[d];
        }

        return key;
    }

    BlockIndex BlockOfKey(std::uint64_t key) const noexcept {
        BlockIndex block{};

        for (std::size_t d = Rank; d-- > 0;)
        {
            block[d] = static_cast<std::size_t>(key % grid[d]);
            key /= grid[d];
        }

        return block;
    }

    bool InGrid(const BlockIndex& block) const noexcept {
        for (std::size_t d = 0; d < Rank; ++d)
        {
            if (block[d] >= grid[d])
            {
                return false;
            }
        }

        return true;
    }

    Index ExtentsOf(const BlockIndex& block) const noexcept {
        Index out{};

        for (std::size_t d = 0; d < Rank; ++d)
        {
            out[d] = spec.spaces[d].BlockExtent(block[d]);
        }

        return out;
    }

    Index OffsetsOf(const BlockIndex& block) const noexcept {
        Index out{};

        for (std::size_t d = 0; d < Rank; ++d)
        {
            out[d] = spec.spaces[d].BlockBegin(block[d]);
        }

        return out;
    }

    std::array<std::uint32_t, Rank> Extents32(const BlockIndex& block) const noexcept {
        std::array<std::uint32_t, Rank> out{};
        const Index e = ExtentsOf(block);

        for (std::size_t d = 0; d < Rank; ++d)
        {
            out[d] = static_cast<std::uint32_t>(e[d]);
        }

        return out;
    }

    void NoteResident(std::int64_t deltaBytes) noexcept {
        account.residentBytes = static_cast<std::uint64_t>(
            static_cast<std::int64_t>(account.residentBytes) + deltaBytes);
        account.residentBytesPeak = std::max(account.residentBytesPeak, account.residentBytes);
    }

    void NoteDisk(std::int64_t deltaBytes) noexcept {
        account.diskBytes =
            static_cast<std::uint64_t>(static_cast<std::int64_t>(account.diskBytes) + deltaBytes);
        account.diskBytesPeak = std::max(account.diskBytesPeak, account.diskBytes);
    }

    /// Writes a cached dirty block to its backend.
    qcx::Result<void> WriteBack(std::uint64_t key) {
        Slot& slot = slots[key];
        const auto extents32 = Extents32(BlockOfKey(key));
        auto written = disk->Write(key, extents32, slot.data.Elements());

        if (!written)
        {
            return written;
        }

        if (!slot.onDisk)
        {
            ++account.filesCreated;
            NoteDisk(static_cast<std::int64_t>(disk->FileBytes(slot.elements * sizeof(double))));
        }

        slot.onDisk = true;
        slot.dirty = false;
        ++account.writeBacks;
        return {};
    }

    /// Drops one cached block (writing it back first when dirty).
    qcx::Result<void> Drop(std::uint64_t key) {
        Slot& slot = slots[key];

        if (slot.dirty)
        {
            auto back = WriteBack(key);

            if (!back)
            {
                return back;
            }
        }

        NoteResident(-static_cast<std::int64_t>(slot.data.Bytes()));
        slot.data.Reset();
        ++account.evictions;
        return {};
    }

    /// Makes room for \p bytes in the disk-class cache, least recently used first.
    qcx::Result<void> MakeRoom(std::uint64_t bytes) {
        while (account.residentBytes + bytes > cacheCapacity)
        {
            std::uint64_t victim = std::numeric_limits<std::uint64_t>::max();
            std::uint64_t oldest = std::numeric_limits<std::uint64_t>::max();

            for (std::uint64_t key = 0; key < slots.size(); ++key)
            {
                const Slot& slot = slots[key];

                if (slot.data.Size() != 0 && slot.readPins == 0 && !slot.writePinned &&
                    slot.lastUse < oldest)
                {
                    oldest = slot.lastUse;
                    victim = key;
                }
            }

            if (victim == std::numeric_limits<std::uint64_t>::max())
            {
                return std::unexpected(
                    Refuse(refusal::kCachePinned,
                           id.Text() + ": cache " + Text(cacheCapacity) + " bytes"));
            }

            auto dropped = Drop(victim);

            if (!dropped)
            {
                return dropped;
            }
        }

        return {};
    }

    /// The host view of a present block, materializing it if needed.
    /// \param load Whether the block's current value is needed (false for a
    /// full overwrite, which then skips reading the file).
    qcx::Result<DenseView<double, Rank>> Materialize(std::uint64_t key, bool load) {
        Slot& slot = slots[key];
        const BlockIndex block = BlockOfKey(key);
        slot.lastUse = ++tick;

        if (storageClass == StorageClass::kHostDense)
        {
            Index strides{};
            std::size_t stride = 1;

            for (std::size_t d = Rank; d-- > 0;)
            {
                strides[d] = stride;
                stride *= extents[d];
            }

            const Index offsets = OffsetsOf(block);
            std::size_t offset = 0;

            for (std::size_t d = 0; d < Rank; ++d)
            {
                offset += offsets[d] * strides[d];
            }

            return DenseView<double, Rank>::Strided(
                dense.Elements().data() + offset, ExtentsOf(block), strides);
        }

        if (slot.data.Size() == 0)
        {
            if (IsDiskClass())
            {
                auto room = MakeRoom(slot.elements * sizeof(double));

                if (!room)
                {
                    return std::unexpected(room.error());
                }
            }

            auto allocated = HostBlock<double>::Create(slot.elements);

            if (!allocated)
            {
                return std::unexpected(allocated.error());
            }

            slot.data = std::move(*allocated);
            NoteResident(static_cast<std::int64_t>(slot.data.Bytes()));

            if (IsDiskClass() && load && slot.onDisk)
            {
                ++account.cacheMisses;
                const auto extents32 = Extents32(block);
                auto read = disk->Read(key, extents32, slot.data.Elements());

                if (!read)
                {
                    NoteResident(-static_cast<std::int64_t>(slot.data.Bytes()));
                    slot.data.Reset();
                    return std::unexpected(read.error());
                }
            }
        } else if (IsDiskClass())
        { ++account.cacheHits; }

        return DenseView<double, Rank>::RowMajor(slot.data.Elements().data(), ExtentsOf(block));
    }

    /// Checks presence and the unwritten-read policy for a read.
    qcx::Result<void> CheckReadable(std::uint64_t key) const {
        const Slot& slot = slots[key];

        if (!slot.present)
        {
            return std::unexpected(Refuse(refusal::kBlockAbsent, id.Text()));
        }

        if (!slot.written && spec.initial == InitialContent::kRequireWrite)
        {
            return std::unexpected(
                Refuse(refusal::kBlockNeverWritten, id.Text() + " block " + Text(key)));
        }

        return {};
    }

    qcx::Result<void> CheckWritable(std::uint64_t key) const {
        if (frozen)
        {
            return std::unexpected(Refuse(refusal::kStoreFrozen, id.Text()));
        }

        if (!slots[key].present)
        {
            return std::unexpected(Refuse(refusal::kBlockAbsent, id.Text()));
        }

        if (slots[key].writePinned || slots[key].readPins != 0)
        {
            return std::unexpected(
                Refuse(refusal::kPinConflict, id.Text() + " block " + Text(key)));
        }

        return {};
    }

    void MarkWritten(std::uint64_t key) noexcept {
        slots[key].written = true;
        slots[key].dirty = IsDiskClass();
    }

    static void ReleasePin(void* owner, std::uint64_t key, Access access) noexcept {
        auto* state = static_cast<State*>(owner);
        std::lock_guard guard(state->mutex);
        Slot& slot = state->slots[key];

        if (access == Access::kWrite)
        {
            slot.writePinned = false;
        } else if (slot.readPins > 0)
        { --slot.readPins; }
    }
};

// ---------------------------------------------------------------------------
// BlockStore
// ---------------------------------------------------------------------------

namespace {

template <std::size_t Rank>
bool AllowedBySparsity(const StoreSpec<Rank>& spec, const std::array<std::size_t, Rank>& block) {
    switch (spec.sparsity)
    {
    case BlockSparsity::kDense:
        return true;
    case BlockSparsity::kSymmetryAllowed: {
        std::uint8_t product = 0;

        for (std::size_t d = 0; d < Rank; ++d)
        {
            product ^= spec.spaces[d].BlockIrrep(block[d]);
        }

        return product == spec.targetIrrep;
    }

    case BlockSparsity::kExplicit:
        return std::find(spec.explicitBlocks.begin(), spec.explicitBlocks.end(), block) !=
               spec.explicitBlocks.end();
    }

    return false;
}

} // namespace

template <std::size_t Rank>
qcx::Result<StoreFootprint> BlockStore<Rank>::Predict(const StoreSpec<Rank>& spec,
                                                      StorageClass storageClass,
                                                      std::size_t cacheBytes) {
    StoreFootprint footprint;
    BlockIndex grid{};
    std::uint64_t blockCount = 1;

    for (std::size_t d = 0; d < Rank; ++d)
    {
        grid[d] = spec.spaces[d].BlockCount();

        if (grid[d] == 0)
        {
            return std::unexpected(
                Refuse(refusal::kInvalidSpec, "dimension " + Text(d) + " has no blocks"));
        }

        blockCount *= grid[d];
    }

    for (const BlockIndex& block : spec.explicitBlocks)
    {
        for (std::size_t d = 0; d < Rank; ++d)
        {
            if (block[d] >= grid[d])
            {
                return std::unexpected(
                    Refuse(refusal::kInvalidSpec, "an explicit block lies beyond the grid"));
            }
        }
    }

    BlockIndex block{};

    for (std::uint64_t key = 0; key < blockCount; ++key)
    {
        std::uint64_t rest = key;

        for (std::size_t d = Rank; d-- > 0;)
        {
            block[d] = static_cast<std::size_t>(rest % grid[d]);
            rest /= grid[d];
        }

        std::uint64_t bytes = sizeof(double);

        for (std::size_t d = 0; d < Rank; ++d)
        {
            bytes *= spec.spaces[d].BlockExtent(block[d]);
        }

        footprint.denseBytes += bytes;

        if (AllowedBySparsity(spec, block))
        {
            ++footprint.presentBlocks;
            footprint.presentBytes += bytes;
            footprint.largestBlockBytes = std::max(footprint.largestBlockBytes, bytes);
        }
    }

    const std::uint64_t cache = cacheBytes != 0 ? cacheBytes : 2 * footprint.largestBlockBytes;

    switch (storageClass)
    {
    case StorageClass::kHostDense:
        footprint.hostBytes = footprint.denseBytes;
        break;
    case StorageClass::kHostChunked:
        footprint.hostBytes = footprint.presentBytes;
        break;
    case StorageClass::kRawDisk:
        footprint.hostBytes = cache;
        footprint.diskBytes =
            footprint.presentBlocks * ScratchDirectory::kHeaderBytes + footprint.presentBytes;
        break;
    case StorageClass::kHdf5:
        footprint.hostBytes = cache;
        footprint.diskBytes = footprint.presentBytes;
        break;
    }

    return footprint;
}

template <std::size_t Rank>
qcx::Result<BlockStore<Rank>> BlockStore<Rank>::Create(TensorId id,
                                                       StoreSpec<Rank> spec,
                                                       StorageClass storageClass,
                                                       StoreContext context) {
    auto footprint = Predict(spec, storageClass, context.cacheBytes);

    if (!footprint)
    {
        return std::unexpected(footprint.error());
    }

    // The raw block-file header stores each block extent in a 32-bit field;
    // a larger block would truncate it and the file would not describe the
    // block it holds.
    for (std::size_t d = 0; d < Rank; ++d)
    {
        if (spec.spaces[d].MaxBlockExtent() > std::numeric_limits<std::uint32_t>::max())
        {
            return std::unexpected(
                Refuse(refusal::kInvalidSpec, id.Text() + ": a block extent exceeds 2^32"));
        }
    }

    if (context.pool == nullptr)
    {
        return std::unexpected(Refuse(refusal::kInvalidSpec, id.Text() + ": no host pool"));
    }

    auto state =
        std::make_unique<State>(std::move(id), std::move(spec), storageClass, std::move(context));
    const bool diskClass = state->IsDiskClass();

    if (diskClass && state->context.cacheBytes != 0 &&
        state->context.cacheBytes < 2 * footprint->largestBlockBytes)
    {
        return std::unexpected(Refuse(refusal::kCacheTooSmall,
                                      Text(state->context.cacheBytes) + " < 2 x " +
                                          Text(footprint->largestBlockBytes)));
    }

    if (storageClass == StorageClass::kRawDisk)
    {
        if (state->context.scratch == nullptr)
        {
            return std::unexpected(Refuse(refusal::kNoScratch, state->id.Text()));
        }

        if (footprint->presentBlocks > kMaxBlockFiles)
        {
            return std::unexpected(
                Refuse(refusal::kTooManyBlockFiles, Text(footprint->presentBlocks)));
        }

        auto space = state->context.scratch->CheckSpace(footprint->diskBytes);

        if (!space)
        {
            return std::unexpected(space.error());
        }

        auto claimed = state->context.scratch->RegisterStore(state->id);

        if (!claimed)
        {
            return std::unexpected(claimed.error());
        }

        state->registered = true;
        state->disk = internal::MakeRawBackend(*state->context.scratch, state->id);
    }

    if (storageClass == StorageClass::kHdf5)
    {
        auto backend = internal::MakeHdf5Backend(state->context.hdf5File, state->id);

        if (!backend)
        {
            return std::unexpected(backend.error());
        }

        state->disk = std::move(*backend);
    }

    if (!state->context.pool->Charge(footprint->hostBytes))
    {
        if (state->registered)
        {
            state->context.scratch->UnregisterStore(state->id);
        }

        return std::unexpected(Refuse(refusal::kPoolExhausted,
                                      state->id.Text() + ": " + Text(footprint->hostBytes) +
                                          " bytes asked, " +
                                          Text(state->context.pool->Available()) + " available"));
    }

    state->poolCharge = footprint->hostBytes;
    state->cacheCapacity = diskClass ? footprint->hostBytes : 0;
    state->account.hostBytesCharged = state->poolCharge;
    state->account.hostBytesPeak = state->poolCharge;
    std::uint64_t blockCount = 1;

    for (std::size_t d = 0; d < Rank; ++d)
    {
        state->grid[d] = state->spec.spaces[d].BlockCount();
        state->extents[d] = state->spec.spaces[d].Extent();
        blockCount *= state->grid[d];
    }

    state->slots.resize(blockCount);

    for (std::uint64_t key = 0; key < blockCount; ++key)
    {
        auto& slot = state->slots[key];
        const BlockIndex block = state->BlockOfKey(key);
        slot.present = AllowedBySparsity(state->spec, block);
        slot.elements = 1;

        for (std::size_t extent : state->ExtentsOf(block))
        {
            slot.elements *= extent;
        }

        // A reopened HDF5 file: blocks already on disk are written content.
        if (slot.present && state->disk != nullptr && state->disk->Exists(key))
        {
            slot.onDisk = true;
            slot.written = true;
        }
    }

    if (storageClass == StorageClass::kHostDense)
    {
        auto dense = HostBlock<double>::Create(footprint->denseBytes / sizeof(double));

        if (!dense)
        {
            state->context.pool->Credit(state->poolCharge);
            return std::unexpected(dense.error());
        }

        state->dense = std::move(*dense);
        state->NoteResident(static_cast<std::int64_t>(state->dense.Bytes()));
    }

    return BlockStore{std::move(state)};
}

template <std::size_t Rank>
BlockStore<Rank>::BlockStore(std::unique_ptr<State> state) noexcept : _state(std::move(state)) {}

template <std::size_t Rank> BlockStore<Rank>::~BlockStore() {
    if (_state == nullptr)
    {
        return;
    }

    if (_state->disk != nullptr)
    {
        if (_state->disk->Persists())
        {
            // A destructor cannot propagate the Result; the flush error is
            // the disk's and nothing can act on it here.
            // NOLINTNEXTLINE(bugprone-unused-return-value)
            (void)Flush();
        } else
        {
            for (std::uint64_t key = 0; key < _state->slots.size(); ++key)
            {
                if (_state->slots[key].onDisk)
                {
                    _state->disk->Remove(key, _state->slots[key].elements * sizeof(double));
                }
            }
        }
    }

    for (auto& slot : _state->slots)
    {
        slot.data.Reset();
    }

    _state->dense.Reset();
    _state->context.pool->Credit(_state->poolCharge);

    if (_state->registered)
    {
        _state->context.scratch->UnregisterStore(_state->id);
    }
}

template <std::size_t Rank> BlockStore<Rank>::BlockStore(BlockStore&& other) noexcept = default;

template <std::size_t Rank>
BlockStore<Rank>& BlockStore<Rank>::operator=(BlockStore&& other) noexcept {
    if (this != &other)
    {
        BlockStore discarded{std::move(*this)};
        _state = std::move(other._state);
    }

    return *this;
}

template <std::size_t Rank> const TensorId& BlockStore<Rank>::Id() const noexcept {
    return _state->id;
}

template <std::size_t Rank> StorageClass BlockStore<Rank>::Class() const noexcept {
    return _state->storageClass;
}

template <std::size_t Rank>
typename BlockStore<Rank>::Index BlockStore<Rank>::Extents() const noexcept {
    return _state->extents;
}

template <std::size_t Rank>
typename BlockStore<Rank>::BlockIndex BlockStore<Rank>::BlockGrid() const noexcept {
    return _state->grid;
}

template <std::size_t Rank>
const IndexSpace& BlockStore<Rank>::Space(std::size_t dim) const noexcept {
    return _state->spec.spaces[dim];
}

template <std::size_t Rank>
bool BlockStore<Rank>::IsPresent(const BlockIndex& block) const noexcept {
    return _state->InGrid(block) && _state->slots[_state->KeyOf(block)].present;
}

template <std::size_t Rank>
typename BlockStore<Rank>::Index BlockStore<Rank>::BlockExtents(
    const BlockIndex& block) const noexcept {
    return _state->ExtentsOf(block);
}

template <std::size_t Rank>
typename BlockStore<Rank>::Index BlockStore<Rank>::BlockOffsets(
    const BlockIndex& block) const noexcept {
    return _state->OffsetsOf(block);
}

template <std::size_t Rank>
std::vector<typename BlockStore<Rank>::BlockIndex> BlockStore<Rank>::PresentBlocks() const {
    std::vector<BlockIndex> blocks;

    for (std::uint64_t key = 0; key < _state->slots.size(); ++key)
    {
        if (_state->slots[key].present)
        {
            blocks.push_back(_state->BlockOfKey(key));
        }
    }

    return blocks;
}

template <std::size_t Rank>
qcx::Result<void> BlockStore<Rank>::Read(const BlockIndex& block, std::span<double> out) const {
    std::lock_guard guard(_state->mutex);

    if (!_state->InGrid(block))
    {
        return std::unexpected(Refuse(refusal::kBlockAbsent, _state->id.Text()));
    }

    const std::uint64_t key = _state->KeyOf(block);
    auto readable = _state->CheckReadable(key);

    if (!readable)
    {
        return readable;
    }

    if (out.size() != _state->slots[key].elements)
    {
        return std::unexpected(
            Refuse(refusal::kShapeMismatch,
                   Text(out.size()) + " != " + Text(_state->slots[key].elements)));
    }

    ++_state->account.blocksRead;
    const auto destination =
        DenseView<double, Rank>::RowMajor(out.data(), _state->ExtentsOf(block));

    if (!_state->slots[key].written)
    {
        std::fill(out.begin(), out.end(), 0.0);
        return {};
    }

    auto view = _state->Materialize(key, true);

    if (!view)
    {
        return std::unexpected(view.error());
    }

    qcx::memory::CopyView(DenseView<const double, Rank>(*view), destination);
    return {};
}

template <std::size_t Rank>
qcx::Result<void> BlockStore<Rank>::Write(const BlockIndex& block, std::span<const double> in) {
    std::lock_guard guard(_state->mutex);

    if (!_state->InGrid(block))
    {
        return std::unexpected(Refuse(refusal::kBlockAbsent, _state->id.Text()));
    }

    const std::uint64_t key = _state->KeyOf(block);
    auto writable = _state->CheckWritable(key);

    if (!writable)
    {
        return writable;
    }

    if (in.size() != _state->slots[key].elements)
    {
        return std::unexpected(Refuse(
            refusal::kShapeMismatch, Text(in.size()) + " != " + Text(_state->slots[key].elements)));
    }

    auto view = _state->Materialize(key, false);

    if (!view)
    {
        return std::unexpected(view.error());
    }

    qcx::memory::CopyView(
        DenseView<const double, Rank>::RowMajor(in.data(), _state->ExtentsOf(block)), *view);
    _state->MarkWritten(key);
    ++_state->account.blocksWritten;
    return {};
}

template <std::size_t Rank>
qcx::Result<void> BlockStore<Rank>::Accumulate(const BlockIndex& block,
                                               std::span<const double> in,
                                               double scale) {
    std::lock_guard guard(_state->mutex);

    if (!_state->InGrid(block))
    {
        return std::unexpected(Refuse(refusal::kBlockAbsent, _state->id.Text()));
    }

    const std::uint64_t key = _state->KeyOf(block);
    auto writable = _state->CheckWritable(key);

    if (!writable)
    {
        return writable;
    }

    auto& slot = _state->slots[key];

    if (in.size() != slot.elements)
    {
        return std::unexpected(
            Refuse(refusal::kShapeMismatch, Text(in.size()) + " != " + Text(slot.elements)));
    }

    if (!slot.written && _state->spec.initial == InitialContent::kRequireWrite)
    {
        return std::unexpected(Refuse(refusal::kBlockNeverWritten, _state->id.Text()));
    }

    auto view = _state->Materialize(key, slot.written);

    if (!view)
    {
        return std::unexpected(view.error());
    }

    // Row-major element order on every class, so the sums are the same bits.
    const auto source =
        DenseView<const double, Rank>::RowMajor(in.data(), _state->ExtentsOf(block));
    std::array<std::size_t, Rank> index{};

    for (std::size_t i = 0; i < in.size(); ++i)
    {
        view->At(index) += scale * source.At(index);
        std::size_t d = Rank;

        while (d > 0)
        {
            --d;
            ++index[d];

            if (index[d] != source.Extent(d))
            {
                break;
            }

            index[d] = 0;
        }
    }

    _state->MarkWritten(key);
    ++_state->account.accumulates;
    return {};
}

template <std::size_t Rank>
qcx::Result<void> BlockStore<Rank>::ReadRegion(const Index& offsets,
                                               DenseView<double, Rank> out) const {
    std::lock_guard guard(_state->mutex);
    BlockIndex first{};
    BlockIndex last{};

    for (std::size_t d = 0; d < Rank; ++d)
    {
        if (out.Extent(d) == 0 || offsets[d] + out.Extent(d) > _state->extents[d])
        {
            return std::unexpected(
                Refuse(refusal::kShapeMismatch, "region outside " + _state->id.Text()));
        }

        first[d] = _state->spec.spaces[d].BlockOf(offsets[d]);
        last[d] = _state->spec.spaces[d].BlockOf(offsets[d] + out.Extent(d) - 1);
    }

    BlockIndex block = first;

    for (;;)
    {
        const std::uint64_t key = _state->KeyOf(block);
        const Index blockOffsets = _state->OffsetsOf(block);
        const Index blockExtents = _state->ExtentsOf(block);
        Index lo{};
        Index extent{};
        Index inBlock{};
        Index inOut{};

        for (std::size_t d = 0; d < Rank; ++d)
        {
            lo[d] = std::max(offsets[d], blockOffsets[d]);
            const std::size_t hi =
                std::min(offsets[d] + out.Extent(d), blockOffsets[d] + blockExtents[d]);
            extent[d] = hi - lo[d];
            inBlock[d] = lo[d] - blockOffsets[d];
            inOut[d] = lo[d] - offsets[d];
        }

        auto destination = out.Sub(inOut, extent);
        const auto& slot = _state->slots[key];

        if (!slot.present || !slot.written)
        {
            if (slot.present && _state->spec.initial == InitialContent::kRequireWrite)
            {
                return std::unexpected(Refuse(refusal::kBlockNeverWritten, _state->id.Text()));
            }

            std::vector<double> zeros(destination.Size(), 0.0);
            qcx::memory::CopyView(DenseView<const double, Rank>::RowMajor(zeros.data(), extent),
                                  destination);
        } else
        {
            auto view = _state->Materialize(key, true);

            if (!view)
            {
                return std::unexpected(view.error());
            }

            qcx::memory::CopyView(DenseView<const double, Rank>(view->Sub(inBlock, extent)),
                                  destination);
            ++_state->account.blocksRead;
        }

        std::size_t d = Rank;

        while (d-- > 0)
        {
            if (++block[d] <= last[d])
            {
                break;
            }

            block[d] = first[d];
        }

        if (d == static_cast<std::size_t>(-1))
        {
            return {};
        }
    }
}

template <std::size_t Rank>
qcx::Result<void> BlockStore<Rank>::WriteRegion(const Index& offsets,
                                                DenseView<const double, Rank> in) {
    std::lock_guard guard(_state->mutex);

    if (_state->frozen)
    {
        return std::unexpected(Refuse(refusal::kStoreFrozen, _state->id.Text()));
    }

    BlockIndex first{};
    BlockIndex last{};

    for (std::size_t d = 0; d < Rank; ++d)
    {
        const auto& space = _state->spec.spaces[d];
        const std::size_t end = offsets[d] + in.Extent(d);

        if (in.Extent(d) == 0 || end > _state->extents[d] || !space.IsBoundary(offsets[d]) ||
            !space.IsBoundary(end))
        {
            return std::unexpected(
                Refuse(refusal::kRegionNotAligned, _state->id.Text() + " dimension " + Text(d)));
        }

        first[d] = space.BlockOf(offsets[d]);
        last[d] = space.BlockOf(end - 1);
    }

    BlockIndex block = first;

    for (;;)
    {
        const std::uint64_t key = _state->KeyOf(block);
        const Index blockOffsets = _state->OffsetsOf(block);
        Index inIn{};

        for (std::size_t d = 0; d < Rank; ++d)
        {
            inIn[d] = blockOffsets[d] - offsets[d];
        }

        const auto source = in.Sub(inIn, _state->ExtentsOf(block));

        if (!_state->slots[key].present)
        {
            std::vector<double> copy(source.Size());
            qcx::memory::CopyView(source,
                                  DenseView<double, Rank>::RowMajor(copy.data(), source.Extents()));

            if (std::any_of(copy.begin(), copy.end(), [](double v) { return v != 0.0; }))
            {
                return std::unexpected(Refuse(refusal::kNonZeroIntoAbsent, _state->id.Text()));
            }
        } else
        {
            auto writable = _state->CheckWritable(key);

            if (!writable)
            {
                return writable;
            }

            auto view = _state->Materialize(key, false);

            if (!view)
            {
                return std::unexpected(view.error());
            }

            qcx::memory::CopyView(source, *view);
            _state->MarkWritten(key);
            ++_state->account.blocksWritten;
        }

        std::size_t d = Rank;

        while (d-- > 0)
        {
            if (++block[d] <= last[d])
            {
                break;
            }

            block[d] = first[d];
        }

        if (d == static_cast<std::size_t>(-1))
        {
            return {};
        }
    }
}

template <std::size_t Rank>
qcx::Result<DenseView<const double, Rank>> BlockStore<Rank>::View(const BlockIndex& block) const {
    std::lock_guard guard(_state->mutex);

    if (_state->IsDiskClass())
    {
        return std::unexpected(Refuse(refusal::kViewNeedsHostClass, _state->id.Text()));
    }

    if (!_state->InGrid(block))
    {
        return std::unexpected(Refuse(refusal::kBlockAbsent, _state->id.Text()));
    }

    const std::uint64_t key = _state->KeyOf(block);
    auto readable = _state->CheckReadable(key);

    if (!readable)
    {
        return std::unexpected(readable.error());
    }

    auto view = _state->Materialize(key, true);

    if (!view)
    {
        return std::unexpected(view.error());
    }

    return DenseView<const double, Rank>(*view);
}

template <std::size_t Rank>
qcx::Result<BlockPin<Rank>> BlockStore<Rank>::Acquire(const BlockIndex& block, Access access) {
    std::lock_guard guard(_state->mutex);

    if (!_state->InGrid(block))
    {
        return std::unexpected(Refuse(refusal::kBlockAbsent, _state->id.Text()));
    }

    const std::uint64_t key = _state->KeyOf(block);
    auto& slot = _state->slots[key];

    if (access == Access::kWrite)
    {
        auto writable = _state->CheckWritable(key);

        if (!writable)
        {
            return std::unexpected(writable.error());
        }
    } else
    {
        auto readable = _state->CheckReadable(key);

        if (!readable)
        {
            return std::unexpected(readable.error());
        }

        if (slot.writePinned)
        {
            return std::unexpected(Refuse(refusal::kPinConflict, _state->id.Text()));
        }
    }

    auto view = _state->Materialize(key, slot.written);

    if (!view)
    {
        return std::unexpected(view.error());
    }

    if (access == Access::kWrite)
    {
        slot.writePinned = true;
        _state->MarkWritten(key);
    } else
    {
        ++slot.readPins;
    }

    return BlockPin<Rank>{_state.get(), &State::ReleasePin, key, access, *view};
}

template <std::size_t Rank> qcx::Result<bool> BlockStore<Rank>::Evict(const BlockIndex& block) {
    std::lock_guard guard(_state->mutex);

    if (!_state->IsDiskClass() || !_state->InGrid(block))
    {
        return false;
    }

    const std::uint64_t key = _state->KeyOf(block);
    const auto& slot = _state->slots[key];

    if (slot.data.Size() == 0)
    {
        return false;
    }

    if (slot.readPins != 0 || slot.writePinned)
    {
        return std::unexpected(Refuse(refusal::kPinConflict, _state->id.Text()));
    }

    auto dropped = _state->Drop(key);

    if (!dropped)
    {
        return std::unexpected(dropped.error());
    }

    return true;
}

template <std::size_t Rank> qcx::Result<void> BlockStore<Rank>::Flush() {
    std::lock_guard guard(_state->mutex);

    if (!_state->IsDiskClass())
    {
        return {};
    }

    for (std::uint64_t key = 0; key < _state->slots.size(); ++key)
    {
        if (_state->slots[key].dirty && _state->slots[key].data.Size() != 0)
        {
            auto back = _state->WriteBack(key);

            if (!back)
            {
                return back;
            }
        }
    }

    return {};
}

template <std::size_t Rank> void BlockStore<Rank>::Freeze() noexcept {
    std::lock_guard guard(_state->mutex);
    _state->frozen = true;
}

template <std::size_t Rank> bool BlockStore<Rank>::IsFrozen() const noexcept {
    std::lock_guard guard(_state->mutex);
    return _state->frozen;
}

template <std::size_t Rank>
qcx::Result<void> BlockStore<Rank>::ForEachBlock(
    const std::function<qcx::Result<void>(const BlockIndex&, DenseView<const double, Rank>)>& visit)
    const {
    std::lock_guard guard(_state->mutex);
    std::vector<double> zeros;

    for (std::uint64_t key = 0; key < _state->slots.size(); ++key)
    {
        auto& slot = _state->slots[key];

        if (!slot.present)
        {
            continue;
        }

        const BlockIndex block = _state->BlockOfKey(key);
        auto readable = _state->CheckReadable(key);

        if (!readable)
        {
            return readable;
        }

        if (!slot.written)
        {
            zeros.assign(slot.elements, 0.0);
            auto visited = visit(
                block,
                DenseView<const double, Rank>::RowMajor(zeros.data(), _state->ExtentsOf(block)));

            if (!visited)
            {
                return visited;
            }

            continue;
        }

        auto view = _state->Materialize(key, true);

        if (!view)
        {
            return std::unexpected(view.error());
        }

        ++slot.readPins;
        auto visited = visit(block, DenseView<const double, Rank>(*view));
        --slot.readPins;

        if (!visited)
        {
            return visited;
        }
    }

    return {};
}

template <std::size_t Rank> StoreAccount BlockStore<Rank>::Account() const {
    std::lock_guard guard(_state->mutex);
    return _state->account;
}

template class BlockStore<2>;
template class BlockStore<3>;
template class BlockStore<4>;
template class BlockPin<2>;
template class BlockPin<3>;
template class BlockPin<4>;

} // namespace qcx::tensorstore
