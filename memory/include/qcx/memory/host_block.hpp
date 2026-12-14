#pragma once

/// \file
/// One host allocation with one copy, charged to the allocation instrument.
///
/// WHY THIS IS NOT DeviceBuffer<T, CpuTag>. A CPU DeviceBuffer holds two
/// copies of its elements: the "device" side is ::operator new(count) through
/// `AllocatorTraits<CpuTag>`, and the host side is a std::vector<T>(count). Both
/// are untagged, so a CPU Tensor costs twice its bytes and the instrument sees
/// none of them. A tensorstore block is host memory only, it is the largest
/// thing a correlation run allocates, and its bytes are the ones a memory
/// record must show, so it gets the single-copy allocation here, under the
/// kTensorBlock tag. It stays in memory because allocation stays in memory.

#include "qcx/error.hpp"
#include "qcx/memory/allocation_instrument.hpp"

#include <cstddef>
#include <cstring>
#include <limits>
#include <span>
#include <type_traits>
#include <utility>

namespace qcx::memory {

/// The alignment of every HostBlock: one cache line, so a block's first
/// element never shares a line with a neighbour's tail and AVX2 loads of a
/// block row start aligned.
/// \ingroup qcx-memory
inline constexpr std::size_t kHostBlockAlignment = 64;

/// An owning, single-copy, 64-byte-aligned host array charged to
/// AllocationTag::kTensorBlock.
///
/// Move-only. The elements are zero-initialized at Create, so a block that
/// is read before it is written reads zeros rather than heap garbage.
/// \ingroup qcx-memory
/// \tparam T Element type (trivially copyable).
template <typename T> class HostBlock {
    static_assert(std::is_trivially_copyable_v<T>, "HostBlock holds trivially copyable elements");

public:
    /// Allocates \p count zeroed elements.
    /// \param count The element count; must be non-zero.
    /// \returns The block, or an Error (kInvalidArgument for a zero count or
    /// a byte count that overflows size_t, kOutOfMemory when the allocator
    /// refuses).
    static qcx::Result<HostBlock> Create(std::size_t count) {
        if (count == 0 || count > std::numeric_limits<std::size_t>::max() / sizeof(T))
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "HostBlock needs a non-zero, representable size"});
        }

        const std::size_t bytes = count * sizeof(T);
        void* raw = AlignedAllocateTagged(AllocationTag::kTensorBlock, bytes, kHostBlockAlignment);

        if (raw == nullptr)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kOutOfMemory, "HostBlock allocation failed"});
        }

        std::memset(raw, 0, bytes);
        return HostBlock{static_cast<T*>(raw), count};
    }

    /// An empty block (owns nothing).
    HostBlock() noexcept = default;

    /// Releases the allocation.
    ~HostBlock() {
        Reset();
    }

    HostBlock(const HostBlock&) = delete;
    /// Copying is deleted: one owner per allocation.
    HostBlock& operator=(const HostBlock&) = delete;

    /// Move construction.
    /// \param other Source; left empty.
    HostBlock(HostBlock&& other) noexcept :
        _data(std::exchange(other._data, nullptr)), _count(std::exchange(other._count, 0)) {}

    /// Move assignment: releases this block, then takes the source's.
    /// \param other Source; left empty.
    /// \returns This block.
    HostBlock& operator=(HostBlock&& other) noexcept {
        if (this != &other)
        {
            Reset();
            _data = std::exchange(other._data, nullptr);
            _count = std::exchange(other._count, 0);
        }

        return *this;
    }

    /// The elements.
    /// \returns A span over the elements (empty when the block owns nothing).
    std::span<T> Elements() noexcept {
        return {_data, _count};
    }

    /// The elements, read-only.
    /// \returns A span over the elements.
    std::span<const T> Elements() const noexcept {
        return {_data, _count};
    }

    /// The element count.
    /// \returns The count.
    std::size_t Size() const noexcept {
        return _count;
    }

    /// The bytes this block owns.
    /// \returns Size() * sizeof(T).
    std::size_t Bytes() const noexcept {
        return _count * sizeof(T);
    }

    /// Releases the allocation now; the block is empty afterwards.
    void Reset() noexcept {
        if (_data != nullptr)
        {
            AlignedDeallocateTagged(
                AllocationTag::kTensorBlock, _data, _count * sizeof(T), kHostBlockAlignment);
            _data = nullptr;
            _count = 0;
        }
    }

private:
    HostBlock(T* data, std::size_t count) noexcept : _data(data), _count(count) {}

    T* _data = nullptr;
    std::size_t _count = 0;
};

} // namespace qcx::memory
