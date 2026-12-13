#pragma once

#include "qcx/error.hpp"

#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace qcx::tensorstore {

/// One labelled segment of an index range: a run of orbitals of one irrep and
/// one spin. Segments tile [0, extent) in order; a block never crosses one.
/// \ingroup qcx-tensorstore
struct IndexSegment {
    std::size_t begin = 0; ///< First index (inclusive).
    std::size_t end = 0; ///< One past the last index.
    std::uint8_t irrep = 0; ///< Abelian irrep label (0..7); 0 when symmetry is off.
    std::uint8_t spin = 0; ///< 0 alpha or spatial, 1 beta.
};

/// A named index space ("occ", "virt", "aux") cut into blocks.
///
/// Invariants: the blocks tile [0, Extent()) in order with no gap and no
/// overlap; every block has a non-zero extent; a block lies inside one segment.
/// \ingroup qcx-tensorstore
class IndexSpace {
public:
    /// An empty space (no blocks). A store refuses a spec that holds one; it
    /// exists so StoreSpec can be built field by field.
    IndexSpace() = default;

    /// Cuts each segment into blocks of at most \p blockSize (the last block
    /// of a segment is ragged).
    /// \param name For records and refusals.
    /// \param segments The ordered tiling of [0, extent).
    /// \param blockSize Upper bound on a block's extent; non-zero.
    /// \returns The space, or tensorstore.invalid-index-space.
    static qcx::Result<IndexSpace> Create(std::string name,
                                          std::span<const IndexSegment> segments,
                                          std::size_t blockSize);

    /// One segment [0, extent), uniform blocks of at most \p blockSize.
    /// \param name For records and refusals.
    /// \param extent The index count; non-zero.
    /// \param blockSize Upper bound on a block's extent; non-zero.
    /// \returns The space, or tensorstore.invalid-index-space.
    static qcx::Result<IndexSpace> Uniform(std::string name,
                                           std::size_t extent,
                                           std::size_t blockSize);

    /// Blocks given by their boundaries, so that a producer's natural chunks
    /// (BuildRiTensorChunk's auxiliary shell ranges) are exactly the blocks.
    /// \param name For records and refusals.
    /// \param boundaries Strictly increasing, starting at 0; the last entry is
    /// the extent; at least two entries.
    /// \returns The space, or tensorstore.invalid-index-space.
    static qcx::Result<IndexSpace> FromBoundaries(std::string name,
                                                  std::span<const std::size_t> boundaries);

    /// The name.
    /// \returns The name given at creation.
    const std::string& Name() const noexcept;

    /// The index count.
    /// \returns One past the last index.
    std::size_t Extent() const noexcept;

    /// The block count.
    /// \returns The number of blocks.
    std::size_t BlockCount() const noexcept;

    /// The first index of a block.
    /// \param block The block.
    /// \returns Its first index.
    /// \pre block < BlockCount().
    std::size_t BlockBegin(std::size_t block) const noexcept;

    /// The extent of a block.
    /// \param block The block.
    /// \returns Its index count.
    /// \pre block < BlockCount().
    std::size_t BlockExtent(std::size_t block) const noexcept;

    /// The largest block extent.
    /// \returns The maximum over blocks.
    std::size_t MaxBlockExtent() const noexcept;

    /// The block that holds an index.
    /// \param index The index.
    /// \returns The block.
    /// \pre index < Extent().
    std::size_t BlockOf(std::size_t index) const noexcept;

    /// The irrep of a block.
    /// \param block The block.
    /// \returns Its segment's irrep.
    /// \pre block < BlockCount().
    std::uint8_t BlockIrrep(std::size_t block) const noexcept;

    /// The spin of a block.
    /// \param block The block.
    /// \returns Its segment's spin.
    /// \pre block < BlockCount().
    std::uint8_t BlockSpin(std::size_t block) const noexcept;

    /// True when \p index is a block boundary (0, a block start, or Extent()).
    /// \param index The index.
    /// \returns Whether a block starts or the space ends there.
    bool IsBoundary(std::size_t index) const noexcept;

private:
    std::string _name;
    std::vector<std::size_t> _blockBegin; ///< BlockCount() + 1 entries; the last is Extent().
    std::vector<std::uint8_t> _blockIrrep;
    std::vector<std::uint8_t> _blockSpin;
};

} // namespace qcx::tensorstore
