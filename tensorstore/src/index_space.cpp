#include "qcx/tensorstore/index_space.hpp"

#include "qcx/tensorstore/refusals.hpp"

#include <algorithm>
#include <string>
#include <utility>

namespace qcx::tensorstore {

qcx::Result<IndexSpace> IndexSpace::Create(std::string name,
                                           std::span<const IndexSegment> segments,
                                           std::size_t blockSize) {
    if (segments.empty() || blockSize == 0)
    {
        return std::unexpected(
            Refuse(refusal::kInvalidIndexSpace, name + ": no segment or zero block size"));
    }

    IndexSpace space;
    space._name = std::move(name);
    std::size_t expected = 0;

    for (const IndexSegment& segment : segments)
    {
        if (segment.begin != expected || segment.end <= segment.begin || segment.irrep > 7 ||
            segment.spin > 1)
        {
            return std::unexpected(
                Refuse(refusal::kInvalidIndexSpace,
                       space._name + ": segments must tile [0, extent) in order"));
        }

        for (std::size_t begin = segment.begin; begin < segment.end; begin += blockSize)
        {
            space._blockBegin.push_back(begin);
            space._blockIrrep.push_back(segment.irrep);
            space._blockSpin.push_back(segment.spin);
        }

        expected = segment.end;
    }

    space._blockBegin.push_back(expected);
    return space;
}

// (extent, blockSize) are both sizes and are not interchangeable: extent is
// the index range, blockSize the largest block. BEGIN/END because the
// diagnostic lands on a later parameter line of the multi-line definition.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
qcx::Result<IndexSpace> IndexSpace::Uniform(std::string name,
                                            std::size_t extent,
                                            std::size_t blockSize) {
    const IndexSegment segment{0, extent, 0, 0};
    return Create(std::move(name), std::span<const IndexSegment>{&segment, 1}, blockSize);
}

// NOLINTEND(bugprone-easily-swappable-parameters)

qcx::Result<IndexSpace> IndexSpace::FromBoundaries(std::string name,
                                                   std::span<const std::size_t> boundaries) {
    if (boundaries.size() < 2 || boundaries.front() != 0 ||
        std::adjacent_find(boundaries.begin(), boundaries.end(), [](std::size_t a, std::size_t b) {
            return b <= a;
        }) != boundaries.end())
    {
        return std::unexpected(Refuse(refusal::kInvalidIndexSpace,
                                      name + ": boundaries must increase strictly from 0"));
    }

    IndexSpace space;
    space._name = std::move(name);
    space._blockBegin.assign(boundaries.begin(), boundaries.end());
    space._blockIrrep.assign(boundaries.size() - 1, 0);
    space._blockSpin.assign(boundaries.size() - 1, 0);
    return space;
}

const std::string& IndexSpace::Name() const noexcept {
    return _name;
}

std::size_t IndexSpace::Extent() const noexcept {
    return _blockBegin.empty() ? 0 : _blockBegin.back();
}

std::size_t IndexSpace::BlockCount() const noexcept {
    return _blockBegin.empty() ? 0 : _blockBegin.size() - 1;
}

std::size_t IndexSpace::BlockBegin(std::size_t block) const noexcept {
    return _blockBegin[block];
}

std::size_t IndexSpace::BlockExtent(std::size_t block) const noexcept {
    return _blockBegin[block + 1] - _blockBegin[block];
}

std::size_t IndexSpace::MaxBlockExtent() const noexcept {
    std::size_t largest = 0;

    for (std::size_t block = 0; block < BlockCount(); ++block)
    {
        largest = std::max(largest, BlockExtent(block));
    }

    return largest;
}

std::size_t IndexSpace::BlockOf(std::size_t index) const noexcept {
    const auto it = std::upper_bound(_blockBegin.begin(), _blockBegin.end(), index);
    return static_cast<std::size_t>(it - _blockBegin.begin()) - 1;
}

std::uint8_t IndexSpace::BlockIrrep(std::size_t block) const noexcept {
    return _blockIrrep[block];
}

std::uint8_t IndexSpace::BlockSpin(std::size_t block) const noexcept {
    return _blockSpin[block];
}

bool IndexSpace::IsBoundary(std::size_t index) const noexcept {
    return std::binary_search(_blockBegin.begin(), _blockBegin.end(), index);
}

} // namespace qcx::tensorstore
