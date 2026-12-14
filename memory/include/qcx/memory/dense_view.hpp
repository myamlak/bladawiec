#pragma once

/// \file
/// The non-owning strided view every engine entry point takes (the S10 seam).
///
/// It has std::mdspan's vocabulary - extents, strides, a layout_right default,
/// operator() over Rank indices - and it is not std::mdspan, because every
/// Linux leg builds against the image's libstdc++ 13, which has no `<mdspan>`
/// (libstdc++ ships it from GCC 15). Where the configure probe found the header
/// (QcxHasStdMdspan, set PUBLIC on qcx-memory), ToMdspan() hands out the
/// std::mdspan with the same mapping, so code written against the view today
/// moves to the standard type mechanically once every leg has it.
///
/// A view carries no residency and no ownership: it is a pointer, Rank extents
/// and Rank strides, all in elements. That is what makes it the device boundary
/// (an engine is handed the view of the copy the caller means), and it is why a
/// tensorstore block hands out a view rather than its container.

#include <array>
#include <concepts>
#include <cstddef>
#include <span>
#include <type_traits>

#if defined(QcxHasStdMdspan)
#include <mdspan>
#endif

namespace qcx::memory {

/// A non-owning, strided, Rank-dimensional view of dense elements.
///
/// Invariants: every index tuple inside the extents maps to
/// Data() + sum(index[d] * Stride(d)); a default-constructed view is empty
/// (null data, zero extents). Copying a view never copies elements.
/// \ingroup qcx-memory
/// \tparam T Element type (const-qualified for a read-only view).
/// \tparam Rank Number of dimensions (at least 1).
template <typename T, std::size_t Rank> class DenseView {
    static_assert(Rank >= 1, "a DenseView has at least one dimension");

public:
    using ExtentsType = std::array<std::size_t, Rank>; ///< Per-dimension extents or strides.
    using ElementType = T; ///< The viewed element type.

    /// An empty view.
    constexpr DenseView() noexcept = default;

    /// A row-major (layout_right) view over contiguous elements.
    /// \param data The first element.
    /// \param extents The extents.
    /// \returns The view.
    /// \pre data addresses at least the product of extents elements.
    static constexpr DenseView RowMajor(T* data, const ExtentsType& extents) noexcept {
        ExtentsType strides{};
        std::size_t stride = 1;

        for (std::size_t d = Rank; d-- > 0;)
        {
            strides[d] = stride;
            stride *= extents[d];
        }

        return DenseView{data, extents, strides};
    }

    /// A view with explicit strides (a sub-block of a larger array).
    /// \param data The first element.
    /// \param extents The extents.
    /// \param strides The element stride of each dimension.
    /// \returns The view.
    /// \pre every index tuple inside the extents addresses a valid element.
    static constexpr DenseView Strided(T* data,
                                       const ExtentsType& extents,
                                       const ExtentsType& strides) noexcept {
        return DenseView{data, extents, strides};
    }

    /// Element access.
    /// \param indices Rank indices.
    /// \returns The element.
    /// \pre each index is below its extent.
    template <typename... Indices>
        requires(sizeof...(Indices) == Rank && (std::convertible_to<Indices, std::size_t> && ...))
    constexpr T& operator()(Indices... indices) const noexcept {
        const ExtentsType index{static_cast<std::size_t>(indices)...};
        return At(index);
    }

    /// Element access by an index array.
    /// \param index Rank indices.
    /// \returns The element.
    /// \pre each index is below its extent.
    constexpr T& At(const ExtentsType& index) const noexcept {
        std::size_t offset = 0;

        for (std::size_t d = 0; d < Rank; ++d)
        {
            offset += index[d] * _strides[d];
        }

        return *(_data + offset);
    }

    /// A sub-view: the box [offsets, offsets + extents) of this view.
    /// \param offsets The box's first index per dimension.
    /// \param extents The box's extents.
    /// \returns The sub-view (same strides).
    /// \pre offsets[d] + extents[d] <= Extent(d) for every d.
    constexpr DenseView Sub(const ExtentsType& offsets, const ExtentsType& extents) const noexcept {
        return DenseView{&At(offsets), extents, _strides};
    }

    /// The extent of one dimension.
    /// \param dim The dimension.
    /// \returns Its extent.
    constexpr std::size_t Extent(std::size_t dim) const noexcept {
        return _extents.data()[dim];
    }

    /// The element stride of one dimension.
    /// \param dim The dimension.
    /// \returns Its stride.
    constexpr std::size_t Stride(std::size_t dim) const noexcept {
        return _strides.data()[dim];
    }

    /// All extents.
    /// \returns The extents.
    constexpr const ExtentsType& Extents() const noexcept {
        return _extents;
    }

    /// All strides.
    /// \returns The strides.
    constexpr const ExtentsType& Strides() const noexcept {
        return _strides;
    }

    /// The number of elements the view addresses.
    /// \returns The product of the extents.
    constexpr std::size_t Size() const noexcept {
        std::size_t size = 1;

        for (std::size_t extent : _extents)
        {
            size *= extent;
        }

        return size;
    }

    /// True when the view addresses no element.
    /// \returns Size() == 0.
    constexpr bool Empty() const noexcept {
        return Size() == 0;
    }

    /// True for the layout_right mapping (the elements are one contiguous run).
    /// \returns Whether the strides are the row-major strides of the extents.
    constexpr bool IsContiguous() const noexcept {
        std::size_t stride = 1;

        for (std::size_t d = Rank; d-- > 0;)
        {
            if (_extents[d] > 1 && _strides[d] != stride)
            {
                return false;
            }

            stride *= _extents[d];
        }

        return true;
    }

    /// The elements as one span.
    /// \returns The contiguous run.
    /// \pre IsContiguous().
    constexpr std::span<T> Contiguous() const noexcept {
        return std::span<T>{_data, Size()};
    }

    /// The first element.
    /// \returns The data pointer (null for an empty view).
    constexpr T* Data() const noexcept {
        return _data;
    }

    /// The read-only view of the same elements.
    /// \returns The const view.
    constexpr operator DenseView<const T, Rank>() const noexcept
        requires(!std::is_const_v<T>)
    {
        return DenseView<const T, Rank>::Strided(_data, _extents, _strides);
    }

#if defined(QcxHasStdMdspan)
    /// The std::mdspan with the same mapping (layout_stride, dynamic extents).
    /// Present only where the configure probe found `<mdspan>`.
    /// \returns The mdspan.
    std::mdspan<T, std::dextents<std::size_t, Rank>, std::layout_stride> ToMdspan() const noexcept {
        using Extents = std::dextents<std::size_t, Rank>;
        const std::layout_stride::mapping<Extents> mapping{Extents{_extents}, _strides};
        return {_data, mapping};
    }
#endif

private:
    constexpr DenseView(T* data, const ExtentsType& extents, const ExtentsType& strides) noexcept :
        _data(data), _extents(extents), _strides(strides) {}

    T* _data = nullptr;
    ExtentsType _extents{};
    ExtentsType _strides{};
};

/// Copies every element of \p source into \p destination, in row-major index
/// order, whatever the two views' strides. The gather/scatter primitive the
/// tensorstore uses between a block and a strided region.
/// \ingroup qcx-memory
/// \tparam T Element type.
/// \tparam Rank Number of dimensions.
/// \param source The view read.
/// \param destination The view written.
/// \pre source.Extents() == destination.Extents(); the views do not overlap.
template <typename T, std::size_t Rank>
constexpr void CopyView(DenseView<const T, Rank> source, DenseView<T, Rank> destination) noexcept {
    if (source.Empty())
    {
        return;
    }

    if (source.IsContiguous() && destination.IsContiguous())
    {
        const auto in = source.Contiguous();
        auto out = destination.Contiguous();

        for (std::size_t i = 0; i < in.size(); ++i)
        {
            out[i] = in[i];
        }

        return;
    }

    std::array<std::size_t, Rank> index{};

    for (;;)
    {
        destination.At(index) = source.At(index);
        std::size_t d = Rank;

        while (d-- > 0)
        {
            if (++index[d] < source.Extent(d))
            {
                break;
            }

            index[d] = 0;
        }

        if (d == static_cast<std::size_t>(-1))
        {
            return;
        }
    }
}

} // namespace qcx::memory
