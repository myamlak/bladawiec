#pragma once

// Retained sn-K catalogue grid state: the original excgrid blocks and the
// block-local derivative provider, kept alive for a moving-grid gradient
// without flattening the provider output into dense per-coordinate arrays.

#include <cstddef>
#include <excgrid/grid.hpp>
#include <excgrid/grid_derivatives.hpp>
#include <memory>
#include <span>
#include <utility>

namespace qcx::integrals {

class SnkGridContext {
public:
    SnkGridContext(excgrid::BlockGrid blocks,
                   std::unique_ptr<excgrid::GridDerivativeProvider> provider,
                   std::size_t nuclearCoordinateCount,
                   std::size_t pointCount) :
        blockGrid(std::move(blocks)), derivativeProvider(std::move(provider)),
        coordinateCount(nuclearCoordinateCount), gridPointCount(pointCount) {}

    std::span<const excgrid::Block> Blocks() const noexcept {
        return blockGrid.Blocks();
    }

    excgrid::GridDerivativeProvider* Provider() const noexcept {
        return derivativeProvider.get();
    }

    std::size_t NuclearCoordinateCount() const noexcept {
        return coordinateCount;
    }

    std::size_t PointCount() const noexcept {
        return gridPointCount;
    }

private:
    excgrid::BlockGrid blockGrid;
    std::unique_ptr<excgrid::GridDerivativeProvider> derivativeProvider;
    std::size_t coordinateCount = 0;
    std::size_t gridPointCount = 0;
};

} // namespace qcx::integrals
