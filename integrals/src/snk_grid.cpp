// sn-K grid catalogue: the three logical levels built through excgrid's
// per-atom level set, flattened to the point order the exchange kernel walks.
// Level 1 is the coarse unpruned diagnostic level; level 2 is the default
// pruned SG-1-style level; level 3 is the fine pruned level. Each row group
// (Z <= 2, 3..10, > 10) gets its own definition and shell-wise schedule.
#include "qcx/grid/geometry_translation.hpp"
#include "qcx/integrals/snk_exchange.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <excgrid/grid.hpp>
#include <excgrid/grid_derivatives.hpp>
#include <excgrid/grid_level.hpp>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace qcx::integrals {
namespace {

using GridLevels = std::array<excgrid::GridLevelDefinition, 3>;

const std::array<excgrid::AngularRegion, 21> kDefaultSchedule = {{
    // H.
    {0.25, 14, excgrid::kPruningRowHydrogenHelium},
    {0.5, 26, excgrid::kPruningRowHydrogenHelium},
    {1.0, 50, excgrid::kPruningRowHydrogenHelium},
    {4.5, 230, excgrid::kPruningRowHydrogenHelium},
    {8.0, 170, excgrid::kPruningRowHydrogenHelium},
    {16.0, 86, excgrid::kPruningRowHydrogenHelium},
    {std::numeric_limits<double>::infinity(), 26, excgrid::kPruningRowHydrogenHelium},
    // L.
    {0.1667, 14, excgrid::kPruningRowLithiumNeon},
    {0.5, 26, excgrid::kPruningRowLithiumNeon},
    {0.9, 50, excgrid::kPruningRowLithiumNeon},
    {3.5, 230, excgrid::kPruningRowLithiumNeon},
    {8.0, 170, excgrid::kPruningRowLithiumNeon},
    {16.0, 86, excgrid::kPruningRowLithiumNeon},
    {std::numeric_limits<double>::infinity(), 26, excgrid::kPruningRowLithiumNeon},
    // V.
    {0.1, 14, excgrid::kPruningRowHeavier},
    {0.4, 26, excgrid::kPruningRowHeavier},
    {0.8, 50, excgrid::kPruningRowHeavier},
    {2.5, 230, excgrid::kPruningRowHeavier},
    {5.0, 170, excgrid::kPruningRowHeavier},
    {10.0, 86, excgrid::kPruningRowHeavier},
    {std::numeric_limits<double>::infinity(), 26, excgrid::kPruningRowHeavier},
}};

const std::array<excgrid::AngularRegion, 21> kFineSchedule = {{
    // H.
    {0.25, 14, excgrid::kPruningRowHydrogenHelium},
    {0.5, 50, excgrid::kPruningRowHydrogenHelium},
    {1.0, 110, excgrid::kPruningRowHydrogenHelium},
    {4.5, 302, excgrid::kPruningRowHydrogenHelium},
    {8.0, 194, excgrid::kPruningRowHydrogenHelium},
    {16.0, 110, excgrid::kPruningRowHydrogenHelium},
    {std::numeric_limits<double>::infinity(), 26, excgrid::kPruningRowHydrogenHelium},
    // L.
    {0.1667, 14, excgrid::kPruningRowLithiumNeon},
    {0.5, 50, excgrid::kPruningRowLithiumNeon},
    {0.9, 110, excgrid::kPruningRowLithiumNeon},
    {3.5, 302, excgrid::kPruningRowLithiumNeon},
    {8.0, 194, excgrid::kPruningRowLithiumNeon},
    {16.0, 110, excgrid::kPruningRowLithiumNeon},
    {std::numeric_limits<double>::infinity(), 26, excgrid::kPruningRowLithiumNeon},
    // V.
    {0.1, 14, excgrid::kPruningRowHeavier},
    {0.4, 50, excgrid::kPruningRowHeavier},
    {0.8, 110, excgrid::kPruningRowHeavier},
    {2.5, 302, excgrid::kPruningRowHeavier},
    {5.0, 194, excgrid::kPruningRowHeavier},
    {10.0, 110, excgrid::kPruningRowHeavier},
    {std::numeric_limits<double>::infinity(), 26, excgrid::kPruningRowHeavier},
}};

const GridLevels kLevel1Definitions = {{
    {101, 20, 74, "snk-coarse-h-he", {}},
    {102, 20, 74, "snk-coarse-li-ne", {}},
    {103, 20, 74, "snk-coarse-heavy", {}},
}};

const GridLevels kLevel2Definitions = {{
    {201, 60, 230, "snk-default-h-he", std::span<const excgrid::AngularRegion>(kDefaultSchedule)},
    {202, 60, 230, "snk-default-li-ne", std::span<const excgrid::AngularRegion>(kDefaultSchedule)},
    {203, 60, 230, "snk-default-heavy", std::span<const excgrid::AngularRegion>(kDefaultSchedule)},
}};

const GridLevels kLevel3Definitions = {{
    {301, 75, 302, "snk-fine-h-he", std::span<const excgrid::AngularRegion>(kFineSchedule)},
    {302, 75, 302, "snk-fine-li-ne", std::span<const excgrid::AngularRegion>(kFineSchedule)},
    {303, 75, 302, "snk-fine-heavy", std::span<const excgrid::AngularRegion>(kFineSchedule)},
}};

std::span<const excgrid::GridLevelDefinition> DefinitionsFor(std::uint16_t level) {
    switch (level)
    {
    case 1:
        return kLevel1Definitions;
    case 2:
        return kLevel2Definitions;
    case 3:
        return kLevel3Definitions;
    default:
        return {};
    }
}

std::size_t RowIndex(int atomicNumber) {
    if (atomicNumber <= 2)
    {
        return 0;
    }

    if (atomicNumber <= 10)
    {
        return 1;
    }

    return 2;
}

excgrid::GridLevelId InternalLevelId(std::uint16_t logicalLevel, std::size_t row) {
    return static_cast<excgrid::GridLevelId>(100 * logicalLevel + row + 1);
}

excgrid::DerivativePart BothParts() noexcept {
    return static_cast<excgrid::DerivativePart>(
        static_cast<std::uint8_t>(excgrid::DerivativePart::kCoordinates) |
        static_cast<std::uint8_t>(excgrid::DerivativePart::kWeights));
}

} // namespace

qcx::Result<SnkGridBuild> BuildSnkGrid(const qcx::molecule::Molecule& molecule,
                                       const SnkGridBuildOptions& options) {
    if (options.level < 1 || options.level > 3)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "BuildSnkGrid: the sn-K catalogue level must be 1 (coarse), 2 (default) or 3 (fine)"});
    }

    auto geometry = qcx::grid::ToExcgridGeometry(molecule);

    if (!geometry)
    {
        return std::unexpected(geometry.error());
    }

    const std::span<const excgrid::GridLevelDefinition> definitions = DefinitionsFor(options.level);
    const std::size_t atomCount = molecule.AtomCount();
    std::vector<excgrid::AtomGridLevel> assignments;
    assignments.reserve(atomCount);

    for (std::size_t atom = 0; atom < atomCount; ++atom)
    {
        const std::size_t row = RowIndex(molecule.Atoms()[atom].atomicNumber);
        assignments.push_back(excgrid::AtomGridLevel{atom, InternalLevelId(options.level, row)});
    }

    excgrid::GridParams params;
    params.radialPoints = definitions[0].radialPoints;
    params.angularPoints = definitions[0].angularPoints;
    params.alpha = options.alpha;
    params.radialExponent = options.radialExponent;
    params.trimWeight = options.trimWeight;
    params.blockTarget = options.blockTarget;

    const excgrid::GridLevelSet levelSet{definitions, assignments};
    auto built = excgrid::BlockGrid::Create(*geometry, params, levelSet);

    if (!built)
    {
        return std::unexpected(
            qcx::grid::TranslateExcgridError(built.error(), "BuildSnkGrid: block grid"));
    }

    const std::size_t totalPoints = built->TotalPointCount();
    const std::size_t nuclearCoordinateCount = 3 * atomCount;

    SnkGridBuild out;
    out.level = options.level;
    out.grid.points.reserve(totalPoints);
    out.grid.weights.reserve(totalPoints);
    out.grid.pointAtoms.reserve(totalPoints);

    std::unique_ptr<excgrid::GridDerivativeProvider> provider;
    excgrid::DerivativeRequest request;
    request.parts = BothParts();
    request.order = excgrid::DerivativeOrder::kFirst;
    request.nuclearCoordinateCount = nuclearCoordinateCount;

    std::vector<double> positionFirst;
    std::vector<double> weightFirst;

    if (options.includeMotion)
    {
        out.motion.nuclearCoordinateCount = nuclearCoordinateCount;
        out.motion.pointDerivative.assign(totalPoints * 3 * nuclearCoordinateCount, 0.0);
        out.motion.weightDerivative.assign(totalPoints * nuclearCoordinateCount, 0.0);

        if (totalPoints > 0)
        {
            auto created = excgrid::CreateGridDerivativeProvider(
                *geometry, params, levelSet, excgrid::DerivativeOrder::kFirst);

            if (!created)
            {
                return std::unexpected(qcx::grid::TranslateExcgridError(
                    created.error(), "BuildSnkGrid: grid derivative provider"));
            }

            provider = std::move(*created);
        }
    }

    std::size_t pointOffset = 0;

    for (const excgrid::Block& block : built->Blocks())
    {
        if (block.points.size() != block.pointCount || block.weights.size() != block.pointCount ||
            block.atomIndex.size() != block.pointCount)
        {
            return std::unexpected(qcx::Error{
                qcx::ErrorCode::kInternalError,
                "BuildSnkGrid: a block's points, weights and owning atoms do not match its "
                "point count"});
        }

        for (std::size_t point = 0; point < block.pointCount; ++point)
        {
            out.grid.points.push_back(block.points[point]);
            out.grid.weights.push_back(block.weights[point]);
            out.grid.pointAtoms.push_back(block.atomIndex[point]);
        }

        if (provider)
        {
            const excgrid::BlockDerivativeSizes sizes = excgrid::SizeOf(request, block.pointCount);

            if (sizes.positionFirst != block.pointCount * 3 * nuclearCoordinateCount ||
                sizes.weightFirst != block.pointCount * nuclearCoordinateCount)
            {
                return std::unexpected(qcx::Error{
                    qcx::ErrorCode::kInternalError,
                    "BuildSnkGrid: the grid derivative provider returned an unexpected buffer "
                    "size"});
            }

            positionFirst.resize(sizes.positionFirst);
            weightFirst.resize(sizes.weightFirst);

            excgrid::BlockDerivatives derivatives;
            derivatives.positionFirst =
                std::span<double>(positionFirst.data(), sizes.positionFirst);
            derivatives.weightFirst = std::span<double>(weightFirst.data(), sizes.weightFirst);
            derivatives.atomIndex = block.atomIndex;

            const excgrid::DerivativeStatus status =
                provider->Evaluate(block, request, derivatives);

            if (status != excgrid::DerivativeStatus::kOk)
            {
                return std::unexpected(qcx::Error{
                    qcx::ErrorCode::kInvalidArgument,
                    "BuildSnkGrid: the grid derivative provider refused a block (status " +
                        std::to_string(static_cast<int>(status)) + ")"});
            }

            const std::size_t positionBase = pointOffset * 3 * nuclearCoordinateCount;
            const std::size_t weightBase = pointOffset * nuclearCoordinateCount;

            for (std::size_t index = 0; index < sizes.positionFirst; ++index)
            {
                out.motion.pointDerivative[positionBase + index] = positionFirst[index];
            }

            for (std::size_t index = 0; index < sizes.weightFirst; ++index)
            {
                out.motion.weightDerivative[weightBase + index] = weightFirst[index];
            }
        }

        pointOffset += block.pointCount;
    }

    for (const excgrid::AtomGridRecord& atom : built->BuildRecord().atoms)
    {
        out.atoms.push_back(SnkAtomGridRecord{atom.atomIndex,
                                              options.level,
                                              atom.radialPoints,
                                              atom.angularPoints,
                                              atom.retainedPoints});
    }

    return out;
}

} // namespace qcx::integrals
