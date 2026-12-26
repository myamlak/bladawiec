// sn-K grid catalogue: the three logical levels built through excgrid's
// per-atom level set, flattened to the point order the exchange kernel walks.
// Level 1 is the coarse unpruned diagnostic level; level 2 is the default
// pruned SG-1-style level; level 3 is the fine pruned level. Each row group
// (Z <= 2, 3..10, > 10) gets its own definition and shell-wise schedule.
#include "internal/snk_context.hpp"
#include "qcx/grid/geometry_translation.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/snk_exchange.hpp"
#include "qcx/molecule/mass_properties.hpp"
#include "qcx/symmetry/detection.hpp"
#include "qcx/symmetry/point_group.hpp"

#include <Eigen/Geometry>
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
#include <numbers>
#include <optional>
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

constexpr double kInvarianceAtomToleranceBohr = 1e-4;
constexpr double kInvarianceAxisTolerance = 1e-6;
constexpr double kInvarianceMatrixTolerance = 1e-8;
constexpr double kInvariancePointToleranceBohr = 1e-7;
constexpr double kInvarianceWeightTolerance = 1e-10;
constexpr double kInvarianceMomentLinearityThreshold = 1e-6;

bool InvarianceDirectionLess(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    if (a.x() != b.x())
    {
        return a.x() < b.x();
    }

    if (a.y() != b.y())
    {
        return a.y() < b.y();
    }

    return a.z() < b.z();
}

std::vector<Eigen::Vector3d> DedupInvarianceDirections(
    const std::vector<Eigen::Vector3d>& directions) {
    std::vector<Eigen::Vector3d> unique;

    for (const Eigen::Vector3d& direction : directions)
    {
        if (direction.norm() == 0.0)
        {
            continue;
        }

        const Eigen::Vector3d normalized = direction.normalized();
        bool seen = false;

        for (const Eigen::Vector3d& existing : unique)
        {
            if (std::abs(normalized.dot(existing)) > 1.0 - kInvarianceAxisTolerance)
            {
                seen = true;
                break;
            }
        }

        if (!seen)
        {
            unique.push_back(normalized);
        }
    }

    return unique;
}

bool IsSignedPermutationMatrix(const Eigen::Matrix3d& matrix) {
    for (Eigen::Index row = 0; row < 3; ++row)
    {
        Eigen::Index nonzero = -1;

        for (Eigen::Index column = 0; column < 3; ++column)
        {
            const double value = matrix(row, column);

            if (std::abs(value) < kInvarianceMatrixTolerance)
            {
                continue;
            }

            if (std::abs(std::abs(value) - 1.0) > kInvarianceMatrixTolerance || nonzero >= 0)
            {
                return false;
            }

            nonzero = column;
        }

        if (nonzero < 0)
        {
            return false;
        }
    }

    return true;
}

std::optional<std::vector<Eigen::Matrix3d>> ComputationalGroupOperations(
    const qcx::molecule::Molecule& molecule, const qcx::symmetry::SymmetryAnalysis& analysis) {
    using qcx::symmetry::OperationKind;
    using qcx::symmetry::PointGroup;

    if (analysis.computational == PointGroup::kC1)
    {
        return std::vector<Eigen::Matrix3d>{};
    }

    std::vector<Eigen::Vector3d> c2Axes;
    std::vector<Eigen::Vector3d> mirrorNormals;
    bool hasInversion = false;

    for (const qcx::symmetry::SymmetryElement& element : analysis.elements)
    {
        if (element.kind == OperationKind::kRotation && element.order % 2 == 0)
        {
            c2Axes.push_back(element.axis);
        } else if (element.kind == OperationKind::kSigma)
        {
            mirrorNormals.push_back(element.axis);
        } else if (element.kind == OperationKind::kInversion)
        { hasInversion = true; }
    }

    c2Axes = DedupInvarianceDirections(c2Axes);
    mirrorNormals = DedupInvarianceDirections(mirrorNormals);
    const auto c2 = [](const Eigen::Vector3d& axis) {
        return Eigen::AngleAxisd(std::numbers::pi, axis).toRotationMatrix();
    };
    const auto reflection = [](const Eigen::Vector3d& normal) {
        return Eigen::Matrix3d::Identity() - 2.0 * normal * normal.transpose();
    };
    const Eigen::Matrix3d inversion = -Eigen::Matrix3d::Identity();
    // The symmetry frame check admits only operations whose linear part is a
    // signed coordinate permutation: the Lebedev angular rule is closed under
    // the octahedral group, so those operations can map the full grid onto
    // itself, while an arbitrary-axis rotation or mirror cannot.
    std::vector<Eigen::Vector3d> signedC2Axes;

    for (const Eigen::Vector3d& axis : c2Axes)
    {
        if (IsSignedPermutationMatrix(c2(axis)))
        {
            signedC2Axes.push_back(axis);
        }
    }

    std::vector<Eigen::Vector3d> signedMirrorNormals;

    for (const Eigen::Vector3d& normal : mirrorNormals)
    {
        if (IsSignedPermutationMatrix(reflection(normal)))
        {
            signedMirrorNormals.push_back(normal);
        }
    }

    std::vector<Eigen::Matrix3d> generators;

    switch (analysis.computational)
    {
    case PointGroup::kCs:

        if (!signedMirrorNormals.empty())
        {
            generators.push_back(reflection(signedMirrorNormals[0]));
        }

        break;
    case PointGroup::kCi:

        if (hasInversion)
        {
            generators.push_back(inversion);
        }

        break;
    case PointGroup::kC2:

        if (!signedC2Axes.empty())
        {
            generators.push_back(c2(signedC2Axes[0]));
        }

        break;
    case PointGroup::kC2v:

        if (signedMirrorNormals.size() >= 2)
        {
            generators.push_back(reflection(signedMirrorNormals[0]));
            generators.push_back(reflection(signedMirrorNormals[1]));
        }

        break;
    case PointGroup::kC2h:

        if (!signedC2Axes.empty() && hasInversion)
        {
            generators.push_back(c2(signedC2Axes[0]));
            generators.push_back(inversion);
        }

        break;
    case PointGroup::kD2:
    case PointGroup::kD2h: {
        if (signedC2Axes.size() >= 3)
        {
            const qcx::molecule::MassProperties mass =
                qcx::molecule::ComputeMassProperties(molecule, kInvarianceMomentLinearityThreshold);
            const auto bestAligned =
                [&mass, &signedC2Axes](
                    int column,
                    const Eigen::Vector3d* reference) -> std::optional<Eigen::Vector3d> {
                double bestDot = -1.0;
                Eigen::Vector3d best = Eigen::Vector3d::Zero();

                for (const Eigen::Vector3d& direction : signedC2Axes)
                {
                    if (reference != nullptr &&
                        std::abs(direction.dot(*reference)) >= kInvarianceAxisTolerance)
                    {
                        continue;
                    }

                    const double dot = std::abs(direction.dot(mass.principalAxes.col(column)));

                    if (dot > bestDot + kInvarianceAxisTolerance ||
                        (std::abs(dot - bestDot) <= kInvarianceAxisTolerance && bestDot >= 0.0 &&
                         InvarianceDirectionLess(direction, best)))
                    {
                        bestDot = dot;
                        best = direction;
                    }
                }

                if (bestDot < 0.0)
                {
                    return std::nullopt;
                }

                return best;
            };
            const std::optional<Eigen::Vector3d> zBest = bestAligned(0, nullptr);

            if (zBest.has_value())
            {
                const std::optional<Eigen::Vector3d> yBest = bestAligned(1, &*zBest);

                if (yBest.has_value())
                {
                    const Eigen::Vector3d zAxis = *zBest;
                    const Eigen::Vector3d yAxis = *yBest;
                    const Eigen::Vector3d xAxis = zAxis.cross(yAxis).normalized();
                    const bool xIsC2 = std::any_of(signedC2Axes.begin(),
                                                   signedC2Axes.end(),
                                                   [&xAxis](const Eigen::Vector3d& candidate) {
                                                       return std::abs(candidate.dot(xAxis)) >
                                                              1.0 - kInvarianceAxisTolerance;
                                                   });

                    if (xIsC2)
                    {
                        generators.push_back(c2(zAxis));
                        generators.push_back(c2(yAxis));
                        generators.push_back(c2(xAxis));

                        if (hasInversion)
                        {
                            generators.push_back(inversion);
                        }
                    }
                }
            }
        }

        break;
    }

    case PointGroup::kC1:
        return std::vector<Eigen::Matrix3d>{};
    }

    if (generators.empty())
    {
        return std::nullopt;
    }

    const std::uint32_t maskCount = static_cast<std::uint32_t>(1U) << generators.size();
    std::vector<Eigen::Matrix3d> elements;

    for (std::uint32_t mask = 0; mask < maskCount; ++mask)
    {
        Eigen::Matrix3d product = Eigen::Matrix3d::Identity();

        for (std::size_t generator = 0; generator < generators.size(); ++generator)
        {
            if ((mask & (static_cast<std::uint32_t>(1U) << generator)) != 0)
            {
                product = generators[generator] * product;
            }
        }

        bool seen = false;

        for (const Eigen::Matrix3d& existing : elements)
        {
            if ((product - existing).cwiseAbs().maxCoeff() < kInvarianceMatrixTolerance)
            {
                seen = true;
                break;
            }
        }

        if (!seen)
        {
            elements.push_back(product);
        }
    }

    if (elements.size() <= 1)
    {
        return std::nullopt;
    }

    return elements;
}

bool GridIsInvariant(const qcx::molecule::Molecule& molecule,
                     const SnkGrid& grid,
                     const std::vector<Eigen::Matrix3d>& operations,
                     std::string& reason) {
    const std::size_t atomCount = molecule.AtomCount();
    const std::size_t pointCount = grid.points.size();

    if (grid.weights.size() != pointCount || grid.pointAtoms.size() != pointCount)
    {
        reason = "grid points, weights and owners have different sizes";
        return false;
    }

    std::vector<std::vector<std::size_t>> ownerPoints(atomCount);
    std::vector<double> ownedWeight(atomCount, 0.0);
    std::vector<std::size_t> ownedCount(atomCount, 0);
    double maxAbsWeight = 0.0;

    for (std::size_t point = 0; point < pointCount; ++point)
    {
        const std::size_t owner = grid.pointAtoms[point];

        if (owner >= atomCount)
        {
            reason = "grid point " + std::to_string(point) + " has an owner outside the molecule";
            return false;
        }

        ownerPoints[owner].push_back(point);
        ownedWeight[owner] += grid.weights[point];
        ++ownedCount[owner];
        maxAbsWeight = std::max(maxAbsWeight, std::abs(grid.weights[point]));
    }

    for (std::vector<std::size_t>& bucket : ownerPoints)
    {
        std::sort(bucket.begin(), bucket.end(), [&grid](std::size_t a, std::size_t b) {
            const auto& pa = grid.points[a];
            const auto& pb = grid.points[b];

            if (pa[0] != pb[0])
            {
                return pa[0] < pb[0];
            }

            if (pa[1] != pb[1])
            {
                return pa[1] < pb[1];
            }

            return pa[2] < pb[2];
        });
    }

    const double weightTolerance = kInvarianceWeightTolerance * std::max(1.0, maxAbsWeight);
    const double pointToleranceSquared =
        kInvariancePointToleranceBohr * kInvariancePointToleranceBohr;
    const qcx::molecule::MassProperties mass =
        qcx::molecule::ComputeMassProperties(molecule, kInvarianceMomentLinearityThreshold);
    const Eigen::Vector3d center = mass.centerOfMass;
    const auto& coordinates = molecule.CoordinatesBohr();
    const Eigen::Matrix3d identity = Eigen::Matrix3d::Identity();

    for (std::size_t operationIndex = 0; operationIndex < operations.size(); ++operationIndex)
    {
        const Eigen::Matrix3d& operation = operations[operationIndex];

        if ((operation - identity).cwiseAbs().maxCoeff() < kInvarianceMatrixTolerance)
        {
            continue;
        }

        std::vector<std::size_t> atomMap(atomCount, atomCount);
        std::vector<unsigned char> atomUsed(atomCount, 0);

        for (std::size_t atom = 0; atom < atomCount; ++atom)
        {
            const Eigen::Vector3d source(
                coordinates(atom, 0), coordinates(atom, 1), coordinates(atom, 2));
            const Eigen::Vector3d image = center + operation * (source - center);
            bool found = false;

            for (std::size_t candidate = 0; candidate < atomCount; ++candidate)
            {
                if (atomUsed[candidate] != 0 ||
                    molecule.Atoms()[atom].atomicNumber != molecule.Atoms()[candidate].atomicNumber)
                {
                    continue;
                }

                const Eigen::Vector3d target(coordinates(candidate, 0),
                                             coordinates(candidate, 1),
                                             coordinates(candidate, 2));

                if ((image - target).norm() <= kInvarianceAtomToleranceBohr)
                {
                    atomMap[atom] = candidate;
                    atomUsed[candidate] = 1;
                    found = true;
                    break;
                }
            }

            if (!found)
            {
                reason = "no atom image for atom " + std::to_string(atom) + " under operation " +
                         std::to_string(operationIndex);
                return false;
            }
        }

        std::vector<unsigned char> matched(pointCount, 0);

        for (std::size_t point = 0; point < pointCount; ++point)
        {
            const auto& source = grid.points[point];
            const Eigen::Vector3d position(source[0], source[1], source[2]);
            const Eigen::Vector3d image = center + operation * (position - center);
            const std::size_t targetOwner = atomMap[grid.pointAtoms[point]];
            const std::vector<std::size_t>& bucket = ownerPoints[targetOwner];
            const double minX = image.x() - kInvariancePointToleranceBohr;
            const double maxX = image.x() + kInvariancePointToleranceBohr;
            auto candidate = std::lower_bound(
                bucket.begin(), bucket.end(), minX, [&grid](std::size_t index, double x) {
                    return grid.points[index][0] < x;
                });
            bool found = false;

            for (; candidate != bucket.end(); ++candidate)
            {
                const std::size_t target = *candidate;
                const auto& targetPoint = grid.points[target];

                if (targetPoint[0] > maxX)
                {
                    break;
                }

                if (matched[target] != 0)
                {
                    continue;
                }

                const double dx = targetPoint[0] - image.x();
                const double dy = targetPoint[1] - image.y();
                const double dz = targetPoint[2] - image.z();

                if (dx * dx + dy * dy + dz * dz > pointToleranceSquared)
                {
                    continue;
                }

                if (std::abs(grid.weights[target] - grid.weights[point]) > weightTolerance)
                {
                    reason = "weight mismatch for grid point " + std::to_string(point) +
                             " under operation " + std::to_string(operationIndex);
                    return false;
                }

                matched[target] = 1;
                found = true;
                break;
            }

            if (!found)
            {
                reason = "grid point " + std::to_string(point) +
                         " has no owner-matched image under operation " +
                         std::to_string(operationIndex);
                return false;
            }
        }

        for (std::size_t point = 0; point < pointCount; ++point)
        {
            if (matched[point] == 0)
            {
                reason = "the grid point set is not a bijection under operation " +
                         std::to_string(operationIndex);
                return false;
            }
        }

        for (std::size_t atom = 0; atom < atomCount; ++atom)
        {
            const std::size_t image = atomMap[atom];

            if (ownedCount[image] != ownedCount[atom])
            {
                reason = "owner point-count partition mismatch for atom " + std::to_string(atom) +
                         " under operation " + std::to_string(operationIndex);
                return false;
            }

            const double difference = std::abs(ownedWeight[image] - ownedWeight[atom]);
            const double scale =
                std::max({1.0, std::abs(ownedWeight[atom]), std::abs(ownedWeight[image])});

            if (difference > kInvarianceWeightTolerance * scale + 1e-14)
            {
                reason = "owner partition-weight mismatch for atom " + std::to_string(atom) +
                         " under operation " + std::to_string(operationIndex);
                return false;
            }
        }
    }

    return true;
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

    if (options.includeMotion && totalPoints > 0)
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
    }

    for (const excgrid::AtomGridRecord& atom : built->BuildRecord().atoms)
    {
        out.atoms.push_back(SnkAtomGridRecord{atom.atomIndex,
                                              options.level,
                                              atom.radialPoints,
                                              atom.angularPoints,
                                              atom.retainedPoints});
    }

    if (options.requireSymmetryInvariance)
    {
        const qcx::symmetry::SymmetryAnalysis analysis = qcx::symmetry::DetectPointGroup(molecule);
        const auto operations = ComputationalGroupOperations(molecule, analysis);

        if (!operations.has_value())
        {
            return std::unexpected(qcx::Refuse(
                refusal::kSnkGridNotInvariant,
                "BuildSnkGrid: the detected Abelian computational point group has no "
                "signed-coordinate-permutation realization in the current frame for the grid "
                "invariance check; orient the molecule into its symmetry frame"));
        }

        std::string reason;

        if (!GridIsInvariant(molecule, out.grid, *operations, reason))
        {
            return std::unexpected(qcx::Refuse(
                refusal::kSnkGridNotInvariant,
                "BuildSnkGrid: the grid is not invariant under the detected Abelian computational "
                "point group in the current frame (" +
                    reason + ")"));
        }
    }

    if (options.includeMotion)
    {
        out.context = std::make_shared<SnkGridContext>(
            std::move(*built), std::move(provider), nuclearCoordinateCount, totalPoints);
    }

    return out;
}

} // namespace qcx::integrals
