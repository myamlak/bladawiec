// Cartesian SALCs for the closed-shell Hessian's irrep-blocked path. The
// concrete computational-group operations follow the symmetry module's SALC
// generator: the same axis labelling, permutation matching and closure check,
// projected here onto the 3N Cartesian displacement representation.

#include "hessian_symmetry.hpp"

#include "qcx/molecule/mass_properties.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/symmetry/character_tables.hpp"
#include "qcx/symmetry/point_group_name.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace qcx::properties::internal {
namespace {

constexpr double kMomentLinearityThreshold = 1e-6;
constexpr double kAxisAlignmentTolerance = 1e-6;
constexpr double kAxisPerpendicularTolerance = 1e-6;
constexpr double kClosureTolerance = 1e-8;
constexpr double kRankTolerance = 1e-8;
constexpr double kAxisCanonicalizationTolerance = 1e-8;
constexpr double kParallelTolerance = 1e-6;

struct MatchEntry {
    Eigen::Vector3d position;
    int atomicNumber = 0;
    std::size_t index = 0;
};

bool LexLess(const MatchEntry& a, const MatchEntry& b) {
    if (a.position.x() != b.position.x())
    {
        return a.position.x() < b.position.x();
    }

    if (a.position.y() != b.position.y())
    {
        return a.position.y() < b.position.y();
    }

    return a.position.z() < b.position.z();
}

qcx::Result<std::vector<std::size_t>> PermutationFor(const std::vector<MatchEntry>& sorted,
                                                     const Eigen::Matrix3d& transform,
                                                     double tolerance) {
    const double tolSq = tolerance * tolerance;
    std::vector<std::size_t> sigma(sorted.size());
    std::vector<bool> matched(sorted.size(), false);

    for (std::size_t i = 0; i < sorted.size(); ++i)
    {
        const Eigen::Vector3d q = transform * sorted[i].position;
        const double xMin = q.x() - tolerance;
        const double xMax = q.x() + tolerance;
        auto it =
            std::lower_bound(sorted.begin(), sorted.end(), xMin, [](const MatchEntry& e, double x) {
                return e.position.x() < x;
            });
        bool found = false;

        for (; it != sorted.end() && it->position.x() <= xMax; ++it)
        {
            if (it->atomicNumber != sorted[i].atomicNumber)
            {
                continue;
            }

            const auto j = static_cast<std::size_t>(it - sorted.begin());

            if (!matched[j] && (q - it->position).squaredNorm() <= tolSq)
            {
                matched[j] = true;
                sigma[sorted[i].index] = it->index;
                found = true;
                break;
            }
        }

        if (!found)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "an operation of the computational group does not permute the atoms"});
        }
    }

    return sigma;
}

bool DirectionLess(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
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

struct ConcreteOp {
    Eigen::Matrix3d matrix = Eigen::Matrix3d::Identity();
    std::vector<std::size_t> permutation;
    qcx::symmetry::SymmetryElement element{};
};

qcx::symmetry::PointGroupName ComputationalName(qcx::symmetry::PointGroup group) {
    switch (group)
    {
    case qcx::symmetry::PointGroup::kC1:
        return qcx::symmetry::PointGroupName::kC1;
    case qcx::symmetry::PointGroup::kCi:
        return qcx::symmetry::PointGroupName::kCi;
    case qcx::symmetry::PointGroup::kC2:
        return qcx::symmetry::PointGroupName::kC2;
    case qcx::symmetry::PointGroup::kCs:
        return qcx::symmetry::PointGroupName::kCs;
    case qcx::symmetry::PointGroup::kC2h:
        return qcx::symmetry::PointGroupName::kC2h;
    case qcx::symmetry::PointGroup::kD2:
        return qcx::symmetry::PointGroupName::kD2;
    case qcx::symmetry::PointGroup::kC2v:
        return qcx::symmetry::PointGroupName::kC2v;
    case qcx::symmetry::PointGroup::kD2h:
        return qcx::symmetry::PointGroupName::kD2h;
    }

    return qcx::symmetry::PointGroupName::kC1;
}

qcx::Result<std::vector<ConcreteOp>> RealizeOperations(
    const qcx::molecule::Molecule& molecule,
    const qcx::symmetry::SymmetryAnalysis& analysis,
    const qcx::symmetry::CharacterTable& table,
    double toleranceBohr) {
    const std::size_t n = molecule.AtomCount();
    std::vector<MatchEntry> sorted;
    sorted.reserve(n);
    const auto mass = qcx::molecule::ComputeMassProperties(molecule, kMomentLinearityThreshold);
    const auto& coords = molecule.CoordinatesBohr();

    for (std::size_t i = 0; i < n; ++i)
    {
        const Eigen::Vector3d position =
            Eigen::Vector3d(coords(i, 0), coords(i, 1), coords(i, 2)) - mass.centerOfMass;
        sorted.push_back(MatchEntry{position, molecule.Atoms()[i].atomicNumber, i});
    }

    std::sort(sorted.begin(), sorted.end(), LexLess);

    std::vector<Eigen::Vector3d> c2Axes;
    std::vector<Eigen::Vector3d> mirrorNormals;
    bool hasInversion = false;

    for (const auto& element : analysis.elements)
    {
        if (element.kind == qcx::symmetry::OperationKind::kRotation && element.order % 2 == 0)
        {
            c2Axes.push_back(element.axis);
        } else if (element.kind == qcx::symmetry::OperationKind::kSigma)
        {
            mirrorNormals.push_back(element.axis);
        } else if (element.kind == qcx::symmetry::OperationKind::kInversion)
        { hasInversion = true; }
    }

    const auto dedupDirections = [](const std::vector<Eigen::Vector3d>& directions) {
        std::vector<Eigen::Vector3d> unique;

        for (const auto& direction : directions)
        {
            const Eigen::Vector3d normalized = direction.normalized();
            bool seen = false;

            for (const auto& existing : unique)
            {
                if (std::abs(normalized.dot(existing)) > 1.0 - kAxisAlignmentTolerance)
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
    };
    c2Axes = dedupDirections(c2Axes);
    mirrorNormals = dedupDirections(mirrorNormals);

    std::vector<char> rotationLetters;
    std::vector<char> mirrorLetters;

    for (int i = 0; i < table.order; ++i)
    {
        const auto& op = table.operations[static_cast<std::size_t>(i)];

        if (op.kind == qcx::symmetry::OperationKind::kRotation)
        {
            rotationLetters.push_back(op.axis);
        } else if (op.kind == qcx::symmetry::OperationKind::kSigma)
        { mirrorLetters.push_back(op.axis); }
    }

    const auto bestAligned = [&mass](const std::vector<Eigen::Vector3d>& directions,
                                     int column,
                                     const Eigen::Vector3d* ref) -> std::optional<Eigen::Vector3d> {
        double bestDot = -1.0;
        Eigen::Vector3d best = Eigen::Vector3d::Zero();

        for (const auto& direction : directions)
        {
            if (ref != nullptr && std::abs(direction.dot(*ref)) >= kAxisAlignmentTolerance)
            {
                continue;
            }

            const double dot = std::abs(direction.dot(mass.principalAxes.col(column)));

            if (dot > bestDot + kAxisAlignmentTolerance ||
                (std::abs(dot - bestDot) <= kAxisAlignmentTolerance && bestDot >= 0.0 &&
                 DirectionLess(direction, best)))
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

    std::array<std::optional<Eigen::Vector3d>, 3> fixedAxes;
    std::array<std::optional<Eigen::Vector3d>, 3> fixedNormals;

    if (!rotationLetters.empty())
    {
        if (rotationLetters.size() == 1 && mirrorLetters.size() == 2)
        {
            if (mirrorNormals.size() < 2)
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "group requires two mirrors, not detected"});
            }

            fixedNormals[1] = mirrorNormals[0];
            fixedNormals[2] = mirrorNormals[1];
            fixedAxes[0] = mirrorNormals[0].cross(mirrorNormals[1]).normalized();
        } else
        {
            const auto zBest =
                (rotationLetters.size() >= 2
                     ? bestAligned(c2Axes, 0, nullptr)
                     : std::optional<Eigen::Vector3d>{c2Axes.empty() ? Eigen::Vector3d::Zero()
                                                                     : c2Axes.front()});

            if (!zBest.has_value() || zBest->norm() == 0.0)
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "group requires a C2 axis, not detected"});
            }

            fixedAxes[0] = *zBest;
        }

        const Eigen::Vector3d zAxis = *fixedAxes[0];

        if (rotationLetters.size() >= 2)
        {
            const auto yBest = bestAligned(c2Axes, 1, &zAxis);

            if (!yBest.has_value())
            {
                return std::unexpected(
                    qcx::Error{qcx::ErrorCode::kInvalidArgument,
                               "group requires a perpendicular C2 axis, not detected"});
            }

            const Eigen::Vector3d yAxis = *yBest;
            fixedAxes[1] = yAxis;
            const Eigen::Vector3d xAxis = zAxis.cross(yAxis).normalized();
            const bool xIsC2 = std::any_of(
                c2Axes.begin(), c2Axes.end(), [&xAxis](const Eigen::Vector3d& candidate) {
                    return std::abs(candidate.dot(xAxis)) > 1.0 - kAxisAlignmentTolerance;
                });

            if (!xIsC2)
            {
                return std::unexpected(
                    qcx::Error{qcx::ErrorCode::kInvalidArgument,
                               "group requires three perpendicular C2 axes, not detected"});
            }

            fixedAxes[2] = xAxis;
        }

    } else
    {
        for (const char letter : mirrorLetters)
        {
            if (mirrorNormals.empty())
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "group requires a mirror, not detected"});
            }

            const int column = 'z' - letter;
            fixedNormals[static_cast<std::size_t>(column)] = mirrorNormals.front();
        }
    }

    for (const char letter : mirrorLetters)
    {
        const int column = 'z' - letter;

        if (fixedNormals[static_cast<std::size_t>(column)].has_value())
        {
            continue;
        }

        const auto& axisOpt = fixedAxes[static_cast<std::size_t>(column)];

        if (!axisOpt.has_value())
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "group requires a mirror, not detected"});
        }

        fixedNormals[static_cast<std::size_t>(column)] = *axisOpt;
    }

    std::vector<ConcreteOp> ops;
    ops.reserve(static_cast<std::size_t>(table.order));

    for (int opIndex = 0; opIndex < table.order; ++opIndex)
    {
        const auto& op = table.operations[static_cast<std::size_t>(opIndex)];
        Eigen::Matrix3d matrix = Eigen::Matrix3d::Identity();
        qcx::symmetry::SymmetryElement element{op.kind, op.order, Eigen::Vector3d::Zero()};

        if (op.kind == qcx::symmetry::OperationKind::kInversion)
        {
            if (!hasInversion)
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "group requires inversion, not detected"});
            }

            matrix = -Eigen::Matrix3d::Identity();
        } else if (op.kind == qcx::symmetry::OperationKind::kRotation)
        {
            const int column = 'z' - op.axis;
            const auto& axisOpt = fixedAxes[static_cast<std::size_t>(column)];

            if (!axisOpt.has_value())
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "group requires a C2 axis, not detected"});
            }

            const Eigen::Vector3d axis = *axisOpt;
            element.axis = axis;
            matrix = Eigen::AngleAxisd(2.0 * std::numbers::pi / static_cast<double>(op.order), axis)
                         .toRotationMatrix();
        } else if (op.kind == qcx::symmetry::OperationKind::kSigma)
        {
            const int column = 'z' - op.axis;
            const auto& normalOpt = fixedNormals[static_cast<std::size_t>(column)];

            if (!normalOpt.has_value())
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "group requires a mirror, not detected"});
            }

            const Eigen::Vector3d normal = *normalOpt;
            element.axis = normal;
            matrix = Eigen::Matrix3d::Identity() - 2.0 * normal * normal.transpose();
        }

        const auto sigma = PermutationFor(sorted, matrix, toleranceBohr);

        if (!sigma.has_value())
        {
            return std::unexpected(sigma.error());
        }

        ops.push_back(ConcreteOp{matrix, *sigma, element});
    }

    for (std::size_t i = 0; i < ops.size(); ++i)
    {
        for (std::size_t j = 0; j < ops.size(); ++j)
        {
            const Eigen::Matrix3d product = ops[i].matrix * ops[j].matrix;
            bool closed = false;

            for (const auto& op : ops)
            {
                if ((product - op.matrix).norm() < kClosureTolerance)
                {
                    closed = true;
                    break;
                }
            }

            if (!closed)
            {
                return std::unexpected(
                    qcx::Error{qcx::ErrorCode::kInvalidArgument,
                               "the concrete operations do not close under composition"});
            }
        }
    }

    for (std::size_t i = 0; i < ops.size(); ++i)
    {
        for (std::size_t j = i + 1; j < ops.size(); ++j)
        {
            if ((ops[i].matrix - ops[j].matrix).norm() < kClosureTolerance)
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "duplicate operation in the concrete group"});
            }
        }
    }

    return ops;
}

// Axis canonicalization matching the symmetry module's full-group runtime
// stage: snap sub-tolerance components, normalize, first nonzero component
// positive.
Eigen::Vector3d CanonicalAxis(const Eigen::Vector3d& a) {
    Eigen::Vector3d out = a;

    for (int k = 0; k < 3; ++k)
    {
        if (std::abs(out(k)) <= kAxisCanonicalizationTolerance)
        {
            out(k) = 0.0;
        }
    }

    int first = -1;

    for (int k = 0; k < 3; ++k)
    {
        if (std::abs(out(k)) > kAxisCanonicalizationTolerance)
        {
            first = k;
            break;
        }
    }

    if (first < 0)
    {
        return Eigen::Vector3d::Zero();
    }

    out /= out.norm();

    if (out(first) < 0.0)
    {
        out = -out;
    }

    return out;
}

bool SameAxis(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
    return a.norm() > 0.0 && b.norm() > 0.0 && std::abs(a.dot(b)) > 1.0 - kParallelTolerance;
}

bool AxisKeyLess(const Eigen::Vector3d& a, const Eigen::Vector3d& b) {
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

// Reorders a concrete realization into the canonical class order of the
// full-group runtime stage that scf::LabelVectors labels orbitals in: the
// principal axis and standard frame follow the module's ComputeStandardFrame
// and class-slot rules, so the table row index of every SALC column names the
// same irrep the orbital labels carry.
qcx::Result<std::vector<ConcreteOp>> OrderOperationsCanonically(
    std::vector<ConcreteOp> ops, const qcx::symmetry::CharacterTable& table) {
    if (table.order <= 1)
    {
        return ops;
    }

    const std::size_t count = ops.size();
    std::vector<Eigen::Vector3d> axes(count, Eigen::Vector3d::Zero());
    std::vector<int> fixedAtoms(count, 0);

    for (std::size_t g = 0; g < count; ++g)
    {
        axes[g] = CanonicalAxis(ops[g].element.axis);
        int fixed = 0;

        for (std::size_t atom = 0; atom < ops[g].permutation.size(); ++atom)
        {
            if (ops[g].permutation[atom] == atom)
            {
                ++fixed;
            }
        }

        fixedAtoms[g] = fixed;
    }

    std::vector<std::size_t> rotations;
    std::vector<std::size_t> sigmas;

    for (std::size_t g = 0; g < count; ++g)
    {
        if (ops[g].element.kind == qcx::symmetry::OperationKind::kRotation)
        {
            rotations.push_back(g);
        } else if (ops[g].element.kind == qcx::symmetry::OperationKind::kSigma)
        { sigmas.push_back(g); }
    }

    Eigen::Vector3d principal = Eigen::Vector3d::Zero();
    bool havePrincipal = false;

    if (!rotations.empty())
    {
        std::size_t best = rotations.front();

        if (rotations.size() > 1)
        {
            auto tieKey = [&](std::size_t g) {
                int mirrorBest = 0;
                int allBest = 0;

                for (std::size_t other = 0; other < count; ++other)
                {
                    if (!SameAxis(axes[other], axes[g]))
                    {
                        continue;
                    }

                    allBest = std::max(allBest, fixedAtoms[other]);

                    if (ops[other].element.kind == qcx::symmetry::OperationKind::kSigma)
                    {
                        mirrorBest = std::max(mirrorBest, fixedAtoms[other]);
                    }
                }

                return std::pair<int, int>{-mirrorBest, -allBest};
            };

            for (const std::size_t candidate : rotations)
            {
                if (candidate == best)
                {
                    continue;
                }

                const auto candidateKey = tieKey(candidate);
                const auto bestKey = tieKey(best);

                if (candidateKey < bestKey ||
                    (candidateKey == bestKey && AxisKeyLess(axes[candidate], axes[best])))
                {
                    best = candidate;
                }
            }
        }

        principal = axes[best];
        havePrincipal = principal.norm() > 0.0;
    } else if (!sigmas.empty())
    {
        principal = axes[sigmas.front()];
        havePrincipal = principal.norm() > 0.0;
    }

    Eigen::Vector3d z = Eigen::Vector3d::Zero();
    Eigen::Vector3d y = Eigen::Vector3d::Zero();
    Eigen::Vector3d x = Eigen::Vector3d::Zero();

    if (havePrincipal)
    {
        z = principal.normalized();
        Eigen::Vector3d xBest = Eigen::Vector3d::Zero();
        int bestCount = -1;
        bool bestIsRotation = false;
        bool haveCandidate = false;

        for (std::size_t g = 0; g < count; ++g)
        {
            const auto kind = ops[g].element.kind;
            const bool isRotation = kind == qcx::symmetry::OperationKind::kRotation;
            const bool candidate = kind == qcx::symmetry::OperationKind::kSigma ||
                                   (isRotation && ops[g].element.order == 2);

            if (!candidate || axes[g].norm() == 0.0 ||
                std::abs(axes[g].dot(z)) > kParallelTolerance)
            {
                continue;
            }

            if (!haveCandidate || fixedAtoms[g] > bestCount ||
                (fixedAtoms[g] == bestCount &&
                 ((isRotation && !bestIsRotation) ||
                  (isRotation == bestIsRotation && AxisKeyLess(axes[g], xBest)))))
            {
                haveCandidate = true;
                bestCount = fixedAtoms[g];
                xBest = axes[g];
                bestIsRotation = isRotation;
            }
        }

        if (!haveCandidate)
        {
            Eigen::Vector3d fallback(1.0, 0.0, 0.0);

            if (std::abs(fallback.dot(z)) > kParallelTolerance)
            {
                fallback = Eigen::Vector3d(0.0, 1.0, 0.0);
            }

            xBest = (fallback - z * fallback.dot(z)).normalized();
        }

        x = (xBest - z * xBest.dot(z)).normalized();
        y = z.cross(x);
    }

    std::vector<ConcreteOp> ordered;
    ordered.reserve(count);
    std::vector<bool> used(count, false);

    for (int column = 0; column < table.order; ++column)
    {
        const auto& operation = table.operations[static_cast<std::size_t>(column)];
        Eigen::Matrix3d target = Eigen::Matrix3d::Identity();
        Eigen::Vector3d targetAxis = Eigen::Vector3d::Zero();

        if (operation.kind == qcx::symmetry::OperationKind::kInversion)
        {
            target = -Eigen::Matrix3d::Identity();
        } else if (operation.kind == qcx::symmetry::OperationKind::kIdentity)
        {
            target = Eigen::Matrix3d::Identity();
        } else
        {
            if (!havePrincipal)
            {
                return std::unexpected(
                    qcx::Error{qcx::ErrorCode::kInternalError,
                               "hessian symmetry: the table's axis-bearing operations have no "
                               "principal axis to orient against"});
            }

            if (operation.axis == 'z')
            {
                targetAxis = z;
            } else if (operation.axis == 'y')
            {
                targetAxis = y;
            } else if (operation.axis == 'x')
            {
                targetAxis = x;
            } else
            {
                return std::unexpected(
                    qcx::Error{qcx::ErrorCode::kInternalError,
                               "hessian symmetry: the table names an unknown axis letter"});
            }

            if (operation.kind == qcx::symmetry::OperationKind::kRotation)
            {
                target =
                    Eigen::AngleAxisd(2.0 * std::numbers::pi / static_cast<double>(operation.order),
                                      targetAxis.normalized())
                        .toRotationMatrix();
            } else if (operation.kind == qcx::symmetry::OperationKind::kSigma)
            {
                const Eigen::Vector3d normal = targetAxis.normalized();
                target = Eigen::Matrix3d::Identity() - 2.0 * normal * normal.transpose();
            } else
            {
                return std::unexpected(
                    qcx::Error{qcx::ErrorCode::kInternalError,
                               "hessian symmetry: the Abelian table carries an improper "
                               "operation the canonical ordering does not serve"});
            }
        }

        int match = -1;
        double bestDistance = 0.0;

        for (std::size_t g = 0; g < count; ++g)
        {
            if (used[g])
            {
                continue;
            }

            const double distance = (ops[g].matrix - target).norm();

            if (distance < kAxisAlignmentTolerance && (match < 0 || distance < bestDistance))
            {
                match = static_cast<int>(g);
                bestDistance = distance;
            }
        }

        if (match < 0)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "hessian symmetry: the canonical operation order finds no concrete "
                           "operation for a table column"});
        }

        used[static_cast<std::size_t>(match)] = true;
        ConcreteOp chosen = ops[static_cast<std::size_t>(match)];
        chosen.element.kind = operation.kind;
        chosen.element.order = operation.order;
        chosen.element.axis =
            targetAxis.norm() > 0.0 ? CanonicalAxis(targetAxis) : Eigen::Vector3d::Zero();
        ordered.push_back(std::move(chosen));
    }

    for (const bool flag : used)
    {
        if (!flag)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "hessian symmetry: the canonical operation order leaves a concrete "
                           "operation unused"});
        }
    }

    return ordered;
}

} // namespace

qcx::Result<HessianSymmetry> BuildHessianSymmetry(const qcx::molecule::Molecule& molecule,
                                                  const qcx::symmetry::SymmetryAnalysis& analysis) {
    HessianSymmetry result;
    result.group = analysis.computational;
    const auto& table = qcx::symmetry::CharacterTableFor(analysis.computational);
    result.order = table.order;
    const std::size_t atoms = molecule.AtomCount();
    const Eigen::Index coordinates = static_cast<Eigen::Index>(3 * atoms);

    if (analysis.computational == qcx::symmetry::PointGroup::kC1)
    {
        result.salcBasis = Eigen::MatrixXd::Identity(coordinates, coordinates);
        result.columnIrrep.assign(static_cast<std::size_t>(coordinates), 0);
        result.blockStart = {0, static_cast<std::size_t>(coordinates)};
        result.orbitalAnalysis = analysis;
        result.operationsAxisAligned = true;
        return result;
    }

    auto realized = RealizeOperations(molecule, analysis, table, 1e-4);

    if (!realized.has_value())
    {
        return std::unexpected(realized.error());
    }

    auto canonical = OrderOperationsCanonically(std::move(*realized), table);

    if (!canonical.has_value())
    {
        return std::unexpected(canonical.error());
    }

    auto ops = std::move(*canonical);
    bool axisAligned = true;

    for (const ConcreteOp& op : ops)
    {
        bool signedPermutation = true;

        for (int row = 0; row < 3; ++row)
        {
            int nonzero = 0;
            double magnitude = 0.0;

            for (int column = 0; column < 3; ++column)
            {
                const double value = op.matrix(row, column);

                if (std::abs(value) > kAxisCanonicalizationTolerance)
                {
                    ++nonzero;
                    magnitude = std::abs(value);
                }
            }

            if (nonzero != 1 || std::abs(magnitude - 1.0) > kAxisCanonicalizationTolerance)
            {
                signedPermutation = false;
                break;
            }
        }

        for (int column = 0; signedPermutation && column < 3; ++column)
        {
            int nonzero = 0;

            for (int row = 0; row < 3; ++row)
            {
                if (std::abs(op.matrix(row, column)) > kAxisCanonicalizationTolerance)
                {
                    ++nonzero;
                }
            }

            if (nonzero != 1)
            {
                signedPermutation = false;
            }
        }

        if (!signedPermutation)
        {
            axisAligned = false;
            break;
        }
    }

    result.operationsAxisAligned = axisAligned;
    result.salcBasis = Eigen::MatrixXd::Zero(coordinates, coordinates);
    result.columnIrrep.clear();
    result.blockStart.resize(static_cast<std::size_t>(table.order) + 1, 0);
    Eigen::Index column = 0;

    for (int irrep = 0; irrep < table.order; ++irrep)
    {
        result.blockStart[static_cast<std::size_t>(irrep)] = static_cast<std::size_t>(column);
        std::vector<Eigen::VectorXd> accepted;

        for (Eigen::Index seed = 0; seed < coordinates; ++seed)
        {
            const std::size_t atom = static_cast<std::size_t>(seed) / 3;
            const std::size_t direction = static_cast<std::size_t>(seed) % 3;
            Eigen::VectorXd projected = Eigen::VectorXd::Zero(coordinates);

            for (std::size_t g = 0; g < ops.size(); ++g)
            {
                const std::size_t image = ops[g].permutation[atom];
                const double chi =
                    static_cast<double>(table.characters[static_cast<std::size_t>(irrep)][g]);

                for (std::size_t component = 0; component < 3; ++component)
                {
                    projected(static_cast<Eigen::Index>(3 * image + component)) +=
                        chi * ops[g].matrix(static_cast<Eigen::Index>(component),
                                            static_cast<Eigen::Index>(direction));
                }
            }

            projected /= static_cast<double>(table.order);

            for (const Eigen::VectorXd& basisVector : accepted)
            {
                projected -= basisVector * basisVector.dot(projected);
            }

            const double norm = projected.norm();

            if (norm > kRankTolerance)
            {
                accepted.push_back(projected / norm);
            }
        }

        double expectedCharacter = 0.0;

        for (std::size_t g = 0; g < ops.size(); ++g)
        {
            const double chi =
                static_cast<double>(table.characters[static_cast<std::size_t>(irrep)][g]);
            std::size_t fixedAtoms = 0;

            for (std::size_t atom = 0; atom < atoms; ++atom)
            {
                if (ops[g].permutation[atom] == atom)
                {
                    ++fixedAtoms;
                }
            }

            expectedCharacter += chi * static_cast<double>(fixedAtoms) * ops[g].matrix.trace();
        }

        const double expected = expectedCharacter / static_cast<double>(table.order);

        if (std::abs(expected - static_cast<double>(accepted.size())) > 0.5 || expected < -0.5)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "hessian symmetry: the Cartesian SALC rank for irrep " +
                               std::string(table.irrepLabels[static_cast<std::size_t>(irrep)]) +
                               " is " + std::to_string(accepted.size()) +
                               " against the character formula " + std::to_string(expected)});
        }

        for (const Eigen::VectorXd& basisVector : accepted)
        {
            result.salcBasis.col(column) = basisVector;
            result.columnIrrep.push_back(irrep);
            ++column;
        }
    }

    result.blockStart[static_cast<std::size_t>(table.order)] = static_cast<std::size_t>(column);

    if (column != coordinates)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError,
                       "hessian symmetry: the SALC basis spans " + std::to_string(column) + " of " +
                           std::to_string(coordinates) + " Cartesian displacements"});
    }

    qcx::symmetry::SymmetryAnalysis orbital;
    orbital.group = ComputationalName(analysis.computational);
    orbital.computational = analysis.computational;
    orbital.elements.reserve(ops.size());

    for (const auto& op : ops)
    {
        if (op.element.kind != qcx::symmetry::OperationKind::kIdentity)
        {
            orbital.elements.push_back(op.element);
        }
    }

    result.orbitalAnalysis = std::move(orbital);
    return result;
}

} // namespace qcx::properties::internal
