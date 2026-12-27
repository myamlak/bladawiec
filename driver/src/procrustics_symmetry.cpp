// Symmetry operation closure for Procrustics: qcx detects generators, this
// expands them into the closed operation group with input-order permutations.

#include "internal/procrustics_symmetry.hpp"

#include "qcx/driver/refusals.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/elements.hpp"
#include "qcx/molecule/mass_properties.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/symmetry/detection.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace qcx::driver::internal {
namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using Mat3 = Eigen::Matrix3d;

constexpr double kOperationTolerance = 1e-6;
constexpr double kPermutationToleranceBohr = 1e-4;
constexpr std::size_t kMaxOperations = 512;

Mat3 Rodrigues(const Eigen::Vector3d& axis, double angle) {
    const Eigen::Vector3d u = axis.normalized();
    Eigen::Matrix3d skew;
    skew << 0.0, -u.z(), u.y(), u.z(), 0.0, -u.x(), -u.y(), u.x(), 0.0;
    return Eigen::Matrix3d::Identity() + std::sin(angle) * skew +
           (1.0 - std::cos(angle)) * (u * u.transpose());
}

Mat3 Reflection(const Eigen::Vector3d& normal) {
    const Eigen::Vector3d u = normal.normalized();
    return Eigen::Matrix3d::Identity() - 2.0 * (u * u.transpose());
}

Mat3 GeneratorMatrix(const qcx::symmetry::SymmetryElement& element) {
    switch (element.kind)
    {
    case qcx::symmetry::OperationKind::kIdentity:
        return Eigen::Matrix3d::Identity();
    case qcx::symmetry::OperationKind::kInversion:
        return -Eigen::Matrix3d::Identity();
    case qcx::symmetry::OperationKind::kRotation:
        return Rodrigues(element.axis, 2.0 * std::numbers::pi / static_cast<double>(element.order));
    case qcx::symmetry::OperationKind::kSigma:
        return Reflection(element.axis);
    case qcx::symmetry::OperationKind::kImproper:
        return Rodrigues(element.axis,
                         2.0 * std::numbers::pi / static_cast<double>(element.order)) *
               Reflection(element.axis);
    }

    return Eigen::Matrix3d::Identity();
}

bool Near(const Mat3& left, const Mat3& right) {
    return (left - right).norm() <= kOperationTolerance;
}

qcx::Error Inconsistent(const std::string& message) {
    return qcx::Refuse(refusal::kGeometryOptimizationSymmetryInconsistent,
                       "geometry optimisation symmetry: " + message);
}

} // namespace

qcx::Result<ProcrusticsSymmetryData> BuildProcrusticsSymmetry(
    const qcx::io::RunMoleculeInput& moleculeInput) {
    std::vector<qcx::molecule::Atom> atoms;
    atoms.reserve(moleculeInput.atoms.size());

    for (const auto& row : moleculeInput.atoms)
    {
        const auto* element = qcx::molecule::FindElement(row.symbol);

        if (element == nullptr)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "geometry optimisation symmetry: unknown element " + row.symbol});
        }

        atoms.push_back(qcx::molecule::Atom{row.symbol, element->atomicNumber, 0.0});
    }

    auto coordinates = CpuTensor2::Create({moleculeInput.atoms.size(), 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    for (std::size_t i = 0; i < moleculeInput.atoms.size(); ++i)
    {
        (*coordinates)(i, 0) = moleculeInput.atoms[i].x;
        (*coordinates)(i, 1) = moleculeInput.atoms[i].y;
        (*coordinates)(i, 2) = moleculeInput.atoms[i].z;
    }

    coordinates->MarkHostDirty();
    auto molecule = qcx::molecule::Molecule::Create(std::move(atoms),
                                                    std::move(*coordinates),
                                                    moleculeInput.charge,
                                                    moleculeInput.multiplicity);

    if (!molecule.has_value())
    {
        return std::unexpected(molecule.error());
    }

    const qcx::molecule::MassProperties mass = qcx::molecule::ComputeMassProperties(*molecule);
    const qcx::symmetry::DetectOptions detectOptions;
    const qcx::symmetry::SymmetryAnalysis analysis =
        qcx::symmetry::DetectPointGroup(*molecule, detectOptions);

    ProcrusticsSymmetryData out;
    out.centerOfMassBohr = mass.centerOfMass;
    out.detectedPointGroup = std::string(qcx::symmetry::ToString(analysis.group));
    out.computationalPointGroup = std::string(qcx::symmetry::ToString(analysis.computational));
    out.detectedElementCount = analysis.elements.size();

    if (analysis.group == qcx::symmetry::PointGroupName::kC1)
    {
        out.operationsClosed = true;
        return out;
    }

    std::vector<Mat3> group;
    group.push_back(Eigen::Matrix3d::Identity());
    std::vector<Mat3> generators;

    for (const auto& element : analysis.elements)
    {
        const Mat3 matrix = GeneratorMatrix(element);

        if (!Near(matrix, Eigen::Matrix3d::Identity()))
        {
            generators.push_back(matrix);
        }
    }

    bool changed = true;

    while (changed)
    {
        changed = false;
        const std::size_t current = group.size();

        for (std::size_t i = 0; i < current; ++i)
        {
            for (const Mat3& generator : generators)
            {
                const Mat3 product = generator * group[i];
                const bool present =
                    std::any_of(group.begin(), group.end(), [&product](const Mat3& existing) {
                        return Near(product, existing);
                    });

                if (!present)
                {
                    if (group.size() >= kMaxOperations)
                    {
                        return std::unexpected(Inconsistent("operation closure exceeded " +
                                                            std::to_string(kMaxOperations)));
                    }

                    group.push_back(product);
                    changed = true;
                }
            }
        }
    }

    // Verify closure explicitly; a closed group must contain every product.
    for (const Mat3& left : group)
    {
        for (const Mat3& right : group)
        {
            const Mat3 product = left * right;

            if (std::none_of(group.begin(), group.end(), [&product](const Mat3& existing) {
                    return Near(product, existing);
                }))
            {
                return std::unexpected(Inconsistent("operation products did not close"));
            }
        }
    }

    out.operationsClosed = true;
    out.projectionApplied = true;
    out.operations.reserve(group.size());

    const std::size_t atomCount = moleculeInput.atoms.size();
    std::vector<std::array<double, 3>> centered(atomCount);

    for (std::size_t i = 0; i < atomCount; ++i)
    {
        centered[i] = {moleculeInput.atoms[i].x - mass.centerOfMass.x(),
                       moleculeInput.atoms[i].y - mass.centerOfMass.y(),
                       moleculeInput.atoms[i].z - mass.centerOfMass.z()};
    }

    for (const Mat3& matrix : group)
    {
        procrustics::SymmetryOperation operation;
        operation.permutation.assign(atomCount, 0U);
        std::vector<bool> used(atomCount, false);

        for (std::size_t i = 0; i < atomCount; ++i)
        {
            const Eigen::Vector3d transformed =
                matrix * Eigen::Vector3d(centered[i][0], centered[i][1], centered[i][2]);
            std::size_t best = atomCount;
            double bestDistance = std::numeric_limits<double>::infinity();
            std::size_t nearCount = 0;

            for (std::size_t j = 0; j < atomCount; ++j)
            {
                if (used[j] || moleculeInput.atoms[j].symbol != moleculeInput.atoms[i].symbol)
                {
                    continue;
                }

                const Eigen::Vector3d position(centered[j][0], centered[j][1], centered[j][2]);
                const double distance = (transformed - position).norm();

                if (distance <= kPermutationToleranceBohr)
                {
                    ++nearCount;

                    if (distance < bestDistance)
                    {
                        bestDistance = distance;
                        best = j;
                    }
                }
            }

            if (best == atomCount || nearCount != 1)
            {
                return std::unexpected(Inconsistent("operation " +
                                                    std::to_string(out.operations.size()) +
                                                    " has no unique atom "
                                                    "match for atom " +
                                                    std::to_string(i)));
            }

            operation.permutation[i] = static_cast<std::uint32_t>(best);
            used[best] = true;
        }

        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                operation.rotation[3 * row + column] =
                    matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column));
            }
        }

        out.operations.push_back(std::move(operation));
    }

    return out;
}

} // namespace qcx::driver::internal
