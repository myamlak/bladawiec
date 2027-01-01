#include "qcx/grid/xc_symmetry.hpp"

#include <Eigen/QR>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <string>
#include <utility>

namespace qcx::grid {

namespace {

// An orbital set is closed under an operation when the images are reproduced to
// this accuracy, in the units of the coefficients.
constexpr double kOrbitalClosureTolerance = 1e-6;

using Operation = std::array<double, 9>;

bool IsActionOnFunctions(const XcSymmetry& symmetry, std::size_t functionCount) {
    const std::size_t order = symmetry.operations.operations.size();

    if (symmetry.permutation.size() != order || symmetry.sign.size() != order)
    {
        return false;
    }

    for (std::size_t g = 0; g < order; ++g)
    {
        if (symmetry.permutation[g].size() != functionCount ||
            symmetry.sign[g].size() != functionCount)
        {
            return false;
        }

        std::vector<bool> reached(functionCount, false);

        for (std::size_t i = 0; i < functionCount; ++i)
        {
            const std::size_t image = symmetry.permutation[g][i];

            if (image >= functionCount || reached[image] || std::abs(symmetry.sign[g][i]) != 1)
            {
                return false;
            }

            reached[image] = true;
        }
    }

    return true;
}

// The atom at the image of each atom, or nullopt when there is none.
std::optional<std::vector<std::size_t>> AtomImages(const excgrid::Geometry& geometry,
                                                   const Operation& operation,
                                                   const excgrid::GridSymmetry& symmetry) {
    std::vector<std::size_t> images;
    images.reserve(geometry.atoms.size());

    for (const auto& atom : geometry.atoms)
    {
        std::array<double, 3> image = symmetry.center;

        for (std::size_t row = 0; row < 3; ++row)
        {
            for (std::size_t column = 0; column < 3; ++column)
            {
                image[row] +=
                    operation[3 * row + column] * (atom.position[column] - symmetry.center[column]);
            }
        }

        const auto found = std::ranges::find_if(geometry.atoms, [&](const auto& other) {
            return other.atomicNumber == atom.atomicNumber &&
                   std::hypot(other.position[0] - image[0],
                              other.position[1] - image[1],
                              other.position[2] - image[2]) <= symmetry.tolerance;
        });

        if (found == geometry.atoms.end())
        {
            return std::nullopt;
        }

        images.push_back(static_cast<std::size_t>(found - geometry.atoms.begin()));
    }

    return images;
}

Eigen::Matrix3d AsMatrix(const Operation& operation) {
    return Eigen::Map<const Eigen::Matrix<double, 3, 3, Eigen::RowMajor>>(operation.data());
}

} // namespace

qcx::Result<SymmetryAverage> SymmetryAverage::Create(const XcSymmetry& symmetry,
                                                     const excgrid::Geometry& geometry,
                                                     std::size_t functionCount) {
    if (!IsActionOnFunctions(symmetry, functionCount))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "SymmetryAverage::Create: the symmetry needs one permutation and one sign "
                       "vector over the basis functions for each operation"});
    }

    SymmetryAverage average;

    for (std::size_t g = 0; g < symmetry.operations.operations.size(); ++g)
    {
        auto images = AtomImages(geometry, symmetry.operations.operations[g], symmetry.operations);

        if (!images.has_value())
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "SymmetryAverage::Create: operation " + std::to_string(g) +
                               " moves an atom to a place without an equal atom"});
        }

        average._atomImage.push_back(std::move(*images));
    }

    average._symmetry = symmetry;
    return average;
}

bool SymmetryAverage::IsInvariant(const Eigen::MatrixXd& matrix, double tolerance) const {
    if (Order() == 0)
    {
        return true;
    }

    const std::size_t n = _symmetry.permutation.front().size();

    if (static_cast<std::size_t>(matrix.rows()) != n ||
        static_cast<std::size_t>(matrix.cols()) != n)
    {
        return false;
    }

    const double scale = n == 0 ? 1.0 : std::max(1.0, matrix.cwiseAbs().maxCoeff());

    for (std::size_t g = 0; g < Order(); ++g)
    {
        const std::vector<std::size_t>& permutation = _symmetry.permutation[g];
        const std::vector<int>& sign = _symmetry.sign[g];

        for (std::size_t column = 0; column < n; ++column)
        {
            for (std::size_t row = 0; row < n; ++row)
            {
                const double image = sign[row] * sign[column] *
                                     matrix(static_cast<Eigen::Index>(permutation[row]),
                                            static_cast<Eigen::Index>(permutation[column]));
                const double value =
                    matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column));

                if (!(std::abs(image - value) <= tolerance * scale))
                {
                    return false;
                }
            }
        }
    }

    return true;
}

void SymmetryAverage::Matrix(Eigen::MatrixXd& matrix) const {
    if (Order() != 0)
    {
        matrix = Project(matrix, std::vector<int>(Order(), 1));
    }
}

void SymmetryAverage::Gradient(Eigen::VectorXd& gradient) const {
    if (Order() == 0)
    {
        return;
    }

    Eigen::VectorXd sum = Eigen::VectorXd::Zero(gradient.size());

    for (std::size_t g = 0; g < Order(); ++g)
    {
        const Eigen::Matrix3d back = AsMatrix(_symmetry.operations.operations[g]).transpose();

        for (std::size_t atom = 0; atom < _atomImage[g].size(); ++atom)
        {
            sum.segment<3>(static_cast<Eigen::Index>(3 * atom)) +=
                back * gradient.segment<3>(static_cast<Eigen::Index>(3 * _atomImage[g][atom]));
        }
    }

    gradient = sum / static_cast<double>(Order());
}

void SymmetryAverage::Hessian(Eigen::MatrixXd& hessian) const {
    if (Order() == 0)
    {
        return;
    }

    Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(hessian.rows(), hessian.cols());

    for (std::size_t g = 0; g < Order(); ++g)
    {
        const Eigen::Matrix3d operation = AsMatrix(_symmetry.operations.operations[g]);
        const std::vector<std::size_t>& image = _atomImage[g];

        for (std::size_t row = 0; row < image.size(); ++row)
        {
            for (std::size_t column = 0; column < image.size(); ++column)
            {
                sum.block<3, 3>(static_cast<Eigen::Index>(3 * row),
                                static_cast<Eigen::Index>(3 * column)) +=
                    operation.transpose() *
                    hessian.block<3, 3>(static_cast<Eigen::Index>(3 * image[row]),
                                        static_cast<Eigen::Index>(3 * image[column])) *
                    operation;
            }
        }
    }

    // The two triangles are sums of the same terms in another order.
    hessian = (sum + sum.transpose()) / (2.0 * static_cast<double>(Order()));
}

void SymmetryAverage::OrbitalDerivatives(std::vector<Eigen::MatrixXd>& derivatives,
                                         const std::vector<Eigen::MatrixXd>& rowActions,
                                         const std::vector<Eigen::MatrixXd>& columnActions) const {
    if (Order() == 0 || derivatives.empty())
    {
        return;
    }

    std::vector<Eigen::MatrixXd> sum(
        derivatives.size(),
        Eigen::MatrixXd::Zero(derivatives.front().rows(), derivatives.front().cols()));

    for (std::size_t g = 0; g < Order(); ++g)
    {
        const Eigen::Matrix3d operation = AsMatrix(_symmetry.operations.operations[g]);

        for (std::size_t atom = 0; atom < _atomImage[g].size(); ++atom)
        {
            const std::size_t image = 3 * _atomImage[g][atom];

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const Eigen::Index column = static_cast<Eigen::Index>(axis);
                const Eigen::MatrixXd moved = operation(0, column) * derivatives[image] +
                                              operation(1, column) * derivatives[image + 1] +
                                              operation(2, column) * derivatives[image + 2];
                sum[3 * atom + axis].noalias() +=
                    rowActions[g].transpose() * moved * columnActions[g];
            }
        }
    }

    for (std::size_t coordinate = 0; coordinate < derivatives.size(); ++coordinate)
    {
        derivatives[coordinate] = sum[coordinate] / static_cast<double>(Order());
    }
}

std::optional<std::vector<Eigen::MatrixXd>> SymmetryAverage::InOrbitals(
    const Eigen::MatrixXd& coefficients) const {
    std::vector<Eigen::MatrixXd> actions;

    if (Order() == 0)
    {
        return actions;
    }

    const Eigen::ColPivHouseholderQR<Eigen::MatrixXd> solver(coefficients);

    for (std::size_t g = 0; g < Order(); ++g)
    {
        Eigen::MatrixXd images(coefficients.rows(), coefficients.cols());

        for (Eigen::Index row = 0; row < coefficients.rows(); ++row)
        {
            const std::size_t function = static_cast<std::size_t>(row);
            images.row(static_cast<Eigen::Index>(_symmetry.permutation[g][function])) =
                _symmetry.sign[g][function] * coefficients.row(row);
        }

        Eigen::MatrixXd action = solver.solve(images);

        if (images.size() != 0 &&
            !((coefficients * action - images).cwiseAbs().maxCoeff() <= kOrbitalClosureTolerance))
        {
            return std::nullopt;
        }

        actions.push_back(std::move(action));
    }

    return actions;
}

std::vector<std::vector<int>> SymmetryAverage::SignRepresentations() const {
    const std::size_t order = Order();

    if (order == 0)
    {
        return {};
    }

    // The product table, from the matrices in space.
    std::vector<Eigen::Matrix3d> matrices;
    matrices.reserve(_symmetry.operations.operations.size());

    for (const Operation& operation : _symmetry.operations.operations)
    {
        matrices.push_back(AsMatrix(operation));
    }

    const auto find = [&](const Eigen::Matrix3d& matrix) {
        const auto found = std::ranges::find_if(matrices, [&](const Eigen::Matrix3d& other) {
            return (other - matrix).cwiseAbs().maxCoeff() < 1e-3;
        });
        return static_cast<std::size_t>(found - matrices.begin());
    };

    const std::size_t identity = find(Eigen::Matrix3d::Identity());
    // Each operation as the set of generators that multiply to it, one bit each.
    std::vector<std::optional<unsigned>> word(order);

    if (identity == order)
    {
        return {};
    }

    word[identity] = 0U;
    unsigned generatorCount = 0;

    for (std::size_t g = 0; g < order; ++g)
    {
        if (find(matrices[g] * matrices[g]) != identity)
        {
            return {};
        }

        if (word[g].has_value())
        {
            continue;
        }

        const std::vector<std::optional<unsigned>> known = word;

        for (std::size_t h = 0; h < order; ++h)
        {
            if (known[h].has_value())
            {
                const std::size_t product = find(matrices[g] * matrices[h]);

                if (product == order)
                {
                    return {};
                }

                word[product] = *known[h] | (1U << generatorCount);
            }
        }

        ++generatorCount;
    }

    std::vector<std::vector<int>> representations;

    for (unsigned negative = 0; negative < (1U << generatorCount); ++negative)
    {
        std::vector<int> characters(order);

        for (std::size_t g = 0; g < order; ++g)
        {
            characters[g] = std::popcount(*word[g] & negative) % 2 == 0 ? 1 : -1;
        }

        representations.push_back(std::move(characters));
    }

    return representations;
}

Eigen::MatrixXd SymmetryAverage::Project(const Eigen::MatrixXd& matrix,
                                         const std::vector<int>& characters) const {
    Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(matrix.rows(), matrix.cols());

    for (std::size_t g = 0; g < Order(); ++g)
    {
        const std::vector<std::size_t>& permutation = _symmetry.permutation[g];
        const std::vector<int>& sign = _symmetry.sign[g];

        for (std::size_t column = 0; column < permutation.size(); ++column)
        {
            const double columnSign = characters[g] * sign[column];
            const Eigen::Index imageColumn = static_cast<Eigen::Index>(permutation[column]);

            for (std::size_t row = 0; row < permutation.size(); ++row)
            {
                sum(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) +=
                    columnSign * sign[row] *
                    matrix(static_cast<Eigen::Index>(permutation[row]), imageColumn);
            }
        }
    }

    return sum / static_cast<double>(Order());
}

} // namespace qcx::grid
