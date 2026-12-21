#include "qcx/response/eigen_solver.hpp"

#include "qcx/response/refusals.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace qcx::response {
namespace {

inline constexpr double kPreconditionerFloor = 1e-4;
inline constexpr double kOrthogonalizationFloor = 1e-10;

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
double Dot(const std::vector<double>& left, const std::vector<double>& right) {
    double sum = 0.0;

    for (std::size_t entry = 0; entry < left.size(); ++entry)
    {
        sum += left[entry] * right[entry];
    }

    return sum;
}

double Norm(const std::vector<double>& vector) {
    return std::sqrt(Dot(vector, vector));
}

void AccumulateWork(PairedApplyStats& total, const PairedApplyStats& added) {
    total.builderCalls += added.builderCalls;
    total.densities += added.densities;
    total.quartetPasses += added.quartetPasses;
    total.kernelCalls += added.kernelCalls;
    total.gridPasses += added.gridPasses;
    total.jk.densities += added.jk.densities;
    total.jk.parts += added.jk.parts;
    total.jk.candidateQuartets += added.jk.candidateQuartets;
    total.jk.partQuartets.insert(
        total.jk.partQuartets.end(), added.jk.partQuartets.begin(), added.jk.partQuartets.end());
    total.jk.unionQuartets += added.jk.unionQuartets;
    total.jk.quartetPasses += added.jk.quartetPasses;
    total.jk.quartetsEvaluated += added.jk.quartetsEvaluated;
    total.jk.batches += added.jk.batches;
    total.jk.blockVisits += added.jk.blockVisits;
    total.jk.certifiedLaneDemoted = total.jk.certifiedLaneDemoted || added.jk.certifiedLaneDemoted;
}

bool Orthonormalize(std::vector<double>& vector, const std::vector<std::vector<double>>& basis) {
    for (std::size_t pass = 0; pass < 2; ++pass)
    {
        for (const std::vector<double>& column : basis)
        {
            const double projection = Dot(vector, column);

            for (std::size_t entry = 0; entry < vector.size(); ++entry)
            {
                vector[entry] -= projection * column[entry];
            }
        }
    }

    const double norm = Norm(vector);

    if (!(norm > kOrthogonalizationFloor))
    {
        return false;
    }

    for (double& entry : vector)
    {
        entry /= norm;
    }

    return true;
}

} // namespace

qcx::Result<DavidsonResult> SolveLowestEigenpairs(const PairedResponseOperator& op,
                                                  ResponseSymmetry symmetry,
                                                  std::size_t numRoots,
                                                  const DavidsonOptions& options) {
    if (!(options.residualTolerance > 0.0) || options.maxIterations == 0 ||
        options.maxSubspace == 0 || options.initialGuessCount == 0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "davidson: the tolerance, iteration cap, subspace cap and guess count "
                       "must all be positive"});
    }

    if (numRoots == 0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "davidson: at least one eigenpair is required"});
    }

    const std::size_t dimension = op.Space().Dimension();

    if (dimension == 0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "davidson: the rotation space is empty"});
    }

    if (numRoots > dimension)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "davidson: the root count exceeds the rotation-space dimension"});
    }

    auto diagonal = op.Diagonal(symmetry);

    if (!diagonal.has_value())
    {
        return std::unexpected(diagonal.error());
    }

    if (diagonal->size() != dimension)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "davidson: the operator's diagonal has the wrong size"});
    }

    const std::size_t subspaceCap = std::max<std::size_t>(options.maxSubspace, numRoots + 2);
    const std::size_t requestedGuesses =
        std::min(dimension, std::min(subspaceCap, options.initialGuessCount));
    std::vector<std::size_t> order(dimension, 0);
    std::vector<double> diagonalValues = *diagonal;

    for (std::size_t entry = 0; entry < dimension; ++entry)
    {
        order[entry] = entry;
    }

    std::sort(order.begin(), order.end(), [&diagonalValues](std::size_t left, std::size_t right) {
        return diagonalValues[left] < diagonalValues[right];
    });

    std::size_t guessCount = std::min(requestedGuesses, dimension);

    // Complete the degenerate shell of the last selected diagonal entry.
    while (guessCount < dimension && guessCount < subspaceCap &&
           std::abs(diagonalValues[order[guessCount]] - diagonalValues[order[guessCount - 1]]) <=
               1e-12)
    {
        ++guessCount;
    }

    std::vector<std::vector<double>> basis;
    basis.reserve(subspaceCap);

    for (std::size_t guess = 0; guess < guessCount; ++guess)
    {
        std::vector<double> unit(dimension, 0.0);
        unit[order[guess]] = 1.0;
        basis.push_back(std::move(unit));
    }

    std::vector<std::vector<double>> images(basis.size(), std::vector<double>(dimension, 0.0));
    DavidsonResult result;
    {
        auto applied = op.ApplyMany(symmetry, basis, images);

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }

        AccumulateWork(result.work, *applied);
    }

    std::vector<double> lastEigenvalues(numRoots, 0.0);
    std::vector<std::vector<double>> lastEigenvectors(numRoots,
                                                      std::vector<double>(dimension, 0.0));

    for (std::size_t iteration = 1; iteration <= options.maxIterations; ++iteration)
    {
        const std::size_t subspace = basis.size();
        Eigen::MatrixXd projected = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(subspace),
                                                          static_cast<Eigen::Index>(subspace));

        for (std::size_t row = 0; row < subspace; ++row)
        {
            for (std::size_t column = 0; column <= row; ++column)
            {
                const double value = Dot(basis[column], images[row]);
                projected(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                    value;
                projected(static_cast<Eigen::Index>(column), static_cast<Eigen::Index>(row)) =
                    value;
            }
        }

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(projected);

        if (solver.info() != Eigen::Success)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "davidson: the projected eigenproblem did not diagonalize"});
        }

        const std::size_t roots = std::min(numRoots, subspace);
        std::vector<std::vector<double>> ritzVectors(subspace, std::vector<double>(dimension, 0.0));
        std::vector<std::vector<double>> ritzImages(subspace, std::vector<double>(dimension, 0.0));
        std::vector<double> ritzValues(roots, 0.0);
        std::vector<double> residuals(roots, 0.0);

        for (std::size_t column = 0; column < subspace; ++column)
        {
            for (std::size_t ritz = 0; ritz < subspace; ++ritz)
            {
                const double coefficient = solver.eigenvectors()(static_cast<Eigen::Index>(column),
                                                                 static_cast<Eigen::Index>(ritz));

                for (std::size_t entry = 0; entry < dimension; ++entry)
                {
                    ritzVectors[ritz][entry] += coefficient * basis[column][entry];
                    ritzImages[ritz][entry] += coefficient * images[column][entry];
                }
            }
        }

        for (std::size_t root = 0; root < roots; ++root)
        {
            ritzValues[root] = solver.eigenvalues()(static_cast<Eigen::Index>(root));
            double residualSquared = 0.0;

            for (std::size_t entry = 0; entry < dimension; ++entry)
            {
                const double residual =
                    ritzImages[root][entry] - ritzValues[root] * ritzVectors[root][entry];
                residualSquared += residual * residual;
            }

            residuals[root] = std::sqrt(residualSquared);
        }

        for (std::size_t root = 0; root < roots; ++root)
        {
            lastEigenvalues[root] = ritzValues[root];
            lastEigenvectors[root] = ritzVectors[root];
        }

        bool converged = roots == numRoots;

        for (std::size_t root = 0; root < roots; ++root)
        {
            const double threshold =
                options.residualTolerance * std::max(1.0, std::abs(ritzValues[root]));

            if (!(residuals[root] <= threshold))
            {
                converged = false;
            }
        }

        result.iterations = iteration;

        if (converged)
        {
            result.eigenvalues.assign(lastEigenvalues.begin(),
                                      lastEigenvalues.begin() +
                                          static_cast<std::ptrdiff_t>(numRoots));
            result.eigenvectors.assign(lastEigenvectors.begin(),
                                       lastEigenvectors.begin() +
                                           static_cast<std::ptrdiff_t>(numRoots));
            result.residuals = std::move(residuals);
            return result;
        }

        std::vector<std::vector<double>> corrections;
        corrections.reserve(roots);

        for (std::size_t root = 0; root < roots; ++root)
        {
            const double threshold =
                options.residualTolerance * std::max(1.0, std::abs(ritzValues[root]));

            if (residuals[root] <= threshold)
            {
                continue;
            }

            std::vector<double> correction(dimension, 0.0);

            for (std::size_t entry = 0; entry < dimension; ++entry)
            {
                const double residual =
                    ritzImages[root][entry] - ritzValues[root] * ritzVectors[root][entry];
                double denominator = diagonalValues[entry] - ritzValues[root];

                if (std::abs(denominator) < kPreconditionerFloor)
                {
                    denominator = denominator >= 0.0 ? kPreconditionerFloor : -kPreconditionerFloor;
                }

                correction[entry] = residual / denominator;
            }

            if (!Orthonormalize(correction, basis))
            {
                continue;
            }

            if (!corrections.empty() && !Orthonormalize(correction, corrections))
            {
                continue;
            }

            corrections.push_back(std::move(correction));
        }

        if (corrections.empty())
        {
            return std::unexpected(qcx::Refuse(
                refusal::kDavidsonNotConverged,
                "davidson: no new direction survived orthogonalization; the lowest-eigenvalue "
                "iteration stagnated before reaching the residual tolerance"));
        }

        if (basis.size() + corrections.size() > subspaceCap)
        {
            const std::size_t keep =
                std::min(subspace, std::max<std::size_t>(numRoots + 1, subspaceCap / 2));
            std::vector<std::vector<double>> keptBasis(
                ritzVectors.begin(), ritzVectors.begin() + static_cast<std::ptrdiff_t>(keep));
            std::vector<std::vector<double>> keptImages(
                ritzImages.begin(), ritzImages.begin() + static_cast<std::ptrdiff_t>(keep));
            basis = std::move(keptBasis);
            images = std::move(keptImages);

            std::vector<std::vector<double>> filtered;
            filtered.reserve(corrections.size());

            for (std::vector<double>& correction : corrections)
            {
                if (Orthonormalize(correction, basis) &&
                    (filtered.empty() || Orthonormalize(correction, filtered)))
                {
                    filtered.push_back(std::move(correction));
                }
            }

            corrections = std::move(filtered);

            if (corrections.empty())
            {
                return std::unexpected(qcx::Refuse(
                    refusal::kDavidsonNotConverged,
                    "davidson: the restart produced no new direction before the gain reached the "
                    "convergence tolerance"));
            }
        }

        std::vector<std::vector<double>> newImages(corrections.size(),
                                                   std::vector<double>(dimension, 0.0));
        auto applied = op.ApplyMany(symmetry, corrections, newImages);

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }

        AccumulateWork(result.work, *applied);

        for (std::size_t index = 0; index < corrections.size(); ++index)
        {
            basis.push_back(std::move(corrections[index]));
            images.push_back(std::move(newImages[index]));
        }
    }

    return std::unexpected(qcx::Refuse(
        refusal::kDavidsonNotConverged,
        "davidson: the lowest-eigenvalue iteration reached its budget without meeting the "
        "residual tolerance"));
}

} // namespace qcx::response
