#include "qcx/response/excitation_solver.hpp"

#include "qcx/response/refusals.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace qcx::response {
namespace {

inline constexpr double kPreconditionerFloor = 1e-4;
inline constexpr double kOrthogonalizationFloor = 1e-10;
inline constexpr double kDegenerateDiagonalTolerance = 1e-10;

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

// Two passes of modified Gram-Schmidt against one or two lists of orthonormal
// vectors, with a normalisation after pass; a pass whose residual norm is at or
// below the floor drops the vector. Projecting against both lists inside each
// pass (rather than one list after the other, normalising in between) keeps
// the result orthogonal to the first list when it is nearly dependent on the
// second.
bool Orthonormalize(std::vector<double>& vector,
                    const std::vector<std::vector<double>>& first,
                    const std::vector<std::vector<double>>* second = nullptr) {
    for (std::size_t pass = 0; pass < 2; ++pass)
    {
        for (const std::vector<double>& column : first)
        {
            const double projection = Dot(vector, column);

            for (std::size_t entry = 0; entry < vector.size(); ++entry)
            {
                vector[entry] -= projection * column[entry];
            }
        }

        if (second != nullptr)
        {
            for (const std::vector<double>& column : *second)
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
    }

    return true;
}

} // namespace

qcx::Result<ExcitationResult> SolveExcitations(const PairedResponseOperator& op,
                                               ExcitationMethod method,
                                               const ExcitationOptions& options) {
    if (method != ExcitationMethod::kTda)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "excitation solver: only the Tamm-Dancoff method is "
                                          "served"});
    }

    if (!(options.residualTolerance > 0.0) || !(options.energyTolerance >= 0.0) ||
        options.maxIterations == 0 || options.maxSubspace == 0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "excitation solver: the residual tolerance, iteration cap and subspace "
                       "cap must be positive and the energy tolerance non-negative"});
    }

    if (options.roots == 0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "excitation solver: at least one root is required"});
    }

    const std::size_t dimension = op.Space().Dimension();

    if (dimension == 0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "excitation solver: the rotation space is empty"});
    }

    if (options.roots > dimension)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "excitation solver: the root count exceeds the "
                                          "rotation-space dimension"});
    }

    constexpr ResponseSymmetry kSymmetry = ResponseSymmetry::kTamm;
    auto diagonal = op.Diagonal(kSymmetry);

    if (!diagonal.has_value())
    {
        return std::unexpected(diagonal.error());
    }

    if (diagonal->size() != dimension)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "excitation solver: the operator's diagonal has the "
                                          "wrong size"});
    }

    std::vector<double> diagonalValues = *diagonal;
    std::vector<std::size_t> order(dimension, 0);

    for (std::size_t entry = 0; entry < dimension; ++entry)
    {
        order[entry] = entry;
    }

    std::sort(order.begin(), order.end(), [&diagonalValues](std::size_t left, std::size_t right) {
        return diagonalValues[left] < diagonalValues[right];
    });

    // The guess set: max(2n, n + 8) unit vectors on the lowest diagonal
    // entries, completed over every degenerate diagonal shell of the last
    // selected entry.
    const std::size_t requestedGuesses =
        std::max(std::size_t{2} * options.roots, options.roots + 8);
    std::size_t guessCount = std::min(dimension, requestedGuesses);

    while (guessCount < dimension &&
           std::abs(diagonalValues[order[guessCount]] - diagonalValues[order[guessCount - 1]]) <=
               kDegenerateDiagonalTolerance)
    {
        ++guessCount;
    }

    const std::size_t subspaceCap = std::max({options.maxSubspace,
                                              guessCount + options.roots,
                                              std::size_t{2} * options.roots + options.guardRoots});

    std::vector<std::vector<double>> basis;
    basis.reserve(subspaceCap);

    for (std::size_t guess = 0; guess < guessCount; ++guess)
    {
        std::vector<double> unit(dimension, 0.0);
        unit[order[guess]] = 1.0;
        basis.push_back(std::move(unit));
    }

    std::vector<std::vector<double>> images(basis.size(), std::vector<double>(dimension, 0.0));
    ExcitationResult result;
    result.guesses = guessCount;
    {
        auto applied = op.ApplyMany(kSymmetry, basis, images);

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }

        AccumulateWork(result.work, *applied);
    }

    std::vector<double> previousValues;
    bool havePrevious = false;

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
                           "excitation solver: the projected eigenproblem did not diagonalize"});
        }

        if (solver.eigenvalues()(0) < 0.0)
        {
            std::ostringstream value;
            value << std::scientific << solver.eigenvalues()(0);
            return std::unexpected(qcx::Refuse(
                refusal::kReferenceUnstable,
                "excitation solver: the Tamm-Dancoff operator has a negative Ritz value " +
                    value.str() +
                    " in the subspace, so the reference is unstable; run the stability "
                    "analysis on it rather than reading a negative excitation energy"));
        }

        const std::size_t keepCount = std::min(subspace, options.roots + options.guardRoots);
        std::vector<std::vector<double>> ritzVectors(keepCount,
                                                     std::vector<double>(dimension, 0.0));
        std::vector<std::vector<double>> ritzImages(keepCount, std::vector<double>(dimension, 0.0));
        std::vector<double> ritzValues(options.roots, 0.0);
        std::vector<double> residuals(options.roots, 0.0);

        for (std::size_t column = 0; column < subspace; ++column)
        {
            for (std::size_t ritz = 0; ritz < keepCount; ++ritz)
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

        for (std::size_t root = 0; root < options.roots; ++root)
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

        bool residualConverged = true;
        bool energyConverged = havePrevious;

        for (std::size_t root = 0; root < options.roots; ++root)
        {
            if (!(residuals[root] <= options.residualTolerance))
            {
                residualConverged = false;
            }

            if (havePrevious &&
                std::abs(ritzValues[root] - previousValues[root]) > options.energyTolerance)
            {
                energyConverged = false;
            }
        }

        result.iterations = iteration;

        if (residualConverged && energyConverged)
        {
            result.states.reserve(options.roots);

            for (std::size_t root = 0; root < options.roots; ++root)
            {
                ExcitedState state;
                state.energy = ritzValues[root];
                state.x = ritzVectors[root];
                state.residual = residuals[root];
                result.states.push_back(std::move(state));
            }

            return result;
        }

        previousValues = ritzValues;
        havePrevious = true;

        std::vector<std::vector<double>> corrections;
        corrections.reserve(options.roots);

        for (std::size_t root = 0; root < options.roots; ++root)
        {
            if (residuals[root] <= options.residualTolerance)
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

            if (!Orthonormalize(correction, basis, &corrections))
            {
                ++result.droppedVectors;
                continue;
            }

            corrections.push_back(std::move(correction));
        }

        if (corrections.empty())
        {
            if (residualConverged)
            {
                // Every root meets the residual criterion; only the energy
                // change still has to be measured on the next (unchanged)
                // subspace.
                continue;
            }

            return std::unexpected(qcx::Refuse(
                refusal::kExcitationNotConverged,
                "excitation solver: no correction direction survived orthogonalisation; the "
                "iteration stagnated before reaching the residual tolerance"));
        }

        if (basis.size() + corrections.size() > subspaceCap)
        {
            const std::size_t keep = std::min(subspace, options.roots + options.guardRoots);
            basis.assign(ritzVectors.begin(),
                         ritzVectors.begin() + static_cast<std::ptrdiff_t>(keep));
            images.assign(ritzImages.begin(),
                          ritzImages.begin() + static_cast<std::ptrdiff_t>(keep));

            std::vector<std::vector<double>> filtered;
            filtered.reserve(corrections.size());

            for (std::vector<double>& correction : corrections)
            {
                if (!Orthonormalize(correction, basis, &filtered))
                {
                    ++result.droppedVectors;
                    continue;
                }

                filtered.push_back(std::move(correction));
            }

            corrections = std::move(filtered);

            if (corrections.empty())
            {
                return std::unexpected(qcx::Refuse(
                    refusal::kExcitationNotConverged,
                    "excitation solver: the restart produced no new direction before the "
                    "residual tolerance was reached"));
            }
        }

        // The subspace can never hold more than the rotation-space dimension;
        // capping it here keeps a numerically dependent vector (an orthogonal
        // residual just above the drop floor once the span is full) out of
        // the basis, where it would create a spurious roundoff-sized Ritz
        // value.
        if (basis.size() + corrections.size() > dimension)
        {
            const std::size_t allowed = dimension - basis.size();
            result.droppedVectors += corrections.size() - allowed;
            corrections.resize(allowed);

            if (corrections.empty())
            {
                if (residualConverged)
                {
                    continue;
                }

                return std::unexpected(
                    qcx::Refuse(refusal::kExcitationNotConverged,
                                "excitation solver: the subspace spans the rotation space but the "
                                "residual tolerance is not met"));
            }
        }

        std::vector<std::vector<double>> newImages(corrections.size(),
                                                   std::vector<double>(dimension, 0.0));
        auto applied = op.ApplyMany(kSymmetry, corrections, newImages);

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

    return std::unexpected(qcx::Refuse(refusal::kExcitationNotConverged,
                                       "excitation solver: the iteration reached its budget of " +
                                           std::to_string(options.maxIterations) +
                                           " without meeting the residual and energy tolerances"));
}

} // namespace qcx::response
