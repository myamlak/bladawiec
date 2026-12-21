#include "qcx/response/block_solver.hpp"

#include "qcx/response/refusals.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <vector>

namespace qcx::response {

namespace {

/// The absolute floor the preconditioner's diagonal is clamped to.
inline constexpr double kPreconditionerFloor = 1e-4;

/// The stagnation window: a column whose residual has not dropped tenfold over
/// this many iterations has its direction reset.
inline constexpr std::size_t kStagnationWindow = 20;

/// The most direction resets a column is allowed before the solve is refused.
inline constexpr std::size_t kMaxRestarts = 2;

// The dot product of two vectors.
double Dot(const std::vector<double>& left, const std::vector<double>& right) {
    double sum = 0.0;

    for (std::size_t entry = 0; entry < left.size(); ++entry)
    {
        sum += left[entry] * right[entry];
    }

    return sum;
}

// The Euclidean norm of a vector.
double Norm(const std::vector<double>& vector) {
    return std::sqrt(Dot(vector, vector));
}

// The inverse preconditioner diagonal with the absolute floor applied.
std::vector<double> InverseDiagonal(std::span<const double> diagonal) {
    std::vector<double> inverse(diagonal.size(), 0.0);

    for (std::size_t entry = 0; entry < diagonal.size(); ++entry)
    {
        double value = diagonal[entry];

        if (std::abs(value) < kPreconditionerFloor)
        {
            value = value >= 0.0 ? kPreconditionerFloor : -kPreconditionerFloor;
        }

        inverse[entry] = 1.0 / value;
    }

    return inverse;
}

// Adds one application's counters into the running work.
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

} // namespace

qcx::Result<BlockSolveResult> SolveBlock(const PairedResponseOperator& op,
                                         ResponseSymmetry symmetry,
                                         std::span<const std::vector<double>> rhs,
                                         const BlockSolveOptions& options) {
    if (!(options.residualTolerance > 0.0) || options.maxIterations == 0 || options.batchSize == 0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "block solver: the tolerance, iteration cap and batch "
                                          "size must all be positive"});
    }

    if (rhs.empty())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "block solver: the right-hand side list is empty"});
    }

    const std::size_t dimension = op.Space().Dimension();

    if (dimension == 0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "block solver: the rotation space is empty"});
    }

    for (std::size_t column = 0; column < rhs.size(); ++column)
    {
        if (rhs[column].size() != dimension)
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "block solver: right-hand side " +
                                                  std::to_string(column) +
                                                  " does not hold the space dimension"});
        }
    }

    auto diagonal = op.Diagonal(symmetry);

    if (!diagonal.has_value())
    {
        return std::unexpected(diagonal.error());
    }

    if (diagonal->size() != dimension)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "block solver: the operator's diagonal has the wrong "
                                          "size"});
    }

    const std::vector<double> inverseDiagonal = InverseDiagonal(*diagonal);

    BlockSolveResult result;
    result.solutions.assign(rhs.size(), std::vector<double>(dimension, 0.0));
    result.iterations.assign(rhs.size(), 0);
    result.residuals.assign(rhs.size(), 0.0);

    for (std::size_t start = 0; start < rhs.size(); start += options.batchSize)
    {
        const std::size_t count = std::min(options.batchSize, rhs.size() - start);

        std::vector<std::vector<double>> x(count, std::vector<double>(dimension, 0.0));
        std::vector<std::vector<double>> r(count);
        std::vector<std::vector<double>> p(count, std::vector<double>(dimension, 0.0));
        std::vector<double> rz(count, 0.0);
        std::vector<bool> active(count, true);
        std::vector<std::size_t> iterations(count, 0);
        std::vector<std::size_t> restarts(count, 0);
        std::vector<std::size_t> windowStart(count, 0);
        std::vector<double> windowNorm(count, 0.0);
        std::vector<double> finalResidual(count, 0.0);
        std::size_t activeCount = count;

        for (std::size_t column = 0; column < count; ++column)
        {
            r[column] = rhs[start + column];
            windowNorm[column] = Norm(r[column]);
            finalResidual[column] = windowNorm[column];

            if (finalResidual[column] <= options.residualTolerance)
            {
                active[column] = false;
                --activeCount;
                continue;
            }

            for (std::size_t entry = 0; entry < dimension; ++entry)
            {
                p[column][entry] = r[column][entry] * inverseDiagonal[entry];
            }

            rz[column] = Dot(r[column], p[column]);
        }

        for (std::size_t iteration = 1; iteration <= options.maxIterations && activeCount > 0;
             ++iteration)
        {
            std::vector<std::size_t> activeColumns;
            activeColumns.reserve(activeCount);
            std::vector<std::vector<double>> trial;
            trial.reserve(activeCount);

            for (std::size_t column = 0; column < count; ++column)
            {
                if (active[column])
                {
                    activeColumns.push_back(column);
                    trial.push_back(p[column]);
                }
            }

            std::vector<std::vector<double>> sigma(trial.size());
            auto applied = op.ApplyMany(symmetry, trial, sigma);

            if (!applied.has_value())
            {
                return std::unexpected(applied.error());
            }

            AccumulateWork(result.work, *applied);

            for (std::size_t slot = 0; slot < activeColumns.size(); ++slot)
            {
                const std::size_t column = activeColumns[slot];
                const double pAp = Dot(p[column], sigma[slot]);

                if (!(pAp > 0.0))
                {
                    return std::unexpected(qcx::Refuse(
                        refusal::kReferenceUnstable,
                        "block solver: the operator is not positive definite along a search "
                        "direction (p^T A p <= 0); the reference is unstable"));
                }

                const double alpha = rz[column] / pAp;

                for (std::size_t entry = 0; entry < dimension; ++entry)
                {
                    x[column][entry] += alpha * p[column][entry];
                    r[column][entry] -= alpha * sigma[slot][entry];
                }

                const double residualNorm = Norm(r[column]);
                finalResidual[column] = residualNorm;

                if (residualNorm <= options.residualTolerance)
                {
                    iterations[column] = iteration;
                    active[column] = false;
                    --activeCount;
                    continue;
                }

                std::vector<double> z(dimension, 0.0);

                for (std::size_t entry = 0; entry < dimension; ++entry)
                {
                    z[entry] = r[column][entry] * inverseDiagonal[entry];
                }

                const double rzNew = Dot(r[column], z);
                const double beta = rzNew / rz[column];

                for (std::size_t entry = 0; entry < dimension; ++entry)
                {
                    p[column][entry] = z[entry] + beta * p[column][entry];
                }

                rz[column] = rzNew;

                // Stagnation: a residual not reduced tenfold over the window
                // resets the direction; a third reset refuses the solve.
                if (iteration - windowStart[column] >= kStagnationWindow)
                {
                    if (residualNorm > 0.1 * windowNorm[column])
                    {
                        ++restarts[column];

                        if (restarts[column] > kMaxRestarts)
                        {
                            return std::unexpected(qcx::Refuse(
                                refusal::kCphfStagnated,
                                "block solver: column " + std::to_string(start + column) +
                                    " stopped reducing its residual after " +
                                    std::to_string(kMaxRestarts) + " direction resets"));
                        }

                        for (std::size_t entry = 0; entry < dimension; ++entry)
                        {
                            p[column][entry] = z[entry];
                        }

                        rz[column] = rzNew;
                    }

                    windowStart[column] = iteration;
                    windowNorm[column] = residualNorm;
                }
            }
        }

        if (activeCount > 0)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kCphfStagnated,
                "block solver: the column limit was reached before every column met the "
                "residual tolerance"));
        }

        for (std::size_t column = 0; column < count; ++column)
        {
            result.solutions[start + column] = std::move(x[column]);
            result.iterations[start + column] = iterations[column];
            result.residuals[start + column] = finalResidual[column];
        }
    }

    return result;
}

} // namespace qcx::response
