#include "qcx/response/excitation_solver.hpp"

#include "qcx/response/refusals.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace qcx::response {
namespace {

inline constexpr double kPreconditionerFloor = 1e-4;
inline constexpr double kOrthogonalizationFloor = 1e-10;
inline constexpr double kDegenerateDiagonalTolerance = 1e-10;

// The configured root count extended over the degenerate set cut by it:
// adjacent roots whose values differ by at most the tolerance belong to one
// set, and a set is returned whole.
std::size_t RequiredRootCount(const Eigen::VectorXd& values,
                              std::size_t requested,
                              double tolerance) {
    std::size_t count = requested;
    const auto size = static_cast<std::size_t>(values.size());

    while (count < size && std::abs(values(static_cast<Eigen::Index>(count)) -
                                    values(static_cast<Eigen::Index>(count - 1))) <= tolerance)
    {
        ++count;
    }

    return count;
}

std::size_t RequiredRootCount(const std::vector<double>& values,
                              std::size_t requested,
                              double tolerance) {
    std::size_t count = requested;

    while (count < values.size() && std::abs(values[count] - values[count - 1]) <= tolerance)
    {
        ++count;
    }

    return count;
}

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

qcx::Result<ExcitationResult> SolveRpa(const PairedResponseOperator& op,
                                       const ExcitationOptions& options);

} // namespace

qcx::Result<ExcitationResult> SolveExcitations(const PairedResponseOperator& op,
                                               ExcitationMethod method,
                                               const ExcitationOptions& options) {
    if (method == ExcitationMethod::kRpa)
    {
        return SolveRpa(op, options);
    }

    if (method != ExcitationMethod::kTda)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "excitation solver: unknown excitation method"});
    }

    if (!(options.residualTolerance > 0.0) || !(options.energyTolerance >= 0.0) ||
        !(options.degenerateTolerance >= 0.0) || options.maxIterations == 0 ||
        options.maxSubspace == 0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "excitation solver: the residual tolerance, iteration cap and subspace "
                       "cap must be positive and the energy and degeneracy tolerances "
                       "non-negative"});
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

        const std::size_t requiredRoots =
            RequiredRootCount(solver.eigenvalues(), options.roots, options.degenerateTolerance);
        const std::size_t keepCount =
            std::min(subspace, std::max(options.roots + options.guardRoots, requiredRoots));
        std::vector<std::vector<double>> ritzVectors(keepCount,
                                                     std::vector<double>(dimension, 0.0));
        std::vector<std::vector<double>> ritzImages(keepCount, std::vector<double>(dimension, 0.0));
        std::vector<double> ritzValues(requiredRoots, 0.0);
        std::vector<double> residuals(requiredRoots, 0.0);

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

        for (std::size_t root = 0; root < requiredRoots; ++root)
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
        bool energyConverged = havePrevious && previousValues.size() >= requiredRoots;

        for (std::size_t root = 0; root < requiredRoots; ++root)
        {
            if (!(residuals[root] <= options.residualTolerance))
            {
                residualConverged = false;
            }

            if (energyConverged &&
                std::abs(ritzValues[root] - previousValues[root]) > options.energyTolerance)
            {
                energyConverged = false;
            }
        }

        result.iterations = iteration;

        if (residualConverged && energyConverged)
        {
            result.states.reserve(requiredRoots);

            for (std::size_t root = 0; root < requiredRoots; ++root)
            {
                ExcitedState state;
                state.energy = ritzValues[root];
                state.x = ritzVectors[root];
                state.residual = residuals[root];
                result.states.push_back(std::move(state));
            }

            result.requestedRoots = options.roots;
            result.returnedRoots = result.states.size();
            result.completedDegenerateRoots = result.returnedRoots - options.roots;
            return result;
        }

        previousValues = ritzValues;
        havePrevious = true;

        std::vector<std::vector<double>> corrections;
        corrections.reserve(requiredRoots);

        for (std::size_t root = 0; root < requiredRoots; ++root)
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
            const std::size_t keep =
                std::min(subspace, std::max(options.roots + options.guardRoots, requiredRoots));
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

namespace {

std::vector<double> CombineVectors(const std::vector<std::vector<double>>& basis,
                                   const Eigen::VectorXd& coefficients,
                                   std::size_t dimension) {
    std::vector<double> result(dimension, 0.0);

    for (std::size_t column = 0; column < basis.size(); ++column)
    {
        const double coefficient = coefficients(static_cast<Eigen::Index>(column));

        if (coefficient == 0.0)
        {
            continue;
        }

        for (std::size_t entry = 0; entry < dimension; ++entry)
        {
            result[entry] += coefficient * basis[column][entry];
        }
    }

    return result;
}

qcx::Result<Eigen::MatrixXd> InverseSquareRoot(const Eigen::MatrixXd& matrix, const char* label) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(matrix);

    if (solver.info() != Eigen::Success)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "excitation solver: the projected RPA matrix did not "
                                          "diagonalize"});
    }

    if (!(solver.eigenvalues()(0) > 0.0))
    {
        std::ostringstream value;
        value << std::scientific << solver.eigenvalues()(0);
        return std::unexpected(qcx::Refuse(
            refusal::kReferenceUnstable,
            std::string("excitation solver: the projected ") + label +
                " matrix is not positive definite (lowest eigenvalue " + value.str() +
                "), so the reference is unstable; run the stability analysis on it rather than "
                "reading an excitation energy"));
    }

    const Eigen::VectorXd inverseRoots = solver.eigenvalues().array().inverse().sqrt().matrix();
    const Eigen::MatrixXd inverseSquareRoot =
        solver.eigenvectors() * inverseRoots.asDiagonal() * solver.eigenvectors().transpose();
    return inverseSquareRoot;
}

qcx::Result<ExcitationResult> SolveRpa(const PairedResponseOperator& op,
                                       const ExcitationOptions& options) {
    if (!(options.residualTolerance > 0.0) || !(options.energyTolerance >= 0.0) ||
        !(options.degenerateTolerance >= 0.0) || options.maxIterations == 0 ||
        options.maxSubspace == 0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "excitation solver: the residual tolerance, iteration cap and subspace "
                       "cap must be positive and the energy and degeneracy tolerances "
                       "non-negative"});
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

    auto diagonal = op.Diagonal(ResponseSymmetry::kTamm);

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

    const std::vector<double> diagonalValues = *diagonal;
    std::vector<std::size_t> order(dimension, 0);

    for (std::size_t entry = 0; entry < dimension; ++entry)
    {
        order[entry] = entry;
    }

    std::sort(order.begin(), order.end(), [&diagonalValues](std::size_t left, std::size_t right) {
        return diagonalValues[left] < diagonalValues[right];
    });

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

    std::vector<std::vector<double>> pBasis;
    std::vector<std::vector<double>> mBasis;
    pBasis.reserve(subspaceCap);
    mBasis.reserve(subspaceCap);

    for (std::size_t guess = 0; guess < guessCount; ++guess)
    {
        std::vector<double> unit(dimension, 0.0);
        unit[order[guess]] = 1.0;
        pBasis.push_back(unit);
        mBasis.push_back(std::move(unit));
    }

    std::vector<std::vector<double>> pImages(guessCount, std::vector<double>(dimension, 0.0));
    std::vector<std::vector<double>> mImages(guessCount, std::vector<double>(dimension, 0.0));
    ExcitationResult result;
    result.guesses = guessCount;
    {
        auto applied = op.ApplyPairMany(pBasis, pImages, mBasis, mImages);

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
        if (pBasis.size() < options.roots || mBasis.size() < options.roots)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kExcitationNotConverged,
                "excitation solver: the RPA trial subspace holds fewer vectors than the root "
                "count"));
        }

        const std::size_t pSize = pBasis.size();
        const std::size_t mSize = mBasis.size();
        Eigen::MatrixXd gPlus(static_cast<Eigen::Index>(pSize), static_cast<Eigen::Index>(pSize));
        Eigen::MatrixXd gMinus(static_cast<Eigen::Index>(mSize), static_cast<Eigen::Index>(mSize));
        Eigen::MatrixXd overlap(static_cast<Eigen::Index>(pSize), static_cast<Eigen::Index>(mSize));

        for (std::size_t row = 0; row < pSize; ++row)
        {
            for (std::size_t column = 0; column < pSize; ++column)
            {
                gPlus(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                    Dot(pBasis[row], pImages[column]);
            }
        }

        for (std::size_t row = 0; row < mSize; ++row)
        {
            for (std::size_t column = 0; column < mSize; ++column)
            {
                gMinus(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                    Dot(mBasis[row], mImages[column]);
            }
        }

        for (std::size_t row = 0; row < pSize; ++row)
        {
            for (std::size_t column = 0; column < mSize; ++column)
            {
                overlap(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                    Dot(pBasis[row], mBasis[column]);
            }
        }

        gPlus = 0.5 * (gPlus + gPlus.transpose());
        gMinus = 0.5 * (gMinus + gMinus.transpose());

        auto invSqrtPlus = InverseSquareRoot(gPlus, "(A + B)");

        if (!invSqrtPlus.has_value())
        {
            return std::unexpected(invSqrtPlus.error());
        }

        auto invSqrtMinus = InverseSquareRoot(gMinus, "(A - B)");

        if (!invSqrtMinus.has_value())
        {
            return std::unexpected(invSqrtMinus.error());
        }

        const Eigen::MatrixXd projected = *invSqrtPlus * overlap * *invSqrtMinus;
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(projected, Eigen::ComputeFullU | Eigen::ComputeFullV);
        const Eigen::VectorXd singular = svd.singularValues();
        std::vector<std::size_t> singularOrder(static_cast<std::size_t>(singular.size()), 0);

        for (std::size_t entry = 0; entry < singularOrder.size(); ++entry)
        {
            singularOrder[entry] = entry;
        }

        std::stable_sort(singularOrder.begin(),
                         singularOrder.end(),
                         [&singular](std::size_t left, std::size_t right) {
                             return singular(static_cast<Eigen::Index>(left)) >
                                    singular(static_cast<Eigen::Index>(right));
                         });

        const std::size_t available = std::min({pSize, mSize, singularOrder.size()});
        std::vector<double> projectedValues(available, 0.0);

        for (std::size_t ritz = 0; ritz < available; ++ritz)
        {
            const double sigma = singular(static_cast<Eigen::Index>(singularOrder[ritz]));
            projectedValues[ritz] =
                sigma > 0.0 ? 1.0 / sigma : std::numeric_limits<double>::infinity();
        }

        const std::size_t requiredRoots =
            RequiredRootCount(projectedValues, options.roots, options.degenerateTolerance);
        const std::size_t keepCount =
            std::min(available, std::max(options.roots + options.guardRoots, requiredRoots));
        std::vector<std::vector<double>> ritzP(keepCount);
        std::vector<std::vector<double>> ritzM(keepCount);
        std::vector<std::vector<double>> ritzPImages(keepCount);
        std::vector<std::vector<double>> ritzMImages(keepCount);
        std::vector<double> ritzValues(keepCount, 0.0);

        for (std::size_t ritz = 0; ritz < keepCount; ++ritz)
        {
            const std::size_t source = singularOrder[ritz];
            const double sigma = singular(static_cast<Eigen::Index>(source));

            if (!(sigma > 0.0))
            {
                return std::unexpected(qcx::Refuse(
                    refusal::kExcitationNotConverged,
                    "excitation solver: the projected RPA matrix has a zero singular value"));
            }

            ritzValues[ritz] = 1.0 / sigma;
            const Eigen::VectorXd aCoefficients =
                *invSqrtPlus * svd.matrixU().col(static_cast<Eigen::Index>(source));
            const Eigen::VectorXd bCoefficients =
                *invSqrtMinus * svd.matrixV().col(static_cast<Eigen::Index>(source));
            ritzP[ritz] = CombineVectors(pBasis, aCoefficients, dimension);
            ritzPImages[ritz] = CombineVectors(pImages, aCoefficients, dimension);
            ritzM[ritz] = CombineVectors(mBasis, bCoefficients, dimension);
            ritzMImages[ritz] = CombineVectors(mImages, bCoefficients, dimension);
        }

        std::vector<std::vector<double>> residualP(requiredRoots);
        std::vector<std::vector<double>> residualM(requiredRoots);
        std::vector<double> residuals(requiredRoots, 0.0);
        bool residualConverged = true;
        bool energyConverged = havePrevious && previousValues.size() >= requiredRoots;

        for (std::size_t root = 0; root < requiredRoots; ++root)
        {
            residualP[root].resize(dimension, 0.0);
            residualM[root].resize(dimension, 0.0);
            double squaredP = 0.0;
            double squaredM = 0.0;
            const double omega = ritzValues[root];

            for (std::size_t entry = 0; entry < dimension; ++entry)
            {
                const double plusResidual = ritzPImages[root][entry] - omega * ritzM[root][entry];
                const double minusResidual = ritzMImages[root][entry] - omega * ritzP[root][entry];
                residualP[root][entry] = plusResidual;
                residualM[root][entry] = minusResidual;
                squaredP += plusResidual * plusResidual;
                squaredM += minusResidual * minusResidual;
            }

            residuals[root] = std::sqrt(0.5 * omega * (squaredP + squaredM));

            if (!(residuals[root] <= options.residualTolerance))
            {
                residualConverged = false;
            }

            if (energyConverged && std::abs(omega - previousValues[root]) > options.energyTolerance)
            {
                energyConverged = false;
            }
        }

        result.iterations = iteration;

        if (residualConverged && energyConverged)
        {
            result.states.reserve(requiredRoots);

            for (std::size_t root = 0; root < requiredRoots; ++root)
            {
                ExcitedState state;
                state.energy = ritzValues[root];
                const double scale = 0.5 * std::sqrt(ritzValues[root]);
                state.x.resize(dimension, 0.0);
                state.y.resize(dimension, 0.0);

                for (std::size_t entry = 0; entry < dimension; ++entry)
                {
                    state.x[entry] = scale * (ritzP[root][entry] + ritzM[root][entry]);
                    state.y[entry] = scale * (ritzP[root][entry] - ritzM[root][entry]);
                }

                state.residual = residuals[root];
                result.states.push_back(std::move(state));
            }

            result.requestedRoots = options.roots;
            result.returnedRoots = result.states.size();
            result.completedDegenerateRoots = result.returnedRoots - options.roots;
            return result;
        }

        previousValues.assign(ritzValues.begin(),
                              ritzValues.begin() + static_cast<std::ptrdiff_t>(requiredRoots));
        havePrevious = true;

        std::vector<std::vector<double>> correctionsP;
        std::vector<std::vector<double>> correctionsM;
        correctionsP.reserve(requiredRoots);
        correctionsM.reserve(requiredRoots);

        for (std::size_t root = 0; root < requiredRoots; ++root)
        {
            if (residuals[root] <= options.residualTolerance)
            {
                continue;
            }

            std::vector<double> correctionP(dimension, 0.0);
            std::vector<double> correctionM(dimension, 0.0);

            for (std::size_t entry = 0; entry < dimension; ++entry)
            {
                double denominator = diagonalValues[entry] - ritzValues[root];

                if (std::abs(denominator) < kPreconditionerFloor)
                {
                    denominator = denominator >= 0.0 ? kPreconditionerFloor : -kPreconditionerFloor;
                }

                correctionP[entry] = residualP[root][entry] / denominator;
                correctionM[entry] = residualM[root][entry] / denominator;
            }

            if (Orthonormalize(correctionP, pBasis, &correctionsP))
            {
                correctionsP.push_back(std::move(correctionP));
            } else
            {
                ++result.droppedVectors;
            }

            if (Orthonormalize(correctionM, mBasis, &correctionsM))
            {
                correctionsM.push_back(std::move(correctionM));
            } else
            {
                ++result.droppedVectors;
            }
        }

        if (correctionsP.empty() && correctionsM.empty())
        {
            if (residualConverged)
            {
                continue;
            }

            return std::unexpected(qcx::Refuse(
                refusal::kExcitationNotConverged,
                "excitation solver: no RPA correction direction survived orthogonalisation; the "
                "iteration stagnated before reaching the residual tolerance"));
        }

        if (pBasis.size() + correctionsP.size() > subspaceCap ||
            mBasis.size() + correctionsM.size() > subspaceCap)
        {
            std::vector<std::vector<double>> restartedP;
            std::vector<std::vector<double>> restartedPImages;
            std::vector<std::vector<double>> restartedM;
            std::vector<std::vector<double>> restartedMImages;
            const auto restartBasis = [](const std::vector<std::vector<double>>& vectors,
                                         const std::vector<std::vector<double>>& images,
                                         std::vector<std::vector<double>>& newBasis,
                                         std::vector<std::vector<double>>& newImages) {
                for (std::size_t index = 0; index < vectors.size(); ++index)
                {
                    std::vector<double> vector = vectors[index];
                    std::vector<double> image = images[index];
                    bool kept = true;

                    for (std::size_t pass = 0; pass < 2 && kept; ++pass)
                    {
                        for (std::size_t column = 0; column < newBasis.size(); ++column)
                        {
                            const double projection = Dot(vector, newBasis[column]);

                            for (std::size_t entry = 0; entry < vector.size(); ++entry)
                            {
                                vector[entry] -= projection * newBasis[column][entry];
                                image[entry] -= projection * newImages[column][entry];
                            }
                        }

                        const double norm = Norm(vector);

                        if (!(norm > kOrthogonalizationFloor))
                        {
                            kept = false;
                            break;
                        }

                        for (std::size_t entry = 0; entry < vector.size(); ++entry)
                        {
                            vector[entry] /= norm;
                            image[entry] /= norm;
                        }
                    }

                    if (kept)
                    {
                        newBasis.push_back(std::move(vector));
                        newImages.push_back(std::move(image));
                    }
                }
            };
            restartBasis(ritzP, ritzPImages, restartedP, restartedPImages);
            restartBasis(ritzM, ritzMImages, restartedM, restartedMImages);
            pBasis = std::move(restartedP);
            pImages = std::move(restartedPImages);
            mBasis = std::move(restartedM);
            mImages = std::move(restartedMImages);

            std::vector<std::vector<double>> filteredP;
            std::vector<std::vector<double>> filteredM;

            for (std::vector<double>& correction : correctionsP)
            {
                if (Orthonormalize(correction, pBasis, &filteredP))
                {
                    filteredP.push_back(std::move(correction));
                } else
                {
                    ++result.droppedVectors;
                }
            }

            for (std::vector<double>& correction : correctionsM)
            {
                if (Orthonormalize(correction, mBasis, &filteredM))
                {
                    filteredM.push_back(std::move(correction));
                } else
                {
                    ++result.droppedVectors;
                }
            }

            correctionsP = std::move(filteredP);
            correctionsM = std::move(filteredM);

            if (correctionsP.empty() && correctionsM.empty())
            {
                if (residualConverged)
                {
                    continue;
                }

                return std::unexpected(qcx::Refuse(
                    refusal::kExcitationNotConverged,
                    "excitation solver: the RPA restart produced no new direction before the "
                    "residual tolerance was reached"));
            }
        }

        if (pBasis.size() + correctionsP.size() > dimension)
        {
            const std::size_t allowed = dimension - pBasis.size();
            result.droppedVectors += correctionsP.size() - allowed;
            correctionsP.resize(allowed);
        }

        if (mBasis.size() + correctionsM.size() > dimension)
        {
            const std::size_t allowed = dimension - mBasis.size();
            result.droppedVectors += correctionsM.size() - allowed;
            correctionsM.resize(allowed);
        }

        if (correctionsP.empty() && correctionsM.empty())
        {
            if (residualConverged)
            {
                continue;
            }

            return std::unexpected(qcx::Refuse(
                refusal::kExcitationNotConverged,
                "excitation solver: the RPA subspaces span the rotation space but the residual "
                "tolerance is not met"));
        }

        std::vector<std::vector<double>> newPImages(correctionsP.size(),
                                                    std::vector<double>(dimension, 0.0));
        std::vector<std::vector<double>> newMImages(correctionsM.size(),
                                                    std::vector<double>(dimension, 0.0));
        auto appliedPair = op.ApplyPairMany(correctionsP, newPImages, correctionsM, newMImages);

        if (!appliedPair.has_value())
        {
            return std::unexpected(appliedPair.error());
        }

        AccumulateWork(result.work, *appliedPair);

        for (std::size_t index = 0; index < correctionsP.size(); ++index)
        {
            pBasis.push_back(std::move(correctionsP[index]));
            pImages.push_back(std::move(newPImages[index]));
        }

        for (std::size_t index = 0; index < correctionsM.size(); ++index)
        {
            mBasis.push_back(std::move(correctionsM[index]));
            mImages.push_back(std::move(newMImages[index]));
        }
    }

    return std::unexpected(qcx::Refuse(refusal::kExcitationNotConverged,
                                       "excitation solver: the RPA iteration reached its budget "
                                       "of " +
                                           std::to_string(options.maxIterations) +
                                           " without meeting the residual and energy tolerances"));
}

} // namespace

} // namespace qcx::response
