#include "qcx/response/excitation_solver.hpp"

#include "qcx/response/refusals.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace qcx::response {
namespace {

inline constexpr double kPreconditionerFloor = 1e-4;
inline constexpr double kOrthogonalizationFloor = 1e-14;
inline constexpr double kDegenerateDiagonalTolerance = 1e-10;

// The boundary shell of the requested root count under the total-spread rule:
// a group runs from its first root through every following root whose energy
// differs from that first root by at most the tolerance. Adjacent-gap chaining
// is deliberately not used, so a ladder of individually close roots does not
// become one wide degenerate group.
std::size_t CompletedBoundaryCount(const double* values,
                                   std::size_t available,
                                   std::size_t requested,
                                   double tolerance) {
    if (available == 0 || requested == 0)
    {
        return 0;
    }

    const std::size_t target = std::min(requested, available);
    std::size_t start = 0;

    while (start < available)
    {
        std::size_t end = start;

        while (end + 1 < available && (values[end + 1] - values[start]) <= tolerance)
        {
            ++end;
        }

        if (target <= end + 1)
        {
            return end + 1;
        }

        start = end + 1;
    }

    return target;
}

std::size_t CompletedBoundaryCount(const std::vector<double>& values,
                                   std::size_t requested,
                                   double tolerance) {
    return CompletedBoundaryCount(values.data(), values.size(), requested, tolerance);
}

std::size_t CompletedBoundaryCount(const Eigen::VectorXd& values,
                                   std::size_t requested,
                                   double tolerance) {
    return CompletedBoundaryCount(
        values.data(), static_cast<std::size_t>(values.size()), requested, tolerance);
}

void FinalizeResult(ExcitationResult& result,
                    std::vector<ExcitedState> states,
                    std::size_t requested,
                    double tolerance,
                    std::size_t dimension) {
    const std::size_t count = states.size();
    result.degenerateGroups.clear();
    std::size_t start = 0;

    while (start < count)
    {
        std::size_t end = start;

        while (end + 1 < count && states[end + 1].energy - states[start].energy <= tolerance)
        {
            ++end;
        }

        const std::size_t groupSize = end - start + 1;

        if (groupSize >= 2)
        {
            const std::size_t groupId = result.degenerateGroups.size();
            result.degenerateGroups.push_back(
                DegenerateRootGroup{start, groupSize, states[start].energy, states[end].energy});

            for (std::size_t index = start; index <= end; ++index)
            {
                states[index].degenerateGroupId = groupId;
            }
        }

        for (std::size_t index = start; index <= end; ++index)
        {
            states[index].completedByDegeneracy = index >= requested;
        }

        start = end + 1;
    }

    result.states = std::move(states);
    result.rootsRequested = requested;
    result.rootsReturned = count;
    result.rootsCompleted = count >= requested ? count - requested : 0;
    result.reachedRotationSpaceEnd = count == dimension;
}

std::string SolverDiagnostic(const std::vector<double>& values,
                             std::size_t requested,
                             std::size_t candidate,
                             std::size_t lastRequired) {
    std::ostringstream message;
    message << "requested " << requested << ", candidate " << candidate << ", boundary root "
            << lastRequired;

    if (lastRequired > 0 && lastRequired < values.size())
    {
        message << ", boundary gap " << std::scientific << std::setprecision(3)
                << (values[lastRequired] - values[lastRequired - 1]);
    }

    return message.str();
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

// Deterministic dense probes seed every symmetry block of the operator; the
// diagonal unit guesses alone can leave a block whose lowest diagonal entry
// lies past the guess count unseeded, hiding an eigenstate below the boundary.
constexpr std::size_t kDenseSeedCount = 2;

std::vector<double> DenseSeed(std::size_t dimension, std::size_t seed) {
    std::vector<double> vector(dimension, 0.0);
    std::uint64_t state = 0x9E3779B97F4A7C15ULL ^ (static_cast<std::uint64_t>(seed) + 1ULL);

    for (std::size_t entry = 0; entry < dimension; ++entry)
    {
        state = state * 6364136223846793005ULL + 1442695040888963407ULL;
        const std::uint64_t bits = state >> 11;
        vector[entry] = static_cast<double>(bits & 0x1FFFFFFFFFFFFFULL) / 4503599627370496.0 - 1.0;
    }

    return vector;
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

    // The guess set: max(2n, n + 8, n + 1) unit vectors on the lowest diagonal
    // entries, completed over every degenerate diagonal shell of the last
    // selected entry. The extra n + 1 vector is the first lookahead root; a
    // larger final shell is grown dynamically below.
    const std::size_t requestedGuesses = std::max({std::size_t{2} * options.roots,
                                                   options.roots + 8,
                                                   std::min(dimension, options.roots + 1)});
    std::size_t guessCount = std::min(dimension, requestedGuesses);

    while (guessCount < dimension &&
           std::abs(diagonalValues[order[guessCount]] - diagonalValues[order[guessCount - 1]]) <=
               kDegenerateDiagonalTolerance)
    {
        ++guessCount;
    }

    std::size_t nextGuess = guessCount;
    std::vector<std::vector<double>> basis;
    basis.reserve(dimension);

    for (std::size_t guess = 0; guess < guessCount; ++guess)
    {
        std::vector<double> unit(dimension, 0.0);
        unit[order[guess]] = 1.0;
        basis.push_back(std::move(unit));
    }

    for (std::size_t seed = 0; seed < kDenseSeedCount; ++seed)
    {
        std::vector<double> dense = DenseSeed(dimension, seed);

        if (Orthonormalize(dense, basis))
        {
            basis.push_back(std::move(dense));
        }
    }

    std::vector<std::vector<double>> images(basis.size(), std::vector<double>(dimension, 0.0));
    ExcitationResult result;
    result.guesses = basis.size();
    {
        auto applied = op.ApplyMany(kSymmetry, basis, images);

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }

        AccumulateWork(result.work, *applied);
    }

    const auto expandBasis = [&](std::size_t target) -> qcx::Result<bool> {
        std::vector<std::vector<double>> newUnits;

        while (basis.size() + newUnits.size() < target && nextGuess < dimension)
        {
            std::vector<double> unit(dimension, 0.0);
            unit[order[nextGuess]] = 1.0;
            ++nextGuess;

            if (!Orthonormalize(unit, basis, &newUnits))
            {
                continue;
            }

            newUnits.push_back(std::move(unit));
        }

        if (newUnits.empty())
        {
            return false;
        }

        std::vector<std::vector<double>> newImages(newUnits.size(),
                                                   std::vector<double>(dimension, 0.0));
        auto applied = op.ApplyMany(kSymmetry, newUnits, newImages);

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }

        AccumulateWork(result.work, *applied);

        for (std::size_t index = 0; index < newUnits.size(); ++index)
        {
            basis.push_back(std::move(newUnits[index]));
            images.push_back(std::move(newImages[index]));
        }

        result.guesses += newUnits.size();
        return true;
    };

    std::vector<double> previousValues;
    bool havePrevious = false;
    std::size_t iteration = 0;
    std::vector<double> lastValues;
    std::size_t lastRequired = options.roots;
    std::size_t lastCandidate = options.roots;

    while (iteration < options.maxIterations)
    {
        ++iteration;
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

        std::vector<double> values(subspace, 0.0);

        for (std::size_t index = 0; index < subspace; ++index)
        {
            values[index] = solver.eigenvalues()(static_cast<Eigen::Index>(index));
        }

        const std::size_t requiredRoots =
            std::max(options.roots,
                     CompletedBoundaryCount(values, options.roots, options.degenerateTolerance));
        const std::size_t needed =
            std::min(dimension, requiredRoots < dimension ? requiredRoots + 1 : requiredRoots);

        if (subspace < needed)
        {
            auto expanded = expandBasis(needed);

            if (!expanded.has_value())
            {
                return std::unexpected(expanded.error());
            }

            if (*expanded)
            {
                --iteration;
                continue;
            }

            return std::unexpected(
                qcx::Refuse(refusal::kExcitationNotConverged,
                            "excitation solver: the subspace cannot supply the lookahead root " +
                                SolverDiagnostic(values, options.roots, needed, requiredRoots)));
        }

        const std::size_t convergenceCount = needed;
        const std::size_t keepCount = std::min(
            subspace,
            std::max(options.roots + options.guardRoots, convergenceCount + options.guardRoots));
        std::vector<std::vector<double>> ritzVectors(keepCount,
                                                     std::vector<double>(dimension, 0.0));
        std::vector<std::vector<double>> ritzImages(keepCount, std::vector<double>(dimension, 0.0));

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

        std::vector<double> residuals(convergenceCount, 0.0);

        for (std::size_t root = 0; root < convergenceCount; ++root)
        {
            double residualSquared = 0.0;

            for (std::size_t entry = 0; entry < dimension; ++entry)
            {
                const double residual =
                    ritzImages[root][entry] - values[root] * ritzVectors[root][entry];
                residualSquared += residual * residual;
            }

            residuals[root] = std::sqrt(residualSquared);
        }

        bool residualConverged = true;
        bool energyConverged = havePrevious && previousValues.size() >= convergenceCount;

        for (std::size_t root = 0; root < convergenceCount; ++root)
        {
            if (!(residuals[root] <= options.residualTolerance))
            {
                residualConverged = false;
            }

            if (energyConverged &&
                std::abs(values[root] - previousValues[root]) > options.energyTolerance)
            {
                energyConverged = false;
            }
        }

        result.iterations = iteration;
        lastValues = values;
        lastRequired = requiredRoots;
        lastCandidate = convergenceCount;

        if (residualConverged && energyConverged)
        {
            std::vector<ExcitedState> states;
            states.reserve(requiredRoots);

            for (std::size_t root = 0; root < requiredRoots; ++root)
            {
                ExcitedState state;
                state.energy = values[root];
                state.x = ritzVectors[root];
                state.residual = residuals[root];
                states.push_back(std::move(state));
            }

            FinalizeResult(
                result, std::move(states), options.roots, options.degenerateTolerance, dimension);
            return result;
        }

        previousValues.assign(values.begin(),
                              values.begin() + static_cast<std::ptrdiff_t>(convergenceCount));
        havePrevious = true;

        std::vector<std::vector<double>> corrections;
        corrections.reserve(convergenceCount);

        for (std::size_t root = 0; root < convergenceCount; ++root)
        {
            if (residuals[root] <= options.residualTolerance)
            {
                continue;
            }

            std::vector<double> correction(dimension, 0.0);

            for (std::size_t entry = 0; entry < dimension; ++entry)
            {
                const double residual =
                    ritzImages[root][entry] - values[root] * ritzVectors[root][entry];
                double denominator = diagonalValues[entry] - values[root];

                if (std::abs(denominator) < kPreconditionerFloor)
                {
                    denominator = denominator >= 0.0 ? kPreconditionerFloor : -kPreconditionerFloor;
                }

                correction[entry] = residual / denominator;
            }

            if (!Orthonormalize(correction, basis, &corrections))
            {
                std::vector<double> residualVector(dimension, 0.0);

                for (std::size_t entry = 0; entry < dimension; ++entry)
                {
                    residualVector[entry] =
                        ritzImages[root][entry] - values[root] * ritzVectors[root][entry];
                }

                if (!Orthonormalize(residualVector, basis, &corrections))
                {
                    ++result.droppedVectors;
                    continue;
                }

                corrections.push_back(std::move(residualVector));
                continue;
            }

            corrections.push_back(std::move(correction));
        }

        if (corrections.empty())
        {
            if (residualConverged)
            {
                continue;
            }

            return std::unexpected(qcx::Refuse(
                refusal::kExcitationNotConverged,
                "excitation solver: no correction direction survived orthogonalisation; the "
                "iteration stagnated before reaching the residual tolerance (" +
                    SolverDiagnostic(values, options.roots, convergenceCount, requiredRoots) +
                    ")"));
        }

        const std::size_t effectiveCap = std::min(
            dimension, std::max(options.maxSubspace, convergenceCount + options.guardRoots));

        if (basis.size() + corrections.size() > effectiveCap)
        {
            const std::size_t keep = std::min(subspace,
                                              std::max(options.roots + options.guardRoots,
                                                       convergenceCount + options.guardRoots));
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
                    "residual tolerance was reached (" +
                        SolverDiagnostic(values, options.roots, convergenceCount, requiredRoots) +
                        ")"));
            }
        }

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

                return std::unexpected(qcx::Refuse(
                    refusal::kExcitationNotConverged,
                    "excitation solver: the subspace spans the rotation space but the "
                    "residual tolerance is not met (" +
                        SolverDiagnostic(values, options.roots, convergenceCount, requiredRoots) +
                        ")"));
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

    return std::unexpected(qcx::Refuse(
        refusal::kExcitationNotConverged,
        "excitation solver: the iteration reached its budget of " +
            std::to_string(options.maxIterations) +
            " without meeting the residual and energy tolerances (" +
            SolverDiagnostic(lastValues, options.roots, lastCandidate, lastRequired) + ")"));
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

    const std::size_t requestedGuesses = std::max({std::size_t{2} * options.roots,
                                                   options.roots + 8,
                                                   std::min(dimension, options.roots + 1)});
    std::size_t guessCount = std::min(dimension, requestedGuesses);

    while (guessCount < dimension &&
           std::abs(diagonalValues[order[guessCount]] - diagonalValues[order[guessCount - 1]]) <=
               kDegenerateDiagonalTolerance)
    {
        ++guessCount;
    }

    std::size_t nextGuess = guessCount;
    std::vector<std::vector<double>> pBasis;
    std::vector<std::vector<double>> mBasis;
    pBasis.reserve(dimension);
    mBasis.reserve(dimension);

    for (std::size_t guess = 0; guess < guessCount; ++guess)
    {
        std::vector<double> unit(dimension, 0.0);
        unit[order[guess]] = 1.0;
        pBasis.push_back(unit);
        mBasis.push_back(std::move(unit));
    }

    for (std::size_t seed = 0; seed < kDenseSeedCount; ++seed)
    {
        std::vector<double> candidateP = DenseSeed(dimension, seed);
        std::vector<double> candidateM = candidateP;

        if (!Orthonormalize(candidateP, pBasis))
        {
            continue;
        }

        if (!Orthonormalize(candidateM, mBasis))
        {
            continue;
        }

        pBasis.push_back(std::move(candidateP));
        mBasis.push_back(std::move(candidateM));
    }

    std::vector<std::vector<double>> pImages(pBasis.size(), std::vector<double>(dimension, 0.0));
    std::vector<std::vector<double>> mImages(mBasis.size(), std::vector<double>(dimension, 0.0));
    ExcitationResult result;
    result.guesses = std::min(pBasis.size(), mBasis.size());
    {
        auto applied = op.ApplyPairMany(pBasis, pImages, mBasis, mImages);

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }

        AccumulateWork(result.work, *applied);
    }

    const auto expandBases = [&](std::size_t target) -> qcx::Result<bool> {
        std::vector<std::vector<double>> newP;
        std::vector<std::vector<double>> newM;

        while (std::min(pBasis.size() + newP.size(), mBasis.size() + newM.size()) < target &&
               nextGuess < dimension)
        {
            std::vector<double> candidateP(dimension, 0.0);
            std::vector<double> candidateM(dimension, 0.0);
            candidateP[order[nextGuess]] = 1.0;
            candidateM[order[nextGuess]] = 1.0;
            ++nextGuess;

            if (!Orthonormalize(candidateP, pBasis, &newP))
            {
                continue;
            }

            if (!Orthonormalize(candidateM, mBasis, &newM))
            {
                continue;
            }

            newP.push_back(std::move(candidateP));
            newM.push_back(std::move(candidateM));
        }

        if (newP.empty() && newM.empty())
        {
            return false;
        }

        std::vector<std::vector<double>> newPImages(newP.size(),
                                                    std::vector<double>(dimension, 0.0));
        std::vector<std::vector<double>> newMImages(newM.size(),
                                                    std::vector<double>(dimension, 0.0));
        auto applied = op.ApplyPairMany(newP, newPImages, newM, newMImages);

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }

        AccumulateWork(result.work, *applied);

        for (std::size_t index = 0; index < newP.size(); ++index)
        {
            pBasis.push_back(std::move(newP[index]));
            pImages.push_back(std::move(newPImages[index]));
        }

        for (std::size_t index = 0; index < newM.size(); ++index)
        {
            mBasis.push_back(std::move(newM[index]));
            mImages.push_back(std::move(newMImages[index]));
        }

        result.guesses += std::min(newP.size(), newM.size());
        return true;
    };

    std::vector<double> previousValues;
    bool havePrevious = false;
    std::size_t iteration = 0;
    std::vector<double> lastValues;
    std::size_t lastRequired = options.roots;
    std::size_t lastCandidate = options.roots;

    while (iteration < options.maxIterations)
    {
        ++iteration;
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

        const std::size_t requiredRoots = std::max(
            options.roots,
            CompletedBoundaryCount(projectedValues, options.roots, options.degenerateTolerance));
        const std::size_t needed =
            std::min(dimension, requiredRoots < dimension ? requiredRoots + 1 : requiredRoots);

        if (std::min(pSize, mSize) < needed)
        {
            auto expanded = expandBases(needed);

            if (!expanded.has_value())
            {
                return std::unexpected(expanded.error());
            }

            if (*expanded)
            {
                --iteration;
                continue;
            }

            return std::unexpected(qcx::Refuse(
                refusal::kExcitationNotConverged,
                "excitation solver: the RPA subspaces cannot supply the lookahead root " +
                    SolverDiagnostic(projectedValues, options.roots, needed, requiredRoots)));
        }

        const std::size_t convergenceCount = needed;
        const std::size_t keepCount = std::min(
            available,
            std::max(options.roots + options.guardRoots, convergenceCount + options.guardRoots));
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

        std::vector<std::vector<double>> residualP(convergenceCount);
        std::vector<std::vector<double>> residualM(convergenceCount);
        std::vector<double> residuals(convergenceCount, 0.0);
        bool residualConverged = true;
        bool energyConverged = havePrevious && previousValues.size() >= convergenceCount;

        for (std::size_t root = 0; root < convergenceCount; ++root)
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
        lastValues = projectedValues;
        lastRequired = requiredRoots;
        lastCandidate = convergenceCount;

        if (residualConverged && energyConverged)
        {
            std::vector<ExcitedState> states;
            states.reserve(requiredRoots);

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
                states.push_back(std::move(state));
            }

            FinalizeResult(
                result, std::move(states), options.roots, options.degenerateTolerance, dimension);
            return result;
        }

        previousValues.assign(ritzValues.begin(),
                              ritzValues.begin() + static_cast<std::ptrdiff_t>(convergenceCount));
        havePrevious = true;

        std::vector<std::vector<double>> correctionsP;
        std::vector<std::vector<double>> correctionsM;
        correctionsP.reserve(convergenceCount);
        correctionsM.reserve(convergenceCount);

        for (std::size_t root = 0; root < convergenceCount; ++root)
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
                std::vector<double> fallbackP = residualP[root];

                if (Orthonormalize(fallbackP, pBasis, &correctionsP))
                {
                    correctionsP.push_back(std::move(fallbackP));
                } else
                {
                    ++result.droppedVectors;
                }
            }

            if (Orthonormalize(correctionM, mBasis, &correctionsM))
            {
                correctionsM.push_back(std::move(correctionM));
            } else
            {
                std::vector<double> fallbackM = residualM[root];

                if (Orthonormalize(fallbackM, mBasis, &correctionsM))
                {
                    correctionsM.push_back(std::move(fallbackM));
                } else
                {
                    ++result.droppedVectors;
                }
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
                "iteration stagnated before reaching the residual tolerance (" +
                    SolverDiagnostic(ritzValues, options.roots, convergenceCount, requiredRoots) +
                    ")"));
        }

        const std::size_t effectiveCap = std::min(
            dimension, std::max(options.maxSubspace, convergenceCount + options.guardRoots));

        if (pBasis.size() + correctionsP.size() > effectiveCap ||
            mBasis.size() + correctionsM.size() > effectiveCap)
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
                    "residual tolerance was reached (" +
                        SolverDiagnostic(
                            ritzValues, options.roots, convergenceCount, requiredRoots) +
                        ")"));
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
                "tolerance is not met (" +
                    SolverDiagnostic(ritzValues, options.roots, convergenceCount, requiredRoots) +
                    ")"));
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

    return std::unexpected(qcx::Refuse(
        refusal::kExcitationNotConverged,
        "excitation solver: the RPA iteration reached its budget of " +
            std::to_string(options.maxIterations) +
            " without meeting the residual and energy tolerances (" +
            SolverDiagnostic(lastValues, options.roots, lastCandidate, lastRequired) + ")"));
}

} // namespace

} // namespace qcx::response
