#include "qcx/response/excitation_solver.hpp"

#include "internal/davidson_orthonormalization.hpp"
#include "qcx/response/refusals.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace qcx::response {
namespace {

inline constexpr double kPreconditionerFloor = 1e-4;
inline constexpr double kDegenerateDiagonalTolerance = 1e-10;

using internal::Dot;
using internal::kOrthogonalizationFloor;
using internal::kOrthogonalizationRelativeFloor;
using internal::Norm;
using internal::Orthonormalize;

// Builds the initial seed basis. Diagonal unit guesses cover the lowest
// diagonal shell. When the rotation space declares symmetry blocks, every
// declared block not already fully covered by those units receives
// deterministic seeds: all uncovered coordinate units for a block of at most
// eight entries, otherwise one deterministic dense probe. Without declared
// blocks the unguessed coordinate complement is seeded exactly when it is no
// larger than the initial guess set (bounded extra work); a caller with larger
// decoupled blocks supplies RotationSpace::blockLabels.
struct InitialSeeds {
    std::vector<std::vector<double>> vectors;
    std::vector<int> blocks;
};

InitialSeeds InitialBasisSeeds(const RotationSpace& space,
                               const std::vector<std::size_t>& order,
                               std::size_t guessCount) {
    const std::size_t dimension = space.Dimension();
    const bool blockAware = !space.blockLabels.empty();
    InitialSeeds seeds;
    seeds.vectors.reserve(dimension);
    seeds.blocks.reserve(dimension);
    constexpr std::size_t kBlockExhaustiveSeedLimit = 8;

    for (std::size_t guess = 0; guess < guessCount; ++guess)
    {
        const std::size_t coordinate = order[guess];
        std::vector<double> unit(dimension, 0.0);
        unit[coordinate] = 1.0;
        seeds.vectors.push_back(std::move(unit));
        seeds.blocks.push_back(blockAware ? space.blockLabels[coordinate] : -1);
    }

    if (blockAware)
    {
        std::map<int, std::vector<std::size_t>> blocks;

        for (std::size_t index = 0; index < dimension; ++index)
        {
            blocks[space.blockLabels[index]].push_back(index);
        }

        for (const auto& [label, coordinates] : blocks)
        {
            std::size_t covered = 0;

            for (std::size_t guess = 0; guess < guessCount; ++guess)
            {
                if (space.blockLabels[order[guess]] == label)
                {
                    ++covered;
                }
            }

            if (covered >= coordinates.size())
            {
                continue;
            }

            if (coordinates.size() <= kBlockExhaustiveSeedLimit)
            {
                for (const std::size_t coordinate : coordinates)
                {
                    std::vector<double> unit(dimension, 0.0);
                    unit[coordinate] = 1.0;

                    if (Orthonormalize(unit, seeds.vectors))
                    {
                        seeds.vectors.push_back(std::move(unit));
                        seeds.blocks.push_back(label);
                    }
                }

                continue;
            }

            std::vector<double> probe(dimension, 0.0);
            std::uint64_t state =
                0x9E3779B97F4A7C15ULL ^
                (static_cast<std::uint64_t>(static_cast<std::uint32_t>(label)) + 1ULL);

            for (const std::size_t coordinate : coordinates)
            {
                state = state * 6364136223846793005ULL + 1442695040888963407ULL;
                const std::uint64_t bits = state >> 11;
                double value =
                    static_cast<double>(bits & 0x1FFFFFFFFFFFFFULL) / 4503599627370496.0 - 1.0;

                if (value == 0.0)
                {
                    value = 1.0e-3;
                }

                probe[coordinate] = value;
            }

            if (Orthonormalize(probe, seeds.vectors))
            {
                seeds.vectors.push_back(std::move(probe));
                seeds.blocks.push_back(label);
            }
        }
    } else if (dimension - guessCount <= guessCount)
    {
        for (std::size_t position = guessCount; position < dimension; ++position)
        {
            std::vector<double> unit(dimension, 0.0);
            unit[order[position]] = 1.0;

            if (Orthonormalize(unit, seeds.vectors))
            {
                seeds.vectors.push_back(std::move(unit));
                seeds.blocks.push_back(-1);
            }
        }
    }

    return seeds;
}

struct ProjectedRoot {
    double value = 0.0;
    int block = -1;
    std::vector<double> coefficients;
};

qcx::Result<std::vector<ProjectedRoot>> DiagonalizeTammSubspace(const Eigen::MatrixXd& projected,
                                                                const std::vector<int>& basisBlocks,
                                                                bool blockAware) {
    const std::size_t subspace = basisBlocks.size();
    std::vector<ProjectedRoot> roots;
    roots.reserve(subspace);

    if (!blockAware)
    {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(projected);

        if (solver.info() != Eigen::Success)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "excitation solver: the projected eigenproblem did not diagonalize"});
        }

        for (std::size_t index = 0; index < subspace; ++index)
        {
            ProjectedRoot root;
            root.value = solver.eigenvalues()(static_cast<Eigen::Index>(index));
            root.block = -1;
            root.coefficients.assign(subspace, 0.0);

            for (std::size_t column = 0; column < subspace; ++column)
            {
                root.coefficients[column] = solver.eigenvectors()(static_cast<Eigen::Index>(column),
                                                                  static_cast<Eigen::Index>(index));
            }

            roots.push_back(std::move(root));
        }

        return roots;
    }

    std::map<int, std::vector<std::size_t>> blocks;

    for (std::size_t index = 0; index < subspace; ++index)
    {
        blocks[basisBlocks[index]].push_back(index);
    }

    for (const auto& [block, indices] : blocks)
    {
        const std::size_t size = indices.size();
        Eigen::MatrixXd submatrix(static_cast<Eigen::Index>(size), static_cast<Eigen::Index>(size));

        for (std::size_t row = 0; row < size; ++row)
        {
            for (std::size_t column = 0; column < size; ++column)
            {
                submatrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                    projected(static_cast<Eigen::Index>(indices[row]),
                              static_cast<Eigen::Index>(indices[column]));
            }
        }

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(submatrix);

        if (solver.info() != Eigen::Success)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "excitation solver: the projected eigenproblem did not diagonalize"});
        }

        for (std::size_t local = 0; local < size; ++local)
        {
            ProjectedRoot root;
            root.value = solver.eigenvalues()(static_cast<Eigen::Index>(local));
            root.block = block;
            root.coefficients.assign(subspace, 0.0);

            for (std::size_t row = 0; row < size; ++row)
            {
                root.coefficients[indices[row]] = solver.eigenvectors()(
                    static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(local));
            }

            roots.push_back(std::move(root));
        }
    }

    std::stable_sort(
        roots.begin(), roots.end(), [](const ProjectedRoot& left, const ProjectedRoot& right) {
            return left.value < right.value;
        });
    return roots;
}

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

// Clears the entries outside the symmetry block of a root. The residual has
// only rounding noise there. When the rest of it is as small, the normalisation
// would turn the noise into a trial vector that couples the blocks, while the
// projected matrices are diagonalised block by block.
void KeepBlock(std::vector<double>& vector, const RotationSpace& space, int block) {
    if (space.blockLabels.empty())
    {
        return;
    }

    for (std::size_t entry = 0; entry < vector.size(); ++entry)
    {
        if (space.blockLabels[entry] != block)
        {
            vector[entry] = 0.0;
        }
    }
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

    const RotationSpace& rotationSpace = op.Space();
    const std::size_t dimension = rotationSpace.Dimension();

    if (dimension == 0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "excitation solver: the rotation space is empty"});
    }

    if (!rotationSpace.blockLabels.empty() && rotationSpace.blockLabels.size() != dimension)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "excitation solver: the rotation-space block labels do not match its "
                       "dimension"});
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
    InitialSeeds seeds = InitialBasisSeeds(rotationSpace, order, guessCount);
    std::vector<std::vector<double>> basis = std::move(seeds.vectors);
    std::vector<int> basisBlocks = std::move(seeds.blocks);
    const bool blockAware = !rotationSpace.blockLabels.empty();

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
        std::vector<int> newUnitBlocks;

        while (basis.size() + newUnits.size() < target && nextGuess < dimension)
        {
            const std::size_t coordinate = order[nextGuess];
            ++nextGuess;
            std::vector<double> unit(dimension, 0.0);
            unit[coordinate] = 1.0;

            if (!Orthonormalize(unit, basis, &newUnits))
            {
                continue;
            }

            newUnits.push_back(std::move(unit));
            newUnitBlocks.push_back(blockAware ? rotationSpace.blockLabels[coordinate] : -1);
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
            basisBlocks.push_back(newUnitBlocks[index]);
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

        auto projectedRoots = DiagonalizeTammSubspace(projected, basisBlocks, blockAware);

        if (!projectedRoots.has_value())
        {
            return std::unexpected(projectedRoots.error());
        }

        const std::vector<ProjectedRoot>& ritzRoots = *projectedRoots;

        if (!options.signedRoots && !ritzRoots.empty() && ritzRoots.front().value < 0.0)
        {
            std::ostringstream value;
            value << std::scientific << ritzRoots.front().value;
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
            values[index] = ritzRoots[index].value;
        }

        const std::size_t requiredRoots =
            std::max(options.roots,
                     CompletedBoundaryCount(values, options.roots, options.degenerateTolerance));
        const std::size_t needed = std::min(
            dimension,
            requiredRoots < dimension ? requiredRoots + std::max<std::size_t>(1, options.guardRoots)
                                      : requiredRoots);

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
        std::vector<std::size_t> activeRoots;

        for (std::size_t root = 0; root < convergenceCount; ++root)
        {
            activeRoots.push_back(root);
        }

        if (blockAware)
        {
            std::map<int, std::size_t> lowestByBlock;

            for (std::size_t root = 0; root < subspace; ++root)
            {
                lowestByBlock.emplace(ritzRoots[root].block, root);
            }

            for (const auto& entry : lowestByBlock)
            {
                if (entry.second >= convergenceCount)
                {
                    activeRoots.push_back(entry.second);
                }
            }

            std::sort(activeRoots.begin(), activeRoots.end());
            activeRoots.erase(std::unique(activeRoots.begin(), activeRoots.end()),
                              activeRoots.end());
        }

        const std::size_t maxActiveRoot = activeRoots.back();
        const std::size_t keepCount = std::min(subspace,
                                               std::max({options.roots + options.guardRoots,
                                                         convergenceCount + options.guardRoots,
                                                         maxActiveRoot + 1}));
        std::vector<std::vector<double>> ritzVectors(keepCount,
                                                     std::vector<double>(dimension, 0.0));
        std::vector<std::vector<double>> ritzImages(keepCount, std::vector<double>(dimension, 0.0));
        std::vector<int> rootBlocks(keepCount, -1);

        for (std::size_t ritz = 0; ritz < keepCount; ++ritz)
        {
            rootBlocks[ritz] = ritzRoots[ritz].block;

            for (std::size_t column = 0; column < subspace; ++column)
            {
                const double coefficient = ritzRoots[ritz].coefficients[column];

                if (coefficient == 0.0)
                {
                    continue;
                }

                for (std::size_t entry = 0; entry < dimension; ++entry)
                {
                    ritzVectors[ritz][entry] += coefficient * basis[column][entry];
                    ritzImages[ritz][entry] += coefficient * images[column][entry];
                }
            }
        }

        std::vector<double> residuals(keepCount, 0.0);

        for (std::size_t root = 0; root < keepCount; ++root)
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
        bool energyConverged = havePrevious;

        for (const std::size_t root : activeRoots)
        {
            if (!(residuals[root] <= options.residualTolerance))
            {
                residualConverged = false;
            }

            if (root >= previousValues.size())
            {
                energyConverged = false;
            } else if (energyConverged &&
                       std::abs(values[root] - previousValues[root]) > options.energyTolerance)
            { energyConverged = false; }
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

        previousValues.assign(values.begin(), values.end());
        havePrevious = true;

        std::vector<std::vector<double>> corrections;
        std::vector<int> correctionBlocks;
        corrections.reserve(activeRoots.size());
        correctionBlocks.reserve(activeRoots.size());

        for (const std::size_t root : activeRoots)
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

            KeepBlock(correction, rotationSpace, rootBlocks[root]);

            if (!Orthonormalize(correction, basis, &corrections))
            {
                std::vector<double> residualVector(dimension, 0.0);

                for (std::size_t entry = 0; entry < dimension; ++entry)
                {
                    residualVector[entry] =
                        ritzImages[root][entry] - values[root] * ritzVectors[root][entry];
                }

                KeepBlock(residualVector, rotationSpace, rootBlocks[root]);

                if (!Orthonormalize(residualVector, basis, &corrections))
                {
                    ++result.droppedVectors;
                    continue;
                }

                corrections.push_back(std::move(residualVector));
                correctionBlocks.push_back(rootBlocks[root]);
                continue;
            }

            corrections.push_back(std::move(correction));
            correctionBlocks.push_back(rootBlocks[root]);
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
            dimension,
            std::max(
                {options.maxSubspace, convergenceCount + options.guardRoots, maxActiveRoot + 1}));

        if (basis.size() + corrections.size() > effectiveCap)
        {
            const std::size_t keep = std::min(subspace,
                                              std::max({options.roots + options.guardRoots,
                                                        convergenceCount + options.guardRoots,
                                                        maxActiveRoot + 1}));
            basis.assign(ritzVectors.begin(),
                         ritzVectors.begin() + static_cast<std::ptrdiff_t>(keep));
            images.assign(ritzImages.begin(),
                          ritzImages.begin() + static_cast<std::ptrdiff_t>(keep));
            basisBlocks.assign(rootBlocks.begin(),
                               rootBlocks.begin() + static_cast<std::ptrdiff_t>(keep));

            std::vector<std::vector<double>> filtered;
            std::vector<int> filteredBlocks;
            filtered.reserve(corrections.size());
            filteredBlocks.reserve(corrections.size());

            for (std::size_t index = 0; index < corrections.size(); ++index)
            {
                if (!Orthonormalize(corrections[index], basis, &filtered))
                {
                    ++result.droppedVectors;
                    continue;
                }

                filtered.push_back(std::move(corrections[index]));
                filteredBlocks.push_back(correctionBlocks[index]);
            }

            corrections = std::move(filtered);
            correctionBlocks = std::move(filteredBlocks);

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
            correctionBlocks.resize(allowed);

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
            basisBlocks.push_back(correctionBlocks[index]);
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

struct RpaProjectedRoot {
    double value = 0.0;
    bool positive = false;
    int block = -1;
    std::vector<double> pCoefficients;
    std::vector<double> mCoefficients;
};

qcx::Result<std::vector<RpaProjectedRoot>> DiagonalizeRpaSubspace(
    const Eigen::MatrixXd& gPlus,
    const Eigen::MatrixXd& gMinus,
    const Eigen::MatrixXd& overlap,
    const std::vector<int>& basisBlocks,
    bool blockAware) {
    const std::size_t pSize = basisBlocks.size();
    std::vector<RpaProjectedRoot> roots;
    roots.reserve(pSize);

    const auto appendBlock = [&](const Eigen::MatrixXd& plusBlock,
                                 const Eigen::MatrixXd& minusBlock,
                                 const Eigen::MatrixXd& overlapBlock,
                                 const std::vector<std::size_t>& indices,
                                 int block) -> qcx::Result<int> {
        auto invSqrtPlus = InverseSquareRoot(plusBlock, "(A + B)");

        if (!invSqrtPlus.has_value())
        {
            return std::unexpected(invSqrtPlus.error());
        }

        auto invSqrtMinus = InverseSquareRoot(minusBlock, "(A - B)");

        if (!invSqrtMinus.has_value())
        {
            return std::unexpected(invSqrtMinus.error());
        }

        const Eigen::MatrixXd projected = *invSqrtPlus * overlapBlock * *invSqrtMinus;
        Eigen::JacobiSVD<Eigen::MatrixXd> svd(projected, Eigen::ComputeFullU | Eigen::ComputeFullV);
        const Eigen::VectorXd singular = svd.singularValues();

        for (Eigen::Index source = 0; source < singular.size(); ++source)
        {
            const double sigma = singular(source);

            RpaProjectedRoot root;
            root.positive = sigma > 0.0;
            root.value = root.positive ? 1.0 / sigma : std::numeric_limits<double>::infinity();
            root.block = block;
            root.pCoefficients.assign(pSize, 0.0);
            root.mCoefficients.assign(pSize, 0.0);
            const Eigen::VectorXd aLocal = *invSqrtPlus * svd.matrixU().col(source);
            const Eigen::VectorXd bLocal = *invSqrtMinus * svd.matrixV().col(source);

            for (std::size_t row = 0; row < indices.size(); ++row)
            {
                root.pCoefficients[indices[row]] = aLocal(static_cast<Eigen::Index>(row));
                root.mCoefficients[indices[row]] = bLocal(static_cast<Eigen::Index>(row));
            }

            roots.push_back(std::move(root));
        }

        return 0;
    };

    if (!blockAware)
    {
        std::vector<std::size_t> all(pSize);

        for (std::size_t index = 0; index < pSize; ++index)
        {
            all[index] = index;
        }

        auto added = appendBlock(gPlus, gMinus, overlap, all, -1);

        if (!added.has_value())
        {
            return std::unexpected(added.error());
        }
    } else
    {
        std::map<int, std::vector<std::size_t>> blocks;

        for (std::size_t index = 0; index < pSize; ++index)
        {
            blocks[basisBlocks[index]].push_back(index);
        }

        for (const auto& [block, indices] : blocks)
        {
            const std::size_t size = indices.size();
            Eigen::MatrixXd plusBlock(static_cast<Eigen::Index>(size),
                                      static_cast<Eigen::Index>(size));
            Eigen::MatrixXd minusBlock(static_cast<Eigen::Index>(size),
                                       static_cast<Eigen::Index>(size));
            Eigen::MatrixXd overlapBlock(static_cast<Eigen::Index>(size),
                                         static_cast<Eigen::Index>(size));

            for (std::size_t row = 0; row < size; ++row)
            {
                for (std::size_t column = 0; column < size; ++column)
                {
                    plusBlock(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                        gPlus(static_cast<Eigen::Index>(indices[row]),
                              static_cast<Eigen::Index>(indices[column]));
                    minusBlock(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                        gMinus(static_cast<Eigen::Index>(indices[row]),
                               static_cast<Eigen::Index>(indices[column]));
                    overlapBlock(static_cast<Eigen::Index>(row),
                                 static_cast<Eigen::Index>(column)) =
                        overlap(static_cast<Eigen::Index>(indices[row]),
                                static_cast<Eigen::Index>(indices[column]));
                }
            }

            auto added = appendBlock(plusBlock, minusBlock, overlapBlock, indices, block);

            if (!added.has_value())
            {
                return std::unexpected(added.error());
            }
        }
    }

    std::stable_sort(roots.begin(),
                     roots.end(),
                     [](const RpaProjectedRoot& left, const RpaProjectedRoot& right) {
                         return left.value < right.value;
                     });
    return roots;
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

    const RotationSpace& rotationSpace = op.Space();
    const std::size_t dimension = rotationSpace.Dimension();

    if (dimension == 0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "excitation solver: the rotation space is empty"});
    }

    if (!rotationSpace.blockLabels.empty() && rotationSpace.blockLabels.size() != dimension)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "excitation solver: the rotation-space block labels do not match its "
                       "dimension"});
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
    InitialSeeds seeds = InitialBasisSeeds(rotationSpace, order, guessCount);
    std::vector<std::vector<double>> pBasis = std::move(seeds.vectors);
    std::vector<std::vector<double>> mBasis = pBasis;
    std::vector<int> basisBlocks = std::move(seeds.blocks);
    const bool blockAware = !rotationSpace.blockLabels.empty();

    std::vector<std::vector<double>> pImages(pBasis.size(), std::vector<double>(dimension, 0.0));
    std::vector<std::vector<double>> mImages(mBasis.size(), std::vector<double>(dimension, 0.0));
    ExcitationResult result;
    result.guesses = pBasis.size();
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
        std::vector<int> newBlocks;

        while (std::min(pBasis.size() + newP.size(), mBasis.size() + newM.size()) < target &&
               nextGuess < dimension)
        {
            const std::size_t coordinate = order[nextGuess];
            ++nextGuess;
            std::vector<double> candidateP(dimension, 0.0);
            std::vector<double> candidateM(dimension, 0.0);
            candidateP[coordinate] = 1.0;
            candidateM[coordinate] = 1.0;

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
            newBlocks.push_back(blockAware ? rotationSpace.blockLabels[coordinate] : -1);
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
            basisBlocks.push_back(newBlocks[index]);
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

        if (pSize != mSize || pImages.size() != pSize || mImages.size() != mSize ||
            basisBlocks.size() != pSize)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "excitation solver: the RPA plus and minus bases diverged"});
        }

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

        auto projectedRoots =
            DiagonalizeRpaSubspace(gPlus, gMinus, overlap, basisBlocks, blockAware);

        if (!projectedRoots.has_value())
        {
            return std::unexpected(projectedRoots.error());
        }

        const std::vector<RpaProjectedRoot>& ritzRoots = *projectedRoots;
        const std::size_t available = ritzRoots.size();
        std::vector<double> projectedValues(available, 0.0);

        for (std::size_t ritz = 0; ritz < available; ++ritz)
        {
            projectedValues[ritz] = ritzRoots[ritz].value;
        }

        const std::size_t requiredRoots = std::max(
            options.roots,
            CompletedBoundaryCount(projectedValues, options.roots, options.degenerateTolerance));
        const std::size_t needed = std::min(
            dimension,
            requiredRoots < dimension ? requiredRoots + std::max<std::size_t>(1, options.guardRoots)
                                      : requiredRoots);

        if (pSize < needed)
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
        std::vector<std::size_t> activeRoots;

        for (std::size_t root = 0; root < convergenceCount; ++root)
        {
            activeRoots.push_back(root);
        }

        if (blockAware)
        {
            std::map<int, std::size_t> lowestByBlock;

            for (std::size_t root = 0; root < available; ++root)
            {
                lowestByBlock.emplace(ritzRoots[root].block, root);
            }

            for (const auto& entry : lowestByBlock)
            {
                if (entry.second >= convergenceCount)
                {
                    activeRoots.push_back(entry.second);
                }
            }

            std::sort(activeRoots.begin(), activeRoots.end());
            activeRoots.erase(std::unique(activeRoots.begin(), activeRoots.end()),
                              activeRoots.end());
        }

        const std::size_t maxActiveRoot = activeRoots.back();
        const std::size_t keepCount = std::min(available,
                                               std::max({options.roots + options.guardRoots,
                                                         convergenceCount + options.guardRoots,
                                                         maxActiveRoot + 1}));
        std::vector<std::vector<double>> ritzP(keepCount, std::vector<double>(dimension, 0.0));
        std::vector<std::vector<double>> ritzM(keepCount, std::vector<double>(dimension, 0.0));
        std::vector<std::vector<double>> ritzPImages(keepCount,
                                                     std::vector<double>(dimension, 0.0));
        std::vector<std::vector<double>> ritzMImages(keepCount,
                                                     std::vector<double>(dimension, 0.0));
        std::vector<double> ritzValues(keepCount, 0.0);
        std::vector<int> rootBlocks(keepCount, -1);

        for (std::size_t ritz = 0; ritz < keepCount; ++ritz)
        {
            if (!ritzRoots[ritz].positive)
            {
                return std::unexpected(qcx::Refuse(
                    refusal::kExcitationNotConverged,
                    "excitation solver: the projected RPA matrix has a zero singular value"));
            }

            ritzValues[ritz] = ritzRoots[ritz].value;
            rootBlocks[ritz] = ritzRoots[ritz].block;

            for (std::size_t column = 0; column < pSize; ++column)
            {
                const double pCoefficient = ritzRoots[ritz].pCoefficients[column];
                const double mCoefficient = ritzRoots[ritz].mCoefficients[column];

                if (pCoefficient == 0.0 && mCoefficient == 0.0)
                {
                    continue;
                }

                for (std::size_t entry = 0; entry < dimension; ++entry)
                {
                    if (pCoefficient != 0.0)
                    {
                        ritzP[ritz][entry] += pCoefficient * pBasis[column][entry];
                        ritzPImages[ritz][entry] += pCoefficient * pImages[column][entry];
                    }

                    if (mCoefficient != 0.0)
                    {
                        ritzM[ritz][entry] += mCoefficient * mBasis[column][entry];
                        ritzMImages[ritz][entry] += mCoefficient * mImages[column][entry];
                    }
                }
            }
        }

        std::vector<std::vector<double>> residualP(keepCount);
        std::vector<std::vector<double>> residualM(keepCount);
        std::vector<double> residuals(keepCount, 0.0);

        for (std::size_t root = 0; root < keepCount; ++root)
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
        }

        bool residualConverged = true;
        bool energyConverged = havePrevious;

        for (const std::size_t root : activeRoots)
        {
            if (!(residuals[root] <= options.residualTolerance))
            {
                residualConverged = false;
            }

            if (root >= previousValues.size())
            {
                energyConverged = false;
            } else if (energyConverged &&
                       std::abs(ritzValues[root] - previousValues[root]) > options.energyTolerance)
            { energyConverged = false; }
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

        previousValues.assign(ritzValues.begin(), ritzValues.end());
        havePrevious = true;

        std::vector<std::vector<double>> correctionsP;
        std::vector<std::vector<double>> correctionsM;
        std::vector<int> correctionBlocks;
        correctionsP.reserve(activeRoots.size());
        correctionsM.reserve(activeRoots.size());
        correctionBlocks.reserve(activeRoots.size());

        for (const std::size_t root : activeRoots)
        {
            if (residuals[root] <= options.residualTolerance)
            {
                continue;
            }

            KeepBlock(residualP[root], rotationSpace, rootBlocks[root]);
            KeepBlock(residualM[root], rotationSpace, rootBlocks[root]);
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

            const bool preconditionedP = Orthonormalize(correctionP, pBasis, &correctionsP);
            const bool preconditionedM = Orthonormalize(correctionM, mBasis, &correctionsM);

            if (preconditionedP && preconditionedM)
            {
                correctionsP.push_back(std::move(correctionP));
                correctionsM.push_back(std::move(correctionM));
                correctionBlocks.push_back(rootBlocks[root]);
                continue;
            }

            std::vector<double> fallbackP = residualP[root];
            std::vector<double> fallbackM = residualM[root];
            const bool rawP = Orthonormalize(fallbackP, pBasis, &correctionsP);
            const bool rawM = Orthonormalize(fallbackM, mBasis, &correctionsM);

            if (rawP && rawM)
            {
                correctionsP.push_back(std::move(fallbackP));
                correctionsM.push_back(std::move(fallbackM));
                correctionBlocks.push_back(rootBlocks[root]);
            } else
            {
                result.droppedVectors += 2;
            }
        }

        if (correctionsP.empty())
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
            dimension,
            std::max(
                {options.maxSubspace, convergenceCount + options.guardRoots, maxActiveRoot + 1}));

        if (pBasis.size() + correctionsP.size() > effectiveCap)
        {
            std::vector<std::vector<double>> restartedP;
            std::vector<std::vector<double>> restartedPImages;
            std::vector<std::vector<double>> restartedM;
            std::vector<std::vector<double>> restartedMImages;
            std::vector<int> restartedBlocks;
            const auto orthonormalizePair = [](std::vector<double>& vector,
                                               std::vector<double>& image,
                                               const std::vector<std::vector<double>>& basis,
                                               const std::vector<std::vector<double>>& images) {
                const double originalNorm = Norm(vector);

                if (!(originalNorm > 0.0))
                {
                    return false;
                }

                for (std::size_t pass = 0; pass < 2; ++pass)
                {
                    for (std::size_t column = 0; column < basis.size(); ++column)
                    {
                        const double projection = Dot(vector, basis[column]);

                        for (std::size_t entry = 0; entry < vector.size(); ++entry)
                        {
                            vector[entry] -= projection * basis[column][entry];
                            image[entry] -= projection * images[column][entry];
                        }
                    }
                }

                const double norm = Norm(vector);

                if (!(norm > kOrthogonalizationFloor) ||
                    norm <= kOrthogonalizationRelativeFloor * originalNorm)
                {
                    return false;
                }

                for (std::size_t entry = 0; entry < vector.size(); ++entry)
                {
                    vector[entry] /= norm;
                    image[entry] /= norm;
                }

                return true;
            };

            for (std::size_t index = 0; index < ritzP.size(); ++index)
            {
                std::vector<double> pVector = ritzP[index];
                std::vector<double> pImage = ritzPImages[index];
                std::vector<double> mVector = ritzM[index];
                std::vector<double> mImage = ritzMImages[index];

                if (!orthonormalizePair(pVector, pImage, restartedP, restartedPImages))
                {
                    continue;
                }

                if (!orthonormalizePair(mVector, mImage, restartedM, restartedMImages))
                {
                    continue;
                }

                restartedP.push_back(std::move(pVector));
                restartedPImages.push_back(std::move(pImage));
                restartedM.push_back(std::move(mVector));
                restartedMImages.push_back(std::move(mImage));
                restartedBlocks.push_back(rootBlocks[index]);
            }

            pBasis = std::move(restartedP);
            pImages = std::move(restartedPImages);
            mBasis = std::move(restartedM);
            mImages = std::move(restartedMImages);
            basisBlocks = std::move(restartedBlocks);

            std::vector<std::vector<double>> filteredP;
            std::vector<std::vector<double>> filteredM;
            std::vector<int> filteredBlocks;

            for (std::size_t index = 0; index < correctionsP.size(); ++index)
            {
                std::vector<double> pVector = std::move(correctionsP[index]);
                std::vector<double> mVector = std::move(correctionsM[index]);
                const bool pKept = Orthonormalize(pVector, pBasis, &filteredP);
                const bool mKept = Orthonormalize(mVector, mBasis, &filteredM);

                if (pKept && mKept)
                {
                    filteredP.push_back(std::move(pVector));
                    filteredM.push_back(std::move(mVector));
                    filteredBlocks.push_back(correctionBlocks[index]);
                } else
                {
                    result.droppedVectors += 2;
                }
            }

            correctionsP = std::move(filteredP);
            correctionsM = std::move(filteredM);
            correctionBlocks = std::move(filteredBlocks);

            if (correctionsP.empty())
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
            result.droppedVectors += 2 * (correctionsP.size() - allowed);
            correctionsP.resize(allowed);
            correctionsM.resize(allowed);
            correctionBlocks.resize(allowed);
        }

        if (correctionsP.empty())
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

        if (correctionsP.size() != correctionsM.size() ||
            correctionBlocks.size() != correctionsP.size())
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "excitation solver: the RPA correction pairs diverged"});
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
            basisBlocks.push_back(correctionBlocks[index]);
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
