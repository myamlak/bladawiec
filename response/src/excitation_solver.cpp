#include "qcx/response/excitation_solver.hpp"

#include "internal/davidson_orthonormalization.hpp"
#include "internal/vector_store.hpp"
#include "qcx/response/refusals.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iomanip>
#include <limits>
#include <map>
#include <memory>
#include <span>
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
using internal::VectorList;
using internal::VectorStore;
using internal::WorkVectors;

using Status = qcx::Result<void>;

// Vectors of one or more lists that are at hand now: pointers into a list kept
// in memory, or buffers filled from files.
struct Loaded {
    std::vector<const std::vector<double>*> vectors;
    WorkVectors buffers;

    const std::vector<double>& operator[](std::size_t index) const {
        return *vectors[index];
    }
};

qcx::Result<Loaded> LoadRange(VectorStore& store,
                              const VectorList& list,
                              std::size_t begin,
                              std::size_t end) {
    Loaded loaded;
    std::vector<double> unused;

    if (store.UsesFiles())
    {
        loaded.buffers = WorkVectors(store, end - begin);
    }

    for (std::size_t index = begin; index < end; ++index)
    {
        auto read = list.Read(index, store.UsesFiles() ? loaded.buffers[index - begin] : unused);

        if (!read.has_value())
        {
            return std::unexpected(read.error());
        }

        loaded.vectors.push_back(*read);
    }

    return loaded;
}

// Calls visit(index, vector) for every vector of the list in order, holding
// one of them at a time.
template <typename Visit>
Status ForEach(VectorStore& store, const VectorList& list, std::size_t end, Visit&& visit) {
    WorkVectors buffer(store, store.UsesFiles() ? 1 : 0);
    std::vector<double> unused;

    for (std::size_t index = 0; index < end; ++index)
    {
        auto read = list.Read(index, store.UsesFiles() ? buffer[0] : unused);

        if (!read.has_value())
        {
            return std::unexpected(read.error());
        }

        visit(index, **read);
    }

    return {};
}

// Orthonormalises the vector against one or two orthonormal lists: two passes
// of modified Gram-Schmidt, then the two floors of
// davidson_orthonormalization.hpp. An image, when given with the images of the
// first list, takes the same combination. False when the direction is dropped.
qcx::Result<bool> Orthonormalize(VectorStore& store,
                                 std::vector<double>& vector,
                                 const VectorList& first,
                                 const VectorList* second = nullptr,
                                 std::vector<double>* image = nullptr,
                                 const VectorList* firstImages = nullptr) {
    const double originalNorm = Norm(vector);

    if (!(originalNorm > 0.0))
    {
        return false;
    }

    std::vector<double> projections(image != nullptr ? first.Size() : 0, 0.0);
    const auto project = [&](std::size_t index, const std::vector<double>& column) {
        const double projection = Dot(vector, column);

        for (std::size_t entry = 0; entry < vector.size(); ++entry)
        {
            vector[entry] -= projection * column[entry];
        }

        if (image != nullptr)
        {
            projections[index] = projection;
        }
    };

    for (std::size_t pass = 0; pass < 2; ++pass)
    {
        Status done = ForEach(store, first, first.Size(), project);

        if (done.has_value() && image != nullptr)
        {
            done = ForEach(store,
                           *firstImages,
                           first.Size(),
                           [&](std::size_t index, const std::vector<double>& column) {
                               for (std::size_t entry = 0; entry < image->size(); ++entry)
                               {
                                   (*image)[entry] -= projections[index] * column[entry];
                               }
                           });
        }

        if (done.has_value() && second != nullptr)
        {
            done = ForEach(store, *second, second->Size(), project);
        }

        if (!done.has_value())
        {
            return std::unexpected(done.error());
        }
    }

    const double norm = Norm(vector);

    if (!(norm > kOrthogonalizationFloor) || norm <= kOrthogonalizationRelativeFloor * originalNorm)
    {
        return false;
    }

    for (double& entry : vector)
    {
        entry /= norm;
    }

    if (image != nullptr)
    {
        for (double& entry : *image)
        {
            entry /= norm;
        }
    }

    return true;
}

// How many vectors are worked on at once.
std::size_t BlockOf(const ExcitationOptions& options, std::size_t count) {
    const std::size_t block = options.blockVectors == 0 ? count : options.blockVectors;
    return std::max<std::size_t>(1, std::min(block, count));
}

// Which entries of a product matrix are needed.
enum class Triangle : std::uint8_t { kBoth, kLower };

// Extends products(row, column) = <left[row], right[column]> from the leading
// `done` rows and columns to the full size of the lists. Old entries are kept:
// their vectors have not changed.
Status ExtendProducts(VectorStore& store,
                      const VectorList& left,
                      const VectorList& right,
                      std::size_t block,
                      Triangle triangle,
                      Eigen::MatrixXd& products) {
    const auto done = static_cast<std::size_t>(products.rows());
    const std::size_t size = left.Size();
    products.conservativeResize(static_cast<Eigen::Index>(size), static_cast<Eigen::Index>(size));

    for (std::size_t begin = done; begin < size && triangle == Triangle::kBoth; begin += block)
    {
        const std::size_t end = std::min(size, begin + block);
        auto columns = LoadRange(store, right, begin, end);

        if (!columns.has_value())
        {
            return std::unexpected(columns.error());
        }

        Status rows =
            ForEach(store, left, size, [&](std::size_t row, const std::vector<double>& vector) {
                for (std::size_t column = begin; column < end; ++column)
                {
                    products(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                        Dot(vector, (*columns)[column - begin]);
                }
            });

        if (!rows.has_value())
        {
            return rows;
        }
    }

    const std::size_t columnCount = triangle == Triangle::kBoth ? done : size;

    for (std::size_t begin = done; begin < size && columnCount > 0; begin += block)
    {
        const std::size_t end = std::min(size, begin + block);
        auto rows = LoadRange(store, left, begin, end);

        if (!rows.has_value())
        {
            return std::unexpected(rows.error());
        }

        Status columns = ForEach(
            store, right, columnCount, [&](std::size_t column, const std::vector<double>& vector) {
                for (std::size_t row = begin; row < end; ++row)
                {
                    products(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                        Dot((*rows)[row - begin], vector);
                }
            });

        if (!columns.has_value())
        {
            return columns;
        }
    }

    return {};
}

// targets[k] = sum over the list of coefficients(k)[index] * vector[index].
template <typename CoefficientsOf>
Status Combine(VectorStore& store,
               const VectorList& list,
               std::span<const std::size_t> roots,
               CoefficientsOf&& coefficientsOf,
               WorkVectors& targets) {
    return ForEach(
        store, list, list.Size(), [&](std::size_t index, const std::vector<double>& vector) {
            for (std::size_t target = 0; target < roots.size(); ++target)
            {
                const double coefficient = coefficientsOf(roots[target])[index];

                if (coefficient == 0.0)
                {
                    continue;
                }

                std::vector<double>& sum = targets[target];

                for (std::size_t entry = 0; entry < sum.size(); ++entry)
                {
                    sum[entry] += coefficient * vector[entry];
                }
            }
        });
}

// Calls work(begin, end) for consecutive blocks of [0, count).
template <typename Work> Status InBlocks(std::size_t count, std::size_t block, Work&& work) {
    for (std::size_t begin = 0; begin < count; begin += block)
    {
        Status done = work(begin, std::min(count, begin + block));

        if (!done.has_value())
        {
            return done;
        }
    }

    return {};
}

// Builds the initial seed basis. Diagonal unit guesses cover the lowest
// diagonal shell. When the rotation space declares symmetry blocks, every
// declared block not already fully covered by those units receives
// deterministic seeds: all uncovered coordinate units for a block of at most
// eight entries, otherwise one deterministic dense probe. Without declared
// blocks the unguessed coordinate complement is seeded exactly when it is no
// larger than the initial guess set (bounded extra work); a caller with larger
// decoupled blocks supplies RotationSpace::blockLabels.
struct InitialSeeds {
    VectorList vectors;
    std::vector<int> blocks;
};

qcx::Result<InitialSeeds> InitialBasisSeeds(VectorStore& store,
                                            const RotationSpace& space,
                                            const std::vector<std::size_t>& order,
                                            std::size_t guessCount) {
    const std::size_t dimension = space.Dimension();
    const bool blockAware = !space.blockLabels.empty();
    InitialSeeds seeds;
    seeds.vectors = store.NewList();
    constexpr std::size_t kBlockExhaustiveSeedLimit = 8;
    // Adds a seed unless the ones before it span it.
    const auto add = [&](std::vector<double> vector, int label, bool orthogonal) -> Status {
        if (!orthogonal)
        {
            auto kept = Orthonormalize(store, vector, seeds.vectors);

            if (!kept.has_value())
            {
                return std::unexpected(kept.error());
            }

            if (!*kept)
            {
                return {};
            }
        }

        seeds.blocks.push_back(label);
        return seeds.vectors.Append(std::move(vector));
    };

    for (std::size_t guess = 0; guess < guessCount; ++guess)
    {
        const std::size_t coordinate = order[guess];
        std::vector<double> unit(dimension, 0.0);
        unit[coordinate] = 1.0;
        Status added = add(std::move(unit), blockAware ? space.blockLabels[coordinate] : -1, true);

        if (!added.has_value())
        {
            return std::unexpected(added.error());
        }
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

                    Status added = add(std::move(unit), label, false);

                    if (!added.has_value())
                    {
                        return std::unexpected(added.error());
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

            Status added = add(std::move(probe), label, false);

            if (!added.has_value())
            {
                return std::unexpected(added.error());
            }
        }
    } else if (dimension - guessCount <= guessCount)
    {
        for (std::size_t position = guessCount; position < dimension; ++position)
        {
            std::vector<double> unit(dimension, 0.0);
            unit[order[position]] = 1.0;

            Status added = add(std::move(unit), -1, false);

            if (!added.has_value())
            {
                return std::unexpected(added.error());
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

// The parts of a solve that both methods share.
class Solve {
public:
    // Checks the input, orders the diagonal and opens the store.
    static qcx::Result<std::unique_ptr<Solve>> Create(const PairedResponseOperator& op,
                                                      ExcitationMethod method,
                                                      const ExcitationOptions& options);

    qcx::Result<ExcitationResult> RunTda();
    qcx::Result<ExcitationResult> RunRpa();

private:
    Solve(const PairedResponseOperator& op, const ExcitationOptions& options) :
        _op(op), _options(options), _dimension(op.Space().Dimension()),
        _blockAware(!op.Space().blockLabels.empty()) {}

    std::string Identity(ExcitationMethod method) const;
    std::size_t GuessCount() const;

    int LabelOf(std::size_t coordinate) const {
        return _blockAware ? _op.Space().blockLabels[coordinate] : -1;
    }

    // The next unit vectors on the diagonal, in every trial space at once.
    std::vector<double> Unit(std::size_t coordinate) const {
        std::vector<double> unit(_dimension, 0.0);
        unit[coordinate] = 1.0;
        return unit;
    }

    // Whether an entry belongs to the symmetry block of a root. A correction is
    // made of these entries alone: the residual has only rounding noise in the
    // others, and when the rest of it is as small, the normalisation would turn
    // the noise into a trial vector that couples the blocks.
    bool InBlock(std::size_t entry, int block) const {
        return !_blockAware || _op.Space().blockLabels[entry] == block;
    }

    double Preconditioned(double residual, std::size_t entry, double root) const {
        double denominator = _diagonal[entry] - root;

        if (std::abs(denominator) < kPreconditionerFloor)
        {
            denominator = denominator >= 0.0 ? kPreconditionerFloor : -kPreconditionerFloor;
        }

        return residual / denominator;
    }

    // Writes the state at the top of the iteration, and reads it back.
    Status Save(const std::vector<const VectorList*>& lists);
    bool Restore(const std::string& state);

    // The roots to converge: the wanted ones with their lookahead, and the
    // lowest one of every symmetry block.
    template <typename Root>
    std::vector<std::size_t> ActiveRoots(const std::vector<Root>& roots,
                                         std::size_t convergenceCount) const;

    // Whether the energies and residuals meet the tolerances.
    void Judge(const std::vector<std::size_t>& activeRoots,
               const std::vector<double>& values,
               const std::vector<double>& residuals,
               bool& residualConverged,
               bool& energyConverged);

    ExcitationResult Finish(std::vector<ExcitedState> states);

    std::string Diagnostic(const std::vector<double>& values,
                           std::size_t candidate,
                           std::size_t lastRequired) const {
        std::ostringstream message;
        message << SolverDiagnostic(values, _options.roots, candidate, lastRequired)
                << ", largest residual " << std::scientific << std::setprecision(3)
                << _largestResidual << ", " << _blocks.size() << " trial vectors in a space of "
                << _dimension;
        return message.str();
    }

    std::unexpected<qcx::Error> NotConverged(const std::string& message) const {
        return std::unexpected(
            qcx::Refuse(refusal::kExcitationNotConverged, "excitation solver: " + message));
    }

    const PairedResponseOperator& _op;
    const ExcitationOptions& _options;
    std::size_t _dimension = 0;
    bool _blockAware = false;
    std::vector<double> _diagonal;
    std::vector<std::size_t> _order; // Coordinates by ascending diagonal.
    std::unique_ptr<VectorStore> _store;

    // The state of the iteration, as a checkpoint keeps it.
    std::size_t _iteration = 0;
    std::size_t _nextGuess = 0;
    std::vector<int> _blocks; // Symmetry block of every trial vector.
    std::vector<double> _previousValues;
    bool _havePrevious = false;
    double _largestResidual = 0.0; // Over the roots of the last iteration.
    ExcitationResult _result;
};

qcx::Result<std::unique_ptr<Solve>> Solve::Create(const PairedResponseOperator& op,
                                                  ExcitationMethod method,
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

    std::unique_ptr<Solve> solve(new Solve(op, options));
    solve->_diagonal = std::move(*diagonal);
    solve->_order.resize(dimension);

    for (std::size_t entry = 0; entry < dimension; ++entry)
    {
        solve->_order[entry] = entry;
    }

    const std::vector<double>& values = solve->_diagonal;
    std::sort(
        solve->_order.begin(), solve->_order.end(), [&values](std::size_t left, std::size_t right) {
            return values[left] < values[right];
        });

    if (options.storage.directory.empty())
    {
        solve->_store = VectorStore::InMemory(dimension);
        return solve;
    }

    auto store = VectorStore::OnDisk(dimension,
                                     options.storage.directory,
                                     options.storage.diskLimitBytes,
                                     options.storage.resume,
                                     solve->Identity(method));

    if (!store.has_value())
    {
        return std::unexpected(store.error());
    }

    solve->_store = std::move(*store);
    return solve;
}

// One line that is equal for two solves exactly when one may continue the
// other: the method, every setting that steers the iteration, the diagonal and
// the caller's key. The iteration budget is left out, because raising it is a
// reason to continue.
std::string Solve::Identity(ExcitationMethod method) const {
    std::uint64_t hash = internal::HashBytes(_diagonal.data(), _diagonal.size() * sizeof(double));
    const std::vector<int>& labels = _op.Space().blockLabels;
    hash = internal::HashBytes(labels.data(), labels.size() * sizeof(int), hash);
    const std::string& key = _options.storage.runKey;
    hash = internal::HashBytes(key.data(), key.size(), hash);
    std::ostringstream text;
    text << (method == ExcitationMethod::kRpa ? "rpa" : "tda") << ' ' << _options.roots << ' '
         << _options.guardRoots << ' ' << std::bit_cast<std::uint64_t>(_options.residualTolerance)
         << ' ' << std::bit_cast<std::uint64_t>(_options.energyTolerance) << ' '
         << _options.maxSubspace << ' '
         << std::bit_cast<std::uint64_t>(_options.degenerateTolerance) << ' '
         << _options.signedRoots << ' ' << _options.blockVectors << ' ' << hash;
    return text.str();
}

// The guess set: max(2n, n + 8, n + 1) unit vectors on the lowest diagonal
// entries, completed over every degenerate diagonal shell of the last
// selected entry. The extra n + 1 vector is the first lookahead root; a
// larger final shell is grown dynamically below.
std::size_t Solve::GuessCount() const {
    const std::size_t requested = std::max({std::size_t{2} * _options.roots,
                                            _options.roots + 8,
                                            std::min(_dimension, _options.roots + 1)});
    std::size_t count = std::min(_dimension, requested);

    while (count < _dimension &&
           std::abs(_diagonal[_order[count]] - _diagonal[_order[count - 1]]) <=
               kDegenerateDiagonalTolerance)
    {
        ++count;
    }

    return count;
}

Status Solve::Save(const std::vector<const VectorList*>& lists) {
    if (!_store->UsesFiles())
    {
        return {};
    }

    std::ostringstream text;
    text << _iteration << ' ' << _nextGuess << ' ' << _result.guesses << ' '
         << _result.droppedVectors << ' ' << _havePrevious << ' ' << _previousValues.size();

    for (const double value : _previousValues)
    {
        text << ' ' << std::bit_cast<std::uint64_t>(value);
    }

    text << ' ' << _blocks.size();

    for (const int block : _blocks)
    {
        text << ' ' << block;
    }

    return _store->WriteCheckpoint(text.str(), lists);
}

bool Solve::Restore(const std::string& state) {
    std::istringstream text(state);
    std::size_t values = 0;
    std::size_t blocks = 0;
    text >> _iteration >> _nextGuess >> _result.guesses >> _result.droppedVectors >>
        _havePrevious >> values;

    for (std::size_t index = 0; index < values && text; ++index)
    {
        std::uint64_t bits = 0;
        text >> bits;
        _previousValues.push_back(std::bit_cast<double>(bits));
    }

    text >> blocks;

    for (std::size_t index = 0; index < blocks && text; ++index)
    {
        int block = 0;
        text >> block;
        _blocks.push_back(block);
    }

    _result.resumedIterations = _iteration;
    return static_cast<bool>(text);
}

template <typename Root>
std::vector<std::size_t> Solve::ActiveRoots(const std::vector<Root>& roots,
                                            std::size_t convergenceCount) const {
    std::vector<std::size_t> active;

    for (std::size_t root = 0; root < convergenceCount; ++root)
    {
        active.push_back(root);
    }

    if (!_blockAware)
    {
        return active;
    }

    std::map<int, std::size_t> lowestByBlock;

    for (std::size_t root = 0; root < roots.size(); ++root)
    {
        lowestByBlock.emplace(roots[root].block, root);
    }

    for (const auto& entry : lowestByBlock)
    {
        if (entry.second >= convergenceCount)
        {
            active.push_back(entry.second);
        }
    }

    std::sort(active.begin(), active.end());
    active.erase(std::unique(active.begin(), active.end()), active.end());
    return active;
}

void Solve::Judge(const std::vector<std::size_t>& activeRoots,
                  const std::vector<double>& values,
                  const std::vector<double>& residuals,
                  bool& residualConverged,
                  bool& energyConverged) {
    residualConverged = true;
    _largestResidual = 0.0;
    energyConverged = _havePrevious;

    for (const std::size_t root : activeRoots)
    {
        _largestResidual = std::max(_largestResidual, residuals[root]);

        if (!(residuals[root] <= _options.residualTolerance))
        {
            residualConverged = false;
        }

        if (root >= _previousValues.size() ||
            std::abs(values[root] - _previousValues[root]) > _options.energyTolerance)
        {
            energyConverged = false;
        }
    }
}

ExcitationResult Solve::Finish(std::vector<ExcitedState> states) {
    FinalizeResult(
        _result, std::move(states), _options.roots, _options.degenerateTolerance, _dimension);
    _store->RemoveCheckpoint();
    const internal::VectorStoreWork& work = _store->Work();
    _result.storage.vectorsWritten = work.vectorsWritten;
    _result.storage.vectorsRead = work.vectorsRead;
    _result.storage.bytesWritten = work.bytesWritten;
    _result.storage.bytesRead = work.bytesRead;
    _result.storage.peakDiskBytes = work.peakDiskBytes;
    _result.storage.peakMemoryBytes = work.peakMemoryBytes;
    _result.storage.checkpoints = work.checkpoints;
    return std::move(_result);
}

// The Ritz vectors of some roots with their images.
struct TammWindow {
    std::vector<std::size_t> roots;
    WorkVectors vectors;
    WorkVectors images;
};

qcx::Result<ExcitationResult> Solve::RunTda() {
    constexpr ResponseSymmetry kSymmetry = ResponseSymmetry::kTamm;
    VectorStore& store = *_store;
    VectorList basis = store.NewList();
    VectorList images = store.NewList();

    // Applies the operator to the first `count` new vectors and adds both.
    const auto grow = [&](VectorList& added, std::size_t count) -> Status {
        return InBlocks(
            count, BlockOf(_options, count), [&](std::size_t begin, std::size_t end) -> Status {
                WorkVectors trial(store, end - begin);
                WorkVectors image(store, end - begin);

                for (std::size_t index = begin; index < end; ++index)
                {
                    std::vector<double>& target = trial[index - begin];
                    auto read = added.Read(index, target);

                    if (!read.has_value())
                    {
                        return std::unexpected(read.error());
                    }

                    if (*read != &target)
                    {
                        target = **read;
                    }
                }

                auto applied = _op.ApplyMany(kSymmetry, trial.Vectors(), image.Vectors());

                if (!applied.has_value())
                {
                    return std::unexpected(applied.error());
                }

                AccumulateWork(_result.work, *applied);

                for (std::size_t index = 0; index < trial.Size(); ++index)
                {
                    Status kept = basis.Append(trial.Take(index));

                    if (kept.has_value())
                    {
                        kept = images.Append(image.Take(index));
                    }

                    if (!kept.has_value())
                    {
                        return kept;
                    }
                }

                return {};
            });
    };

    auto found = store.TakeCheckpoint();

    if (found.has_value())
    {
        if (found->lists.size() != 2 || !Restore(found->state) ||
            _blocks.size() != found->lists[0].Size() || _blocks.size() != found->lists[1].Size())
        {
            return std::unexpected(
                qcx::Refuse(refusal::kSubspaceFileCorrupt,
                            "excitation solver: the state in the checkpoint is not complete"));
        }

        basis = std::move(found->lists[0]);
        images = std::move(found->lists[1]);
    } else
    {
        _nextGuess = GuessCount();
        auto seeds = InitialBasisSeeds(store, _op.Space(), _order, _nextGuess);

        if (!seeds.has_value())
        {
            return std::unexpected(seeds.error());
        }

        _blocks = std::move(seeds->blocks);
        _result.guesses = seeds->vectors.Size();
        Status ready = grow(seeds->vectors, seeds->vectors.Size());

        if (ready.has_value())
        {
            ready = Save({&basis, &images});
        }

        if (!ready.has_value())
        {
            return std::unexpected(ready.error());
        }
    }

    const auto expandBasis = [&](std::size_t target) -> qcx::Result<bool> {
        VectorList units = store.NewList();

        while (basis.Size() + units.Size() < target && _nextGuess < _dimension)
        {
            const std::size_t coordinate = _order[_nextGuess];
            ++_nextGuess;
            std::vector<double> unit = Unit(coordinate);
            auto kept = Orthonormalize(store, unit, basis, &units);

            if (!kept.has_value())
            {
                return kept;
            }

            if (!*kept)
            {
                continue;
            }

            Status added = units.Append(std::move(unit));

            if (!added.has_value())
            {
                return std::unexpected(added.error());
            }

            _blocks.push_back(LabelOf(coordinate));
        }

        if (units.Size() == 0)
        {
            return false;
        }

        Status grown = grow(units, units.Size());

        if (!grown.has_value())
        {
            return std::unexpected(grown.error());
        }

        _result.guesses += units.Size();
        return true;
    };

    // Products <basis, images>, extended as the basis grows.
    Eigen::MatrixXd products;
    std::vector<double> lastValues;
    std::size_t lastRequired = _options.roots;
    std::size_t lastCandidate = _options.roots;

    while (_iteration < _options.maxIterations)
    {
        ++_iteration;
        const std::size_t subspace = basis.Size();
        Status extended =
            ExtendProducts(store,
                           images,
                           basis,
                           BlockOf(_options, subspace - static_cast<std::size_t>(products.rows())),
                           Triangle::kLower,
                           products);

        if (!extended.has_value())
        {
            return std::unexpected(extended.error());
        }

        // The operator is symmetric; the lower triangle stands for both.
        const Eigen::MatrixXd projected = products.selfadjointView<Eigen::Lower>();
        auto projectedRoots = DiagonalizeTammSubspace(projected, _blocks, _blockAware);

        if (!projectedRoots.has_value())
        {
            return std::unexpected(projectedRoots.error());
        }

        const std::vector<ProjectedRoot>& ritzRoots = *projectedRoots;

        if (!_options.signedRoots && !ritzRoots.empty() && ritzRoots.front().value < 0.0)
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
            std::max(_options.roots,
                     CompletedBoundaryCount(values, _options.roots, _options.degenerateTolerance));
        const std::size_t needed =
            std::min(_dimension,
                     requiredRoots < _dimension
                         ? requiredRoots + std::max<std::size_t>(1, _options.guardRoots)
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
                --_iteration;
                Status saved = Save({&basis, &images});

                if (!saved.has_value())
                {
                    return std::unexpected(saved.error());
                }

                continue;
            }

            return NotConverged("the subspace cannot supply the lookahead root " +
                                Diagnostic(values, needed, requiredRoots));
        }

        const std::size_t convergenceCount = needed;
        const std::vector<std::size_t> activeRoots = ActiveRoots(ritzRoots, convergenceCount);
        const std::size_t maxActiveRoot = activeRoots.back();
        const std::size_t keepCount = std::min(subspace,
                                               std::max({_options.roots + _options.guardRoots,
                                                         convergenceCount + _options.guardRoots,
                                                         maxActiveRoot + 1}));
        const std::size_t block = BlockOf(_options, keepCount);
        TammWindow window;

        // Makes the Ritz vectors and images of these roots available.
        const auto load = [&](std::span<const std::size_t> roots) -> Status {
            if (std::equal(roots.begin(), roots.end(), window.roots.begin(), window.roots.end()))
            {
                return {};
            }

            window = TammWindow{};
            window.vectors = WorkVectors(store, roots.size());
            window.images = WorkVectors(store, roots.size());
            const auto coefficients = [&](std::size_t root) -> const std::vector<double>& {
                return ritzRoots[root].coefficients;
            };
            Status combined = Combine(store, basis, roots, coefficients, window.vectors);

            if (combined.has_value())
            {
                combined = Combine(store, images, roots, coefficients, window.images);
            }

            window.roots.assign(roots.begin(), roots.end());
            return combined;
        };
        const auto residualAt = [&](std::size_t slot, std::size_t entry) {
            return window.images[slot][entry] -
                   values[window.roots[slot]] * window.vectors[slot][entry];
        };
        const std::span<const std::size_t> active(activeRoots);
        std::vector<double> residuals(keepCount, 0.0);
        Status judged =
            InBlocks(active.size(), block, [&](std::size_t begin, std::size_t end) -> Status {
                Status loaded = load(active.subspan(begin, end - begin));

                if (!loaded.has_value())
                {
                    return loaded;
                }

                for (std::size_t slot = 0; slot < window.roots.size(); ++slot)
                {
                    double squared = 0.0;

                    for (std::size_t entry = 0; entry < _dimension; ++entry)
                    {
                        const double residual = residualAt(slot, entry);
                        squared += residual * residual;
                    }

                    residuals[window.roots[slot]] = std::sqrt(squared);
                }

                return {};
            });

        if (!judged.has_value())
        {
            return std::unexpected(judged.error());
        }

        bool residualConverged = false;
        bool energyConverged = false;
        Judge(activeRoots, values, residuals, residualConverged, energyConverged);
        _result.iterations = _iteration;
        lastValues = values;
        lastRequired = requiredRoots;
        lastCandidate = convergenceCount;

        if (residualConverged && energyConverged)
        {
            std::vector<ExcitedState> states;
            Status collected =
                InBlocks(active.size(), block, [&](std::size_t begin, std::size_t end) -> Status {
                    if (activeRoots[begin] >= requiredRoots)
                    {
                        return {};
                    }

                    Status loaded = load(active.subspan(begin, end - begin));

                    if (!loaded.has_value())
                    {
                        return loaded;
                    }

                    for (std::size_t slot = 0; slot < window.roots.size(); ++slot)
                    {
                        const std::size_t root = window.roots[slot];

                        if (root < requiredRoots)
                        {
                            ExcitedState state;
                            state.energy = values[root];
                            state.x = window.vectors[slot];
                            state.residual = residuals[root];
                            states.push_back(std::move(state));
                        }
                    }

                    return {};
                });

            if (!collected.has_value())
            {
                return std::unexpected(collected.error());
            }

            return Finish(std::move(states));
        }

        _previousValues = values;
        _havePrevious = true;
        VectorList corrections = store.NewList();
        std::vector<int> correctionBlocks;
        Status corrected =
            InBlocks(active.size(), block, [&](std::size_t begin, std::size_t end) -> Status {
                const std::span<const std::size_t> roots = active.subspan(begin, end - begin);

                if (std::ranges::all_of(roots, [&](std::size_t root) {
                        return residuals[root] <= _options.residualTolerance;
                    }))
                {
                    return {};
                }

                Status loaded = load(roots);

                if (!loaded.has_value())
                {
                    return loaded;
                }

                for (std::size_t slot = 0; slot < window.roots.size(); ++slot)
                {
                    const std::size_t root = window.roots[slot];

                    if (residuals[root] <= _options.residualTolerance)
                    {
                        continue;
                    }

                    // The preconditioned residual, or the bare one when that
                    // direction is already in the basis.
                    bool kept = false;

                    for (const bool precondition : {true, false})
                    {
                        WorkVectors correction(store, 1);

                        for (std::size_t entry = 0; entry < _dimension; ++entry)
                        {
                            if (!InBlock(entry, ritzRoots[root].block))
                            {
                                continue;
                            }

                            const double residual = residualAt(slot, entry);
                            correction[0][entry] =
                                precondition ? Preconditioned(residual, entry, values[root])
                                             : residual;
                        }

                        auto accepted = Orthonormalize(store, correction[0], basis, &corrections);

                        if (!accepted.has_value())
                        {
                            return std::unexpected(accepted.error());
                        }

                        if (*accepted)
                        {
                            Status added = corrections.Append(correction.Take(0));

                            if (!added.has_value())
                            {
                                return added;
                            }

                            correctionBlocks.push_back(ritzRoots[root].block);
                            kept = true;
                            break;
                        }
                    }

                    if (!kept)
                    {
                        ++_result.droppedVectors;
                    }
                }

                return {};
            });

        if (!corrected.has_value())
        {
            return std::unexpected(corrected.error());
        }

        if (corrections.Size() == 0)
        {
            if (residualConverged)
            {
                continue;
            }

            return NotConverged("no correction direction survived orthogonalisation; the "
                                "iteration stagnated before reaching the residual tolerance (" +
                                Diagnostic(values, convergenceCount, requiredRoots) + ")");
        }

        const std::size_t effectiveCap = std::min(
            _dimension,
            std::max(
                {_options.maxSubspace, convergenceCount + _options.guardRoots, maxActiveRoot + 1}));

        if (subspace + corrections.Size() > effectiveCap)
        {
            VectorList restartedBasis = store.NewList();
            VectorList restartedImages = store.NewList();
            std::vector<std::size_t> kept(keepCount, 0);

            for (std::size_t root = 0; root < keepCount; ++root)
            {
                kept[root] = root;
            }

            Status restarted =
                InBlocks(keepCount, block, [&](std::size_t begin, std::size_t end) -> Status {
                    Status loaded =
                        load(std::span<const std::size_t>(kept).subspan(begin, end - begin));

                    for (std::size_t slot = 0; slot < window.roots.size() && loaded.has_value();
                         ++slot)
                    {
                        loaded = restartedBasis.Append(window.vectors.Take(slot));

                        if (loaded.has_value())
                        {
                            loaded = restartedImages.Append(window.images.Take(slot));
                        }
                    }

                    window = TammWindow{};
                    return loaded;
                });

            if (!restarted.has_value())
            {
                return std::unexpected(restarted.error());
            }

            basis = std::move(restartedBasis);
            images = std::move(restartedImages);
            products.resize(0, 0);
            _blocks.clear();

            for (const std::size_t root : kept)
            {
                _blocks.push_back(ritzRoots[root].block);
            }

            VectorList filtered = store.NewList();
            std::vector<int> filteredBlocks;

            for (std::size_t index = 0; index < corrections.Size(); ++index)
            {
                WorkVectors correction(store, 1);
                auto read = corrections.Read(index, correction[0]);

                if (!read.has_value())
                {
                    return std::unexpected(read.error());
                }

                if (*read != &correction[0])
                {
                    correction[0] = **read;
                }

                auto accepted = Orthonormalize(store, correction[0], basis, &filtered);

                if (!accepted.has_value())
                {
                    return std::unexpected(accepted.error());
                }

                if (!*accepted)
                {
                    ++_result.droppedVectors;
                    continue;
                }

                Status added = filtered.Append(correction.Take(0));

                if (!added.has_value())
                {
                    return std::unexpected(added.error());
                }

                filteredBlocks.push_back(correctionBlocks[index]);
            }

            corrections = std::move(filtered);
            correctionBlocks = std::move(filteredBlocks);

            if (corrections.Size() == 0)
            {
                return NotConverged("the restart produced no new direction before the "
                                    "residual tolerance was reached (" +
                                    Diagnostic(values, convergenceCount, requiredRoots) + ")");
            }
        }

        const std::size_t accepted = std::min(corrections.Size(), _dimension - basis.Size());
        _result.droppedVectors += corrections.Size() - accepted;

        if (accepted == 0)
        {
            if (residualConverged)
            {
                continue;
            }

            return NotConverged("the subspace spans the rotation space but the "
                                "residual tolerance is not met (" +
                                Diagnostic(values, convergenceCount, requiredRoots) + ")");
        }

        window = TammWindow{};
        Status grown = grow(corrections, accepted);
        _blocks.insert(_blocks.end(),
                       correctionBlocks.begin(),
                       correctionBlocks.begin() + static_cast<std::ptrdiff_t>(accepted));

        if (grown.has_value())
        {
            grown = Save({&basis, &images});
        }

        if (!grown.has_value())
        {
            return std::unexpected(grown.error());
        }
    }

    return NotConverged("the iteration reached its budget of " +
                        std::to_string(_options.maxIterations) +
                        " without meeting the residual and energy tolerances (" +
                        Diagnostic(lastValues, lastCandidate, lastRequired) + ")");
}

// Paired Ritz vectors of some roots with their images.
struct PairWindow {
    std::vector<std::size_t> roots;
    WorkVectors p;
    WorkVectors pImages;
    WorkVectors m;
    WorkVectors mImages;
};

// The trial vectors of one of the two spaces, or of both.
struct PairedLists {
    VectorList p;
    VectorList m;
};

qcx::Result<ExcitationResult> Solve::RunRpa() {
    VectorStore& store = *_store;
    PairedLists basis{store.NewList(), store.NewList()};
    PairedLists images{store.NewList(), store.NewList()};

    const auto copyInto =
        [](const VectorList& list, std::size_t index, std::vector<double>& target) -> Status {
        auto read = list.Read(index, target);

        if (!read.has_value())
        {
            return std::unexpected(read.error());
        }

        if (*read != &target)
        {
            target = **read;
        }

        return {};
    };

    // Applies the operator to the first `count` new pairs and adds them.
    const auto grow = [&](const VectorList& addedP, const VectorList& addedM, std::size_t count) {
        return InBlocks(
            count, BlockOf(_options, count), [&](std::size_t begin, std::size_t end) -> Status {
                PairWindow trial;
                trial.p = WorkVectors(store, end - begin);
                trial.pImages = WorkVectors(store, end - begin);
                trial.m = WorkVectors(store, end - begin);
                trial.mImages = WorkVectors(store, end - begin);
                Status done;

                for (std::size_t index = begin; index < end && done.has_value(); ++index)
                {
                    done = copyInto(addedP, index, trial.p[index - begin]);

                    if (done.has_value())
                    {
                        done = copyInto(addedM, index, trial.m[index - begin]);
                    }
                }

                if (!done.has_value())
                {
                    return done;
                }

                auto applied = _op.ApplyPairMany(trial.p.Vectors(),
                                                 trial.pImages.Vectors(),
                                                 trial.m.Vectors(),
                                                 trial.mImages.Vectors());

                if (!applied.has_value())
                {
                    return std::unexpected(applied.error());
                }

                AccumulateWork(_result.work, *applied);

                for (std::size_t index = 0; index < end - begin; ++index)
                {
                    for (auto [list, vectors] : {std::pair{&basis.p, &trial.p},
                                                 std::pair{&images.p, &trial.pImages},
                                                 std::pair{&basis.m, &trial.m},
                                                 std::pair{&images.m, &trial.mImages}})
                    {
                        done = list->Append(vectors->Take(index));

                        if (!done.has_value())
                        {
                            return done;
                        }
                    }
                }

                return {};
            });
    };
    const auto save = [&] { return Save({&basis.p, &images.p, &basis.m, &images.m}); };
    auto found = store.TakeCheckpoint();

    if (found.has_value())
    {
        bool complete = found->lists.size() == 4 && Restore(found->state);

        for (const VectorList& list : found->lists)
        {
            complete = complete && list.Size() == _blocks.size();
        }

        if (!complete)
        {
            return std::unexpected(
                qcx::Refuse(refusal::kSubspaceFileCorrupt,
                            "excitation solver: the state in the checkpoint is not complete"));
        }

        basis.p = std::move(found->lists[0]);
        images.p = std::move(found->lists[1]);
        basis.m = std::move(found->lists[2]);
        images.m = std::move(found->lists[3]);
    } else
    {
        _nextGuess = GuessCount();
        auto seeds = InitialBasisSeeds(store, _op.Space(), _order, _nextGuess);

        if (!seeds.has_value())
        {
            return std::unexpected(seeds.error());
        }

        _blocks = std::move(seeds->blocks);
        _result.guesses = seeds->vectors.Size();
        Status ready = grow(seeds->vectors, seeds->vectors, seeds->vectors.Size());

        if (ready.has_value())
        {
            ready = save();
        }

        if (!ready.has_value())
        {
            return std::unexpected(ready.error());
        }
    }

    // Orthonormalises a pair against its two bases and the pairs taken before
    // it, and keeps it when both directions survive.
    const auto accept =
        [&](std::vector<double> p, std::vector<double> m, PairedLists& taken) -> qcx::Result<bool> {
        auto keptP = Orthonormalize(store, p, basis.p, &taken.p);

        if (!keptP.has_value())
        {
            return keptP;
        }

        auto keptM = Orthonormalize(store, m, basis.m, &taken.m);

        if (!keptM.has_value())
        {
            return keptM;
        }

        if (!*keptP || !*keptM)
        {
            return false;
        }

        Status added = taken.p.Append(std::move(p));

        if (added.has_value())
        {
            added = taken.m.Append(std::move(m));
        }

        if (!added.has_value())
        {
            return std::unexpected(added.error());
        }

        return true;
    };

    const auto expandBases = [&](std::size_t target) -> qcx::Result<bool> {
        PairedLists units{store.NewList(), store.NewList()};

        while (basis.p.Size() + units.p.Size() < target && _nextGuess < _dimension)
        {
            const std::size_t coordinate = _order[_nextGuess];
            ++_nextGuess;
            auto kept = accept(Unit(coordinate), Unit(coordinate), units);

            if (!kept.has_value())
            {
                return kept;
            }

            if (*kept)
            {
                _blocks.push_back(LabelOf(coordinate));
            }
        }

        if (units.p.Size() == 0)
        {
            return false;
        }

        Status grown = grow(units.p, units.m, units.p.Size());

        if (!grown.has_value())
        {
            return std::unexpected(grown.error());
        }

        _result.guesses += units.p.Size();
        return true;
    };

    // Products of the trial vectors, extended as the bases grow.
    Eigen::MatrixXd plusProducts;
    Eigen::MatrixXd minusProducts;
    Eigen::MatrixXd overlap;
    std::vector<double> lastValues;
    std::size_t lastRequired = _options.roots;
    std::size_t lastCandidate = _options.roots;

    while (_iteration < _options.maxIterations)
    {
        ++_iteration;
        const std::size_t size = basis.p.Size();
        const std::size_t fresh =
            BlockOf(_options, size - static_cast<std::size_t>(overlap.rows()));
        Status extended =
            ExtendProducts(store, basis.p, images.p, fresh, Triangle::kBoth, plusProducts);

        if (extended.has_value())
        {
            extended =
                ExtendProducts(store, basis.m, images.m, fresh, Triangle::kBoth, minusProducts);
        }

        if (extended.has_value())
        {
            extended = ExtendProducts(store, basis.p, basis.m, fresh, Triangle::kBoth, overlap);
        }

        if (!extended.has_value())
        {
            return std::unexpected(extended.error());
        }

        const Eigen::MatrixXd gPlus = 0.5 * (plusProducts + plusProducts.transpose());
        const Eigen::MatrixXd gMinus = 0.5 * (minusProducts + minusProducts.transpose());
        auto projectedRoots = DiagonalizeRpaSubspace(gPlus, gMinus, overlap, _blocks, _blockAware);

        if (!projectedRoots.has_value())
        {
            return std::unexpected(projectedRoots.error());
        }

        const std::vector<RpaProjectedRoot>& ritzRoots = *projectedRoots;
        const std::size_t available = ritzRoots.size();
        std::vector<double> values(available, 0.0);

        for (std::size_t ritz = 0; ritz < available; ++ritz)
        {
            values[ritz] = ritzRoots[ritz].value;
        }

        const std::size_t requiredRoots =
            std::max(_options.roots,
                     CompletedBoundaryCount(values, _options.roots, _options.degenerateTolerance));
        const std::size_t needed =
            std::min(_dimension,
                     requiredRoots < _dimension
                         ? requiredRoots + std::max<std::size_t>(1, _options.guardRoots)
                         : requiredRoots);

        if (size < needed)
        {
            auto expanded = expandBases(needed);

            if (!expanded.has_value())
            {
                return std::unexpected(expanded.error());
            }

            if (*expanded)
            {
                --_iteration;
                Status saved = save();

                if (!saved.has_value())
                {
                    return std::unexpected(saved.error());
                }

                continue;
            }

            return NotConverged("the RPA subspaces cannot supply the lookahead root " +
                                Diagnostic(values, needed, requiredRoots));
        }

        const std::size_t convergenceCount = needed;
        const std::vector<std::size_t> activeRoots = ActiveRoots(ritzRoots, convergenceCount);
        const std::size_t maxActiveRoot = activeRoots.back();
        const std::size_t keepCount = std::min(available,
                                               std::max({_options.roots + _options.guardRoots,
                                                         convergenceCount + _options.guardRoots,
                                                         maxActiveRoot + 1}));

        for (std::size_t ritz = 0; ritz < keepCount; ++ritz)
        {
            if (!ritzRoots[ritz].positive)
            {
                return NotConverged("the projected RPA matrix has a zero singular value");
            }
        }

        const std::size_t block = BlockOf(_options, keepCount);
        PairWindow window;

        // Makes the Ritz pairs and images of these roots available.
        const auto load = [&](std::span<const std::size_t> roots) -> Status {
            if (std::equal(roots.begin(), roots.end(), window.roots.begin(), window.roots.end()))
            {
                return {};
            }

            window = PairWindow{};
            window.p = WorkVectors(store, roots.size());
            window.pImages = WorkVectors(store, roots.size());
            window.m = WorkVectors(store, roots.size());
            window.mImages = WorkVectors(store, roots.size());
            const auto ofP = [&](std::size_t root) -> const std::vector<double>& {
                return ritzRoots[root].pCoefficients;
            };
            const auto ofM = [&](std::size_t root) -> const std::vector<double>& {
                return ritzRoots[root].mCoefficients;
            };
            Status combined = Combine(store, basis.p, roots, ofP, window.p);

            if (combined.has_value())
            {
                combined = Combine(store, images.p, roots, ofP, window.pImages);
            }

            if (combined.has_value())
            {
                combined = Combine(store, basis.m, roots, ofM, window.m);
            }

            if (combined.has_value())
            {
                combined = Combine(store, images.m, roots, ofM, window.mImages);
            }

            window.roots.assign(roots.begin(), roots.end());
            return combined;
        };
        // (A + B) p - w m and (A - B) m - w p.
        const auto plusResidual = [&](std::size_t slot, std::size_t entry) {
            return window.pImages[slot][entry] - values[window.roots[slot]] * window.m[slot][entry];
        };
        const auto minusResidual = [&](std::size_t slot, std::size_t entry) {
            return window.mImages[slot][entry] - values[window.roots[slot]] * window.p[slot][entry];
        };
        const std::span<const std::size_t> active(activeRoots);
        std::vector<double> residuals(keepCount, 0.0);
        Status judged =
            InBlocks(active.size(), block, [&](std::size_t begin, std::size_t end) -> Status {
                Status loaded = load(active.subspan(begin, end - begin));

                if (!loaded.has_value())
                {
                    return loaded;
                }

                for (std::size_t slot = 0; slot < window.roots.size(); ++slot)
                {
                    double squaredP = 0.0;
                    double squaredM = 0.0;

                    for (std::size_t entry = 0; entry < _dimension; ++entry)
                    {
                        const double plus = plusResidual(slot, entry);
                        const double minus = minusResidual(slot, entry);
                        squaredP += plus * plus;
                        squaredM += minus * minus;
                    }

                    const std::size_t root = window.roots[slot];
                    residuals[root] = std::sqrt(0.5 * values[root] * (squaredP + squaredM));
                }

                return {};
            });

        if (!judged.has_value())
        {
            return std::unexpected(judged.error());
        }

        bool residualConverged = false;
        bool energyConverged = false;
        Judge(activeRoots, values, residuals, residualConverged, energyConverged);
        _result.iterations = _iteration;
        lastValues = values;
        lastRequired = requiredRoots;
        lastCandidate = convergenceCount;

        if (residualConverged && energyConverged)
        {
            std::vector<ExcitedState> states;
            Status collected =
                InBlocks(active.size(), block, [&](std::size_t begin, std::size_t end) -> Status {
                    if (activeRoots[begin] >= requiredRoots)
                    {
                        return {};
                    }

                    Status loaded = load(active.subspan(begin, end - begin));

                    if (!loaded.has_value())
                    {
                        return loaded;
                    }

                    for (std::size_t slot = 0; slot < window.roots.size(); ++slot)
                    {
                        const std::size_t root = window.roots[slot];

                        if (root >= requiredRoots)
                        {
                            continue;
                        }

                        ExcitedState state;
                        state.energy = values[root];
                        const double scale = 0.5 * std::sqrt(values[root]);
                        state.x.resize(_dimension, 0.0);
                        state.y.resize(_dimension, 0.0);

                        for (std::size_t entry = 0; entry < _dimension; ++entry)
                        {
                            state.x[entry] =
                                scale * (window.p[slot][entry] + window.m[slot][entry]);
                            state.y[entry] =
                                scale * (window.p[slot][entry] - window.m[slot][entry]);
                        }

                        state.residual = residuals[root];
                        states.push_back(std::move(state));
                    }

                    return {};
                });

            if (!collected.has_value())
            {
                return std::unexpected(collected.error());
            }

            return Finish(std::move(states));
        }

        _previousValues.assign(values.begin(),
                               values.begin() + static_cast<std::ptrdiff_t>(keepCount));
        _havePrevious = true;
        PairedLists corrections{store.NewList(), store.NewList()};
        std::vector<int> correctionBlocks;
        Status corrected =
            InBlocks(active.size(), block, [&](std::size_t begin, std::size_t end) -> Status {
                const std::span<const std::size_t> roots = active.subspan(begin, end - begin);

                if (std::ranges::all_of(roots, [&](std::size_t root) {
                        return residuals[root] <= _options.residualTolerance;
                    }))
                {
                    return {};
                }

                Status loaded = load(roots);

                if (!loaded.has_value())
                {
                    return loaded;
                }

                for (std::size_t slot = 0; slot < window.roots.size(); ++slot)
                {
                    const std::size_t root = window.roots[slot];

                    if (residuals[root] <= _options.residualTolerance)
                    {
                        continue;
                    }

                    // The preconditioned residuals, or the bare ones when one
                    // of the two directions is already in its basis.
                    bool kept = false;

                    for (const bool precondition : {true, false})
                    {
                        WorkVectors correction(store, 2);

                        for (std::size_t entry = 0; entry < _dimension; ++entry)
                        {
                            if (!InBlock(entry, ritzRoots[root].block))
                            {
                                continue;
                            }

                            const double plus = plusResidual(slot, entry);
                            const double minus = minusResidual(slot, entry);
                            correction[0][entry] =
                                precondition ? Preconditioned(plus, entry, values[root]) : plus;
                            correction[1][entry] =
                                precondition ? Preconditioned(minus, entry, values[root]) : minus;
                        }

                        auto accepted =
                            accept(std::move(correction[0]), std::move(correction[1]), corrections);

                        if (!accepted.has_value())
                        {
                            return std::unexpected(accepted.error());
                        }

                        if (*accepted)
                        {
                            correctionBlocks.push_back(ritzRoots[root].block);
                            kept = true;
                            break;
                        }
                    }

                    if (!kept)
                    {
                        _result.droppedVectors += 2;
                    }
                }

                return {};
            });

        if (!corrected.has_value())
        {
            return std::unexpected(corrected.error());
        }

        if (corrections.p.Size() == 0)
        {
            if (residualConverged)
            {
                continue;
            }

            return NotConverged("no RPA correction direction survived orthogonalisation; the "
                                "iteration stagnated before reaching the residual tolerance (" +
                                Diagnostic(values, convergenceCount, requiredRoots) + ")");
        }

        const std::size_t effectiveCap = std::min(
            _dimension,
            std::max(
                {_options.maxSubspace, convergenceCount + _options.guardRoots, maxActiveRoot + 1}));

        if (size + corrections.p.Size() > effectiveCap)
        {
            PairedLists restarted{store.NewList(), store.NewList()};
            PairedLists restartedImages{store.NewList(), store.NewList()};
            std::vector<int> restartedBlocks;
            std::vector<std::size_t> kept(keepCount, 0);

            for (std::size_t root = 0; root < keepCount; ++root)
            {
                kept[root] = root;
            }

            Status done =
                InBlocks(keepCount, block, [&](std::size_t begin, std::size_t end) -> Status {
                    Status loaded =
                        load(std::span<const std::size_t>(kept).subspan(begin, end - begin));

                    if (!loaded.has_value())
                    {
                        return loaded;
                    }

                    for (std::size_t slot = 0; slot < window.roots.size(); ++slot)
                    {
                        auto keptP = Orthonormalize(store,
                                                    window.p[slot],
                                                    restarted.p,
                                                    nullptr,
                                                    &window.pImages[slot],
                                                    &restartedImages.p);

                        if (!keptP.has_value())
                        {
                            return std::unexpected(keptP.error());
                        }

                        if (!*keptP)
                        {
                            continue;
                        }

                        auto keptM = Orthonormalize(store,
                                                    window.m[slot],
                                                    restarted.m,
                                                    nullptr,
                                                    &window.mImages[slot],
                                                    &restartedImages.m);

                        if (!keptM.has_value())
                        {
                            return std::unexpected(keptM.error());
                        }

                        if (!*keptM)
                        {
                            continue;
                        }

                        for (auto [list, vectors] :
                             {std::pair{&restarted.p, &window.p},
                              std::pair{&restartedImages.p, &window.pImages},
                              std::pair{&restarted.m, &window.m},
                              std::pair{&restartedImages.m, &window.mImages}})
                        {
                            Status added = list->Append(vectors->Take(slot));

                            if (!added.has_value())
                            {
                                return added;
                            }
                        }

                        restartedBlocks.push_back(ritzRoots[window.roots[slot]].block);
                    }

                    window = PairWindow{};
                    return {};
                });

            if (!done.has_value())
            {
                return std::unexpected(done.error());
            }

            basis = std::move(restarted);
            images = std::move(restartedImages);
            _blocks = std::move(restartedBlocks);
            plusProducts.resize(0, 0);
            minusProducts.resize(0, 0);
            overlap.resize(0, 0);
            PairedLists filtered{store.NewList(), store.NewList()};
            std::vector<int> filteredBlocks;

            for (std::size_t index = 0; index < corrections.p.Size(); ++index)
            {
                WorkVectors pair(store, 2);
                Status read = copyInto(corrections.p, index, pair[0]);

                if (read.has_value())
                {
                    read = copyInto(corrections.m, index, pair[1]);
                }

                if (!read.has_value())
                {
                    return std::unexpected(read.error());
                }

                auto accepted = accept(std::move(pair[0]), std::move(pair[1]), filtered);

                if (!accepted.has_value())
                {
                    return std::unexpected(accepted.error());
                }

                if (*accepted)
                {
                    filteredBlocks.push_back(correctionBlocks[index]);
                } else
                {
                    _result.droppedVectors += 2;
                }
            }

            corrections = std::move(filtered);
            correctionBlocks = std::move(filteredBlocks);

            if (corrections.p.Size() == 0)
            {
                if (residualConverged)
                {
                    continue;
                }

                return NotConverged("the RPA restart produced no new direction before the "
                                    "residual tolerance was reached (" +
                                    Diagnostic(values, convergenceCount, requiredRoots) + ")");
            }
        }

        const std::size_t accepted = std::min(corrections.p.Size(), _dimension - basis.p.Size());
        _result.droppedVectors += 2 * (corrections.p.Size() - accepted);

        if (accepted == 0)
        {
            if (residualConverged)
            {
                continue;
            }

            return NotConverged("the RPA subspaces span the rotation space but the residual "
                                "tolerance is not met (" +
                                Diagnostic(values, convergenceCount, requiredRoots) + ")");
        }

        window = PairWindow{};
        Status grown = grow(corrections.p, corrections.m, accepted);
        _blocks.insert(_blocks.end(),
                       correctionBlocks.begin(),
                       correctionBlocks.begin() + static_cast<std::ptrdiff_t>(accepted));

        if (grown.has_value())
        {
            grown = save();
        }

        if (!grown.has_value())
        {
            return std::unexpected(grown.error());
        }
    }

    return NotConverged("the RPA iteration reached its budget of " +
                        std::to_string(_options.maxIterations) +
                        " without meeting the residual and energy tolerances (" +
                        Diagnostic(lastValues, lastCandidate, lastRequired) + ")");
}

} // namespace

qcx::Result<ExcitationResult> SolveExcitations(const PairedResponseOperator& op,
                                               ExcitationMethod method,
                                               const ExcitationOptions& options) {
    if (method != ExcitationMethod::kTda && method != ExcitationMethod::kRpa)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "excitation solver: unknown excitation method"});
    }

    auto solve = Solve::Create(op, method, options);

    if (!solve.has_value())
    {
        return std::unexpected(solve.error());
    }

    return method == ExcitationMethod::kRpa ? (*solve)->RunRpa() : (*solve)->RunTda();
}

ExcitationStorageEstimate EstimateExcitationStorage(std::size_t dimension,
                                                    ExcitationMethod method,
                                                    const ExcitationOptions& options) {
    const std::uint64_t vector = static_cast<std::uint64_t>(dimension) * sizeof(double);
    const std::uint64_t pairs = method == ExcitationMethod::kRpa ? 2 : 1;
    const std::uint64_t guard = std::max<std::size_t>(1, options.guardRoots);
    const std::uint64_t kept =
        std::min<std::uint64_t>(dimension, options.roots + guard + options.guardRoots);
    const std::uint64_t guesses =
        std::min<std::uint64_t>(dimension, std::max(2 * options.roots, options.roots + 8));
    const std::uint64_t largest = std::min<std::uint64_t>(
        dimension, std::max<std::uint64_t>({options.maxSubspace, kept, guesses}));
    const std::uint64_t block = options.blockVectors == 0
                                    ? std::max(kept, guesses)
                                    : std::min<std::uint64_t>(options.blockVectors, largest);
    // Basis and images; at a restart the kept roots and the corrections are
    // written before the old ones go.
    const std::uint64_t stored = pairs * (2 * largest + 6 * kept);
    // Ritz vectors and images of a block, a correction and a read buffer.
    const std::uint64_t working = pairs * (2 * block + 1) + 1;
    ExcitationStorageEstimate estimate;
    estimate.memoryBytes = (working + (options.storage.directory.empty() ? stored : 0)) * vector;
    estimate.diskBytes = options.storage.directory.empty() ? 0 : stored * (vector + 64);
    return estimate;
}

} // namespace qcx::response
