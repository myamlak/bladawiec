// The block CPHF solver's tests (block_solver.hpp): a dense symmetric
// operator driven through SolveBlock - the solution residual, the per-column
// iteration counts and counted applications, the deflation of a column that
// converges early, the unstable-operator and stagnation refusals and the input
// refusals.

#include "qcx/response/block_solver.hpp"
#include "qcx/response/refusals.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <span>
#include <string>
#include <vector>

namespace qcx::response {
namespace {

// A dense operator over a vector space with the three block combinations:
// (A + B), (A - B) and A, with the diagonal of A as the preconditioner.
class DenseOperator final : public PairedResponseOperator {
public:
    DenseOperator(const RotationSpace& space, Eigen::MatrixXd a, Eigen::MatrixXd b) :
        _space(space), _a(std::move(a)), _b(std::move(b)) {}

    const RotationSpace& Space() const noexcept override {
        return _space;
    }

    qcx::Result<PairedApplyStats> ApplyMany(ResponseSymmetry symmetry,
                                            std::span<const std::vector<double>> trial,
                                            std::span<std::vector<double>> sigma) const override {
        if (sigma.size() != trial.size())
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "a dense operator needs one output per trial"});
        }

        PairedApplyStats stats;
        stats.builderCalls = 1;
        stats.densities = trial.size();
        stats.quartetPasses = 1;

        const Eigen::MatrixXd matrix = symmetry == ResponseSymmetry::kPlus    ? _a + _b
                                       : symmetry == ResponseSymmetry::kMinus ? _a - _b
                                                                              : _a;
        const auto dimension = static_cast<Eigen::Index>(_space.Dimension());

        for (std::size_t index = 0; index < trial.size(); ++index)
        {
            const Eigen::Map<const Eigen::VectorXd> vector(trial[index].data(), dimension);
            const Eigen::VectorXd result = matrix * vector;
            sigma[index].assign(result.data(), result.data() + dimension);
        }

        return stats;
    }

    qcx::Result<std::vector<double>> Diagonal(ResponseSymmetry) const override {
        const auto dimension = static_cast<Eigen::Index>(_space.Dimension());
        std::vector<double> diagonal(static_cast<std::size_t>(dimension), 0.0);

        for (Eigen::Index index = 0; index < dimension; ++index)
        {
            diagonal[static_cast<std::size_t>(index)] = _a(index, index);
        }

        return diagonal;
    }

private:
    RotationSpace _space;
    Eigen::MatrixXd _a;
    Eigen::MatrixXd _b;
};

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): occupied and virtual counts.
RotationSpace SpaceOf(std::size_t occupied, std::size_t virt) {
    RotationSpace space;
    space.occupiedAlpha = occupied;
    space.virtualAlpha = virt;
    space.coupling = SpinCoupling::kSinglet;
    return space;
}

Eigen::MatrixXd SymmetricPositiveDefinite(std::size_t size) {
    Eigen::MatrixXd matrix =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(size), static_cast<Eigen::Index>(size));

    for (std::size_t row = 0; row < size; ++row)
    {
        for (std::size_t column = 0; column < size; ++column)
        {
            const double r = static_cast<double>(row);
            const double c = static_cast<double>(column);
            matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                0.3 * (r + 1.0) * (c + 1.0) * 0.1 + (row == column ? 1.0 + 0.2 * r : 0.0);
        }
    }

    return matrix;
}

TEST(BlockSolverTest, TheSolveRecoversTheKnownSolutionOfASymmetricOperator) {
    const RotationSpace space = SpaceOf(2, 2);
    const Eigen::MatrixXd a = SymmetricPositiveDefinite(space.Dimension());
    const Eigen::MatrixXd b = Eigen::MatrixXd::Zero(4, 4);
    const DenseOperator op(space, a, b);

    const Eigen::VectorXd firstTrue(4);
    const Eigen::VectorXd secondTrue = Eigen::VectorXd::Constant(4, 0.25);
    std::vector<double> first(4);
    std::vector<double> second(4);

    for (int entry = 0; entry < 4; ++entry)
    {
        first[static_cast<std::size_t>(entry)] = 0.1 * (entry + 1);
        second[static_cast<std::size_t>(entry)] = 0.25;
    }

    const Eigen::VectorXd firstSolution = Eigen::Map<const Eigen::VectorXd>(first.data(), 4);
    const Eigen::VectorXd secondSolution = Eigen::Map<const Eigen::VectorXd>(second.data(), 4);
    const Eigen::VectorXd firstRhs = a * firstSolution;
    const Eigen::VectorXd secondRhs = a * secondSolution;

    std::vector<double> rhsFirst(firstRhs.data(), firstRhs.data() + 4);
    std::vector<double> rhsSecond(secondRhs.data(), secondRhs.data() + 4);
    const std::array<std::vector<double>, 2> rhs = {rhsFirst, rhsSecond};

    BlockSolveOptions options;
    options.residualTolerance = 1e-10;
    options.maxIterations = 200;

    auto solved = SolveBlock(op, ResponseSymmetry::kPlus, rhs, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->solutions.size(), 2u);
    ASSERT_EQ(solved->iterations.size(), 2u);
    ASSERT_EQ(solved->residuals.size(), 2u);

    for (const double residual : solved->residuals)
    {
        EXPECT_LE(residual, options.residualTolerance);
    }

    for (std::size_t column = 0; column < 2; ++column)
    {
        const Eigen::Map<const Eigen::VectorXd> result(solved->solutions[column].data(), 4);
        const Eigen::VectorXd expected = column == 0 ? firstSolution : secondSolution;
        EXPECT_LT((result - expected).cwiseAbs().maxCoeff(), 1e-8) << column;
        EXPECT_GE(solved->iterations[column], 1u);
    }

    // One application call per iteration: the calls equal the slowest column's
    // iterations, and the densities count every active column served.
    const std::size_t slowest =
        *std::max_element(solved->iterations.begin(), solved->iterations.end());
    EXPECT_EQ(solved->work.builderCalls, slowest);
    EXPECT_GE(solved->work.densities, 2u * slowest);
    EXPECT_EQ(solved->work.quartetPasses, slowest);
}

TEST(BlockSolverTest, TheConvergedColumnLeavesTheBatch) {
    // A diagonal operator with one well-conditioned direction: the column along
    // it converges in one iteration and the other keeps going, so a later
    // application serves fewer columns than the first.
    const RotationSpace space = SpaceOf(1, 3);
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(3, 3);
    a(0, 0) = 10.0;
    a(1, 1) = 1.0;
    a(2, 2) = 3.0;
    Eigen::MatrixXd offDiagonal = Eigen::MatrixXd::Zero(3, 3);
    offDiagonal(1, 2) = 0.2;
    offDiagonal(2, 1) = 0.2;
    const Eigen::MatrixXd full = a + offDiagonal;
    const DenseOperator op(space, full, Eigen::MatrixXd::Zero(3, 3));

    std::vector<double> easy = {1.0, 0.0, 0.0};
    std::vector<double> hard = {0.0, 1.0, 1.0};
    const std::array<std::vector<double>, 2> rhs = {easy, hard};

    BlockSolveOptions options;
    options.residualTolerance = 1e-10;
    options.maxIterations = 200;

    auto solved = SolveBlock(op, ResponseSymmetry::kPlus, rhs, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    EXPECT_EQ(solved->iterations[0], 1u);
    EXPECT_GT(solved->iterations[1], 1u);
    EXPECT_EQ(solved->work.builderCalls, solved->iterations[1]);
    EXPECT_LT(solved->work.densities, 2u * solved->work.builderCalls);
}

TEST(BlockSolverTest, AnIndefiniteOperatorIsRefusedAsAnUnstableReference) {
    const RotationSpace space = SpaceOf(1, 2);
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(2, 2);
    a(0, 0) = 1.0;
    a(1, 1) = -1.0;
    const DenseOperator op(space, a, Eigen::MatrixXd::Zero(2, 2));

    const std::vector<double> rhsVector = {0.0, 1.0};
    const std::array<std::vector<double>, 1> rhs = {rhsVector};

    auto solved = SolveBlock(op, ResponseSymmetry::kPlus, rhs);
    ASSERT_FALSE(solved.has_value());
    EXPECT_EQ(solved.error().id, refusal::kReferenceUnstable.id);
}

TEST(BlockSolverTest, AnUnconvergedSolveIsRefusedAsStagnated) {
    const RotationSpace space = SpaceOf(2, 2);
    const Eigen::MatrixXd a = SymmetricPositiveDefinite(space.Dimension());
    const DenseOperator op(space, a, Eigen::MatrixXd::Zero(4, 4));

    const Eigen::VectorXd truth = Eigen::VectorXd::Ones(4);
    const Eigen::VectorXd rhsVector = a * truth;
    const std::vector<double> rhsFlat(rhsVector.data(), rhsVector.data() + 4);
    const std::array<std::vector<double>, 1> rhs = {rhsFlat};

    BlockSolveOptions options;
    options.residualTolerance = 1e-14;
    options.maxIterations = 1;

    auto solved = SolveBlock(op, ResponseSymmetry::kPlus, rhs, options);
    ASSERT_FALSE(solved.has_value());
    EXPECT_EQ(solved.error().id, refusal::kCphfStagnated.id);
}

TEST(BlockSolverTest, AZeroRightHandSideIsAlreadySolved) {
    const RotationSpace space = SpaceOf(2, 2);
    const Eigen::MatrixXd a = SymmetricPositiveDefinite(space.Dimension());
    const Eigen::MatrixXd b = Eigen::MatrixXd::Zero(4, 4);
    const DenseOperator op(space, a, b);
    const std::vector<std::vector<double>> rhs = {{0.0, 0.0, 0.0, 0.0}};
    BlockSolveOptions options;
    options.residualTolerance = 1e-10;
    const auto solved = SolveBlock(op, ResponseSymmetry::kPlus, rhs, options);

    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->solutions.size(), 1u);
    EXPECT_EQ(solved->solutions[0], rhs[0]);
    EXPECT_EQ(solved->iterations[0], 0u);
    ASSERT_EQ(solved->residuals.size(), 1u);
    EXPECT_EQ(solved->residuals[0], 0.0);
    EXPECT_EQ(solved->work.builderCalls, 0u);
}

TEST(BlockSolverTest, RejectsInvalidInputs) {
    const RotationSpace space = SpaceOf(1, 2);
    const Eigen::MatrixXd a = Eigen::MatrixXd::Identity(2, 2);
    const DenseOperator op(space, a, Eigen::MatrixXd::Zero(2, 2));

    auto empty = SolveBlock(op, ResponseSymmetry::kPlus, {});
    ASSERT_FALSE(empty.has_value());
    EXPECT_EQ(empty.error().code, qcx::ErrorCode::kInvalidArgument);

    const std::vector<double> wrongSize = {1.0};
    const std::array<std::vector<double>, 1> bad = {wrongSize};
    auto mismatch = SolveBlock(op, ResponseSymmetry::kPlus, bad);
    ASSERT_FALSE(mismatch.has_value());
    EXPECT_EQ(mismatch.error().code, qcx::ErrorCode::kInvalidArgument);

    BlockSolveOptions badOptions;
    badOptions.residualTolerance = 0.0;
    const std::vector<double> goodSize = {1.0, 2.0};
    const std::array<std::vector<double>, 1> good = {goodSize};
    auto refused = SolveBlock(op, ResponseSymmetry::kPlus, good, badOptions);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kInvalidArgument);
}

} // namespace
} // namespace qcx::response
