// The lowest-eigenpair solver's tests: a dense symmetric operator driven
// through SolveLowestEigenpairs - agreement with dense diagonalisation, a
// negative lowest eigenvalue returned for a stability analysis rather than
// refused, the convergence and input refusals, and the counted work.

#include "qcx/response/eigen_solver.hpp"
#include "qcx/response/refusals.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <cstddef>
#include <gtest/gtest.h>
#include <span>
#include <string>
#include <vector>

namespace qcx::response {
namespace {

class DenseSymmetricOperator final : public PairedResponseOperator {
public:
    explicit DenseSymmetricOperator(Eigen::MatrixXd matrix) : _matrix(std::move(matrix)) {
        _space.occupiedAlpha = 1;
        _space.virtualAlpha = static_cast<std::size_t>(_matrix.rows());
        _space.coupling = SpinCoupling::kSinglet;
    }

    const RotationSpace& Space() const noexcept override {
        return _space;
    }

    qcx::Result<PairedApplyStats> ApplyMany(ResponseSymmetry symmetry,
                                            std::span<const std::vector<double>> trial,
                                            std::span<std::vector<double>> sigma) const override {
        if (symmetry != ResponseSymmetry::kPlus)
        {
            return std::unexpected(qcx::Refuse(refusal::kCombinationUnserved,
                                               "dense operator: only the plus channel is served"));
        }

        if (sigma.size() != trial.size())
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "dense operator: one output per trial is required"});
        }

        const auto dimension = _matrix.rows();
        PairedApplyStats stats;
        stats.builderCalls = 1;
        stats.densities = trial.size();
        stats.quartetPasses = 1;

        for (std::size_t index = 0; index < trial.size(); ++index)
        {
            if (trial[index].size() != static_cast<std::size_t>(dimension))
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "dense operator: trial size mismatch"});
            }

            const Eigen::Map<const Eigen::VectorXd> vector(trial[index].data(), dimension);
            const Eigen::VectorXd result = _matrix * vector;
            sigma[index].assign(result.data(), result.data() + dimension);
        }

        return stats;
    }

    qcx::Result<std::vector<double>> Diagonal(ResponseSymmetry) const override {
        std::vector<double> diagonal(static_cast<std::size_t>(_matrix.rows()), 0.0);

        for (Eigen::Index index = 0; index < _matrix.rows(); ++index)
        {
            diagonal[static_cast<std::size_t>(index)] = _matrix(index, index);
        }

        return diagonal;
    }

private:
    RotationSpace _space;
    Eigen::MatrixXd _matrix;
};

Eigen::MatrixXd CoupledMatrix() {
    constexpr Eigen::Index kDimension = 12;
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(kDimension, kDimension);

    for (Eigen::Index index = 0; index < kDimension; ++index)
    {
        matrix(index, index) = 0.2 + 0.07 * static_cast<double>(index);
    }

    matrix(0, 0) = -0.15;
    matrix(0, 3) = 0.06;
    matrix(3, 0) = 0.06;
    matrix(1, 4) = -0.05;
    matrix(4, 1) = -0.05;
    matrix(5, 8) = 0.04;
    matrix(8, 5) = 0.04;
    return matrix;
}

TEST(EigenSolverTest, TheLowestRootsMatchDenseDiagonalisation) {
    const Eigen::MatrixXd matrix = CoupledMatrix();
    const DenseSymmetricOperator op(matrix);
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> dense(matrix);
    ASSERT_EQ(dense.info(), Eigen::Success);

    DavidsonOptions options;
    options.residualTolerance = 1e-11;
    options.maxIterations = 100;
    options.maxSubspace = 32;
    options.initialGuessCount = 8;
    const auto solved = SolveLowestEigenpairs(op, ResponseSymmetry::kPlus, 2, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->eigenvalues.size(), 2u);
    ASSERT_EQ(solved->eigenvectors.size(), 2u);
    ASSERT_EQ(solved->residuals.size(), 2u);
    EXPECT_GE(solved->iterations, 1u);
    EXPECT_GT(solved->work.builderCalls, 0u);

    for (std::size_t root = 0; root < solved->eigenvalues.size(); ++root)
    {
        EXPECT_NEAR(
            solved->eigenvalues[root], dense.eigenvalues()(static_cast<Eigen::Index>(root)), 1e-9);
        EXPECT_LE(solved->residuals[root], options.residualTolerance);
        const Eigen::Map<const Eigen::VectorXd> vector(solved->eigenvectors[root].data(),
                                                       matrix.rows());
        EXPECT_LE((matrix * vector - solved->eigenvalues[root] * vector).norm(),
                  options.residualTolerance * 10.0);
        EXPECT_NEAR(vector.norm(), 1.0, 1e-10);
    }

    EXPECT_LE(solved->eigenvalues[0], solved->eigenvalues[1]);
}

TEST(EigenSolverTest, ANegativeLowestEigenvalueIsReturnedForStability) {
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(4, 4);
    matrix.diagonal() << 0.4, -0.2, 0.7, 0.1;
    const DenseSymmetricOperator op(matrix);

    DavidsonOptions options;
    options.residualTolerance = 1e-11;
    options.initialGuessCount = 4;
    const auto solved = SolveLowestEigenpairs(op, ResponseSymmetry::kPlus, 1, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->eigenvalues.size(), 1u);
    EXPECT_NEAR(solved->eigenvalues[0], -0.2, 1e-10);
    EXPECT_LE(solved->residuals[0], options.residualTolerance);
}

TEST(EigenSolverTest, AnExhaustedBudgetIsRefusedByName) {
    const Eigen::MatrixXd matrix = CoupledMatrix();
    const DenseSymmetricOperator op(matrix);

    DavidsonOptions options;
    options.residualTolerance = 1e-12;
    options.maxIterations = 1;
    options.initialGuessCount = 1;
    const auto solved = SolveLowestEigenpairs(op, ResponseSymmetry::kPlus, 2, options);
    ASSERT_FALSE(solved.has_value());
    EXPECT_EQ(solved.error().id, refusal::kDavidsonNotConverged.id);
}

TEST(EigenSolverTest, InvalidInputsAreRefused) {
    const Eigen::MatrixXd matrix = Eigen::MatrixXd::Identity(4, 4);
    const DenseSymmetricOperator op(matrix);
    DavidsonOptions options;

    EXPECT_FALSE(SolveLowestEigenpairs(op, ResponseSymmetry::kPlus, 0, options).has_value());
    EXPECT_FALSE(SolveLowestEigenpairs(op, ResponseSymmetry::kPlus, 5, options).has_value());

    options.residualTolerance = 0.0;
    const auto badTolerance = SolveLowestEigenpairs(op, ResponseSymmetry::kPlus, 1, options);
    ASSERT_FALSE(badTolerance.has_value());
    EXPECT_EQ(badTolerance.error().code, qcx::ErrorCode::kInvalidArgument);

    DavidsonOptions healthy;
    const auto minus = SolveLowestEigenpairs(op, ResponseSymmetry::kMinus, 1, healthy);
    EXPECT_FALSE(minus.has_value());
    EXPECT_EQ(minus.error().id, refusal::kCombinationUnserved.id);
}

} // namespace
} // namespace qcx::response
