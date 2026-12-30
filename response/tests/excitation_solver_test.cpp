// The excitation solver's tests (excitation_solver.hpp): the dense symmetric
// test-double operator pins the Davidson iteration against a full
// diagonalisation, the degenerate-guess-shell and restart rules, the
// instability and non-convergence refusals, and the one-application-per-
// iteration count; the water/STO-3G RHF reference pins the Tamm-Dancoff
// solver against the dense MO matrix assembled from the same integrals.

#include "../src/internal/davidson_orthonormalization.hpp"
#include "h2o_sto3g.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/eigen_solver.hpp"
#include "qcx/response/excitation_solver.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/response/refusals.hpp"
#include "qcx/scf/rhf.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Cholesky>
#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <memory>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace qcx::response {
namespace {

class DenseTammOperator final : public PairedResponseOperator {
public:
    DenseTammOperator(std::size_t dimension,
                      Eigen::MatrixXd matrix,
                      std::vector<int> blockLabels = {}) : _space(), _matrix(std::move(matrix)) {
        _space.occupiedAlpha = 1;
        _space.virtualAlpha = dimension;
        _space.coupling = SpinCoupling::kSinglet;
        _space.blockLabels = std::move(blockLabels);
    }

    const RotationSpace& Space() const noexcept override {
        return _space;
    }

    qcx::Result<PairedApplyStats> ApplyMany(ResponseSymmetry symmetry,
                                            std::span<const std::vector<double>> trial,
                                            std::span<std::vector<double>> sigma) const override {
        if (symmetry != ResponseSymmetry::kTamm)
        {
            return std::unexpected(
                qcx::Refuse(refusal::kCombinationUnserved, "dense test operator: kTamm only"));
        }

        if (sigma.size() != trial.size())
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "dense test operator: one sigma per "
                                              "trial"});
        }

        ++applyCalls;
        totalVectors += trial.size();
        PairedApplyStats stats;
        stats.builderCalls = 1;
        stats.densities = trial.size();
        stats.quartetPasses = 1;
        const Eigen::Index dimension = _matrix.rows();
        Eigen::VectorXd vector(dimension);

        for (std::size_t index = 0; index < trial.size(); ++index)
        {
            if (trial[index].size() != static_cast<std::size_t>(dimension))
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "dense test operator: trial size mismatch"});
            }

            for (Eigen::Index entry = 0; entry < dimension; ++entry)
            {
                vector(entry) = trial[index][static_cast<std::size_t>(entry)];
            }

            const Eigen::VectorXd image = _matrix * vector;
            sigma[index].assign(static_cast<std::size_t>(dimension), 0.0);

            for (Eigen::Index entry = 0; entry < dimension; ++entry)
            {
                sigma[index][static_cast<std::size_t>(entry)] = image(entry);
            }
        }

        return stats;
    }

    qcx::Result<std::vector<double>> Diagonal(ResponseSymmetry symmetry) const override {
        if (symmetry != ResponseSymmetry::kTamm)
        {
            return std::unexpected(
                qcx::Refuse(refusal::kCombinationUnserved, "dense test operator: kTamm only"));
        }

        std::vector<double> diagonal(static_cast<std::size_t>(_matrix.rows()), 0.0);

        for (Eigen::Index entry = 0; entry < _matrix.rows(); ++entry)
        {
            diagonal[static_cast<std::size_t>(entry)] = _matrix(entry, entry);
        }

        return diagonal;
    }

    mutable std::size_t applyCalls = 0;
    mutable std::size_t totalVectors = 0;

private:
    RotationSpace _space;
    Eigen::MatrixXd _matrix;
};

Eigen::MatrixXd OrthogonalMatrix(std::size_t dimension, unsigned seed) {
    Eigen::MatrixXd raw(static_cast<Eigen::Index>(dimension), static_cast<Eigen::Index>(dimension));
    double state = static_cast<double>(seed);

    for (Eigen::Index row = 0; row < raw.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < raw.cols(); ++column)
        {
            state = std::fmod(state * 1103515245.0 + 12345.0, 2147483648.0);
            raw(row, column) = state / 2147483648.0 - 0.5;
        }
    }

    Eigen::HouseholderQR<Eigen::MatrixXd> qr(raw);
    return qr.householderQ();
}

TEST(DavidsonOrthonormalizationTest, NearDependentDirectionsAreRejectedByBothFloors) {
    using internal::Orthonormalize;
    const std::vector<std::vector<double>> basis{{1.0, 0.0, 0.0}};

    // Tiny residual norm: rejected by the absolute floor even though the
    // relative ratio exceeds the relative floor.
    std::vector<double> small{1.0e-3, 5.0e-13, 0.0};
    EXPECT_FALSE(Orthonormalize(small, basis));

    // Large original vector with a residual component well above the absolute
    // floor but below the relative floor.
    std::vector<double> relative{1.0e6, 1.0e-5, 0.0};
    EXPECT_FALSE(Orthonormalize(relative, basis));

    // A direction far enough from the subspace is accepted and normalised.
    std::vector<double> accepted{1.0, 1.0e-8, 0.0};
    EXPECT_TRUE(Orthonormalize(accepted, basis));
    EXPECT_NEAR(accepted[0], 0.0, 1e-15);
    EXPECT_NEAR(accepted[1], 1.0, 1e-15);
    EXPECT_NEAR(accepted[2], 0.0, 1e-15);
}

TEST(ExcitationSolverTest, TheDenseSymmetricProblemIsSolvedToTheEigenvalues) {
    constexpr std::size_t kDimension = 30;
    constexpr std::size_t kRoots = 4;
    Eigen::VectorXd eigenvalues(kDimension);
    eigenvalues << 0.11, 0.17, 0.23, 0.29, 0.37, 0.5, 0.55, 0.6, 0.66, 0.71, 0.77, 0.83, 0.9, 0.97,
        1.05, 1.12, 1.2, 1.31, 1.42, 1.55, 1.7, 1.86, 2.03, 2.2, 2.4, 2.6, 2.9, 3.2, 3.6, 4.0;
    const Eigen::MatrixXd orthogonal = OrthogonalMatrix(kDimension, 7);
    const Eigen::MatrixXd matrix = orthogonal * eigenvalues.asDiagonal() * orthogonal.transpose();
    DenseTammOperator op(kDimension, matrix);

    ExcitationOptions options;
    options.roots = kRoots;
    options.guardRoots = 2;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), kRoots);
    EXPECT_EQ(solved->guesses, std::max<std::size_t>(2 * kRoots, kRoots + 8));

    for (std::size_t root = 0; root < kRoots; ++root)
    {
        EXPECT_NEAR(
            solved->states[root].energy, eigenvalues(static_cast<Eigen::Index>(root)), 1e-9);
        EXPECT_LE(solved->states[root].residual, options.residualTolerance);
        EXPECT_TRUE(solved->states[root].y.empty());

        Eigen::VectorXd vector(static_cast<Eigen::Index>(kDimension));

        for (std::size_t entry = 0; entry < kDimension; ++entry)
        {
            vector(static_cast<Eigen::Index>(entry)) = solved->states[root].x[entry];
        }

        const Eigen::VectorXd image = matrix * vector;
        const double residual = (image - solved->states[root].energy * vector).norm();
        EXPECT_LE(residual, options.residualTolerance * 10.0);
        EXPECT_NEAR(vector.norm(), 1.0, 1e-10);
    }

    // One operator application serves the guess batch and each correction
    // batch; a final confirmation pass that only measures the energy change
    // makes no application, so the application count is the iteration count
    // or one less.
    EXPECT_LE(op.applyCalls, solved->iterations);
    EXPECT_GE(op.applyCalls + 1, solved->iterations);
    EXPECT_GE(op.totalVectors, solved->guesses);
    EXPECT_EQ(solved->work.builderCalls, op.applyCalls);
}

TEST(ExcitationSolverTest, TheDegenerateGuessShellIsCompleted) {
    // Twelve distinct diagonal entries below a degenerate pair: the pair sits
    // at the boundary of the 13-vector guess (roots = 5 -> max(10, 13)).
    // Coupling the two degenerate states lowers one pair state to 0.22, below
    // every diagonal entry; a guess that held only one partner would converge
    // to the diagonal shell's exact eigenvectors with zero residual and miss
    // it.
    constexpr std::size_t kDimension = 14;
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(kDimension, kDimension);

    for (std::size_t entry = 0; entry < 12; ++entry)
    {
        matrix(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.30 + 0.001 * static_cast<double>(entry);
    }

    matrix(12, 12) = 0.32;
    matrix(13, 13) = 0.32;
    matrix(12, 13) = 0.1;
    matrix(13, 12) = 0.1;
    DenseTammOperator op(kDimension, matrix);

    ExcitationOptions options;
    options.roots = 5;
    options.guardRoots = 2;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 5u);
    EXPECT_EQ(solved->guesses, 14u);
    EXPECT_NEAR(solved->states[0].energy, 0.22, 1e-10);
    EXPECT_NEAR(solved->states[1].energy, 0.30, 1e-10);
    EXPECT_NEAR(solved->states[4].energy, 0.303, 1e-10);
}

TEST(ExcitationSolverTest, AHiddenBlockBelowTheDiagonalGuessIsStillFound) {
    // The first ten diagonal entries (0.40..0.409) fill the diagonal guess
    // (roots = 2 -> max(4, 10)).  A decoupled two-state block beyond them has
    // diagonal 0.45 but a coupled eigenstate at 0.25, below every guess.
    constexpr std::size_t kDimension = 12;
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(kDimension, kDimension);

    for (std::size_t entry = 0; entry < 10; ++entry)
    {
        matrix(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.40 + 0.001 * static_cast<double>(entry);
    }

    matrix(10, 10) = 0.45;
    matrix(11, 11) = 0.45;
    matrix(10, 11) = -0.20;
    matrix(11, 10) = -0.20;

    DenseTammOperator op(kDimension, matrix);
    ExcitationOptions options;
    options.roots = 2;
    options.guardRoots = 2;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 2u);
    EXPECT_NEAR(solved->states[0].energy, 0.25, 1e-10);
    EXPECT_NEAR(solved->states[1].energy, 0.40, 1e-10);
    EXPECT_EQ(solved->guesses, 12u);
}

TEST(ExcitationSolverTest, TheLookaheadConvergesAGuardRootOutsideTheDiagonalGuess) {
    // Ten diagonal units (0.10..0.19) fill the initial guess (roots = 2 ->
    // max(4, 10)).  Coordinate 3 couples to unguessed coordinate 10, so the
    // coupled eigenstate lies below every diagonal entry.  That coupling sits
    // in the fourth Ritz root, beyond the first lookahead root: only
    // convergence of the whole guard set exposes it and adds coordinate 10.
    constexpr std::size_t kDimension = 22;
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(kDimension, kDimension);

    for (std::size_t entry = 0; entry < 10; ++entry)
    {
        matrix(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.10 + 0.01 * static_cast<double>(entry);
    }

    matrix(10, 10) = 0.30;

    for (std::size_t entry = 11; entry < kDimension; ++entry)
    {
        matrix(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.31 + 0.01 * static_cast<double>(entry - 11);
    }

    matrix(3, 10) = -0.10;
    matrix(10, 3) = -0.10;
    DenseTammOperator op(kDimension, matrix);

    ExcitationOptions options;
    options.roots = 2;
    options.guardRoots = 3;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 2u);
    const double lowest = 0.215 - std::sqrt(0.085 * 0.085 + 0.10 * 0.10);
    EXPECT_NEAR(solved->states[0].energy, lowest, 1e-10);
    EXPECT_NEAR(solved->states[1].energy, 0.10, 1e-10);
    EXPECT_EQ(solved->guesses, 10u);
}

TEST(ExcitationSolverTest, TheSymmetryBlockProbeSeedsADecoupledHiddenBlock) {
    constexpr std::size_t kDimension = 24;
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(kDimension, kDimension);
    std::vector<int> blocks(kDimension, 0);

    for (std::size_t entry = 0; entry < 10; ++entry)
    {
        matrix(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.40 + 0.001 * static_cast<double>(entry);
    }

    matrix(10, 10) = 0.45;
    matrix(11, 11) = 0.45;
    matrix(10, 11) = -0.20;
    matrix(11, 10) = -0.20;
    blocks[10] = 1;
    blocks[11] = 1;

    for (std::size_t entry = 12; entry < kDimension; ++entry)
    {
        matrix(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.80 + 0.01 * static_cast<double>(entry - 12);
        blocks[entry] = 2;
    }

    DenseTammOperator op(kDimension, matrix, blocks);
    ExcitationOptions options;
    options.roots = 2;
    options.guardRoots = 2;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 2u);
    EXPECT_NEAR(solved->states[0].energy, 0.25, 1e-10);
    EXPECT_NEAR(solved->states[1].energy, 0.40, 1e-10);
    EXPECT_EQ(solved->guesses, 13u);
}

TEST(ExcitationSolverTest, ADegeneratePairCutByTheRequestedCountIsReturnedWhole) {
    // A degenerate pair sits at the boundary: roots = 2 lands on 0.40 and
    // 0.40, but the second requested root is the first member of the pair.
    // The solve must return both partners and mark the completed count.
    constexpr std::size_t kDimension = 12;
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(kDimension, kDimension);
    matrix(0, 0) = 0.20;
    matrix(1, 1) = 0.40;
    matrix(2, 2) = 0.40;

    for (std::size_t entry = 3; entry < kDimension; ++entry)
    {
        matrix(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.55 + 0.05 * static_cast<double>(entry);
    }

    DenseTammOperator op(kDimension, matrix);
    ExcitationOptions options;
    options.roots = 2;
    options.guardRoots = 2;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 3u);
    EXPECT_EQ(solved->rootsRequested, 2u);
    EXPECT_EQ(solved->rootsReturned, 3u);
    EXPECT_EQ(solved->rootsCompleted, 1u);
    EXPECT_NEAR(solved->states[0].energy, 0.20, 1e-10);
    EXPECT_NEAR(solved->states[1].energy, 0.40, 1e-10);
    EXPECT_NEAR(solved->states[2].energy, 0.40, 1e-10);

    for (const ExcitedState& state : solved->states)
    {
        EXPECT_LE(state.residual, options.residualTolerance);
    }

    // A cutoff that does not split a set returns exactly the requested roots.
    options.roots = 1;
    auto single = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(single.has_value()) << single.error().message;
    ASSERT_EQ(single->states.size(), 1u);
    EXPECT_EQ(single->rootsCompleted, 0u);
}

TEST(ExcitationSolverTest, TheRestartReproducesTheDenseEigenvalues) {
    constexpr std::size_t kDimension = 40;
    constexpr std::size_t kRoots = 3;
    Eigen::VectorXd eigenvalues(kDimension);

    for (std::size_t index = 0; index < kDimension; ++index)
    {
        eigenvalues(static_cast<Eigen::Index>(index)) = 0.2 + 0.05 * static_cast<double>(index);
    }

    const Eigen::MatrixXd orthogonal = OrthogonalMatrix(kDimension, 19);
    const Eigen::MatrixXd matrix = orthogonal * eigenvalues.asDiagonal() * orthogonal.transpose();
    DenseTammOperator op(kDimension, matrix);

    ExcitationOptions options;
    options.roots = kRoots;
    options.guardRoots = 1;
    options.maxSubspace = 14;
    options.residualTolerance = 1e-10;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), kRoots);

    for (std::size_t root = 0; root < kRoots; ++root)
    {
        EXPECT_NEAR(
            solved->states[root].energy, eigenvalues(static_cast<Eigen::Index>(root)), 1e-8);
    }

    EXPECT_GT(solved->iterations, 2u);
}

TEST(ExcitationSolverTest, ANegativeRitzValueIsRefusedAsAnUnstableReference) {
    constexpr std::size_t kDimension = 12;
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(kDimension, kDimension);
    matrix(0, 0) = -0.03;
    matrix(1, 1) = 0.2;

    for (std::size_t entry = 2; entry < kDimension; ++entry)
    {
        matrix(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.3 + 0.05 * static_cast<double>(entry);
    }

    DenseTammOperator op(kDimension, matrix);
    auto solved = SolveExcitations(op, ExcitationMethod::kTda, ExcitationOptions{});
    ASSERT_FALSE(solved.has_value());
    EXPECT_EQ(solved.error().id, refusal::kReferenceUnstable.id);
    EXPECT_EQ(solved.error().code, qcx::ErrorCode::kInvalidArgument);
}

TEST(ExcitationSolverTest, TheBudgetRefusalNamesTheSolver) {
    constexpr std::size_t kDimension = 30;
    Eigen::VectorXd eigenvalues(kDimension);

    for (std::size_t index = 0; index < kDimension; ++index)
    {
        eigenvalues(static_cast<Eigen::Index>(index)) = 0.2 + 0.07 * static_cast<double>(index);
    }

    const Eigen::MatrixXd orthogonal = OrthogonalMatrix(kDimension, 3);
    const Eigen::MatrixXd matrix = orthogonal * eigenvalues.asDiagonal() * orthogonal.transpose();
    DenseTammOperator op(kDimension, matrix);
    ExcitationOptions options;
    options.roots = 4;
    options.maxIterations = 1;
    options.residualTolerance = 1e-12;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_FALSE(solved.has_value());
    EXPECT_EQ(solved.error().id, refusal::kExcitationNotConverged.id);
    EXPECT_EQ(solved.error().code, qcx::ErrorCode::kConvergenceFailure);
}

TEST(ExcitationSolverTest, InvalidSettingsAreRefused) {
    DenseTammOperator op(4, Eigen::MatrixXd::Identity(4, 4));
    ExcitationOptions options;
    options.roots = 0;
    EXPECT_FALSE(SolveExcitations(op, ExcitationMethod::kTda, options).has_value());
    options = {};
    options.roots = 5;
    EXPECT_FALSE(SolveExcitations(op, ExcitationMethod::kTda, options).has_value());
    options = {};
    options.residualTolerance = 0.0;
    EXPECT_FALSE(SolveExcitations(op, ExcitationMethod::kTda, options).has_value());
}

struct WaterTdaFixture {
    Eigen::MatrixXd matrixSinglet;
    Eigen::MatrixXd matrixTriplet;
    ResponseReference reference;
    std::vector<double> mo;
    std::size_t numBasisFunctions = 0;
    std::size_t occupied = 0;
    std::size_t virtuals = 0;
    std::size_t dimension = 0;
    bool ok = false;
};

WaterTdaFixture MakeWaterFixture() {
    WaterTdaFixture fixture;
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    const auto molecule = qcx::testing::MakeH2oSto3g();

    if (!basis.has_value() || !molecule.has_value())
    {
        return fixture;
    }

    const auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    const auto kinetic = qcx::integrals::BuildKineticMatrix(*molecule, *basis);
    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(*molecule, *basis);
    const auto eri = qcx::integrals::BuildEriTensorGeneral(*molecule, *basis);

    if (!overlap.has_value() || !kinetic.has_value() || !nuclear.has_value() || !eri.has_value())
    {
        return fixture;
    }

    const Eigen::MatrixXd overlapMatrix = qcx::testing::ToMatrix(*overlap);
    const Eigen::MatrixXd core =
        qcx::testing::ToMatrix(*kinetic) + qcx::testing::ToMatrix(*nuclear);
    const auto scf = qcx::scf::RunRhfScf(*molecule, overlapMatrix, core, *eri);

    if (!scf.has_value() || !scf->converged)
    {
        return fixture;
    }

    const std::size_t n = static_cast<std::size_t>(scf->coefficients.rows());
    const std::size_t occupied = static_cast<std::size_t>(molecule->ElectronCount()) / 2;
    const std::size_t virtuals = n - occupied;
    fixture.dimension = occupied * virtuals;

    // The MO two-electron tensor and the Fock matrix.
    std::vector<double> mo(n * n * n * n, 0.0);

    for (std::size_t p = 0; p < n; ++p)
    {
        for (std::size_t q = 0; q < n; ++q)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    double value = 0.0;

                    for (std::size_t mu = 0; mu < n; ++mu)
                    {
                        for (std::size_t nu = 0; nu < n; ++nu)
                        {
                            for (std::size_t lambda = 0; lambda < n; ++lambda)
                            {
                                for (std::size_t sigma = 0; sigma < n; ++sigma)
                                {
                                    value += scf->coefficients(static_cast<Eigen::Index>(mu),
                                                               static_cast<Eigen::Index>(p)) *
                                             scf->coefficients(static_cast<Eigen::Index>(nu),
                                                               static_cast<Eigen::Index>(q)) *
                                             scf->coefficients(static_cast<Eigen::Index>(lambda),
                                                               static_cast<Eigen::Index>(r)) *
                                             scf->coefficients(static_cast<Eigen::Index>(sigma),
                                                               static_cast<Eigen::Index>(s)) *
                                             (*eri)(mu, nu, lambda, sigma);
                                }
                            }
                        }
                    }

                    mo[((p * n + q) * n + r) * n + s] = value;
                }
            }
        }
    }

    const auto eriAt = [&mo, n](std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
        return mo[((p * n + q) * n + r) * n + s];
    };
    const Eigen::MatrixXd density =
        2.0 * scf->coefficients.leftCols(static_cast<Eigen::Index>(occupied)) *
        scf->coefficients.leftCols(static_cast<Eigen::Index>(occupied)).transpose();
    Eigen::MatrixXd fock = core;

    for (std::size_t mu = 0; mu < n; ++mu)
    {
        for (std::size_t nu = 0; nu < n; ++nu)
        {
            double coulomb = 0.0;
            double exchange = 0.0;

            for (std::size_t lambda = 0; lambda < n; ++lambda)
            {
                for (std::size_t sigma = 0; sigma < n; ++sigma)
                {
                    coulomb +=
                        (*eri)(mu, nu, lambda, sigma) * density(static_cast<Eigen::Index>(lambda),
                                                                static_cast<Eigen::Index>(sigma));
                    exchange +=
                        (*eri)(mu, lambda, nu, sigma) * density(static_cast<Eigen::Index>(lambda),
                                                                static_cast<Eigen::Index>(sigma));
                }
            }

            fock(mu, nu) += coulomb - 0.5 * exchange;
        }
    }

    const Eigen::MatrixXd occupiedCoefficients =
        scf->coefficients.leftCols(static_cast<Eigen::Index>(occupied));
    const Eigen::MatrixXd virtualCoefficients =
        scf->coefficients.rightCols(static_cast<Eigen::Index>(virtuals));
    const Eigen::MatrixXd fockOcc = occupiedCoefficients.transpose() * fock * occupiedCoefficients;
    const Eigen::MatrixXd fockVir = virtualCoefficients.transpose() * fock * virtualCoefficients;

    fixture.reference.alpha.occupied = occupiedCoefficients;
    fixture.reference.alpha.virtuals = virtualCoefficients;
    fixture.reference.alpha.fockOcc = fockOcc;
    fixture.reference.alpha.fockVir = fockVir;
    fixture.reference.densityAlpha = 0.5 * density;
    fixture.reference.densityBeta = 0.5 * density;
    fixture.reference.exchange.fullRange = 1.0;
    fixture.mo = mo;
    fixture.numBasisFunctions = n;
    fixture.occupied = occupied;
    fixture.virtuals = virtuals;

    fixture.matrixSinglet = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(fixture.dimension),
                                                  static_cast<Eigen::Index>(fixture.dimension));
    fixture.matrixTriplet = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(fixture.dimension),
                                                  static_cast<Eigen::Index>(fixture.dimension));

    for (std::size_t i = 0; i < occupied; ++i)
    {
        for (std::size_t a = 0; a < virtuals; ++a)
        {
            const std::size_t row = i * virtuals + a;

            for (std::size_t j = 0; j < occupied; ++j)
            {
                for (std::size_t b = 0; b < virtuals; ++b)
                {
                    const std::size_t column = j * virtuals + b;
                    double diagonal = 0.0;

                    if (i == j)
                    {
                        diagonal +=
                            fockVir(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(b));
                    }

                    if (a == b)
                    {
                        diagonal -=
                            fockOcc(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
                    }

                    const double coulomb = eriAt(i, occupied + a, j, occupied + b);
                    const double exchange = eriAt(i, j, occupied + a, occupied + b);
                    fixture.matrixSinglet(row, column) = diagonal + 2.0 * coulomb - exchange;
                    fixture.matrixTriplet(row, column) = diagonal - exchange;
                }
            }
        }
    }

    fixture.ok = true;
    return fixture;
}

TEST(ExcitationSolverTest, TheWaterTammDancoffRootsMatchTheDenseMoMatrix) {
    const WaterTdaFixture fixture = MakeWaterFixture();
    ASSERT_TRUE(fixture.ok);
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    const auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(basis.has_value() && molecule.has_value());
    EXPECT_EQ(fixture.dimension, 10u);

    RotationSpace singletSpace;
    singletSpace.occupiedAlpha = 5;
    singletSpace.virtualAlpha = 2;
    singletSpace.coupling = SpinCoupling::kSinglet;
    RotationSpace tripletSpace = singletSpace;
    tripletSpace.coupling = SpinCoupling::kTriplet;

    auto singlet = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, singletSpace);
    auto triplet = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, tripletSpace);
    ASSERT_TRUE(singlet.has_value()) << singlet.error().message;
    ASSERT_TRUE(triplet.has_value()) << triplet.error().message;

    ExcitationOptions options;
    options.roots = 6;
    options.guardRoots = 2;
    options.residualTolerance = 1e-10;
    options.energyTolerance = 1e-10;

    for (const auto& [op, dense] : {std::pair<const DirectPairedResponse*, const Eigen::MatrixXd*>{
                                        &*singlet, &fixture.matrixSinglet},
                                    std::pair<const DirectPairedResponse*, const Eigen::MatrixXd*>{
                                        &*triplet, &fixture.matrixTriplet}})
    {
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(*dense);
        ASSERT_EQ(solver.info(), Eigen::Success);
        auto solved = SolveExcitations(*op, ExcitationMethod::kTda, options);
        ASSERT_TRUE(solved.has_value()) << solved.error().message;
        ASSERT_EQ(solved->states.size(), options.roots);

        for (std::size_t root = 0; root < options.roots; ++root)
        {
            EXPECT_NEAR(solved->states[root].energy,
                        solver.eigenvalues()(static_cast<Eigen::Index>(root)),
                        1e-9);
        }

        // One builder call per operator application: the full 10-vector
        // space fits one 32-request batch for the one-request Tamm-Dancoff
        // action.
        EXPECT_LE(solved->work.builderCalls, solved->iterations);
        EXPECT_GE(solved->work.builderCalls + 1, solved->iterations);
        EXPECT_LE(solved->work.densities, options.roots * solved->iterations + solved->guesses);
    }
}

class DenseRpaOperator final : public PairedResponseOperator {
public:
    DenseRpaOperator(RotationSpace space, Eigen::MatrixXd a, Eigen::MatrixXd b) :
        _space(std::move(space)), _a(std::move(a)), _b(std::move(b)) {}

    const RotationSpace& Space() const noexcept override {
        return _space;
    }

    qcx::Result<PairedApplyStats> ApplyMany(ResponseSymmetry symmetry,
                                            std::span<const std::vector<double>> trial,
                                            std::span<std::vector<double>> sigma) const override {
        if (sigma.size() != trial.size())
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument, "dense RPA operator: shape mismatch"});
        }

        Eigen::MatrixXd matrix;

        if (symmetry == ResponseSymmetry::kPlus)
        {
            matrix = _a + _b;
        } else if (symmetry == ResponseSymmetry::kMinus)
        {
            matrix = _a - _b;
        } else if (symmetry == ResponseSymmetry::kTamm)
        {
            matrix = _a;
        } else
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument, "dense RPA operator: bad symmetry"});
        }

        ++applyCalls;
        PairedApplyStats stats;
        stats.builderCalls = 1;
        stats.densities = trial.size();
        const auto dimension = matrix.rows();

        for (std::size_t index = 0; index < trial.size(); ++index)
        {
            if (trial[index].size() != static_cast<std::size_t>(dimension))
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "dense RPA operator: trial size mismatch"});
            }

            Eigen::VectorXd vector(dimension);

            for (Eigen::Index entry = 0; entry < dimension; ++entry)
            {
                vector(entry) = trial[index][static_cast<std::size_t>(entry)];
            }

            const Eigen::VectorXd image = matrix * vector;
            sigma[index].assign(static_cast<std::size_t>(dimension), 0.0);

            for (Eigen::Index entry = 0; entry < dimension; ++entry)
            {
                sigma[index][static_cast<std::size_t>(entry)] = image(entry);
            }
        }

        return stats;
    }

    qcx::Result<PairedApplyStats> ApplyPairMany(
        std::span<const std::vector<double>> plusTrial,
        std::span<std::vector<double>> plusSigma,
        std::span<const std::vector<double>> minusTrial,
        std::span<std::vector<double>> minusSigma) const override {
        if (plusSigma.size() != plusTrial.size() || minusSigma.size() != minusTrial.size())
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument, "dense RPA operator: shape mismatch"});
        }

        if (plusTrial.size() != minusTrial.size())
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "dense RPA operator: plus and minus trial counts "
                                              "differ"});
        }

        ++pairCalls;
        const Eigen::MatrixXd plusMatrix = _a + _b;
        const Eigen::MatrixXd minusMatrix = _a - _b;
        const auto dimension = _a.rows();

        const auto apply = [&dimension](const Eigen::MatrixXd& matrix,
                                        std::span<const std::vector<double>> trial,
                                        std::span<std::vector<double>> sigma) {
            for (std::size_t index = 0; index < trial.size(); ++index)
            {
                Eigen::VectorXd vector(dimension);

                for (Eigen::Index entry = 0; entry < dimension; ++entry)
                {
                    vector(entry) = trial[index][static_cast<std::size_t>(entry)];
                }

                const Eigen::VectorXd image = matrix * vector;
                sigma[index].assign(static_cast<std::size_t>(dimension), 0.0);

                for (Eigen::Index entry = 0; entry < dimension; ++entry)
                {
                    sigma[index][static_cast<std::size_t>(entry)] = image(entry);
                }
            }
        };
        apply(plusMatrix, plusTrial, plusSigma);
        apply(minusMatrix, minusTrial, minusSigma);
        PairedApplyStats stats;
        stats.builderCalls = 1;
        stats.densities = plusTrial.size() + minusTrial.size();
        return stats;
    }

    qcx::Result<std::vector<double>> Diagonal(ResponseSymmetry symmetry) const override {
        if (symmetry != ResponseSymmetry::kPlus && symmetry != ResponseSymmetry::kMinus &&
            symmetry != ResponseSymmetry::kTamm)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument, "dense RPA operator: bad symmetry"});
        }

        std::vector<double> diagonal(static_cast<std::size_t>(_a.rows()), 0.0);

        for (Eigen::Index entry = 0; entry < _a.rows(); ++entry)
        {
            diagonal[static_cast<std::size_t>(entry)] = _a(entry, entry);
        }

        return diagonal;
    }

    mutable std::size_t applyCalls = 0;
    mutable std::size_t pairCalls = 0;

private:
    RotationSpace _space;
    Eigen::MatrixXd _a;
    Eigen::MatrixXd _b;
};

std::vector<double> ExactRpaEnergies(const Eigen::MatrixXd& a,
                                     const Eigen::MatrixXd& b,
                                     std::size_t roots) {
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> minus(a - b);
    const Eigen::VectorXd rootValues = minus.eigenvalues().array().max(0.0).sqrt().matrix();
    const Eigen::MatrixXd sqrtS =
        minus.eigenvectors() * rootValues.asDiagonal() * minus.eigenvectors().transpose();
    const Eigen::MatrixXd hamiltonian = sqrtS * (a + b) * sqrtS;
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(hamiltonian);
    std::vector<double> energies;

    for (Eigen::Index entry = 0; entry < solver.eigenvalues().size(); ++entry)
    {
        const double value = solver.eigenvalues()(entry);

        if (value > 1e-14)
        {
            energies.push_back(std::sqrt(value));
        }
    }

    std::sort(energies.begin(), energies.end());
    energies.resize(std::min(roots, energies.size()));
    return energies;
}

TEST(ExcitationSolverTest, TheDenseRpaProblemMatchesTheGeneralizedEigenvalues) {
    constexpr std::size_t kDimension = 30;
    constexpr std::size_t kRoots = 4;
    const Eigen::MatrixXd orthogonal = OrthogonalMatrix(kDimension, 11);
    Eigen::VectorXd aValues(kDimension);
    Eigen::VectorXd bValues(kDimension);

    for (std::size_t entry = 0; entry < kDimension; ++entry)
    {
        aValues(static_cast<Eigen::Index>(entry)) = 0.4 + 0.05 * static_cast<double>(entry);
        bValues(static_cast<Eigen::Index>(entry)) = 0.04 * ((entry % 2 == 0) ? 1.0 : -1.0);
    }

    const Eigen::MatrixXd a = orthogonal * aValues.asDiagonal() * orthogonal.transpose();
    const Eigen::MatrixXd b = orthogonal * bValues.asDiagonal() * orthogonal.transpose();
    RotationSpace space;
    space.occupiedAlpha = 1;
    space.virtualAlpha = kDimension;
    space.coupling = SpinCoupling::kSinglet;
    DenseRpaOperator op(space, a, b);

    ExcitationOptions options;
    options.roots = kRoots;
    options.guardRoots = 2;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kRpa, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), kRoots);
    const std::vector<double> exact = ExactRpaEnergies(a, b, kRoots);
    ASSERT_EQ(exact.size(), kRoots);

    for (std::size_t root = 0; root < kRoots; ++root)
    {
        EXPECT_NEAR(solved->states[root].energy, exact[root], 1e-9);
        EXPECT_LE(solved->states[root].residual, options.residualTolerance);
        EXPECT_EQ(solved->states[root].x.size(), kDimension);
        EXPECT_EQ(solved->states[root].y.size(), kDimension);
        double norm = 0.0;

        for (std::size_t entry = 0; entry < kDimension; ++entry)
        {
            norm += solved->states[root].x[entry] * solved->states[root].x[entry] -
                    solved->states[root].y[entry] * solved->states[root].y[entry];
        }

        EXPECT_NEAR(norm, 1.0, 1e-10);
    }

    EXPECT_LE(op.pairCalls, solved->iterations);
    EXPECT_GE(op.pairCalls + 1, solved->iterations);
    EXPECT_EQ(solved->work.builderCalls, op.pairCalls);
}

TEST(ExcitationSolverTest, TheEigenSolverFallsBackToTheRawResidual) {
    // The lowest guessed state couples to an unguessed coordinate with a huge
    // diagonal entry.  Its preconditioned correction is scaled below the
    // orthonormalisation floor, so only the raw residual direction makes
    // progress.
    constexpr std::size_t kDimension = 12;
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(kDimension, kDimension);

    for (std::size_t entry = 0; entry < 8; ++entry)
    {
        a(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.10 + 0.01 * static_cast<double>(entry);
    }

    a(8, 8) = 1.0e12;
    a(9, 9) = 1.0e12;
    a(10, 10) = 1.0e12;
    a(11, 11) = 1.0e12;
    a(0, 8) = 1.0e-3;
    a(8, 0) = 1.0e-3;
    const Eigen::MatrixXd b = Eigen::MatrixXd::Zero(kDimension, kDimension);
    RotationSpace space;
    space.occupiedAlpha = 1;
    space.virtualAlpha = kDimension;
    space.coupling = SpinCoupling::kSinglet;
    DenseRpaOperator op(space, a, b);
    DavidsonOptions options;
    options.residualTolerance = 1e-11;
    options.initialGuessCount = 8;
    auto solved = SolveLowestEigenpairs(op, ResponseSymmetry::kPlus, 1, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->eigenvalues.size(), 1u);
    EXPECT_NEAR(solved->eigenvalues[0], 0.10, 1e-10);
    EXPECT_LE(solved->residuals[0], options.residualTolerance);
    EXPECT_GE(solved->iterations, 2u);
}

TEST(ExcitationSolverTest, TheRpaRestartKeepsPlusAndMinusBasesPaired) {
    constexpr std::size_t kDimension = 36;
    constexpr std::size_t kRoots = 3;
    const Eigen::MatrixXd orthogonal = OrthogonalMatrix(kDimension, 13);
    Eigen::VectorXd aValues(kDimension);
    Eigen::VectorXd bValues(kDimension);

    for (std::size_t entry = 0; entry < kDimension; ++entry)
    {
        aValues(static_cast<Eigen::Index>(entry)) = 0.4 + 0.04 * static_cast<double>(entry);
        bValues(static_cast<Eigen::Index>(entry)) = 0.03 * ((entry % 2 == 0) ? 1.0 : -1.0);
    }

    const Eigen::MatrixXd a = orthogonal * aValues.asDiagonal() * orthogonal.transpose();
    const Eigen::MatrixXd b = orthogonal * bValues.asDiagonal() * orthogonal.transpose();
    RotationSpace space;
    space.occupiedAlpha = 1;
    space.virtualAlpha = kDimension;
    space.coupling = SpinCoupling::kSinglet;
    DenseRpaOperator op(space, a, b);
    ExcitationOptions options;
    options.roots = kRoots;
    options.guardRoots = 1;
    options.maxSubspace = 14;
    options.residualTolerance = 1e-10;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kRpa, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), kRoots);
    const std::vector<double> exact = ExactRpaEnergies(a, b, kRoots);
    ASSERT_EQ(exact.size(), kRoots);

    for (std::size_t root = 0; root < kRoots; ++root)
    {
        EXPECT_NEAR(solved->states[root].energy, exact[root], 1e-8);
        EXPECT_LE(solved->states[root].residual, options.residualTolerance);
    }

    EXPECT_GT(solved->iterations, 2u);
    EXPECT_GT(op.pairCalls, 0u);
}

TEST(ExcitationSolverTest, TheRpaRawFallbackKeepsBothCorrectionSides) {
    constexpr std::size_t kDimension = 20;
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(kDimension, kDimension);

    for (std::size_t entry = 0; entry < 9; ++entry)
    {
        a(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.10 + 0.01 * static_cast<double>(entry);
    }

    for (std::size_t entry = 9; entry < kDimension; ++entry)
    {
        a(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) = 1.0e3;
    }

    a(0, 9) = 1.0e-10;
    a(9, 0) = 1.0e-10;
    const Eigen::MatrixXd b = Eigen::MatrixXd::Zero(kDimension, kDimension);
    RotationSpace space;
    space.occupiedAlpha = 1;
    space.virtualAlpha = kDimension;
    space.coupling = SpinCoupling::kSinglet;
    DenseRpaOperator op(space, a, b);
    ExcitationOptions options;
    options.roots = 1;
    options.guardRoots = 1;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kRpa, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 1u);
    EXPECT_NEAR(solved->states[0].energy, 0.10, 1e-10);
    EXPECT_LE(solved->states[0].residual, options.residualTolerance);
    EXPECT_GT(op.pairCalls, 0u);
}

TEST(ExcitationSolverTest, AHiddenRpaBlockBelowTheDiagonalGuessIsStillFound) {
    constexpr std::size_t kDimension = 12;
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(kDimension, kDimension);

    for (std::size_t entry = 0; entry < 10; ++entry)
    {
        a(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.40 + 0.001 * static_cast<double>(entry);
    }

    a(10, 10) = 0.45;
    a(11, 11) = 0.45;
    a(10, 11) = -0.20;
    a(11, 10) = -0.20;
    const Eigen::MatrixXd b = Eigen::MatrixXd::Zero(kDimension, kDimension);
    RotationSpace space;
    space.occupiedAlpha = 1;
    space.virtualAlpha = kDimension;
    space.coupling = SpinCoupling::kSinglet;
    DenseRpaOperator op(space, a, b);
    ExcitationOptions options;
    options.roots = 2;
    options.guardRoots = 2;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kRpa, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 2u);
    EXPECT_NEAR(solved->states[0].energy, 0.25, 1e-10);
    EXPECT_NEAR(solved->states[1].energy, 0.40, 1e-10);
    EXPECT_EQ(solved->guesses, 12u);
}

TEST(ExcitationSolverTest, TheRpaSymmetryBlockProbeSeedsADecoupledHiddenBlock) {
    constexpr std::size_t kDimension = 24;
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(kDimension, kDimension);
    std::vector<int> blocks(kDimension, 0);

    for (std::size_t entry = 0; entry < 10; ++entry)
    {
        a(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.40 + 0.001 * static_cast<double>(entry);
    }

    a(10, 10) = 0.45;
    a(11, 11) = 0.45;
    a(10, 11) = -0.20;
    a(11, 10) = -0.20;
    blocks[10] = 1;
    blocks[11] = 1;

    for (std::size_t entry = 12; entry < kDimension; ++entry)
    {
        a(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.80 + 0.01 * static_cast<double>(entry - 12);
        blocks[entry] = 2;
    }

    const Eigen::MatrixXd b = Eigen::MatrixXd::Zero(kDimension, kDimension);
    RotationSpace space;
    space.occupiedAlpha = 1;
    space.virtualAlpha = kDimension;
    space.coupling = SpinCoupling::kSinglet;
    space.blockLabels = blocks;
    DenseRpaOperator op(space, a, b);
    ExcitationOptions options;
    options.roots = 2;
    options.guardRoots = 2;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kRpa, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 2u);
    EXPECT_NEAR(solved->states[0].energy, 0.25, 1e-10);
    EXPECT_NEAR(solved->states[1].energy, 0.40, 1e-10);
    EXPECT_EQ(solved->guesses, 13u);
}

TEST(ExcitationSolverTest, ADegenerateRpaPairCutByTheRequestedCountIsReturnedWhole) {
    constexpr std::size_t kDimension = 12;
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(kDimension, kDimension);
    a(0, 0) = 0.20;
    a(1, 1) = 0.40;
    a(2, 2) = 0.40;

    for (std::size_t entry = 3; entry < kDimension; ++entry)
    {
        a(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.60 + 0.05 * static_cast<double>(entry);
    }

    const Eigen::MatrixXd b = Eigen::MatrixXd::Zero(kDimension, kDimension);
    RotationSpace space;
    space.occupiedAlpha = 1;
    space.virtualAlpha = kDimension;
    space.coupling = SpinCoupling::kSinglet;
    DenseRpaOperator op(space, a, b);
    ExcitationOptions options;
    options.roots = 2;
    options.guardRoots = 2;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kRpa, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 3u);
    EXPECT_EQ(solved->rootsRequested, 2u);
    EXPECT_EQ(solved->rootsCompleted, 1u);
    EXPECT_NEAR(solved->states[0].energy, 0.20, 1e-9);
    EXPECT_NEAR(solved->states[1].energy, 0.40, 1e-9);
    EXPECT_NEAR(solved->states[2].energy, 0.40, 1e-9);
}

TEST(ExcitationSolverTest, TheRpaInstabilityRefusalsNameBothDirections) {
    constexpr std::size_t kDimension = 6;
    const Eigen::MatrixXd a = Eigen::VectorXd::LinSpaced(kDimension, 1.0, 6.0).asDiagonal();
    RotationSpace space;
    space.occupiedAlpha = 1;
    space.virtualAlpha = kDimension;
    space.coupling = SpinCoupling::kSinglet;
    ExcitationOptions options;
    options.roots = 1;
    options.guardRoots = 2;

    Eigen::MatrixXd bMinus = Eigen::MatrixXd::Zero(kDimension, kDimension);
    bMinus(0, 0) = 1.5;
    DenseRpaOperator minusOperator(space, a, bMinus);
    auto minus = SolveExcitations(minusOperator, ExcitationMethod::kRpa, options);
    ASSERT_FALSE(minus.has_value());
    EXPECT_EQ(minus.error().id, refusal::kReferenceUnstable.id);

    Eigen::MatrixXd bPlus = Eigen::MatrixXd::Zero(kDimension, kDimension);
    bPlus(0, 0) = -1.5;
    DenseRpaOperator plusOperator(space, a, bPlus);
    auto plus = SolveExcitations(plusOperator, ExcitationMethod::kRpa, options);
    ASSERT_FALSE(plus.has_value());
    EXPECT_EQ(plus.error().id, refusal::kReferenceUnstable.id);
}

TEST(ExcitationSolverTest, TheWaterRpaMatchesTheDensePairedProblemAndDropsB) {
    const WaterTdaFixture fixture = MakeWaterFixture();
    ASSERT_TRUE(fixture.ok);
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    const auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(basis.has_value() && molecule.has_value());
    const auto eriAt = [&fixture](std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
        const std::size_t n = fixture.numBasisFunctions;
        return fixture.mo[((p * n + q) * n + r) * n + s];
    };
    const std::size_t occupied = fixture.occupied;
    const std::size_t virtuals = fixture.virtuals;
    const std::size_t dimension = fixture.dimension;

    for (const bool singlet : {true, false})
    {
        const Eigen::MatrixXd& a = singlet ? fixture.matrixSinglet : fixture.matrixTriplet;
        Eigen::MatrixXd b = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(dimension),
                                                  static_cast<Eigen::Index>(dimension));

        for (std::size_t i = 0; i < occupied; ++i)
        {
            for (std::size_t va = 0; va < virtuals; ++va)
            {
                const std::size_t row = i * virtuals + va;

                for (std::size_t j = 0; j < occupied; ++j)
                {
                    for (std::size_t vb = 0; vb < virtuals; ++vb)
                    {
                        const std::size_t column = j * virtuals + vb;
                        b(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                            singlet ? 2.0 * eriAt(i, occupied + va, j, occupied + vb) -
                                          eriAt(i, occupied + vb, occupied + va, j)
                                    : -eriAt(i, occupied + vb, occupied + va, j);
                    }
                }
            }
        }

        RotationSpace space;
        space.occupiedAlpha = occupied;
        space.virtualAlpha = virtuals;
        space.coupling = singlet ? SpinCoupling::kSinglet : SpinCoupling::kTriplet;
        DenseRpaOperator op(space, a, b);
        ExcitationOptions options;
        options.roots = 6;
        options.guardRoots = 2;
        options.residualTolerance = 1e-10;
        options.energyTolerance = 1e-10;
        auto solved = SolveExcitations(op, ExcitationMethod::kRpa, options);
        ASSERT_TRUE(solved.has_value()) << solved.error().message;
        const std::vector<double> exact = ExactRpaEnergies(a, b, options.roots);
        ASSERT_EQ(exact.size(), options.roots);

        for (std::size_t root = 0; root < options.roots; ++root)
        {
            EXPECT_NEAR(solved->states[root].energy, exact[root], 1e-9);
        }

        if (singlet)
        {
            // B-drop control: setting B to zero gives the Tamm-Dancoff roots,
            // which differ from the RPA roots by more than 1e-3 Eh.
            DenseRpaOperator tdaOperator(space, a, Eigen::MatrixXd::Zero(a.rows(), a.cols()));
            auto tda = SolveExcitations(tdaOperator, ExcitationMethod::kRpa, options);
            ASSERT_TRUE(tda.has_value()) << tda.error().message;
            double difference = 0.0;

            for (std::size_t root = 0; root < options.roots; ++root)
            {
                difference = std::max(difference, std::abs(tda->states[root].energy - exact[root]));
            }

            EXPECT_GT(difference, 1e-3);
        }

        auto direct = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, space);
        ASSERT_TRUE(direct.has_value()) << direct.error().message;
        const std::vector<std::vector<double>> plusBatch = {std::vector<double>(dimension, 0.0),
                                                            std::vector<double>(dimension, 0.0)};
        std::vector<std::vector<double>> variedPlus = plusBatch;
        std::vector<std::vector<double>> variedMinus = plusBatch;
        variedPlus[0][0] = 0.7;
        variedPlus[1][3] = -0.4;
        variedMinus[0][1] = -0.3;
        variedMinus[1][0] = 0.5;
        std::vector<std::vector<double>> pairPlus(2);
        std::vector<std::vector<double>> pairMinus(2);
        auto pairStats = direct->ApplyPairMany(variedPlus, pairPlus, variedMinus, pairMinus);
        ASSERT_TRUE(pairStats.has_value()) << pairStats.error().message;
        std::vector<std::vector<double>> separatePlus(2);
        std::vector<std::vector<double>> separateMinus(2);
        ASSERT_TRUE(
            direct->ApplyMany(ResponseSymmetry::kPlus, variedPlus, separatePlus).has_value());
        ASSERT_TRUE(
            direct->ApplyMany(ResponseSymmetry::kMinus, variedMinus, separateMinus).has_value());

        for (std::size_t index = 0; index < 2; ++index)
        {
            for (std::size_t entry = 0; entry < dimension; ++entry)
            {
                EXPECT_NEAR(pairPlus[index][entry], separatePlus[index][entry], 1e-12);
                EXPECT_NEAR(pairMinus[index][entry], separateMinus[index][entry], 1e-12);
            }
        }

        EXPECT_EQ(pairStats->builderCalls, 1u);
        EXPECT_EQ(pairStats->densities, 4u);
        std::vector<std::vector<double>> minusOfPlus(2);
        ASSERT_TRUE(
            direct->ApplyMany(ResponseSymmetry::kMinus, variedPlus, minusOfPlus).has_value());
        std::vector<std::vector<double>> sharedPlus(2);
        std::vector<std::vector<double>> sharedMinus(2);
        auto sharedStats = direct->ApplyPairMany(variedPlus, sharedPlus, variedPlus, sharedMinus);
        ASSERT_TRUE(sharedStats.has_value()) << sharedStats.error().message;
        EXPECT_EQ(sharedStats->builderCalls, 1u);
        EXPECT_EQ(sharedStats->densities, 2u);

        for (std::size_t index = 0; index < 2; ++index)
        {
            for (std::size_t entry = 0; entry < dimension; ++entry)
            {
                EXPECT_NEAR(sharedPlus[index][entry], separatePlus[index][entry], 1e-12);
                EXPECT_NEAR(sharedMinus[index][entry], minusOfPlus[index][entry], 1e-12);
            }
        }
    }
}

} // namespace

TEST(ExcitationSolverTest, TotalSpreadDoesNotChainCloseRootsIntoOneShell) {
    constexpr std::size_t kDimension = 14;
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(kDimension, kDimension);
    matrix(0, 0) = 0.20;
    matrix(1, 1) = 0.28;
    matrix(2, 2) = 0.36;

    for (std::size_t entry = 3; entry < kDimension; ++entry)
    {
        matrix(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.80 + 0.05 * static_cast<double>(entry);
    }

    DenseTammOperator op(kDimension, matrix);
    ExcitationOptions options;
    options.roots = 2;
    options.guardRoots = 1;
    options.degenerateTolerance = 0.10;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 2u);
    EXPECT_EQ(solved->rootsRequested, 2u);
    EXPECT_EQ(solved->rootsReturned, 2u);
    EXPECT_EQ(solved->rootsCompleted, 0u);
    ASSERT_EQ(solved->degenerateGroups.size(), 1u);
    EXPECT_EQ(solved->degenerateGroups[0].firstRoot, 0u);
    EXPECT_EQ(solved->degenerateGroups[0].rootCount, 2u);
}

TEST(ExcitationSolverTest, TheLookaheadConvergesAndCompletesAShellBeyondGuardRoots) {
    constexpr std::size_t kDimension = 16;
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(kDimension, kDimension);
    matrix(0, 0) = 0.10;

    for (std::size_t entry = 1; entry <= 5; ++entry)
    {
        matrix(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) = 0.30;
    }

    for (std::size_t entry = 6; entry < kDimension; ++entry)
    {
        matrix(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.60 + 0.05 * static_cast<double>(entry);
    }

    DenseTammOperator op(kDimension, matrix);
    ExcitationOptions options;
    options.roots = 2;
    options.guardRoots = 1;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 6u);
    EXPECT_EQ(solved->rootsRequested, 2u);
    EXPECT_EQ(solved->rootsReturned, 6u);
    EXPECT_EQ(solved->rootsCompleted, 4u);
    ASSERT_EQ(solved->degenerateGroups.size(), 1u);
    EXPECT_EQ(solved->degenerateGroups[0].firstRoot, 1u);
    EXPECT_EQ(solved->degenerateGroups[0].rootCount, 5u);
    EXPECT_NEAR(solved->degenerateGroups[0].minimumEnergy, 0.30, 1e-10);
    EXPECT_NEAR(solved->degenerateGroups[0].maximumEnergy, 0.30, 1e-10);

    for (std::size_t root = 0; root < solved->states.size(); ++root)
    {
        EXPECT_LE(solved->states[root].residual, options.residualTolerance);
        EXPECT_EQ(solved->states[root].completedByDegeneracy, root >= options.roots);
    }

    EXPECT_FALSE(solved->states[0].degenerateGroupId.has_value());
    EXPECT_TRUE(solved->states[1].degenerateGroupId.has_value());
    EXPECT_TRUE(solved->states[5].degenerateGroupId.has_value());
}

TEST(ExcitationSolverTest, AShellBeyondTheInitialGuessGrowsTheSubspace) {
    constexpr std::size_t kDimension = 24;
    constexpr std::size_t kShell = 11;
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(kDimension, kDimension);
    matrix(0, 0) = 0.10;

    for (std::size_t entry = 1; entry <= kShell; ++entry)
    {
        matrix(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) = 0.30;
    }

    for (std::size_t entry = kShell + 1; entry < kDimension; ++entry)
    {
        matrix(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.80 + 0.05 * static_cast<double>(entry);
    }

    DenseTammOperator op(kDimension, matrix);
    ExcitationOptions options;
    options.roots = 2;
    options.guardRoots = 1;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 1u + kShell);
    EXPECT_EQ(solved->rootsRequested, 2u);
    EXPECT_EQ(solved->rootsReturned, 1u + kShell);
    EXPECT_EQ(solved->rootsCompleted, kShell - 1);
    EXPECT_GT(solved->guesses, std::size_t{10});
    ASSERT_EQ(solved->degenerateGroups.size(), 1u);
    EXPECT_EQ(solved->degenerateGroups[0].firstRoot, 1u);
    EXPECT_EQ(solved->degenerateGroups[0].rootCount, kShell);
}

TEST(ExcitationSolverTest, AShellReachingTheRotationSpaceEndReturnsAllStatesAndMarksIt) {
    constexpr std::size_t kDimension = 6;
    Eigen::MatrixXd matrix = Eigen::MatrixXd::Zero(kDimension, kDimension);
    matrix(0, 0) = 0.10;

    for (std::size_t entry = 1; entry < kDimension; ++entry)
    {
        matrix(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) = 0.20;
    }

    DenseTammOperator op(kDimension, matrix);
    ExcitationOptions options;
    options.roots = 2;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kTda, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), kDimension);
    EXPECT_EQ(solved->rootsRequested, 2u);
    EXPECT_EQ(solved->rootsReturned, kDimension);
    EXPECT_EQ(solved->rootsCompleted, kDimension - 2);
    EXPECT_TRUE(solved->reachedRotationSpaceEnd);
    ASSERT_EQ(solved->degenerateGroups.size(), 1u);
    EXPECT_EQ(solved->degenerateGroups[0].firstRoot, 1u);
    EXPECT_EQ(solved->degenerateGroups[0].rootCount, kDimension - 1);
}

TEST(ExcitationSolverTest, TheRpaLookaheadConvergesAndCompletesAShellBeyondGuardRoots) {
    constexpr std::size_t kDimension = 12;
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(kDimension, kDimension);
    a(0, 0) = 0.20;

    for (std::size_t entry = 1; entry <= 3; ++entry)
    {
        a(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) = 0.40;
    }

    for (std::size_t entry = 4; entry < kDimension; ++entry)
    {
        a(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.80 + 0.05 * static_cast<double>(entry);
    }

    const Eigen::MatrixXd b = Eigen::MatrixXd::Zero(kDimension, kDimension);
    RotationSpace space;
    space.occupiedAlpha = 1;
    space.virtualAlpha = kDimension;
    space.coupling = SpinCoupling::kSinglet;
    DenseRpaOperator op(space, a, b);
    ExcitationOptions options;
    options.roots = 2;
    options.guardRoots = 1;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kRpa, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 4u);
    EXPECT_EQ(solved->rootsRequested, 2u);
    EXPECT_EQ(solved->rootsReturned, 4u);
    EXPECT_EQ(solved->rootsCompleted, 2u);
    ASSERT_EQ(solved->degenerateGroups.size(), 1u);
    EXPECT_EQ(solved->degenerateGroups[0].firstRoot, 1u);
    EXPECT_EQ(solved->degenerateGroups[0].rootCount, 3u);
}

TEST(ExcitationSolverTest, TheRpaLookaheadConvergesAGuardRootOutsideTheDiagonalGuess) {
    constexpr std::size_t kDimension = 22;
    Eigen::MatrixXd a = Eigen::MatrixXd::Zero(kDimension, kDimension);

    for (std::size_t entry = 0; entry < 10; ++entry)
    {
        a(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.10 + 0.01 * static_cast<double>(entry);
    }

    a(10, 10) = 0.30;

    for (std::size_t entry = 11; entry < kDimension; ++entry)
    {
        a(static_cast<Eigen::Index>(entry), static_cast<Eigen::Index>(entry)) =
            0.31 + 0.01 * static_cast<double>(entry - 11);
    }

    a(3, 10) = -0.10;
    a(10, 3) = -0.10;
    const Eigen::MatrixXd b = Eigen::MatrixXd::Zero(kDimension, kDimension);
    RotationSpace space;
    space.occupiedAlpha = 1;
    space.virtualAlpha = kDimension;
    space.coupling = SpinCoupling::kSinglet;
    DenseRpaOperator op(space, a, b);
    ExcitationOptions options;
    options.roots = 2;
    options.guardRoots = 3;
    options.residualTolerance = 1e-11;
    options.energyTolerance = 1e-10;
    auto solved = SolveExcitations(op, ExcitationMethod::kRpa, options);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;
    ASSERT_EQ(solved->states.size(), 2u);
    const double lowest = 0.215 - std::sqrt(0.085 * 0.085 + 0.10 * 0.10);
    EXPECT_NEAR(solved->states[0].energy, lowest, 1e-10);
    EXPECT_NEAR(solved->states[1].energy, 0.10, 1e-10);
}

// Without exact exchange A - B is diagonal up to rounding, so with unit vectors
// as guesses one half of every RPA residual is rounding noise. The noise has
// entries in every symmetry block, and a trial vector made of it would couple
// them.
TEST(ExcitationSolverTest, NoiseOutsideTheBlockOfARootDoesNotEnterTheSubspace) {
    constexpr Eigen::Index kDimension = 40;
    constexpr int kBlocks = 4;
    Eigen::MatrixXd difference = Eigen::MatrixXd::Zero(kDimension, kDimension);
    Eigen::MatrixXd sum = Eigen::MatrixXd::Zero(kDimension, kDimension);
    std::vector<int> blocks(kDimension, 0);

    for (Eigen::Index row = 0; row < kDimension; ++row)
    {
        blocks[static_cast<std::size_t>(row)] = static_cast<int>(row * row % 7) % kBlocks;
        difference(row, row) = 0.3 + 0.04 * static_cast<double>(row);
    }

    for (Eigen::Index row = 0; row < kDimension; ++row)
    {
        for (Eigen::Index column = 0; column <= row; ++column)
        {
            const double wave =
                std::sin(1.7 * static_cast<double>(row + 1) * static_cast<double>(column + 1));
            const bool same =
                blocks[static_cast<std::size_t>(row)] == blocks[static_cast<std::size_t>(column)];
            sum(row, column) = same ? 0.05 * wave : 1e-15 * wave;
            sum(column, row) = sum(row, column);

            if (row != column)
            {
                difference(row, column) = 1e-15 * wave;
                difference(column, row) = difference(row, column);
            }
        }
    }

    sum += difference;
    RotationSpace space;
    space.occupiedAlpha = 5;
    space.virtualAlpha = 8;
    space.coupling = SpinCoupling::kSinglet;
    space.blockLabels = blocks;
    const DenseRpaOperator op(space, 0.5 * (sum + difference), 0.5 * (sum - difference));

    // With A - B = L L^T, the matrix L^T (A + B) L has the squared energies.
    const Eigen::MatrixXd factor = Eigen::LLT<Eigen::MatrixXd>(difference).matrixL();
    const Eigen::VectorXd exact =
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(factor.transpose() * sum * factor)
            .eigenvalues()
            .cwiseSqrt();
    ExcitationOptions options;
    options.guardRoots = 2;
    options.residualTolerance = 1e-9;
    options.energyTolerance = 1e-10;

    for (const std::size_t roots : {4U, 8U, 12U})
    {
        options.roots = roots;
        auto solved = SolveExcitations(op, ExcitationMethod::kRpa, options);
        ASSERT_TRUE(solved.has_value()) << roots << ": " << solved.error().message;
        ASSERT_GE(solved->states.size(), roots);

        for (std::size_t state = 0; state < roots; ++state)
        {
            EXPECT_NEAR(
                solved->states[state].energy, exact(static_cast<Eigen::Index>(state)), 1e-10)
                << roots << ' ' << state;
        }
    }
}

} // namespace qcx::response
