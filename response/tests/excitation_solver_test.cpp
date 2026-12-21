// The excitation solver's tests (excitation_solver.hpp): the dense symmetric
// test-double operator pins the Davidson iteration against a full
// diagonalisation, the degenerate-guess-shell and restart rules, the
// instability and non-convergence refusals, and the one-application-per-
// iteration count; the water/STO-3G RHF reference pins the Tamm-Dancoff
// solver against the dense MO matrix assembled from the same integrals.

#include "h2o_sto3g.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/excitation_solver.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/response/refusals.hpp"
#include "qcx/scf/rhf.hpp"
#include "tensor_conversions.hpp"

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
    DenseTammOperator(std::size_t dimension, Eigen::MatrixXd matrix) :
        _space(), _matrix(std::move(matrix)) {
        _space.occupiedAlpha = 1;
        _space.virtualAlpha = dimension;
        _space.coupling = SpinCoupling::kSinglet;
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

} // namespace
} // namespace qcx::response
