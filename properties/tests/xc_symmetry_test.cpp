// Gradient, Hessian and response of the exchange-correlation energy from a grid
// reduced by the symmetry of the molecule are those from the full grid.

#include "benzene_sto3g.hpp"
#include "h2o_ccpvdz.hpp"
#include "qcx/grid/geometry_translation.hpp"
#include "qcx/grid/xc_gradient.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_action.hpp"
#include "qcx/grid/xc_kernel_gradient.hpp"
#include "qcx/grid/xc_kernel_many.hpp"
#include "qcx/properties/xc_symmetry.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <array>
#include <cmath>
#include <cstddef>
#include <excgrid/grid_derivatives.hpp>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

constexpr double kScreen = 1e-12;

// A symmetric matrix without the symmetry of the molecule.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
Eigen::MatrixXd AnyMatrix(Eigen::Index size, double seed) {
    Eigen::MatrixXd matrix(size, size);

    for (Eigen::Index i = 0; i < size; ++i)
    {
        for (Eigen::Index j = 0; j < size; ++j)
        {
            matrix(i, j) = std::sin(seed + 1.7 * static_cast<double>(i) +
                                    2.3 * static_cast<double>(j * i + j));
        }
    }

    return 0.5 * (matrix + matrix.transpose());
}

// One molecule and functional with both engines and a reference whose orbitals
// each belong to one representation.
class XcSymmetryTest : public testing::TestWithParam<const char*> {
protected:
    void Prepare(qcx::Result<qcx::molecule::Molecule> molecule,
                 qcx::Result<qcx::basisset::BasisSet> basis,
                 // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
                 std::size_t numOccupied,
                 std::size_t radialPoints,
                 std::size_t angularPoints) {
        ASSERT_TRUE(molecule.has_value());
        ASSERT_TRUE(basis.has_value());
        const auto symmetry = qcx::properties::BuildXcSymmetry(*molecule, *basis);
        ASSERT_TRUE(symmetry.has_value()) << symmetry.error().message;
        ASSERT_GT(symmetry->permutation.size(), 1u);

        qcx::grid::XcGridSettings settings;
        settings.radialPoints = radialPoints;
        settings.angularPoints = angularPoints;
        auto full = qcx::grid::XcGridEngine::Create(*molecule, *basis, GetParam(), settings);
        auto reduced =
            qcx::grid::XcGridEngine::Create(*molecule, *basis, GetParam(), settings, *symmetry);
        ASSERT_TRUE(full.has_value()) << full.error().message;
        ASSERT_TRUE(reduced.has_value()) << reduced.error().message;
        _engines = {std::make_unique<qcx::grid::XcGridEngine>(std::move(*full)),
                    std::make_unique<qcx::grid::XcGridEngine>(std::move(*reduced))};

        const auto geometry = qcx::grid::ToExcgridGeometry(*molecule);
        ASSERT_TRUE(geometry.has_value());

        for (std::size_t k = 0; k < 2; ++k)
        {
            auto provider = excgrid::CreateGridDerivativeProvider(
                *geometry, _engines[k]->GridParameters(), excgrid::DerivativeOrder::kSecond);
            ASSERT_TRUE(provider.has_value());
            _providers[k] = std::move(*provider);
        }

        _thresholds = qcx::grid::XcIntegrationThresholds::FromEnergyPath(settings, kScreen);

        const Eigen::Index n = static_cast<Eigen::Index>(_engines[0]->AOCount());
        Eigen::MatrixXd operatorMatrix = AnyMatrix(n, 0.7);
        _engines[1]->Average().Matrix(operatorMatrix);
        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(operatorMatrix);
        _coefficients = 0.7 * solver.eigenvectors();
        _numOccupied = numOccupied;
        _numVirtual = _engines[0]->AOCount() - numOccupied;
        const Eigen::MatrixXd occupied =
            _coefficients.leftCols(static_cast<Eigen::Index>(numOccupied));
        const Eigen::MatrixXd fewer =
            _coefficients.leftCols(static_cast<Eigen::Index>(numOccupied - 1));
        _alpha = occupied * occupied.transpose();
        _beta = fewer * fewer.transpose();
    } // NOLINT(clang-analyzer-cplusplus.NewDeleteLeaks)

    void ExpectSameResults() {
        CompareNuclearDerivatives();
        ComparePotentialDerivatives();
        CompareKernel();
        CompareOrbitalKernel();
    }

    void CompareNuclearDerivatives() {
        std::array<Eigen::VectorXd, 2> gradients;
        std::array<Eigen::VectorXd, 2> motionGradients;
        std::array<Eigen::MatrixXd, 2> hessians;

        for (std::size_t k = 0; k < 2; ++k)
        {
            const auto gradient = qcx::grid::EvaluateXcGradient(
                *_engines[k], _alpha, _beta, *_providers[k], _thresholds);
            ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
            gradients[k] = gradient->gradient;
            const auto hessian = qcx::grid::EvaluateXcGridMotionHessian(
                *_engines[k], _alpha, _beta, *_providers[k], _thresholds);
            ASSERT_TRUE(hessian.has_value()) << hessian.error().message;
            motionGradients[k] = hessian->gradient;
            hessians[k] = hessian->hessian;
        }

        EXPECT_GT(gradients[0].norm(), 1e-3);
        EXPECT_LT((gradients[1] - gradients[0]).cwiseAbs().maxCoeff(), 1e-10);
        EXPECT_LT((motionGradients[1] - gradients[1]).cwiseAbs().maxCoeff(), 1e-10);
        EXPECT_LT((motionGradients[1] - motionGradients[0]).cwiseAbs().maxCoeff(), 1e-10);
        EXPECT_LT((hessians[1] - hessians[0]).cwiseAbs().maxCoeff(),
                  1e-10 * hessians[0].cwiseAbs().maxCoeff());
    }

    void ComparePotentialDerivatives() {
        const Eigen::MatrixXd density = 2.0 * _alpha;
        std::array<qcx::grid::XcKernelDerivativeBlock, 2> blocks;

        for (std::size_t k = 0; k < 2; ++k)
        {
            auto block = qcx::grid::EvaluateXcKernelDerivativeBlock(*_engines[k],
                                                                    *_providers[k],
                                                                    _coefficients,
                                                                    density,
                                                                    _numOccupied,
                                                                    _numVirtual,
                                                                    {kScreen});
            ASSERT_TRUE(block.has_value()) << block.error().message;
            blocks[k] = std::move(*block);
        }

        ExpectNear(blocks[1].values, blocks[0].values);
        ExpectNear(blocks[1].occupiedOccupied, blocks[0].occupiedOccupied);
        std::array<qcx::grid::XcSpinKernelDerivativeBlocks, 2> spinBlocks;

        for (std::size_t k = 0; k < 2; ++k)
        {
            auto spin = qcx::grid::EvaluateXcSpinKernelDerivativeBlock(*_engines[k],
                                                                       *_providers[k],
                                                                       _coefficients,
                                                                       _coefficients,
                                                                       _alpha,
                                                                       _beta,
                                                                       _numOccupied,
                                                                       _numVirtual,
                                                                       _numOccupied - 1,
                                                                       _numVirtual + 1,
                                                                       {kScreen});
            ASSERT_TRUE(spin.has_value()) << spin.error().message;
            spinBlocks[k] = std::move(*spin);
        }

        ExpectNear(spinBlocks[1].alphaValues, spinBlocks[0].alphaValues);
        ExpectNear(spinBlocks[1].alphaOccupiedOccupied, spinBlocks[0].alphaOccupiedOccupied);
        ExpectNear(spinBlocks[1].betaValues, spinBlocks[0].betaValues);
        ExpectNear(spinBlocks[1].betaOccupiedOccupied, spinBlocks[0].betaOccupiedOccupied);
    }

    void CompareKernel() {
        const Eigen::Index n = _alpha.rows();
        const Eigen::MatrixXd first = AnyMatrix(n, 0.1);
        const Eigen::MatrixXd second = AnyMatrix(n, 2.9);
        const std::array<qcx::grid::KernelTrial, 2> trials = {
            qcx::grid::KernelTrial{&first, &second}, qcx::grid::KernelTrial{&second, &_alpha}};

        for (const auto pattern : {qcx::grid::KernelSpinPattern::kSinglet,
                                   qcx::grid::KernelSpinPattern::kTriplet,
                                   qcx::grid::KernelSpinPattern::kUnrestricted})
        {
            SCOPED_TRACE(static_cast<int>(pattern));
            std::array<std::vector<Eigen::MatrixXd>, 2> alpha;
            std::array<std::vector<Eigen::MatrixXd>, 2> beta;

            for (std::size_t k = 0; k < 2; ++k)
            {
                alpha[k].assign(2, Eigen::MatrixXd::Zero(n, n));
                beta[k].assign(2, Eigen::MatrixXd::Zero(n, n));
                const auto kernel =
                    qcx::grid::XcKernelMany::Create(*_engines[k], _alpha, _beta, {kScreen});
                ASSERT_TRUE(kernel.has_value()) << kernel.error().message;
                const auto applied = kernel->ApplyMany(pattern, trials, alpha[k], beta[k]);
                ASSERT_TRUE(applied.has_value()) << applied.error().message;
                EXPECT_EQ(applied->trials, 2u);
            }

            for (std::size_t trial = 0; trial < 2; ++trial)
            {
                EXPECT_LT((alpha[1][trial] - alpha[0][trial]).cwiseAbs().maxCoeff(),
                          1e-11 * alpha[0][trial].cwiseAbs().maxCoeff());
                EXPECT_LE((beta[1][trial] - beta[0][trial]).cwiseAbs().maxCoeff(),
                          1e-11 * beta[0][trial].cwiseAbs().maxCoeff());
            }
        }
    }

    void CompareOrbitalKernel() {
        const Eigen::MatrixXd density = 2.0 * _alpha;
        std::vector<double> amplitudes(_numOccupied * _numVirtual);

        for (std::size_t k = 0; k < amplitudes.size(); ++k)
        {
            amplitudes[k] = std::cos(0.3 + 1.9 * static_cast<double>(k));
        }

        std::array<std::vector<double>, 2> results;

        for (std::size_t k = 0; k < 2; ++k)
        {
            const auto action = qcx::grid::XcKernelAction::Create(
                *_engines[k], _coefficients, density, _numOccupied, _numVirtual, {kScreen});
            ASSERT_TRUE(action.has_value()) << action.error().message;
            results[k].resize(amplitudes.size());
            ASSERT_TRUE(action->Apply(amplitudes, results[k]).has_value());
        }

        ExpectNear(results[1], results[0]);
    }

    static void ExpectNear(const std::vector<double>& actual, const std::vector<double>& expected) {
        ASSERT_EQ(actual.size(), expected.size());
        const Eigen::Index size = static_cast<Eigen::Index>(expected.size());
        const Eigen::Map<const Eigen::VectorXd> left(actual.data(), size);
        const Eigen::Map<const Eigen::VectorXd> right(expected.data(), size);
        const double scale = right.cwiseAbs().maxCoeff();
        EXPECT_GT(scale, 1e-6);
        EXPECT_LT((left - right).cwiseAbs().maxCoeff(), 1e-10 * scale);
    }

    std::array<std::unique_ptr<qcx::grid::XcGridEngine>, 2> _engines; // Full, reduced.
    std::array<std::unique_ptr<excgrid::GridDerivativeProvider>, 2> _providers;
    qcx::grid::XcIntegrationThresholds _thresholds;
    Eigen::MatrixXd _coefficients;
    Eigen::MatrixXd _alpha;
    Eigen::MatrixXd _beta;
    std::size_t _numOccupied = 0;
    std::size_t _numVirtual = 0;
};

TEST_P(XcSymmetryTest, WaterGivesTheDerivativesOfTheFullGrid) {
    Prepare(qcx::testing::MakeH2oCcpvdz(), qcx::testing::MakeH2oCcpvdzBasis(), 5, 20, 50);

    if (!HasFatalFailure())
    {
        ExpectSameResults();
    }
}

TEST_P(XcSymmetryTest, BenzeneGivesTheDerivativesOfTheFullGrid) {
    Prepare(qcx::testing::MakeBenzeneSto3g(), qcx::testing::MakeBenzeneSto3gBasis(), 21, 6, 26);

    if (!HasFatalFailure())
    {
        ExpectSameResults();
    }
}

INSTANTIATE_TEST_SUITE_P(Functionals,
                         XcSymmetryTest,
                         testing::Values("svwn", "pbe", "r2scan"),
                         [](const auto& info) { return std::string(info.param); });

TEST(XcSymmetryEngineTest, ADensityWithoutTheSymmetryGetsTheFullGrid) {
    const auto molecule = qcx::testing::MakeH2oCcpvdz();
    const auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    ASSERT_TRUE(molecule.has_value());
    ASSERT_TRUE(basis.has_value());
    qcx::grid::XcGridSettings settings;
    settings.radialPoints = 10;
    settings.angularPoints = 50;
    const Eigen::MatrixXd symmetric = Eigen::MatrixXd::Zero(24, 24);
    const Eigen::MatrixXd broken = AnyMatrix(24, 0.5);

    const auto reduced = qcx::properties::CreateXcGridEngine(
        *molecule, *basis, "pbe", settings, symmetric, symmetric);
    const auto full =
        qcx::properties::CreateXcGridEngine(*molecule, *basis, "pbe", settings, symmetric, broken);
    ASSERT_TRUE(reduced.has_value()) << reduced.error().message;
    ASSERT_TRUE(full.has_value()) << full.error().message;
    EXPECT_TRUE(reduced->IsReduced());
    EXPECT_FALSE(full->IsReduced());
    EXPECT_FALSE(qcx::grid::XcKernelMany::Create(*reduced, symmetric, broken).has_value());
}

} // namespace
