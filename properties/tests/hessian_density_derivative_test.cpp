// The coupled-perturbed density derivative against the finite difference of
// the converged SCF density on water/STO-3G, with the uncorrected-RHS control
// pinned so a regression that drops the overlap-rotation or response terms
// cannot pass.

#include "h2o_sto3g.hpp"
#include "internal/hessian_terms.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/response/block_solver.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/scf/gradient_reference.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <gtest/gtest.h>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using qcx::basisset::BasisSet;
using qcx::molecule::Molecule;
using qcx::properties::TotalHessianOptions;
using qcx::scf::ScfGradientReference;
using qcx::testing::ToMatrix;
using Tensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using Tensor4 = qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>;

constexpr std::size_t kOccupied = 5;
constexpr std::size_t kVirtual = 2;
constexpr std::size_t kCoordinate = 6; // O x in canonical H, H, O order.
constexpr double kFiniteDifferenceStep = 1e-3;

std::string Scientific(double value) {
    char buffer[32] = {};
    std::snprintf(buffer, sizeof(buffer), "%.6e", value);
    return buffer;
}

std::vector<double> RowMajor(const Eigen::MatrixXd& matrix) {
    std::vector<double> flat(static_cast<std::size_t>(matrix.size()), 0.0);

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < matrix.cols(); ++column)
        {
            flat[static_cast<std::size_t>(row * matrix.cols() + column)] = matrix(row, column);
        }
    }

    return flat;
}

struct DenseGeometry {
    Eigen::MatrixXd overlap;
    Eigen::MatrixXd core;
    std::unique_ptr<Tensor4> eri;
};

qcx::Result<DenseGeometry> DenseIntegrals(const Molecule& molecule, const BasisSet& basis) {
    auto s = qcx::integrals::BuildOverlapMatrix(molecule, basis);
    auto t = qcx::integrals::BuildKineticMatrix(molecule, basis);
    auto v = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basis);
    auto eri = qcx::integrals::BuildEriTensorGeneral(molecule, basis);

    if (!s.has_value() || !t.has_value() || !v.has_value() || !eri.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's integral build failed"});
    }

    return DenseGeometry{
        ToMatrix(*s), ToMatrix(*t) + ToMatrix(*v), std::make_unique<Tensor4>(std::move(*eri))};
}

Eigen::MatrixXd DenseFock(const DenseGeometry& geometry, const Eigen::MatrixXd& density) {
    const int n = static_cast<int>(density.rows());
    Eigen::MatrixXd fock = geometry.core;

    for (int mu = 0; mu < n; ++mu)
    {
        for (int nu = 0; nu < n; ++nu)
        {
            double value = 0.0;

            for (int lambda = 0; lambda < n; ++lambda)
            {
                for (int sigma = 0; sigma < n; ++sigma)
                {
                    value +=
                        density(lambda, sigma) * ((*geometry.eri)(mu, nu, lambda, sigma) -
                                                  0.5 * (*geometry.eri)(mu, lambda, nu, sigma));
                }
            }

            fock(mu, nu) += value;
        }
    }

    return fock;
}

double NuclearRepulsionEnergy(const Molecule& molecule) {
    const auto& positions = molecule.CoordinatesBohr();
    double energy = 0.0;

    for (std::size_t a = 0; a < molecule.AtomCount(); ++a)
    {
        for (std::size_t b = a + 1; b < molecule.AtomCount(); ++b)
        {
            double distanceSquared = 0.0;

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const double delta = positions(a, axis) - positions(b, axis);
                distanceSquared += delta * delta;
            }

            energy += static_cast<double>(molecule.Atoms()[a].atomicNumber) *
                      static_cast<double>(molecule.Atoms()[b].atomicNumber) /
                      std::sqrt(distanceSquared);
        }
    }

    return energy;
}

/// Converges a dense RHF reference tightly enough that the centred density
/// difference is dominated by its truncation error.
qcx::Result<ScfGradientReference> RunTightRhf(const Molecule& molecule, const BasisSet& basis) {
    auto geometry = DenseIntegrals(molecule, basis);

    if (!geometry.has_value())
    {
        return std::unexpected(geometry.error());
    }

    const Eigen::Index n = geometry->overlap.rows();
    Eigen::MatrixXd density = Eigen::MatrixXd::Zero(n, n);
    Eigen::MatrixXd coefficients = Eigen::MatrixXd::Identity(n, n);
    Eigen::VectorXd orbitalEnergies = Eigen::VectorXd::Zero(n);
    int iterations = 0;

    for (int iteration = 0; iteration < 500; ++iteration)
    {
        const Eigen::MatrixXd fock = DenseFock(*geometry, density);
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> solver(fock, geometry->overlap);

        if (solver.info() != Eigen::Success)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError, "the dense RHF eigenproblem failed"});
        }

        coefficients = solver.eigenvectors();
        orbitalEnergies = solver.eigenvalues();
        const Eigen::MatrixXd occupiedBlock =
            coefficients.leftCols(static_cast<Eigen::Index>(kOccupied));
        const Eigen::MatrixXd next = 2.0 * occupiedBlock * occupiedBlock.transpose();
        const double change = (next - density).cwiseAbs().maxCoeff();
        density = next;
        iterations = iteration + 1;

        if (change < 1e-13)
        {
            break;
        }
    }

    const Eigen::MatrixXd fock = DenseFock(*geometry, density);
    const Eigen::MatrixXd moFock = coefficients.transpose() * fock * coefficients;
    double orbitalGradient = 0.0;

    for (std::size_t a = 0; a < kVirtual; ++a)
    {
        for (std::size_t i = 0; i < kOccupied; ++i)
        {
            orbitalGradient =
                std::max(orbitalGradient,
                         std::abs(2.0 * moFock(static_cast<Eigen::Index>(kOccupied + a),
                                               static_cast<Eigen::Index>(i))));
        }
    }

    const Eigen::MatrixXd response = fock - geometry->core;
    const double electronic =
        (density.cwiseProduct(geometry->core)).sum() + 0.5 * (density.cwiseProduct(response)).sum();

    ScfGradientReference reference;
    reference.numBasisFunctions = static_cast<std::size_t>(n);
    reference.numOccupied = kOccupied;
    reference.numVirtual = kVirtual;
    reference.totalEnergy = electronic + NuclearRepulsionEnergy(molecule);
    reference.electronicEnergy = electronic;
    reference.iterations = iterations;
    reference.achievedEnergyDelta = 0.0;
    reference.achievedRmsDensityChange = 0.0;
    reference.coefficients = std::move(coefficients);
    reference.orbitalEnergies = std::move(orbitalEnergies);
    reference.density = std::move(density);
    return reference;
}

qcx::Result<Molecule> DisplacedMolecule(const Molecule& molecule, double delta) {
    auto coordinates = Tensor2::Create({molecule.AtomCount(), std::size_t{3}});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    const auto& positions = molecule.CoordinatesBohr();

    for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            double value = positions(atom, axis);

            if (3 * atom + axis == kCoordinate)
            {
                value += delta;
            }

            (*coordinates)(atom, axis) = value;
        }
    }

    coordinates->MarkHostDirty();
    return Molecule::Create(
        molecule.Atoms(), std::move(*coordinates), molecule.Charge(), molecule.Multiplicity());
}

TEST(HessianDensityDerivativeTest, TheDensityDerivativeIsTheFiniteDifferenceOfTheScfDensity) {
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value());

    auto reference = RunTightRhf(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    TotalHessianOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.useDensityScreening = false;

    std::vector<Eigen::MatrixXd> densityDerivatives;
    auto hessian = qcx::properties::internal::ComputeHessianWithDensityDerivatives(
        *molecule, *basis, *reference, options, densityDerivatives);
    ASSERT_TRUE(hessian.has_value()) << hessian.error().message;
    ASSERT_EQ(densityDerivatives.size(), 3 * molecule->AtomCount());

    auto plusMolecule = DisplacedMolecule(*molecule, kFiniteDifferenceStep);
    auto minusMolecule = DisplacedMolecule(*molecule, -kFiniteDifferenceStep);
    ASSERT_TRUE(plusMolecule.has_value());
    ASSERT_TRUE(minusMolecule.has_value());
    auto plus = RunTightRhf(*plusMolecule, *basis);
    auto minus = RunTightRhf(*minusMolecule, *basis);
    ASSERT_TRUE(plus.has_value()) << plus.error().message;
    ASSERT_TRUE(minus.has_value()) << minus.error().message;

    const Eigen::MatrixXd finiteDifference =
        (plus->density - minus->density) / (2.0 * kFiniteDifferenceStep);
    const Eigen::MatrixXd& analytic = densityDerivatives[kCoordinate];
    const double deviation = (analytic - finiteDifference).cwiseAbs().maxCoeff();
    RecordProperty("density_derivative_max_deviation", Scientific(deviation));
    EXPECT_LE(deviation, 2e-6);

    // The uncorrected right-hand side (skeleton F^x_vo alone) must move the
    // density derivative by far more than the gate: the overlap-rotation and
    // overlap-density terms are not small on water.
    qcx::properties::TotalGradientOptions referenceOptions;
    referenceOptions.eri = options.eri;
    referenceOptions.stationarityTolerance = std::numeric_limits<double>::max();
    auto pairedReference =
        qcx::properties::BuildResponseReference(*molecule, *basis, *reference, referenceOptions);

    ASSERT_TRUE(pairedReference.has_value()) << pairedReference.error().message;

    const Eigen::MatrixXd coefficients =
        reference->coefficients.leftCols(static_cast<Eigen::Index>(kOccupied + kVirtual));
    auto oneDerivative = qcx::integrals::ComputeOneElectronFockDerivative(
        *molecule, *basis, RowMajor(coefficients), kOccupied, kVirtual);
    ASSERT_TRUE(oneDerivative.has_value()) << oneDerivative.error().message;

    auto densityTensor = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create(
        {static_cast<std::size_t>(reference->density.rows()),
         static_cast<std::size_t>(reference->density.cols())});
    ASSERT_TRUE(densityTensor.has_value());

    for (Eigen::Index row = 0; row < reference->density.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < reference->density.cols(); ++column)
        {
            (*densityTensor)(static_cast<std::size_t>(row), static_cast<std::size_t>(column)) =
                reference->density(row, column);
        }
    }

    densityTensor->MarkHostDirty();
    qcx::integrals::TwoElectronFockDerivativeOptions twoOptions;
    twoOptions.accuracy = options.eri.accuracy;
    twoOptions.useDensityScreening = false;
    auto twoDerivative = qcx::integrals::ComputeTwoElectronFockDerivative(
        *molecule, *basis, *densityTensor, RowMajor(coefficients), kOccupied, kVirtual, twoOptions);
    ASSERT_TRUE(twoDerivative.has_value()) << twoDerivative.error().message;

    const std::size_t dimension = kOccupied * kVirtual;
    std::vector<double> skeleton(dimension, 0.0);

    for (std::size_t i = 0; i < kOccupied; ++i)
    {
        for (std::size_t a = 0; a < kVirtual; ++a)
        {
            const Eigen::Index row = static_cast<Eigen::Index>(kCoordinate * kVirtual + a);
            const double value =
                oneDerivative->occupiedVirtual(row, static_cast<Eigen::Index>(i)) +
                twoDerivative->coulombOccupiedVirtual(row, static_cast<Eigen::Index>(i)) -
                0.5 * twoDerivative->exchangeOccupiedVirtual(row, static_cast<Eigen::Index>(i));
            skeleton[i * kVirtual + a] = -value;
        }
    }

    qcx::response::RotationSpace space;
    space.occupiedAlpha = kOccupied;
    space.virtualAlpha = kVirtual;
    space.occupiedBeta = kOccupied;
    space.virtualBeta = kVirtual;
    space.coupling = qcx::response::SpinCoupling::kSinglet;
    qcx::response::DirectPairedResponseOptions operatorOptions;
    operatorOptions.accuracy = options.eri.accuracy;
    operatorOptions.useDensityScreening = false;
    operatorOptions.usePerElementScreening = false;
    auto operatorPair = qcx::response::DirectPairedResponse::Create(
        *molecule, *basis, *pairedReference, space, nullptr, operatorOptions);
    ASSERT_TRUE(operatorPair.has_value()) << operatorPair.error().message;

    qcx::response::BlockSolveOptions solveOptions;
    solveOptions.residualTolerance = options.responseTolerance;
    solveOptions.maxIterations = options.responseMaxIterations;
    solveOptions.batchSize = options.responseBatchSize;
    const std::vector<std::vector<double>> rightHandSides{skeleton};
    auto solved = qcx::response::SolveBlock(
        *operatorPair, qcx::response::ResponseSymmetry::kPlus, rightHandSides, solveOptions);
    ASSERT_TRUE(solved.has_value()) << solved.error().message;

    const std::size_t orbitals = kOccupied + kVirtual;
    const std::size_t overlapBlock = orbitals * orbitals;
    Eigen::MatrixXd overlapMatrix(static_cast<Eigen::Index>(orbitals),
                                  static_cast<Eigen::Index>(orbitals));

    for (std::size_t p = 0; p < orbitals; ++p)
    {
        for (std::size_t q = 0; q < orbitals; ++q)
        {
            overlapMatrix(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q)) =
                oneDerivative->moOverlapDerivative[kCoordinate * overlapBlock + p * orbitals + q];
        }
    }

    std::vector<double> amplitude = solved->solutions.front();
    Eigen::MatrixXd u = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(orbitals),
                                              static_cast<Eigen::Index>(orbitals));

    for (std::size_t i = 0; i < kOccupied; ++i)
    {
        for (std::size_t j = 0; j < kOccupied; ++j)
        {
            u(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                -0.5 * overlapMatrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
        }
    }

    for (std::size_t i = 0; i < kOccupied; ++i)
    {
        for (std::size_t a = 0; a < kVirtual; ++a)
        {
            const double value = amplitude[i * kVirtual + a];
            u(static_cast<Eigen::Index>(kOccupied + a), static_cast<Eigen::Index>(i)) = value;
            u(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(kOccupied + a)) =
                -value - overlapMatrix(static_cast<Eigen::Index>(kOccupied + a),
                                       static_cast<Eigen::Index>(i));
        }
    }

    Eigen::MatrixXd mono = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(orbitals),
                                                 static_cast<Eigen::Index>(orbitals));

    for (std::size_t p = 0; p < orbitals; ++p)
    {
        for (std::size_t q = 0; q < orbitals; ++q)
        {
            const double fromRow =
                q < kOccupied ? u(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q)) : 0.0;
            const double fromColumn =
                p < kOccupied ? u(static_cast<Eigen::Index>(q), static_cast<Eigen::Index>(p)) : 0.0;
            mono(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q)) =
                2.0 * (fromRow + fromColumn);
        }
    }

    const Eigen::MatrixXd uncorrected = coefficients * mono * coefficients.transpose();
    const double uncorrectedDifference = (analytic - uncorrected).cwiseAbs().maxCoeff();
    RecordProperty("uncorrected_density_difference", Scientific(uncorrectedDifference));
    EXPECT_GT(uncorrectedDifference, 0.1);
}

} // namespace
