// The closed-shell analytic Hessian's acceptance: H1 against the central
// finite difference of the analytic gradient on a C1 water/STO-3G geometry,
// the symmetry of the matrix, and the translational sum rule.

#include "corpus.hpp"
#include "h2o_sto3g.hpp"
#include "o2_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/harmonic.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/properties/hessian.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/scf/gradient_reference.hpp"
#include "qcx/scf/rhf.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <utility>
#include <vector>

namespace {

using qcx::molecule::Atom;
using qcx::molecule::Molecule;
using qcx::properties::ComputeTotalGradient;
using qcx::properties::ComputeTotalHessian;
using qcx::properties::TotalGradientOptions;
using qcx::properties::TotalGradientXcOptions;
using qcx::properties::TotalHessian;
using qcx::properties::TotalHessianOptions;
using qcx::scf::ScfGradientReference;
using qcx::testing::ToMatrix;
using Tensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using Tensor4 = qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>;

constexpr std::size_t kAtoms = 3;
constexpr std::size_t kOccupied = 5;
constexpr std::size_t kCoordinates = 3 * kAtoms;

// The C1-distorted water geometry of the gradient tests (Bohr, atom-major in
// canonical order: the two H atoms by ascending x, then O).
constexpr std::array<double, kCoordinates> kReferenceCoordinates{
    -1.47, 1.05, -0.13, 1.430428808474167, 1.107157044080814, 0.01, 0.0, 0.0, 0.0729};

std::string Scientific(double value) {
    char buffer[32] = {};
    std::snprintf(buffer, sizeof(buffer), "%.6e", value);
    return buffer;
}

using Geometry = std::array<double, kCoordinates>;

Geometry DisplacedGeometry(const Geometry& geometry, std::size_t coordinate, double delta) {
    Geometry moved = geometry;
    moved[coordinate] += delta;
    return moved;
}

qcx::Result<Molecule> MakeMolecule(const Geometry& geometry) {
    auto coordinates =
        qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({kAtoms, std::size_t{3}});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    for (std::size_t atom = 0; atom < kAtoms; ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            (*coordinates)(atom, direction) = geometry[3 * atom + direction];
        }
    }

    coordinates->MarkHostDirty();
    return Molecule::Create(std::vector<Atom>{{"H", 1, 0.0}, {"H", 1, 0.0}, {"O", 8, 0.0}},
                            std::move(*coordinates),
                            0,
                            1);
}

qcx::Result<ScfGradientReference> MakeReference(const Molecule& molecule,
                                                const qcx::basisset::BasisSet& basis) {
    const auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basis);
    const auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basis);
    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basis);
    const auto eri = qcx::integrals::BuildEriTensorGeneral(molecule, basis);

    if (!overlap.has_value() || !kinetic.has_value() || !nuclear.has_value() || !eri.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's integral build failed"});
    }

    qcx::scf::RhfOptions options;
    options.maxIterations = 300;
    options.energyTolerance = 1e-10;
    options.densityTolerance = 1e-8;
    const auto result = qcx::scf::RunRhfScf(
        molecule, ToMatrix(*overlap), ToMatrix(*kinetic) + ToMatrix(*nuclear), *eri, options);

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    if (!result->converged)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's SCF did not converge"});
    }

    return qcx::scf::ExtractGradientReference(*result, kOccupied);
}

TotalGradientOptions GradientOptions() {
    TotalGradientOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.useDensityScreening = false;
    return options;
}

qcx::grid::XcGridSettings HessianGridSettings() {
    qcx::grid::XcGridSettings settings;
    settings.radialPoints = 20;
    settings.angularPoints = 50;
    settings.blockTarget = 256;
    return settings;
}

struct DenseGeometry {
    Eigen::MatrixXd overlap;
    Eigen::MatrixXd core;
    std::unique_ptr<Tensor4> eri;
};

qcx::Result<qcx::basisset::BasisSet> LoadSto3gBasis(const std::vector<std::string>& symbols) {
    if (symbols.empty())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "the STO-3G loader needs an element"});
    }

    auto merged = qcx::basisset::ParseNwchemFile(std::string(QcxBasisDataDir) + "/sto-3g/" +
                                                 symbols.front() + ".nwchem");

    if (!merged.has_value())
    {
        return std::unexpected(merged.error());
    }

    for (std::size_t index = 1; index < symbols.size(); ++index)
    {
        auto element = qcx::basisset::ParseNwchemFile(std::string(QcxBasisDataDir) + "/sto-3g/" +
                                                      symbols[index] + ".nwchem");

        if (!element.has_value())
        {
            return std::unexpected(element.error());
        }

        auto mergeResult = merged->Merge(*element);

        if (!mergeResult.has_value())
        {
            return std::unexpected(mergeResult.error());
        }
    }

    return std::move(*merged);
}

qcx::Result<Molecule> RotateMolecule(const Molecule& molecule, const Eigen::Matrix3d& rotation) {
    auto coordinates = Tensor2::Create({molecule.AtomCount(), std::size_t{3}});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    const auto& positions = molecule.CoordinatesBohr();

    for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
    {
        const Eigen::Vector3d position(positions(atom, 0), positions(atom, 1), positions(atom, 2));
        const Eigen::Vector3d image = rotation * position;

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            (*coordinates)(atom, axis) = image(static_cast<Eigen::Index>(axis));
        }
    }

    coordinates->MarkHostDirty();
    return Molecule::Create(
        molecule.Atoms(), std::move(*coordinates), molecule.Charge(), molecule.Multiplicity());
}

qcx::Result<DenseGeometry> DenseIntegrals(const Molecule& molecule,
                                          const qcx::basisset::BasisSet& basis) {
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

// NOLINTBEGIN(bugprone-easily-swappable-parameters): coordinate and displacement.
qcx::Result<Molecule> DisplaceMolecule(const Molecule& molecule,
                                       std::size_t coordinate,
                                       double delta) {
    // NOLINTEND(bugprone-easily-swappable-parameters)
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

            if (3 * atom + axis == coordinate)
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

Eigen::MatrixXd DenseFock(const DenseGeometry& geometry,
                          const Eigen::MatrixXd& density,
                          double exchangeFraction);

qcx::Result<ScfGradientReference> MakeDenseReference(const Molecule& molecule,
                                                     const qcx::basisset::BasisSet& basis) {
    auto geometry = DenseIntegrals(molecule, basis);

    if (!geometry.has_value())
    {
        return std::unexpected(geometry.error());
    }

    qcx::scf::RhfOptions options;
    options.maxIterations = 300;
    options.energyTolerance = 1e-10;
    options.densityTolerance = 1e-8;
    const qcx::scf::FockBuilderFn fockBuilder =
        [&geometry](const Eigen::MatrixXd& density) -> qcx::Result<Eigen::MatrixXd> {
        return DenseFock(*geometry, density, 1.0);
    };
    const auto result = qcx::scf::RunRhfScf(
        molecule, geometry->overlap, geometry->core, options, fockBuilder, &basis);

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    if (!result->converged)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's SCF did not converge"});
    }

    const std::size_t occupied = static_cast<std::size_t>(molecule.ElectronCount()) / 2;
    return qcx::scf::ExtractGradientReference(*result, occupied);
}

double MaxOffBlock(const Eigen::MatrixXd& salc, const std::vector<std::size_t>& blockSizes) {
    double offBlock = 0.0;
    std::vector<int> blockOf(static_cast<std::size_t>(salc.rows()), -1);
    std::size_t offset = 0;

    for (std::size_t b = 0; b < blockSizes.size(); ++b)
    {
        for (std::size_t k = offset; k < offset + blockSizes[b]; ++k)
        {
            blockOf[k] = static_cast<int>(b);
        }

        offset += blockSizes[b];
    }

    for (Eigen::Index row = 0; row < salc.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < salc.cols(); ++column)
        {
            if (blockOf[static_cast<std::size_t>(row)] != blockOf[static_cast<std::size_t>(column)])
            {
                offBlock = std::max(offBlock, std::abs(salc(row, column)));
            }
        }
    }

    return offBlock;
}

void CheckSymmetryAdaptedMatches(const Molecule& molecule,
                                 const qcx::basisset::BasisSet& basis,
                                 const ScfGradientReference& reference,
                                 const TotalHessianOptions& baseOptions) {
    const std::size_t coordinates = 3 * molecule.AtomCount();
    TotalHessianOptions options = baseOptions;
    options.responseTolerance = 1e-10;
    options.symmetryAdapted = false;
    auto cartesian = ComputeTotalHessian(molecule, basis, reference, options);
    ASSERT_TRUE(cartesian.has_value()) << cartesian.error().message;
    EXPECT_EQ(cartesian->path, "c1");

    options.symmetryAdapted = true;
    auto symmetric = ComputeTotalHessian(molecule, basis, reference, options);
    ASSERT_TRUE(symmetric.has_value()) << symmetric.error().message;
    EXPECT_EQ(symmetric->path, "irrep");
    EXPECT_TRUE(symmetric->gridSymmetric);
    EXPECT_GT(symmetric->hessianSalc.size(), 0);
    EXPECT_FALSE(symmetric->irrepBlockSizes.empty());

    const double difference = (cartesian->hessian - symmetric->hessian).cwiseAbs().maxCoeff();
    EXPECT_LE(difference, 1e-10);
    EXPECT_NEAR(symmetric->rightHandSideSkeletonNorm, cartesian->rightHandSideSkeletonNorm, 1e-12);
    EXPECT_NEAR(symmetric->rightHandSideOrbitalNorm, cartesian->rightHandSideOrbitalNorm, 1e-12);
    EXPECT_NEAR(symmetric->rightHandSideDensityNorm, cartesian->rightHandSideDensityNorm, 1e-12);
    EXPECT_GT(symmetric->rightHandSideSkeletonNorm, 0.0);
    const double offBlock = MaxOffBlock(symmetric->hessianSalc, symmetric->irrepBlockSizes);
    EXPECT_LE(offBlock, 1e-10);

    std::size_t offset = 0;

    for (const std::size_t block : symmetric->irrepBlockSizes)
    {
        offset += block;
    }

    EXPECT_EQ(offset, coordinates);
}

Eigen::MatrixXd DenseFock(const DenseGeometry& geometry,
                          const Eigen::MatrixXd& density,
                          double exchangeFraction) {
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
                    value += density(lambda, sigma) *
                             ((*geometry.eri)(mu, nu, lambda, sigma) -
                              0.5 * exchangeFraction * (*geometry.eri)(mu, lambda, nu, sigma));
                }
            }

            fock(mu, nu) += value;
        }
    }

    return fock;
}

qcx::Result<ScfGradientReference> RunKsReference(const Molecule& molecule,
                                                 const qcx::basisset::BasisSet& basis,
                                                 const Eigen::MatrixXd& initialDensity) {
    auto geometry = DenseIntegrals(molecule, basis);

    if (!geometry.has_value())
    {
        return std::unexpected(geometry.error());
    }

    auto engine = qcx::grid::XcGridEngine::Create(molecule, basis, "pbe", HessianGridSettings());

    if (!engine.has_value())
    {
        return std::unexpected(engine.error());
    }

    const double fraction = engine->Functional().ExchangeFraction();
    Eigen::MatrixXd density = initialDensity;
    Eigen::MatrixXd coefficients = Eigen::MatrixXd::Identity(
        static_cast<Eigen::Index>(kOccupied + 2), static_cast<Eigen::Index>(kOccupied + 2));
    Eigen::VectorXd energies = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(kOccupied + 2));
    int iterations = 0;

    for (int iteration = 0; iteration < 400; ++iteration)
    {
        auto xc = engine->EvaluateClosedShell(density);

        if (!xc.has_value())
        {
            return std::unexpected(xc.error());
        }

        const Eigen::MatrixXd potential = 0.5 * (xc->potentialAlpha + xc->potentialBeta);
        const Eigen::MatrixXd fock = DenseFock(*geometry, density, fraction) + potential;
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> solver(fock, geometry->overlap);

        if (solver.info() != Eigen::Success)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError, "the KS eigenproblem failed"});
        }

        coefficients = solver.eigenvectors();
        energies = solver.eigenvalues();
        const Eigen::MatrixXd occupiedBlock =
            coefficients.leftCols(static_cast<Eigen::Index>(kOccupied));
        const Eigen::MatrixXd next = 2.0 * occupiedBlock * occupiedBlock.transpose();
        const double change = (next - density).cwiseAbs().maxCoeff();
        density = 0.5 * next + 0.5 * density;
        iterations = iteration + 1;

        if (change < 1e-10)
        {
            density = next;
            break;
        }
    }

    auto finalXc = engine->EvaluateClosedShell(density);

    if (!finalXc.has_value())
    {
        return std::unexpected(finalXc.error());
    }

    const Eigen::MatrixXd response = DenseFock(*geometry, density, fraction) - geometry->core;
    const double electronic = (density.cwiseProduct(geometry->core)).sum() +
                              0.5 * (density.cwiseProduct(response)).sum() + finalXc->energy;

    ScfGradientReference reference;
    reference.numBasisFunctions = density.rows();
    reference.numOccupied = kOccupied;
    reference.numVirtual = 2;
    reference.totalEnergy = electronic + 0.0;
    reference.electronicEnergy = electronic;
    reference.iterations = iterations;
    reference.coefficients = std::move(coefficients);
    reference.orbitalEnergies = std::move(energies);
    reference.density = std::move(density);
    return reference;
}

TEST(TotalHessianTest, TheHessianIsTheFiniteDifferenceOfTheAnalyticGradientOnWater) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    const Geometry geometry = kReferenceCoordinates;
    auto molecule = MakeMolecule(geometry);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto reference = MakeReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    TotalHessianOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.useDensityScreening = false;
    options.symmetryAdapted = false;
    const auto hessian = ComputeTotalHessian(*molecule, *basis, *reference, options);
    ASSERT_TRUE(hessian.has_value()) << hessian.error().message;
    EXPECT_EQ(hessian->path, "c1");
    ASSERT_EQ(hessian->hessian.rows(), static_cast<Eigen::Index>(kCoordinates));
    ASSERT_EQ(hessian->hessian.cols(), static_cast<Eigen::Index>(kCoordinates));
    EXPECT_LT(hessian->stationarityResidual, 1e-7);
    ASSERT_EQ(hessian->responseIterations.size(), kCoordinates);
    ASSERT_EQ(hessian->responseResiduals.size(), kCoordinates);

    for (const double residual : hessian->responseResiduals)
    {
        EXPECT_LE(residual, options.responseTolerance);
    }

    // Central differences of the analytic gradient, Richardson-extrapolated
    // from the step and its half.
    const auto gradientAt = [&](const Geometry& movedGeometry) -> Eigen::VectorXd {
        auto movedMolecule = MakeMolecule(movedGeometry);

        if (!movedMolecule.has_value())
        {
            return Eigen::VectorXd::Constant(static_cast<Eigen::Index>(kCoordinates), 1e30);
        }

        auto movedReference = MakeReference(*movedMolecule, *basis);

        if (!movedReference.has_value())
        {
            return Eigen::VectorXd::Constant(static_cast<Eigen::Index>(kCoordinates), 1e30);
        }

        auto gradient =
            ComputeTotalGradient(*movedMolecule, *basis, *movedReference, GradientOptions());

        if (!gradient.has_value())
        {
            return Eigen::VectorXd::Constant(static_cast<Eigen::Index>(kCoordinates), 1e30);
        }

        return gradient->gradient;
    };

    constexpr double kStep = 1e-3;
    Eigen::MatrixXd numerical(static_cast<Eigen::Index>(kCoordinates),
                              static_cast<Eigen::Index>(kCoordinates));

    for (std::size_t column = 0; column < kCoordinates; ++column)
    {
        const Eigen::VectorXd coarse = (gradientAt(DisplacedGeometry(geometry, column, kStep)) -
                                        gradientAt(DisplacedGeometry(geometry, column, -kStep))) /
                                       (2.0 * kStep);
        const Eigen::VectorXd fine =
            (gradientAt(DisplacedGeometry(geometry, column, 0.5 * kStep)) -
             gradientAt(DisplacedGeometry(geometry, column, -0.5 * kStep))) /
            kStep;
        numerical.col(static_cast<Eigen::Index>(column)) = (4.0 * fine - coarse) / 3.0;
    }

    const double deviation = (hessian->hessian - numerical).cwiseAbs().maxCoeff();
    RecordProperty("h1_max_deviation", Scientific(deviation));
    RecordProperty("stationarity_residual", Scientific(hessian->stationarityResidual));
    RecordProperty("response_asymmetry", Scientific(hessian->responseAsymmetry));
    RecordProperty("rhs_skeleton_norm", Scientific(hessian->rightHandSideSkeletonNorm));
    RecordProperty("rhs_orbital_norm", Scientific(hessian->rightHandSideOrbitalNorm));
    RecordProperty("rhs_density_norm", Scientific(hessian->rightHandSideDensityNorm));
    EXPECT_LT(deviation, 1e-6);
    EXPECT_LE(hessian->responseAsymmetry, 1e-6);

    // H6 control: dropping the response contraction must fail the same gate.
    const Eigen::MatrixXd withoutResponse = hessian->hessian - hessian->responseContraction;
    const double controlDeviation = (withoutResponse - numerical).cwiseAbs().maxCoeff();
    RecordProperty("h6_control_deviation", Scientific(controlDeviation));
    EXPECT_GT(controlDeviation, 1e-3);

    // The matrix is exactly symmetric and obeys the translational sum rule:
    // for each atom, direction and Cartesian column, the row block summed over
    // all atoms in one coordinate direction vanishes.
    EXPECT_EQ((hessian->hessian - hessian->hessian.transpose()).cwiseAbs().maxCoeff(), 0.0);

    double translationSum = 0.0;

    for (std::size_t row = 0; row < kCoordinates; ++row)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            double sum = 0.0;

            for (std::size_t atom = 0; atom < kAtoms; ++atom)
            {
                sum += hessian->hessian(static_cast<Eigen::Index>(row),
                                        static_cast<Eigen::Index>(3 * atom + direction));
            }

            translationSum = std::max(translationSum, std::abs(sum));
        }
    }

    RecordProperty("translation_sum", Scientific(translationSum));
    EXPECT_LT(translationSum, 1e-8);
}

TEST(TotalHessianTest, TheHessianIsTheFiniteDifferenceOfTheAnalyticGradientOnPbeWater) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    const Geometry geometry = kReferenceCoordinates;
    auto molecule = MakeMolecule(geometry);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto rhf = MakeReference(*molecule, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;

    auto reference = RunKsReference(*molecule, *basis, rhf->density);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    TotalGradientOptions gradientOptions;
    gradientOptions.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    gradientOptions.eri.screen = false;
    gradientOptions.useDensityScreening = false;
    gradientOptions.xc = TotalGradientXcOptions{"pbe", HessianGridSettings(), 0.0, {}};

    TotalHessianOptions options;
    options.eri = gradientOptions.eri;
    options.useDensityScreening = false;
    options.xc = gradientOptions.xc;
    options.symmetryAdapted = false;
    const auto hessian = ComputeTotalHessian(*molecule, *basis, *reference, options);
    ASSERT_TRUE(hessian.has_value()) << hessian.error().message;
    EXPECT_EQ(hessian->path, "c1");
    EXPECT_LT(hessian->stationarityResidual, 1e-7);

    const auto gradientAt = [&](const Geometry& movedGeometry) -> Eigen::VectorXd {
        auto movedMolecule = MakeMolecule(movedGeometry);

        if (!movedMolecule.has_value())
        {
            return Eigen::VectorXd::Constant(static_cast<Eigen::Index>(kCoordinates), 1e30);
        }

        auto movedReference = RunKsReference(*movedMolecule, *basis, reference->density);

        if (!movedReference.has_value())
        {
            return Eigen::VectorXd::Constant(static_cast<Eigen::Index>(kCoordinates), 1e30);
        }

        auto gradient =
            ComputeTotalGradient(*movedMolecule, *basis, *movedReference, gradientOptions);

        if (!gradient.has_value())
        {
            return Eigen::VectorXd::Constant(static_cast<Eigen::Index>(kCoordinates), 1e30);
        }

        return gradient->gradient;
    };

    constexpr double kStep = 1e-3;
    Eigen::MatrixXd numerical(static_cast<Eigen::Index>(kCoordinates),
                              static_cast<Eigen::Index>(kCoordinates));

    for (std::size_t column = 0; column < kCoordinates; ++column)
    {
        const Eigen::VectorXd coarse = (gradientAt(DisplacedGeometry(geometry, column, kStep)) -
                                        gradientAt(DisplacedGeometry(geometry, column, -kStep))) /
                                       (2.0 * kStep);
        const Eigen::VectorXd fine =
            (gradientAt(DisplacedGeometry(geometry, column, 0.5 * kStep)) -
             gradientAt(DisplacedGeometry(geometry, column, -0.5 * kStep))) /
            kStep;
        numerical.col(static_cast<Eigen::Index>(column)) = (4.0 * fine - coarse) / 3.0;
    }

    const double deviation = (hessian->hessian - numerical).cwiseAbs().maxCoeff();
    RecordProperty("h1_pbe_max_deviation", Scientific(deviation));
    RecordProperty("response_asymmetry_pbe", Scientific(hessian->responseAsymmetry));
    EXPECT_LE(hessian->responseAsymmetry, 1e-6);
    RecordProperty(
        "h6_pbe_control_deviation",
        Scientific(
            (hessian->hessian - hessian->responseContraction - numerical).cwiseAbs().maxCoeff()));
    EXPECT_LT(deviation, 1e-6);
    EXPECT_GT((hessian->hessian - hessian->responseContraction - numerical).cwiseAbs().maxCoeff(),
              1e-3);
}

TEST(TotalHessianTest, ANonStationaryReferenceIsRefusedByName) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    const Geometry geometry = kReferenceCoordinates;
    auto molecule = MakeMolecule(geometry);
    ASSERT_TRUE(molecule.has_value());
    auto reference = MakeReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value());

    // Mix one occupied and one virtual orbital and rebuild the density from
    // the mixed occupied columns: the reference is no longer stationary.
    const Eigen::Index basisCount = reference->coefficients.rows();
    const double cosine = std::cos(0.05);
    const double sine = std::sin(0.05);
    Eigen::MatrixXd rotation = Eigen::MatrixXd::Identity(basisCount, basisCount);
    rotation(static_cast<Eigen::Index>(kOccupied - 1), static_cast<Eigen::Index>(kOccupied - 1)) =
        cosine;
    rotation(static_cast<Eigen::Index>(kOccupied - 1), static_cast<Eigen::Index>(kOccupied)) =
        -sine;
    rotation(static_cast<Eigen::Index>(kOccupied), static_cast<Eigen::Index>(kOccupied - 1)) = sine;
    rotation(static_cast<Eigen::Index>(kOccupied), static_cast<Eigen::Index>(kOccupied)) = cosine;
    ScfGradientReference displaced = *reference;
    displaced.coefficients = reference->coefficients * rotation;
    const Eigen::MatrixXd occupiedBlock =
        displaced.coefficients.leftCols(static_cast<Eigen::Index>(kOccupied));
    displaced.density = 2.0 * occupiedBlock * occupiedBlock.transpose();

    TotalHessianOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.useDensityScreening = false;
    options.stationarityTolerance = 1e-7;
    const auto refused = ComputeTotalHessian(*molecule, *basis, displaced, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kHessianReferenceNotStationary.id);
}

TEST(TotalHessianTest, TheSymmetryAdaptedPathMatchesTheCartesianPath) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value());
    auto reference = MakeReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    TotalHessianOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.useDensityScreening = false;
    options.symmetryAdapted = false;
    const auto cartesian = ComputeTotalHessian(*molecule, *basis, *reference, options);
    ASSERT_TRUE(cartesian.has_value()) << cartesian.error().message;
    EXPECT_EQ(cartesian->path, "c1");

    options.symmetryAdapted = true;
    const auto symmetric = ComputeTotalHessian(*molecule, *basis, *reference, options);
    ASSERT_TRUE(symmetric.has_value()) << symmetric.error().message;
    EXPECT_EQ(symmetric->path, "irrep");
    EXPECT_GT(symmetric->hessianSalc.size(), 0);
    EXPECT_FALSE(symmetric->irrepBlockSizes.empty());

    const double difference = (cartesian->hessian - symmetric->hessian).cwiseAbs().maxCoeff();
    RecordProperty("y4_cartesian_difference", Scientific(difference));
    EXPECT_LE(difference, 1e-10);

    const Eigen::MatrixXd& salc = symmetric->hessianSalc;
    double offBlock = 0.0;
    std::vector<int> blockOf(static_cast<std::size_t>(salc.rows()), -1);
    std::size_t offset = 0;

    for (std::size_t b = 0; b < symmetric->irrepBlockSizes.size(); ++b)
    {
        for (std::size_t k = offset; k < offset + symmetric->irrepBlockSizes[b]; ++k)
        {
            blockOf[k] = static_cast<int>(b);
        }

        offset += symmetric->irrepBlockSizes[b];
    }

    for (Eigen::Index row = 0; row < salc.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < salc.cols(); ++column)
        {
            if (blockOf[static_cast<std::size_t>(row)] != blockOf[static_cast<std::size_t>(column)])
            {
                offBlock = std::max(offBlock, std::abs(salc(row, column)));
            }
        }
    }

    RecordProperty("y4_off_block", Scientific(offBlock));
    EXPECT_LE(offBlock, 1e-10);
    EXPECT_EQ(offset, static_cast<std::size_t>(salc.rows()));
}

TEST(TotalHessianTest, TheSymmetryAdaptedPathMatchesTheCartesianPathOnCsAmmonia) {
    auto basis = LoadSto3gBasis({"N", "H"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto molecule = qcx::symmetry::testing::MakeAmmonia();
    ASSERT_TRUE(molecule.has_value());
    auto reference = MakeDenseReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    TotalHessianOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.useDensityScreening = false;
    CheckSymmetryAdaptedMatches(*molecule, *basis, *reference, options);
}

TEST(TotalHessianTest, TheSymmetryAdaptedPathMatchesTheCartesianPathOnD2hEthene) {
    auto basis = LoadSto3gBasis({"C", "H"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto molecule = qcx::symmetry::testing::MakeEthene();
    ASSERT_TRUE(molecule.has_value());
    auto reference = MakeDenseReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    TotalHessianOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.useDensityScreening = false;
    CheckSymmetryAdaptedMatches(*molecule, *basis, *reference, options);
}

TEST(TotalHessianTest, TheDftSymmetryPathRefusesANonAxisAlignedGrid) {
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    auto flatMolecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(flatMolecule.has_value());
    const Eigen::Matrix3d rotation =
        Eigen::AngleAxisd(0.5, Eigen::Vector3d::UnitZ()).toRotationMatrix();
    auto rotated = RotateMolecule(*flatMolecule, rotation);
    ASSERT_TRUE(rotated.has_value()) << rotated.error().message;
    auto rhf = MakeDenseReference(*rotated, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    auto reference = RunKsReference(*rotated, *basis, rhf->density);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    TotalHessianOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.useDensityScreening = false;
    options.xc = TotalGradientXcOptions{"pbe", HessianGridSettings(), 0.0, {}};
    options.symmetryAdapted = true;
    const auto refused = ComputeTotalHessian(*rotated, *basis, *reference, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kHessianGridNotSymmetric.id);

    options.symmetryAdapted = false;
    const auto cartesian = ComputeTotalHessian(*rotated, *basis, *reference, options);
    ASSERT_TRUE(cartesian.has_value()) << cartesian.error().message;
    EXPECT_EQ(cartesian->path, "c1");
}

TEST(TotalHessianTest, ThePbeSymmetryAdaptedPathMatchesTheCartesianPathOnWater) {
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value());
    auto rhf = MakeDenseReference(*molecule, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    auto reference = RunKsReference(*molecule, *basis, rhf->density);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    TotalHessianOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.useDensityScreening = false;
    options.xc = TotalGradientXcOptions{"pbe", HessianGridSettings(), 0.0, {}};
    CheckSymmetryAdaptedMatches(*molecule, *basis, *reference, options);
}

TEST(TotalHessianTest, TheSymmetryAdaptedHessianIsTheFiniteDifferenceOfTheGradientOnWater) {
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value());
    auto reference = MakeDenseReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    TotalHessianOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.useDensityScreening = false;
    options.responseTolerance = 1e-10;
    options.symmetryAdapted = true;
    const auto hessian = ComputeTotalHessian(*molecule, *basis, *reference, options);
    ASSERT_TRUE(hessian.has_value()) << hessian.error().message;
    EXPECT_EQ(hessian->path, "irrep");
    EXPECT_TRUE(hessian->gridSymmetric);
    EXPECT_LE(hessian->responseAsymmetry, 1e-6);

    const std::size_t coordinates = 3 * molecule->AtomCount();
    const auto gradientAt = [&](std::size_t coordinate, double delta) -> Eigen::VectorXd {
        auto moved = DisplaceMolecule(*molecule, coordinate, delta);

        if (!moved.has_value())
        {
            return Eigen::VectorXd::Constant(static_cast<Eigen::Index>(coordinates), 1e30);
        }

        auto movedReference = MakeReference(*moved, *basis);

        if (!movedReference.has_value())
        {
            return Eigen::VectorXd::Constant(static_cast<Eigen::Index>(coordinates), 1e30);
        }

        auto gradient = ComputeTotalGradient(*moved, *basis, *movedReference, GradientOptions());

        if (!gradient.has_value())
        {
            return Eigen::VectorXd::Constant(static_cast<Eigen::Index>(coordinates), 1e30);
        }

        return gradient->gradient;
    };

    constexpr double kStep = 1e-3;
    Eigen::MatrixXd numerical(static_cast<Eigen::Index>(coordinates),
                              static_cast<Eigen::Index>(coordinates));

    for (std::size_t column = 0; column < coordinates; ++column)
    {
        const Eigen::VectorXd coarse =
            (gradientAt(column, kStep) - gradientAt(column, -kStep)) / (2.0 * kStep);
        const Eigen::VectorXd fine =
            (gradientAt(column, 0.5 * kStep) - gradientAt(column, -0.5 * kStep)) / kStep;
        numerical.col(static_cast<Eigen::Index>(column)) = (4.0 * fine - coarse) / 3.0;
    }

    const double deviation = (hessian->hessian - numerical).cwiseAbs().maxCoeff();
    RecordProperty("h1_symmetric_max_deviation", Scientific(deviation));
    EXPECT_LT(deviation, 1e-6);

    double translationSum = 0.0;

    for (std::size_t row = 0; row < coordinates; ++row)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            double sum = 0.0;

            for (std::size_t atom = 0; atom < molecule->AtomCount(); ++atom)
            {
                sum += hessian->hessian(static_cast<Eigen::Index>(row),
                                        static_cast<Eigen::Index>(3 * atom + direction));
            }

            translationSum = std::max(translationSum, std::abs(sum));
        }
    }

    RecordProperty("translation_sum", Scientific(translationSum));
    EXPECT_LT(translationSum, 1e-8);
}

TEST(TotalHessianTest, TheSymmetricWaterHessianAnalysesThroughHarmonicData) {
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value());
    auto reference = MakeDenseReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    TotalHessianOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.useDensityScreening = false;
    options.responseTolerance = 1e-10;
    const auto hessian = ComputeTotalHessian(*molecule, *basis, *reference, options);
    ASSERT_TRUE(hessian.has_value()) << hessian.error().message;

    auto geometry = qcx::molecule::ComputeMolecularGeometry(*molecule, 1e-6);
    ASSERT_TRUE(geometry.has_value()) << geometry.error().message;
    qcx::molecule::HarmonicPoint point;
    point.hessian = hessian->hessian;
    point.fulfilled = qcx::molecule::HarmonicRequest::kHessian;
    auto data = qcx::molecule::ComputeHarmonicData(*geometry, point);
    ASSERT_TRUE(data.has_value()) << data.error().message;
    ASSERT_EQ(data->vibrationalModeCount, 3u);
    ASSERT_EQ(data->frequencies.size(), 9);

    for (std::size_t mode = 0; mode < data->vibrationalModeCount; ++mode)
    {
        EXPECT_FALSE(data->imaginary[mode]);
        EXPECT_GT(data->frequencies(static_cast<Eigen::Index>(mode)), 500.0);
    }

    RecordProperty("symmetric_stretch", Scientific(data->frequencies(0)));
    RecordProperty("bend", Scientific(data->frequencies(1)));
    RecordProperty("asymmetric_stretch", Scientific(data->frequencies(2)));
}

TEST(TotalHessianTest, AnOpenShellReferenceIsRefusedByName) {
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    auto molecule = qcx::testing::MakeO2Sto3gTriplet();
    ASSERT_TRUE(molecule.has_value());
    ScfGradientReference emptyReference;
    TotalHessianOptions options;
    const auto refused = ComputeTotalHessian(*molecule, *basis, emptyReference, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kHessianOpenShell.id);
}

TEST(TotalHessianTest, AMalformedOrOneBodyReferenceIsRefusedBeforeAnyWalk) {
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value());
    TotalHessianOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;

    ScfGradientReference empty;
    const auto malformed = ComputeTotalHessian(*molecule, *basis, empty, options);
    ASSERT_FALSE(malformed.has_value());
    EXPECT_EQ(malformed.error().code, qcx::ErrorCode::kInvalidArgument);
    EXPECT_EQ(malformed.error().message.rfind("total hessian:", 0), 0u);
    EXPECT_NE(malformed.error().message.find("MO coefficients"), std::string::npos);

    auto reference = MakeReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    ScfGradientReference withOneBody = *reference;
    withOneBody.oneBodyTermDigest = 42;
    const auto refused = ComputeTotalHessian(*molecule, *basis, withOneBody, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kHessianOneBodyTermsUnserved.id);
}

TEST(TotalHessianTest, AnUnknownOrbitalIrrepRefusesTheSymmetryPath) {
    auto basis = LoadSto3gBasis({"N", "H"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto molecule = qcx::symmetry::testing::MakeAmmonia();
    ASSERT_TRUE(molecule.has_value());
    auto reference = MakeReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    // Mix two degenerate occupied columns so the orbital basis is no longer
    // symmetry-pure; the density is unchanged, so the reference stays
    // stationary.
    const Eigen::Index n = reference->coefficients.rows();
    ASSERT_GT(n, 3);
    const double cosine = std::cos(0.3);
    const double sine = std::sin(0.3);
    Eigen::MatrixXd mixing = Eigen::MatrixXd::Identity(n, n);
    mixing(2, 2) = cosine;
    mixing(2, 3) = -sine;
    mixing(3, 2) = sine;
    mixing(3, 3) = cosine;
    ScfGradientReference mixed = *reference;
    mixed.coefficients = reference->coefficients * mixing;

    TotalHessianOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.useDensityScreening = false;
    options.symmetryAdapted = true;
    const auto refused = ComputeTotalHessian(*molecule, *basis, mixed, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kHessianOrbitalIrrepUnknown.id);
}

} // namespace
