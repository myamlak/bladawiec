// The RI-J-link closed-shell Hessian and fitted response action's acceptance:
// the full total Hessian against central finite differences of the analytic
// fitted gradient with the SCF reconverged at every displaced geometry, the
// metric-second-derivative and mixed-builder controls, the unserved-builder
// refusals, and the exact-fit response action against the direct action.

#include "../../integrals/src/internal/ri_product_space.hpp"
#include "h2_sto3g.hpp"
#include "h2o_sto3g.hpp"
#include "internal/hessian_terms.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/ri_engine.hpp"
#include "qcx/integrals/ri_gradient.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/properties/hessian.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/scf/gradient_reference.hpp"
#include "qcx/scf/rhf.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <filesystem>
#include <gtest/gtest.h>
#include <string>
#include <utility>
#include <vector>

namespace qcx::integrals {
// Test-only seam: the planted metric-second-derivative mutant lives in the
// library translation unit but is deliberately not part of the public header.
qcx::Result<RiCoulombDerivative> ComputeRiCoulombDerivativeOmittingMetricSecondDerivativeForTesting(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::basisset::BasisSet& auxBasisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    std::span<const std::size_t> coordinates,
    const RiCoulombDerivativeOptions& options);
} // namespace qcx::integrals

namespace {

using qcx::molecule::Atom;
using qcx::molecule::Molecule;
using qcx::properties::ComputeTotalGradient;
using qcx::properties::ComputeTotalHessian;
using qcx::properties::TotalGradientOptions;
using qcx::properties::TotalGradientRiOptions;
using qcx::properties::TotalHessian;
using qcx::properties::TotalHessianOptions;
using qcx::properties::TwoElectronGradientRoute;
using qcx::scf::ScfGradientReference;
using qcx::testing::ToMatrix;
using qcx::testing::ToTensor;
using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

constexpr std::size_t kAtoms = 3;
constexpr std::size_t kOccupied = 5;
constexpr std::size_t kCoordinates = 3 * kAtoms;

// The C1-distorted water geometry of the Hessian tests (Bohr, atom-major in
// canonical order: the two H atoms by ascending x, then O).
constexpr std::array<double, kCoordinates> kReferenceCoordinates{
    -1.47, 1.05, -0.13, 1.430428808474167, 1.107157044080814, 0.01, 0.0, 0.0, 0.0729};

constexpr qcx::integrals::AccuracyPreset kAccuracy = qcx::integrals::AccuracyPreset::kTight;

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

using Geometry = std::array<double, kCoordinates>;

Geometry DisplacedGeometry(const Geometry& geometry, std::size_t coordinate, double delta) {
    Geometry moved = geometry;
    moved[coordinate] += delta;
    return moved;
}

qcx::Result<Molecule> MakeMolecule(const Geometry& geometry) {
    auto coordinates = CpuTensor2::Create({kAtoms, std::size_t{3}});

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

qcx::Result<qcx::basisset::BasisSet> AuxBasis() {
    const std::filesystem::path root(QcxBasisDataDir);
    return qcx::basisset::ParseNwchemDirectoryFiltered((root / "cc-pvdz").string(),
                                                       std::array<int, 2>{1, 8});
}

qcx::Result<ScfGradientReference> MakeFittedReference(const Molecule& molecule,
                                                      const qcx::basisset::BasisSet& basis,
                                                      const qcx::basisset::BasisSet& aux) {
    const auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basis);
    const auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basis);
    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basis);

    if (!overlap.has_value() || !kinetic.has_value() || !nuclear.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's integral build failed"});
    }

    const Eigen::MatrixXd core = ToMatrix(*kinetic) + ToMatrix(*nuclear);
    auto coreTensor = ToTensor(core);

    if (!coreTensor.has_value())
    {
        return std::unexpected(coreTensor.error());
    }

    qcx::integrals::RiEngineOptions engine;
    engine.accuracy = kAccuracy;
    auto builder =
        qcx::integrals::RiJkFockBuilder::Create(molecule, basis, aux, *coreTensor, engine);

    if (!builder.has_value())
    {
        return std::unexpected(builder.error());
    }

    qcx::scf::FockBuilderFn fock =
        [built =
             std::move(*builder)](const Eigen::MatrixXd& density) -> qcx::Result<Eigen::MatrixXd> {
        auto rho = ToTensor(0.5 * density);

        if (!rho.has_value())
        {
            return std::unexpected(rho.error());
        }

        auto matrix = built.BuildFock(*rho);

        if (!matrix.has_value())
        {
            return std::unexpected(matrix.error());
        }

        return ToMatrix(*matrix);
    };
    qcx::scf::RhfOptions options;
    options.maxIterations = 300;
    options.energyTolerance = 1e-10;
    options.densityTolerance = 1e-8;
    const auto result = qcx::scf::RunRhfScf(molecule, ToMatrix(*overlap), core, options, fock);

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    if (!result->converged)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "the fitted fixture's SCF did not converge"});
    }

    auto reference = qcx::scf::ExtractGradientReference(*result, kOccupied);

    if (!reference.has_value())
    {
        return std::unexpected(reference.error());
    }

    reference->fockProvenance.family = "ri_j_link";
    reference->fockProvenance.auxiliaryBasisDigest = qcx::basisset::BasisSetDigest(aux);
    reference->fockProvenance.metricFloorEpsilon = engine.metricFloorEpsilon;
    reference->fockProvenance.accuracyPreset = qcx::integrals::AccuracyPresetName(engine.accuracy);
    reference->fockProvenance.oneBodyTermDigest = reference->oneBodyTermDigest;
    return *reference;
}

qcx::Result<ScfGradientReference> MakeExactReference(const Molecule& molecule,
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
            qcx::Error{qcx::ErrorCode::kInternalError, "the exact fixture's SCF did not converge"});
    }

    return qcx::scf::ExtractGradientReference(*result, kOccupied);
}

qcx::grid::XcGridSettings HessianGridSettings() {
    qcx::grid::XcGridSettings settings;
    settings.radialPoints = 20;
    settings.angularPoints = 50;
    settings.blockTarget = 256;
    return settings;
}

qcx::Result<ScfGradientReference> RunFittedKsReference(const Molecule& molecule,
                                                       const qcx::basisset::BasisSet& basis,
                                                       const qcx::basisset::BasisSet& aux,
                                                       const Eigen::MatrixXd& initialDensity) {
    const auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basis);
    const auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basis);
    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basis);

    if (!overlap.has_value() || !kinetic.has_value() || !nuclear.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's integral build failed"});
    }

    const Eigen::MatrixXd core = ToMatrix(*kinetic) + ToMatrix(*nuclear);
    auto coreTensor = ToTensor(core);

    if (!coreTensor.has_value())
    {
        return std::unexpected(coreTensor.error());
    }

    qcx::integrals::RiEngineOptions engineOptions;
    engineOptions.accuracy = kAccuracy;
    auto builder =
        qcx::integrals::RiJkFockBuilder::Create(molecule, basis, aux, *coreTensor, engineOptions);

    if (!builder.has_value())
    {
        return std::unexpected(builder.error());
    }

    auto engine = qcx::grid::XcGridEngine::Create(molecule, basis, "pbe", HessianGridSettings());

    if (!engine.has_value())
    {
        return std::unexpected(engine.error());
    }

    Eigen::MatrixXd density = initialDensity;
    Eigen::MatrixXd coefficients = Eigen::MatrixXd::Identity(
        static_cast<Eigen::Index>(kOccupied + 2), static_cast<Eigen::Index>(kOccupied + 2));
    Eigen::VectorXd energies = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(kOccupied + 2));
    int iterations = 0;
    Eigen::MatrixXd coulomb = Eigen::MatrixXd::Zero(density.rows(), density.cols());

    for (int iteration = 0; iteration < 400; ++iteration)
    {
        auto xc = engine->EvaluateClosedShell(density);

        if (!xc.has_value())
        {
            return std::unexpected(xc.error());
        }

        const Eigen::MatrixXd potential = 0.5 * (xc->potentialAlpha + xc->potentialBeta);
        auto rho = ToTensor(0.5 * density);

        if (!rho.has_value())
        {
            return std::unexpected(rho.error());
        }

        auto built = builder->BuildCoulombOnly(*rho);

        if (!built.has_value())
        {
            return std::unexpected(built.error());
        }

        coulomb = ToMatrix(*built);
        const Eigen::MatrixXd fock = core + coulomb + potential;
        Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> solver(fock, ToMatrix(*overlap));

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

    auto rho = ToTensor(0.5 * density);

    if (!rho.has_value())
    {
        return std::unexpected(rho.error());
    }

    auto built = builder->BuildCoulombOnly(*rho);

    if (!built.has_value())
    {
        return std::unexpected(built.error());
    }

    coulomb = ToMatrix(*built);
    const double electronic = (density.cwiseProduct(core)).sum() +
                              0.5 * (density.cwiseProduct(coulomb)).sum() + finalXc->energy;
    ScfGradientReference reference;
    reference.numBasisFunctions = density.rows();
    reference.numOccupied = kOccupied;
    reference.numVirtual = 2;
    reference.totalEnergy = electronic;
    reference.electronicEnergy = electronic;
    reference.iterations = iterations;
    reference.coefficients = std::move(coefficients);
    reference.orbitalEnergies = std::move(energies);
    reference.density = std::move(density);
    reference.fockProvenance.family = "ri_j_link";
    reference.fockProvenance.auxiliaryBasisDigest = qcx::basisset::BasisSetDigest(aux);
    reference.fockProvenance.metricFloorEpsilon = engineOptions.metricFloorEpsilon;
    reference.fockProvenance.accuracyPreset =
        qcx::integrals::AccuracyPresetName(engineOptions.accuracy);
    reference.fockProvenance.oneBodyTermDigest = reference.oneBodyTermDigest;
    return reference;
}

TotalGradientOptions FittedGradientOptions(const qcx::basisset::BasisSet& aux) {
    TotalGradientOptions options;
    options.eri.accuracy = kAccuracy;
    options.eri.screen = false;
    options.useDensityScreening = false;
    options.route = TwoElectronGradientRoute::kRiJLink;
    options.ri = TotalGradientRiOptions{&aux};
    return options;
}

TotalHessianOptions FittedHessianOptions(const qcx::basisset::BasisSet& aux) {
    TotalHessianOptions options;
    options.eri.accuracy = kAccuracy;
    options.eri.screen = false;
    options.useDensityScreening = false;
    options.symmetryAdapted = false;
    options.route = TwoElectronGradientRoute::kRiJLink;
    options.ri = TotalGradientRiOptions{&aux};
    return options;
}

qcx::Result<Eigen::MatrixXd> NumericalFittedHessian(const qcx::basisset::BasisSet& basis,
                                                    const qcx::basisset::BasisSet& aux,
                                                    const Geometry& geometry,
                                                    double step) {
    Eigen::MatrixXd numerical = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(kCoordinates),
                                                      static_cast<Eigen::Index>(kCoordinates));

    for (std::size_t column = 0; column < kCoordinates; ++column)
    {
        auto plusMolecule = MakeMolecule(DisplacedGeometry(geometry, column, step));
        auto minusMolecule = MakeMolecule(DisplacedGeometry(geometry, column, -step));

        if (!plusMolecule.has_value())
        {
            return std::unexpected(plusMolecule.error());
        }

        if (!minusMolecule.has_value())
        {
            return std::unexpected(minusMolecule.error());
        }

        auto plusReference = MakeFittedReference(*plusMolecule, basis, aux);
        auto minusReference = MakeFittedReference(*minusMolecule, basis, aux);

        if (!plusReference.has_value())
        {
            return std::unexpected(plusReference.error());
        }

        if (!minusReference.has_value())
        {
            return std::unexpected(minusReference.error());
        }

        auto plusGradient =
            ComputeTotalGradient(*plusMolecule, basis, *plusReference, FittedGradientOptions(aux));
        auto minusGradient = ComputeTotalGradient(
            *minusMolecule, basis, *minusReference, FittedGradientOptions(aux));

        if (!plusGradient.has_value())
        {
            return std::unexpected(plusGradient.error());
        }

        if (!minusGradient.has_value())
        {
            return std::unexpected(minusGradient.error());
        }

        numerical.col(static_cast<Eigen::Index>(column)) =
            (plusGradient->gradient - minusGradient->gradient) / (2.0 * step);
    }

    return numerical;
}

qcx::Result<Eigen::MatrixXd> FixedDensityRiHessian(const Molecule& molecule,
                                                   const qcx::basisset::BasisSet& basis,
                                                   const qcx::basisset::BasisSet& aux,
                                                   const Eigen::MatrixXd& density,
                                                   bool omitMetricSecondDerivative) {
    auto densityTensor = ToTensor(density);

    if (!densityTensor.has_value())
    {
        return std::unexpected(densityTensor.error());
    }

    std::vector<std::size_t> coordinates;
    coordinates.reserve(2 * kCoordinates * kCoordinates);

    for (std::size_t first = 0; first < kCoordinates; ++first)
    {
        for (std::size_t second = 0; second < kCoordinates; ++second)
        {
            coordinates.push_back(first);
            coordinates.push_back(second);
        }
    }

    qcx::integrals::RiCoulombDerivativeOptions options;
    options.order = 2;
    options.useDensityScreening = false;
    options.accuracy = kAccuracy;
    options.metricFloorEpsilon = 1e-10;
    auto derivative =
        omitMetricSecondDerivative
            ? qcx::integrals::ComputeRiCoulombDerivativeOmittingMetricSecondDerivativeForTesting(
                  molecule, basis, aux, *densityTensor, coordinates, options)
            : qcx::integrals::ComputeRiCoulombDerivative(
                  molecule, basis, aux, *densityTensor, coordinates, options);

    if (!derivative.has_value())
    {
        return std::unexpected(derivative.error());
    }

    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(kCoordinates),
                                                    static_cast<Eigen::Index>(kCoordinates));

    for (std::size_t row = 0; row < kCoordinates; ++row)
    {
        for (std::size_t column = 0; column < kCoordinates; ++column)
        {
            hessian(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                derivative->values(static_cast<Eigen::Index>(row * kCoordinates + column));
        }
    }

    return hessian;
}

/// The exact-fit H2 orbital basis: one primitive s and one primitive p per
/// hydrogen, both exponent 1.
inline constexpr std::string_view kExactFitOrbital = R"(BASIS "ao basis" SPHERICAL PRINT
H    S
      1.0     1.0
H    P
      1.0     1.0
END
)";

/// The exact-fit auxiliary basis: s and p of twice the orbital exponent at
/// each hydrogen, which spans every same-centre orbital product.
inline constexpr std::string_view kExactFitAuxiliary = R"(BASIS "ao basis" SPHERICAL PRINT
H    S
      2.0     1.0
H    P
      2.0     1.0
END
)";

} // namespace

TEST(RiJTotalHessian, FiniteDifferenceOfReconvergedGradient) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    const auto aux = AuxBasis();
    ASSERT_TRUE(basis.has_value() && aux.has_value());
    const Geometry geometry = kReferenceCoordinates;
    auto molecule = MakeMolecule(geometry);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto reference = MakeFittedReference(*molecule, *basis, *aux);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    const TotalHessianOptions options = FittedHessianOptions(*aux);
    const auto hessian = ComputeTotalHessian(*molecule, *basis, *reference, options);
    ASSERT_TRUE(hessian.has_value()) << hessian.error().message;
    ASSERT_EQ(hessian->hessian.rows(), static_cast<Eigen::Index>(kCoordinates));
    ASSERT_EQ(hessian->hessian.cols(), static_cast<Eigen::Index>(kCoordinates));
    EXPECT_EQ(hessian->builderFamily, "ri_j_link");
    EXPECT_DOUBLE_EQ(hessian->metricFloorEpsilon, 1e-10);
    EXPECT_GT(hessian->counts.riCoulombTensorQuartets, 0U);
    EXPECT_GT(hessian->counts.riCoulombMetricQuartets, 0U);
    EXPECT_GT(hessian->counts.riFockDerivativeTensorQuartets, 0U);
    EXPECT_LT(hessian->stationarityResidual, 1e-7);
    ASSERT_EQ(hessian->responseIterations.size(), kCoordinates);
    ASSERT_EQ(hessian->responseResiduals.size(), kCoordinates);

    for (const double residual : hessian->responseResiduals)
    {
        EXPECT_LE(residual, options.responseTolerance);
    }

    constexpr double kStep = 1e-4;
    auto numerical = NumericalFittedHessian(*basis, *aux, geometry, kStep);
    ASSERT_TRUE(numerical.has_value()) << numerical.error().message;

    const double deviation = (hessian->hessian - *numerical).cwiseAbs().maxCoeff();
    ::testing::Test::RecordProperty("h3_fd_deviation", Scientific(deviation));
    ::testing::Test::RecordProperty("stationarity", Scientific(hessian->stationarityResidual));
    ::testing::Test::RecordProperty("response_asymmetry", Scientific(hessian->responseAsymmetry));
    ::testing::Test::RecordProperty("ri_coulomb_energy", Scientific(hessian->riCoulombEnergy));
    EXPECT_LT(deviation, 1e-6);

    // The step window: h/2 and 2h around the gate step on the diagonal and
    // two off-diagonal entries.
    constexpr std::array<std::pair<std::size_t, std::size_t>, 3> kProbeEntries{
        {{0, 0}, {0, 1}, {4, 7}}};
    constexpr std::array<double, 2> kWindowSteps{5e-5, 2e-4};

    for (const double windowStep : kWindowSteps)
    {
        auto windowNumerical = NumericalFittedHessian(*basis, *aux, geometry, windowStep);
        ASSERT_TRUE(windowNumerical.has_value()) << windowNumerical.error().message;

        for (const auto& entry : kProbeEntries)
        {
            const Eigen::Index row = static_cast<Eigen::Index>(entry.first);
            const Eigen::Index column = static_cast<Eigen::Index>(entry.second);
            const double analytic = hessian->hessian(row, column);
            const double difference = std::abs(analytic - (*windowNumerical)(row, column));
            const std::string name = "probe_" + std::to_string(entry.first) + "_" +
                                     std::to_string(entry.second) + "_" +
                                     (windowStep < kStep ? "half" : "double");
            ::testing::Test::RecordProperty(name, Scientific(difference));
            EXPECT_LT(difference, 1e-5)
                << "entry (" << entry.first << ", " << entry.second << ") at h = " << windowStep;
        }
    }

    const double symmetry = (hessian->hessian - hessian->hessian.transpose()).cwiseAbs().maxCoeff();
    ::testing::Test::RecordProperty("symmetry_residual", Scientific(symmetry));
    EXPECT_LT(symmetry, 1e-9);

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

    ::testing::Test::RecordProperty("translation_sum", Scientific(translationSum));
    EXPECT_LT(translationSum, 1e-8);
}

TEST(RiJTotalHessian, PureKsRouteMatchesFiniteDifferences) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    const auto aux = AuxBasis();
    ASSERT_TRUE(basis.has_value());
    ASSERT_TRUE(aux.has_value());
    const Geometry geometry = kReferenceCoordinates;
    auto molecule = MakeMolecule(geometry);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto rhf = MakeExactReference(*molecule, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    auto reference = RunFittedKsReference(*molecule, *basis, *aux, rhf->density);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    TotalGradientOptions gradientOptions = FittedGradientOptions(*aux);
    gradientOptions.xc =
        qcx::properties::TotalGradientXcOptions{"pbe", HessianGridSettings(), 0.0, {}};

    TotalHessianOptions options = FittedHessianOptions(*aux);
    options.xc = gradientOptions.xc;
    const auto hessian = ComputeTotalHessian(*molecule, *basis, *reference, options);
    ASSERT_TRUE(hessian.has_value()) << hessian.error().message;
    EXPECT_EQ(hessian->builderFamily, "ri_j_link");
    EXPECT_DOUBLE_EQ(hessian->exchangeFraction, 0.0);
    EXPECT_LT(hessian->stationarityResidual, 1e-7);

    const auto gradientAt = [&](const Geometry& movedGeometry) -> Eigen::VectorXd {
        auto movedMolecule = MakeMolecule(movedGeometry);

        if (!movedMolecule.has_value())
        {
            return Eigen::VectorXd::Constant(static_cast<Eigen::Index>(kCoordinates), 1e30);
        }

        auto movedReference =
            RunFittedKsReference(*movedMolecule, *basis, *aux, reference->density);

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
    Eigen::MatrixXd numerical = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(kCoordinates),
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
    ::testing::Test::RecordProperty("pure_ks_fd_deviation", Scientific(deviation));
    EXPECT_LT(deviation, 1e-6);
}

TEST(RiJHessianControls, MetricSecondDerivativeAndMixedBuilderMustFail) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    const auto aux = AuxBasis();
    ASSERT_TRUE(basis.has_value() && aux.has_value());
    const Geometry geometry = kReferenceCoordinates;
    auto molecule = MakeMolecule(geometry);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto reference = MakeFittedReference(*molecule, *basis, *aux);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    const TotalHessianOptions options = FittedHessianOptions(*aux);
    const auto hessian = ComputeTotalHessian(*molecule, *basis, *reference, options);
    ASSERT_TRUE(hessian.has_value()) << hessian.error().message;
    auto numerical = NumericalFittedHessian(*basis, *aux, geometry, 1e-4);
    ASSERT_TRUE(numerical.has_value()) << numerical.error().message;

    auto correctRi = FixedDensityRiHessian(*molecule, *basis, *aux, reference->density, false);
    auto mutantRi = FixedDensityRiHessian(*molecule, *basis, *aux, reference->density, true);
    ASSERT_TRUE(correctRi.has_value() && mutantRi.has_value());

    const Eigen::MatrixXd mutantHessian = hessian->hessian - *correctRi + *mutantRi;
    const double mutantDeviation = (mutantHessian - *numerical).cwiseAbs().maxCoeff();
    ::testing::Test::RecordProperty("mutant_fd_deviation", Scientific(mutantDeviation));
    EXPECT_GT(mutantDeviation, 1e-4);

    auto mixedRiGroundDirectResponse =
        qcx::properties::internal::ComputeTotalHessianWithResponseRoute(
            *molecule,
            *basis,
            *reference,
            options,
            qcx::properties::internal::HessianResponseRoute::kDirectExact);
    ASSERT_TRUE(mixedRiGroundDirectResponse.has_value())
        << mixedRiGroundDirectResponse.error().message;
    const double mixedRiDirectDeviation =
        (mixedRiGroundDirectResponse->hessian - *numerical).cwiseAbs().maxCoeff();
    ::testing::Test::RecordProperty("mixed_ri_ground_direct_response",
                                    Scientific(mixedRiDirectDeviation));
    EXPECT_GT(mixedRiDirectDeviation, 1e-5);

    auto exactReference = MakeExactReference(*molecule, *basis);
    ASSERT_TRUE(exactReference.has_value()) << exactReference.error().message;
    TotalHessianOptions exactOptions;
    exactOptions.eri.accuracy = kAccuracy;
    exactOptions.eri.screen = false;
    exactOptions.useDensityScreening = false;
    exactOptions.symmetryAdapted = false;
    exactOptions.ri = TotalGradientRiOptions{&*aux};
    const auto exactHessian = ComputeTotalHessian(*molecule, *basis, *exactReference, exactOptions);
    ASSERT_TRUE(exactHessian.has_value()) << exactHessian.error().message;
    auto mixedExactGroundRiResponse =
        qcx::properties::internal::ComputeTotalHessianWithResponseRoute(
            *molecule,
            *basis,
            *exactReference,
            exactOptions,
            qcx::properties::internal::HessianResponseRoute::kFittedRiJ);
    ASSERT_TRUE(mixedExactGroundRiResponse.has_value())
        << mixedExactGroundRiResponse.error().message;
    const double mixedExactRiDeviation =
        (mixedExactGroundRiResponse->hessian - exactHessian->hessian).cwiseAbs().maxCoeff();
    ::testing::Test::RecordProperty("mixed_exact_ground_ri_response",
                                    Scientific(mixedExactRiDeviation));
    EXPECT_GT(mixedExactRiDeviation, 1e-5);
}

TEST(RiJTotalHessian, UnservedBuildersAreRefusedByName) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    const auto aux = AuxBasis();
    ASSERT_TRUE(basis.has_value() && aux.has_value());
    auto molecule = MakeMolecule(kReferenceCoordinates);
    ASSERT_TRUE(molecule.has_value());
    auto reference = MakeExactReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    TotalHessianOptions options;
    options.eri.accuracy = kAccuracy;
    options.eri.screen = false;
    options.useDensityScreening = false;
    options.ri = TotalGradientRiOptions{&*aux};

    options.route = TwoElectronGradientRoute::kRiJk;
    const auto riJk = ComputeTotalHessian(*molecule, *basis, *reference, options);
    ASSERT_FALSE(riJk.has_value());
    EXPECT_EQ(riJk.error().id, qcx::properties::refusal::kHessianRiJkExchangeUnserved.id);

    for (const auto route :
         {TwoElectronGradientRoute::kQfmm, TwoElectronGradientRoute::kSemiNumericalK})
    {
        options.route = route;
        const auto refused = ComputeTotalHessian(*molecule, *basis, *reference, options);
        ASSERT_FALSE(refused.has_value());
        EXPECT_EQ(refused.error().id, qcx::properties::refusal::kHessianBuilderUnserved.id);
    }

    options.route = TwoElectronGradientRoute::kRiJLink;
    options.ri.reset();
    const auto missingAux = ComputeTotalHessian(*molecule, *basis, *reference, options);
    ASSERT_FALSE(missingAux.has_value());
    EXPECT_EQ(missingAux.error().code, qcx::ErrorCode::kInvalidArgument);
}

TEST(RiJTotalHessian, FittedResponseReferenceIsServedAndGradientRefusesUnservedBuilders) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    const auto aux = AuxBasis();
    ASSERT_TRUE(basis.has_value());
    ASSERT_TRUE(aux.has_value());
    auto molecule = MakeMolecule(kReferenceCoordinates);
    ASSERT_TRUE(molecule.has_value());
    auto fittedReference = MakeFittedReference(*molecule, *basis, *aux);
    ASSERT_TRUE(fittedReference.has_value()) << fittedReference.error().message;

    const TotalGradientOptions fittedOptions = FittedGradientOptions(*aux);
    auto built = qcx::properties::BuildResponseReference(
        *molecule, *basis, *fittedReference, fittedOptions, std::nullopt);
    ASSERT_TRUE(built.has_value()) << built.error().message;
    EXPECT_DOUBLE_EQ(built->exchange.fullRange, 1.0);
    EXPECT_LT(built->stationarityResidual, 1e-6);

    auto exactReference = MakeExactReference(*molecule, *basis);
    ASSERT_TRUE(exactReference.has_value()) << exactReference.error().message;
    TotalGradientOptions gradientOptions;
    gradientOptions.eri.accuracy = kAccuracy;
    gradientOptions.eri.screen = false;
    gradientOptions.useDensityScreening = false;

    for (const auto route :
         {TwoElectronGradientRoute::kQfmm, TwoElectronGradientRoute::kSemiNumericalK})
    {
        gradientOptions.route = route;
        const auto refused =
            ComputeTotalGradient(*molecule, *basis, *exactReference, gradientOptions);
        ASSERT_FALSE(refused.has_value());
        EXPECT_EQ(refused.error().id, qcx::properties::refusal::kGradientBuilderUnserved.id);
    }
}

TEST(RiJFittedDerivatives, FockBlocksMatchFiniteDifferencesAndBatchedCoulombMatchesSingle) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    const auto aux = AuxBasis();
    ASSERT_TRUE(basis.has_value());
    ASSERT_TRUE(aux.has_value());
    const Geometry geometry = kReferenceCoordinates;
    auto molecule = MakeMolecule(geometry);
    ASSERT_TRUE(molecule.has_value());
    auto reference = MakeFittedReference(*molecule, *basis, *aux);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    const auto coreFor = [&](const Molecule& target) -> qcx::Result<CpuTensor2> {
        const auto kinetic = qcx::integrals::BuildKineticMatrix(target, *basis);
        const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(target, *basis);

        if (!kinetic.has_value() || !nuclear.has_value())
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's core build failed"});
        }

        return ToTensor(ToMatrix(*kinetic) + ToMatrix(*nuclear));
    };

    auto coreTensor = coreFor(*molecule);
    ASSERT_TRUE(coreTensor.has_value()) << coreTensor.error().message;
    qcx::integrals::RiEngineOptions engine;
    engine.accuracy = kAccuracy;
    auto builder =
        qcx::integrals::RiJkFockBuilder::Create(*molecule, *basis, *aux, *coreTensor, engine);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;

    auto firstDensity = ToTensor(reference->density);
    ASSERT_TRUE(firstDensity.has_value());
    auto secondDensity = ToTensor(-0.4 * reference->density);
    ASSERT_TRUE(secondDensity.has_value());
    std::vector<CpuTensor2> densities;
    densities.push_back(std::move(*firstDensity));
    densities.push_back(std::move(*secondDensity));
    auto densityTensor = ToTensor(reference->density);
    ASSERT_TRUE(densityTensor.has_value());
    auto many = builder->BuildCoulombMany(densities);
    ASSERT_TRUE(many.has_value()) << many.error().message;
    ASSERT_EQ(many->size(), densities.size());

    for (std::size_t index = 0; index < densities.size(); ++index)
    {
        auto single = builder->BuildCoulombOnly(densities[index]);
        ASSERT_TRUE(single.has_value()) << single.error().message;
        const double difference =
            (ToMatrix((*many)[index]) - ToMatrix(*single)).cwiseAbs().maxCoeff();
        ::testing::Test::RecordProperty("batched_coulomb_difference_" + std::to_string(index),
                                        Scientific(difference));
        EXPECT_LT(difference, 1e-12);
    }

    const std::size_t occupied = reference->numOccupied;
    const std::size_t virtuals = reference->numVirtual;
    qcx::integrals::RiCoulombFockDerivativeOptions options;
    options.accuracy = kAccuracy;
    options.useDensityScreening = false;
    options.metricFloorEpsilon = 1e-10;
    auto derivative =
        qcx::integrals::ComputeRiCoulombFockDerivative(*molecule,
                                                       *basis,
                                                       *aux,
                                                       *densityTensor,
                                                       RowMajor(reference->coefficients),
                                                       occupied,
                                                       virtuals,
                                                       options);
    ASSERT_TRUE(derivative.has_value()) << derivative.error().message;
    EXPECT_GT(derivative->counts.tensorQuartets, 0U);
    EXPECT_EQ(derivative->metricGate.truncatedEigenvalues, 0U);
    EXPECT_GT(derivative->metricGate.distanceToFloor, 0.0);

    qcx::integrals::RiCoulombDerivativeOptions metricOptions;
    metricOptions.order = 1;
    metricOptions.useDensityScreening = false;
    metricOptions.accuracy = kAccuracy;
    metricOptions.metricFloorEpsilon = 1e-10;
    const std::vector<std::size_t> oneCoordinate{0};
    auto metricDerivative =
        qcx::integrals::ComputeRiCoulombDerivative(*molecule,
                                                   *basis,
                                                   *aux,
                                                   *densityTensor,
                                                   std::span<const std::size_t>(oneCoordinate),
                                                   metricOptions);
    ASSERT_TRUE(metricDerivative.has_value()) << metricDerivative.error().message;
    EXPECT_EQ(metricDerivative->metricGate.truncatedEigenvalues, 0U);
    EXPECT_FALSE(metricDerivative->screeningGate.active);

    metricOptions.metricFloorEpsilon = 1.0;
    auto flooredDerivative =
        qcx::integrals::ComputeRiCoulombDerivative(*molecule,
                                                   *basis,
                                                   *aux,
                                                   *densityTensor,
                                                   std::span<const std::size_t>(oneCoordinate),
                                                   metricOptions);
    ASSERT_TRUE(flooredDerivative.has_value()) << flooredDerivative.error().message;
    EXPECT_GT(flooredDerivative->metricGate.truncatedEigenvalues, 0U);

    metricOptions.metricFloorEpsilon = 1e-10;
    metricOptions.useDensityScreening = true;
    auto screenedDerivative =
        qcx::integrals::ComputeRiCoulombDerivative(*molecule,
                                                   *basis,
                                                   *aux,
                                                   *densityTensor,
                                                   std::span<const std::size_t>(oneCoordinate),
                                                   metricOptions);
    ASSERT_TRUE(screenedDerivative.has_value()) << screenedDerivative.error().message;
    EXPECT_TRUE(screenedDerivative->screeningGate.active);
    EXPECT_GT(screenedDerivative->screeningGate.tasksOffered, 0U);
    EXPECT_EQ(screenedDerivative->screeningGate.boundary,
              screenedDerivative->screeningGate.minimumRelativeMargin <= 1e-3);
    ::testing::Test::RecordProperty(
        "screen_min_relative_margin",
        Scientific(screenedDerivative->screeningGate.minimumRelativeMargin));

    constexpr double kStep = 1e-5;
    double worst = 0.0;

    for (std::size_t coordinate = 0; coordinate < kCoordinates; ++coordinate)
    {
        auto plusMolecule = MakeMolecule(DisplacedGeometry(geometry, coordinate, kStep));
        auto minusMolecule = MakeMolecule(DisplacedGeometry(geometry, coordinate, -kStep));
        ASSERT_TRUE(plusMolecule.has_value() && minusMolecule.has_value());
        auto plusCore = coreFor(*plusMolecule);
        auto minusCore = coreFor(*minusMolecule);
        ASSERT_TRUE(plusCore.has_value() && minusCore.has_value());
        auto plusBuilder =
            qcx::integrals::RiJkFockBuilder::Create(*plusMolecule, *basis, *aux, *plusCore, engine);
        auto minusBuilder = qcx::integrals::RiJkFockBuilder::Create(
            *minusMolecule, *basis, *aux, *minusCore, engine);
        ASSERT_TRUE(plusBuilder.has_value() && minusBuilder.has_value());
        auto rho = ToTensor(0.5 * reference->density);
        ASSERT_TRUE(rho.has_value());
        auto plusMatrix = plusBuilder->BuildCoulombOnly(*rho);
        auto minusMatrix = minusBuilder->BuildCoulombOnly(*rho);
        ASSERT_TRUE(plusMatrix.has_value() && minusMatrix.has_value());
        const Eigen::MatrixXd plusBlock =
            reference->coefficients.transpose() * ToMatrix(*plusMatrix) * reference->coefficients;
        const Eigen::MatrixXd minusBlock =
            reference->coefficients.transpose() * ToMatrix(*minusMatrix) * reference->coefficients;
        const Eigen::MatrixXd numeric = (plusBlock - minusBlock) / (2.0 * kStep);

        for (std::size_t a = 0; a < virtuals; ++a)
        {
            for (std::size_t i = 0; i < occupied; ++i)
            {
                const double analytic = derivative->occupiedVirtual(
                    static_cast<Eigen::Index>(coordinate * virtuals + a),
                    static_cast<Eigen::Index>(i));
                worst =
                    std::max(worst,
                             std::abs(analytic - numeric(static_cast<Eigen::Index>(occupied + a),
                                                         static_cast<Eigen::Index>(i))));
            }
        }

        for (std::size_t i = 0; i < occupied; ++i)
        {
            for (std::size_t j = 0; j < occupied; ++j)
            {
                const double analytic = derivative->occupiedOccupied(
                    static_cast<Eigen::Index>(coordinate * occupied + i),
                    static_cast<Eigen::Index>(j));
                worst = std::max(worst,
                                 std::abs(analytic - numeric(static_cast<Eigen::Index>(i),
                                                             static_cast<Eigen::Index>(j))));
            }
        }
    }

    ::testing::Test::RecordProperty("fock_derivative_fd_worst", Scientific(worst));
    EXPECT_LT(worst, 1e-6);
}

TEST(RiJResponseAction, MatchesDirectAtExactProductFit) {
    auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::basisset::ParseNwchemText(kExactFitOrbital);
    auto aux = qcx::basisset::ParseNwchemText(kExactFitAuxiliary);
    ASSERT_TRUE(basis.has_value() && aux.has_value()) << basis.error().message;

    auto zeroCore = ToTensor(Eigen::MatrixXd::Zero(8, 8));
    ASSERT_TRUE(zeroCore.has_value()) << zeroCore.error().message;
    qcx::integrals::RiEngineOptions engine;
    engine.accuracy = kAccuracy;
    auto builder =
        qcx::integrals::RiJkFockBuilder::Create(*molecule, *basis, *aux, *zeroCore, engine);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;

    for (const double exchangeFraction : {1.0, 0.0})
    {
        for (const std::size_t side : {std::size_t{0}, std::size_t{1}})
        {
            qcx::response::ResponseReference reference;
            reference.alpha.occupied = Eigen::MatrixXd::Zero(8, 1);
            reference.alpha.virtuals = Eigen::MatrixXd::Zero(8, 3);
            const Eigen::Index base = static_cast<Eigen::Index>(4 * side);
            reference.alpha.occupied(base, 0) = 1.0;
            reference.alpha.virtuals(base + 1, 0) = 1.0;
            reference.alpha.virtuals(base + 2, 1) = 1.0;
            reference.alpha.virtuals(base + 3, 2) = 1.0;
            reference.alpha.fockOcc = Eigen::MatrixXd::Constant(1, 1, 0.7);
            reference.alpha.fockVir = Eigen::MatrixXd::Zero(3, 3);
            reference.alpha.fockVir(0, 0) = 1.3;
            reference.alpha.fockVir(1, 1) = 1.4;
            reference.alpha.fockVir(2, 2) = 1.5;
            reference.densityAlpha =
                0.5 * reference.alpha.occupied * reference.alpha.occupied.transpose();
            reference.densityBeta = reference.densityAlpha;
            reference.exchange = qcx::response::ExactExchangeSplit{exchangeFraction, 0.0, 0.0};

            qcx::response::RotationSpace space;
            space.occupiedAlpha = 1;
            space.virtualAlpha = 3;
            space.occupiedBeta = 1;
            space.virtualBeta = 3;
            space.coupling = qcx::response::SpinCoupling::kSinglet;

            qcx::response::DirectPairedResponseOptions directOptions;
            directOptions.accuracy = kAccuracy;
            directOptions.useDensityScreening = false;
            directOptions.usePerElementScreening = false;
            auto direct = qcx::response::DirectPairedResponse::Create(
                *molecule, *basis, reference, space, nullptr, directOptions);
            ASSERT_TRUE(direct.has_value()) << direct.error().message;

            qcx::response::DirectPairedResponseOptions fittedOptions = directOptions;
            fittedOptions.fittedBuilder = &*builder;
            auto fitted = qcx::response::DirectPairedResponse::Create(
                *molecule, *basis, reference, space, nullptr, fittedOptions);
            ASSERT_TRUE(fitted.has_value()) << fitted.error().message;

            const std::vector<std::vector<double>> trials{
                {0.7, -0.3, 1.1}, {0.2, 0.9, -0.5}, {-1.3, 0.4, 0.8}};
            std::vector<std::vector<double>> directSigma(trials.size());
            std::vector<std::vector<double>> fittedSigma(trials.size());
            auto directStats =
                direct->ApplyMany(qcx::response::ResponseSymmetry::kPlus, trials, directSigma);
            auto fittedStats =
                fitted->ApplyMany(qcx::response::ResponseSymmetry::kPlus, trials, fittedSigma);
            ASSERT_TRUE(directStats.has_value()) << directStats.error().message;
            ASSERT_TRUE(fittedStats.has_value()) << fittedStats.error().message;

            double worst = 0.0;

            for (std::size_t trial = 0; trial < trials.size(); ++trial)
            {
                for (std::size_t entry = 0; entry < trials[trial].size(); ++entry)
                {
                    worst = std::max(
                        worst, std::abs(directSigma[trial][entry] - fittedSigma[trial][entry]));
                }
            }

            const std::string prefix = "exchange_" +
                                       std::to_string(static_cast<int>(exchangeFraction)) +
                                       "_side_" + std::to_string(side);
            ::testing::Test::RecordProperty(prefix + "_worst", Scientific(worst));
            EXPECT_LT(worst, 1e-9) << prefix;
        }
    }
}

TEST(RiJResponseAction, FittedMatchesDirectForEveryCouplingAndCombination) {
    auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::basisset::ParseNwchemText(kExactFitOrbital);
    auto aux = qcx::basisset::ParseNwchemText(kExactFitAuxiliary);
    ASSERT_TRUE(basis.has_value() && aux.has_value()) << basis.error().message;

    auto zeroCore = ToTensor(Eigen::MatrixXd::Zero(8, 8));
    ASSERT_TRUE(zeroCore.has_value()) << zeroCore.error().message;
    qcx::integrals::RiEngineOptions engine;
    engine.accuracy = kAccuracy;
    auto builder =
        qcx::integrals::RiJkFockBuilder::Create(*molecule, *basis, *aux, *zeroCore, engine);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;

    qcx::response::ResponseReference closed;
    closed.alpha.occupied = Eigen::MatrixXd::Zero(8, 1);
    closed.alpha.virtuals = Eigen::MatrixXd::Zero(8, 3);
    closed.alpha.occupied(0, 0) = 1.0;
    closed.alpha.virtuals(1, 0) = 1.0;
    closed.alpha.virtuals(2, 1) = 1.0;
    closed.alpha.virtuals(3, 2) = 1.0;
    closed.alpha.fockOcc = Eigen::MatrixXd::Constant(1, 1, 0.7);
    closed.alpha.fockVir = Eigen::MatrixXd::Zero(3, 3);
    closed.alpha.fockVir(0, 0) = 1.3;
    closed.alpha.fockVir(1, 1) = 1.4;
    closed.alpha.fockVir(2, 2) = 1.5;
    closed.densityAlpha = 0.5 * closed.alpha.occupied * closed.alpha.occupied.transpose();
    closed.densityBeta = closed.densityAlpha;

    qcx::response::SpinBlocks beta;
    beta.occupied = Eigen::MatrixXd::Zero(8, 1);
    beta.virtuals = Eigen::MatrixXd::Zero(8, 3);
    beta.occupied(4, 0) = 1.0;
    beta.virtuals(5, 0) = 1.0;
    beta.virtuals(6, 1) = 1.0;
    beta.virtuals(7, 2) = 1.0;
    beta.fockOcc = closed.alpha.fockOcc;
    beta.fockVir = closed.alpha.fockVir;
    qcx::response::ResponseReference open = closed;
    open.beta = beta;
    open.densityBeta = 0.5 * beta.occupied * beta.occupied.transpose();

    const std::vector<std::vector<double>> closedTrials{
        {0.7, -0.3, 1.1}, {0.2, 0.9, -0.5}, {-1.3, 0.4, 0.8}};
    const std::vector<std::vector<double>> openTrials{{0.7, -0.3, 1.1, 0.4, -0.8, 0.2},
                                                      {0.2, 0.9, -0.5, -0.1, 0.6, 0.3},
                                                      {-1.3, 0.4, 0.8, 0.5, 0.2, -0.7}};

    const auto compare = [&](const qcx::response::ResponseReference& reference,
                             qcx::response::SpinCoupling coupling,
                             qcx::response::ResponseSymmetry symmetry,
                             const std::vector<std::vector<double>>& trials,
                             const std::string& label) {
        qcx::response::RotationSpace space;
        space.occupiedAlpha = 1;
        space.virtualAlpha = 3;
        space.occupiedBeta = 1;
        space.virtualBeta = 3;
        space.coupling = coupling;

        qcx::response::DirectPairedResponseOptions directOptions;
        directOptions.accuracy = kAccuracy;
        directOptions.useDensityScreening = false;
        directOptions.usePerElementScreening = false;
        auto direct = qcx::response::DirectPairedResponse::Create(
            *molecule, *basis, reference, space, nullptr, directOptions);
        ASSERT_TRUE(direct.has_value()) << label << ": " << direct.error().message;

        qcx::response::DirectPairedResponseOptions fittedOptions = directOptions;
        fittedOptions.fittedBuilder = &*builder;
        auto fitted = qcx::response::DirectPairedResponse::Create(
            *molecule, *basis, reference, space, nullptr, fittedOptions);
        ASSERT_TRUE(fitted.has_value()) << label << ": " << fitted.error().message;

        std::vector<std::vector<double>> directSigma(trials.size());
        std::vector<std::vector<double>> fittedSigma(trials.size());
        auto directStats = direct->ApplyMany(symmetry, trials, directSigma);
        auto fittedStats = fitted->ApplyMany(symmetry, trials, fittedSigma);
        ASSERT_TRUE(directStats.has_value()) << label << ": " << directStats.error().message;
        ASSERT_TRUE(fittedStats.has_value()) << label << ": " << fittedStats.error().message;

        double worst = 0.0;

        for (std::size_t trial = 0; trial < trials.size(); ++trial)
        {
            ASSERT_EQ(directSigma[trial].size(), trials[trial].size()) << label;
            ASSERT_EQ(fittedSigma[trial].size(), trials[trial].size()) << label;

            for (std::size_t entry = 0; entry < trials[trial].size(); ++entry)
            {
                worst = std::max(worst,
                                 std::abs(directSigma[trial][entry] - fittedSigma[trial][entry]));
            }
        }

        ::testing::Test::RecordProperty(label + "_worst", Scientific(worst));
        EXPECT_LT(worst, 1e-9) << label;
    };

    for (const double exchangeFraction : {1.0, 0.0})
    {
        qcx::response::ResponseReference reference = closed;
        reference.exchange = qcx::response::ExactExchangeSplit{exchangeFraction, 0.0, 0.0};

        for (const qcx::response::SpinCoupling coupling :
             {qcx::response::SpinCoupling::kSinglet, qcx::response::SpinCoupling::kTriplet})
        {
            for (const qcx::response::ResponseSymmetry symmetry :
                 {qcx::response::ResponseSymmetry::kPlus, qcx::response::ResponseSymmetry::kMinus})
            {
                compare(reference,
                        coupling,
                        symmetry,
                        closedTrials,
                        "closed_ex_" + std::to_string(static_cast<int>(exchangeFraction)) +
                            "_coupling_" + std::to_string(static_cast<int>(coupling)) + "_sym_" +
                            std::to_string(static_cast<int>(symmetry)));
            }
        }

        reference = open;
        reference.exchange = qcx::response::ExactExchangeSplit{exchangeFraction, 0.0, 0.0};

        for (const qcx::response::ResponseSymmetry symmetry :
             {qcx::response::ResponseSymmetry::kPlus, qcx::response::ResponseSymmetry::kMinus})
        {
            compare(reference,
                    qcx::response::SpinCoupling::kUnrestricted,
                    symmetry,
                    openTrials,
                    "open_ex_" + std::to_string(static_cast<int>(exchangeFraction)) + "_sym_" +
                        std::to_string(static_cast<int>(symmetry)));
        }
    }
}

TEST(RiJTotalHessian, FullHessianExactProductSpaceMatchesDirect) {
    auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    constexpr std::string_view kOneSPerHydrogen = R"(BASIS "ao basis" SPHERICAL PRINT
H    S
      1.0     1.0
END
)";
    auto basis = qcx::basisset::ParseNwchemText(kOneSPerHydrogen);
    auto aux = qcx::basisset::ParseNwchemText(kExactFitAuxiliary);
    ASSERT_TRUE(basis.has_value() && aux.has_value());

    auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    auto kinetic = qcx::integrals::BuildKineticMatrix(*molecule, *basis);
    auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(*molecule, *basis);
    ASSERT_TRUE(overlap.has_value() && kinetic.has_value() && nuclear.has_value());
    const std::size_t n = overlap->Shape()[0];
    ASSERT_EQ(n, 2U);

    qcx::integrals::EriDenseOptions eriOptions;
    eriOptions.accuracy = kAccuracy;
    eriOptions.screen = false;
    auto eri = qcx::integrals::BuildEriTensorGeneral(*molecule, *basis, eriOptions);
    ASSERT_TRUE(eri.has_value()) << eri.error().message;

    std::vector<std::pair<int, int>> pairs;

    for (int i = 0; i < static_cast<int>(n); ++i)
    {
        for (int j = i; j < static_cast<int>(n); ++j)
        {
            pairs.emplace_back(i, j);
        }
    }

    const std::size_t nAux = pairs.size();
    const auto pairIndex = [&pairs](int a, int b) {
        if (a > b)
        {
            std::swap(a, b);
        }

        for (std::size_t p = 0; p < pairs.size(); ++p)
        {
            if (pairs[p].first == a && pairs[p].second == b)
            {
                return p;
            }
        }

        return pairs.size();
    };

    Eigen::MatrixXd gram(static_cast<Eigen::Index>(nAux), static_cast<Eigen::Index>(nAux));

    for (std::size_t p = 0; p < nAux; ++p)
    {
        for (std::size_t q = 0; q < nAux; ++q)
        {
            gram(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q)) =
                (*eri)(pairs[p].first, pairs[p].second, pairs[q].first, pairs[q].second);
        }
    }

    Eigen::MatrixXd riMatrix(static_cast<Eigen::Index>(n * n), static_cast<Eigen::Index>(nAux));

    for (std::size_t u = 0; u < n; ++u)
    {
        for (std::size_t v = 0; v < n; ++v)
        {
            riMatrix.row(static_cast<Eigen::Index>(u * n + v)) = gram.row(
                static_cast<Eigen::Index>(pairIndex(static_cast<int>(u), static_cast<int>(v))));
        }
    }

    const Eigen::MatrixXd core = ToMatrix(*kinetic) + ToMatrix(*nuclear);
    auto coreTensor = ToTensor(core);
    ASSERT_TRUE(coreTensor.has_value());
    qcx::integrals::RiEngineOptions engineOptions;
    engineOptions.accuracy = kAccuracy;
    engineOptions.metricFloorEpsilon = 0.0;
    auto builder = qcx::integrals::internal::CreateExactProductSpaceBuilderForTesting(
        *molecule, *basis, *coreTensor, riMatrix, gram, engineOptions);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;

    double fitResidual = 0.0;

    for (std::size_t u = 0; u < n; ++u)
    {
        for (std::size_t v = u; v < n; ++v)
        {
            Eigen::MatrixXd density =
                Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
            density(static_cast<Eigen::Index>(u), static_cast<Eigen::Index>(v)) = 1.0;
            density(static_cast<Eigen::Index>(v), static_cast<Eigen::Index>(u)) = 1.0;

            if (u == v)
            {
                density(static_cast<Eigen::Index>(u), static_cast<Eigen::Index>(u)) = 1.0;
            }

            Eigen::MatrixXd directCoulomb =
                Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

            for (std::size_t mu = 0; mu < n; ++mu)
            {
                for (std::size_t nu = 0; nu < n; ++nu)
                {
                    double value = 0.0;

                    for (std::size_t lambda = 0; lambda < n; ++lambda)
                    {
                        for (std::size_t sigma = 0; sigma < n; ++sigma)
                        {
                            value += density(static_cast<Eigen::Index>(lambda),
                                             static_cast<Eigen::Index>(sigma)) *
                                     (*eri)(mu, nu, lambda, sigma);
                        }
                    }

                    directCoulomb(static_cast<Eigen::Index>(mu), static_cast<Eigen::Index>(nu)) =
                        value;
                }
            }

            auto rho = ToTensor(0.5 * density);
            ASSERT_TRUE(rho.has_value());
            auto riCoulomb = builder->BuildCoulombOnly(*rho);
            ASSERT_TRUE(riCoulomb.has_value()) << riCoulomb.error().message;
            fitResidual =
                std::max(fitResidual, (ToMatrix(*riCoulomb) - directCoulomb).cwiseAbs().maxCoeff());
        }
    }

    ::testing::Test::RecordProperty("exact_fit_residual", Scientific(fitResidual));
    EXPECT_LT(fitResidual, 1e-12);

    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> metricSolver(gram);
    ASSERT_EQ(metricSolver.info(), Eigen::Success);
    qcx::integrals::RiMetricGate productGate;
    productGate.largestEigenvalue = metricSolver.eigenvalues().maxCoeff();
    productGate.smallestRetainedEigenvalue = metricSolver.eigenvalues().minCoeff();
    productGate.floorThreshold = 0.0;
    productGate.truncatedEigenvalues = 0;
    productGate.distanceToFloor = productGate.smallestRetainedEigenvalue;
    ASSERT_GT(productGate.smallestRetainedEigenvalue, 0.0);

    qcx::scf::RhfOptions rhfOptions;
    rhfOptions.maxIterations = 300;
    rhfOptions.energyTolerance = 1e-10;
    rhfOptions.densityTolerance = 1e-8;
    auto scf = qcx::scf::RunRhfScf(*molecule, ToMatrix(*overlap), core, *eri, rhfOptions);
    ASSERT_TRUE(scf.has_value()) << scf.error().message;
    ASSERT_TRUE(scf->converged);
    auto reference = qcx::scf::ExtractGradientReference(*scf, 1);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    reference->fockProvenance.family = "ri_j_link";
    reference->fockProvenance.auxiliaryBasisDigest = qcx::basisset::BasisSetDigest(*aux);
    reference->fockProvenance.metricFloorEpsilon = 0.0;
    reference->fockProvenance.accuracyPreset = qcx::integrals::AccuracyPresetName(kAccuracy);
    reference->fockProvenance.oneBodyTermDigest = 0;

    TotalHessianOptions directOptions;
    directOptions.eri.accuracy = kAccuracy;
    directOptions.eri.screen = false;
    directOptions.useDensityScreening = false;
    directOptions.symmetryAdapted = false;
    auto direct = ComputeTotalHessian(*molecule, *basis, *reference, directOptions);
    ASSERT_TRUE(direct.has_value()) << direct.error().message;

    TotalHessianOptions fittedOptions = directOptions;
    fittedOptions.route = TwoElectronGradientRoute::kRiJLink;
    fittedOptions.ri = TotalGradientRiOptions{&*aux, 0.0};

    // The exact product-space provider: the response builder carries the
    // Gram factorization (B = G rows, M = G) constructed above; the two
    // fixed-density derivative walks are the direct ERI derivative blocks of
    // that same Gram, which is the exact-fit limit of the RI derivative tier.
    const auto makeProvider = [&builder](qcx::integrals::RiMetricGate metricGate,
                                         qcx::integrals::RiScreeningGate screeningGate) {
        qcx::properties::internal::HessianRiProviderForTesting provider;
        provider.builder = &*builder;
        provider.coulombDerivative =
            [metricGate, screeningGate](const Molecule& target,
                                        const qcx::basisset::BasisSet& orbitalBasis,
                                        const CpuTensor2& densityTensor,
                                        const qcx::integrals::RiCoulombDerivativeOptions& options)
            -> qcx::Result<qcx::integrals::RiCoulombDerivative> {
            const Eigen::MatrixXd density = ToMatrix(densityTensor);
            qcx::integrals::TwoElectronDensityPair pair{&density, nullptr, 1.0, 0.5};
            std::vector<double> screenWeights(static_cast<std::size_t>(density.rows()), 0.0);
            qcx::integrals::TwoElectronHessianOptions directHessianOptions;
            directHessianOptions.accuracy = options.accuracy;
            directHessianOptions.useDensityScreening = options.useDensityScreening;
            auto assembled = qcx::integrals::ComputeTwoElectronPairHessian(
                target,
                orbitalBasis,
                std::span<const qcx::integrals::TwoElectronDensityPair>(&pair, 1),
                std::span<const double>(screenWeights),
                1,
                directHessianOptions);

            if (!assembled.has_value())
            {
                return std::unexpected(assembled.error());
            }

            const std::size_t coordinates = 3 * target.AtomCount();
            qcx::integrals::RiCoulombDerivative result;
            result.values.resize(static_cast<Eigen::Index>(coordinates * coordinates));

            for (std::size_t row = 0; row < coordinates; ++row)
            {
                for (std::size_t column = 0; column < coordinates; ++column)
                {
                    result.values(static_cast<Eigen::Index>(row * coordinates + column)) =
                        assembled->coulombHessian(static_cast<Eigen::Index>(row),
                                                  static_cast<Eigen::Index>(column));
                }
            }

            result.energy = assembled->coulombEnergy;
            result.metricGate = metricGate;
            result.screeningGate = screeningGate;
            return result;
        };
        provider.fockDerivative = [metricGate, screeningGate](
                                      const Molecule& target,
                                      const qcx::basisset::BasisSet& orbitalBasis,
                                      const CpuTensor2& densityTensor,
                                      std::span<const double> moCoefficients,
                                      std::size_t numOccupied,
                                      std::size_t numVirtual,
                                      const qcx::integrals::RiCoulombFockDerivativeOptions& options)
            -> qcx::Result<qcx::integrals::RiCoulombFockDerivative> {
            qcx::integrals::TwoElectronFockDerivativeOptions directOptions;
            directOptions.accuracy = options.accuracy;
            directOptions.useDensityScreening = options.useDensityScreening;
            auto assembled = qcx::integrals::ComputeTwoElectronFockDerivative(target,
                                                                              orbitalBasis,
                                                                              densityTensor,
                                                                              moCoefficients,
                                                                              numOccupied,
                                                                              numVirtual,
                                                                              directOptions);

            if (!assembled.has_value())
            {
                return std::unexpected(assembled.error());
            }

            qcx::integrals::RiCoulombFockDerivative result;
            result.occupiedVirtual = assembled->coulombOccupiedVirtual;
            result.occupiedOccupied = assembled->coulombOccupiedOccupied;
            result.energy = assembled->coulombEnergy;
            result.metricGate = metricGate;
            result.screeningGate = screeningGate;
            return result;
        };
        return provider;
    };

    auto provider = makeProvider(productGate, qcx::integrals::RiScreeningGate{});
    auto fitted = qcx::properties::internal::ComputeTotalHessianWithRiProviderForTesting(
        *molecule, *basis, *reference, fittedOptions, provider);
    ASSERT_TRUE(fitted.has_value()) << fitted.error().message;
    const double delta = (fitted->hessian - direct->hessian).cwiseAbs().maxCoeff();
    ::testing::Test::RecordProperty("h3_exact_product_space_full_hessian", Scientific(delta));
    EXPECT_LT(delta, 1e-9);
    EXPECT_EQ(fitted->metricGate.truncatedEigenvalues, 0U);

    qcx::integrals::RiMetricGate truncatedGate = productGate;
    truncatedGate.truncatedEigenvalues = 1;
    auto truncatedProvider = makeProvider(truncatedGate, qcx::integrals::RiScreeningGate{});
    auto truncated = qcx::properties::internal::ComputeTotalHessianWithRiProviderForTesting(
        *molecule, *basis, *reference, fittedOptions, truncatedProvider);
    ASSERT_FALSE(truncated.has_value());
    EXPECT_EQ(truncated.error().id, qcx::properties::refusal::kHessianRiMetricFloorActive.id);

    qcx::integrals::RiScreeningGate boundaryGate;
    boundaryGate.active = true;
    boundaryGate.threshold = 1.0;
    boundaryGate.minimumRelativeMargin = 0.0;
    boundaryGate.boundary = true;
    auto boundaryProvider = makeProvider(productGate, boundaryGate);
    auto boundary = qcx::properties::internal::ComputeTotalHessianWithRiProviderForTesting(
        *molecule, *basis, *reference, fittedOptions, boundaryProvider);
    ASSERT_FALSE(boundary.has_value());
    EXPECT_EQ(boundary.error().id, qcx::properties::refusal::kHessianRiScreenBoundary.id);
}

TEST(RiJTotalHessian, ReferenceProvenanceAndOneBodyContractsRefuse) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    const auto aux = AuxBasis();
    ASSERT_TRUE(basis.has_value() && aux.has_value());
    auto molecule = MakeMolecule(kReferenceCoordinates);
    ASSERT_TRUE(molecule.has_value());
    auto reference = MakeFittedReference(*molecule, *basis, *aux);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const TotalHessianOptions options = FittedHessianOptions(*aux);

    const auto expectId = [&](const ScfGradientReference& candidate,
                              const qcx::RefusalInfo& expected) {
        auto result = ComputeTotalHessian(*molecule, *basis, candidate, options);
        ASSERT_FALSE(result.has_value());
        EXPECT_EQ(result.error().id, expected.id) << result.error().message;
    };

    ScfGradientReference missing = *reference;
    missing.fockProvenance.family.clear();
    expectId(missing, qcx::properties::refusal::kHessianRiReferenceProvenanceMissing);

    ScfGradientReference wrongAux = *reference;
    wrongAux.fockProvenance.auxiliaryBasisDigest ^= 1U;
    expectId(wrongAux, qcx::properties::refusal::kHessianRiReferenceProvenanceMissing);

    ScfGradientReference wrongFloor = *reference;
    wrongFloor.fockProvenance.metricFloorEpsilon = 1e-8;
    expectId(wrongFloor, qcx::properties::refusal::kHessianRiReferenceProvenanceMissing);

    ScfGradientReference wrongAccuracy = *reference;
    wrongAccuracy.fockProvenance.accuracyPreset = "normal";
    expectId(wrongAccuracy, qcx::properties::refusal::kHessianRiReferenceProvenanceMissing);

    ScfGradientReference oneBody = *reference;
    oneBody.oneBodyTermDigest = 42;
    oneBody.fockProvenance.oneBodyTermDigest = 42;
    expectId(oneBody, qcx::properties::refusal::kHessianRiOneBodyMismatch);

    ScfGradientReference mismatch = *reference;
    mismatch.fockProvenance.oneBodyTermDigest = 42;
    expectId(mismatch, qcx::properties::refusal::kHessianRiOneBodyMismatch);
}
