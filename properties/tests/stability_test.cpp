// Stability analysis's acceptance: stretched H2/STO-3G RHF has a negative
// triplet (A + B) eigenvalue and following that instability gives a lower
// UHF energy; the stable geometry has a positive lowest eigenvalue; the
// Davidson root agrees with a dense diagonalization of the same operator; the
// named refusals fire.

#include "h2o_sto3g.hpp"
#include "internal/spin_reference.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/grid/xc_kernel_many.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/properties/stability.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/eigen_solver.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/response/refusals.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"
#include "qcx/scf/uhf.hpp"
#include "spin_test_fixture.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace {

using qcx::basisset::BasisSet;
using qcx::molecule::Molecule;
using qcx::properties::AnalyzeStability;
using qcx::properties::StabilityOptions;
using qcx::properties::StabilityResult;
using qcx::response::DirectPairedResponse;
using qcx::response::ResponseReference;
using qcx::response::ResponseSymmetry;
using qcx::response::RotationSpace;
using qcx::response::SpinCoupling;
using qcx::scf::ScfGradientReference;
using qcx::scf::SpinGradientReference;
using qcx::scf::SpinReferenceKind;

std::string Scientific(double value) {
    char buffer[40];
    std::snprintf(buffer, sizeof(buffer), "%.15g", value);
    return buffer;
}

qcx::Result<Molecule> MakeCation() {
    return qcx::testing::BuildMolecule(
        std::vector<std::pair<std::string, int>>{{"H", 1}, {"H", 1}, {"O", 8}},
        {-1.47, 1.05, -0.13, 1.430428808474167, 1.107157044080814, 0.01, 0.0, 0.0, 0.0729},
        1,
        2);
}

qcx::Result<Molecule> MakeH2(double bondBohr) {
    return qcx::testing::BuildMolecule(std::vector<std::pair<std::string, int>>{{"H", 1}, {"H", 1}},
                                       {0.0, 0.0, 0.0, bondBohr, 0.0, 0.0},
                                       0,
                                       1);
}

StabilityOptions MakeStabilityOptions() {
    StabilityOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.stationarityTolerance = 1e-6;
    options.eigenvalueTolerance = 1e-10;
    options.maxIterations = 100;
    options.initialGuessCount = 8;
    return options;
}

TEST(StabilityTest, StretchedH2RfIsTripletUnstableAndUhfLowersTheEnergy) {
    const auto basis = qcx::testing::LoadSto3gBasis({"H"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    constexpr double kStretched = 4.724523; // 2.5 Angstrom in Bohr.
    const auto stretched = MakeH2(kStretched);
    ASSERT_TRUE(stretched.has_value()) << stretched.error().message;
    const auto stableGeometry = MakeH2(1.4);
    ASSERT_TRUE(stableGeometry.has_value()) << stableGeometry.error().message;
    const auto stableReference = qcx::testing::MakeRhfReference(*stableGeometry, *basis);
    ASSERT_TRUE(stableReference.has_value()) << stableReference.error().message;
    const auto stretchedReference = qcx::testing::MakeRhfReference(*stretched, *basis);
    ASSERT_TRUE(stretchedReference.has_value()) << stretchedReference.error().message;
    const StabilityOptions options = MakeStabilityOptions();

    const auto stable = AnalyzeStability(*stableGeometry,
                                         *basis,
                                         *stableReference,
                                         SpinCoupling::kTriplet,
                                         ResponseSymmetry::kPlus,
                                         options);
    ASSERT_TRUE(stable.has_value()) << stable.error().message;
    RecordProperty("h2_stable_triplet_eigenvalue", Scientific(stable->lowestEigenvalue));
    EXPECT_TRUE(stable->Stable());
    EXPECT_GT(stable->lowestEigenvalue, 0.0);
    // Deterministic Release run on the target main revision: the
    // H2/STO-3G triplet-plus eigenvalue at 1.4 bohr.
    EXPECT_NEAR(stable->lowestEigenvalue, 0.403648833167043, 1e-9);

    const auto unstable = AnalyzeStability(*stretched,
                                           *basis,
                                           *stretchedReference,
                                           SpinCoupling::kTriplet,
                                           ResponseSymmetry::kPlus,
                                           options);
    ASSERT_TRUE(unstable.has_value()) << unstable.error().message;
    RecordProperty("h2_stretched_triplet_eigenvalue", Scientific(unstable->lowestEigenvalue));
    EXPECT_FALSE(unstable->Stable());
    EXPECT_LT(unstable->lowestEigenvalue, -1e-4);
    EXPECT_LT(unstable->residual, 1e-8);
    // Deterministic Release run on the target main revision: the
    // stretched H2/STO-3G triplet-plus eigenvalue at 4.724523 bohr.
    EXPECT_NEAR(unstable->lowestEigenvalue, -0.510923979082131, 1e-9);

    // Follow the triplet eigenvector's direction to a broken-symmetry UHF
    // starting density and converge UHF; the energy must fall below the RHF
    // reference.
    ASSERT_EQ(unstable->lowestEigenvector.size(), 1);
    const double direction = unstable->lowestEigenvector[0] >= 0.0 ? 1.0 : -1.0;
    const auto& coefficients = stretchedReference->coefficients;
    const Eigen::VectorXd occupiedCoefficients = coefficients.col(0);
    const Eigen::VectorXd virtualCoefficients = coefficients.col(1);
    constexpr double kAngle = 0.25;
    const Eigen::VectorXd alphaOrbital = std::cos(kAngle) * occupiedCoefficients +
                                         direction * std::sin(kAngle) * virtualCoefficients;
    const Eigen::VectorXd betaOrbital = std::cos(kAngle) * occupiedCoefficients -
                                        direction * std::sin(kAngle) * virtualCoefficients;
    const Eigen::MatrixXd alphaDensity = alphaOrbital * alphaOrbital.transpose();
    const Eigen::MatrixXd betaDensity = betaOrbital * betaOrbital.transpose();
    auto operands = qcx::testing::MakeDenseOperands(*stretched, *basis);
    ASSERT_TRUE(operands.has_value()) << operands.error().message;
    // The broken-symmetry follow checks a 1e-4 energy drop against the RHF
    // reference, so the follow converges at the tight gate the open-shell
    // finite-difference fixtures use.
    qcx::scf::UhfOptions uhfOptions;
    uhfOptions.maxIterations = 400;
    uhfOptions.useDiis = true;
    uhfOptions.energyTolerance = 1e-12;
    uhfOptions.densityTolerance = 1e-10;
    uhfOptions.initialDensityAlpha = alphaDensity;
    uhfOptions.initialDensityBeta = betaDensity;
    const auto uhf = qcx::scf::RunUhfScf(
        *stretched, operands->overlap, operands->core, *operands->eri, uhfOptions);
    ASSERT_TRUE(uhf.has_value()) << uhf.error().message;
    ASSERT_TRUE(uhf->converged);
    RecordProperty("h2_rhf_energy", Scientific(stretchedReference->totalEnergy));
    RecordProperty("h2_uhf_energy", Scientific(uhf->totalEnergy));
    EXPECT_LT(uhf->totalEnergy, stretchedReference->totalEnergy - 1e-4);
    // The same deterministic run pins the broken-symmetry UHF energy and the
    // RHF reference it lowers.
    EXPECT_NEAR(stretchedReference->totalEnergy, -0.702930115182255, 1e-8);
    EXPECT_NEAR(uhf->totalEnergy, -0.933866936696501, 1e-8);
}

TEST(StabilityTest, TheDavidsonLowestRootMatchesDenseDiagonalizationOnWater) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto rhf = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    const StabilityOptions options = MakeStabilityOptions();
    const auto analyzed = AnalyzeStability(
        *molecule, *basis, *rhf, SpinCoupling::kTriplet, ResponseSymmetry::kPlus, options);
    ASSERT_TRUE(analyzed.has_value()) << analyzed.error().message;

    qcx::properties::TotalGradientOptions referenceOptions;
    referenceOptions.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    referenceOptions.eri.screen = false;
    referenceOptions.stationarityTolerance = 1e-6;
    auto responseReference =
        qcx::properties::BuildResponseReference(*molecule, *basis, *rhf, referenceOptions);
    ASSERT_TRUE(responseReference.has_value()) << responseReference.error().message;
    qcx::response::RotationSpace space;
    space.occupiedAlpha = rhf->numOccupied;
    space.virtualAlpha = rhf->numVirtual;
    space.coupling = SpinCoupling::kTriplet;
    qcx::response::DirectPairedResponseOptions operatorOptions;
    operatorOptions.accuracy = qcx::integrals::AccuracyPreset::kTight;
    operatorOptions.useDensityScreening = false;
    operatorOptions.usePerElementScreening = false;
    auto paired = DirectPairedResponse::Create(
        *molecule, *basis, *responseReference, space, nullptr, operatorOptions);
    ASSERT_TRUE(paired.has_value()) << paired.error().message;
    const std::size_t dimension = paired->Space().Dimension();
    ASSERT_GT(dimension, 1u);
    Eigen::MatrixXd dense = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(dimension),
                                                  static_cast<Eigen::Index>(dimension));

    for (std::size_t column = 0; column < dimension; ++column)
    {
        std::vector<std::vector<double>> trials(1, std::vector<double>(dimension, 0.0));
        trials[0][column] = 1.0;
        std::vector<std::vector<double>> sigma(1);
        auto applied = paired->ApplyMany(ResponseSymmetry::kPlus, trials, sigma);
        ASSERT_TRUE(applied.has_value()) << applied.error().message;

        for (std::size_t row = 0; row < dimension; ++row)
        {
            dense(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                sigma[0][row];
        }
    }

    const double symmetryError = (dense - dense.transpose()).cwiseAbs().maxCoeff();
    Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(dense);
    ASSERT_EQ(solver.info(), Eigen::Success);
    RecordProperty("dense_lowest", std::to_string(solver.eigenvalues()(0)));
    RecordProperty("davidson_lowest", std::to_string(analyzed->lowestEigenvalue));
    EXPECT_LE(symmetryError, 1e-10);
    EXPECT_NEAR(analyzed->lowestEigenvalue, solver.eigenvalues()(0), 1e-8);
    EXPECT_EQ(analyzed->lowestEigenvector.size(), static_cast<Eigen::Index>(dimension));

    qcx::response::DavidsonOptions davidsonOptions;
    const auto tooMany = qcx::response::SolveLowestEigenpairs(
        *paired, ResponseSymmetry::kPlus, dimension + 1, davidsonOptions);
    ASSERT_FALSE(tooMany.has_value());
    EXPECT_EQ(tooMany.error().code, qcx::ErrorCode::kInvalidArgument);
}

void CheckUnrestrictedChannelAgainstDenseOperator(
    const std::string& label,
    const Molecule& molecule,
    const BasisSet& basis,
    const SpinGradientReference& reference,
    const std::optional<qcx::properties::TotalGradientXcOptions>& xc) {
    StabilityOptions options = MakeStabilityOptions();
    options.xc = xc;

    for (const ResponseSymmetry symmetry : {ResponseSymmetry::kPlus, ResponseSymmetry::kMinus})
    {
        const std::string channel =
            label + (symmetry == ResponseSymmetry::kPlus ? "_plus" : "_minus");
        const auto analyzed = AnalyzeStability(
            molecule, basis, reference, SpinCoupling::kUnrestricted, symmetry, options);
        ASSERT_TRUE(analyzed.has_value()) << channel << ": " << analyzed.error().message;

        qcx::properties::internal::SpinReferenceBuildOptions buildOptions;
        buildOptions.eri = options.eri;
        buildOptions.xc = options.xc;
        buildOptions.stationarityTolerance = options.stationarityTolerance;
        buildOptions.entry = "stability analysis";
        buildOptions.restrictedRefusal = &qcx::properties::refusal::kStabilityRestrictedOpenShell;
        auto data = qcx::properties::internal::BuildSpinReferenceData(
            molecule, basis, reference, buildOptions);
        ASSERT_TRUE(data.has_value()) << channel << ": " << data.error().message;

        std::optional<qcx::grid::XcKernelMany> kernel;

        if (symmetry == ResponseSymmetry::kPlus)
        {
            auto built = qcx::properties::internal::BuildSpinKernel(reference, *data, options.xc);
            ASSERT_TRUE(built.has_value()) << channel << ": " << built.error().message;
            kernel = std::move(*built);
        }

        const std::size_t numBasis = reference.numBasisFunctions;
        ResponseReference responseReference = data->response;
        RotationSpace space;
        space.occupiedAlpha = reference.numAlpha;
        space.virtualAlpha = numBasis - reference.numAlpha;
        space.occupiedBeta = reference.numBeta;
        space.virtualBeta = numBasis - reference.numBeta;
        space.coupling = SpinCoupling::kUnrestricted;
        qcx::response::DirectPairedResponseOptions operatorOptions;
        operatorOptions.accuracy = options.eri.accuracy;
        operatorOptions.useDensityScreening = options.eri.screen;
        operatorOptions.usePerElementScreening = options.eri.screen;
        auto paired = DirectPairedResponse::Create(molecule,
                                                   basis,
                                                   responseReference,
                                                   space,
                                                   kernel.has_value() ? &*kernel : nullptr,
                                                   operatorOptions);
        ASSERT_TRUE(paired.has_value()) << channel << ": " << paired.error().message;
        const std::size_t dimension = paired->Space().Dimension();
        ASSERT_GT(dimension, 0u);
        Eigen::MatrixXd dense = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(dimension),
                                                      static_cast<Eigen::Index>(dimension));

        for (std::size_t column = 0; column < dimension; ++column)
        {
            std::vector<std::vector<double>> trials(1, std::vector<double>(dimension, 0.0));
            trials[0][column] = 1.0;
            std::vector<std::vector<double>> sigma(1);
            auto applied = paired->ApplyMany(symmetry, trials, sigma);
            ASSERT_TRUE(applied.has_value()) << channel << ": " << applied.error().message;

            for (std::size_t row = 0; row < dimension; ++row)
            {
                dense(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                    sigma[0][row];
            }
        }

        const double symmetryError = (dense - dense.transpose()).cwiseAbs().maxCoeff();
        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(dense);
        ASSERT_EQ(solver.info(), Eigen::Success) << channel;
        const double denseLowest = solver.eigenvalues()(0);
        ::testing::Test::RecordProperty(channel + "_dense_lowest", std::to_string(denseLowest));
        ::testing::Test::RecordProperty(channel + "_davidson_lowest",
                                        std::to_string(analyzed->lowestEigenvalue));
        ::testing::Test::RecordProperty(channel + "_operator_symmetry",
                                        std::to_string(symmetryError));
        ::testing::Test::RecordProperty(channel + "_residual", std::to_string(analyzed->residual));
        EXPECT_LE(symmetryError, 1e-8);
        EXPECT_NEAR(analyzed->lowestEigenvalue, denseLowest, 1e-8);
        EXPECT_LE(analyzed->residual, 1e-8);
        EXPECT_EQ(analyzed->lowestEigenvector.size(), static_cast<Eigen::Index>(dimension));

        if (xc.has_value() && symmetry == ResponseSymmetry::kPlus)
        {
            // Negative control for the kernel wiring: the same dense operator
            // without the exchange-correlation kernel must move the lowest
            // root by more than the dense-oracle tolerance.
            auto bare = DirectPairedResponse::Create(
                molecule, basis, responseReference, space, nullptr, operatorOptions);
            ASSERT_TRUE(bare.has_value()) << channel << ": " << bare.error().message;
            Eigen::MatrixXd bareDense = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(dimension),
                                                              static_cast<Eigen::Index>(dimension));

            for (std::size_t column = 0; column < dimension; ++column)
            {
                std::vector<std::vector<double>> trials(1, std::vector<double>(dimension, 0.0));
                trials[0][column] = 1.0;
                std::vector<std::vector<double>> sigma(1);
                ASSERT_TRUE(bare->ApplyMany(symmetry, trials, sigma).has_value());

                for (std::size_t row = 0; row < dimension; ++row)
                {
                    bareDense(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                        sigma[0][row];
                }
            }

            Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> bareSolver(bareDense);
            ASSERT_EQ(bareSolver.info(), Eigen::Success) << channel;
            const double shift = std::abs(denseLowest - bareSolver.eigenvalues()(0));
            ::testing::Test::RecordProperty(channel + "_kernel_shift", std::to_string(shift));
            EXPECT_GT(shift, 1e-4);
        }
    }
}

TEST(StabilityTest, TheUhfUnrestrictedChannelsMatchTheDenseOperatorOnCation) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto reference = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    CheckUnrestrictedChannelAgainstDenseOperator(
        "uhf_cation", *molecule, *basis, *reference, std::nullopt);
}

TEST(StabilityTest, TheUksPbeUnrestrictedChannelsMatchTheDenseOperatorOnCation) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const qcx::grid::XcGridSettings grid = qcx::testing::TestGridSettings();
    const auto reference =
        qcx::testing::MakeSpinReference(*molecule, *basis, std::string("pbe"), std::nullopt, grid);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const qcx::properties::TotalGradientXcOptions xc{"pbe", grid, 0.0, {}};
    CheckUnrestrictedChannelAgainstDenseOperator(
        "uks_pbe_cation", *molecule, *basis, *reference, xc);
}

TEST(StabilityTest, TheUnservedChannelAndRestrictedOpenShellAreRefusedByName) {
    const auto basis = qcx::testing::LoadSto3gBasis({"H"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeH2(1.4);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto rhf = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    const StabilityOptions options = MakeStabilityOptions();

    const auto tamm = AnalyzeStability(
        *molecule, *basis, *rhf, SpinCoupling::kSinglet, ResponseSymmetry::kTamm, options);
    ASSERT_FALSE(tamm.has_value());
    EXPECT_EQ(tamm.error().id, qcx::response::refusal::kCombinationUnserved.id);

    auto spin = qcx::scf::ToSpinGradientReference(*rhf);
    spin.kind = SpinReferenceKind::kRestrictedOpenShell;
    const auto rohf = AnalyzeStability(
        *molecule, *basis, spin, SpinCoupling::kTriplet, ResponseSymmetry::kPlus, options);
    ASSERT_FALSE(rohf.has_value());
    EXPECT_EQ(rohf.error().id, qcx::properties::refusal::kStabilityRestrictedOpenShell.id);

    const auto uhfReference = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(uhfReference.has_value()) << uhfReference.error().message;
    const auto misCoupled = AnalyzeStability(
        *molecule, *basis, *uhfReference, SpinCoupling::kTriplet, ResponseSymmetry::kPlus, options);
    ASSERT_FALSE(misCoupled.has_value());
    EXPECT_EQ(misCoupled.error().id, qcx::response::refusal::kCombinationUnserved.id);

    auto allAlpha = qcx::scf::ToSpinGradientReference(*rhf);
    allAlpha.kind = SpinReferenceKind::kUnrestricted;
    allAlpha.numBeta = 0;
    const auto emptyBeta = AnalyzeStability(
        *molecule, *basis, allAlpha, SpinCoupling::kUnrestricted, ResponseSymmetry::kPlus, options);
    ASSERT_FALSE(emptyBeta.has_value());
    EXPECT_EQ(emptyBeta.error().id, qcx::properties::refusal::kEmptyBetaBlock.id);
}

TEST(StabilityTest, ANonStationarySpinReferenceIsRefusedByName) {
    const auto basis = qcx::testing::LoadSto3gBasis({"H"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeH2(1.4);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto rhf = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    auto reference = qcx::scf::ToSpinGradientReference(*rhf);
    const double angle = 0.3;
    const Eigen::VectorXd occupied = reference.coefficientsAlpha.col(0);
    const Eigen::VectorXd virtualOrbital = reference.coefficientsAlpha.col(1);
    const Eigen::VectorXd rotatedOccupied =
        std::cos(angle) * occupied + std::sin(angle) * virtualOrbital;
    const Eigen::VectorXd rotatedVirtual =
        -std::sin(angle) * occupied + std::cos(angle) * virtualOrbital;
    reference.coefficientsAlpha.col(0) = rotatedOccupied;
    reference.coefficientsAlpha.col(1) = rotatedVirtual;
    reference.coefficientsBeta = reference.coefficientsAlpha;
    const auto refused = AnalyzeStability(*molecule,
                                          *basis,
                                          reference,
                                          SpinCoupling::kTriplet,
                                          ResponseSymmetry::kPlus,
                                          MakeStabilityOptions());
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kResponseReferenceNotStationary.id);
}

} // namespace
