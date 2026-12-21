// Stability analysis's acceptance: stretched H2/STO-3G RHF has a negative
// triplet (A + B) eigenvalue and following that instability gives a lower
// UHF energy; the stable geometry has a positive lowest eigenvalue; the
// Davidson root agrees with a dense diagonalization of the same operator; the
// named refusals fire.

#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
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
    RecordProperty("h2_stable_triplet_eigenvalue", std::to_string(stable->lowestEigenvalue));
    EXPECT_TRUE(stable->Stable());
    EXPECT_GT(stable->lowestEigenvalue, 0.0);

    const auto unstable = AnalyzeStability(*stretched,
                                           *basis,
                                           *stretchedReference,
                                           SpinCoupling::kTriplet,
                                           ResponseSymmetry::kPlus,
                                           options);
    ASSERT_TRUE(unstable.has_value()) << unstable.error().message;
    RecordProperty("h2_stretched_triplet_eigenvalue", std::to_string(unstable->lowestEigenvalue));
    EXPECT_FALSE(unstable->Stable());
    EXPECT_LT(unstable->lowestEigenvalue, -1e-4);
    EXPECT_LT(unstable->residual, 1e-8);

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
    RecordProperty("h2_rhf_energy", std::to_string(stretchedReference->totalEnergy));
    RecordProperty("h2_uhf_energy", std::to_string(uhf->totalEnergy));
    EXPECT_LT(uhf->totalEnergy, stretchedReference->totalEnergy - 1e-4);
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

} // namespace
