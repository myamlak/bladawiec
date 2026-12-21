// The unrestricted analytic nuclear Hessian's acceptance: on a closed-shell
// view of spin it reproduces the closed-shell Hessian; on the water cation
// both UHF and PBE-UKS agree with the central difference of the analytic spin
// gradient; the named refusals fire.

#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/properties/hessian.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"
#include "spin_test_fixture.hpp"

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace {

using qcx::basisset::BasisSet;
using qcx::molecule::Molecule;
using qcx::properties::ComputeTotalGradient;
using qcx::properties::ComputeTotalHessian;
using qcx::properties::TotalGradientOptions;
using qcx::properties::TotalGradientXcOptions;
using qcx::properties::TotalHessian;
using qcx::properties::TotalHessianOptions;
using qcx::scf::ScfGradientReference;
using qcx::scf::SpinGradientReference;
using qcx::scf::SpinReferenceKind;

qcx::Result<Molecule> MakeDistortedWater() {
    const std::array<double, 9> coordinates = {
        -1.47, 1.05, -0.13, 1.430428808474167, 1.107157044080814, 0.01, 0.0, 0.0, 0.0729};
    return qcx::testing::BuildMolecule(
        std::vector<std::pair<std::string, int>>{{"H", 1}, {"H", 1}, {"O", 8}},
        std::vector<double>(coordinates.begin(), coordinates.end()),
        0,
        1);
}

qcx::Result<Molecule> MakeCation() {
    return qcx::testing::BuildMolecule(
        std::vector<std::pair<std::string, int>>{{"H", 1}, {"H", 1}, {"O", 8}},
        {-1.47, 1.05, -0.13, 1.430428808474167, 1.107157044080814, 0.01, 0.0, 0.0, 0.0729},
        1,
        2);
}

TotalGradientOptions MakeGradientOptions(
    const std::optional<TotalGradientXcOptions>& xc = std::nullopt) {
    TotalGradientOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.useDensityScreening = false;
    options.xc = xc;
    options.stationarityTolerance = 1e-6;
    return options;
}

TotalHessianOptions MakeHessianOptions(
    const std::optional<TotalGradientXcOptions>& xc = std::nullopt) {
    TotalHessianOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.useDensityScreening = false;
    options.xc = xc;
    options.responseTolerance = 1e-9;
    options.responseMaxIterations = 200;
    options.symmetryAdapted = false;
    return options;
}

TEST(SpinHessianTest, TheClosedShellViewOfSpinMatchesTheClosedShellHessian) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeDistortedWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto rhf = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;

    const TotalHessianOptions options = MakeHessianOptions();
    const auto closed = ComputeTotalHessian(*molecule, *basis, *rhf, options);
    ASSERT_TRUE(closed.has_value()) << closed.error().message;
    const SpinGradientReference spinReference = qcx::scf::ToSpinGradientReference(*rhf);
    const auto spin = ComputeTotalHessian(*molecule, *basis, spinReference, options);
    ASSERT_TRUE(spin.has_value()) << spin.error().message;

    const double difference = (closed->hessian - spin->hessian).cwiseAbs().maxCoeff();
    RecordProperty("closed_spin_difference", std::to_string(difference));
    EXPECT_LE(difference, 1e-9);
    EXPECT_LE(spin->responseAsymmetry, 1e-6);
    EXPECT_GT(spin->rightHandSideSkeletonNorm, 0.0);
    EXPECT_GT(spin->rightHandSideOrbitalNorm, 0.0);
    EXPECT_GT(spin->rightHandSideDensityNorm, 0.0);
}

TEST(SpinHessianTest, TheClosedShellPbeViewOfSpinMatchesTheClosedShellHessian) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeDistortedWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const qcx::grid::XcGridSettings grid = qcx::testing::TestGridSettings();
    const auto rks = qcx::testing::MakeClosedShellKsReference(*molecule, *basis, "pbe", grid);
    ASSERT_TRUE(rks.has_value()) << rks.error().message;

    const TotalGradientXcOptions xc{"pbe", grid, 0.0, {}};
    const TotalHessianOptions options = MakeHessianOptions(xc);
    const auto closed = ComputeTotalHessian(*molecule, *basis, *rks, options);

    if (!closed.has_value())
    {
        RecordProperty("closed_refusal", closed.error().message);
    }

    ASSERT_TRUE(closed.has_value()) << closed.error().message;
    const SpinGradientReference spinReference = qcx::scf::ToSpinGradientReference(*rks);
    const auto spin = ComputeTotalHessian(*molecule, *basis, spinReference, options);
    ASSERT_TRUE(spin.has_value()) << spin.error().message;

    const double difference = (closed->hessian - spin->hessian).cwiseAbs().maxCoeff();
    RecordProperty("closed_spin_pbe_difference", std::to_string(difference));
    EXPECT_LE(difference, 1e-9);
}

void CheckHessianAgainstGradientDifference(const std::string& label,
                                           const Molecule& molecule,
                                           const BasisSet& basis,
                                           const SpinGradientReference& reference,
                                           const std::optional<TotalGradientXcOptions>& xc) {
    const TotalHessianOptions options = MakeHessianOptions(xc);
    const auto hessian = ComputeTotalHessian(molecule, basis, reference, options);
    ASSERT_TRUE(hessian.has_value()) << label << ": " << hessian.error().message;
    EXPECT_LT(hessian->stationarityResidual, 1e-6);

    const TotalGradientOptions gradientOptions = MakeGradientOptions(xc);
    const std::size_t coordinates = 3 * molecule.AtomCount();
    Eigen::MatrixXd numerical(static_cast<Eigen::Index>(coordinates),
                              static_cast<Eigen::Index>(coordinates));

    const auto gradientAt = [&](const std::array<double, 2>& displacement) -> Eigen::VectorXd {
        const auto moved = qcx::testing::DisplaceMolecule(
            molecule, static_cast<std::size_t>(displacement[0]), displacement[1]);

        if (!moved.has_value())
        {
            return Eigen::VectorXd::Constant(static_cast<Eigen::Index>(coordinates), 1e30);
        }

        std::optional<std::string> functional;

        if (xc.has_value())
        {
            functional = xc->functional;
        }

        const auto movedReference = qcx::testing::MakeSpinReference(
            *moved,
            basis,
            functional,
            std::nullopt,
            xc.has_value() ? xc->grid : qcx::grid::XcGridSettings{});

        if (!movedReference.has_value())
        {
            return Eigen::VectorXd::Constant(static_cast<Eigen::Index>(coordinates), 1e30);
        }

        const auto gradient = ComputeTotalGradient(*moved, basis, *movedReference, gradientOptions);

        if (!gradient.has_value())
        {
            return Eigen::VectorXd::Constant(static_cast<Eigen::Index>(coordinates), 1e30);
        }

        return gradient->gradient;
    };

    constexpr double step = 1e-3;

    for (std::size_t column = 0; column < coordinates; ++column)
    {
        const Eigen::VectorXd coarse = (gradientAt({static_cast<double>(column), step}) -
                                        gradientAt({static_cast<double>(column), -step})) /
                                       (2.0 * step);
        const Eigen::VectorXd fine = (gradientAt({static_cast<double>(column), 0.5 * step}) -
                                      gradientAt({static_cast<double>(column), -0.5 * step})) /
                                     step;
        numerical.col(static_cast<Eigen::Index>(column)) = (4.0 * fine - coarse) / 3.0;
    }

    const double deviation = (hessian->hessian - numerical).cwiseAbs().maxCoeff();
    ::testing::Test::RecordProperty(label + "_max_deviation", std::to_string(deviation));
    ::testing::Test::RecordProperty(label + "_response_asymmetry",
                                    std::to_string(hessian->responseAsymmetry));
    EXPECT_LT(deviation, 1e-6);
    EXPECT_LE(hessian->responseAsymmetry, 1e-6);
    EXPECT_GT((hessian->hessian - hessian->responseContraction - numerical).cwiseAbs().maxCoeff(),
              1e-3);
}

TEST(SpinHessianTest, TheUhfHessianIsTheFiniteDifferenceOfTheAnalyticGradientOnCation) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto reference = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    CheckHessianAgainstGradientDifference(
        "uhf_cation", *molecule, *basis, *reference, std::nullopt);
}

TEST(SpinHessianTest, TheUksPbeHessianIsTheFiniteDifferenceOfTheAnalyticGradientOnCation) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const qcx::grid::XcGridSettings grid = qcx::testing::TestGridSettings();
    const auto reference =
        qcx::testing::MakeSpinReference(*molecule, *basis, std::string("pbe"), std::nullopt, grid);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const TotalGradientXcOptions xc{"pbe", grid, 0.0, {}};
    CheckHessianAgainstGradientDifference("uks_pbe_cation", *molecule, *basis, *reference, xc);
}

TEST(SpinHessianTest, ARestrictedOpenShellReferenceIsRefusedByName) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto reference = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    reference->kind = SpinReferenceKind::kRestrictedOpenShell;
    const auto refused = ComputeTotalHessian(*molecule, *basis, *reference, MakeHessianOptions());
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kHessianRestrictedOpenShell.id);
}

TEST(SpinHessianTest, ANonStationarySpinReferenceIsRefusedByName) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto reference = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const double angle = 0.3;
    const Eigen::VectorXd occupied = reference->coefficientsBeta.col(3);
    const Eigen::VectorXd virtualOrbital = reference->coefficientsBeta.col(4);
    reference->coefficientsBeta.col(3) =
        std::cos(angle) * occupied + std::sin(angle) * virtualOrbital;
    reference->coefficientsBeta.col(4) =
        -std::sin(angle) * occupied + std::cos(angle) * virtualOrbital;
    const auto refused = ComputeTotalHessian(*molecule, *basis, *reference, MakeHessianOptions());
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kHessianReferenceNotStationary.id);
}

TEST(SpinHessianTest, AnAllAlphaReferenceIsRefusedByName) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeDistortedWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto rhf = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    auto reference = qcx::scf::ToSpinGradientReference(*rhf);
    reference.kind = SpinReferenceKind::kUnrestricted;
    reference.numBeta = 0;
    const auto refused = ComputeTotalHessian(*molecule, *basis, reference, MakeHessianOptions());
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kEmptyBetaBlock.id);
}

} // namespace
