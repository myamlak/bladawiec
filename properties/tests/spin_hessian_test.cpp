// The unrestricted analytic nuclear Hessian's acceptance: on a closed-shell
// view of spin it reproduces the closed-shell Hessian; on the water cation
// both UHF and PBE-UKS agree with the central difference of the analytic spin
// gradient; the named refusals fire.

#include "h2o_sto3g.hpp"
#include "internal/spin_fock_response.hpp"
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
    // The closed-shell parity rows compare against the Cartesian closed-shell
    // path on a distorted geometry whose symmetry elements are not aligned
    // with the lab grid axes; the spin overload ignores this field and serves
    // its own Cartesian path.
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

    TotalHessianOptions options = MakeHessianOptions();
    options.responseTolerance = 1e-10;
    const auto closed = ComputeTotalHessian(*molecule, *basis, *rhf, options);
    ASSERT_TRUE(closed.has_value()) << closed.error().message;
    const SpinGradientReference spinReference = qcx::scf::ToSpinGradientReference(*rhf);
    const auto spin = ComputeTotalHessian(*molecule, *basis, spinReference, options);
    ASSERT_TRUE(spin.has_value()) << spin.error().message;

    const double difference = (closed->hessian - spin->hessian).cwiseAbs().maxCoeff();
    RecordProperty("closed_spin_difference", std::to_string(difference));
    EXPECT_LE(difference, 1e-10);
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

qcx::Result<Molecule> MakeH2At(double bondBohr) {
    return qcx::testing::BuildMolecule(std::vector<std::pair<std::string, int>>{{"H", 1}, {"H", 1}},
                                       {0.0, 0.0, 0.0, bondBohr, 0.0, 0.0},
                                       0,
                                       1);
}

void CheckHessianInvariants(const std::string& label, const TotalHessian& hessian) {
    const Eigen::MatrixXd& matrix = hessian.hessian;
    const double symmetry = (matrix - matrix.transpose()).cwiseAbs().maxCoeff();
    const double scale = matrix.cwiseAbs().maxCoeff();
    ::testing::Test::RecordProperty(label + "_matrix_symmetry", std::to_string(symmetry));
    ::testing::Test::RecordProperty(label + "_matrix_scale", std::to_string(scale));
    EXPECT_GE(symmetry, 0.0);
    EXPECT_LE(symmetry, 1e-8);
    EXPECT_GT(scale, 0.0);

    const std::size_t atoms = matrix.rows() / 3;

    for (std::size_t direction = 0; direction < 3; ++direction)
    {
        Eigen::VectorXd translation = Eigen::VectorXd::Zero(matrix.rows());

        for (std::size_t atom = 0; atom < atoms; ++atom)
        {
            translation(static_cast<Eigen::Index>(3 * atom + direction)) = 1.0;
        }

        const double residual = (matrix * translation).cwiseAbs().maxCoeff();
        const std::string key = label + "_translation_" + std::to_string(direction);
        ::testing::Test::RecordProperty(key + "_absolute", std::to_string(residual));
        ::testing::Test::RecordProperty(key + "_relative", std::to_string(residual / scale));
        EXPECT_LT(residual, 1e-7);
    }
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
    CheckHessianInvariants(label, *hessian);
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

TEST(SpinHessianTest, TheUhfHessianCarriesNoXcKernelWork) {
    // The Hartree-Fock route integrates no functional, so its spin Hessian
    // reports zero kernel calls and grid passes: the empty XC derivative
    // block is an intentional absence, not a zero-filled result.
    const auto basis = qcx::testing::LoadSto3gBasis({"H"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeH2At(1.4);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto reference = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const auto hessian = ComputeTotalHessian(*molecule, *basis, *reference, MakeHessianOptions());
    ASSERT_TRUE(hessian.has_value()) << hessian.error().message;
    EXPECT_EQ(hessian->counts.responseKernelCalls, 0u);
    EXPECT_EQ(hessian->counts.responseGridPasses, 0u);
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

TEST(SpinHessianTest, ARequestedSpinAdaptedPathIsRefusedByName) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeDistortedWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto rhf = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    const auto reference = qcx::scf::ToSpinGradientReference(*rhf);
    TotalHessianOptions options = MakeHessianOptions();
    options.spinSymmetryAdapted = true;
    const auto refused = ComputeTotalHessian(*molecule, *basis, reference, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kHessianSpinSymmetryUnserved.id);
}

TEST(SpinHessianTest, AOneBodyTermReferenceIsRefusedByName) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeDistortedWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto rhf = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    auto reference = qcx::scf::ToSpinGradientReference(*rhf);
    reference.oneBodyTermDigest = 7;
    const auto refused = ComputeTotalHessian(*molecule, *basis, reference, MakeHessianOptions());
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kHessianOneBodyTermsUnserved.id);
}

TEST(SpinHessianTest, TheEquilibriumDiatomicHessianHasZeroRotationalMode) {
    const auto basis = qcx::testing::LoadSto3gBasis({"H"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const qcx::grid::XcGridSettings grid = qcx::testing::TestGridSettings();

    const auto checkFunctional = [&](const std::string& label,
                                     const std::optional<std::string>& functional,
                                     const std::optional<TotalGradientXcOptions>& xc) {
        const auto gradientAt = [&](double bond, double& value) -> bool {
            const auto molecule = MakeH2At(bond);

            if (!molecule.has_value())
            {
                return false;
            }

            const auto reference = qcx::testing::MakeSpinReference(
                *molecule,
                *basis,
                functional,
                std::nullopt,
                functional.has_value() ? grid : qcx::grid::XcGridSettings{});

            if (!reference.has_value())
            {
                return false;
            }

            const TotalGradientOptions gradientOptions = MakeGradientOptions(xc);
            const auto gradient =
                ComputeTotalGradient(*molecule, *basis, *reference, gradientOptions);

            if (!gradient.has_value())
            {
                return false;
            }

            value = gradient->gradient[0];
            return true;
        };

        double previousBond = 1.30;
        double currentBond = 1.40;
        double previousGradient = 0.0;
        double currentGradient = 0.0;
        ASSERT_TRUE(gradientAt(previousBond, previousGradient)) << label;
        ASSERT_TRUE(gradientAt(currentBond, currentGradient)) << label;

        for (int iteration = 0; iteration < 12; ++iteration)
        {
            if (std::abs(currentGradient) < 1e-11)
            {
                break;
            }

            const double slope =
                (currentGradient - previousGradient) / (currentBond - previousBond);
            const double nextBond = currentBond - currentGradient / slope;
            double nextGradient = 0.0;
            ASSERT_TRUE(gradientAt(nextBond, nextGradient)) << label;
            previousBond = currentBond;
            previousGradient = currentGradient;
            currentBond = nextBond;
            currentGradient = nextGradient;
        }

        EXPECT_LT(std::abs(currentGradient), 1e-10) << label;
        ::testing::Test::RecordProperty(label + "_equilibrium_bond", std::to_string(currentBond));
        ::testing::Test::RecordProperty(label + "_equilibrium_gradient",
                                        std::to_string(currentGradient));

        const auto molecule = MakeH2At(currentBond);
        ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
        const auto reference = qcx::testing::MakeSpinReference(
            *molecule,
            *basis,
            functional,
            std::nullopt,
            functional.has_value() ? grid : qcx::grid::XcGridSettings{});
        ASSERT_TRUE(reference.has_value()) << reference.error().message;
        const auto hessian =
            ComputeTotalHessian(*molecule, *basis, *reference, MakeHessianOptions(xc));
        ASSERT_TRUE(hessian.has_value()) << label << ": " << hessian.error().message;
        EXPECT_LT(hessian->stationarityResidual, 1e-6) << label;
        CheckHessianInvariants(label, *hessian);

        const auto& positions = molecule->CoordinatesBohr();
        Eigen::Vector3d center = Eigen::Vector3d::Zero();

        for (std::size_t atom = 0; atom < molecule->AtomCount(); ++atom)
        {
            center += Eigen::Vector3d(positions(atom, 0), positions(atom, 1), positions(atom, 2));
        }

        center /= static_cast<double>(molecule->AtomCount());
        Eigen::VectorXd rotation = Eigen::VectorXd::Zero(hessian->hessian.rows());

        for (std::size_t atom = 0; atom < molecule->AtomCount(); ++atom)
        {
            const Eigen::Vector3d displacement(positions(atom, 0) - center.x(),
                                               positions(atom, 1) - center.y(),
                                               positions(atom, 2) - center.z());
            const Eigen::Vector3d omega(0.0, 0.0, 1.0);
            const Eigen::Vector3d image = omega.cross(displacement);
            rotation(static_cast<Eigen::Index>(3 * atom + 0)) = image.x();
            rotation(static_cast<Eigen::Index>(3 * atom + 1)) = image.y();
            rotation(static_cast<Eigen::Index>(3 * atom + 2)) = image.z();
        }

        const double residual = (hessian->hessian * rotation).cwiseAbs().maxCoeff();
        const double scale = hessian->hessian.cwiseAbs().maxCoeff();
        ::testing::Test::RecordProperty(label + "_rotation_absolute", std::to_string(residual));
        ::testing::Test::RecordProperty(label + "_rotation_relative",
                                        std::to_string(residual / scale));

        if (functional.has_value())
        {
            // The Cartesian grid is lab-oriented, so a finite Lebedev
            // quadrature is not exactly invariant under an arbitrary
            // orientation change of the molecule; the closed-shell RKS
            // Hessian carries the same orientation residual on the same grid.
            // The UKS entry is held to the closed-shell parity (the spin
            // assembly introduces no extra rotational error), while the
            // grid-free UHF entry meets the absolute 1e-7 sum rule.
            const auto closedReference =
                qcx::testing::MakeClosedShellKsReference(*molecule, *basis, *functional, grid);
            ASSERT_TRUE(closedReference.has_value()) << closedReference.error().message;
            const auto closedHessian =
                ComputeTotalHessian(*molecule, *basis, *closedReference, MakeHessianOptions(xc));
            ASSERT_TRUE(closedHessian.has_value()) << closedHessian.error().message;
            const double closedResidual = (closedHessian->hessian * rotation).cwiseAbs().maxCoeff();
            ::testing::Test::RecordProperty("closed_rks_h2_rotation_absolute",
                                            std::to_string(closedResidual));
            EXPECT_LE(std::abs(residual - closedResidual), 1e-8) << label;
        } else
        {
            // L5: the HF rotational sum rule holds to 1e-10; the DFT grid
            // bound is the closed-shell parity asserted above.
            EXPECT_LT(residual, 1e-10) << label;
        }
    };

    checkFunctional("uhf_h2_equilibrium", std::nullopt, std::nullopt);
    const TotalGradientXcOptions xc{"pbe", grid, 0.0, {}};
    checkFunctional("uks_pbe_h2_equilibrium", std::string("pbe"), xc);
}

TEST(SpinHessianTest, ARangeSeparatedFunctionalIsRefusedByName) {
    const auto basis = qcx::testing::LoadSto3gBasis({"H"});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeH2At(1.4);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto reference = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const TotalGradientXcOptions xc{"cam_b3lyp", qcx::testing::TestGridSettings(), 0.0, {}};
    const auto refused = ComputeTotalHessian(*molecule, *basis, *reference, MakeHessianOptions(xc));
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kHessianSpinRangeSeparatedUnserved.id)
        << refused.error().message;
}

TEST(SpinHessianTest, TheSpinFockResponseActsOnTheLongRangeKernel) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeDistortedWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const Eigen::MatrixXd alpha = Eigen::MatrixXd::Constant(7, 7, 0.02);
    const Eigen::MatrixXd beta = Eigen::MatrixXd::Constant(7, 7, -0.01);
    const std::vector<Eigen::MatrixXd> alphaDirections = {alpha};
    const std::vector<Eigen::MatrixXd> betaDirections = {beta};
    const auto legacy = qcx::properties::internal::SpinFockResponse::Create(
        *molecule,
        *basis,
        7,
        qcx::response::ExactExchangeSplit{0.5, 0.0, 0.0},
        nullptr,
        qcx::integrals::FockBuildOptions{});
    ASSERT_TRUE(legacy.has_value()) << legacy.error().message;
    const auto legacyApplied = legacy->Apply(7, alphaDirections, betaDirections);
    ASSERT_TRUE(legacyApplied.has_value()) << legacyApplied.error().message;
    const auto largeOmega = qcx::properties::internal::SpinFockResponse::Create(
        *molecule,
        *basis,
        7,
        qcx::response::ExactExchangeSplit{0.0, 0.5, 1.0e4},
        nullptr,
        qcx::integrals::FockBuildOptions{});
    ASSERT_TRUE(largeOmega.has_value()) << largeOmega.error().message;
    const auto largeApplied = largeOmega->Apply(7, alphaDirections, betaDirections);
    ASSERT_TRUE(largeApplied.has_value()) << largeApplied.error().message;
    EXPECT_NEAR(
        (largeApplied->first[0] - legacyApplied->first[0]).cwiseAbs().maxCoeff(), 0.0, 1e-7);
    EXPECT_NEAR(
        (largeApplied->second[0] - legacyApplied->second[0]).cwiseAbs().maxCoeff(), 0.0, 1e-7);
}

TEST(SpinHessianTest, TheSpinFockResponseLongRangeLimitsAndSpinIsolation) {
    using ResponsePair = std::pair<std::vector<Eigen::MatrixXd>, std::vector<Eigen::MatrixXd>>;
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeDistortedWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    Eigen::MatrixXd alpha = Eigen::MatrixXd::Constant(7, 7, 0.02);
    Eigen::MatrixXd beta = Eigen::MatrixXd::Constant(7, 7, -0.01);

    for (Eigen::Index index = 0; index < 7; ++index)
    {
        alpha(index, index) += 0.004 * static_cast<double>(index + 1);
        beta(index, index) -= 0.002 * static_cast<double>(index + 1);
    }

    const Eigen::MatrixXd zero = Eigen::MatrixXd::Zero(7, 7);
    const std::vector<Eigen::MatrixXd> alphaDirections = {alpha};
    const std::vector<Eigen::MatrixXd> betaDirections = {beta};
    const std::vector<Eigen::MatrixXd> zeroDirections = {zero};

    const auto applyWith =
        [&](const qcx::response::ExactExchangeSplit& split,
            const std::vector<Eigen::MatrixXd>& alphaInput,
            const std::vector<Eigen::MatrixXd>& betaInput) -> qcx::Result<ResponsePair> {
        auto created = qcx::properties::internal::SpinFockResponse::Create(
            *molecule, *basis, 7, split, nullptr, qcx::integrals::FockBuildOptions{});

        if (!created.has_value())
        {
            return std::unexpected(created.error());
        }

        auto applied = created->Apply(7, alphaInput, betaInput);

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }

        return std::move(*applied);
    };

    const auto legacy = applyWith({0.5, 0.0, 0.0}, alphaDirections, betaDirections);
    ASSERT_TRUE(legacy.has_value()) << legacy.error().message;
    const auto zeroWithOmega = applyWith({0.5, 0.0, 0.33}, alphaDirections, betaDirections);
    ASSERT_TRUE(zeroWithOmega.has_value()) << zeroWithOmega.error().message;
    EXPECT_DOUBLE_EQ((zeroWithOmega->first[0] - legacy->first[0]).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_DOUBLE_EQ((zeroWithOmega->second[0] - legacy->second[0]).cwiseAbs().maxCoeff(), 0.0);

    const auto smallOmega = applyWith({0.5, 0.25, 1.0e-8}, alphaDirections, betaDirections);
    ASSERT_TRUE(smallOmega.has_value()) << smallOmega.error().message;
    EXPECT_NEAR((smallOmega->first[0] - legacy->first[0]).cwiseAbs().maxCoeff(), 0.0, 1e-7);
    EXPECT_NEAR((smallOmega->second[0] - legacy->second[0]).cwiseAbs().maxCoeff(), 0.0, 1e-7);

    const auto largeOmega = applyWith({0.0, 0.5, 1.0e4}, alphaDirections, betaDirections);
    ASSERT_TRUE(largeOmega.has_value()) << largeOmega.error().message;
    EXPECT_NEAR((largeOmega->first[0] - legacy->first[0]).cwiseAbs().maxCoeff(), 0.0, 1e-7);
    EXPECT_NEAR((largeOmega->second[0] - legacy->second[0]).cwiseAbs().maxCoeff(), 0.0, 1e-7);

    const auto swapped = applyWith({0.0, 0.5, 1.0e4}, betaDirections, alphaDirections);
    ASSERT_TRUE(swapped.has_value()) << swapped.error().message;
    EXPECT_NEAR((swapped->first[0] - largeOmega->second[0]).cwiseAbs().maxCoeff(), 0.0, 1e-12);
    EXPECT_NEAR((swapped->second[0] - largeOmega->first[0]).cwiseAbs().maxCoeff(), 0.0, 1e-12);

    const auto legacyAlphaOnly = applyWith({0.5, 0.0, 0.0}, alphaDirections, zeroDirections);
    ASSERT_TRUE(legacyAlphaOnly.has_value()) << legacyAlphaOnly.error().message;
    const auto rshAlphaOnly = applyWith({0.0, 0.5, 1.0e4}, alphaDirections, zeroDirections);
    ASSERT_TRUE(rshAlphaOnly.has_value()) << rshAlphaOnly.error().message;
    EXPECT_LE((rshAlphaOnly->second[0] - legacyAlphaOnly->second[0]).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_NEAR(
        (rshAlphaOnly->first[0] - legacyAlphaOnly->first[0]).cwiseAbs().maxCoeff(), 0.0, 1e-7);

    const auto legacyBetaOnly = applyWith({0.5, 0.0, 0.0}, zeroDirections, betaDirections);
    ASSERT_TRUE(legacyBetaOnly.has_value()) << legacyBetaOnly.error().message;
    const auto rshBetaOnly = applyWith({0.0, 0.5, 1.0e4}, zeroDirections, betaDirections);
    ASSERT_TRUE(rshBetaOnly.has_value()) << rshBetaOnly.error().message;
    EXPECT_LE((rshBetaOnly->first[0] - legacyBetaOnly->first[0]).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_NEAR(
        (rshBetaOnly->second[0] - legacyBetaOnly->second[0]).cwiseAbs().maxCoeff(), 0.0, 1e-7);
}

} // namespace
