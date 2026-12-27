// The static polarizability's acceptance: closed-shell water RHF and
// unrestricted UHF and PBE-UKS on the water cation against the finite-field
// dipole derivative of the same SCF references, and the named refusals.

#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/polarizability.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"
#include "spin_test_fixture.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <optional>
#include <string>

namespace {

using qcx::basisset::BasisSet;
using qcx::molecule::Molecule;
using qcx::properties::ComputeStaticPolarizability;
using qcx::properties::StaticPolarizability;
using qcx::properties::StaticPolarizabilityOptions;
using qcx::properties::TotalGradientXcOptions;
using qcx::scf::ScfGradientReference;
using qcx::scf::SpinGradientReference;
using qcx::scf::SpinReferenceKind;
using Matrix3 = Eigen::Matrix3d;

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
    const std::array<double, 9> coordinates = {
        -1.47, 1.05, -0.13, 1.430428808474167, 1.107157044080814, 0.01, 0.0, 0.0, 0.0729};
    return qcx::testing::BuildMolecule(
        std::vector<std::pair<std::string, int>>{{"H", 1}, {"H", 1}, {"O", 8}},
        std::vector<double>(coordinates.begin(), coordinates.end()),
        1,
        2);
}

qcx::Result<std::array<Eigen::MatrixXd, 3>> DipoleMatrices(const Molecule& molecule,
                                                           const BasisSet& basis) {
    auto dipole = qcx::integrals::BuildDipoleMatrix(molecule, basis);

    if (!dipole.has_value())
    {
        return std::unexpected(dipole.error());
    }

    const Eigen::Index n = static_cast<Eigen::Index>(dipole->at(0).Shape()[0]);
    std::array<Eigen::MatrixXd, 3> matrices;

    for (std::size_t direction = 0; direction < 3; ++direction)
    {
        matrices[direction] = Eigen::MatrixXd(n, n);

        for (Eigen::Index mu = 0; mu < n; ++mu)
        {
            for (Eigen::Index nu = 0; nu < n; ++nu)
            {
                matrices[direction](mu, nu) = (*dipole)[direction](static_cast<std::size_t>(mu),
                                                                   static_cast<std::size_t>(nu));
            }
        }
    }

    return matrices;
}

StaticPolarizabilityOptions MakePolarizabilityOptions(
    const std::optional<TotalGradientXcOptions>& xc = std::nullopt) {
    StaticPolarizabilityOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.xc = xc;
    options.stationarityTolerance = 1e-6;
    options.responseTolerance = 1e-9;
    options.responseMaxIterations = 200;
    return options;
}

template <typename ReferenceBuilder>
qcx::Result<Matrix3> FiniteFieldPolarizability(const Molecule& molecule,
                                               const std::array<Eigen::MatrixXd, 3>& dipole,
                                               ReferenceBuilder&& builder) {
    Matrix3 tensor = Matrix3::Zero();
    constexpr double step = 1e-3;

    for (std::size_t field = 0; field < 3; ++field)
    {
        Matrix3 derivative = Matrix3::Zero();

        for (const double scale : {1.0, 0.5})
        {
            const Eigen::MatrixXd plusPerturbation = (step * scale) * dipole[field];
            const Eigen::MatrixXd minusPerturbation = -plusPerturbation;
            const auto plus = builder(molecule, plusPerturbation);

            if (!plus.has_value())
            {
                return std::unexpected(plus.error());
            }

            const auto minus = builder(molecule, minusPerturbation);

            if (!minus.has_value())
            {
                return std::unexpected(minus.error());
            }

            const Eigen::MatrixXd plusDensity = plus->densityAlpha + plus->densityBeta;
            const Eigen::MatrixXd minusDensity = minus->densityAlpha + minus->densityBeta;
            Matrix3 finite = Matrix3::Zero();

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const double plusDipole = (plusDensity.cwiseProduct(dipole[axis])).sum();
                const double minusDipole = (minusDensity.cwiseProduct(dipole[axis])).sum();
                finite(static_cast<Eigen::Index>(axis), static_cast<Eigen::Index>(field)) =
                    -(plusDipole - minusDipole) / (2.0 * step * scale);
            }

            if (scale == 1.0)
            {
                derivative = finite;
            } else
            {
                derivative = (4.0 * finite - derivative) / 3.0;
            }
        }

        tensor += derivative;
    }

    return tensor;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
void CompareTensor(const std::string& label, const Matrix3& analytic, const Matrix3& finite) {
    const double deviation = (analytic - finite).cwiseAbs().maxCoeff();
    const double scale = std::max(1.0, finite.cwiseAbs().maxCoeff());
    ::testing::Test::RecordProperty(label + "_analytic", std::to_string(analytic(0, 0)));
    ::testing::Test::RecordProperty(label + "_finite", std::to_string(finite(0, 0)));
    ::testing::Test::RecordProperty(label + "_max_deviation", std::to_string(deviation));
    EXPECT_LT(deviation, 1e-6 * scale);
}

TEST(PolarizabilityTest, TheRfPolarizabilityMatchesTheFiniteFieldOnWater) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeDistortedWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto rhf = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    auto dipole = DipoleMatrices(*molecule, *basis);
    ASSERT_TRUE(dipole.has_value()) << dipole.error().message;

    const auto analytic =
        ComputeStaticPolarizability(*molecule, *basis, *rhf, MakePolarizabilityOptions());
    ASSERT_TRUE(analytic.has_value()) << analytic.error().message;
    EXPECT_LT(analytic->responseAsymmetry, 1e-7);
    EXPECT_GE(analytic->responseBuilderCalls, 1u);
    EXPECT_GE(analytic->responseDensities, 3u);

    const auto finite = FiniteFieldPolarizability(
        *molecule,
        *dipole,
        [&](const Molecule& target,
            const Eigen::MatrixXd& perturbation) -> qcx::Result<SpinGradientReference> {
            const auto reference = qcx::testing::MakeRhfReference(target, *basis, perturbation);

            if (!reference.has_value())
            {
                return std::unexpected(reference.error());
            }

            return qcx::scf::ToSpinGradientReference(*reference);
        });
    ASSERT_TRUE(finite.has_value()) << finite.error().message;
    CompareTensor("rhf_water", analytic->tensor, *finite);
}

TEST(PolarizabilityTest, TheRksPbePolarizabilityMatchesTheFiniteFieldOnWater) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeDistortedWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const qcx::grid::XcGridSettings grid = qcx::testing::TestGridSettings();
    const TotalGradientXcOptions xc{"pbe", grid, 0.0, {}};
    const auto rks = qcx::testing::MakeClosedShellKsReference(*molecule, *basis, "pbe", grid);
    ASSERT_TRUE(rks.has_value()) << rks.error().message;
    auto dipole = DipoleMatrices(*molecule, *basis);
    ASSERT_TRUE(dipole.has_value()) << dipole.error().message;
    const auto analytic =
        ComputeStaticPolarizability(*molecule, *basis, *rks, MakePolarizabilityOptions(xc));
    ASSERT_TRUE(analytic.has_value()) << analytic.error().message;
    EXPECT_LT(analytic->responseAsymmetry, 1e-7);
    const auto finite = FiniteFieldPolarizability(
        *molecule,
        *dipole,
        [&](const Molecule& target,
            const Eigen::MatrixXd& perturbation) -> qcx::Result<SpinGradientReference> {
            const auto reference =
                qcx::testing::MakeClosedShellKsReference(target, *basis, "pbe", grid, perturbation);

            if (!reference.has_value())
            {
                return std::unexpected(reference.error());
            }

            return qcx::scf::ToSpinGradientReference(*reference);
        });
    ASSERT_TRUE(finite.has_value()) << finite.error().message;
    CompareTensor("rks_pbe_water", analytic->tensor, *finite);
}

TEST(PolarizabilityTest, TheUhfPolarizabilityMatchesTheFiniteFieldOnCation) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto uhf = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(uhf.has_value()) << uhf.error().message;
    auto dipole = DipoleMatrices(*molecule, *basis);
    ASSERT_TRUE(dipole.has_value()) << dipole.error().message;
    const auto analytic =
        ComputeStaticPolarizability(*molecule, *basis, *uhf, MakePolarizabilityOptions());
    ASSERT_TRUE(analytic.has_value()) << analytic.error().message;
    EXPECT_LT(analytic->responseAsymmetry, 1e-7);
    const auto finite = FiniteFieldPolarizability(
        *molecule,
        *dipole,
        [&](const Molecule& target,
            const Eigen::MatrixXd& perturbation) -> qcx::Result<SpinGradientReference> {
            return qcx::testing::MakeSpinReference(target, *basis, std::nullopt, perturbation);
        });
    ASSERT_TRUE(finite.has_value()) << finite.error().message;
    CompareTensor("uhf_cation", analytic->tensor, *finite);
}

TEST(PolarizabilityTest, TheUksPbePolarizabilityMatchesTheFiniteFieldOnCation) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const qcx::grid::XcGridSettings grid = qcx::testing::TestGridSettings();
    const auto uks =
        qcx::testing::MakeSpinReference(*molecule, *basis, std::string("pbe"), std::nullopt, grid);
    ASSERT_TRUE(uks.has_value()) << uks.error().message;
    auto dipole = DipoleMatrices(*molecule, *basis);
    ASSERT_TRUE(dipole.has_value()) << dipole.error().message;
    const TotalGradientXcOptions xc{"pbe", grid, 0.0, {}};
    const auto analytic =
        ComputeStaticPolarizability(*molecule, *basis, *uks, MakePolarizabilityOptions(xc));
    ASSERT_TRUE(analytic.has_value()) << analytic.error().message;
    const auto finite = FiniteFieldPolarizability(
        *molecule,
        *dipole,
        [&](const Molecule& target,
            const Eigen::MatrixXd& perturbation) -> qcx::Result<SpinGradientReference> {
            return qcx::testing::MakeSpinReference(
                target, *basis, std::string("pbe"), perturbation, grid);
        });
    ASSERT_TRUE(finite.has_value()) << finite.error().message;
    CompareTensor("uks_pbe_cation", analytic->tensor, *finite);
}

TEST(PolarizabilityTest, ARestrictedOpenShellReferenceIsRefusedByName) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto reference = qcx::testing::MakeSpinReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    reference->kind = SpinReferenceKind::kRestrictedOpenShell;
    const auto refused =
        ComputeStaticPolarizability(*molecule, *basis, *reference, MakePolarizabilityOptions());
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kPolarizabilityRestrictedOpenShell.id);
}

TEST(PolarizabilityTest, AnAllAlphaReferenceIsRefusedByName) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeDistortedWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto rhf = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    auto reference = qcx::scf::ToSpinGradientReference(*rhf);
    reference.kind = SpinReferenceKind::kUnrestricted;
    reference.numBeta = 0;
    const auto refused =
        ComputeStaticPolarizability(*molecule, *basis, reference, MakePolarizabilityOptions());
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kEmptyBetaBlock.id);
}

TEST(PolarizabilityTest, ANonStationaryReferenceIsRefusedByName) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeDistortedWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto rhf = qcx::testing::MakeRhfReference(*molecule, *basis);
    ASSERT_TRUE(rhf.has_value()) << rhf.error().message;
    auto reference = qcx::scf::ToSpinGradientReference(*rhf);
    const double angle = 0.3;
    const auto occupiedIndex = static_cast<Eigen::Index>(reference.numAlpha - 1);
    const auto virtualIndex = static_cast<Eigen::Index>(reference.numAlpha);
    const Eigen::VectorXd occupied = reference.coefficientsAlpha.col(occupiedIndex);
    const Eigen::VectorXd virtualOrbital = reference.coefficientsAlpha.col(virtualIndex);
    const Eigen::VectorXd rotatedOccupied =
        std::cos(angle) * occupied + std::sin(angle) * virtualOrbital;
    const Eigen::VectorXd rotatedVirtual =
        -std::sin(angle) * occupied + std::cos(angle) * virtualOrbital;
    reference.coefficientsAlpha.col(occupiedIndex) = rotatedOccupied;
    reference.coefficientsAlpha.col(virtualIndex) = rotatedVirtual;
    reference.coefficientsBeta = reference.coefficientsAlpha;
    const auto refused =
        ComputeStaticPolarizability(*molecule, *basis, reference, MakePolarizabilityOptions());
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kResponseReferenceNotStationary.id);
}

TEST(PolarizabilityTest, TheFiniteFieldHelperPropagatesADisplacedScfFailure) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeDistortedWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto dipole = DipoleMatrices(*molecule, *basis);
    ASSERT_TRUE(dipole.has_value()) << dipole.error().message;
    const auto failed = FiniteFieldPolarizability(
        *molecule,
        *dipole,
        [](const Molecule&, const Eigen::MatrixXd&) -> qcx::Result<SpinGradientReference> {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError, "forced displaced SCF failure"});
        });
    ASSERT_FALSE(failed.has_value());
    EXPECT_EQ(failed.error().message, "forced displaced SCF failure");
}

} // namespace
