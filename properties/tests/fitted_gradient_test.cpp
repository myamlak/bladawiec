// The fitted two-electron routes of the total gradient (gradient.hpp,
// TwoElectronGradientRoute). The acceptance, in order:
//
//  - ri_j_link and ri_jk: the analytic gradient against the central finite
//    difference of the SCF's own fitted total energy, at the two steps the
//    four-index route's test uses (1e-3 with a 3e-7 bar, 3e-4 with 1e-7);
//  - builder consistency: the four-index route handed a fitted reference is
//    refused by the gates, and the fitted route handed no auxiliary set is
//    refused by name - a gradient never differentiates an energy the
//    reference did not converge;
//  - the open-shell entry refuses a fitted route by name.
#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/ri_engine.hpp"
#include "qcx/integrals/ri_full_fock.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/scf/gradient_reference.hpp"
#include "qcx/scf/rhf.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <gtest/gtest.h>
#include <iostream>
#include <string>
#include <utility>
#include <vector>

namespace {

using qcx::molecule::Atom;
using qcx::molecule::Molecule;
using qcx::properties::TwoElectronGradientRoute;
using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

constexpr std::size_t kNumAtoms = 3;
constexpr std::size_t kNumOccupied = 5;

// The four-index route's C1 water (gradient_test.cpp), in canonical order.
constexpr std::array<double, 3 * kNumAtoms> kReferenceCoordinates{
    -1.47, 1.05, -0.13, 1.430428808474167, 1.107157044080814, 0.01, 0.0, 0.0, 0.0729};

qcx::Result<Molecule> MakeMolecule(std::size_t flat, double delta) {
    auto coordinates = CpuTensor2::Create({kNumAtoms, 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    for (std::size_t index = 0; index < 3 * kNumAtoms; ++index)
    {
        (*coordinates)(index / 3, index % 3) =
            kReferenceCoordinates[index] + (index == flat ? delta : 0.0);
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

/// The screening preset of the SCF and the gradient: kTight, so the
/// geometry-dependent screens move the energy far below the bar.
constexpr qcx::integrals::AccuracyPreset kAccuracy = qcx::integrals::AccuracyPreset::kTight;

/// Converges the RHF with the route's own builder, through the density-only
/// seam the driver wires (run_driver.cpp MakeRiFullRhfFockBuilder for ri_jk:
/// the occupied factor is recovered from the density, exact for a projector).
qcx::Result<qcx::scf::ScfGradientReference> FittedReference(const Molecule& molecule,
                                                            const qcx::basisset::BasisSet& basis,
                                                            const qcx::basisset::BasisSet& aux,
                                                            TwoElectronGradientRoute route) {
    const auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basis);
    const auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basis);
    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basis);

    if (!overlap.has_value() || !kinetic.has_value() || !nuclear.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's integral build failed"});
    }

    const Eigen::MatrixXd core =
        qcx::testing::ToMatrix(*kinetic) + qcx::testing::ToMatrix(*nuclear);
    auto coreTensor = qcx::testing::ToTensor(core);

    if (!coreTensor.has_value())
    {
        return std::unexpected(coreTensor.error());
    }

    qcx::integrals::RiEngineOptions engine;
    engine.accuracy = kAccuracy;
    qcx::scf::FockBuilderFn fock;

    if (route == TwoElectronGradientRoute::kRiJLink)
    {
        auto builder =
            qcx::integrals::RiJkFockBuilder::Create(molecule, basis, aux, *coreTensor, engine);

        if (!builder.has_value())
        {
            return std::unexpected(builder.error());
        }

        fock = [built = std::move(*builder)](
                   const Eigen::MatrixXd& density) -> qcx::Result<Eigen::MatrixXd> {
            auto rho = qcx::testing::ToTensor(0.5 * density);

            if (!rho.has_value())
            {
                return std::unexpected(rho.error());
            }

            auto matrix = built.BuildFock(*rho);

            if (!matrix.has_value())
            {
                return std::unexpected(matrix.error());
            }

            return qcx::testing::ToMatrix(*matrix);
        };
    } else
    {
        auto builder =
            qcx::integrals::RiFullFockBuilder::Create(molecule, basis, aux, *coreTensor, engine);

        if (!builder.has_value())
        {
            return std::unexpected(builder.error());
        }

        fock = [built = std::move(*builder)](
                   const Eigen::MatrixXd& density) -> qcx::Result<Eigen::MatrixXd> {
            const Eigen::MatrixXd rho = 0.5 * density;
            const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(rho);
            const auto occupied = static_cast<Eigen::Index>(kNumOccupied);
            const Eigen::VectorXd values = solver.eigenvalues().tail(occupied).cwiseMax(0.0);
            const Eigen::MatrixXd block =
                solver.eigenvectors().rightCols(occupied) * values.cwiseSqrt().asDiagonal();
            auto rhoTensor = qcx::testing::ToTensor(rho);

            if (!rhoTensor.has_value())
            {
                return std::unexpected(rhoTensor.error());
            }

            auto matrix = built.BuildFock(*rhoTensor, block);

            if (!matrix.has_value())
            {
                return std::unexpected(matrix.error());
            }

            return qcx::testing::ToMatrix(*matrix);
        };
    }

    qcx::scf::RhfOptions options;
    options.maxIterations = 300;
    // The fitted-route finite-difference rows differentiate this reference's
    // energy against a 1e-8 bar, so it is converged to 1e-11/1e-09: the bar's
    // tightest ladder rung (1e-10/1e-08) leaves the SCF's own noise at the
    // bar. Declared in tools/gate_sites_allowlist.txt.
    options.energyTolerance = 1e-11;
    options.densityTolerance = 1e-9;
    const auto result =
        qcx::scf::RunRhfScf(molecule, qcx::testing::ToMatrix(*overlap), core, options, fock);

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    if (!result->converged)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "the fitted fixture's SCF did not converge"});
    }

    return qcx::scf::ExtractGradientReference(*result, kNumOccupied);
}

qcx::properties::TotalGradientOptions FittedOptions(TwoElectronGradientRoute route,
                                                    const qcx::basisset::BasisSet& aux) {
    qcx::properties::TotalGradientOptions options;
    options.eri.accuracy = kAccuracy;
    options.route = route;
    options.ri = qcx::properties::TotalGradientRiOptions{&aux};
    return options;
}

/// The finite-difference check of one route at the four-index test's two
/// steps and bars.
void CheckRouteAgainstFiniteDifference(TwoElectronGradientRoute route, const char* name) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto aux = AuxBasis();
    ASSERT_TRUE(aux.has_value()) << aux.error().message;
    const auto molecule = MakeMolecule(0, 0.0);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto reference = FittedReference(*molecule, *basis, *aux, route);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    const auto gradient = qcx::properties::ComputeTotalGradient(
        *molecule, *basis, *reference, FittedOptions(route, *aux));
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    ::testing::Test::RecordProperty(std::string(name) + "_stationarity",
                                    std::to_string(gradient->stationarityResidual));
    ::testing::Test::RecordProperty(std::string(name) + "_energy_residual",
                                    std::to_string(gradient->energyResidual));

    constexpr std::array<double, 2> kSteps{1e-3, 3e-4};
    constexpr std::array<double, 2> kBounds{3e-7, 1e-7};

    for (std::size_t stepIndex = 0; stepIndex < kSteps.size(); ++stepIndex)
    {
        const double step = kSteps[stepIndex];
        double worst = 0.0;

        for (std::size_t flat = 0; flat < 3 * kNumAtoms; ++flat)
        {
            const auto plusMolecule = MakeMolecule(flat, step);
            const auto minusMolecule = MakeMolecule(flat, -step);
            ASSERT_TRUE(plusMolecule.has_value() && minusMolecule.has_value());
            const auto plus = FittedReference(*plusMolecule, *basis, *aux, route);
            const auto minus = FittedReference(*minusMolecule, *basis, *aux, route);
            ASSERT_TRUE(plus.has_value()) << plus.error().message;
            ASSERT_TRUE(minus.has_value()) << minus.error().message;
            const double difference = (plus->totalEnergy - minus->totalEnergy) / (2.0 * step);
            const double deviation =
                std::abs(difference - gradient->gradient(static_cast<Eigen::Index>(flat)));
            worst = std::max(worst, deviation);
        }

        std::cout << "[" << name << "] h = " << step << " worst deviation = " << worst << "\n";
        ::testing::Test::RecordProperty(std::string(name) + "_worst_h" + std::to_string(stepIndex),
                                        std::to_string(worst));
        EXPECT_LT(worst, kBounds[stepIndex]) << name << " at h = " << step;
    }
}

} // namespace

TEST(FittedGradientTest, TheRiJLinkGradientIsTheFittedEnergysDerivative) {
    CheckRouteAgainstFiniteDifference(TwoElectronGradientRoute::kRiJLink, "ri_j_link");
}

TEST(FittedGradientTest, TheRiJkGradientIsTheFittedEnergysDerivative) {
    CheckRouteAgainstFiniteDifference(TwoElectronGradientRoute::kRiJk, "ri_jk");
}

/// The admission's reason to exist: the four-index route handed an ri_jk
/// reference differentiates another energy, and the gates refuse it; the
/// fitted route over the same reference is admitted.
TEST(FittedGradientTest, AFittedReferenceIsRefusedOnTheFourIndexRoute) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    const auto aux = AuxBasis();
    ASSERT_TRUE(aux.has_value());
    const auto molecule = MakeMolecule(0, 0.0);
    ASSERT_TRUE(molecule.has_value());
    const auto reference =
        FittedReference(*molecule, *basis, *aux, TwoElectronGradientRoute::kRiJk);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    qcx::properties::TotalGradientOptions exact;
    exact.eri.accuracy = kAccuracy;
    const auto refused =
        qcx::properties::ComputeTotalGradient(*molecule, *basis, *reference, exact);
    ASSERT_FALSE(refused.has_value());
    ::testing::Test::RecordProperty("four_index_refusal", refused.error().message);

    const auto admitted = qcx::properties::ComputeTotalGradient(
        *molecule, *basis, *reference, FittedOptions(TwoElectronGradientRoute::kRiJk, *aux));
    EXPECT_TRUE(admitted.has_value()) << admitted.error().message;
}

TEST(FittedGradientTest, AFittedRouteWithoutItsAuxiliarySetIsRefusedByName) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    const auto aux = AuxBasis();
    ASSERT_TRUE(aux.has_value());
    const auto molecule = MakeMolecule(0, 0.0);
    ASSERT_TRUE(molecule.has_value());
    const auto reference =
        FittedReference(*molecule, *basis, *aux, TwoElectronGradientRoute::kRiJLink);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    qcx::properties::TotalGradientOptions options;
    options.route = TwoElectronGradientRoute::kRiJLink;
    const auto refused =
        qcx::properties::ComputeTotalGradient(*molecule, *basis, *reference, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_NE(refused.error().message.find("auxiliary basis"), std::string::npos);
}

TEST(FittedGradientTest, ARangeSeparatedRiJkGradientIsRefusedByName) {
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    const auto aux = AuxBasis();
    ASSERT_TRUE(aux.has_value());
    const auto molecule = MakeMolecule(0, 0.0);
    ASSERT_TRUE(molecule.has_value());
    const auto reference =
        FittedReference(*molecule, *basis, *aux, TwoElectronGradientRoute::kRiJk);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    qcx::properties::TotalGradientOptions options =
        FittedOptions(TwoElectronGradientRoute::kRiJk, *aux);
    options.xc = qcx::properties::TotalGradientXcOptions{"cam_b3lyp", {}, 0.0, {}};
    const auto refused =
        qcx::properties::ComputeTotalGradient(*molecule, *basis, *reference, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kGradientRangeSeparatedRiJkUnserved.id);
}
