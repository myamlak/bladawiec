// The paired-response reference builder's tests (BuildResponseReference): the
// Fock blocks rebuilt from the reference density against an independent dense
// Fock assembly, full and non-diagonal under a rotated orbital basis, the
// stationarity gate by name, the unserved route by name, and the identity
// digest of the reference state.

#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/response/response_gradient.hpp"
#include "qcx/scf/gradient_reference.hpp"
#include "qcx/scf/rhf.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <vector>

namespace qcx::properties {
namespace {

using qcx::testing::MakeH2oSto3g;
using qcx::testing::MakeH2oSto3gBasis;
using qcx::testing::ToMatrix;

constexpr std::size_t kNumOccupied = 5;

// The water/STO-3G reference: converged RHF at the tight rung, extracted as the
// gradient reference the builder consumes.
qcx::Result<qcx::scf::ScfGradientReference> MakeReference(const qcx::molecule::Molecule& molecule,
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

    return qcx::scf::ExtractGradientReference(*result, kNumOccupied);
}

// The Fock matrix H + J[D] - 1/2 K[D] of the spin-summed density D, built by
// hand from the AO tensor: the independent assembly the rebuilt blocks are read
// against.
Eigen::MatrixXd ReferenceFock(const Eigen::MatrixXd& core,
                              const qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>& eri,
                              const Eigen::MatrixXd& density) {
    const int n = static_cast<int>(density.rows());
    Eigen::MatrixXd fock = core;

    for (int mu = 0; mu < n; ++mu)
    {
        for (int nu = 0; nu < n; ++nu)
        {
            double coulomb = 0.0;
            double exchange = 0.0;

            for (int lambda = 0; lambda < n; ++lambda)
            {
                for (int sigma = 0; sigma < n; ++sigma)
                {
                    coulomb += eri(mu, nu, lambda, sigma) * density(lambda, sigma);
                    exchange += eri(mu, lambda, nu, sigma) * density(lambda, sigma);
                }
            }

            fock(mu, nu) += coulomb - 0.5 * exchange;
        }
    }

    return fock;
}

// A rotation of the orbitals within the occupied block and within the virtual
// block: the density 2 C_occ C_occ^T is unchanged, and the MO Fock blocks
// become non-diagonal, so a builder that read orbital energies or a diagonal
// would disagree with the rotated blocks.
qcx::scf::ScfGradientReference WithRotatedOrbitals(const qcx::scf::ScfGradientReference& reference,
                                                   double angle) {
    const Eigen::Index n = reference.coefficients.rows();
    const Eigen::Index occupied = static_cast<Eigen::Index>(reference.numOccupied);
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    Eigen::MatrixXd rotation = Eigen::MatrixXd::Identity(n, n);

    rotation(0, 0) = cosine;
    rotation(0, 1) = -sine;
    rotation(1, 0) = sine;
    rotation(1, 1) = cosine;
    rotation(occupied, occupied) = cosine;
    rotation(occupied, occupied + 1) = -sine;
    rotation(occupied + 1, occupied) = sine;
    rotation(occupied + 1, occupied + 1) = cosine;

    qcx::scf::ScfGradientReference rotated = reference;
    rotated.coefficients = reference.coefficients * rotation;
    return rotated;
}

// The reference with one occupied orbital mixed into one virtual orbital, its
// density rebuilt from the mixed occupied columns: a non-stationary state.
qcx::scf::ScfGradientReference WithMixedOccupiedVirtual(
    const qcx::scf::ScfGradientReference& reference, double angle) {
    const Eigen::Index n = reference.coefficients.rows();
    const Eigen::Index occupied = static_cast<Eigen::Index>(reference.numOccupied);
    const double cosine = std::cos(angle);
    const double sine = std::sin(angle);
    Eigen::MatrixXd rotation = Eigen::MatrixXd::Identity(n, n);

    rotation(occupied - 1, occupied - 1) = cosine;
    rotation(occupied - 1, occupied) = -sine;
    rotation(occupied, occupied - 1) = sine;
    rotation(occupied, occupied) = cosine;

    qcx::scf::ScfGradientReference mixed = reference;
    mixed.coefficients = reference.coefficients * rotation;
    const Eigen::MatrixXd occupiedBlock = mixed.coefficients.leftCols(occupied);
    mixed.density = 2.0 * occupiedBlock * occupiedBlock.transpose();
    return mixed;
}

TEST(ResponseReferenceTest, TheReferenceCarriesTheFullFockBlocks) {
    const auto molecule = MakeH2oSto3g();
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = MakeReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    const qcx::scf::ScfGradientReference rotated = WithRotatedOrbitals(*reference, 0.4);
    TotalGradientOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;

    const auto built = BuildResponseReference(*molecule, *basis, rotated, options);
    ASSERT_TRUE(built.has_value()) << built.error().message;

    const auto kinetic = qcx::integrals::BuildKineticMatrix(*molecule, *basis);
    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(*molecule, *basis);
    const auto eri = qcx::integrals::BuildEriTensorGeneral(*molecule, *basis);
    ASSERT_TRUE(kinetic.has_value() && nuclear.has_value() && eri.has_value());
    const Eigen::MatrixXd oracle =
        ReferenceFock(ToMatrix(*kinetic) + ToMatrix(*nuclear), *eri, rotated.density);

    const Eigen::Index basisCount = static_cast<Eigen::Index>(rotated.numBasisFunctions);
    const Eigen::Index occupied = static_cast<Eigen::Index>(rotated.numOccupied);
    const Eigen::Index virtuals = static_cast<Eigen::Index>(rotated.numVirtual);
    ASSERT_EQ(built->alpha.occupied.rows(), basisCount);
    ASSERT_EQ(built->alpha.occupied.cols(), occupied);
    ASSERT_EQ(built->alpha.virtuals.rows(), basisCount);
    ASSERT_EQ(built->alpha.virtuals.cols(), virtuals);
    EXPECT_FALSE(built->beta.has_value());

    const Eigen::MatrixXd fockOcc =
        built->alpha.occupied.transpose() * oracle * built->alpha.occupied;
    const Eigen::MatrixXd fockVir =
        built->alpha.virtuals.transpose() * oracle * built->alpha.virtuals;
    EXPECT_NEAR((built->alpha.fockOcc - fockOcc).cwiseAbs().maxCoeff(), 0.0, 1e-10);
    EXPECT_NEAR((built->alpha.fockVir - fockVir).cwiseAbs().maxCoeff(), 0.0, 1e-10);

    // The rotated basis makes the blocks non-diagonal: the builder carries the
    // full blocks, not orbital energies on the diagonal.
    EXPECT_GT(std::abs(built->alpha.fockOcc(0, 1)), 1e-3);
    EXPECT_GT(std::abs(built->alpha.fockVir(0, 1)), 1e-3);

    EXPECT_NEAR((built->densityAlpha - 0.5 * rotated.density).cwiseAbs().maxCoeff(), 0.0, 0.0);
    EXPECT_NEAR((built->densityBeta - 0.5 * rotated.density).cwiseAbs().maxCoeff(), 0.0, 0.0);
    EXPECT_DOUBLE_EQ(built->exchange.fullRange, 1.0);
    EXPECT_DOUBLE_EQ(built->exchange.longRange, 0.0);
    EXPECT_DOUBLE_EQ(built->exchange.omega, 0.0);
    EXPECT_LT(built->stationarityResidual, 1e-8);

    std::vector<double> coordinates(3 * molecule->AtomCount(), 0.0);

    for (std::size_t atom = 0; atom < molecule->AtomCount(); ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            coordinates[3 * atom + direction] = molecule->CoordinatesBohr()(atom, direction);
        }
    }

    const Eigen::Index size = rotated.density.rows();
    std::vector<double> density(static_cast<std::size_t>(size * size), 0.0);

    for (Eigen::Index row = 0; row < size; ++row)
    {
        for (Eigen::Index column = 0; column < size; ++column)
        {
            density[static_cast<std::size_t>(row * size + column)] = rotated.density(row, column);
        }
    }

    const auto identity = qcx::response::MakeResponseReferenceIdentity(coordinates, density);
    ASSERT_TRUE(identity.has_value()) << identity.error().message;
    EXPECT_TRUE(built->identity == *identity);
}

TEST(ResponseReferenceTest, ANonStationaryReferenceAndAFittedRouteAreRefusedByName) {
    const auto molecule = MakeH2oSto3g();
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = MakeReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    const qcx::scf::ScfGradientReference mixed = WithMixedOccupiedVirtual(*reference, 0.1);
    TotalGradientOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.stationarityTolerance = 1e-7;

    const auto refused = BuildResponseReference(*molecule, *basis, mixed, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, refusal::kResponseReferenceNotStationary.id);

    TotalGradientOptions fitted = options;
    fitted.route = TwoElectronGradientRoute::kRiJk;
    fitted.ri = TotalGradientRiOptions{};
    fitted.ri->auxBasis = &(*basis);
    const auto unserved = BuildResponseReference(*molecule, *basis, *reference, fitted);
    ASSERT_FALSE(unserved.has_value());
    EXPECT_EQ(unserved.error().id, refusal::kResponseReferenceRouteUnserved.id);

    fitted.route = TwoElectronGradientRoute::kQfmm;
    const auto qfmm = BuildResponseReference(*molecule, *basis, *reference, fitted);
    ASSERT_FALSE(qfmm.has_value());
    EXPECT_EQ(qfmm.error().id, refusal::kResponseReferenceRouteUnserved.id);

    // A Kohn-Sham potential shaped by another basis is refused before any
    // build.
    TotalGradientOptions kohnShamOptions = options;
    ResponseReferenceKohnSham wrongShape;
    wrongShape.exchangeFraction = 1.0;
    wrongShape.potential = Eigen::MatrixXd::Zero(2, 2);
    const auto badPotential =
        BuildResponseReference(*molecule, *basis, *reference, kohnShamOptions, wrongShape);
    ASSERT_FALSE(badPotential.has_value());
    EXPECT_EQ(badPotential.error().code, qcx::ErrorCode::kInvalidArgument);
}

TEST(ResponseReferenceTest, AnOpenShellOrInconsistentReferenceIsRefusedByName) {
    const auto molecule = MakeH2oSto3g();
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const auto reference = MakeReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    TotalGradientOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.eri.screen = false;
    options.stationarityTolerance = 1e-7;

    auto coordinates = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({3, 3});
    ASSERT_TRUE(coordinates.has_value());

    for (std::size_t atom = 0; atom < 3; ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            (*coordinates)(atom, direction) = molecule->CoordinatesBohr()(atom, direction);
        }
    }

    coordinates->MarkHostDirty();
    auto cation = qcx::molecule::Molecule::Create(molecule->Atoms(), std::move(*coordinates), 1, 2);
    ASSERT_TRUE(cation.has_value()) << cation.error().message;
    const auto openShell = BuildResponseReference(*cation, *basis, *reference, options);
    ASSERT_FALSE(openShell.has_value());
    EXPECT_EQ(openShell.error().id, refusal::kResponseReferenceOpenShell.id);
    EXPECT_EQ(openShell.error().message.rfind("paired response reference:", 0), 0u);

    qcx::scf::ScfGradientReference mismatched = *reference;
    mismatched.density(0, 0) += 1e-3;
    const auto inconsistent = BuildResponseReference(*molecule, *basis, mismatched, options);
    ASSERT_FALSE(inconsistent.has_value());
    EXPECT_EQ(inconsistent.error().code, qcx::ErrorCode::kInvalidArgument);
    EXPECT_EQ(inconsistent.error().message.rfind("paired response reference:", 0), 0u);
}

} // namespace
} // namespace qcx::properties
