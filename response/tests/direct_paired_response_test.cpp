// The direct paired response operator's tests (direct_paired_response.hpp):
// the closed-shell (A + B) action against the dense orbital-rotation Hessian
// assembled from the same SCF reference's MO integrals and Fock blocks, the
// diagonal preconditioner, the batch counters, and the named refusals.

#include "h2_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_action.hpp"
#include "qcx/grid/xc_kernel_many.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/refusals.hpp"
#include "qcx/response/response_operator.hpp"
#include "qcx/scf/rhf.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <vector>

namespace qcx::response {
namespace {

// The MO-basis two-electron tensor (pq|rs) = sum C C C C (mu nu|lam sig),
// chemists' notation, occupied orbitals first. H2/STO-3G: n = 2.
std::vector<double> MoEri(const qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>& eri,
                          const Eigen::MatrixXd& coefficients) {
    const std::size_t n = static_cast<std::size_t>(coefficients.rows());
    std::vector<double> mo(n * n * n * n, 0.0);

    for (std::size_t p = 0; p < n; ++p)
    {
        for (std::size_t q = 0; q < n; ++q)
        {
            for (std::size_t r = 0; r < n; ++r)
            {
                for (std::size_t s = 0; s < n; ++s)
                {
                    double value = 0.0;

                    for (std::size_t mu = 0; mu < n; ++mu)
                    {
                        for (std::size_t nu = 0; nu < n; ++nu)
                        {
                            for (std::size_t lambda = 0; lambda < n; ++lambda)
                            {
                                for (std::size_t sigma = 0; sigma < n; ++sigma)
                                {
                                    value +=
                                        coefficients(static_cast<int>(mu), static_cast<int>(p)) *
                                        coefficients(static_cast<int>(nu), static_cast<int>(q)) *
                                        coefficients(static_cast<int>(lambda),
                                                     static_cast<int>(r)) *
                                        coefficients(static_cast<int>(sigma), static_cast<int>(s)) *
                                        eri(mu, nu, lambda, sigma);
                                }
                            }
                        }
                    }

                    mo[((p * n + q) * n + r) * n + s] = value;
                }
            }
        }
    }

    return mo;
}

// The Fock matrix H + J[D] - 1/2 K[D] of the spin-summed density D, built by
// hand from the AO tensor.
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

struct Fixture {
    Eigen::MatrixXd occupied; ///< C_occ, 2 x 1.
    Eigen::MatrixXd virtuals; ///< C_vir, 2 x 1.
    Eigen::MatrixXd fockOcc; ///< F_oo, 1 x 1.
    Eigen::MatrixXd fockVir; ///< F_vv, 1 x 1.
    Eigen::MatrixXd density; ///< 2 C_occ C_occ^T.
    Eigen::MatrixXd core;
    std::vector<double> moEri;
    ResponseReference reference;
    RotationSpace space;
    bool ok = false;
};

Fixture MakeFixture() {
    Fixture fixture;
    const auto basis = qcx::testing::MakeSto3gBasis();
    const auto molecule = qcx::testing::MakeH2Sto3g();

    if (!basis.has_value() || !molecule.has_value())
    {
        return fixture;
    }

    const auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    const auto kinetic = qcx::integrals::BuildKineticMatrix(*molecule, *basis);
    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(*molecule, *basis);
    const auto eri = qcx::integrals::BuildEriTensor(*molecule, *basis);

    if (!overlap.has_value() || !kinetic.has_value() || !nuclear.has_value() || !eri.has_value())
    {
        return fixture;
    }

    const Eigen::MatrixXd overlapMatrix = qcx::testing::ToMatrix(*overlap);
    fixture.core = qcx::testing::ToMatrix(*kinetic) + qcx::testing::ToMatrix(*nuclear);

    const auto scf = qcx::scf::RunRhfScf(*molecule, overlapMatrix, fixture.core, *eri);

    if (!scf.has_value() || !scf->converged)
    {
        return fixture;
    }

    const Eigen::MatrixXd& coefficients = scf->coefficients;
    fixture.occupied = coefficients.leftCols(1);
    fixture.virtuals = coefficients.rightCols(1);
    fixture.density = 2.0 * fixture.occupied * fixture.occupied.transpose();

    const Eigen::MatrixXd fock = ReferenceFock(fixture.core, *eri, fixture.density);
    fixture.fockOcc = fixture.occupied.transpose() * fock * fixture.occupied;
    fixture.fockVir = fixture.virtuals.transpose() * fock * fixture.virtuals;
    fixture.moEri = MoEri(*eri, coefficients);

    fixture.reference.alpha.occupied = fixture.occupied;
    fixture.reference.alpha.virtuals = fixture.virtuals;
    fixture.reference.alpha.fockOcc = fixture.fockOcc;
    fixture.reference.alpha.fockVir = fixture.fockVir;
    fixture.reference.densityAlpha = 0.5 * fixture.density;
    fixture.reference.densityBeta = 0.5 * fixture.density;
    fixture.reference.exchange.fullRange = 1.0;
    fixture.space.occupiedAlpha = 1;
    fixture.space.virtualAlpha = 1;
    fixture.space.coupling = SpinCoupling::kSinglet;
    fixture.ok = true;
    return fixture;
}

// One MO integral (pq|rs) from the flattened MO tensor.
// NOLINTBEGIN(bugprone-easily-swappable-parameters): the four MO indices are (p, q, r, s).
double Eri(const std::vector<double>& mo, int p, int q, int r, int s) {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    std::size_t index = static_cast<std::size_t>(p);
    index = index * 2 + static_cast<std::size_t>(q);
    index = index * 2 + static_cast<std::size_t>(r);
    index = index * 2 + static_cast<std::size_t>(s);
    return mo[index];
}

TEST(DirectPairedResponseTest, TheClosedShellPlusActionMatchesTheDenseOrbitalHessian) {
    const Fixture fixture = MakeFixture();
    ASSERT_TRUE(fixture.ok);

    const auto basis = qcx::testing::MakeSto3gBasis();
    const auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(basis.has_value() && molecule.has_value());

    auto built = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, fixture.space);
    ASSERT_TRUE(built.has_value()) << built.error().message;
    EXPECT_EQ(built->Space().Dimension(), 1u);
    EXPECT_EQ(built->NumBasisFunctions(), 2u);
    EXPECT_EQ(built->ExchangeFraction(), 1.0);

    // (A + B) for the one occupied-virtual pair of H2/STO-3G:
    //   delta_ij F_ab - delta_ab F_ij + 4 (ia|jb) - [(ij|ab) + (ib|ja)].
    const double fOcc = fixture.fockOcc(0, 0);
    const double fVir = fixture.fockVir(0, 0);
    const double dense = fVir - fOcc + 4.0 * Eri(fixture.moEri, 0, 1, 0, 1) -
                         Eri(fixture.moEri, 0, 0, 1, 1) - Eri(fixture.moEri, 0, 1, 1, 0);

    std::vector<std::vector<double>> trials = {{1.0}, {0.5}};
    std::vector<std::vector<double>> sigma(trials.size());
    auto stats = built->ApplyMany(ResponseSymmetry::kPlus, trials, sigma);
    ASSERT_TRUE(stats.has_value()) << stats.error().message;
    EXPECT_EQ(stats->builderCalls, 1u);
    EXPECT_EQ(stats->densities, 2u);
    EXPECT_EQ(stats->quartetPasses, 1u);
    EXPECT_EQ(stats->kernelCalls, 0u);
    EXPECT_EQ(stats->gridPasses, 0u);

    EXPECT_NEAR(sigma[0][0], dense, 1e-12);
    EXPECT_NEAR(sigma[1][0], 0.5 * dense, 1e-12);

    auto diagonal = built->Diagonal(ResponseSymmetry::kPlus);
    ASSERT_TRUE(diagonal.has_value()) << diagonal.error().message;
    ASSERT_EQ(diagonal->size(), 1u);
    EXPECT_NEAR((*diagonal)[0], fVir - fOcc, 1e-14);
}

TEST(DirectPairedResponseTest, TheUnservedCombinationsAreRefusedByName) {
    const Fixture fixture = MakeFixture();
    ASSERT_TRUE(fixture.ok);
    const auto basis = qcx::testing::MakeSto3gBasis();
    const auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(basis.has_value() && molecule.has_value());

    auto built = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, fixture.space);
    ASSERT_TRUE(built.has_value()) << built.error().message;

    const std::vector<std::vector<double>> trials = {{1.0}};
    std::vector<std::vector<double>> sigma(1);
    auto minus = built->ApplyMany(ResponseSymmetry::kMinus, trials, sigma);
    ASSERT_FALSE(minus.has_value());
    EXPECT_EQ(minus.error().id, refusal::kCombinationUnserved.id);

    auto tamm = built->ApplyMany(ResponseSymmetry::kTamm, trials, sigma);
    ASSERT_FALSE(tamm.has_value());
    EXPECT_EQ(tamm.error().id, refusal::kCombinationUnserved.id);

    auto diagonal = built->Diagonal(ResponseSymmetry::kMinus);
    ASSERT_FALSE(diagonal.has_value());
    EXPECT_EQ(diagonal.error().id, refusal::kCombinationUnserved.id);

    // A frozen core, an irrep-restricted space and a long-range exchange split
    // are refused by their own names.
    RotationSpace frozen = fixture.space;
    frozen.frozenCore = 1;
    auto withFrozen = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, frozen);
    ASSERT_FALSE(withFrozen.has_value());
    EXPECT_EQ(withFrozen.error().id, refusal::kFrozenCoreInCphf.id);

    RotationSpace irrep = fixture.space;
    irrep.irrep = 0;
    auto withIrrep = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, irrep);
    ASSERT_FALSE(withIrrep.has_value());
    EXPECT_EQ(withIrrep.error().id, refusal::kIrrepBlocking.id);

    ResponseReference longRange = fixture.reference;
    longRange.exchange.longRange = 0.25;
    longRange.exchange.omega = 0.3;
    auto withLongRange = DirectPairedResponse::Create(*molecule, *basis, longRange, fixture.space);
    ASSERT_FALSE(withLongRange.has_value());
    EXPECT_EQ(withLongRange.error().id, refusal::kRangeSeparatedExchangeUnserved.id);

    ResponseReference tripletReference = fixture.reference;
    tripletReference.beta = fixture.reference.alpha;
    auto withBeta =
        DirectPairedResponse::Create(*molecule, *basis, tripletReference, fixture.space);
    ASSERT_FALSE(withBeta.has_value());
    EXPECT_EQ(withBeta.error().id, refusal::kCombinationUnserved.id);

    RotationSpace triplet = fixture.space;
    triplet.coupling = SpinCoupling::kTriplet;
    auto withTriplet = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, triplet);
    ASSERT_FALSE(withTriplet.has_value());
    EXPECT_EQ(withTriplet.error().id, refusal::kCombinationUnserved.id);
}

TEST(DirectPairedResponseTest, AnIrrepRestrictedSpaceActsThroughItsActiveList) {
    const Fixture fixture = MakeFixture();
    ASSERT_TRUE(fixture.ok);
    const auto basis = qcx::testing::MakeSto3gBasis();
    const auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(basis.has_value() && molecule.has_value());

    auto full = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, fixture.space);
    ASSERT_TRUE(full.has_value()) << full.error().message;

    RotationSpace restricted = fixture.space;
    restricted.irrep = 0;
    restricted.activeIndices = {0};
    auto masked = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, restricted);
    ASSERT_TRUE(masked.has_value()) << masked.error().message;
    EXPECT_EQ(masked->Space().Dimension(), 1u);

    const std::vector<std::vector<double>> trials = {{1.0}};
    std::vector<std::vector<double>> fullSigma(1);
    std::vector<std::vector<double>> maskedSigma(1);
    ASSERT_TRUE(full->ApplyMany(ResponseSymmetry::kPlus, trials, fullSigma).has_value());
    ASSERT_TRUE(masked->ApplyMany(ResponseSymmetry::kPlus, trials, maskedSigma).has_value());
    EXPECT_EQ(maskedSigma[0], fullSigma[0]);

    auto fullDiagonal = full->Diagonal(ResponseSymmetry::kPlus);
    auto maskedDiagonal = masked->Diagonal(ResponseSymmetry::kPlus);
    ASSERT_TRUE(fullDiagonal.has_value() && maskedDiagonal.has_value());
    EXPECT_EQ(*maskedDiagonal, *fullDiagonal);

    RotationSpace outside = fixture.space;
    outside.activeIndices = {7};
    auto refusedOutside =
        DirectPairedResponse::Create(*molecule, *basis, fixture.reference, outside);
    ASSERT_FALSE(refusedOutside.has_value());
    EXPECT_EQ(refusedOutside.error().code, qcx::ErrorCode::kInvalidArgument);
}

TEST(DirectPairedResponseTest, TheKernelTermMatchesTheKohnShamOrbitalHessian) {
    const Fixture fixture = MakeFixture();
    ASSERT_TRUE(fixture.ok);
    const auto basis = qcx::testing::MakeSto3gBasis();
    const auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(basis.has_value() && molecule.has_value());

    grid::XcGridSettings settings;
    settings.radialPoints = 20;
    settings.angularPoints = 50;
    settings.blockTarget = 256;
    auto engine = grid::XcGridEngine::Create(*molecule, *basis, "pbe", settings);
    ASSERT_TRUE(engine.has_value()) << engine.error().message;
    const double fraction = engine->Functional().ExchangeFraction();

    ResponseReference reference = fixture.reference;
    reference.exchange.fullRange = fraction;
    auto kernel = grid::XcKernelMany::Create(
        *engine, 0.5 * fixture.density, 0.5 * fixture.density, grid::XcKernelSettings{-1.0});
    ASSERT_TRUE(kernel.has_value()) << kernel.error().message;
    auto paired =
        DirectPairedResponse::Create(*molecule, *basis, reference, fixture.space, &(*kernel));
    ASSERT_TRUE(paired.has_value()) << paired.error().message;

    Eigen::MatrixXd coefficients(2, 2);
    coefficients << fixture.occupied, fixture.virtuals;
    auto moAction = grid::XcKernelAction::Create(engine->Grid().Blocks(),
                                                 engine->Evaluator(),
                                                 engine->Functional(),
                                                 engine->ShellEnvelopes(),
                                                 coefficients,
                                                 fixture.density,
                                                 1,
                                                 1,
                                                 grid::XcKernelSettings{-1.0});
    ASSERT_TRUE(moAction.has_value()) << moAction.error().message;
    auto sharedAction = std::make_shared<grid::XcKernelAction>(std::move(*moAction));

    const ResponseLayout layout{1, 1};
    const std::vector<double> energies = {fixture.fockOcc(0, 0), fixture.fockVir(0, 0)};
    const OrbitalEnergies orbitalEnergies{energies};
    const MoTwoElectronTensor moTwoElectron{fixture.moEri};
    auto oldOperator = OrbitalHessianOperator::Create(
        layout,
        orbitalEnergies,
        moTwoElectron,
        fraction,
        [sharedAction](std::span<const double> trial, std::span<double> result) {
            return sharedAction->Apply(trial, result);
        });
    ASSERT_TRUE(oldOperator.has_value()) << oldOperator.error().message;

    const std::vector<double> x = {1.0};
    std::vector<double> oldResult(1, 0.0);
    ASSERT_TRUE(oldOperator->Apply(x, oldResult).has_value());

    const std::vector<std::vector<double>> trials = {{1.0}};
    std::vector<std::vector<double>> sigma(1);
    auto stats = paired->ApplyMany(ResponseSymmetry::kPlus, trials, sigma);
    ASSERT_TRUE(stats.has_value()) << stats.error().message;
    EXPECT_EQ(stats->kernelCalls, 1u);
    EXPECT_GE(stats->gridPasses, 1u);
    EXPECT_NEAR(sigma[0][0], oldResult[0], 1e-10);
}

} // namespace
} // namespace qcx::response
