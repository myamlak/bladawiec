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
double Eri(
    const std::vector<double>& mo, std::size_t p, std::size_t q, std::size_t r, std::size_t s) {
    constexpr std::size_t n = 2;
    return mo[((p * n + q) * n + r) * n + s];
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
    ASSERT_TRUE(minus.has_value()) << minus.error().message;

    auto tamm = built->ApplyMany(ResponseSymmetry::kTamm, trials, sigma);
    ASSERT_TRUE(tamm.has_value()) << tamm.error().message;

    auto diagonal = built->Diagonal(ResponseSymmetry::kMinus);
    ASSERT_TRUE(diagonal.has_value()) << diagonal.error().message;

    auto diagonalTamm = built->Diagonal(ResponseSymmetry::kTamm);
    ASSERT_TRUE(diagonalTamm.has_value()) << diagonalTamm.error().message;
    EXPECT_EQ(*diagonalTamm, *diagonal);

    auto unknown = built->ApplyMany(static_cast<ResponseSymmetry>(7), trials, sigma);
    ASSERT_FALSE(unknown.has_value());
    EXPECT_EQ(unknown.error().code, qcx::ErrorCode::kInvalidArgument);

    // A frozen core, an irrep-restricted space without its list, a beta
    // reference on a closed-shell space and a missing beta reference on an
    // unrestricted space are refused by their own names; a range-separated
    // exact-exchange split is served by the weighted kernel walk.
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

    // A range-separated exact-exchange split is served by the kernel walk:
    // the erf term is weighted by the split, not by a second full-range scalar.
    ResponseReference longRange = fixture.reference;
    longRange.exchange.fullRange = 0.0;
    longRange.exchange.longRange = 0.25;
    longRange.exchange.omega = 0.3;
    auto withLongRange = DirectPairedResponse::Create(*molecule, *basis, longRange, fixture.space);
    ASSERT_TRUE(withLongRange.has_value()) << withLongRange.error().message;
    EXPECT_DOUBLE_EQ(withLongRange->ExchangeFraction(), 0.0);
    std::vector<std::vector<double>> rangedSigma(1);
    auto ranged = withLongRange->ApplyMany(ResponseSymmetry::kTamm, trials, rangedSigma);
    ASSERT_TRUE(ranged.has_value()) << ranged.error().message;
    EXPECT_NE(ranged->jk.exchangeKernelFingerprint, 0u);

    ResponseReference pure = fixture.reference;
    pure.exchange.fullRange = 0.0;
    pure.exchange.longRange = 0.0;
    pure.exchange.omega = 0.0;
    auto withPure = DirectPairedResponse::Create(*molecule, *basis, pure, fixture.space);
    ASSERT_TRUE(withPure.has_value()) << withPure.error().message;
    std::vector<std::vector<double>> pureSigma(1);
    auto pureApplied = withPure->ApplyMany(ResponseSymmetry::kTamm, trials, pureSigma);
    ASSERT_TRUE(pureApplied.has_value()) << pureApplied.error().message;

    ResponseReference twiceRange = longRange;
    twiceRange.exchange.longRange = 0.5;
    auto withTwice = DirectPairedResponse::Create(*molecule, *basis, twiceRange, fixture.space);
    ASSERT_TRUE(withTwice.has_value()) << withTwice.error().message;
    std::vector<std::vector<double>> twiceSigma(1);
    auto twiceApplied = withTwice->ApplyMany(ResponseSymmetry::kTamm, trials, twiceSigma);
    ASSERT_TRUE(twiceApplied.has_value()) << twiceApplied.error().message;
    ASSERT_EQ(twiceSigma[0].size(), rangedSigma[0].size());

    for (std::size_t entry = 0; entry < rangedSigma[0].size(); ++entry)
    {
        EXPECT_NEAR(twiceSigma[0][entry] - pureSigma[0][entry],
                    2.0 * (rangedSigma[0][entry] - pureSigma[0][entry]),
                    1e-10);
    }

    ResponseReference badSum = fixture.reference;
    badSum.exchange.fullRange = 0.8;
    badSum.exchange.longRange = 0.3;
    badSum.exchange.omega = 0.3;
    auto badFraction = DirectPairedResponse::Create(*molecule, *basis, badSum, fixture.space);
    ASSERT_FALSE(badFraction.has_value());
    EXPECT_EQ(badFraction.error().code, qcx::ErrorCode::kInvalidArgument);

    ResponseReference betaOnClosedShell = fixture.reference;
    betaOnClosedShell.beta = fixture.reference.alpha;
    auto withBeta =
        DirectPairedResponse::Create(*molecule, *basis, betaOnClosedShell, fixture.space);
    ASSERT_FALSE(withBeta.has_value());
    EXPECT_EQ(withBeta.error().id, refusal::kCombinationUnserved.id);

    RotationSpace unrestrictedSpace = fixture.space;
    unrestrictedSpace.coupling = SpinCoupling::kUnrestricted;
    unrestrictedSpace.occupiedBeta = 1;
    unrestrictedSpace.virtualBeta = 1;
    auto withoutBeta =
        DirectPairedResponse::Create(*molecule, *basis, fixture.reference, unrestrictedSpace);
    ASSERT_FALSE(withoutBeta.has_value());
    EXPECT_EQ(withoutBeta.error().id, refusal::kCombinationUnserved.id);

    ResponseReference withBetaBlocks = fixture.reference;
    withBetaBlocks.beta = fixture.reference.alpha;
    RotationSpace emptyBetaSpace = unrestrictedSpace;
    emptyBetaSpace.occupiedBeta = 0;
    auto emptyBeta =
        DirectPairedResponse::Create(*molecule, *basis, withBetaBlocks, emptyBetaSpace);
    ASSERT_FALSE(emptyBeta.has_value());
    EXPECT_EQ(emptyBeta.error().id, refusal::kEmptyBetaBlock.id);

    RotationSpace fullBetaSpace = unrestrictedSpace;
    fullBetaSpace.virtualBeta = 0;
    auto fullBeta = DirectPairedResponse::Create(*molecule, *basis, withBetaBlocks, fullBetaSpace);
    ASSERT_FALSE(fullBeta.has_value());
    EXPECT_EQ(fullBeta.error().id, refusal::kEmptyBetaBlock.id);

    RotationSpace spinFlip = fixture.space;
    spinFlip.coupling = SpinCoupling::kSpinFlip;
    auto withSpinFlip =
        DirectPairedResponse::Create(*molecule, *basis, fixture.reference, spinFlip);
    ASSERT_FALSE(withSpinFlip.has_value());
    EXPECT_EQ(withSpinFlip.error().id, refusal::kCombinationUnserved.id);
}

TEST(DirectPairedResponseTest, MalformedBatchShapesAreRefused) {
    const Fixture fixture = MakeFixture();
    ASSERT_TRUE(fixture.ok);
    const auto basis = qcx::testing::MakeSto3gBasis();
    const auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(basis.has_value() && molecule.has_value());
    auto built = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, fixture.space);
    ASSERT_TRUE(built.has_value()) << built.error().message;

    const std::vector<std::vector<double>> goodTrials = {{1.0}};
    std::vector<std::vector<double>> emptySigma;
    auto missingOutput = built->ApplyMany(ResponseSymmetry::kPlus, goodTrials, emptySigma);
    ASSERT_FALSE(missingOutput.has_value());
    EXPECT_EQ(missingOutput.error().code, qcx::ErrorCode::kInvalidArgument);
    EXPECT_NE(missingOutput.error().message.find("one output per trial"), std::string::npos)
        << missingOutput.error().message;

    const std::vector<std::vector<double>> wrongDimension = {{1.0, 0.0}};
    std::vector<std::vector<double>> sigma(1);
    auto badTrial = built->ApplyMany(ResponseSymmetry::kPlus, wrongDimension, sigma);
    ASSERT_FALSE(badTrial.has_value());
    EXPECT_EQ(badTrial.error().code, qcx::ErrorCode::kInvalidArgument);
    EXPECT_NE(badTrial.error().message.find("does not hold the space dimension"), std::string::npos)
        << badTrial.error().message;
}

TEST(DirectPairedResponseTest, TheTripletAndMinusActionsMatchTheDenseOrbitalHessian) {
    const Fixture fixture = MakeFixture();
    ASSERT_TRUE(fixture.ok);
    const auto basis = qcx::testing::MakeSto3gBasis();
    const auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(basis.has_value() && molecule.has_value());

    RotationSpace tripletSpace = fixture.space;
    tripletSpace.coupling = SpinCoupling::kTriplet;
    auto triplet = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, tripletSpace);
    ASSERT_TRUE(triplet.has_value()) << triplet.error().message;

    auto singlet =
        DirectPairedResponse::Create(*molecule, *basis, fixture.reference, fixture.space);
    ASSERT_TRUE(singlet.has_value()) << singlet.error().message;

    const double fOcc = fixture.fockOcc(0, 0);
    const double fVir = fixture.fockVir(0, 0);
    const double ja = Eri(fixture.moEri, 0, 1, 0, 1);
    const double exchangeSelf = Eri(fixture.moEri, 0, 0, 1, 1);
    const double exchangeOther = Eri(fixture.moEri, 0, 1, 1, 0);

    const double denseTripletPlus = fVir - fOcc - exchangeSelf - exchangeOther;
    const double denseMinus = fVir - fOcc - exchangeSelf + exchangeOther;

    const std::vector<std::vector<double>> trials = {{1.0}};
    std::vector<std::vector<double>> sigma(1);

    auto stats = triplet->ApplyMany(ResponseSymmetry::kPlus, trials, sigma);
    ASSERT_TRUE(stats.has_value()) << stats.error().message;
    EXPECT_EQ(stats->builderCalls, 1u);
    EXPECT_EQ(stats->densities, 1u);
    EXPECT_EQ(stats->quartetPasses, 1u);
    EXPECT_EQ(stats->kernelCalls, 0u);
    EXPECT_NEAR(sigma[0][0], denseTripletPlus, 1e-12);

    auto minusSinglet = singlet->ApplyMany(ResponseSymmetry::kMinus, trials, sigma);
    ASSERT_TRUE(minusSinglet.has_value()) << minusSinglet.error().message;
    EXPECT_EQ(minusSinglet->builderCalls, 1u);
    EXPECT_EQ(minusSinglet->kernelCalls, 0u);
    EXPECT_NEAR(sigma[0][0], denseMinus, 1e-12);

    auto minusTriplet = triplet->ApplyMany(ResponseSymmetry::kMinus, trials, sigma);
    ASSERT_TRUE(minusTriplet.has_value()) << minusTriplet.error().message;
    EXPECT_NEAR(sigma[0][0], denseMinus, 1e-12);

    auto tripletDiagonal = triplet->Diagonal(ResponseSymmetry::kPlus);
    ASSERT_TRUE(tripletDiagonal.has_value());
    EXPECT_NEAR((*tripletDiagonal)[0], fVir - fOcc, 1e-14);
    auto minusDiagonal = singlet->Diagonal(ResponseSymmetry::kMinus);
    ASSERT_TRUE(minusDiagonal.has_value());
    EXPECT_NEAR((*minusDiagonal)[0], fVir - fOcc, 1e-14);

    (void)ja;
}

TEST(DirectPairedResponseTest, TheUnrestrictedActionMatchesTheDenseOrbitalHessian) {
    const Fixture fixture = MakeFixture();
    ASSERT_TRUE(fixture.ok);
    const auto basis = qcx::testing::MakeSto3gBasis();
    const auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(basis.has_value() && molecule.has_value());

    ResponseReference reference = fixture.reference;
    reference.beta = reference.alpha;
    RotationSpace space = fixture.space;
    space.coupling = SpinCoupling::kUnrestricted;
    space.occupiedBeta = 1;
    space.virtualBeta = 1;

    auto built = DirectPairedResponse::Create(*molecule, *basis, reference, space);
    ASSERT_TRUE(built.has_value()) << built.error().message;
    EXPECT_EQ(built->Space().Dimension(), 2u);

    const double fOcc = fixture.fockOcc(0, 0);
    const double fVir = fixture.fockVir(0, 0);
    const double ja = Eri(fixture.moEri, 0, 1, 0, 1);
    const double exchangeSelf = Eri(fixture.moEri, 0, 0, 1, 1);
    const double exchangeOther = Eri(fixture.moEri, 0, 1, 1, 0);

    // A + B for the two spin blocks of the one-pair H2 reference:
    //   diagonal: delta F + 2 (ia|jb) - (ij|ab) - (ib|ja);
    //   cross:    2 (ia|jb).
    Eigen::Matrix2d densePlus;
    densePlus << fVir - fOcc + 2.0 * ja - exchangeSelf - exchangeOther, 2.0 * ja, 2.0 * ja,
        fVir - fOcc + 2.0 * ja - exchangeSelf - exchangeOther;

    // A - B is spin-block diagonal with delta F - (ij|ab) + (ib|ja).
    Eigen::Matrix2d denseMinus = Eigen::Matrix2d::Zero();
    denseMinus(0, 0) = fVir - fOcc - exchangeSelf + exchangeOther;
    denseMinus(1, 1) = fVir - fOcc - exchangeSelf + exchangeOther;

    const std::vector<std::vector<double>> trials = {{1.0, 0.0}, {0.0, 1.0}, {0.6, -0.4}};
    std::vector<std::vector<double>> sigma(trials.size());

    auto statsPlus = built->ApplyMany(ResponseSymmetry::kPlus, trials, sigma);
    ASSERT_TRUE(statsPlus.has_value()) << statsPlus.error().message;
    EXPECT_EQ(statsPlus->builderCalls, 1u);
    EXPECT_EQ(statsPlus->densities, 9u);
    EXPECT_EQ(statsPlus->quartetPasses, 1u);
    EXPECT_EQ(statsPlus->kernelCalls, 0u);

    for (std::size_t column = 0; column < trials.size(); ++column)
    {
        const Eigen::Vector2d x(trials[column][0], trials[column][1]);
        const Eigen::Vector2d expected = densePlus * x;
        EXPECT_NEAR(sigma[column][0], expected(0), 1e-12);
        EXPECT_NEAR(sigma[column][1], expected(1), 1e-12);
    }

    auto statsMinus = built->ApplyMany(ResponseSymmetry::kMinus, trials, sigma);
    ASSERT_TRUE(statsMinus.has_value()) << statsMinus.error().message;
    EXPECT_EQ(statsMinus->builderCalls, 1u);
    EXPECT_EQ(statsMinus->densities, 6u);
    EXPECT_EQ(statsMinus->quartetPasses, 1u);
    EXPECT_EQ(statsMinus->kernelCalls, 0u);

    for (std::size_t column = 0; column < trials.size(); ++column)
    {
        const Eigen::Vector2d x(trials[column][0], trials[column][1]);
        const Eigen::Vector2d expected = denseMinus * x;
        EXPECT_NEAR(sigma[column][0], expected(0), 1e-12);
        EXPECT_NEAR(sigma[column][1], expected(1), 1e-12);
    }

    auto diagonal = built->Diagonal(ResponseSymmetry::kPlus);
    ASSERT_TRUE(diagonal.has_value());
    ASSERT_EQ(diagonal->size(), 2u);
    EXPECT_NEAR((*diagonal)[0], fVir - fOcc, 1e-14);
    EXPECT_NEAR((*diagonal)[1], fVir - fOcc, 1e-14);

    RotationSpace betaOnly = space;
    betaOnly.irrep = 0;
    betaOnly.activeIndices = {1};
    auto masked = DirectPairedResponse::Create(*molecule, *basis, reference, betaOnly);
    ASSERT_TRUE(masked.has_value()) << masked.error().message;
    const std::vector<std::vector<double>> betaTrial = {{1.0}};
    std::vector<std::vector<double>> betaSigma(1);
    ASSERT_TRUE(masked->ApplyMany(ResponseSymmetry::kPlus, betaTrial, betaSigma).has_value());
    EXPECT_NEAR(betaSigma[0][0], densePlus(1, 1), 1e-12);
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

TEST(DirectPairedResponseTest, TheTripletAndUnrestrictedKernelTermsMatchTheSpinPatterns) {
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

    ResponseReference closed = fixture.reference;
    closed.exchange.fullRange = fraction;
    auto kernel = grid::XcKernelMany::Create(
        *engine, 0.5 * fixture.density, 0.5 * fixture.density, grid::XcKernelSettings{-1.0});
    ASSERT_TRUE(kernel.has_value()) << kernel.error().message;

    auto singlet =
        DirectPairedResponse::Create(*molecule, *basis, closed, fixture.space, &(*kernel));
    ASSERT_TRUE(singlet.has_value()) << singlet.error().message;

    ResponseReference unrestrictedReference = closed;
    unrestrictedReference.beta = closed.alpha;
    RotationSpace unrestrictedSpace = fixture.space;
    unrestrictedSpace.coupling = SpinCoupling::kUnrestricted;
    unrestrictedSpace.occupiedBeta = 1;
    unrestrictedSpace.virtualBeta = 1;
    auto unrestricted = DirectPairedResponse::Create(
        *molecule, *basis, unrestrictedReference, unrestrictedSpace, &(*kernel));
    ASSERT_TRUE(unrestricted.has_value()) << unrestricted.error().message;

    RotationSpace tripletSpace = fixture.space;
    tripletSpace.coupling = SpinCoupling::kTriplet;
    auto triplet =
        DirectPairedResponse::Create(*molecule, *basis, closed, tripletSpace, &(*kernel));
    ASSERT_TRUE(triplet.has_value()) << triplet.error().message;

    const std::vector<std::vector<double>> singletTrials = {{1.0}};
    std::vector<std::vector<double>> singletSigma(1);
    ASSERT_TRUE(
        singlet->ApplyMany(ResponseSymmetry::kPlus, singletTrials, singletSigma).has_value());
    const std::vector<std::vector<double>> unrestrictedTrials = {{1.0, 1.0}, {1.0, -1.0}};
    std::vector<std::vector<double>> unrestrictedSigma(2);
    ASSERT_TRUE(
        unrestricted->ApplyMany(ResponseSymmetry::kPlus, unrestrictedTrials, unrestrictedSigma)
            .has_value());
    const std::vector<std::vector<double>> tripletTrials = {{1.0}};
    std::vector<std::vector<double>> tripletSigma(1);
    ASSERT_TRUE(
        triplet->ApplyMany(ResponseSymmetry::kPlus, tripletTrials, tripletSigma).has_value());

    EXPECT_NEAR(unrestrictedSigma[0][0], singletSigma[0][0], 1e-10);
    EXPECT_NEAR(unrestrictedSigma[0][1], singletSigma[0][0], 1e-10);
    EXPECT_NEAR(
        tripletSigma[0][0], 0.5 * (unrestrictedSigma[1][0] - unrestrictedSigma[1][1]), 1e-10);

    auto bareSinglet = DirectPairedResponse::Create(*molecule, *basis, closed, fixture.space);
    ASSERT_TRUE(bareSinglet.has_value()) << bareSinglet.error().message;
    std::vector<std::vector<double>> bareSigma(1);
    ASSERT_TRUE(
        bareSinglet->ApplyMany(ResponseSymmetry::kPlus, singletTrials, bareSigma).has_value());
    EXPECT_GT(std::abs(singletSigma[0][0] - bareSigma[0][0]), 1e-5);
}

TEST(DirectPairedResponseTest, TheTammActionMatchesTheDenseMoMatrixOnH2) {
    const Fixture fixture = MakeFixture();
    ASSERT_TRUE(fixture.ok);
    const auto basis = qcx::testing::MakeSto3gBasis();
    const auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(basis.has_value() && molecule.has_value());

    auto singlet =
        DirectPairedResponse::Create(*molecule, *basis, fixture.reference, fixture.space);
    ASSERT_TRUE(singlet.has_value()) << singlet.error().message;
    RotationSpace tripletSpace = fixture.space;
    tripletSpace.coupling = SpinCoupling::kTriplet;
    auto triplet = DirectPairedResponse::Create(*molecule, *basis, fixture.reference, tripletSpace);
    ASSERT_TRUE(triplet.has_value()) << triplet.error().message;
    ResponseReference unrestrictedReference = fixture.reference;
    unrestrictedReference.beta = unrestrictedReference.alpha;
    RotationSpace unrestrictedSpace = fixture.space;
    unrestrictedSpace.coupling = SpinCoupling::kUnrestricted;
    unrestrictedSpace.occupiedBeta = 1;
    unrestrictedSpace.virtualBeta = 1;
    auto unrestricted =
        DirectPairedResponse::Create(*molecule, *basis, unrestrictedReference, unrestrictedSpace);
    ASSERT_TRUE(unrestricted.has_value()) << unrestricted.error().message;

    const double fOcc = fixture.fockOcc(0, 0);
    const double fVir = fixture.fockVir(0, 0);
    const double ja = Eri(fixture.moEri, 0, 1, 0, 1);
    const double exchangeSelf = Eri(fixture.moEri, 0, 0, 1, 1);

    // A for one occupied-virtual pair: singlet F_vv - F_oo + 2(ia|jb) -
    // (ij|ab); triplet F_vv - F_oo - (ij|ab); unrestricted diagonal
    // F_vv - F_oo + (ia|jb) - (ij|ab), cross (ia|jb).
    Eigen::Matrix2d denseUnrestricted;
    denseUnrestricted << fVir - fOcc + ja - exchangeSelf, ja, ja, fVir - fOcc + ja - exchangeSelf;

    const std::vector<std::vector<double>> oneTrial = {{1.0}};
    const std::vector<std::vector<double>> twoTrials = {{1.0, 0.0}, {0.4, -0.7}};
    std::vector<std::vector<double>> sigmaOne(1);
    std::vector<std::vector<double>> sigmaTwo(2);

    auto singletStats = singlet->ApplyMany(ResponseSymmetry::kTamm, oneTrial, sigmaOne);
    ASSERT_TRUE(singletStats.has_value()) << singletStats.error().message;
    EXPECT_EQ(singletStats->builderCalls, 1u);
    EXPECT_EQ(singletStats->densities, 1u);
    EXPECT_EQ(singletStats->quartetPasses, 1u);
    EXPECT_EQ(singletStats->kernelCalls, 0u);
    EXPECT_NEAR(sigmaOne[0][0], fVir - fOcc + 2.0 * ja - exchangeSelf, 1e-12);

    auto tripletStats = triplet->ApplyMany(ResponseSymmetry::kTamm, oneTrial, sigmaOne);
    ASSERT_TRUE(tripletStats.has_value()) << tripletStats.error().message;
    EXPECT_EQ(tripletStats->builderCalls, 1u);
    EXPECT_EQ(tripletStats->densities, 1u);
    EXPECT_NEAR(sigmaOne[0][0], fVir - fOcc - exchangeSelf, 1e-12);

    auto unrestrictedStats = unrestricted->ApplyMany(ResponseSymmetry::kTamm, twoTrials, sigmaTwo);
    ASSERT_TRUE(unrestrictedStats.has_value()) << unrestrictedStats.error().message;
    EXPECT_EQ(unrestrictedStats->builderCalls, 1u);
    EXPECT_EQ(unrestrictedStats->densities, 6u);
    EXPECT_EQ(unrestrictedStats->quartetPasses, 1u);

    for (std::size_t column = 0; column < twoTrials.size(); ++column)
    {
        const Eigen::Vector2d x(twoTrials[column][0], twoTrials[column][1]);
        const Eigen::Vector2d expected = denseUnrestricted * x;
        EXPECT_NEAR(sigmaTwo[column][0], expected(0), 1e-12);
        EXPECT_NEAR(sigmaTwo[column][1], expected(1), 1e-12);
    }

    auto diagonal = singlet->Diagonal(ResponseSymmetry::kTamm);
    ASSERT_TRUE(diagonal.has_value());
    EXPECT_NEAR((*diagonal)[0], fVir - fOcc, 1e-14);
}

TEST(DirectPairedResponseTest, TheTammActionIsHalfTheSumOfPlusAndMinus) {
    Fixture fixture = MakeFixture();
    ASSERT_TRUE(fixture.ok);
    const auto basis = qcx::testing::MakeSto3gBasis();
    const auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(basis.has_value() && molecule.has_value());

    RotationSpace singletSpace = fixture.space;
    RotationSpace tripletSpace = fixture.space;
    tripletSpace.coupling = SpinCoupling::kTriplet;
    RotationSpace unrestrictedSpace = fixture.space;
    unrestrictedSpace.coupling = SpinCoupling::kUnrestricted;
    unrestrictedSpace.occupiedBeta = 1;
    unrestrictedSpace.virtualBeta = 1;

    for (const double exchangeFraction : {1.0, 0.0, 0.25})
    {
        ResponseReference reference = fixture.reference;
        reference.exchange.fullRange = exchangeFraction;
        ResponseReference betaReference = reference;
        betaReference.beta = betaReference.alpha;

        const std::vector<std::pair<ResponseReference*, RotationSpace*>> cases = {
            {&reference, &singletSpace},
            {&reference, &tripletSpace},
            {&betaReference, &unrestrictedSpace}};

        for (const auto& [referencePointer, spacePointer] : cases)
        {
            const bool unrestrictedCase = spacePointer->coupling == SpinCoupling::kUnrestricted;
            const std::vector<std::vector<double>> batch =
                unrestrictedCase ? std::vector<std::vector<double>>{{1.0, 0.0}, {0.3, 0.6}}
                                 : std::vector<std::vector<double>>{{1.0}, {0.3}};

            auto op =
                DirectPairedResponse::Create(*molecule, *basis, *referencePointer, *spacePointer);
            ASSERT_TRUE(op.has_value()) << op.error().message;

            std::vector<std::vector<double>> plus(batch.size());
            std::vector<std::vector<double>> minus(batch.size());
            std::vector<std::vector<double>> tamm(batch.size());
            ASSERT_TRUE(op->ApplyMany(ResponseSymmetry::kPlus, batch, plus).has_value());
            ASSERT_TRUE(op->ApplyMany(ResponseSymmetry::kMinus, batch, minus).has_value());
            auto stats = op->ApplyMany(ResponseSymmetry::kTamm, batch, tamm);
            ASSERT_TRUE(stats.has_value()) << stats.error().message;

            // One request per trial for a closed-shell Tamm action (except a
            // pure-functional triplet, whose action has no two-electron
            // request), three for an unrestricted one with exchange: every
            // non-empty batch fits one builder call.
            const std::size_t requestsPerTrial =
                unrestrictedCase
                    ? (exchangeFraction > 0.0 ? 3u : 1u)
                    : (spacePointer->coupling == SpinCoupling::kTriplet && exchangeFraction == 0.0
                           ? 0u
                           : 1u);
            EXPECT_EQ(stats->builderCalls, requestsPerTrial > 0 ? 1u : 0u);
            EXPECT_EQ(stats->densities, batch.size() * requestsPerTrial);

            for (std::size_t column = 0; column < batch.size(); ++column)
            {
                for (std::size_t entry = 0; entry < spacePointer->Dimension(); ++entry)
                {
                    EXPECT_NEAR(tamm[column][entry],
                                0.5 * (plus[column][entry] + minus[column][entry]),
                                1e-12);
                }
            }
        }
    }
}

TEST(DirectPairedResponseTest, TheTammKernelTermsMatchTheHalfSumIdentity) {
    Fixture fixture = MakeFixture();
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
    auto kernel = grid::XcKernelMany::Create(
        *engine, 0.5 * fixture.density, 0.5 * fixture.density, grid::XcKernelSettings{-1.0});
    ASSERT_TRUE(kernel.has_value()) << kernel.error().message;

    ResponseReference closed = fixture.reference;
    closed.exchange.fullRange = fraction;
    ResponseReference unrestrictedReference = closed;
    unrestrictedReference.beta = closed.alpha;
    RotationSpace singletSpace = fixture.space;
    RotationSpace tripletSpace = fixture.space;
    tripletSpace.coupling = SpinCoupling::kTriplet;
    RotationSpace unrestrictedSpace = fixture.space;
    unrestrictedSpace.coupling = SpinCoupling::kUnrestricted;
    unrestrictedSpace.occupiedBeta = 1;
    unrestrictedSpace.virtualBeta = 1;

    const std::vector<std::pair<ResponseReference*, RotationSpace*>> cases = {
        {&closed, &singletSpace},
        {&closed, &tripletSpace},
        {&unrestrictedReference, &unrestrictedSpace}};

    for (const auto& [referencePointer, spacePointer] : cases)
    {
        auto op = DirectPairedResponse::Create(
            *molecule, *basis, *referencePointer, *spacePointer, &*kernel);
        ASSERT_TRUE(op.has_value()) << op.error().message;
        const bool unrestrictedCase = spacePointer->coupling == SpinCoupling::kUnrestricted;
        const std::vector<std::vector<double>> batch =
            unrestrictedCase ? std::vector<std::vector<double>>{{1.0, 0.0}, {0.2, -0.5}}
                             : std::vector<std::vector<double>>{{1.0}, {0.2}};
        std::vector<std::vector<double>> plus(batch.size());
        std::vector<std::vector<double>> minus(batch.size());
        std::vector<std::vector<double>> tamm(batch.size());
        ASSERT_TRUE(op->ApplyMany(ResponseSymmetry::kPlus, batch, plus).has_value());
        ASSERT_TRUE(op->ApplyMany(ResponseSymmetry::kMinus, batch, minus).has_value());
        auto stats = op->ApplyMany(ResponseSymmetry::kTamm, batch, tamm);
        ASSERT_TRUE(stats.has_value()) << stats.error().message;
        EXPECT_EQ(stats->kernelCalls, 1u);
        EXPECT_GE(stats->gridPasses, 1u);

        for (std::size_t column = 0; column < batch.size(); ++column)
        {
            for (std::size_t entry = 0; entry < spacePointer->Dimension(); ++entry)
            {
                EXPECT_NEAR(
                    tamm[column][entry], 0.5 * (plus[column][entry] + minus[column][entry]), 1e-10)
                    << "column " << column << " entry " << entry;
            }
        }

        // The kernel term is present in the Tamm action: dropping it moves
        // the action.
        auto bare =
            DirectPairedResponse::Create(*molecule, *basis, *referencePointer, *spacePointer);
        ASSERT_TRUE(bare.has_value()) << bare.error().message;
        std::vector<std::vector<double>> bareTamm(batch.size());
        ASSERT_TRUE(bare->ApplyMany(ResponseSymmetry::kTamm, batch, bareTamm).has_value());
        double difference = 0.0;

        for (std::size_t column = 0; column < batch.size(); ++column)
        {
            for (std::size_t entry = 0; entry < spacePointer->Dimension(); ++entry)
            {
                difference =
                    std::max(difference, std::abs(tamm[column][entry] - bareTamm[column][entry]));
            }
        }

        EXPECT_GT(difference, 1e-5);
    }
}

} // namespace
} // namespace qcx::response
