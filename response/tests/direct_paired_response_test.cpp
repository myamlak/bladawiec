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
    ASSERT_FALSE(tamm.has_value());
    EXPECT_EQ(tamm.error().id, refusal::kCombinationUnserved.id);

    auto diagonal = built->Diagonal(ResponseSymmetry::kMinus);
    ASSERT_TRUE(diagonal.has_value()) << diagonal.error().message;

    auto diagonalTamm = built->Diagonal(ResponseSymmetry::kTamm);
    ASSERT_FALSE(diagonalTamm.has_value());
    EXPECT_EQ(diagonalTamm.error().id, refusal::kCombinationUnserved.id);

    // A frozen core, an irrep-restricted space without its list, a beta
    // reference on a closed-shell space and a missing beta reference on an
    // unrestricted space are refused by their own names.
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

    ResponseReference invalidLongRange = fixture.reference;
    invalidLongRange.exchange.longRange = 0.25;
    invalidLongRange.exchange.omega = 0.0;
    auto withInvalidLongRange =
        DirectPairedResponse::Create(*molecule, *basis, invalidLongRange, fixture.space);
    ASSERT_FALSE(withInvalidLongRange.has_value());
    EXPECT_EQ(withInvalidLongRange.error().code, qcx::ErrorCode::kInvalidArgument);

    ResponseReference negativeTotal = fixture.reference;
    negativeTotal.exchange = ExactExchangeSplit{0.25, -0.5, 0.33};
    auto withNegativeTotal =
        DirectPairedResponse::Create(*molecule, *basis, negativeTotal, fixture.space);
    ASSERT_FALSE(withNegativeTotal.has_value());
    EXPECT_EQ(withNegativeTotal.error().code, qcx::ErrorCode::kInvalidArgument);

    ResponseReference aboveOneTotal = fixture.reference;
    aboveOneTotal.exchange = ExactExchangeSplit{0.6, 0.6, 0.33};
    auto withAboveOneTotal =
        DirectPairedResponse::Create(*molecule, *basis, aboveOneTotal, fixture.space);
    ASSERT_FALSE(withAboveOneTotal.has_value());
    EXPECT_EQ(withAboveOneTotal.error().code, qcx::ErrorCode::kInvalidArgument);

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

TEST(DirectPairedResponseTest, RangeSeparatedActionMatchesTheDenseLimits) {
    const Fixture fixture = MakeFixture();
    ASSERT_TRUE(fixture.ok);
    const auto basis = qcx::testing::MakeSto3gBasis();
    const auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(basis.has_value() && molecule.has_value());

    const double fOcc = fixture.fockOcc(0, 0);
    const double fVir = fixture.fockVir(0, 0);
    const double ja = Eri(fixture.moEri, 0, 1, 0, 1);
    const double exchangeSelf = Eri(fixture.moEri, 0, 0, 1, 1);
    const double exchangeOther = Eri(fixture.moEri, 0, 1, 1, 0);

    ResponseReference longRange = fixture.reference;

    // omega -> infinity turns the erf kernel into the Coulomb kernel, so the
    // combined coefficient is fullRange + longRange and the zero full-range
    // case must not read the full-range fraction as a scaling factor.
    longRange.exchange = ExactExchangeSplit{0.0, 0.5, 1.0e4};
    RotationSpace tripletSpace = fixture.space;
    tripletSpace.coupling = SpinCoupling::kTriplet;
    auto erfOnly = DirectPairedResponse::Create(*molecule, *basis, longRange, fixture.space);
    ASSERT_TRUE(erfOnly.has_value()) << erfOnly.error().message;
    auto erfOnlyTriplet = DirectPairedResponse::Create(*molecule, *basis, longRange, tripletSpace);
    ASSERT_TRUE(erfOnlyTriplet.has_value()) << erfOnlyTriplet.error().message;

    std::vector<std::vector<double>> trials = {{1.0}};
    std::vector<std::vector<double>> sigma(1);
    auto plus = erfOnly->ApplyMany(ResponseSymmetry::kPlus, trials, sigma);
    ASSERT_TRUE(plus.has_value()) << plus.error().message;
    const double densePlus = fVir - fOcc + 4.0 * ja - 0.5 * (exchangeSelf + exchangeOther);
    EXPECT_NEAR(sigma[0][0], densePlus, 1e-7);

    auto tripletPlus = erfOnlyTriplet->ApplyMany(ResponseSymmetry::kPlus, trials, sigma);
    ASSERT_TRUE(tripletPlus.has_value()) << tripletPlus.error().message;
    const double denseTripletPlus = fVir - fOcc - 0.5 * (exchangeSelf + exchangeOther);
    EXPECT_NEAR(sigma[0][0], denseTripletPlus, 1e-7);

    auto minus = erfOnly->ApplyMany(ResponseSymmetry::kMinus, trials, sigma);
    ASSERT_TRUE(minus.has_value()) << minus.error().message;
    const double denseMinus = fVir - fOcc - 0.5 * exchangeSelf + 0.5 * exchangeOther;
    EXPECT_NEAR(sigma[0][0], denseMinus, 1e-7);

    ResponseReference unrestrictedReference = fixture.reference;
    unrestrictedReference.exchange = longRange.exchange;
    unrestrictedReference.beta = unrestrictedReference.alpha;
    RotationSpace unrestrictedSpace = fixture.space;
    unrestrictedSpace.coupling = SpinCoupling::kUnrestricted;
    unrestrictedSpace.occupiedBeta = 1;
    unrestrictedSpace.virtualBeta = 1;
    auto unrestricted =
        DirectPairedResponse::Create(*molecule, *basis, unrestrictedReference, unrestrictedSpace);
    ASSERT_TRUE(unrestricted.has_value()) << unrestricted.error().message;
    const std::vector<std::vector<double>> unrestrictedTrials = {{1.0, 0.0}, {0.0, 1.0}};
    std::vector<std::vector<double>> unrestrictedSigma(unrestrictedTrials.size());
    auto unrestrictedPlus =
        unrestricted->ApplyMany(ResponseSymmetry::kPlus, unrestrictedTrials, unrestrictedSigma);
    ASSERT_TRUE(unrestrictedPlus.has_value()) << unrestrictedPlus.error().message;
    const double denseDiag = fVir - fOcc + 2.0 * ja - 0.5 * (exchangeSelf + exchangeOther);
    EXPECT_NEAR(unrestrictedSigma[0][0], denseDiag, 1e-7);
    EXPECT_NEAR(unrestrictedSigma[0][1], 2.0 * ja, 1e-7);
    EXPECT_NEAR(unrestrictedSigma[1][0], 2.0 * ja, 1e-7);
    EXPECT_NEAR(unrestrictedSigma[1][1], denseDiag, 1e-7);
    auto unrestrictedMinus =
        unrestricted->ApplyMany(ResponseSymmetry::kMinus, unrestrictedTrials, unrestrictedSigma);
    ASSERT_TRUE(unrestrictedMinus.has_value()) << unrestrictedMinus.error().message;
    const double denseMinusDiag = fVir - fOcc - 0.5 * exchangeSelf + 0.5 * exchangeOther;
    EXPECT_NEAR(unrestrictedSigma[0][0], denseMinusDiag, 1e-7);
    EXPECT_DOUBLE_EQ(unrestrictedSigma[0][1], 0.0);
    EXPECT_DOUBLE_EQ(unrestrictedSigma[1][0], 0.0);
    EXPECT_NEAR(unrestrictedSigma[1][1], denseMinusDiag, 1e-7);

    // omega -> 0 leaves the full-range coefficient only.
    longRange.exchange = ExactExchangeSplit{0.5, 0.25, 1.0e-8};
    auto smallOmega = DirectPairedResponse::Create(*molecule, *basis, longRange, fixture.space);
    ASSERT_TRUE(smallOmega.has_value()) << smallOmega.error().message;
    auto smallPlus = smallOmega->ApplyMany(ResponseSymmetry::kPlus, trials, sigma);
    ASSERT_TRUE(smallPlus.has_value()) << smallPlus.error().message;
    const double denseSmallPlus = fVir - fOcc + 4.0 * ja - 0.5 * (exchangeSelf + exchangeOther);
    EXPECT_NEAR(sigma[0][0], denseSmallPlus, 1e-6);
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

} // namespace
} // namespace qcx::response
