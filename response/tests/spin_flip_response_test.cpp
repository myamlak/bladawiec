// The spin-flip Tamm-Dancoff operator (spin_flip_response.hpp) against a dense
// matrix assembled from the AO tensor, its counted work, its refusals, and the
// spin expectation value on states whose spin is known.

#include "h2o_sto3g.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/response/refusals.hpp"
#include "qcx/response/spin_flip_response.hpp"

#include <Eigen/Core>
#include <Eigen/QR>
#include <cmath>
#include <gtest/gtest.h>
#include <vector>

namespace qcx::response {
namespace {

constexpr Eigen::Index kBasis = 7; // Water in STO-3G.
constexpr Eigen::Index kAlpha = 5;
constexpr Eigen::Index kBeta = 3;

// Any orbitals serve an operator test; these are smooth, fixed and different
// for the two spins.
Eigen::MatrixXd Orbitals(double phase) {
    Eigen::MatrixXd matrix(kBasis, kBasis);

    for (Eigen::Index row = 0; row < kBasis; ++row)
    {
        for (Eigen::Index column = 0; column < kBasis; ++column)
        {
            matrix(row, column) = std::cos(phase + 1.3 * static_cast<double>(row * column) +
                                           0.7 * static_cast<double>(row));
        }
    }

    return Eigen::HouseholderQR<Eigen::MatrixXd>(matrix).householderQ();
}

Eigen::MatrixXd SymmetricBlock(Eigen::Index size, double phase) {
    Eigen::MatrixXd block(size, size);

    for (Eigen::Index row = 0; row < size; ++row)
    {
        for (Eigen::Index column = 0; column < size; ++column)
        {
            block(row, column) = 0.1 * std::cos(phase + static_cast<double>(row + column)) +
                                 (row == column ? phase + static_cast<double>(row) : 0.0);
        }
    }

    return block;
}

ResponseReference MakeReference() {
    ResponseReference reference;
    const Eigen::MatrixXd alpha = Orbitals(0.2);
    const Eigen::MatrixXd beta = Orbitals(0.9);
    reference.alpha.occupied = alpha.leftCols(kAlpha);
    reference.alpha.virtuals = alpha.rightCols(kBasis - kAlpha);
    reference.alpha.fockOcc = SymmetricBlock(kAlpha, -4.0);
    reference.alpha.fockVir = SymmetricBlock(kBasis - kAlpha, 1.0);
    SpinBlocks betaBlocks;
    betaBlocks.occupied = beta.leftCols(kBeta);
    betaBlocks.virtuals = beta.rightCols(kBasis - kBeta);
    betaBlocks.fockOcc = SymmetricBlock(kBeta, -3.0);
    betaBlocks.fockVir = SymmetricBlock(kBasis - kBeta, 0.5);
    reference.beta = betaBlocks;
    return reference;
}

RotationSpace MakeSpace(std::size_t frozenCore = 0) {
    RotationSpace space;
    space.coupling = SpinCoupling::kSpinFlip;
    space.occupiedAlpha = kAlpha;
    space.virtualAlpha = kBasis - kAlpha;
    space.occupiedBeta = kBeta;
    space.virtualBeta = kBasis - kBeta;
    space.frozenCore = frozenCore;
    return space;
}

DirectPairedResponseOptions ExactOptions() {
    DirectPairedResponseOptions options;
    options.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.useDensityScreening = false;
    options.usePerElementScreening = false;
    return options;
}

// (ij|ab) and (ia|jb) with i, j alpha occupied and a, b beta virtual.
struct DenseMatrices {
    Eigen::MatrixXd correct;
    Eigen::MatrixXd withCoulomb;
};

DenseMatrices Assemble(const ResponseReference& reference, double exchange) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    const auto eri = qcx::integrals::BuildEriTensorGeneral(*molecule, *basis);
    const Eigen::MatrixXd& o = reference.alpha.occupied;
    const Eigen::MatrixXd& v = reference.beta->virtuals;
    const Eigen::Index virtuals = v.cols();
    const Eigen::Index dimension = o.cols() * virtuals;
    DenseMatrices result{Eigen::MatrixXd::Zero(dimension, dimension),
                         Eigen::MatrixXd::Zero(dimension, dimension)};

    for (Eigen::Index j = 0; j < o.cols(); ++j)
    {
        for (Eigen::Index b = 0; b < virtuals; ++b)
        {
            const Eigen::MatrixXd density = o.col(j) * v.col(b).transpose();
            Eigen::MatrixXd k = Eigen::MatrixXd::Zero(kBasis, kBasis);
            Eigen::MatrixXd coulomb = Eigen::MatrixXd::Zero(kBasis, kBasis);

            for (std::size_t m = 0; m < 7; ++m)
            {
                for (std::size_t n = 0; n < 7; ++n)
                {
                    for (std::size_t l = 0; l < 7; ++l)
                    {
                        for (std::size_t s = 0; s < 7; ++s)
                        {
                            const double value =
                                density(static_cast<Eigen::Index>(l), static_cast<Eigen::Index>(s));
                            k(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n)) +=
                                (*eri)(m, l, n, s) * value;
                            coulomb(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(n)) +=
                                (*eri)(m, n, l, s) * value;
                        }
                    }
                }
            }

            const Eigen::MatrixXd exchangeBlock = o.transpose() * k * v;
            const Eigen::MatrixXd coulombBlock = o.transpose() * coulomb * v;

            for (Eigen::Index i = 0; i < o.cols(); ++i)
            {
                for (Eigen::Index a = 0; a < virtuals; ++a)
                {
                    const double oneElectron = (i == j ? reference.beta->fockVir(a, b) : 0.0) -
                                               (a == b ? reference.alpha.fockOcc(i, j) : 0.0);
                    const Eigen::Index row = i * virtuals + a;
                    const Eigen::Index column = j * virtuals + b;
                    result.correct(row, column) = oneElectron - exchange * exchangeBlock(i, a);
                    result.withCoulomb(row, column) =
                        result.correct(row, column) + coulombBlock(i, a);
                }
            }
        }
    }

    return result;
}

std::vector<std::vector<double>> UnitTrials(std::size_t dimension) {
    std::vector<std::vector<double>> trials(dimension, std::vector<double>(dimension, 0.0));

    for (std::size_t index = 0; index < dimension; ++index)
    {
        trials[index][index] = 1.0;
    }

    return trials;
}

TEST(SpinFlipResponseTest, TheActionIsTheDenseMatrixWithoutACoulombTerm) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    ResponseReference reference = MakeReference();
    reference.exchange.fullRange = 0.4;
    const auto op =
        SpinFlipResponse::Create(*molecule, *basis, reference, MakeSpace(), ExactOptions());
    ASSERT_TRUE(op.has_value()) << op.error().message;
    const std::size_t dimension = op->Space().Dimension();
    ASSERT_EQ(dimension, 20u);
    const auto trials = UnitTrials(dimension);
    std::vector<std::vector<double>> sigma(dimension);
    const auto work = op->ApplyMany(ResponseSymmetry::kTamm, trials, sigma);
    ASSERT_TRUE(work.has_value()) << work.error().message;
    EXPECT_EQ(work->builderCalls, 1u);
    EXPECT_EQ(work->densities, dimension);
    EXPECT_EQ(work->quartetPasses, 1u);
    EXPECT_EQ(work->kernelCalls, 0u);
    EXPECT_EQ(work->gridPasses, 0u);
    const DenseMatrices dense = Assemble(reference, 0.4);
    const auto diagonal = op->Diagonal(ResponseSymmetry::kTamm);
    ASSERT_TRUE(diagonal.has_value());
    double coulombDistance = 0.0;

    for (std::size_t column = 0; column < dimension; ++column)
    {
        const std::size_t i = column / 4;
        const std::size_t a = column % 4;
        EXPECT_DOUBLE_EQ(
            (*diagonal)[column],
            reference.beta->fockVir(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(a)) -
                reference.alpha.fockOcc(static_cast<Eigen::Index>(i),
                                        static_cast<Eigen::Index>(i)));

        for (std::size_t row = 0; row < dimension; ++row)
        {
            const auto r = static_cast<Eigen::Index>(row);
            const auto c = static_cast<Eigen::Index>(column);
            EXPECT_NEAR(sigma[column][row], dense.correct(r, c), 1e-11);
            coulombDistance =
                std::max(coulombDistance, std::abs(sigma[column][row] - dense.withCoulomb(r, c)));
        }
    }

    // The control: a Coulomb term in this block would be seen.
    EXPECT_GT(coulombDistance, 1e-2);
}

TEST(SpinFlipResponseTest, FrozenOrbitalsAndActiveListsSelectRowsOfTheSameMatrix) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    const ResponseReference reference = MakeReference();
    const DenseMatrices dense = Assemble(reference, 1.0);
    RotationSpace space = MakeSpace(1);
    space.irrep = 0;
    space.activeIndices = {0, 3, 7, 13};
    const auto op = SpinFlipResponse::Create(*molecule, *basis, reference, space, ExactOptions());
    ASSERT_TRUE(op.has_value()) << op.error().message;
    const auto trials = UnitTrials(4);
    std::vector<std::vector<double>> sigma(4);
    ASSERT_TRUE(op->ApplyMany(ResponseSymmetry::kTamm, trials, sigma).has_value());

    for (std::size_t column = 0; column < 4; ++column)
    {
        for (std::size_t row = 0; row < 4; ++row)
        {
            // One frozen orbital shifts every index by one row of four virtuals.
            EXPECT_NEAR(sigma[column][row],
                        dense.correct(static_cast<Eigen::Index>(4 + space.activeIndices[row]),
                                      static_cast<Eigen::Index>(4 + space.activeIndices[column])),
                        1e-11);
        }
    }
}

TEST(SpinFlipResponseTest, UnservedRequestsAreRefusedByName) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    ResponseReference pure = MakeReference();
    pure.exchange.fullRange = 0.0;
    const auto withoutExchange = SpinFlipResponse::Create(*molecule, *basis, pure, MakeSpace());
    ASSERT_FALSE(withoutExchange.has_value());
    EXPECT_EQ(withoutExchange.error().id, refusal::kSpinFlipPureFunctional.id);

    RotationSpace singlet = MakeSpace();
    singlet.coupling = SpinCoupling::kSinglet;
    const auto otherCoupling =
        SpinFlipResponse::Create(*molecule, *basis, MakeReference(), singlet);
    ASSERT_FALSE(otherCoupling.has_value());
    EXPECT_EQ(otherCoupling.error().id, refusal::kCombinationUnserved.id);

    RotationSpace blocked = MakeSpace();
    blocked.irrep = 1;
    const auto withoutList = SpinFlipResponse::Create(*molecule, *basis, MakeReference(), blocked);
    ASSERT_FALSE(withoutList.has_value());
    EXPECT_EQ(withoutList.error().id, refusal::kIrrepBlocking.id);

    const auto frozen = SpinFlipResponse::Create(*molecule, *basis, MakeReference(), MakeSpace(5));
    ASSERT_FALSE(frozen.has_value());
    EXPECT_EQ(frozen.error().code, qcx::ErrorCode::kInvalidArgument);

    const auto op = SpinFlipResponse::Create(*molecule, *basis, MakeReference(), MakeSpace());
    ASSERT_TRUE(op.has_value());
    const auto trials = UnitTrials(20);
    std::vector<std::vector<double>> sigma(20);

    for (const ResponseSymmetry symmetry : {ResponseSymmetry::kPlus, ResponseSymmetry::kMinus})
    {
        const auto applied = op->ApplyMany(symmetry, trials, sigma);
        ASSERT_FALSE(applied.has_value());
        EXPECT_EQ(applied.error().id, refusal::kSpinFlipTammDancoffOnly.id);
    }
}

TEST(SpinFlipResponseTest, TheSpinOfTwoElectronsInTwoOrbitalsIsExact) {
    // Reference: two alpha electrons in two orbitals. The four flipped states
    // are three singlets and the triplet with S_z = 0.
    const Eigen::MatrixXd overlap = Eigen::MatrixXd::Identity(2, 2);
    Eigen::MatrixXd triplet(2, 2);
    triplet << 1.0, 0.0, 0.0, 1.0;
    Eigen::MatrixXd openSinglet(2, 2);
    openSinglet << 1.0, 0.0, 0.0, -1.0;
    Eigen::MatrixXd closedShell(2, 2);
    closedShell << 0.0, 1.0, 0.0, 0.0;
    const auto two = SpinFlipSpinSquared(triplet, overlap, 2, 0);
    const auto zero = SpinFlipSpinSquared(openSinglet, overlap, 2, 0);
    const auto closed = SpinFlipSpinSquared(closedShell, overlap, 2, 0);
    ASSERT_TRUE(two.has_value() && zero.has_value() && closed.has_value());
    EXPECT_NEAR(*two, 2.0, 1e-14);
    EXPECT_NEAR(*zero, 0.0, 1e-14);
    EXPECT_NEAR(*closed, 0.0, 1e-14);
    EXPECT_FALSE(SpinFlipSpinSquared(Eigen::MatrixXd::Zero(2, 2), overlap, 2, 0).has_value());
    EXPECT_FALSE(SpinFlipSpinSquared(triplet, overlap, 1, 0).has_value());
}

} // namespace
} // namespace qcx::response
