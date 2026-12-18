// The two-electron second-derivative walk's tests (two_electron.hpp):
// ComputeTwoElectronPairHessian returns the Coulomb and exchange Hessians of
// a density-pair list at fixed densities, with the pair's energies. The
// checks, in the order the surface's acceptance rests on them:
//
//  - the Hessians against the CENTRAL FINITE DIFFERENCE of
//    ComputeTwoElectronPairSkeletonGradient - the first-derivative pair walk's
//    own output, on the same pair list, so the second derivative is checked
//    against the entry it differentiates;
//  - the closed-shell pair (D, D, 1, 1/2) against the single-density walk:
//    the Coulomb half is the closed-shell entry's, the exchange half exactly
//    one half of it, with the same retained quartet counts;
//  - the cross pair: an off-diagonal pair (L, R) is the symmetrised
//    1/2 (L . R + R . L) contraction in every pattern - the polarization
//    identity through diagonal walks only, and a control that keeps the pair
//    sides unpaired and fails;
//  - the screen: the screened walk equals the exact contraction within the
//    screen's bar, and its census adds up to the offered quartets;
//  - the translational row sums, and a sign-flipped control that loses the
//    invariance;
//  - the documented refusals.
//
// The fixture is the displaced H2O/STO-3G geometry (one hydrogen moved off
// the molecular plane) with the core-Hamiltonian density and its orbitals.

#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/screening.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

/// The central-difference step of the first-derivative pair walk: the
/// skeleton is smooth and O(1), so the O(h^2) truncation and the O(eps g / h)
/// cancellation error both sit well inside the 1e-7 acceptance threshold.
constexpr double kFiniteDifferenceStep = 5e-5;

/// The analytic-versus-finite-difference threshold (the acceptance gate).
constexpr double kFiniteDifferenceTolerance = 1e-7;

/// The polarization identity's threshold: the same bilinear form reached
/// through three diagonal walks and one cross walk, so the gap is roundoff.
constexpr double kPolarizationTolerance = 1e-12;

/// The screen's agreement bar: the screened and unscreened walks sum the same
/// terms over a retained subset of the quartets, and the dropped quartets are
/// bounded by the density-weighted Schwarz threshold.
constexpr double kScreenTolerance = 1e-8;

/// The translation sums' gate: exactly zero in exact arithmetic at fixed
/// weights, and this is the roundoff floor a fixed-order accumulation leaves.
constexpr double kTranslationTolerance = 1e-10;

/// The sign-flipped control's failure bar.
constexpr double kWrongSignControlFloor = 1e-3;

/// The unpaired control's failure bar: the diagonal average is not the cross
/// pair's contraction by an O(1) amount on this fixture.
constexpr double kUnpairedControlFloor = 1e-3;

/// A double as a short scientific string, for the recorded properties.
std::string ShortDouble(double value) {
    char text[32] = {};
    std::snprintf(text, sizeof(text), "%.3e", value);
    return text;
}

/// H2O in STO-3G with one hydrogen displaced off the molecular plane.
qcx::Result<qcx::molecule::Molecule> MakeLowSymmetryWater() {
    auto coordinates = CpuTensor2::Create({3, 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    constexpr std::array<std::array<double, 3>, 3> kCoordinates = {
        {{0.0, 0.0, 0.0},
         {1.430428808474167, 1.107157044080814, 0.0},
         {-1.430428808474167, 1.107157044080814, 0.437}}};

    for (std::size_t atom = 0; atom < kCoordinates.size(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            (*coordinates)(atom, axis) = kCoordinates[atom][axis];
        }
    }

    coordinates->MarkHostDirty();
    return qcx::molecule::Molecule::Create(
        std::vector<qcx::molecule::Atom>{{"O", 8, 0.0}, {"H", 1, 0.0}, {"H", 1, 0.0}},
        std::move(*coordinates),
        0,
        1);
}

/// The geometry with one flat coordinate displaced.
qcx::Result<qcx::molecule::Molecule> MakeDisplaced(const qcx::molecule::Molecule& base,
                                                   std::size_t flatCoordinate,
                                                   double delta) {
    auto coordinates = CpuTensor2::Create({base.AtomCount(), 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    for (std::size_t atom = 0; atom < base.AtomCount(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            (*coordinates)(atom, axis) = base.CoordinatesBohr()(atom, axis);
        }
    }

    (*coordinates)(flatCoordinate / 3, flatCoordinate % 3) += delta;
    coordinates->MarkHostDirty();
    return qcx::molecule::Molecule::Create(
        base.Atoms(), std::move(*coordinates), base.Charge(), base.Multiplicity());
}

/// A row-major flattening of a matrix.
std::vector<double> RowMajor(const Eigen::MatrixXd& matrix) {
    std::vector<double> flat;
    flat.reserve(static_cast<std::size_t>(matrix.rows() * matrix.cols()));

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < matrix.cols(); ++column)
        {
            flat.push_back(matrix(row, column));
        }
    }

    return flat;
}

/// The core-Hamiltonian density and orbitals: 2 C_occ C_occ^T and the full
/// eigenvector matrix, with the row-major coefficients read by the screen.
struct CoreReference {
    Eigen::MatrixXd density; ///< 2 C_occ C_occ^T, n x n.
    std::vector<double> screen; ///< Row-major full MO coefficients, n x n.
};

qcx::Result<CoreReference> MakeCoreReference(const qcx::molecule::Molecule& molecule,
                                             const qcx::basisset::BasisSet& basisSet) {
    auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basisSet);

    if (!overlap.has_value())
    {
        return std::unexpected(overlap.error());
    }

    auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basisSet);

    if (!kinetic.has_value())
    {
        return std::unexpected(kinetic.error());
    }

    auto attraction = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basisSet);

    if (!attraction.has_value())
    {
        return std::unexpected(attraction.error());
    }

    const Eigen::MatrixXd core =
        qcx::testing::ToMatrix(*kinetic) + qcx::testing::ToMatrix(*attraction);
    const Eigen::MatrixXd metric = qcx::testing::ToMatrix(*overlap);
    const Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> solver(core, metric);

    if (solver.info() != Eigen::Success)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "the core-Hamiltonian density solve failed"});
    }

    int electrons = 0;

    for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
    {
        electrons += molecule.Atoms()[atom].atomicNumber;
    }

    electrons -= molecule.Charge();
    const Eigen::Index occupied = static_cast<Eigen::Index>(std::max(electrons, 0) / 2);
    const Eigen::MatrixXd coefficients = solver.eigenvectors();
    return CoreReference{2.0 * coefficients.leftCols(occupied) *
                             coefficients.leftCols(occupied).transpose(),
                         RowMajor(coefficients)};
}

/// The largest translational row sum of one Hessian: for every column r and
/// axis d, the sum over the atoms a of H(3a + d, r), exactly zero because a
/// rigid translation of every nucleus leaves every integral alone.
double WorstTranslationalSum(const Eigen::MatrixXd& hessian, std::size_t atomCount) {
    double worst = 0.0;

    for (Eigen::Index column = 0; column < hessian.cols(); ++column)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            double sum = 0.0;

            for (std::size_t atom = 0; atom < atomCount; ++atom)
            {
                sum += hessian(static_cast<Eigen::Index>(3 * atom + axis), column);
            }

            worst = std::max(worst, std::abs(sum));
        }
    }

    return worst;
}

/// A symmetric matrix unlike the density: its square plus a diagonal shift,
/// so no entry is a rescaled density entry.
Eigen::MatrixXd SecondWeight(const Eigen::MatrixXd& density) {
    return density * density + 0.25 * Eigen::MatrixXd::Identity(density.rows(), density.cols());
}

/// The first-derivative pair walk's options at the requested screen.
qcx::integrals::TwoElectronFockDerivativeOptions FirstOrderOptions(bool screened) {
    qcx::integrals::TwoElectronFockDerivativeOptions options;
    options.useDensityScreening = screened;
    return options;
}

/// The second-derivative pair walk's options at the requested screen.
qcx::integrals::TwoElectronHessianOptions HessianOptions(bool screened) {
    qcx::integrals::TwoElectronHessianOptions options;
    options.useDensityScreening = screened;
    return options;
}

} // namespace

/// The acceptance gate: the Coulomb and exchange Hessians against the central
/// finite difference of ComputeTwoElectronPairSkeletonGradient on the same
/// pair list - an off-diagonal pair (L, R) beside a diagonal one - at fixed
/// densities. The energies are the first-derivative walk's own values.
TEST(TwoElectronHessianTest, TheHessianMatchesCentralDifferencesOfThePairWalk) {
    auto molecule = MakeLowSymmetryWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto reference = MakeCoreReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    const std::size_t numBasis = static_cast<std::size_t>(reference->density.rows());
    const Eigen::MatrixXd left = reference->density;
    const Eigen::MatrixXd right = SecondWeight(left);
    ASSERT_GT((left - right).cwiseAbs().maxCoeff(), 1e-2) << "the pair must be off-diagonal";
    const std::array<qcx::integrals::TwoElectronDensityPair, 2> pairs = {
        qcx::integrals::TwoElectronDensityPair{&left, &right, 0.7, -0.3},
        qcx::integrals::TwoElectronDensityPair{&right, nullptr, 0.45, 0.45}};

    auto analytic = qcx::integrals::ComputeTwoElectronPairHessian(
        *molecule, *basis, pairs, reference->screen, numBasis, HessianOptions(false));
    ASSERT_TRUE(analytic.has_value()) << analytic.error().message;

    const std::size_t coordinates = 3 * molecule->AtomCount();
    ASSERT_EQ(analytic->coulombHessian.rows(), static_cast<Eigen::Index>(coordinates));
    ASSERT_EQ(analytic->exchangeHessian.rows(), static_cast<Eigen::Index>(coordinates));

    // One triangle accumulated and mirrored: symmetric to the last bit.
    EXPECT_EQ(
        (analytic->coulombHessian - analytic->coulombHessian.transpose()).cwiseAbs().maxCoeff(),
        0.0);
    EXPECT_EQ(
        (analytic->exchangeHessian - analytic->exchangeHessian.transpose()).cwiseAbs().maxCoeff(),
        0.0);

    auto firstOrder = qcx::integrals::ComputeTwoElectronPairSkeletonGradient(
        *molecule, *basis, pairs, reference->screen, numBasis, FirstOrderOptions(false));
    ASSERT_TRUE(firstOrder.has_value()) << firstOrder.error().message;
    EXPECT_EQ(analytic->coulombEnergy, firstOrder->coulombEnergy);
    EXPECT_EQ(analytic->exchangeEnergy, firstOrder->exchangeEnergy);

    double worstCoulomb = 0.0;
    double worstExchange = 0.0;

    for (std::size_t flat = 0; flat < coordinates; ++flat)
    {
        auto plus = MakeDisplaced(*molecule, flat, kFiniteDifferenceStep);
        auto minus = MakeDisplaced(*molecule, flat, -kFiniteDifferenceStep);
        ASSERT_TRUE(plus.has_value()) << plus.error().message;
        ASSERT_TRUE(minus.has_value()) << minus.error().message;

        auto plusWalk = qcx::integrals::ComputeTwoElectronPairSkeletonGradient(
            *plus, *basis, pairs, reference->screen, numBasis, FirstOrderOptions(false));
        auto minusWalk = qcx::integrals::ComputeTwoElectronPairSkeletonGradient(
            *minus, *basis, pairs, reference->screen, numBasis, FirstOrderOptions(false));
        ASSERT_TRUE(plusWalk.has_value()) << plusWalk.error().message;
        ASSERT_TRUE(minusWalk.has_value()) << minusWalk.error().message;

        for (std::size_t row = 0; row < coordinates; ++row)
        {
            const auto numericRow = static_cast<Eigen::Index>(row);
            const auto column = static_cast<Eigen::Index>(flat);
            const double numericCoulomb =
                (plusWalk->coulombSkeleton(numericRow) - minusWalk->coulombSkeleton(numericRow)) /
                (2.0 * kFiniteDifferenceStep);
            const double numericExchange =
                (plusWalk->exchangeSkeleton(numericRow) - minusWalk->exchangeSkeleton(numericRow)) /
                (2.0 * kFiniteDifferenceStep);
            worstCoulomb =
                std::max(worstCoulomb,
                         std::abs(numericCoulomb - analytic->coulombHessian(numericRow, column)));
            worstExchange =
                std::max(worstExchange,
                         std::abs(numericExchange - analytic->exchangeHessian(numericRow, column)));
        }
    }

    RecordProperty("worst_coulomb", ShortDouble(worstCoulomb));
    RecordProperty("worst_exchange", ShortDouble(worstExchange));
    EXPECT_LT(worstCoulomb, kFiniteDifferenceTolerance);
    EXPECT_LT(worstExchange, kFiniteDifferenceTolerance);

    // The translational row sums of the same analytic Hessians: a rigid
    // translation of every nucleus leaves every integral alone, so each
    // Cartesian sum over the atoms of a column is exactly zero. The
    // sign-flipped control - one centre's coordinate row and column negated -
    // loses that invariance, which is the evidence the gate can fail.
    const std::size_t atoms = molecule->AtomCount();
    const double coulombWorst = WorstTranslationalSum(analytic->coulombHessian, atoms);
    const double exchangeWorst = WorstTranslationalSum(analytic->exchangeHessian, atoms);
    RecordProperty("coulomb_translation", ShortDouble(coulombWorst));
    RecordProperty("exchange_translation", ShortDouble(exchangeWorst));
    EXPECT_LE(coulombWorst, kTranslationTolerance);
    EXPECT_LE(exchangeWorst, kTranslationTolerance);

    const Eigen::Index flipped = static_cast<Eigen::Index>(3 * (atoms - 1) + 1);
    Eigen::MatrixXd wrong = analytic->exchangeHessian;
    wrong.row(flipped) *= -1.0;
    wrong.col(flipped) *= -1.0;
    const double control = WorstTranslationalSum(wrong, atoms);
    RecordProperty("wrong_sign_control", ShortDouble(control));
    EXPECT_GT(control, kWrongSignControlFloor);
}

/// A closed shell through the pair list is the closed-shell walk: the pair
/// (D, D, 1, 1/2) carries the closed shell's energy weights, so its Coulomb
/// Hessian and energy are the single-density entry's and its exchange ones
/// exactly one half, with the same retained quartet counts.
TEST(TwoElectronHessianTest, AClosedShellPairIsTheSingleDensityWalk) {
    auto molecule = MakeLowSymmetryWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto reference = MakeCoreReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    const std::size_t numBasis = static_cast<std::size_t>(reference->density.rows());
    auto densityTensor = qcx::testing::ToTensor(reference->density);
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;
    const std::array<qcx::integrals::TwoElectronDensityPair, 1> pairs = {
        qcx::integrals::TwoElectronDensityPair{&reference->density, nullptr, 1.0, 0.5}};

    for (const bool screened : {false, true})
    {
        SCOPED_TRACE(screened ? "screened" : "unscreened");
        auto single =
            qcx::integrals::ComputeTwoElectronSkeletonGradient(*molecule,
                                                               *basis,
                                                               *densityTensor,
                                                               reference->screen,
                                                               numBasis,
                                                               FirstOrderOptions(screened));
        ASSERT_TRUE(single.has_value()) << single.error().message;
        auto paired = qcx::integrals::ComputeTwoElectronPairHessian(
            *molecule, *basis, pairs, reference->screen, numBasis, HessianOptions(screened));
        ASSERT_TRUE(paired.has_value()) << paired.error().message;

        EXPECT_EQ(paired->coulombEnergy, single->coulombEnergy);
        EXPECT_EQ(paired->exchangeEnergy, 0.5 * single->exchangeEnergy);
        EXPECT_EQ(paired->counts.quartets + paired->counts.zeroQuartets, single->counts.quartets);
        EXPECT_EQ(paired->counts.screenedQuartets, single->counts.screenedQuartets);
        EXPECT_GT(paired->counts.zeroQuartets, 0u);
    }
}

/// The cross-pair contract: an off-diagonal pair (L, R) is the symmetrised
/// 1/2 (L . R + R . L) contraction in every pattern. The polarization
/// identity through diagonal walks only shares no off-diagonal arithmetic
/// with the cross walk, and the unpaired control - the diagonal average of
/// the two sides - differs from the cross walk by an O(1) amount, so the row
/// can fail.
TEST(TwoElectronHessianTest, AnOffDiagonalPairIsItsSymmetrisedContraction) {
    auto molecule = MakeLowSymmetryWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto reference = MakeCoreReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    const std::size_t numBasis = static_cast<std::size_t>(reference->density.rows());
    const Eigen::MatrixXd left = reference->density;
    const Eigen::MatrixXd right = SecondWeight(left);
    ASSERT_GT((left - right).cwiseAbs().maxCoeff(), 1e-2) << "the pair must be off-diagonal";

    const auto walkWith =
        [&](const Eigen::MatrixXd& l,
            const Eigen::MatrixXd* r,
            double coulombWeight,
            double exchangeWeight) -> qcx::Result<qcx::integrals::TwoElectronHessian> {
        const std::array<qcx::integrals::TwoElectronDensityPair, 1> pairs = {
            qcx::integrals::TwoElectronDensityPair{&l, r, coulombWeight, exchangeWeight}};
        return qcx::integrals::ComputeTwoElectronPairHessian(
            *molecule, *basis, pairs, reference->screen, numBasis, HessianOptions(false));
    };

    auto cross = walkWith(left, &right, 1.0, 1.0);
    auto sum = walkWith(left + right, nullptr, 1.0, 1.0);
    auto onlyLeft = walkWith(left, nullptr, 1.0, 1.0);
    auto onlyRight = walkWith(right, nullptr, 1.0, 1.0);
    ASSERT_TRUE(cross.has_value()) << cross.error().message;
    ASSERT_TRUE(sum.has_value()) << sum.error().message;
    ASSERT_TRUE(onlyLeft.has_value()) << onlyLeft.error().message;
    ASSERT_TRUE(onlyRight.has_value()) << onlyRight.error().message;

    // The polarization identity: the cross Hessian is half the L + R walk less
    // the two diagonal walks, in both patterns. The pair convention is
    // symmetric in its two sides by construction - the same 1/2 (L x R + R x L)
    // product the skeleton gradient carries - so the identity pins the cross
    // contraction without any off-diagonal arithmetic of its own.
    const Eigen::MatrixXd polarizedCoulomb =
        0.5 * (sum->coulombHessian - onlyLeft->coulombHessian - onlyRight->coulombHessian);
    const Eigen::MatrixXd polarizedExchange =
        0.5 * (sum->exchangeHessian - onlyLeft->exchangeHessian - onlyRight->exchangeHessian);
    const double coulombGap = (cross->coulombHessian - polarizedCoulomb).cwiseAbs().maxCoeff();
    const double exchangeGap = (cross->exchangeHessian - polarizedExchange).cwiseAbs().maxCoeff();
    RecordProperty("polarized_coulomb_gap", ShortDouble(coulombGap));
    RecordProperty("polarized_exchange_gap", ShortDouble(exchangeGap));
    EXPECT_LT(coulombGap, kPolarizationTolerance);
    EXPECT_LT(exchangeGap, kPolarizationTolerance);

    // The unpaired control: the average of the two diagonal walks is not the
    // cross contraction - it drops the cross pairing the pair semantics carry.
    const Eigen::MatrixXd unpairedCoulomb =
        0.5 * (onlyLeft->coulombHessian + onlyRight->coulombHessian);
    const Eigen::MatrixXd unpairedExchange =
        0.5 * (onlyLeft->exchangeHessian + onlyRight->exchangeHessian);
    const double coulombControl = (cross->coulombHessian - unpairedCoulomb).cwiseAbs().maxCoeff();
    const double exchangeControl =
        (cross->exchangeHessian - unpairedExchange).cwiseAbs().maxCoeff();
    RecordProperty("unpaired_coulomb_control", ShortDouble(coulombControl));
    RecordProperty("unpaired_exchange_control", ShortDouble(exchangeControl));
    EXPECT_GT(coulombControl, kUnpairedControlFloor);
    EXPECT_GT(exchangeControl, kUnpairedControlFloor);
}

/// The screen: the screened walk equals the exact contraction on the fixture
/// (at this size the screen keeps every quartet, recorded), its census is
/// its own - the kept and discarded counts add up to the offered quartets -
/// and the pair bounds it reads carry the curvature column.
TEST(TwoElectronHessianTest, TheScreenKeepsTheExactContractionWithinItsBar) {
    auto molecule = MakeLowSymmetryWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto reference = MakeCoreReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    const std::size_t numBasis = static_cast<std::size_t>(reference->density.rows());
    const Eigen::MatrixXd left = reference->density;
    const Eigen::MatrixXd right = SecondWeight(left);
    const std::array<qcx::integrals::TwoElectronDensityPair, 2> pairs = {
        qcx::integrals::TwoElectronDensityPair{&left, &right, 0.7, -0.3},
        qcx::integrals::TwoElectronDensityPair{&right, nullptr, 0.45, 0.45}};

    auto exact = qcx::integrals::ComputeTwoElectronPairHessian(
        *molecule, *basis, pairs, reference->screen, numBasis, HessianOptions(false));
    ASSERT_TRUE(exact.has_value()) << exact.error().message;

    qcx::integrals::TwoElectronHessianOptions normal;
    auto screened = qcx::integrals::ComputeTwoElectronPairHessian(
        *molecule, *basis, pairs, reference->screen, numBasis, normal);
    ASSERT_TRUE(screened.has_value()) << screened.error().message;

    const double coulombGap =
        (screened->coulombHessian - exact->coulombHessian).cwiseAbs().maxCoeff();
    const double exchangeGap =
        (screened->exchangeHessian - exact->exchangeHessian).cwiseAbs().maxCoeff();
    RecordProperty("screened_coulomb_gap", ShortDouble(coulombGap));
    RecordProperty("screened_exchange_gap", ShortDouble(exchangeGap));
    RecordProperty("exact_quartets", std::to_string(exact->counts.quartets));
    RecordProperty("screened_quartets", std::to_string(screened->counts.quartets));
    EXPECT_LT(coulombGap, kScreenTolerance);
    EXPECT_LT(exchangeGap, kScreenTolerance);
    EXPECT_NEAR(screened->coulombEnergy, exact->coulombEnergy, kScreenTolerance);
    EXPECT_NEAR(screened->exchangeEnergy, exact->exchangeEnergy, kScreenTolerance);

    EXPECT_LE(screened->counts.quartets, exact->counts.quartets);
    EXPECT_EQ(screened->counts.screenedQuartets + screened->counts.quartets +
                  screened->counts.zeroQuartets,
              exact->counts.ketPairs);
    EXPECT_EQ(exact->counts.quartets + exact->counts.zeroQuartets, exact->counts.ketPairs);
    EXPECT_GT(exact->counts.zeroQuartets, 0u);
    EXPECT_GT(exact->counts.tuples, 0u);

    auto bounds = qcx::integrals::ComputeTwoElectronPairBoundsWithCurvature(*molecule, *basis);
    ASSERT_TRUE(bounds.has_value()) << bounds.error().message;

    for (const qcx::integrals::TwoElectronPairBound& bound : *bounds)
    {
        EXPECT_TRUE(bound.hasCurvature());
        EXPECT_GE(bound.curvature, 0.0);
    }
}

/// The refusal paths: an empty pair list, no screen columns, a mis-shaped
/// density, a non-finite weight and a mis-shaped screen coefficient span.
TEST(TwoElectronHessianTest, RejectsInvalidInputs) {
    auto molecule = MakeLowSymmetryWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto reference = MakeCoreReference(*molecule, *basis);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const std::size_t numBasis = static_cast<std::size_t>(reference->density.rows());

    const std::array<qcx::integrals::TwoElectronDensityPair, 1> pair = {
        qcx::integrals::TwoElectronDensityPair{&reference->density, nullptr, 1.0, 0.0}};

    auto emptyList = qcx::integrals::ComputeTwoElectronPairHessian(
        *molecule, *basis, {}, reference->screen, numBasis, HessianOptions(false));
    ASSERT_FALSE(emptyList.has_value());
    EXPECT_EQ(emptyList.error().code, qcx::ErrorCode::kInvalidArgument);

    auto noColumns = qcx::integrals::ComputeTwoElectronPairHessian(
        *molecule, *basis, pair, reference->screen, 0, HessianOptions(false));
    ASSERT_FALSE(noColumns.has_value());
    EXPECT_EQ(noColumns.error().code, qcx::ErrorCode::kInvalidArgument);

    auto badSpan = qcx::integrals::ComputeTwoElectronPairHessian(
        *molecule,
        *basis,
        pair,
        std::span<const double>(reference->screen).first(3),
        numBasis,
        HessianOptions(false));
    ASSERT_FALSE(badSpan.has_value());
    EXPECT_EQ(badSpan.error().code, qcx::ErrorCode::kInvalidArgument);

    const Eigen::MatrixXd small = Eigen::MatrixXd::Zero(2, 2);
    const std::array<qcx::integrals::TwoElectronDensityPair, 1> badShape = {
        qcx::integrals::TwoElectronDensityPair{&small, nullptr, 1.0, 0.0}};
    auto shape = qcx::integrals::ComputeTwoElectronPairHessian(
        *molecule, *basis, badShape, reference->screen, numBasis, HessianOptions(false));
    ASSERT_FALSE(shape.has_value());
    EXPECT_EQ(shape.error().code, qcx::ErrorCode::kInvalidArgument);

    const std::array<qcx::integrals::TwoElectronDensityPair, 1> badWeight = {
        qcx::integrals::TwoElectronDensityPair{
            &reference->density, nullptr, 1.0, std::numeric_limits<double>::quiet_NaN()}};
    auto weight = qcx::integrals::ComputeTwoElectronPairHessian(
        *molecule, *basis, badWeight, reference->screen, numBasis, HessianOptions(false));
    ASSERT_FALSE(weight.has_value());
    EXPECT_EQ(weight.error().code, qcx::ErrorCode::kInvalidArgument);
}
