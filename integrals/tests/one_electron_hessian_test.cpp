// The one-electron second-derivative surface's tests (one_electron.hpp):
// ComputeOneElectronHessian returns the nuclear-coordinate Hessians of the
// overlap, kinetic-energy and nuclear-attraction contractions at fixed
// density. The checks, in the order the surface's acceptance rests on them:
//
//  - the three Hessians against the CENTRAL FINITE DIFFERENCE of
//    ComputeOneElectronGradient - the first-derivative walk's own output, so
//    the second derivative is checked against the entry it differentiates and
//    not against a second derivation of the builders;
//  - the contractions and the counted tuples against the production builders
//    and the canonical pair list;
//  - the overlap-weight entry: its second matrix reaches the overlap blocks
//    only, and the plain entry is the split entry with the density in both
//    slots to the bit;
//  - the translational row sums: moving every atom together leaves every
//    integral alone, so each Cartesian sum over the atoms of a column is
//    exactly zero, and a sign-flipped control loses the invariance;
//  - the chunk loop's bit-identity at a one-pair cap;
//  - the documented refusals.
//
// The fixture is the displaced H2O/STO-3G geometry (one hydrogen moved off
// the molecular plane, so no symmetry operation hides a misplaced block) with
// the core-Hamiltonian density.

#include "h2_sto3g.hpp"
#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/shell_pairs.hpp"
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
#include <string>
#include <utility>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

/// The central-difference step of the gradient walk: the gradient is smooth
/// and O(1), so the O(h^2) truncation and the O(eps g / h) cancellation error
/// both sit well inside the 1e-7 acceptance threshold.
constexpr double kFiniteDifferenceStep = 5e-5;

/// The analytic-versus-finite-difference threshold (the acceptance gate).
constexpr double kFiniteDifferenceTolerance = 1e-7;

/// The reported contraction against the production builders' own: the same
/// terms summed in a different order, so the gap is the accumulation's
/// roundoff alone.
constexpr double kContractionTolerance = 1e-12;

/// The translation sums' gate: each is exactly zero in exact arithmetic (a
/// rigid translation of every nucleus leaves every integral alone), and this
/// is the roundoff floor a fixed-order accumulation leaves.
constexpr double kTranslationTolerance = 1e-10;

/// The sign-flipped control's failure bar: a wrong sign in one centre's
/// coordinate row breaks the invariance by an O(1) amount, far above the
/// tolerance the analytic result meets.
constexpr double kWrongSignControlFloor = 1e-3;

/// A double as a short scientific string, for the recorded properties.
std::string ShortDouble(double value) {
    char text[32] = {};
    std::snprintf(text, sizeof(text), "%.3e", value);
    return text;
}

/// H2O in STO-3G with one hydrogen displaced off the molecular plane: the
/// equilibrium fixture's geometry with the second hydrogen moved 0.437 Bohr
/// along z, so no mirror plane and no rotation maps the molecule onto itself.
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

/// The density the walk is contracted with: the core-Hamiltonian eigenvector
/// density, not a converged SCF density. The walk is at fixed density by
/// contract, so any density exercises the same code.
qcx::Result<Eigen::MatrixXd> CoreDensity(const qcx::molecule::Molecule& molecule,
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
    const Eigen::MatrixXd coefficients = solver.eigenvectors().leftCols(occupied);
    return 2.0 * coefficients * coefficients.transpose();
}

/// The density contraction Tr[D X] of one symmetric matrix.
double WeightedTrace(const CpuTensor2& matrix, const Eigen::MatrixXd& density) {
    const std::size_t n = matrix.Shape()[0];
    double sum = 0.0;

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            sum +=
                density(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) * matrix(i, j);
        }
    }

    return sum;
}

/// The S, T and V contractions at one geometry, through the production
/// builders.
qcx::Result<std::array<double, 3>> OneElectronContractions(const qcx::molecule::Molecule& molecule,
                                                           const qcx::basisset::BasisSet& basisSet,
                                                           const Eigen::MatrixXd& density) {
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

    auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basisSet);

    if (!nuclear.has_value())
    {
        return std::unexpected(nuclear.error());
    }

    return std::array<double, 3>{WeightedTrace(*overlap, density),
                                 WeightedTrace(*kinetic, density),
                                 WeightedTrace(*nuclear, density)};
}

/// The largest translational row sum of one Hessian: for every column r and
/// axis d, the sum over the atoms a of H(3a + d, r), which is exactly zero
/// because a rigid translation of every nucleus leaves every integral alone.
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

/// The expected second-derivative tuple count of the own-atom operators on
/// one canonical pair: the upper triangle of three coordinates on a
/// same-atom pair and of six on a hetero pair.
std::size_t ExpectedOwnTuples(const qcx::integrals::ShellPairList& pairList) {
    std::size_t tuples = 0;

    for (const qcx::integrals::ShellPairIndex& pair : pairList.pairs)
    {
        const std::size_t coordinates =
            pairList.shells[pair.i].atomIndex == pairList.shells[pair.j].atomIndex ? 3 : 6;
        tuples += coordinates * (coordinates + 1) / 2;
    }

    return tuples;
}

/// The expected nuclear-attraction tuple count: the upper triangle of every
/// flat coordinate, less the pairs whose two coordinates sit on two different
/// atoms that carry neither shell of the pair.
std::size_t ExpectedNuclearTuples(const qcx::integrals::ShellPairList& pairList,
                                  std::size_t atomCount) {
    const std::size_t coordinates = 3 * atomCount;
    std::size_t tuples = 0;

    for (const qcx::integrals::ShellPairIndex& pair : pairList.pairs)
    {
        const std::size_t braAtom = pairList.shells[pair.i].atomIndex;
        const std::size_t ketAtom = pairList.shells[pair.j].atomIndex;

        for (std::size_t q = 0; q < coordinates; ++q)
        {
            const bool ownQ = q / 3 == braAtom || q / 3 == ketAtom;

            for (std::size_t r = q; r < coordinates; ++r)
            {
                if (ownQ || r / 3 == braAtom || r / 3 == ketAtom || q / 3 == r / 3)
                {
                    ++tuples;
                }
            }
        }
    }

    return tuples;
}

} // namespace

/// The acceptance gate: the three Hessians against the central finite
/// difference of ComputeOneElectronGradient, every nuclear coordinate, on the
/// low-symmetry fixture. The density is held fixed at the base geometry - the
/// walk's contract - while the gradient walk sees the displaced geometries.
TEST(OneElectronHessianTest, TheHessianMatchesCentralDifferencesOfTheGradientWalk) {
    auto molecule = MakeLowSymmetryWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto density = CoreDensity(*molecule, *basis);
    ASSERT_TRUE(density.has_value()) << density.error().message;
    auto densityTensor = qcx::testing::ToTensor(*density);
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;

    auto analytic = qcx::integrals::ComputeOneElectronHessian(*molecule, *basis, *densityTensor);
    ASSERT_TRUE(analytic.has_value()) << analytic.error().message;

    const std::size_t coordinates = 3 * molecule->AtomCount();
    ASSERT_EQ(analytic->overlapHessian.rows(), static_cast<Eigen::Index>(coordinates));
    ASSERT_EQ(analytic->overlapHessian.cols(), static_cast<Eigen::Index>(coordinates));
    ASSERT_EQ(analytic->kineticHessian.rows(), static_cast<Eigen::Index>(coordinates));
    ASSERT_EQ(analytic->nuclearHessian.rows(), static_cast<Eigen::Index>(coordinates));

    // The matrix is symmetric to the last bit: one triangle accumulated and
    // mirrored.
    EXPECT_EQ(
        (analytic->overlapHessian - analytic->overlapHessian.transpose()).cwiseAbs().maxCoeff(),
        0.0);
    EXPECT_EQ(
        (analytic->kineticHessian - analytic->kineticHessian.transpose()).cwiseAbs().maxCoeff(),
        0.0);
    EXPECT_EQ(
        (analytic->nuclearHessian - analytic->nuclearHessian.transpose()).cwiseAbs().maxCoeff(),
        0.0);

    std::array<double, 3> worst = {0.0, 0.0, 0.0};

    for (std::size_t flat = 0; flat < coordinates; ++flat)
    {
        auto plus = MakeDisplaced(*molecule, flat, kFiniteDifferenceStep);
        auto minus = MakeDisplaced(*molecule, flat, -kFiniteDifferenceStep);
        ASSERT_TRUE(plus.has_value()) << plus.error().message;
        ASSERT_TRUE(minus.has_value()) << minus.error().message;

        auto plusGradient =
            qcx::integrals::ComputeOneElectronGradient(*plus, *basis, *densityTensor);
        auto minusGradient =
            qcx::integrals::ComputeOneElectronGradient(*minus, *basis, *densityTensor);
        ASSERT_TRUE(plusGradient.has_value()) << plusGradient.error().message;
        ASSERT_TRUE(minusGradient.has_value()) << minusGradient.error().message;

        for (std::size_t entry = 0; entry < coordinates; ++entry)
        {
            const auto row = static_cast<Eigen::Index>(entry);
            const auto column = static_cast<Eigen::Index>(flat);
            const double numericOverlap =
                (plusGradient->overlapGradient(row) - minusGradient->overlapGradient(row)) /
                (2.0 * kFiniteDifferenceStep);
            const double numericKinetic =
                (plusGradient->kineticGradient(row) - minusGradient->kineticGradient(row)) /
                (2.0 * kFiniteDifferenceStep);
            const double numericNuclear =
                (plusGradient->nuclearGradient(row) - minusGradient->nuclearGradient(row)) /
                (2.0 * kFiniteDifferenceStep);
            worst[0] = std::max(worst[0],
                                std::abs(numericOverlap - analytic->overlapHessian(row, column)));
            worst[1] = std::max(worst[1],
                                std::abs(numericKinetic - analytic->kineticHessian(row, column)));
            worst[2] = std::max(worst[2],
                                std::abs(numericNuclear - analytic->nuclearHessian(row, column)));
        }
    }

    const std::array<const char*, 3> names = {"overlap", "kinetic", "nuclear"};

    for (std::size_t op = 0; op < 3; ++op)
    {
        RecordProperty(std::string("worst_") + names[op] + "_deviation", ShortDouble(worst[op]));
        EXPECT_LT(worst[op], kFiniteDifferenceTolerance) << names[op];
    }
}

/// The contractions the entry reports are the production builders' own, and
/// the counts are the canonical pair walk's: one entry per canonical pair,
/// the own-atom tuple triangles for S and T, and every coordinate pair for V.
TEST(OneElectronHessianTest, TheContractionsAndCountsAreTheWalkedOnes) {
    auto molecule = MakeLowSymmetryWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto density = CoreDensity(*molecule, *basis);
    ASSERT_TRUE(density.has_value()) << density.error().message;
    auto densityTensor = qcx::testing::ToTensor(*density);
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;

    auto analytic = qcx::integrals::ComputeOneElectronHessian(*molecule, *basis, *densityTensor);
    ASSERT_TRUE(analytic.has_value()) << analytic.error().message;
    auto reference = OneElectronContractions(*molecule, *basis, *density);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    EXPECT_NEAR(analytic->overlapContraction, (*reference)[0], kContractionTolerance);
    EXPECT_NEAR(analytic->kineticContraction, (*reference)[1], kContractionTolerance);
    EXPECT_NEAR(analytic->nuclearContraction, (*reference)[2], kContractionTolerance);

    auto pairList = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairList.has_value()) << pairList.error().message;
    EXPECT_EQ(analytic->counts.orbitalPairs, pairList->pairs.size());
    EXPECT_EQ(analytic->counts.overlapTuples, ExpectedOwnTuples(*pairList));
    EXPECT_EQ(analytic->counts.kineticTuples, analytic->counts.overlapTuples);
    EXPECT_EQ(analytic->counts.nuclearTuples,
              ExpectedNuclearTuples(*pairList, molecule->AtomCount()));
}

/// The overlap-weight entry reads its second matrix in the overlap blocks and
/// nowhere else: with the density in both slots it is the plain entry to the
/// bit, and with another matrix W its overlap Hessian is the plain entry's at
/// W while the kinetic and attraction halves stay the plain entry's at D.
TEST(OneElectronHessianTest, TheOverlapWeightReachesTheOverlapBlocksOnly) {
    auto molecule = MakeLowSymmetryWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto density = CoreDensity(*molecule, *basis);
    ASSERT_TRUE(density.has_value()) << density.error().message;
    auto densityTensor = qcx::testing::ToTensor(*density);
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;

    const Eigen::MatrixXd weight =
        (*density) * (*density) +
        0.25 * Eigen::MatrixXd::Identity(density->rows(), density->cols());
    auto weightTensor = qcx::testing::ToTensor(weight);
    ASSERT_TRUE(weightTensor.has_value()) << weightTensor.error().message;

    auto plain = qcx::integrals::ComputeOneElectronHessian(*molecule, *basis, *densityTensor);
    auto same = qcx::integrals::ComputeOneElectronHessian(
        *molecule, *basis, *densityTensor, *densityTensor);
    auto atWeight = qcx::integrals::ComputeOneElectronHessian(*molecule, *basis, *weightTensor);
    auto split =
        qcx::integrals::ComputeOneElectronHessian(*molecule, *basis, *densityTensor, *weightTensor);
    ASSERT_TRUE(plain.has_value()) << plain.error().message;
    ASSERT_TRUE(same.has_value()) << same.error().message;
    ASSERT_TRUE(atWeight.has_value()) << atWeight.error().message;
    ASSERT_TRUE(split.has_value()) << split.error().message;

    EXPECT_EQ((same->overlapHessian - plain->overlapHessian).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((same->kineticHessian - plain->kineticHessian).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((same->nuclearHessian - plain->nuclearHessian).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((split->overlapHessian - atWeight->overlapHessian).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((split->kineticHessian - plain->kineticHessian).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((split->nuclearHessian - plain->nuclearHessian).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ(split->overlapContraction, atWeight->overlapContraction);
    EXPECT_EQ(split->kineticContraction, plain->kineticContraction);
    EXPECT_EQ(split->nuclearContraction, plain->nuclearContraction);
    EXPECT_NE(split->overlapContraction, plain->overlapContraction);

    auto wrongShape = qcx::testing::ToTensor(Eigen::MatrixXd::Zero(2, 2));
    ASSERT_TRUE(wrongShape.has_value()) << wrongShape.error().message;
    auto refused =
        qcx::integrals::ComputeOneElectronHessian(*molecule, *basis, *densityTensor, *wrongShape);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kInvalidArgument);
}

/// The translational row sums are exactly zero: a rigid translation of every
/// nucleus leaves every integral alone, so each Cartesian sum over the atoms
/// of a column vanishes. The sign-flipped control - one centre's coordinate
/// row and column negated - loses that invariance, which is the evidence the
/// gate can fail.
TEST(OneElectronHessianTest, TheTranslationalRowSumsAreZeroAndASignControlFails) {
    auto molecule = MakeLowSymmetryWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto density = CoreDensity(*molecule, *basis);
    ASSERT_TRUE(density.has_value()) << density.error().message;
    auto densityTensor = qcx::testing::ToTensor(*density);
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;

    auto analytic = qcx::integrals::ComputeOneElectronHessian(*molecule, *basis, *densityTensor);
    ASSERT_TRUE(analytic.has_value()) << analytic.error().message;

    const std::size_t atoms = molecule->AtomCount();
    const double overlapWorst = WorstTranslationalSum(analytic->overlapHessian, atoms);
    const double kineticWorst = WorstTranslationalSum(analytic->kineticHessian, atoms);
    const double nuclearWorst = WorstTranslationalSum(analytic->nuclearHessian, atoms);
    RecordProperty("overlap_translation", ShortDouble(overlapWorst));
    RecordProperty("kinetic_translation", ShortDouble(kineticWorst));
    RecordProperty("nuclear_translation", ShortDouble(nuclearWorst));
    EXPECT_LE(overlapWorst, kTranslationTolerance);
    EXPECT_LE(kineticWorst, kTranslationTolerance);
    EXPECT_LE(nuclearWorst, kTranslationTolerance);

    // The control: the same matrix with one centre's coordinate row and column
    // negated - a sign error in one centre's derivative - breaks the sum.
    const Eigen::Index flipped = static_cast<Eigen::Index>(3 * (atoms - 1) + 0);
    Eigen::MatrixXd wrong = analytic->nuclearHessian;
    wrong.row(flipped) *= -1.0;
    wrong.col(flipped) *= -1.0;
    const double control = WorstTranslationalSum(wrong, atoms);
    RecordProperty("wrong_sign_control", ShortDouble(control));
    EXPECT_GT(control, kWrongSignControlFloor);
}

/// The chunk loop's own pin: the default walk fits the whole pair store in
/// one chunk on this fixture, so a one-pair chunk cap forces every boundary
/// and the arithmetic must not move.
TEST(OneElectronHessianTest, AOnePairChunkWalkIsBitIdentical) {
    auto molecule = MakeLowSymmetryWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto density = CoreDensity(*molecule, *basis);
    ASSERT_TRUE(density.has_value()) << density.error().message;
    auto densityTensor = qcx::testing::ToTensor(*density);
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;

    auto whole = qcx::integrals::ComputeOneElectronHessian(*molecule, *basis, *densityTensor);
    ASSERT_TRUE(whole.has_value()) << whole.error().message;

    qcx::integrals::OneElectronHessianOptions options;
    options.maxPairChunkBytes = 0;
    auto chunked =
        qcx::integrals::ComputeOneElectronHessian(*molecule, *basis, *densityTensor, options);
    ASSERT_TRUE(chunked.has_value()) << chunked.error().message;

    EXPECT_EQ((chunked->overlapHessian - whole->overlapHessian).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((chunked->kineticHessian - whole->kineticHessian).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ((chunked->nuclearHessian - whole->nuclearHessian).cwiseAbs().maxCoeff(), 0.0);
    EXPECT_EQ(chunked->overlapContraction, whole->overlapContraction);
    EXPECT_EQ(chunked->kineticContraction, whole->kineticContraction);
    EXPECT_EQ(chunked->nuclearContraction, whole->nuclearContraction);
    EXPECT_EQ(chunked->counts.orbitalPairs, whole->counts.orbitalPairs);
    EXPECT_EQ(chunked->counts.overlapTuples, whole->counts.overlapTuples);
    EXPECT_EQ(chunked->counts.kineticTuples, whole->counts.kineticTuples);
    EXPECT_EQ(chunked->counts.nuclearTuples, whole->counts.nuclearTuples);
}

/// The refusal paths: a density that is not nBasis x nBasis, and an atom with
/// no basis entry (the shell-pair build's own error).
TEST(OneElectronHessianTest, RejectsInvalidInputs) {
    auto molecule = MakeLowSymmetryWater();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;

    auto wrongDensity = CpuTensor2::Create({2, 2});
    ASSERT_TRUE(wrongDensity.has_value()) << wrongDensity.error().message;
    wrongDensity->MarkHostDirty();
    auto badDensity = qcx::integrals::ComputeOneElectronHessian(*molecule, *basis, *wrongDensity);
    ASSERT_FALSE(badDensity.has_value());
    EXPECT_EQ(badDensity.error().code, qcx::ErrorCode::kInvalidArgument);

    auto helium = qcx::testing::MakeHeAtom();
    ASSERT_TRUE(helium.has_value()) << helium.error().message;
    auto density = CpuTensor2::Create({1, 1});
    ASSERT_TRUE(density.has_value()) << density.error().message;
    density->MarkHostDirty();
    auto missing = qcx::integrals::ComputeOneElectronHessian(*helium, *basis, *density);
    ASSERT_FALSE(missing.has_value());
    EXPECT_EQ(missing.error().code, qcx::ErrorCode::kInvalidArgument);
}
