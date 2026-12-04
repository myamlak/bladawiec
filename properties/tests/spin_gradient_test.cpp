// The spin-resolved total gradient's acceptance: one formula,
// W = sum_s D_s F_s D_s, for the unrestricted and restricted open-shell
// references and their Kohn-Sham forms.
//
// The ladder:
// - a closed shell viewed by spin reproduces the closed-shell entry (the
//   Lagrangian to the bit, the two-electron skeletons to the bit or to a power
//   of two, the gradient to rounding);
// - each open-shell method's gradient agrees with a central difference of its
//   own SCF energy;
// - the translational sum rule holds;
// - two plausible wrong formulas (the beta Lagrangian dropped, the exchange
//   taken from the spin-summed density) fail the same finite difference, so
//   the difference is shown to see the terms it vouches for;
// - the stationarity gate refuses a loose reference and a restricted
//   open-shell reference read as unrestricted, whose orbitals are not
//   stationary in the unrestricted rotations;
// - the spin walk differentiates each quartet once for both spins.
//
// The fixture is the water cation (doublet, 5 alpha and 4 beta electrons) in
// STO-3G at the closed-shell gradient test's distorted C1 geometry, so no
// Cartesian component of any term vanishes by symmetry. The references are
// converged against hand contractions over the AO tensor, which share no code
// with the direct builder the gradient rebuilds the spin Focks with.

#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/screening.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/scf/gradient_densities.hpp"
#include "qcx/scf/gradient_reference.hpp"
#include "qcx/scf/rhf.hpp"
#include "qcx/scf/rohf.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"
#include "qcx/scf/uhf.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <array>
#include <cmath>
#include <cstddef>
#include <functional>
#include <gtest/gtest.h>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using qcx::molecule::Atom;
using qcx::molecule::Molecule;
using qcx::properties::ComputeTotalGradient;
using qcx::properties::TotalGradient;
using qcx::properties::TotalGradientOptions;
using qcx::properties::TotalGradientXcOptions;
using qcx::scf::SpinGradientReference;
using qcx::scf::SpinReferenceKind;
using qcx::testing::MakeH2oSto3gBasis;
using qcx::testing::ToMatrix;

constexpr std::size_t kNumAtoms = 3;
constexpr std::size_t kNumBasis = 7;

// The closed-shell gradient test's geometry (Bohr), atom-major in the order
// Molecule::Create leaves the atoms in: the two H atoms by ascending x, then
// O. Every displacement below is 1e-3 Bohr, which keeps that order.
constexpr std::array<double, 3 * kNumAtoms> kReferenceCoordinates{
    -1.47, 1.05, -0.13, 1.430428808474167, 1.107157044080814, 0.01, 0.0, 0.0, 0.0729};

// The central difference's step and its bar. At 1e-3 Bohr the difference's
// own truncation error is 1.6e-7 on every row (the closed-shell entry's
// number too), so the 1e-7 bar takes the shorter step: the truncation falls
// by (0.3)^2 to about 1.5e-8, and the SCF's 1e-12 energy residue divided by
// 2h stays near 2e-9. Every broken formula below misses the bar by orders of
// magnitude.
constexpr double kStep = 3e-4;
constexpr double kFiniteDifferenceTolerance = 1e-7;

// The Kohn-Sham rows: a hybrid, so the per-spin exact exchange is scaled,
// and a pure functional, so the exchange branch is skipped.
constexpr double kKohnShamScreen = 1e-8;
constexpr qcx::grid::XcGridSettings kKohnShamGrid{};

/// Which SCF a reference comes from.
enum class Method : std::uint8_t { kUhf, kRohf, kUks, kRoks };

/// One method of the ladder, with its functional when it has one.
struct MethodCase {
    Method method = Method::kUhf;
    std::string_view functional; ///< Empty for Hartree-Fock.

    /// \returns The kind the gradient reads the reference as.
    SpinReferenceKind Kind() const {
        return method == Method::kUhf || method == Method::kUks
                   ? SpinReferenceKind::kUnrestricted
                   : SpinReferenceKind::kRestrictedOpenShell;
    }
};

/// \param coordinates Atom-major coordinates, Bohr.
/// \param charge The molecular charge.
/// \param multiplicity The spin multiplicity.
/// \returns The molecule, or an Error.
qcx::Result<Molecule> MakeMolecule(const std::array<double, 3 * kNumAtoms>& coordinates,
                                   int charge,
                                   int multiplicity) {
    auto tensor = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({kNumAtoms, 3});

    if (!tensor.has_value())
    {
        return std::unexpected(tensor.error());
    }

    for (std::size_t atom = 0; atom < kNumAtoms; ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            (*tensor)(atom, direction) = coordinates[3 * atom + direction];
        }
    }

    tensor->MarkHostDirty();
    return Molecule::Create(std::vector<Atom>{{"H", 1, 0.0}, {"H", 1, 0.0}, {"O", 8, 0.0}},
                            std::move(*tensor),
                            charge,
                            multiplicity);
}

/// The cation at the reference geometry, or displaced along one coordinate.
/// \param coordinate The flat coordinate index to displace, or 3N for none.
/// \param delta The displacement, Bohr.
/// \returns The molecule, or an Error.
qcx::Result<Molecule> MakeCation(std::size_t coordinate = 3 * kNumAtoms, double delta = 0.0) {
    std::array<double, 3 * kNumAtoms> coordinates = kReferenceCoordinates;

    if (coordinate < coordinates.size())
    {
        coordinates[coordinate] += delta;
    }

    return MakeMolecule(coordinates, 1, 2);
}

/// The core Hamiltonian, the overlap and the AO tensor at one geometry.
struct Operands {
    Eigen::MatrixXd overlap; ///< S.
    Eigen::MatrixXd core; ///< H = T + V.
    std::vector<double> aoTensor; ///< (mu nu | lambda sigma), row-major.
};

/// \param molecule The molecule.
/// \param basis The basis set.
/// \returns The operands, or an Error.
qcx::Result<Operands> MakeOperands(const Molecule& molecule, const qcx::basisset::BasisSet& basis) {
    const auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basis);
    const auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basis);
    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basis);
    auto eri = qcx::integrals::BuildEriTensorGeneral(molecule, basis);

    if (!overlap.has_value() || !kinetic.has_value() || !nuclear.has_value() || !eri.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's integral build failed"});
    }

    return Operands{ToMatrix(*overlap), ToMatrix(*kinetic) + ToMatrix(*nuclear), eri->HostView()};
}

/// `J_mu nu = sum_ls D_ls (mu nu | lambda sigma)` by hand.
/// \param aoTensor The AO tensor, row-major.
/// \param density Any symmetric density.
/// \returns J[D].
Eigen::MatrixXd CoulombMatrix(const std::vector<double>& aoTensor, const Eigen::MatrixXd& density) {
    const Eigen::Index n = density.rows();
    Eigen::MatrixXd coulomb = Eigen::MatrixXd::Zero(n, n);

    for (Eigen::Index mu = 0; mu < n; ++mu)
    {
        for (Eigen::Index nu = 0; nu < n; ++nu)
        {
            double sum = 0.0;

            for (Eigen::Index lambda = 0; lambda < n; ++lambda)
            {
                for (Eigen::Index sigma = 0; sigma < n; ++sigma)
                {
                    sum += density(lambda, sigma) * aoTensor[static_cast<std::size_t>(
                                                        ((mu * n + nu) * n + lambda) * n + sigma)];
                }
            }

            coulomb(mu, nu) = sum;
        }
    }

    return coulomb;
}

/// `K_mu nu = sum_ls D_ls (mu lambda | sigma nu)` by hand.
/// \param aoTensor The AO tensor, row-major.
/// \param density Any symmetric density.
/// \returns K[D].
Eigen::MatrixXd ExchangeMatrix(const std::vector<double>& aoTensor,
                               const Eigen::MatrixXd& density) {
    const Eigen::Index n = density.rows();
    Eigen::MatrixXd exchange = Eigen::MatrixXd::Zero(n, n);

    for (Eigen::Index mu = 0; mu < n; ++mu)
    {
        for (Eigen::Index nu = 0; nu < n; ++nu)
        {
            double sum = 0.0;

            for (Eigen::Index lambda = 0; lambda < n; ++lambda)
            {
                for (Eigen::Index sigma = 0; sigma < n; ++sigma)
                {
                    sum += density(lambda, sigma) * aoTensor[static_cast<std::size_t>(
                                                        ((mu * n + lambda) * n + sigma) * n + nu)];
                }
            }

            exchange(mu, nu) = sum;
        }
    }

    return exchange;
}

/// Converges one method's reference at a geometry and extracts it.
///
/// Every method runs through the three-callback seam with the same hand
/// contractions: `F_s = H + J[D_t] - c K[D_s] + V_s` and the energy outside
/// the trace `E_xc - c sum_s 1/2 Tr(D_s K[D_s])`, with `c = 1` and no
/// potential for Hartree-Fock. The tolerances are tight because the
/// finite difference differentiates this energy.
/// \param molecule The molecule.
/// \param basis The basis set.
/// \param method The method.
/// \param energyTolerance The SCF's energy gate.
/// \param densityTolerance The SCF's density gate.
/// \returns The spin-resolved reference, or an Error.
qcx::Result<SpinGradientReference> MakeSpinReference(
    // (molecule, basis) is the fixture pair, then the method and the gates.
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    const Molecule& molecule,
    const qcx::basisset::BasisSet& basis,
    const MethodCase& method,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): the pair is one (energy, density) gate.
    double energyTolerance = 1e-12,
    double densityTolerance = 1e-10,
    // useDiis/focksOut: the stationarity route - run the seam with DIIS
    // on (the default trajectory) and hand back the Focks rebuilt at the
    // returned densities (unrestricted methods only).
    bool useDiis = false,
    std::pair<Eigen::MatrixXd, Eigen::MatrixXd>* focksOut = nullptr) {
    auto operands = MakeOperands(molecule, basis);

    if (!operands.has_value())
    {
        return std::unexpected(operands.error());
    }

    std::optional<qcx::grid::XcGridEngine> engine;
    double exchangeFraction = 1.0;

    if (!method.functional.empty())
    {
        auto created =
            qcx::grid::XcGridEngine::Create(molecule, basis, method.functional, kKohnShamGrid);

        if (!created.has_value())
        {
            return std::unexpected(created.error());
        }

        engine.emplace(std::move(*created));
        exchangeFraction = engine->ExchangeFraction();
    }

    const Operands& ops = *operands;
    const qcx::grid::XcGridEngine* xc = engine.has_value() ? &*engine : nullptr;

    const qcx::scf::UhfFockBuilderFn fockBuilder =
        [&ops, xc, exchangeFraction](const Eigen::MatrixXd& alpha, const Eigen::MatrixXd& beta)
        -> qcx::Result<std::pair<Eigen::MatrixXd, Eigen::MatrixXd>> {
        const Eigen::MatrixXd coulomb = ops.core + CoulombMatrix(ops.aoTensor, alpha + beta);
        Eigen::MatrixXd fockAlpha = coulomb;
        Eigen::MatrixXd fockBeta = coulomb;

        if (exchangeFraction != 0.0)
        {
            fockAlpha -= exchangeFraction * ExchangeMatrix(ops.aoTensor, alpha);
            fockBeta -= exchangeFraction * ExchangeMatrix(ops.aoTensor, beta);
        }

        if (xc != nullptr)
        {
            const auto evaluation = xc->EvaluateScreened(alpha, beta, kKohnShamScreen);

            if (!evaluation.has_value())
            {
                return std::unexpected(evaluation.error());
            }

            fockAlpha += evaluation->potentialAlpha;
            fockBeta += evaluation->potentialBeta;
        }

        return std::pair{std::move(fockAlpha), std::move(fockBeta)};
    };

    const qcx::scf::CoulombFn coulomb =
        [&ops](const Eigen::MatrixXd& density) -> qcx::Result<Eigen::MatrixXd> {
        return CoulombMatrix(ops.aoTensor, density);
    };

    const qcx::scf::UhfEnergyContributionFn contribution =
        [&ops, xc, exchangeFraction](const Eigen::MatrixXd& alpha,
                                     const Eigen::MatrixXd& beta) -> qcx::Result<double> {
        double energy = 0.0;

        if (xc != nullptr)
        {
            const auto evaluation = xc->EvaluateScreened(alpha, beta, kKohnShamScreen);

            if (!evaluation.has_value())
            {
                return std::unexpected(evaluation.error());
            }

            energy += evaluation->energy;
        }

        if (exchangeFraction != 0.0)
        {
            const double halfTraces =
                0.5 * alpha.cwiseProduct(ExchangeMatrix(ops.aoTensor, alpha)).sum() +
                0.5 * beta.cwiseProduct(ExchangeMatrix(ops.aoTensor, beta)).sum();
            energy -= exchangeFraction * halfTraces;
        }

        return energy;
    };

    const std::size_t electrons = static_cast<std::size_t>(molecule.ElectronCount());
    const std::size_t unpaired = static_cast<std::size_t>(molecule.Multiplicity() - 1);
    const std::size_t numAlpha = (electrons + unpaired) / 2;
    const std::size_t numBeta = (electrons - unpaired) / 2;
    qcx::Result<qcx::scf::UhfResult> result;

    if (method.Kind() == SpinReferenceKind::kUnrestricted)
    {
        qcx::scf::UhfOptions options;
        options.maxIterations = 400;
        // The finite-difference tests run with DIIS OFF: the callback path
        // returns the orbitals of its last DIIS-extrapolated Focks, not of
        // the Focks at the returned densities (UhfResult's carve-out), and
        // under the old per-spin extrapolation those orbitals sat about 1e-6
        // off stationary whatever the tolerances. The stationarity test
        // runs with DIIS ON instead, where the seam loop's factored joint
        // extrapolation makes the returned state stationary.
        options.useDiis = useDiis;
        options.energyTolerance = energyTolerance;
        options.densityTolerance = densityTolerance;
        result = qcx::scf::RunUhfScf(
            molecule, ops.overlap, ops.core, options, fockBuilder, coulomb, contribution);
    } else
    {
        qcx::scf::RohfOptions options;
        options.maxIterations = 400;
        // The unshifted loop oscillates on this cation for 400 iterations;
        // the shift moves the diagonalization only, so the fixed point is
        // the unshifted one.
        options.useLevelShift = true;
        options.levelShiftOpen = 0.3;
        options.levelShiftVirtual = 0.6;
        options.energyTolerance = energyTolerance;
        options.densityTolerance = densityTolerance;
        result = qcx::scf::RunRohfScf(
            molecule, ops.overlap, ops.core, options, fockBuilder, coulomb, contribution);
    }

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    if (focksOut != nullptr && method.Kind() == SpinReferenceKind::kUnrestricted)
    {
        // The Focks at the RETURNED densities: the matrices the stationarity
        // residual is measured against (one more build, the run's own
        // builder).
        const auto focks = fockBuilder(result->densityAlpha, result->densityBeta);

        if (!focks.has_value())
        {
            return std::unexpected(focks.error());
        }

        *focksOut = *focks;
    }

    return qcx::scf::ExtractSpinGradientReference(*result, method.Kind(), numAlpha, numBeta);
}

/// The gradient options: the kNormal preset, plus the functional's keys on
/// a Kohn-Sham row.
/// \param method The method.
/// \returns The options.
TotalGradientOptions MakeOptions(const MethodCase& method) {
    TotalGradientOptions options;
    options.eri.accuracy = qcx::integrals::AccuracyPreset::kNormal;

    if (!method.functional.empty())
    {
        options.xc = TotalGradientXcOptions{
            std::string(method.functional), kKohnShamGrid, kKohnShamScreen, {}};
    }

    return options;
}

/// The central difference of the method's total energy, every coordinate.
/// \param basis The basis set.
/// \param method The method.
/// \returns The 3N gradient, or an Error.
qcx::Result<Eigen::VectorXd> FiniteDifferenceGradient(const qcx::basisset::BasisSet& basis,
                                                      const MethodCase& method) {
    Eigen::VectorXd gradient(static_cast<Eigen::Index>(3 * kNumAtoms));

    for (std::size_t coordinate = 0; coordinate < 3 * kNumAtoms; ++coordinate)
    {
        std::array<double, 2> energies{};

        for (std::size_t side = 0; side < 2; ++side)
        {
            const auto molecule = MakeCation(coordinate, side == 0 ? kStep : -kStep);

            if (!molecule.has_value())
            {
                return std::unexpected(molecule.error());
            }

            const auto reference = MakeSpinReference(*molecule, basis, method);

            if (!reference.has_value())
            {
                return std::unexpected(reference.error());
            }

            energies[side] = reference->totalEnergy;
        }

        gradient(static_cast<Eigen::Index>(coordinate)) =
            (energies[0] - energies[1]) / (2.0 * kStep);
    }

    return gradient;
}

/// \param matrix A matrix.
/// \returns Its rank-2 CPU tensor.
qcx::memory::Tensor<double, 2, qcx::backend::CpuTag> TensorOf(const Eigen::MatrixXd& matrix) {
    auto tensor = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create(
        {static_cast<std::size_t>(matrix.rows()), static_cast<std::size_t>(matrix.cols())});
    EXPECT_TRUE(tensor.has_value());

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < matrix.cols(); ++column)
        {
            (*tensor)(static_cast<std::size_t>(row), static_cast<std::size_t>(column)) =
                matrix(row, column);
        }
    }

    tensor->MarkHostDirty();
    return std::move(*tensor);
}

/// \param matrix A matrix.
/// \returns Its entries, row-major.
std::vector<double> RowMajor(const Eigen::MatrixXd& matrix) {
    std::vector<double> flat(static_cast<std::size_t>(matrix.size()), 0.0);

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < matrix.cols(); ++column)
        {
            flat[static_cast<std::size_t>(row * matrix.cols() + column)] = matrix(row, column);
        }
    }

    return flat;
}

/// The converged neutral RHF reference at the same geometry. The gate is
/// 1e-12/1e-10, off the ladder, because the finite-difference tests
/// differentiate this energy and a looser gate puts the FD noise above the
/// tested bar.
/// \param basis The basis set.
/// \returns The closed-shell reference, or an Error.
qcx::Result<qcx::scf::ScfGradientReference> MakeClosedShellReference(
    const qcx::basisset::BasisSet& basis) {
    const auto molecule = MakeMolecule(kReferenceCoordinates, 0, 1);

    if (!molecule.has_value())
    {
        return std::unexpected(molecule.error());
    }

    const auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, basis);
    const auto kinetic = qcx::integrals::BuildKineticMatrix(*molecule, basis);
    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(*molecule, basis);
    const auto eri = qcx::integrals::BuildEriTensorGeneral(*molecule, basis);

    if (!overlap.has_value() || !kinetic.has_value() || !nuclear.has_value() || !eri.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the fixture's integral build failed"});
    }

    qcx::scf::RhfOptions options;
    options.maxIterations = 300;
    options.energyTolerance = 1e-12;
    options.densityTolerance = 1e-10;
    const auto result = qcx::scf::RunRhfScf(
        *molecule, ToMatrix(*overlap), ToMatrix(*kinetic) + ToMatrix(*nuclear), *eri, options);

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    return qcx::scf::ExtractGradientReference(*result, 5);
}

// --- a closed shell read by spin -----------------------------------------

// The Lagrangian of a closed shell viewed by spin is 1/2 D F D to the bit:
// every rescaling between the two expressions is a power of two.
TEST(SpinGradientTest, TheClosedShellLagrangianIsHalfDFDToTheBit) {
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto closed = MakeClosedShellReference(*basis);
    ASSERT_TRUE(closed.has_value()) << closed.error().message;
    const SpinGradientReference spin = qcx::scf::ToSpinGradientReference(*closed);

    // Any symmetric matrix stands in for the Fock: the identity is algebra.
    Eigen::MatrixXd fock = Eigen::MatrixXd::Random(kNumBasis, kNumBasis);
    fock = (0.5 * (fock + fock.transpose())).eval();
    const Eigen::MatrixXd expected = 0.5 * (closed->density * fock * closed->density);
    const Eigen::MatrixXd lagrangian = qcx::scf::AssembleLagrangian(spin, fock, fock);

    for (Eigen::Index row = 0; row < expected.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < expected.cols(); ++column)
        {
            EXPECT_EQ(lagrangian(row, column), expected(row, column));
        }
    }
}

// The spin walk at equal halves of a closed-shell density keeps every screen
// predicate, so its Coulomb skeleton is the closed-shell walk's to the bit and
// its exchange skeleton and energy are exactly half of that walk's (the
// closed-shell walk carries 1/2 Tr(D K[D]) of the spin-summed D; the spin walk
// sum_s 1/2 Tr(D_s K[D_s]) = 1/4 Tr(D K[D])). Screening on and off.
TEST(SpinGradientTest, TheSpinWalkAtEqualHalvesIsTheClosedShellWalk) {
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto closed = MakeClosedShellReference(*basis);
    ASSERT_TRUE(closed.has_value()) << closed.error().message;
    const auto molecule = MakeMolecule(kReferenceCoordinates, 0, 1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    const Eigen::MatrixXd half = 0.5 * closed->density;
    const std::vector<double> coefficients = RowMajor(closed->coefficients);

    for (const bool screen : {true, false})
    {
        qcx::integrals::TwoElectronFockDerivativeOptions options;
        options.accuracy = qcx::integrals::AccuracyPreset::kNormal;
        options.useDensityScreening = screen;
        const auto reference = qcx::integrals::ComputeTwoElectronSkeletonGradient(
            *molecule, *basis, TensorOf(closed->density), coefficients, kNumBasis, options);
        ASSERT_TRUE(reference.has_value()) << reference.error().message;
        const auto spin = qcx::integrals::ComputeTwoElectronSpinSkeletonGradient(*molecule,
                                                                                 *basis,
                                                                                 TensorOf(half),
                                                                                 TensorOf(half),
                                                                                 coefficients,
                                                                                 coefficients,
                                                                                 kNumBasis,
                                                                                 options);
        ASSERT_TRUE(spin.has_value()) << spin.error().message;

        EXPECT_EQ(spin->counts.quartets, reference->counts.quartets);
        EXPECT_EQ(spin->counts.screenedQuartets, reference->counts.screenedQuartets);
        EXPECT_EQ(spin->coulombEnergy, reference->coulombEnergy);
        EXPECT_EQ(spin->exchangeEnergy, 0.5 * reference->exchangeEnergy);

        for (Eigen::Index coordinate = 0; coordinate < reference->coulombSkeleton.size();
             ++coordinate)
        {
            EXPECT_EQ(spin->coulombSkeleton(coordinate), reference->coulombSkeleton(coordinate));
            EXPECT_EQ(spin->exchangeSkeleton(coordinate),
                      0.5 * reference->exchangeSkeleton(coordinate));
        }
    }
}

// The open-shell entry on a closed shell gives the closed-shell entry's
// gradient. The two differ only in how the Fock is assembled (the split
// Coulomb-only and exchange-only builds against the fused build), so the
// agreement is to rounding.
TEST(SpinGradientTest, TheSpinEntryOnAClosedShellIsTheClosedShellGradient) {
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto closed = MakeClosedShellReference(*basis);
    ASSERT_TRUE(closed.has_value()) << closed.error().message;
    const auto molecule = MakeMolecule(kReferenceCoordinates, 0, 1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    const MethodCase hartreeFock{Method::kUhf, {}};
    const auto expected =
        ComputeTotalGradient(*molecule, *basis, *closed, MakeOptions(hartreeFock));
    ASSERT_TRUE(expected.has_value()) << expected.error().message;

    for (const SpinReferenceKind kind : {SpinReferenceKind::kRestrictedClosedShell,
                                         SpinReferenceKind::kUnrestricted,
                                         SpinReferenceKind::kRestrictedOpenShell})
    {
        SpinGradientReference spin = qcx::scf::ToSpinGradientReference(*closed);
        spin.kind = kind;
        const auto gradient =
            ComputeTotalGradient(*molecule, *basis, spin, MakeOptions(hartreeFock));
        ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
        EXPECT_NEAR(gradient->stationarityResidual, expected->stationarityResidual, 1e-12);
        EXPECT_LT((gradient->gradient - expected->gradient).cwiseAbs().maxCoeff(), 1e-12);
        EXPECT_LT(
            (gradient->terms.energyWeighted - expected->terms.energyWeighted).cwiseAbs().maxCoeff(),
            1e-12);
    }
}

// --- the open-shell methods against their own energies --------------------

/// The ladder's open-shell rows.
std::vector<MethodCase> OpenShellMethods() {
    return {{Method::kUhf, {}},
            {Method::kRohf, {}},
            {Method::kUks, "pbe0"},
            {Method::kUks, "pbe"},
            {Method::kUks, "b3lyp"},
            {Method::kRoks, "pbe0"}};
}

/// \param method The method.
/// \returns Its name for a failure message.
std::string Name(const MethodCase& method) {
    const char* names[] = {"uhf", "rohf", "uks", "roks"};
    std::string name = names[static_cast<int>(method.method)];

    if (!method.functional.empty())
    {
        name += "-" + std::string(method.functional);
    }

    return name;
}

// Each open-shell method's analytic gradient against the central difference
// of its own SCF energy, with the sum rule on the same numbers.
TEST(SpinGradientTest, EachOpenShellGradientIsItsEnergysDerivative) {
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    for (const MethodCase& method : OpenShellMethods())
    {
        SCOPED_TRACE(Name(method));
        const auto reference = MakeSpinReference(*molecule, *basis, method);
        ASSERT_TRUE(reference.has_value()) << reference.error().message;
        const auto gradient =
            ComputeTotalGradient(*molecule, *basis, *reference, MakeOptions(method));
        ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
        const auto difference = FiniteDifferenceGradient(*basis, method);
        ASSERT_TRUE(difference.has_value()) << difference.error().message;

        const double deviation = (gradient->gradient - *difference).cwiseAbs().maxCoeff();
        std::cout << Name(method) << ": max|analytic - FD| = " << deviation
                  << ", stationarity = " << gradient->stationarityResidual
                  << ", energy residual = " << gradient->energyResidual
                  << ", <S^2> = " << gradient->spinSquared.value_or(-1.0) << '\n';
        EXPECT_LT(deviation, kFiniteDifferenceTolerance);
        EXPECT_EQ(gradient->referenceKind, method.Kind());
        EXPECT_EQ(gradient->numOccupied, 5U);
        EXPECT_EQ(gradient->numOccupiedBeta, 4U);
        ASSERT_TRUE(gradient->spinSquared.has_value());

        // Translational invariance: the forces on the atoms sum to zero in
        // each direction. The grid term carries its weight derivatives, so the
        // Kohn-Sham rows hold it too, to the grid's own rounding.
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            double sum = 0.0;

            for (std::size_t atom = 0; atom < kNumAtoms; ++atom)
            {
                sum += gradient->gradient(static_cast<Eigen::Index>(3 * atom + direction));
            }

            EXPECT_LT(std::abs(sum), method.functional.empty() ? 1e-10 : 1e-6);
        }
    }
}

// Two plausible wrong formulas fail the same difference: the beta channel's
// Lagrangian dropped (W = D_a F_a D_a), and the exchange skeleton of the
// spin-summed density (the closed-shell formula -1/4 Tr(D_t K[D_t]) applied
// to an open shell). Each is formed from the shipped gradient by replacing
// one term, so a pass here would mean the difference cannot see that term.
TEST(SpinGradientTest, ABrokenOpenShellFormulaFailsTheFiniteDifference) {
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const MethodCase method{Method::kUhf, {}};
    const auto reference = MakeSpinReference(*molecule, *basis, method);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const auto gradient = ComputeTotalGradient(*molecule, *basis, *reference, MakeOptions(method));
    ASSERT_TRUE(gradient.has_value()) << gradient.error().message;
    const auto difference = FiniteDifferenceGradient(*basis, method);
    ASSERT_TRUE(difference.has_value()) << difference.error().message;

    // The beta Lagrangian dropped: W' = W - D_b F_b D_b, with F_b the hand
    // contraction H + J[D_t] - K[D_b].
    const auto operands = MakeOperands(*molecule, *basis);
    ASSERT_TRUE(operands.has_value()) << operands.error().message;
    const Eigen::MatrixXd total = reference->TotalDensity();
    const Eigen::MatrixXd fockAlpha = operands->core + CoulombMatrix(operands->aoTensor, total) -
                                      ExchangeMatrix(operands->aoTensor, reference->densityAlpha);
    const Eigen::MatrixXd alphaOnly = reference->densityAlpha * fockAlpha * reference->densityAlpha;
    const auto broken = qcx::integrals::ComputeOneElectronGradient(
        *molecule, *basis, TensorOf(total), TensorOf(alphaOnly));
    ASSERT_TRUE(broken.has_value()) << broken.error().message;
    const Eigen::VectorXd droppedBeta =
        gradient->gradient - gradient->terms.energyWeighted - broken->overlapGradient;
    const double droppedDeviation = (droppedBeta - *difference).cwiseAbs().maxCoeff();

    // The spin-summed exchange: -1/2 times the closed-shell walk's skeleton at
    // D_t, in place of -sum_s of the spin walk's.
    qcx::integrals::TwoElectronFockDerivativeOptions walkOptions;
    walkOptions.accuracy = qcx::integrals::AccuracyPreset::kNormal;
    const auto summed =
        qcx::integrals::ComputeTwoElectronSkeletonGradient(*molecule,
                                                           *basis,
                                                           TensorOf(total),
                                                           RowMajor(reference->coefficientsAlpha),
                                                           kNumBasis,
                                                           walkOptions);
    ASSERT_TRUE(summed.has_value()) << summed.error().message;
    const Eigen::VectorXd summedExchange =
        gradient->gradient - gradient->terms.exchange - 0.5 * summed->exchangeSkeleton;
    const double summedDeviation = (summedExchange - *difference).cwiseAbs().maxCoeff();

    std::cout << "beta Lagrangian dropped: " << droppedDeviation
              << "; spin-summed exchange: " << summedDeviation << '\n';
    EXPECT_GT(droppedDeviation, 1e3 * kFiniteDifferenceTolerance);
    EXPECT_GT(summedDeviation, 1e3 * kFiniteDifferenceTolerance);
}

// --- the gates and the extraction -----------------------------------------

// The stationarity gate reads the rotations the reference's kind allows. A
// restricted open-shell reference is stationary in its own rotations but not
// in the unrestricted ones (its alpha Fock's closed-virtual block alone is
// not zero), so read as unrestricted it is refused; and a loosely converged
// reference is refused under either reading.
TEST(SpinGradientTest, TheGateReadsTheReferencesOwnRotations) {
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const MethodCase rohf{Method::kRohf, {}};
    const auto reference = MakeSpinReference(*molecule, *basis, rohf);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;

    const auto accepted = ComputeTotalGradient(*molecule, *basis, *reference, MakeOptions(rohf));
    ASSERT_TRUE(accepted.has_value()) << accepted.error().message;

    SpinGradientReference misread = *reference;
    misread.kind = SpinReferenceKind::kUnrestricted;
    const auto refused = ComputeTotalGradient(*molecule, *basis, misread, MakeOptions(rohf));
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kInvalidArgument);
    EXPECT_EQ(refused.error().id, qcx::properties::refusal::kGradientNotStationary.id)
        << refused.error().message;

    const MethodCase uhf{Method::kUhf, {}};
    const auto loose = MakeSpinReference(*molecule, *basis, uhf, 1e-4, 1e-2);
    ASSERT_TRUE(loose.has_value()) << loose.error().message;
    TotalGradientOptions strict = MakeOptions(uhf);
    strict.stationarityTolerance = 1e-9;
    const auto refusedLoose = ComputeTotalGradient(*molecule, *basis, *loose, strict);
    ASSERT_FALSE(refusedLoose.has_value());
    EXPECT_EQ(refusedLoose.error().id, qcx::properties::refusal::kGradientNotStationary.id)
        << refusedLoose.error().message;
}

// The extraction refuses what the gradient cannot read: an unrestricted
// result stated as restricted open-shell (its channels are two orbital sets),
// counts that do not match the densities, and the closed-shell kind, which
// belongs to the restricted result.
TEST(SpinGradientTest, TheExtractionRefusesWhatTheGradientCannotRead) {
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto operands = MakeOperands(*molecule, *basis);
    ASSERT_TRUE(operands.has_value()) << operands.error().message;
    auto eri = qcx::integrals::BuildEriTensorGeneral(*molecule, *basis);
    ASSERT_TRUE(eri.has_value()) << eri.error().message;
    qcx::scf::UhfOptions options;
    options.energyTolerance = 1e-10;
    options.densityTolerance = 1e-8;
    const auto result =
        qcx::scf::RunUhfScf(*molecule, operands->overlap, operands->core, *eri, options);
    ASSERT_TRUE(result.has_value()) << result.error().message;
    ASSERT_TRUE(result->converged);

    EXPECT_TRUE(
        qcx::scf::ExtractSpinGradientReference(*result, SpinReferenceKind::kUnrestricted, 5, 4)
            .has_value());
    EXPECT_FALSE(qcx::scf::ExtractSpinGradientReference(
                     *result, SpinReferenceKind::kRestrictedOpenShell, 5, 4)
                     .has_value());
    EXPECT_FALSE(
        qcx::scf::ExtractSpinGradientReference(*result, SpinReferenceKind::kUnrestricted, 4, 5)
            .has_value());
    EXPECT_FALSE(
        qcx::scf::ExtractSpinGradientReference(*result, SpinReferenceKind::kUnrestricted, 6, 3)
            .has_value());
    EXPECT_FALSE(qcx::scf::ExtractSpinGradientReference(
                     *result, SpinReferenceKind::kRestrictedClosedShell, 5, 4)
                     .has_value());
}

// One derivative pass serves both spins: with the screen off, the spin walk
// differentiates every canonical quartet once, P(P + 1) / 2 for P shell
// pairs, the closed-shell walk's count.
TEST(SpinGradientTest, TheSpinWalkDifferentiatesEachQuartetOnce) {
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const MethodCase method{Method::kUhf, {}};
    const auto reference = MakeSpinReference(*molecule, *basis, method);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const auto pairs = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairs.has_value()) << pairs.error().message;

    qcx::integrals::TwoElectronFockDerivativeOptions options;
    options.useDensityScreening = false;
    const auto walked = qcx::integrals::ComputeTwoElectronSpinSkeletonGradient(
        *molecule,
        *basis,
        TensorOf(reference->densityAlpha),
        TensorOf(reference->densityBeta),
        RowMajor(reference->coefficientsAlpha),
        RowMajor(reference->coefficientsBeta),
        kNumBasis,
        options);
    ASSERT_TRUE(walked.has_value()) << walked.error().message;
    const std::size_t pairCount = pairs->pairs.size();
    EXPECT_EQ(walked->counts.quartets, pairCount * (pairCount + 1) / 2);
    EXPECT_EQ(walked->counts.screenedQuartets, 0U);
}

} // namespace

TEST(SpinGradientTest, ADiisSeamReferenceIsStationary) {
    // The seam loop's factored joint DIIS leaves the returned state
    // stationary. The per-spin extrapolation this replaced produced the Fock
    // pair of no single density (each spin's extrapolated Fock belonged to a
    // differently weighted total density), and the loop then met its density
    // gate about 1e-6 off stationarity - the defect the joint coefficient set
    // removes. The residual is the one the properties gate reads, measured
    // against the Focks rebuilt at the returned densities; the joint-DIIS
    // measurement reached 5.4e-10 (UHF) and 6.2e-10 (UKS-pbe0) on this
    // fixture with one polish step, and the gate is 1e-8.
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    for (const MethodCase& method :
         {MethodCase{Method::kUhf, {}}, MethodCase{Method::kUks, "pbe0"}})
    {
        SCOPED_TRACE(Name(method));
        std::pair<Eigen::MatrixXd, Eigen::MatrixXd> focks;
        const auto reference = MakeSpinReference(*molecule,
                                                 *basis,
                                                 method,
                                                 1e-12,
                                                 1e-10,
                                                 /*useDiis=*/true,
                                                 &focks);
        ASSERT_TRUE(reference.has_value()) << reference.error().message;
        ASSERT_FALSE(focks.first.size() == 0) << "the fixture did not return the Focks";

        const double residual =
            qcx::scf::SpinStationarityResidual(*reference, focks.first, focks.second);
        std::cout << Name(method) << ": seam DIIS stationarity = " << residual << '\n';
        EXPECT_LT(residual, 1e-8);
    }
}

// --- the density-pair walk -------------------------------------------------

/// `J(L, R) = 1/2 Tr(L J[R])` and `K(L, R) = 1/4 (Tr(L K[R]) + Tr(R K[L]))`
/// by hand over the AO tensor: the symmetrised `1/2 (L x R + R x L)` in every
/// Coulomb and exchange pattern, with the walk's 1/2 normalization.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters) - (left, right) reads as the pair it is.
std::pair<double, double> HandPairEnergies(const std::vector<double>& aoTensor,
                                           const Eigen::MatrixXd& left,
                                           const Eigen::MatrixXd& right) {
    const double coulomb = 0.25 * (left.cwiseProduct(CoulombMatrix(aoTensor, right)).sum() +
                                   right.cwiseProduct(CoulombMatrix(aoTensor, left)).sum());
    const double exchange = 0.25 * (left.cwiseProduct(ExchangeMatrix(aoTensor, right)).sum() +
                                    right.cwiseProduct(ExchangeMatrix(aoTensor, left)).sum());
    return {coulomb, exchange};
}

// A nonzero off-diagonal pair against the hand contraction: the alpha and
// beta densities of the cation as L and R, with weights that are not powers
// of two, beside a diagonal pair. Energies against the AO-tensor contraction
// at the geometry; skeletons against the central difference of the same hand
// contraction over displaced geometries at fixed L and R (h = 1e-4 Bohr); and
// the pair against the polarization identity J(L, R) = 1/2 (J(L+R) - J(L) -
// J(R)) through three diagonal walks, which shares no off-diagonal arithmetic
// with it.
TEST(SpinGradientTest, AnOffDiagonalPairIsItsHandContraction) {
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto reference = MakeSpinReference(*molecule, *basis, MethodCase{Method::kUhf, {}});
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const Eigen::MatrixXd& left = reference->densityAlpha;
    const Eigen::MatrixXd& right = reference->densityBeta;
    ASSERT_GT((left - right).cwiseAbs().maxCoeff(), 1e-2) << "the pair must be off-diagonal";

    Eigen::MatrixXd screenOrbitals(static_cast<Eigen::Index>(kNumBasis),
                                   static_cast<Eigen::Index>(2 * kNumBasis));
    screenOrbitals << reference->coefficientsAlpha, reference->coefficientsBeta;
    const std::vector<double> screen = RowMajor(screenOrbitals);
    constexpr double kCoulombWeight = 0.7;
    constexpr double kExchangeWeight = -0.3;
    constexpr double kDiagonalWeight = 0.45;

    const auto walk =
        [&](const Molecule& at,
            bool screened) -> qcx::Result<qcx::integrals::TwoElectronSkeletonGradient> {
        qcx::scf::GradientDensities densities;
        densities.pairs.push_back(
            qcx::scf::GradientDensityPair{left, right, kCoulombWeight, kExchangeWeight});
        densities.pairs.push_back(
            qcx::scf::GradientDensityPair{right, {}, kDiagonalWeight, kDiagonalWeight});
        TotalGradientOptions options;
        options.useDensityScreening = screened;
        return qcx::properties::ComputeTwoElectronGradientSkeleton(
            at, *basis, densities, screen, 2 * kNumBasis, options);
    };
    const auto handEnergies = [&](const Molecule& at) -> std::pair<double, double> {
        const auto ops = MakeOperands(at, *basis);
        EXPECT_TRUE(ops.has_value());
        const auto [crossJ, crossK] = HandPairEnergies(ops->aoTensor, left, right);
        const auto [diagJ, diagK] = HandPairEnergies(ops->aoTensor, right, right);
        return {kCoulombWeight * crossJ + kDiagonalWeight * diagJ,
                kExchangeWeight * crossK + kDiagonalWeight * diagK};
    };

    const auto [handCoulomb, handExchange] = handEnergies(*molecule);

    for (const bool screened : {false, true})
    {
        SCOPED_TRACE(screened ? "screened" : "unscreened");
        const auto walked = walk(*molecule, screened);
        ASSERT_TRUE(walked.has_value()) << walked.error().message;
        EXPECT_NEAR(walked->coulombEnergy, handCoulomb, screened ? 1e-10 : 1e-12);
        EXPECT_NEAR(walked->exchangeEnergy, handExchange, screened ? 1e-10 : 1e-12);
    }

    const auto walked = walk(*molecule, false);
    ASSERT_TRUE(walked.has_value()) << walked.error().message;
    constexpr double kStepBohr = 1e-4;
    double worst = 0.0;

    for (std::size_t coordinate = 0; coordinate < 3 * kNumAtoms; ++coordinate)
    {
        const auto plus = MakeCation(coordinate, kStepBohr);
        const auto minus = MakeCation(coordinate, -kStepBohr);
        ASSERT_TRUE(plus.has_value() && minus.has_value());
        const auto [plusJ, plusK] = handEnergies(*plus);
        const auto [minusJ, minusK] = handEnergies(*minus);
        const double coulombDifference = (plusJ - minusJ) / (2.0 * kStepBohr);
        const double exchangeDifference = (plusK - minusK) / (2.0 * kStepBohr);
        const auto entry = static_cast<Eigen::Index>(coordinate);
        worst = std::max({worst,
                          std::abs(walked->coulombSkeleton(entry) - coulombDifference),
                          std::abs(walked->exchangeSkeleton(entry) - exchangeDifference)});
        EXPECT_NEAR(walked->coulombSkeleton(entry), coulombDifference, 1e-8) << coordinate;
        EXPECT_NEAR(walked->exchangeSkeleton(entry), exchangeDifference, 1e-8) << coordinate;
    }

    std::cout << "[pair walk] worst |skeleton - central difference of the hand contraction| = "
              << worst << '\n';

    // The polarization identity through diagonal walks only.
    const auto diagonalWalk = [&](const Eigen::MatrixXd& density)
        -> qcx::Result<qcx::integrals::TwoElectronSkeletonGradient> {
        qcx::scf::GradientDensities densities;
        densities.pairs.push_back(qcx::scf::GradientDensityPair{density, {}, 1.0, 1.0});
        TotalGradientOptions options;
        options.useDensityScreening = false;
        return qcx::properties::ComputeTwoElectronGradientSkeleton(
            *molecule, *basis, densities, screen, 2 * kNumBasis, options);
    };
    const auto sum = diagonalWalk(left + right);
    const auto onlyLeft = diagonalWalk(left);
    const auto onlyRight = diagonalWalk(right);
    qcx::scf::GradientDensities cross;
    cross.pairs.push_back(qcx::scf::GradientDensityPair{left, right, 1.0, 1.0});
    TotalGradientOptions unscreened;
    unscreened.useDensityScreening = false;
    const auto crossWalk = qcx::properties::ComputeTwoElectronGradientSkeleton(
        *molecule, *basis, cross, screen, 2 * kNumBasis, unscreened);
    ASSERT_TRUE(sum.has_value() && onlyLeft.has_value() && onlyRight.has_value() &&
                crossWalk.has_value());
    const Eigen::VectorXd polarizedJ =
        0.5 * (sum->coulombSkeleton - onlyLeft->coulombSkeleton - onlyRight->coulombSkeleton);
    const Eigen::VectorXd polarizedK =
        0.5 * (sum->exchangeSkeleton - onlyLeft->exchangeSkeleton - onlyRight->exchangeSkeleton);
    EXPECT_LT((crossWalk->coulombSkeleton - polarizedJ).cwiseAbs().maxCoeff(), 1e-12);
    EXPECT_LT((crossWalk->exchangeSkeleton - polarizedK).cwiseAbs().maxCoeff(), 1e-12);
}

// G-T7: a closed shell through the pair list is the closed-shell walk to the
// bit. The pair (D, D, 1, 1/2) carries the closed shell's energy weights, so
// its Coulomb skeleton and energy are the closed-shell entry's bits and its
// exchange ones exactly one half of them; the screened and retained quartet
// counts are the same.
TEST(SpinGradientTest, AClosedShellPairIsTheClosedShellWalkToTheBit) {
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto closed = MakeClosedShellReference(*basis);
    ASSERT_TRUE(closed.has_value()) << closed.error().message;
    const auto molecule = MakeMolecule(kReferenceCoordinates, 0, 1);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const std::vector<double> coefficients = RowMajor(closed->coefficients);

    for (const bool screened : {true, false})
    {
        SCOPED_TRACE(screened ? "screened" : "unscreened");
        qcx::integrals::TwoElectronFockDerivativeOptions walkOptions;
        walkOptions.useDensityScreening = screened;
        const auto reference = qcx::integrals::ComputeTwoElectronSkeletonGradient(
            *molecule, *basis, TensorOf(closed->density), coefficients, kNumBasis, walkOptions);
        ASSERT_TRUE(reference.has_value()) << reference.error().message;

        qcx::scf::GradientDensities densities;
        densities.pairs.push_back(qcx::scf::GradientDensityPair{closed->density, {}, 1.0, 0.5});
        TotalGradientOptions options;
        options.useDensityScreening = screened;
        const auto paired = qcx::properties::ComputeTwoElectronGradientSkeleton(
            *molecule, *basis, densities, coefficients, kNumBasis, options);
        ASSERT_TRUE(paired.has_value()) << paired.error().message;

        for (Eigen::Index entry = 0; entry < reference->coulombSkeleton.size(); ++entry)
        {
            EXPECT_EQ(paired->coulombSkeleton(entry), reference->coulombSkeleton(entry)) << entry;
            EXPECT_EQ(paired->exchangeSkeleton(entry), 0.5 * reference->exchangeSkeleton(entry))
                << entry;
        }

        EXPECT_EQ(paired->coulombEnergy, reference->coulombEnergy);
        EXPECT_EQ(paired->exchangeEnergy, 0.5 * reference->exchangeEnergy);
        EXPECT_EQ(paired->counts.quartets, reference->counts.quartets);
        EXPECT_EQ(paired->counts.screenedQuartets, reference->counts.screenedQuartets);
    }
}

// The instrument cannot see qcx::memory::Tensor storage,
// so the open-shell gradient proves it builds no dense two-electron tensor
// the way the closed-shell one does (TotalGradientTest.
// TheGradientBuildsNoDenseTensor): with the admission cap at one byte every
// open-shell method's gradient is assembled and is the default-cap gradient
// to the bit, because no path it takes reads the cap. Three methods cover
// every branch the cap could hide in: both reference kinds, exact exchange,
// and the exchange-correlation term.
TEST(SpinGradientTest, TheOpenShellGradientBuildsNoDenseTensor) {
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const std::vector<MethodCase> methods{
        {Method::kUhf, {}}, {Method::kRohf, {}}, {Method::kRoks, "pbe0"}};

    for (const MethodCase& method : methods)
    {
        SCOPED_TRACE(Name(method));
        const auto reference = MakeSpinReference(*molecule, *basis, method);
        ASSERT_TRUE(reference.has_value()) << reference.error().message;
        const auto atDefault =
            ComputeTotalGradient(*molecule, *basis, *reference, MakeOptions(method));
        ASSERT_TRUE(atDefault.has_value()) << atDefault.error().message;
        TotalGradientOptions options = MakeOptions(method);
        options.eri.maxTensorBytes = 1;
        const auto gradient = ComputeTotalGradient(*molecule, *basis, *reference, options);
        ASSERT_TRUE(gradient.has_value()) << gradient.error().message;

        for (Eigen::Index entry = 0; entry < gradient->gradient.size(); ++entry)
        {
            EXPECT_EQ(gradient->gradient(entry), atDefault->gradient(entry)) << entry;
        }
    }
}

// The RI slot is named and refused by name: a correlated gradient that filled
// it gets no number with its non-separable term missing.
TEST(SpinGradientTest, TheRiSlotIsRefusedByName) {
    const auto basis = MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto molecule = MakeCation();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto reference = MakeSpinReference(*molecule, *basis, MethodCase{Method::kUhf, {}});
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    qcx::scf::GradientDensities densities = qcx::scf::SpinGradientDensities(*reference);
    densities.ri = qcx::scf::RiTwoParticleDensity{};
    const std::vector<double> coefficients = RowMajor(reference->coefficientsAlpha);
    const auto refused = qcx::properties::ComputeTwoElectronGradientSkeleton(
        *molecule, *basis, densities, coefficients, kNumBasis);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_NE(refused.error().message.find("properties.gradient-ri-two-particle"),
              std::string::npos)
        << refused.error().message;
    EXPECT_NE(refused.error().message.find("Phase 3"), std::string::npos)
        << refused.error().message;
}
