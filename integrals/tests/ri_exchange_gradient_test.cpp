// The RI exchange gradient tests (ri_exchange_gradient.hpp). In the order the
// acceptance rests on them:
//
//  - the gradient against the central finite difference of the call's own
//    energy, on a low-symmetry displaced H2O, so no entry is zero by symmetry;
//  - the same finite difference with the metric term dropped must FAIL: the
//    control that proves the finite difference can see the term;
//  - the call's energy against the composed full-RI builder's exchange half,
//    so the functional differentiated is the one the ri_jk SCF converges;
//  - an exact fit on H2: with a density supported on one centre every
//    product the exchange energy reads is a one-centre product the
//    auxiliary span holds, so the fitted energy and gradient equal the
//    four-index ones to the arithmetic;
//  - the translation sums.
#include "h2_sto3g.hpp"
#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/ri_engine.hpp"
#include "qcx/integrals/ri_exchange_gradient.hpp"
#include "qcx/integrals/ri_full_fock.hpp"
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
#include <filesystem>
#include <gtest/gtest.h>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

/// The five-point central-difference step. Measured on the water fixture:
/// the two-point difference at h = 1e-5 misses by 1.7e-7 (the fitted energy
/// carries the metric solve's roundoff, amplified by its condition number,
/// so the cancellation term is not eps E / h) and at h = 1e-3 by 3.4e-7 (the
/// O(h^2) truncation). The five-point stencil's truncation is O(h^4), so a
/// large step keeps both terms two decades below the bar.
constexpr double kFiniteDifferenceStep = 1e-3;

/// The package's bar for the analytic-versus-finite-difference gradient.
constexpr double kFiniteDifferenceTolerance = 1e-7;

/// The exact fit's bar: the two paths differ by the arithmetic alone.
constexpr double kExactFitTolerance = 1e-10;

/// The control's floor: a metric-dropped gradient must miss the finite
/// difference by at least this much, two decades above the bar, or the
/// fixture cannot tell the two gradients apart.
constexpr double kControlFloor = 1e-5;

/// The symmetry-breaking displacement of the water, one triple per atom.
constexpr std::array<double, 9> kBaseShifts = {
    0.013, -0.007, 0.019, -0.011, 0.017, -0.023, 0.029, -0.013, 0.011};

/// One primitive s and p per hydrogen of exponent 1: a one-centre product
/// is one primitive of exponent 2 of the matching angular momentum.
inline constexpr std::string_view kExactFitOrbital = R"(BASIS "ao basis" SPHERICAL PRINT
H    S
      1.0     1.0
H    P
      1.0     1.0
END
)";

/// The s and p of exponent 2 at each hydrogen: the span of every one-centre
/// s-s and s-p product.
inline constexpr std::string_view kExactFitAuxiliary = R"(BASIS "ao basis" SPHERICAL PRINT
H    S
      2.0     1.0
H    P
      2.0     1.0
END
)";

std::string ShortDouble(double value) {
    char text[32] = {};
    std::snprintf(text, sizeof(text), "%.3e", value);
    return text;
}

/// The geometry with the given flat coordinates moved.
qcx::Result<qcx::molecule::Molecule> Moved(const qcx::molecule::Molecule& base,
                                           std::size_t flat,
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

    (*coordinates)(flat / 3, flat % 3) += delta;
    coordinates->MarkHostDirty();
    auto moved = qcx::molecule::Molecule::Create(
        base.Atoms(), std::move(*coordinates), base.Charge(), base.Multiplicity());

    if (!moved.has_value())
    {
        return moved;
    }

    // The finite difference indexes atoms by position: a canonical
    // renumbering would silently differentiate another coordinate.
    for (std::size_t atom = 0; atom < base.AtomCount(); ++atom)
    {
        const double expected =
            base.CoordinatesBohr()(atom, flat % 3) + (atom == flat / 3 ? delta : 0.0);

        if (moved->CoordinatesBohr()(atom, flat % 3) != expected)
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                              "the displacement renumbered the atoms"});
        }
    }

    return moved;
}

/// The water with the symmetry-breaking shifts applied.
qcx::Result<qcx::molecule::Molecule> ShiftedWater() {
    auto base = qcx::testing::MakeH2oSto3g();

    if (!base.has_value())
    {
        return base;
    }

    qcx::molecule::Molecule current = std::move(*base);

    for (std::size_t flat = 0; flat < kBaseShifts.size(); ++flat)
    {
        auto next = Moved(current, flat, kBaseShifts[flat]);

        if (!next.has_value())
        {
            return next;
        }

        current = std::move(*next);
    }

    return current;
}

/// The core-Hamiltonian density and its occupied block: a fixed symmetric
/// density that needs no SCF module.
struct CoreReference {
    Eigen::MatrixXd density; ///< D = 2 C_occ C_occ^T.
    Eigen::MatrixXd occupied; ///< C_occ.
};

qcx::Result<CoreReference> CoreDensity(const qcx::molecule::Molecule& molecule,
                                       const qcx::basisset::BasisSet& basisSet) {
    auto overlap = qcx::integrals::BuildOverlapMatrix(molecule, basisSet);
    auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basisSet);
    auto attraction = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basisSet);

    if (!overlap.has_value() || !kinetic.has_value() || !attraction.has_value())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "the one-electron matrices failed"});
    }

    const Eigen::MatrixXd core =
        qcx::testing::ToMatrix(*kinetic) + qcx::testing::ToMatrix(*attraction);
    const Eigen::GeneralizedSelfAdjointEigenSolver<Eigen::MatrixXd> solver(
        core, qcx::testing::ToMatrix(*overlap));
    const Eigen::Index occupied = molecule.ElectronCount() / 2;
    CoreReference reference;
    reference.occupied = solver.eigenvectors().leftCols(occupied);
    reference.density = 2.0 * reference.occupied * reference.occupied.transpose();
    return reference;
}

qcx::Result<qcx::basisset::BasisSet> VendoredAux(const char* directory) {
    const std::filesystem::path root(QcxBasisDataDir);
    return qcx::basisset::ParseNwchemDirectoryFiltered((root / directory).string(),
                                                       std::array<int, 2>{1, 8});
}

/// The fitted exchange energy of one geometry, through the gradient entry.
qcx::Result<double> FittedEnergy(const qcx::molecule::Molecule& molecule,
                                 const qcx::basisset::BasisSet& basis,
                                 const qcx::basisset::BasisSet& aux,
                                 const CpuTensor2& density) {
    auto walked = qcx::integrals::ComputeRiExchangeGradient(molecule, basis, aux, density);

    if (!walked.has_value())
    {
        return std::unexpected(walked.error());
    }

    return walked->energy;
}

/// The five-point central finite difference of the fitted energy, every
/// coordinate.
qcx::Result<Eigen::VectorXd> FiniteDifference(const qcx::molecule::Molecule& molecule,
                                              const qcx::basisset::BasisSet& basis,
                                              const qcx::basisset::BasisSet& aux,
                                              const CpuTensor2& density) {
    Eigen::VectorXd gradient(static_cast<Eigen::Index>(3 * molecule.AtomCount()));

    for (std::size_t flat = 0; flat < 3 * molecule.AtomCount(); ++flat)
    {
        std::array<double, 4> energies{};
        constexpr std::array<double, 4> kOffsets = {2.0, 1.0, -1.0, -2.0};

        for (std::size_t k = 0; k < kOffsets.size(); ++k)
        {
            auto moved = Moved(molecule, flat, kOffsets[k] * kFiniteDifferenceStep);

            if (!moved.has_value())
            {
                return std::unexpected(moved.error());
            }

            auto energy = FittedEnergy(*moved, basis, aux, density);

            if (!energy.has_value())
            {
                return std::unexpected(energy.error());
            }

            energies[k] = *energy;
        }

        gradient(static_cast<Eigen::Index>(flat)) =
            (-energies[0] + 8.0 * energies[1] - 8.0 * energies[2] + energies[3]) /
            (12.0 * kFiniteDifferenceStep);
    }

    return gradient;
}

double WorstTranslationSum(const Eigen::VectorXd& gradient, std::size_t atoms) {
    double worst = 0.0;

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        double sum = 0.0;

        for (std::size_t atom = 0; atom < atoms; ++atom)
        {
            sum += gradient(static_cast<Eigen::Index>(3 * atom + axis));
        }

        worst = std::max(worst, std::abs(sum));
    }

    return worst;
}

} // namespace

/// The gradient is the derivative of the energy the same call returns, and
/// the metric-dropped control is not: the finite difference must see the
/// metric term, or the pass proves nothing about it.
TEST(RiExchangeGradientTest, TheGradientIsTheDerivativeOfItsOwnEnergyAndTheControlFails) {
    auto molecule = ShiftedWater();

    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();

    ASSERT_TRUE(basis.has_value()) << basis.error().message;

    // cc-pVDZ as the auxiliary set: d on oxygen and p on hydrogen, inside a
    // capped build's engine cap, and an incomplete fit, so the metric term
    // is far from zero.
    auto aux = VendoredAux("cc-pvdz");

    ASSERT_TRUE(aux.has_value()) << aux.error().message;
    auto reference = CoreDensity(*molecule, *basis);

    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    auto density = qcx::testing::ToTensor(reference->density);

    ASSERT_TRUE(density.has_value()) << density.error().message;
    auto analytic = qcx::integrals::ComputeRiExchangeGradient(*molecule, *basis, *aux, *density);

    ASSERT_TRUE(analytic.has_value()) << analytic.error().message;
    auto numeric = FiniteDifference(*molecule, *basis, *aux, *density);

    ASSERT_TRUE(numeric.has_value()) << numeric.error().message;

    const double error = (analytic->gradient - *numeric).cwiseAbs().maxCoeff();
    const Eigen::VectorXd dropped = analytic->tensorTerm;
    const double controlError = (dropped - *numeric).cwiseAbs().maxCoeff();
    RecordProperty("fd_error", ShortDouble(error));
    RecordProperty("metric_dropped_fd_error", ShortDouble(controlError));
    RecordProperty("metric_term_max", ShortDouble(analytic->metricTerm.cwiseAbs().maxCoeff()));
    RecordProperty("energy", ShortDouble(analytic->energy));
    EXPECT_LT(error, kFiniteDifferenceTolerance);
    EXPECT_GT(controlError, kControlFloor)
        << "dropping the metric term must fail the finite difference, by far";
    // Both terms are translation invariant on their own (each is a sum of
    // integrals that only move together), so the identity checks the
    // coordinate bookkeeping of each walk, not the presence of the metric.
    EXPECT_LT(WorstTranslationSum(analytic->tensorTerm, molecule->AtomCount()), 1e-10);
    EXPECT_LT(WorstTranslationSum(analytic->metricTerm, molecule->AtomCount()), 1e-10);
}

/// The energy the gradient differentiates is the exchange the composed full-RI
/// builder (the ri_jk family) puts in its Fock: E_K = tr(D K_RI(rho)).
TEST(RiExchangeGradientTest, TheEnergyIsTheComposedBuildersExchange) {
    auto molecule = ShiftedWater();

    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();

    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto aux = VendoredAux("cc-pvdz");

    ASSERT_TRUE(aux.has_value()) << aux.error().message;
    auto reference = CoreDensity(*molecule, *basis);

    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    auto density = qcx::testing::ToTensor(reference->density);
    auto spatial = qcx::testing::ToTensor(0.5 * reference->density);
    const std::size_t n = static_cast<std::size_t>(reference->density.rows());
    auto zeroCore = qcx::testing::ToTensor(
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));

    ASSERT_TRUE(density.has_value() && spatial.has_value() && zeroCore.has_value());

    // kTight keeps the composed builder's Create-time Schwarz screen far below
    // the bar, so the two functionals differ by the arithmetic.
    qcx::integrals::RiEngineOptions engine;
    engine.accuracy = qcx::integrals::AccuracyPreset::kTight;
    auto builder =
        qcx::integrals::RiFullFockBuilder::Create(*molecule, *basis, *aux, *zeroCore, engine);

    ASSERT_TRUE(builder.has_value()) << builder.error().message;
    auto halves = builder->BuildFockHalves(*spatial, reference->occupied);

    ASSERT_TRUE(halves.has_value()) << halves.error().message;
    const double composed =
        (reference->density.cwiseProduct(qcx::testing::ToMatrix(halves->exchange))).sum();

    qcx::integrals::RiExchangeGradientOptions options;
    options.accuracy = qcx::integrals::AccuracyPreset::kTight;
    auto walked =
        qcx::integrals::ComputeRiExchangeGradient(*molecule, *basis, *aux, *density, options);

    ASSERT_TRUE(walked.has_value()) << walked.error().message;
    RecordProperty("composed_energy", ShortDouble(composed));
    RecordProperty("energy_gap", ShortDouble(std::abs(composed - walked->energy)));
    EXPECT_LT(std::abs(composed - walked->energy), 1e-10);
}

/// The exact fit: H2 with a density on one hydrogen only. Every product the
/// exchange energy reads pairs two functions of that centre, so it is an s or
/// a p of exponent 2 (an s-s or s-p product) or is contracted against one
/// (the p-p product only ever meets an s-s product), and the Coulomb-metric
/// fit reproduces each such integral exactly. Fitted equals four-index, for
/// the energy and for every gradient entry, at the arithmetic's level.
TEST(RiExchangeGradientTest, AnExactFitReproducesTheFourIndexExchange) {
    auto molecule = qcx::testing::MakeH2Sto3g();

    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::basisset::ParseNwchemText(kExactFitOrbital);

    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto aux = qcx::basisset::ParseNwchemText(kExactFitAuxiliary);

    ASSERT_TRUE(aux.has_value()) << aux.error().message;

    constexpr Eigen::Index kFunctions = 8;
    Eigen::MatrixXd density = Eigen::MatrixXd::Zero(kFunctions, kFunctions);
    density(0, 0) = 1.0;
    density(0, 1) = 0.5;
    density(1, 0) = 0.5;
    density(0, 3) = -0.25;
    density(3, 0) = -0.25;
    auto tensor = qcx::testing::ToTensor(density);

    ASSERT_TRUE(tensor.has_value()) << tensor.error().message;

    qcx::integrals::TwoElectronFockDerivativeOptions exactOptions;
    exactOptions.useDensityScreening = false;
    std::vector<double> identity(static_cast<std::size_t>(kFunctions * kFunctions), 0.0);

    for (Eigen::Index i = 0; i < kFunctions; ++i)
    {
        identity[static_cast<std::size_t>(i * kFunctions + i)] = 1.0;
    }

    auto exact = qcx::integrals::ComputeTwoElectronSkeletonGradient(
        *molecule, *basis, *tensor, identity, static_cast<std::size_t>(kFunctions), exactOptions);

    ASSERT_TRUE(exact.has_value()) << exact.error().message;
    qcx::integrals::RiExchangeGradientOptions options;
    options.metricFloorEpsilon = 0.0;
    auto fitted =
        qcx::integrals::ComputeRiExchangeGradient(*molecule, *basis, *aux, *tensor, options);

    ASSERT_TRUE(fitted.has_value()) << fitted.error().message;
    const double energyGap = std::abs(fitted->energy - exact->exchangeEnergy);
    const double gradientGap = (fitted->gradient - exact->exchangeSkeleton).cwiseAbs().maxCoeff();
    RecordProperty("exact_energy", ShortDouble(exact->exchangeEnergy));
    RecordProperty("energy_gap", ShortDouble(energyGap));
    RecordProperty("gradient_gap", ShortDouble(gradientGap));
    RecordProperty("metric_term_max", ShortDouble(fitted->metricTerm.cwiseAbs().maxCoeff()));
    EXPECT_GT(exact->exchangeEnergy, 0.1) << "the fixture must carry a real exchange energy";
    EXPECT_LT(energyGap, kExactFitTolerance);
    EXPECT_LT(gradientGap, kExactFitTolerance);

    // The control on the exact fit: the metric term is not small here, so the
    // three-index term alone misses the four-index gradient.
    const double droppedGap = (fitted->tensorTerm - exact->exchangeSkeleton).cwiseAbs().maxCoeff();
    RecordProperty("metric_dropped_gap", ShortDouble(droppedGap));
    EXPECT_GT(droppedGap, kControlFloor);
}

/// A dense-array request above the cap is refused before any integral runs.
TEST(RiExchangeGradientTest, TheDenseCapRefusesByName) {
    auto molecule = qcx::testing::MakeH2Sto3g();

    ASSERT_TRUE(molecule.has_value());
    auto basis = qcx::basisset::ParseNwchemText(kExactFitOrbital);
    auto aux = qcx::basisset::ParseNwchemText(kExactFitAuxiliary);

    ASSERT_TRUE(basis.has_value() && aux.has_value());
    auto tensor = qcx::testing::ToTensor(Eigen::MatrixXd::Identity(8, 8));

    ASSERT_TRUE(tensor.has_value());
    qcx::integrals::RiExchangeGradientOptions options;
    options.maxDenseBytes = 1;
    auto refused =
        qcx::integrals::ComputeRiExchangeGradient(*molecule, *basis, *aux, *tensor, options);

    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kOutOfMemory);
}
