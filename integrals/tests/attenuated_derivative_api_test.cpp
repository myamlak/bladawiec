// The public range-separated derivative entries: kernel-aware gradients
// against finite differences, the split Coulomb/exchange semantics, the
// legacy bit-identity, and the explicit route/warm-start refusals.
#include "h2_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using qcx::integrals::EriGradientOptions;
using qcx::integrals::KernelKind;
using qcx::integrals::KernelTerm;
using qcx::integrals::TwoElectronKernel;

constexpr double kFiniteDifferenceStep = 1e-5;
constexpr double kGradientTolerance = 1e-7;
constexpr double kHessianTolerance = 1e-6;
constexpr double kScreenTolerance = 1e-6;

struct Fixture {
    qcx::molecule::Molecule molecule;
    qcx::basisset::BasisSet basis;
    CpuTensor2 density;
    std::vector<double> coefficients;
    Eigen::MatrixXd matrix;
};

qcx::Result<Fixture> MakeFixture() {
    auto molecule = qcx::testing::MakeH2Sto3g();

    if (!molecule.has_value())
    {
        return std::unexpected(molecule.error());
    }

    auto basis = qcx::testing::MakeSto3gBasis();

    if (!basis.has_value())
    {
        return std::unexpected(basis.error());
    }

    auto density = CpuTensor2::Create({2, 2});

    if (!density.has_value())
    {
        return std::unexpected(density.error());
    }

    (*density)(0, 0) = 0.7;
    (*density)(0, 1) = 0.2;
    (*density)(1, 0) = 0.2;
    (*density)(1, 1) = 0.5;
    density->MarkHostDirty();
    Eigen::MatrixXd matrix(2, 2);
    matrix << 0.7, 0.2, 0.2, 0.5;
    return Fixture{std::move(*molecule),
                   std::move(*basis),
                   std::move(*density),
                   {1.0, 0.0, 0.0, 1.0},
                   std::move(matrix)};
}

qcx::Result<qcx::molecule::Molecule> Displaced(const qcx::molecule::Molecule& base,
                                               std::size_t coordinate,
                                               double delta) {
    auto coordinates = CpuTensor2::Create({base.AtomCount(), 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    const auto& source = base.CoordinatesBohr();

    for (std::size_t atom = 0; atom < base.AtomCount(); ++atom)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            (*coordinates)(atom, axis) = source(atom, axis);
        }
    }

    if (coordinate >= 3 * base.AtomCount())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "displaced coordinate out of range"});
    }

    (*coordinates)(coordinate / 3, coordinate % 3) += delta;
    coordinates->MarkHostDirty();
    return qcx::molecule::Molecule::Create(
        base.Atoms(), std::move(*coordinates), base.Charge(), base.Multiplicity());
}

TwoElectronKernel CamKernel() {
    auto kernel = TwoElectronKernel::Create(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.33}});
    return std::move(*kernel);
}

TwoElectronKernel ShortRangeKernel() {
    auto kernel = TwoElectronKernel::Create(
        {KernelTerm{KernelKind::kCoulomb, 1.0, 0.0}, KernelTerm{KernelKind::kErf, -1.0, 0.33}});
    return std::move(*kernel);
}

TwoElectronKernel ScaledCoulombKernel() {
    auto kernel = TwoElectronKernel::Create({KernelTerm{KernelKind::kCoulomb, 2.0, 0.0}});
    return std::move(*kernel);
}

qcx::Result<Fixture> MakeStretchedFixture() {
    auto base = MakeFixture();

    if (!base.has_value())
    {
        return std::unexpected(base.error());
    }

    auto moved = Displaced(base->molecule, 3, 12.0);

    if (!moved.has_value())
    {
        return std::unexpected(moved.error());
    }

    return Fixture{std::move(*moved),
                   std::move(base->basis),
                   std::move(base->density),
                   std::move(base->coefficients),
                   std::move(base->matrix)};
}

double SkeletonExchangeEnergy(const Fixture& fixture,
                              const qcx::molecule::Molecule& molecule,
                              const TwoElectronKernel& kernel) {
    qcx::integrals::TwoElectronFockDerivativeOptions options;
    options.useDensityScreening = false;
    options.exchangeKernel = kernel;
    auto skeleton = qcx::integrals::ComputeTwoElectronSkeletonGradient(
        molecule, fixture.basis, fixture.density, fixture.coefficients, 2, options);

    if (!skeleton.has_value())
    {
        return std::numeric_limits<double>::quiet_NaN();
    }

    return skeleton->exchangeEnergy;
}

// The AO exchange matrix K[D] of the fixture at one geometry, through the
// value engine's many-density K walk; the independent reference for the
// derivative blocks' finite differences.
qcx::Result<Eigen::MatrixXd> ExchangeFockMatrix(const Fixture& fixture,
                                                const qcx::molecule::Molecule& molecule,
                                                const TwoElectronKernel& kernel) {
    const auto n = static_cast<std::size_t>(fixture.matrix.rows());
    auto core = CpuTensor2::Create({n, n});

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    for (std::size_t row = 0; row < n; ++row)
    {
        for (std::size_t column = 0; column < n; ++column)
        {
            (*core)(row, column) = 0.0;
        }
    }

    core->MarkHostDirty();
    qcx::integrals::FockBuildOptions buildOptions;
    buildOptions.accuracy = qcx::integrals::AccuracyPreset::kTight;
    buildOptions.useCertifiedMixedPrecision = false;
    buildOptions.maxParallelChunks = 1;
    auto builder =
        qcx::integrals::DirectJkFockBuilder::Create(molecule, fixture.basis, *core, buildOptions);

    if (!builder.has_value())
    {
        return std::unexpected(builder.error());
    }

    const qcx::integrals::JkRequest request{
        &fixture.density, qcx::integrals::DensitySymmetry::kSymmetric, false, true};
    auto built =
        builder->BuildJkMany(std::span<const qcx::integrals::JkRequest>(&request, 1), &kernel);

    if (!built.has_value())
    {
        return std::unexpected(built.error());
    }

    return qcx::testing::ToMatrix(*built->matrices[0].exchange);
}

TEST(AttenuatedDerivativeApiTest, EriGradientWithKernelMatchesFiniteDifferences) {
    auto fixture = MakeFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;

    for (const TwoElectronKernel& kernel : {CamKernel(), ShortRangeKernel()})
    {
        EriGradientOptions options;
        options.useDensityScreening = false;
        options.kernel = kernel;
        auto gradient = qcx::integrals::ComputeEriGradient(
            fixture->molecule, fixture->basis, fixture->density, options);
        ASSERT_TRUE(gradient.has_value()) << gradient.error().message;

        for (std::size_t coordinate = 0; coordinate < 6; ++coordinate)
        {
            auto forward = Displaced(fixture->molecule, coordinate, kFiniteDifferenceStep);
            auto backward = Displaced(fixture->molecule, coordinate, -kFiniteDifferenceStep);
            ASSERT_TRUE(forward.has_value() && backward.has_value());
            auto plus = qcx::integrals::ComputeEriGradient(
                *forward, fixture->basis, fixture->density, options);
            auto minus = qcx::integrals::ComputeEriGradient(
                *backward, fixture->basis, fixture->density, options);
            ASSERT_TRUE(plus.has_value() && minus.has_value());
            const double difference =
                (plus->energy - minus->energy) / (2.0 * kFiniteDifferenceStep);
            EXPECT_NEAR(gradient->gradient(static_cast<Eigen::Index>(coordinate)),
                        difference,
                        kGradientTolerance)
                << "coordinate " << coordinate;
        }
    }
}

TEST(AttenuatedDerivativeApiTest, PureCoulombKernelKeepsTheLegacyGradientAndSkeleton) {
    auto fixture = MakeFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;

    EriGradientOptions legacyOptions;
    legacyOptions.useDensityScreening = false;
    auto legacy = qcx::integrals::ComputeEriGradient(
        fixture->molecule, fixture->basis, fixture->density, legacyOptions);
    ASSERT_TRUE(legacy.has_value()) << legacy.error().message;
    EriGradientOptions kernelOptions = legacyOptions;
    kernelOptions.kernel = TwoElectronKernel::Coulomb();
    auto kernel = qcx::integrals::ComputeEriGradient(
        fixture->molecule, fixture->basis, fixture->density, kernelOptions);
    ASSERT_TRUE(kernel.has_value()) << kernel.error().message;
    EXPECT_EQ(legacy->energy, kernel->energy);
    ASSERT_EQ(legacy->gradient.size(), kernel->gradient.size());

    for (Eigen::Index i = 0; i < legacy->gradient.size(); ++i)
    {
        EXPECT_EQ(legacy->gradient(i), kernel->gradient(i));
    }

    qcx::integrals::TwoElectronFockDerivativeOptions legacySkeletonOptions;
    legacySkeletonOptions.useDensityScreening = false;
    auto legacySkeleton = qcx::integrals::ComputeTwoElectronSkeletonGradient(fixture->molecule,
                                                                             fixture->basis,
                                                                             fixture->density,
                                                                             fixture->coefficients,
                                                                             2,
                                                                             legacySkeletonOptions);
    ASSERT_TRUE(legacySkeleton.has_value()) << legacySkeleton.error().message;
    qcx::integrals::TwoElectronFockDerivativeOptions kernelSkeletonOptions = legacySkeletonOptions;
    kernelSkeletonOptions.exchangeKernel = TwoElectronKernel::Coulomb();
    auto kernelSkeleton = qcx::integrals::ComputeTwoElectronSkeletonGradient(fixture->molecule,
                                                                             fixture->basis,
                                                                             fixture->density,
                                                                             fixture->coefficients,
                                                                             2,
                                                                             kernelSkeletonOptions);
    ASSERT_TRUE(kernelSkeleton.has_value()) << kernelSkeleton.error().message;
    EXPECT_EQ(legacySkeleton->coulombEnergy, kernelSkeleton->coulombEnergy);
    EXPECT_EQ(legacySkeleton->exchangeEnergy, kernelSkeleton->exchangeEnergy);
    ASSERT_EQ(legacySkeleton->coulombSkeleton.size(), kernelSkeleton->coulombSkeleton.size());
    ASSERT_EQ(legacySkeleton->exchangeSkeleton.size(), kernelSkeleton->exchangeSkeleton.size());

    for (Eigen::Index i = 0; i < legacySkeleton->coulombSkeleton.size(); ++i)
    {
        EXPECT_EQ(legacySkeleton->coulombSkeleton(i), kernelSkeleton->coulombSkeleton(i));
        EXPECT_EQ(legacySkeleton->exchangeSkeleton(i), kernelSkeleton->exchangeSkeleton(i));
    }
}

TEST(AttenuatedDerivativeApiTest, SkeletonAndFockExchangeKernelMatchFiniteDifferences) {
    auto fixture = MakeFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    const TwoElectronKernel kernel = CamKernel();

    qcx::integrals::TwoElectronFockDerivativeOptions options;
    options.useDensityScreening = false;
    options.exchangeKernel = kernel;
    auto skeleton = qcx::integrals::ComputeTwoElectronSkeletonGradient(
        fixture->molecule, fixture->basis, fixture->density, fixture->coefficients, 2, options);
    ASSERT_TRUE(skeleton.has_value()) << skeleton.error().message;

    auto fock = qcx::integrals::ComputeTwoElectronFockDerivative(
        fixture->molecule, fixture->basis, fixture->density, fixture->coefficients, 1, 1, options);
    ASSERT_TRUE(fock.has_value()) << fock.error().message;
    EXPECT_NEAR(fock->exchangeSkeleton(0), skeleton->exchangeSkeleton(0), 1e-12);

    for (std::size_t coordinate = 0; coordinate < 6; ++coordinate)
    {
        auto forward = Displaced(fixture->molecule, coordinate, kFiniteDifferenceStep);
        auto backward = Displaced(fixture->molecule, coordinate, -kFiniteDifferenceStep);
        ASSERT_TRUE(forward.has_value() && backward.has_value());
        const double plus = SkeletonExchangeEnergy(*fixture, *forward, kernel);
        const double minus = SkeletonExchangeEnergy(*fixture, *backward, kernel);
        const double difference = (plus - minus) / (2.0 * kFiniteDifferenceStep);
        EXPECT_NEAR(skeleton->exchangeSkeleton(static_cast<Eigen::Index>(coordinate)),
                    difference,
                    kGradientTolerance)
            << "coordinate " << coordinate;
    }

    qcx::integrals::TwoElectronFockDerivativeOptions screened = options;
    screened.useDensityScreening = true;
    auto screenedSkeleton = qcx::integrals::ComputeTwoElectronSkeletonGradient(
        fixture->molecule, fixture->basis, fixture->density, fixture->coefficients, 2, screened);
    ASSERT_TRUE(screenedSkeleton.has_value()) << screenedSkeleton.error().message;
    EXPECT_NEAR(screenedSkeleton->exchangeEnergy, skeleton->exchangeEnergy, 1e-9);
}

TEST(AttenuatedDerivativeApiTest, ExchangeFockDerivativeBlocksMatchFiniteDifferences) {
    auto fixture = MakeFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    const TwoElectronKernel kernel = CamKernel();
    qcx::integrals::TwoElectronFockDerivativeOptions options;
    options.useDensityScreening = false;
    options.exchangeKernel = kernel;
    auto fock = qcx::integrals::ComputeTwoElectronFockDerivative(
        fixture->molecule, fixture->basis, fixture->density, fixture->coefficients, 1, 1, options);
    ASSERT_TRUE(fock.has_value()) << fock.error().message;
    using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;
    const Eigen::MatrixXd coefficients =
        Eigen::Map<const RowMajor>(fixture->coefficients.data(), 2, 2);
    constexpr double kBlockTolerance = 1e-6;
    double worstVirtual = 0.0;
    double worstOccupied = 0.0;

    for (std::size_t coordinate = 0; coordinate < 6; ++coordinate)
    {
        auto forward = Displaced(fixture->molecule, coordinate, kFiniteDifferenceStep);
        auto backward = Displaced(fixture->molecule, coordinate, -kFiniteDifferenceStep);
        ASSERT_TRUE(forward.has_value() && backward.has_value());
        auto plus = ExchangeFockMatrix(*fixture, *forward, kernel);
        auto minus = ExchangeFockMatrix(*fixture, *backward, kernel);
        ASSERT_TRUE(plus.has_value()) << plus.error().message;
        ASSERT_TRUE(minus.has_value()) << minus.error().message;
        const Eigen::MatrixXd numeric = coefficients.transpose() *
                                        ((*plus - *minus) / (2.0 * kFiniteDifferenceStep)) *
                                        coefficients;
        const Eigen::Index row = static_cast<Eigen::Index>(coordinate);
        worstVirtual =
            std::max(worstVirtual, std::abs(fock->exchangeOccupiedVirtual(row, 0) - numeric(1, 0)));
        worstOccupied = std::max(worstOccupied,
                                 std::abs(fock->exchangeOccupiedOccupied(row, 0) - numeric(0, 0)));
    }

    EXPECT_LT(worstVirtual, kBlockTolerance);
    EXPECT_LT(worstOccupied, kBlockTolerance);
}

TEST(AttenuatedDerivativeApiTest, WarmStartAndOutsideConeRefuseByName) {
    auto fixture = MakeFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    qcx::integrals::TwoElectronFockDerivativeOptions options;
    options.exchangeKernel = CamKernel();
    options.warmStart.pairValues.assign(3, 0.0);
    options.warmStart.pairDerivatives.assign(3, 0.0);
    auto refused = qcx::integrals::ComputeTwoElectronFockDerivative(
        fixture->molecule, fixture->basis, fixture->density, fixture->coefficients, 1, 1, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id,
              qcx::integrals::refusal::kRangeSeparatedDerivativeWarmStartUnserved.id);

    auto outsideCone = TwoElectronKernel::Create(
        {KernelTerm{KernelKind::kCoulomb, 0.1, 0.0}, KernelTerm{KernelKind::kErf, -0.2, 0.33}});
    ASSERT_TRUE(outsideCone.has_value());
    EriGradientOptions gradientOptions;
    gradientOptions.kernel = *outsideCone;
    auto rejected = qcx::integrals::ComputeEriGradient(
        fixture->molecule, fixture->basis, fixture->density, gradientOptions);
    ASSERT_FALSE(rejected.has_value());
    EXPECT_EQ(rejected.error().id, qcx::integrals::refusal::kKernelKindUnserved.id);
}

TEST(AttenuatedDerivativeApiTest, PairExchangeHessianMatchesSkeletonFiniteDifference) {
    auto fixture = MakeFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    const TwoElectronKernel kernel = CamKernel();
    const qcx::integrals::TwoElectronDensityPair pair{&fixture->matrix, nullptr, 1.0, 0.5};
    const std::array<qcx::integrals::TwoElectronDensityPair, 1> pairs = {pair};

    qcx::integrals::TwoElectronFockDerivativeOptions skeletonOptions;
    skeletonOptions.useDensityScreening = false;
    skeletonOptions.exchangeKernel = kernel;
    auto skeleton = qcx::integrals::ComputeTwoElectronPairSkeletonGradient(
        fixture->molecule, fixture->basis, pairs, fixture->coefficients, 2, skeletonOptions);
    ASSERT_TRUE(skeleton.has_value()) << skeleton.error().message;

    qcx::integrals::TwoElectronHessianOptions hessianOptions;
    hessianOptions.useDensityScreening = false;
    hessianOptions.exchangeKernel = kernel;
    auto hessian = qcx::integrals::ComputeTwoElectronPairHessian(
        fixture->molecule, fixture->basis, pairs, fixture->coefficients, 2, hessianOptions);
    ASSERT_TRUE(hessian.has_value()) << hessian.error().message;
    EXPECT_NEAR(hessian->coulombEnergy, skeleton->coulombEnergy, 1e-12);
    EXPECT_NEAR(hessian->exchangeEnergy, skeleton->exchangeEnergy, 1e-12);
    EXPECT_TRUE(hessian->coulombHessian.isApprox(hessian->coulombHessian.transpose(), 1e-14));
    EXPECT_TRUE(hessian->exchangeHessian.isApprox(hessian->exchangeHessian.transpose(), 1e-14));

    const std::size_t coordinate = 0;
    auto forward = Displaced(fixture->molecule, coordinate, 1e-4);
    auto backward = Displaced(fixture->molecule, coordinate, -1e-4);
    ASSERT_TRUE(forward.has_value() && backward.has_value());
    const std::array<qcx::integrals::TwoElectronDensityPair, 1> forwardPairs = {pair};
    auto plus = qcx::integrals::ComputeTwoElectronPairSkeletonGradient(
        *forward, fixture->basis, forwardPairs, fixture->coefficients, 2, skeletonOptions);
    auto minus = qcx::integrals::ComputeTwoElectronPairSkeletonGradient(
        *backward, fixture->basis, forwardPairs, fixture->coefficients, 2, skeletonOptions);
    ASSERT_TRUE(plus.has_value() && minus.has_value());

    for (Eigen::Index row = 0; row < 6; ++row)
    {
        const double difference =
            (plus->exchangeSkeleton(row) - minus->exchangeSkeleton(row)) / (2.0 * 1e-4);
        EXPECT_NEAR(hessian->exchangeHessian(row, static_cast<Eigen::Index>(coordinate)),
                    difference,
                    kHessianTolerance)
            << "row " << row;
    }

    qcx::integrals::TwoElectronHessianOptions screened = hessianOptions;
    screened.useDensityScreening = true;
    auto screenedHessian = qcx::integrals::ComputeTwoElectronPairHessian(
        fixture->molecule, fixture->basis, pairs, fixture->coefficients, 2, screened);
    ASSERT_TRUE(screenedHessian.has_value()) << screenedHessian.error().message;
    EXPECT_NEAR(screenedHessian->exchangeEnergy, hessian->exchangeEnergy, 1e-9);
}

double MatrixDifference(const Eigen::MatrixXd& left, const Eigen::MatrixXd& right) {
    if (left.rows() != right.rows() || left.cols() != right.cols())
    {
        return std::numeric_limits<double>::infinity();
    }

    double difference = 0.0;

    for (Eigen::Index row = 0; row < left.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < left.cols(); ++column)
        {
            difference = std::max(difference, std::abs(left(row, column) - right(row, column)));
        }
    }

    return difference;
}

double VectorDifference(const Eigen::VectorXd& left, const Eigen::VectorXd& right) {
    if (left.size() != right.size())
    {
        return std::numeric_limits<double>::infinity();
    }

    double difference = 0.0;

    for (Eigen::Index index = 0; index < left.size(); ++index)
    {
        difference = std::max(difference, std::abs(left(index) - right(index)));
    }

    return difference;
}

bool SameBits(const Eigen::MatrixXd& left, const Eigen::MatrixXd& right) {
    if (left.rows() != right.rows() || left.cols() != right.cols())
    {
        return false;
    }

    for (Eigen::Index row = 0; row < left.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < left.cols(); ++column)
        {
            if (left(row, column) != right(row, column))
            {
                return false;
            }
        }
    }

    return true;
}

bool SameBits(const Eigen::VectorXd& left, const Eigen::VectorXd& right) {
    if (left.size() != right.size())
    {
        return false;
    }

    for (Eigen::Index index = 0; index < left.size(); ++index)
    {
        if (left(index) != right(index))
        {
            return false;
        }
    }

    return true;
}

TEST(AttenuatedDerivativeApiTest, ScreenedAndUnscreenedAgreeForNonPureKernels) {
    auto fixture = MakeStretchedFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    const qcx::integrals::TwoElectronDensityPair pair{&fixture->matrix, nullptr, 1.0, 0.5};
    const std::array<qcx::integrals::TwoElectronDensityPair, 1> pairs = {pair};
    const std::array<TwoElectronKernel, 3> kernels = {
        CamKernel(), ShortRangeKernel(), ScaledCoulombKernel()};

    for (const TwoElectronKernel& kernel : kernels)
    {
        EriGradientOptions gradientOptions;
        gradientOptions.accuracy = qcx::integrals::AccuracyPreset::kLoose;
        gradientOptions.useDensityScreening = false;
        gradientOptions.kernel = kernel;
        auto gradientFull = qcx::integrals::ComputeEriGradient(
            fixture->molecule, fixture->basis, fixture->density, gradientOptions);
        ASSERT_TRUE(gradientFull.has_value()) << gradientFull.error().message;
        gradientOptions.useDensityScreening = true;
        auto gradientScreened = qcx::integrals::ComputeEriGradient(
            fixture->molecule, fixture->basis, fixture->density, gradientOptions);
        ASSERT_TRUE(gradientScreened.has_value()) << gradientScreened.error().message;
        EXPECT_LE(VectorDifference(gradientFull->gradient, gradientScreened->gradient),
                  kScreenTolerance);
        EXPECT_NEAR(gradientFull->energy, gradientScreened->energy, kScreenTolerance);
        EXPECT_GT(gradientScreened->counts.screenedQuartets, 0U);

        qcx::integrals::TwoElectronFockDerivativeOptions fockOptions;
        fockOptions.accuracy = qcx::integrals::AccuracyPreset::kLoose;
        fockOptions.useDensityScreening = false;
        fockOptions.exchangeKernel = kernel;
        auto fockFull = qcx::integrals::ComputeTwoElectronFockDerivative(fixture->molecule,
                                                                         fixture->basis,
                                                                         fixture->density,
                                                                         fixture->coefficients,
                                                                         1,
                                                                         1,
                                                                         fockOptions);
        ASSERT_TRUE(fockFull.has_value()) << fockFull.error().message;
        fockOptions.useDensityScreening = true;
        auto fockScreened = qcx::integrals::ComputeTwoElectronFockDerivative(fixture->molecule,
                                                                             fixture->basis,
                                                                             fixture->density,
                                                                             fixture->coefficients,
                                                                             1,
                                                                             1,
                                                                             fockOptions);
        ASSERT_TRUE(fockScreened.has_value()) << fockScreened.error().message;
        EXPECT_LE(MatrixDifference(fockFull->coulombOccupiedVirtual,
                                   fockScreened->coulombOccupiedVirtual),
                  kScreenTolerance);
        EXPECT_LE(MatrixDifference(fockFull->exchangeOccupiedVirtual,
                                   fockScreened->exchangeOccupiedVirtual),
                  kScreenTolerance);
        EXPECT_LE(VectorDifference(fockFull->coulombSkeleton, fockScreened->coulombSkeleton),
                  kScreenTolerance);
        EXPECT_LE(VectorDifference(fockFull->exchangeSkeleton, fockScreened->exchangeSkeleton),
                  kScreenTolerance);
        EXPECT_NEAR(fockFull->coulombEnergy, fockScreened->coulombEnergy, kScreenTolerance);
        EXPECT_NEAR(fockFull->exchangeEnergy, fockScreened->exchangeEnergy, kScreenTolerance);
        EXPECT_GT(fockScreened->counts.screenedQuartets, 0U);

        qcx::integrals::TwoElectronFockDerivativeOptions skeletonOptions = fockOptions;
        skeletonOptions.useDensityScreening = false;
        auto skeletonFull =
            qcx::integrals::ComputeTwoElectronSkeletonGradient(fixture->molecule,
                                                               fixture->basis,
                                                               fixture->density,
                                                               fixture->coefficients,
                                                               2,
                                                               skeletonOptions);
        ASSERT_TRUE(skeletonFull.has_value()) << skeletonFull.error().message;
        skeletonOptions.useDensityScreening = true;
        auto skeletonScreened =
            qcx::integrals::ComputeTwoElectronSkeletonGradient(fixture->molecule,
                                                               fixture->basis,
                                                               fixture->density,
                                                               fixture->coefficients,
                                                               2,
                                                               skeletonOptions);
        ASSERT_TRUE(skeletonScreened.has_value()) << skeletonScreened.error().message;
        EXPECT_LE(
            VectorDifference(skeletonFull->coulombSkeleton, skeletonScreened->coulombSkeleton),
            kScreenTolerance);
        EXPECT_LE(
            VectorDifference(skeletonFull->exchangeSkeleton, skeletonScreened->exchangeSkeleton),
            kScreenTolerance);
        EXPECT_NEAR(skeletonFull->coulombEnergy, skeletonScreened->coulombEnergy, kScreenTolerance);
        EXPECT_NEAR(
            skeletonFull->exchangeEnergy, skeletonScreened->exchangeEnergy, kScreenTolerance);

        qcx::integrals::TwoElectronHessianOptions hessianOptions;
        hessianOptions.accuracy = qcx::integrals::AccuracyPreset::kLoose;
        hessianOptions.useDensityScreening = false;
        hessianOptions.exchangeKernel = kernel;
        auto hessianFull = qcx::integrals::ComputeTwoElectronPairHessian(
            fixture->molecule, fixture->basis, pairs, fixture->coefficients, 2, hessianOptions);
        ASSERT_TRUE(hessianFull.has_value()) << hessianFull.error().message;
        hessianOptions.useDensityScreening = true;
        auto hessianScreened = qcx::integrals::ComputeTwoElectronPairHessian(
            fixture->molecule, fixture->basis, pairs, fixture->coefficients, 2, hessianOptions);
        ASSERT_TRUE(hessianScreened.has_value()) << hessianScreened.error().message;
        EXPECT_LE(MatrixDifference(hessianFull->coulombHessian, hessianScreened->coulombHessian),
                  kScreenTolerance);
        EXPECT_LE(MatrixDifference(hessianFull->exchangeHessian, hessianScreened->exchangeHessian),
                  kScreenTolerance);
        EXPECT_NEAR(hessianFull->coulombEnergy, hessianScreened->coulombEnergy, kScreenTolerance);
        EXPECT_NEAR(hessianFull->exchangeEnergy, hessianScreened->exchangeEnergy, kScreenTolerance);
        EXPECT_GT(hessianScreened->counts.screenedQuartets, 0U);
    }
}

TEST(AttenuatedDerivativeApiTest, PureCoulombBitIdentityCoversFockBlocksAndPairHessian) {
    auto fixture = MakeFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    const qcx::integrals::TwoElectronDensityPair pair{&fixture->matrix, nullptr, 1.0, 0.5};
    const std::array<qcx::integrals::TwoElectronDensityPair, 1> pairs = {pair};

    for (const bool screening : {false, true})
    {
        qcx::integrals::TwoElectronFockDerivativeOptions fockOptions;
        fockOptions.useDensityScreening = screening;
        auto fockLegacy = qcx::integrals::ComputeTwoElectronFockDerivative(fixture->molecule,
                                                                           fixture->basis,
                                                                           fixture->density,
                                                                           fixture->coefficients,
                                                                           1,
                                                                           1,
                                                                           fockOptions);
        ASSERT_TRUE(fockLegacy.has_value()) << fockLegacy.error().message;
        fockOptions.exchangeKernel = TwoElectronKernel::Coulomb();
        auto fockKernel = qcx::integrals::ComputeTwoElectronFockDerivative(fixture->molecule,
                                                                           fixture->basis,
                                                                           fixture->density,
                                                                           fixture->coefficients,
                                                                           1,
                                                                           1,
                                                                           fockOptions);
        ASSERT_TRUE(fockKernel.has_value()) << fockKernel.error().message;
        EXPECT_TRUE(
            SameBits(fockLegacy->coulombOccupiedVirtual, fockKernel->coulombOccupiedVirtual));
        EXPECT_TRUE(
            SameBits(fockLegacy->exchangeOccupiedVirtual, fockKernel->exchangeOccupiedVirtual));
        EXPECT_TRUE(SameBits(fockLegacy->coulombSkeleton, fockKernel->coulombSkeleton));
        EXPECT_TRUE(SameBits(fockLegacy->exchangeSkeleton, fockKernel->exchangeSkeleton));
        EXPECT_EQ(fockLegacy->coulombEnergy, fockKernel->coulombEnergy);
        EXPECT_EQ(fockLegacy->exchangeEnergy, fockKernel->exchangeEnergy);

        qcx::integrals::TwoElectronHessianOptions hessianOptions;
        hessianOptions.useDensityScreening = screening;
        auto hessianLegacy = qcx::integrals::ComputeTwoElectronPairHessian(
            fixture->molecule, fixture->basis, pairs, fixture->coefficients, 2, hessianOptions);
        ASSERT_TRUE(hessianLegacy.has_value()) << hessianLegacy.error().message;
        hessianOptions.exchangeKernel = TwoElectronKernel::Coulomb();
        auto hessianKernel = qcx::integrals::ComputeTwoElectronPairHessian(
            fixture->molecule, fixture->basis, pairs, fixture->coefficients, 2, hessianOptions);
        ASSERT_TRUE(hessianKernel.has_value()) << hessianKernel.error().message;
        EXPECT_TRUE(SameBits(hessianLegacy->coulombHessian, hessianKernel->coulombHessian));
        EXPECT_TRUE(SameBits(hessianLegacy->exchangeHessian, hessianKernel->exchangeHessian));
        EXPECT_EQ(hessianLegacy->coulombEnergy, hessianKernel->coulombEnergy);
        EXPECT_EQ(hessianLegacy->exchangeEnergy, hessianKernel->exchangeEnergy);
    }
}

TEST(AttenuatedDerivativeApiTest, ScaledCoulombExchangeKernelFollowsTheKernelPath) {
    auto fixture = MakeFixture();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    const qcx::integrals::TwoElectronDensityPair pair{&fixture->matrix, nullptr, 1.0, 0.5};
    const std::array<qcx::integrals::TwoElectronDensityPair, 1> pairs = {pair};
    const TwoElectronKernel scaled = ScaledCoulombKernel();

    EriGradientOptions gradientLegacy;
    gradientLegacy.useDensityScreening = false;
    auto legacyGradient = qcx::integrals::ComputeEriGradient(
        fixture->molecule, fixture->basis, fixture->density, gradientLegacy);
    ASSERT_TRUE(legacyGradient.has_value()) << legacyGradient.error().message;
    EriGradientOptions gradientScaled = gradientLegacy;
    gradientScaled.kernel = scaled;
    auto scaledGradient = qcx::integrals::ComputeEriGradient(
        fixture->molecule, fixture->basis, fixture->density, gradientScaled);
    ASSERT_TRUE(scaledGradient.has_value()) << scaledGradient.error().message;
    EXPECT_NEAR(scaledGradient->energy, 2.0 * legacyGradient->energy, 1e-12);
    EXPECT_LE(VectorDifference(scaledGradient->gradient, 2.0 * legacyGradient->gradient), 1e-12);

    qcx::integrals::TwoElectronFockDerivativeOptions fockLegacy;
    fockLegacy.useDensityScreening = false;
    auto legacyFock = qcx::integrals::ComputeTwoElectronFockDerivative(fixture->molecule,
                                                                       fixture->basis,
                                                                       fixture->density,
                                                                       fixture->coefficients,
                                                                       1,
                                                                       1,
                                                                       fockLegacy);
    ASSERT_TRUE(legacyFock.has_value()) << legacyFock.error().message;
    qcx::integrals::TwoElectronFockDerivativeOptions fockScaled = fockLegacy;
    fockScaled.exchangeKernel = scaled;
    auto scaledFock = qcx::integrals::ComputeTwoElectronFockDerivative(fixture->molecule,
                                                                       fixture->basis,
                                                                       fixture->density,
                                                                       fixture->coefficients,
                                                                       1,
                                                                       1,
                                                                       fockScaled);
    ASSERT_TRUE(scaledFock.has_value()) << scaledFock.error().message;
    EXPECT_LE(
        MatrixDifference(scaledFock->coulombOccupiedVirtual, legacyFock->coulombOccupiedVirtual),
        1e-12);
    EXPECT_LE(MatrixDifference(scaledFock->exchangeOccupiedVirtual,
                               2.0 * legacyFock->exchangeOccupiedVirtual),
              1e-12);
    EXPECT_LE(VectorDifference(scaledFock->coulombSkeleton, legacyFock->coulombSkeleton), 1e-12);
    EXPECT_LE(VectorDifference(scaledFock->exchangeSkeleton, 2.0 * legacyFock->exchangeSkeleton),
              1e-12);
    EXPECT_NEAR(scaledFock->exchangeEnergy, 2.0 * legacyFock->exchangeEnergy, 1e-12);

    qcx::integrals::TwoElectronHessianOptions hessianLegacy;
    hessianLegacy.useDensityScreening = false;
    auto legacyHessian = qcx::integrals::ComputeTwoElectronPairHessian(
        fixture->molecule, fixture->basis, pairs, fixture->coefficients, 2, hessianLegacy);
    ASSERT_TRUE(legacyHessian.has_value()) << legacyHessian.error().message;
    qcx::integrals::TwoElectronHessianOptions hessianScaled = hessianLegacy;
    hessianScaled.exchangeKernel = scaled;
    auto scaledHessian = qcx::integrals::ComputeTwoElectronPairHessian(
        fixture->molecule, fixture->basis, pairs, fixture->coefficients, 2, hessianScaled);
    ASSERT_TRUE(scaledHessian.has_value()) << scaledHessian.error().message;
    EXPECT_LE(MatrixDifference(scaledHessian->coulombHessian, legacyHessian->coulombHessian),
              1e-12);
    EXPECT_LE(
        MatrixDifference(scaledHessian->exchangeHessian, 2.0 * legacyHessian->exchangeHessian),
        1e-12);
    EXPECT_NEAR(scaledHessian->exchangeEnergy, 2.0 * legacyHessian->exchangeEnergy, 1e-12);
}

} // namespace
