// The public range-separated derivative entries: kernel-aware gradients
// against finite differences, the split Coulomb/exchange semantics, the
// legacy bit-identity, and the explicit route/warm-start refusals.
#include "h2_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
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

} // namespace
