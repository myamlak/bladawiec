// The pair-density Coulomb-norm envelopes of the range-separated derivative
// screen: value norms against the existing Schwarz bounds, non-zero
// derivative densities for one-centre pairs, and the proven quartet
// inequalities against actual attenuated derivative blocks.
#include "h2_sto3g.hpp"
#include "h2o_sto3g.hpp"
#include "internal/md_eri_derivative.hpp"
#include "internal/md_eri_kernel.hpp"
#include "internal/md_eri_pair_norm.hpp"
#include "internal/shells_flat.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/eri_batch.hpp"
#include "qcx/integrals/screening.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/molecule/molecule.hpp"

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

using qcx::integrals::KernelKind;
using qcx::integrals::KernelTerm;
using qcx::integrals::ShellPairList;
using qcx::integrals::ShellQuartet;
using qcx::integrals::TwoElectronKernel;
using qcx::integrals::internal::MdEriDerivativeQuartet;
using qcx::integrals::internal::MdEriDerivativeScratch;
using qcx::integrals::internal::MdEriKernel;
using qcx::integrals::internal::MdShellInput;

struct System {
    qcx::molecule::Molecule molecule;
    qcx::basisset::BasisSet basis;
    ShellPairList pairs;
    std::vector<MdShellInput> shells;
};

qcx::Result<System> MakeSystem(qcx::molecule::Molecule molecule, qcx::basisset::BasisSet basis) {
    auto pairs = qcx::integrals::BuildShellPairs(molecule, basis);

    if (!pairs.has_value())
    {
        return std::unexpected(pairs.error());
    }

    auto shells = qcx::integrals::internal::FlattenShells(molecule, basis, *pairs);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    return System{std::move(molecule), std::move(basis), std::move(*pairs), std::move(*shells)};
}

qcx::Result<System> MakeH2() {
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

    return MakeSystem(std::move(*molecule), std::move(*basis));
}

qcx::Result<System> MakeWater() {
    auto molecule = qcx::testing::MakeH2oSto3g();

    if (!molecule.has_value())
    {
        return std::unexpected(molecule.error());
    }

    auto basis = qcx::testing::MakeH2oSto3gBasis();

    if (!basis.has_value())
    {
        return std::unexpected(basis.error());
    }

    return MakeSystem(std::move(*molecule), std::move(*basis));
}

MdEriDerivativeQuartet PairQuartet(const System& system, std::size_t first, std::size_t second) {
    const qcx::integrals::ShellPairIndex& bra = system.pairs.pairs[first];
    const qcx::integrals::ShellPairIndex& ket = system.pairs.pairs[second];
    MdEriDerivativeQuartet quartet;
    quartet.shells = {
        &system.shells[bra.i], &system.shells[bra.j], &system.shells[ket.i], &system.shells[ket.j]};
    quartet.atoms = {system.pairs.shells[bra.i].atomIndex,
                     system.pairs.shells[bra.j].atomIndex,
                     system.pairs.shells[ket.i].atomIndex,
                     system.pairs.shells[ket.j].atomIndex};
    return quartet;
}

MdEriDerivativeQuartet DiagonalQuartet(const System& system, std::size_t pair) {
    return PairQuartet(system, pair, pair);
}

TwoElectronKernel MakeKernel(std::vector<KernelTerm> terms) {
    auto kernel = TwoElectronKernel::Create(std::move(terms));
    return std::move(*kernel);
}

TEST(RshPairDensityNormTest, ValueNormMatchesTheExistingSchwarzBounds) {
    auto system = MakeWater();
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto bounds = qcx::integrals::ComputeSchwarzBounds(system->molecule, system->basis);
    ASSERT_TRUE(bounds.has_value()) << bounds.error().message;
    auto norms = qcx::integrals::ComputePairDensityNormBounds(system->molecule, system->basis);
    ASSERT_TRUE(norms.has_value()) << norms.error().message;
    ASSERT_EQ(bounds->size(), norms->size());
    ASSERT_EQ(norms->size(), system->pairs.pairs.size());

    for (std::size_t pair = 0; pair < system->pairs.pairs.size(); ++pair)
    {
        const double reference = (*bounds)[pair];
        const double scale = std::max(1.0, reference);
        EXPECT_NEAR((*norms)[pair].valueNorm, reference, 1e-12 * scale) << "pair " << pair;
        EXPECT_TRUE(std::isinf((*norms)[pair].secondNorm))
            << "the first-order entry leaves the second column infinity";
    }
}

TEST(RshPairDensityNormTest, OneCentrePairKeepsNonZeroDerivativeDensityNorms) {
    auto system = MakeWater();
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto oldBounds = qcx::integrals::ComputeTwoElectronPairBounds(system->molecule, system->basis);
    ASSERT_TRUE(oldBounds.has_value()) << oldBounds.error().message;
    auto norms = qcx::integrals::ComputePairDensityNormBoundsWithSecondDerivative(system->molecule,
                                                                                  system->basis);
    ASSERT_TRUE(norms.has_value()) << norms.error().message;
    bool tested = false;

    for (std::size_t pair = 0; pair < system->pairs.pairs.size(); ++pair)
    {
        const qcx::integrals::ShellPairIndex& index = system->pairs.pairs[pair];
        const std::size_t atomI = system->pairs.shells[index.i].atomIndex;
        const std::size_t atomJ = system->pairs.shells[index.j].atomIndex;

        if (atomI != atomJ)
        {
            continue;
        }

        EXPECT_DOUBLE_EQ((*oldBounds)[pair].derivative, 0.0);
        EXPECT_GT((*norms)[pair].firstNorm, 0.0) << "pair " << pair;
        EXPECT_GT((*norms)[pair].secondNorm, 0.0) << "pair " << pair;
        tested = true;
    }

    EXPECT_TRUE(tested);
}

TEST(RshPairDensityNormTest, QuartetBoundsDominateAttenuatedDerivativeBlocks) {
    auto system = MakeH2();
    ASSERT_TRUE(system.has_value()) << system.error().message;

    const std::vector<TwoElectronKernel> kernels = {
        MakeKernel({KernelTerm{KernelKind::kCoulomb, 0.19, 0.0},
                    KernelTerm{KernelKind::kErf, 0.46, 0.33}}),
        MakeKernel(
            {KernelTerm{KernelKind::kCoulomb, 1.0, 0.0}, KernelTerm{KernelKind::kErf, -1.0, 0.33}}),
        MakeKernel({KernelTerm{KernelKind::kErf, 1.0, 0.33}}),
        MakeKernel(
            {KernelTerm{KernelKind::kCoulomb, 0.5, 0.0}, KernelTerm{KernelKind::kErf, -0.2, 0.33}}),
    };

    MdEriDerivativeScratch scratch;
    auto evaluatedNorms = qcx::integrals::ComputePairDensityNormBoundsWithSecondDerivative(
        system->molecule, system->basis);
    ASSERT_TRUE(evaluatedNorms.has_value()) << evaluatedNorms.error().message;
    ASSERT_EQ(evaluatedNorms->size(), system->pairs.pairs.size());

    const std::size_t atomCount = system->molecule.AtomCount();
    std::vector<std::size_t> firstCoordinates;

    for (std::size_t atom = 0; atom < atomCount; ++atom)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            firstCoordinates.push_back(3 * atom + static_cast<std::size_t>(axis));
        }
    }

    std::vector<std::size_t> secondCoordinates;

    for (const std::size_t first : firstCoordinates)
    {
        for (const std::size_t second : firstCoordinates)
        {
            secondCoordinates.push_back(first);
            secondCoordinates.push_back(second);
        }
    }

    for (const TwoElectronKernel& kernel : kernels)
    {
        auto admitted = qcx::integrals::internal::MakeMdEriKernel(kernel);
        ASSERT_TRUE(admitted.has_value()) << admitted.error().message;
        const double majorant = admitted->Majorant();

        for (std::size_t bra = 0; bra < system->pairs.pairs.size(); ++bra)
        {
            for (std::size_t ket = 0; ket < system->pairs.pairs.size(); ++ket)
            {
                const MdEriDerivativeQuartet quartet = PairQuartet(*system, bra, ket);
                const std::size_t elements =
                    qcx::integrals::internal::EriQuartetBlockElements(quartet);
                std::vector<double> value(elements, 0.0);
                qcx::integrals::internal::BuildEriQuartetValue(
                    quartet, 0, value, scratch, &*admitted);
                std::vector<double> first(qcx::integrals::internal::MdEriDerivativeBlockCount(
                                              quartet, 1, firstCoordinates.size()),
                                          0.0);
                auto builtFirst = qcx::integrals::internal::BuildEriQuartetDerivative(
                    quartet, 1, firstCoordinates, first, scratch, atomCount, &*admitted);
                ASSERT_TRUE(builtFirst.has_value()) << builtFirst.error().message;
                std::vector<double> second(qcx::integrals::internal::MdEriDerivativeBlockCount(
                                               quartet, 2, secondCoordinates.size()),
                                           0.0);
                auto builtSecond = qcx::integrals::internal::BuildEriQuartetDerivative(
                    quartet, 2, secondCoordinates, second, scratch, atomCount, &*admitted);
                ASSERT_TRUE(builtSecond.has_value()) << builtSecond.error().message;

                const auto bound = qcx::integrals::KernelQuartetDerivativeProduct(
                    (*evaluatedNorms)[bra], (*evaluatedNorms)[ket], majorant);
                const double boundValue = bound.value;
                const double boundFirst = bound.first;
                const double boundSecond = bound.second;
                const auto largest = [](const std::vector<double>& block) {
                    double valueMax = 0.0;

                    for (const double entry : block)
                    {
                        valueMax = std::max(valueMax, std::abs(entry));
                    }

                    return valueMax;
                };
                const double toleranceValue = boundValue * (1.0 + 1e-10) + 1e-15;
                const double toleranceFirst = boundFirst * (1.0 + 1e-10) + 1e-15;
                const double toleranceSecond = boundSecond * (1.0 + 1e-10) + 1e-15;
                EXPECT_LE(largest(value), toleranceValue) << bra << "," << ket;
                EXPECT_LE(largest(first), toleranceFirst) << bra << "," << ket;
                EXPECT_LE(largest(second), toleranceSecond) << bra << "," << ket;
            }
        }
    }
}

TEST(RshPairDensityNormTest, KernelQuartetProductHandlesMissingColumnsAndThresholds) {
    const qcx::integrals::PairDensityNormBounds finite{1.0, 2.0, 3.0};
    const auto product = qcx::integrals::KernelQuartetDerivativeProduct(finite, finite, 0.5);
    EXPECT_DOUBLE_EQ(product.value, 0.5);
    EXPECT_DOUBLE_EQ(product.first, 2.0);
    EXPECT_DOUBLE_EQ(product.second, 7.0);

    const qcx::integrals::PairDensityNormBounds noSecond{
        1.0, 2.0, std::numeric_limits<double>::infinity()};
    const auto partial = qcx::integrals::KernelQuartetDerivativeProduct(noSecond, finite, 0.5);
    EXPECT_TRUE(std::isfinite(partial.value));
    EXPECT_TRUE(std::isfinite(partial.first));
    EXPECT_TRUE(std::isinf(partial.second));

    const qcx::integrals::PairDensityNormBounds noValue{std::numeric_limits<double>::infinity(),
                                                        std::numeric_limits<double>::infinity(),
                                                        std::numeric_limits<double>::infinity()};
    const auto empty = qcx::integrals::KernelQuartetDerivativeProduct(noValue, finite, 0.5);
    EXPECT_TRUE(std::isinf(empty.value));
    EXPECT_TRUE(std::isinf(empty.first));
    EXPECT_TRUE(std::isinf(empty.second));

    for (const qcx::integrals::AccuracyPreset preset : {qcx::integrals::AccuracyPreset::kTight,
                                                        qcx::integrals::AccuracyPreset::kNormal,
                                                        qcx::integrals::AccuracyPreset::kLoose})
    {
        const auto thresholds = qcx::integrals::DerivativeScreenThresholdsForPreset(preset);
        EXPECT_GT(thresholds.valueHartree, 0.0);
        EXPECT_GT(thresholds.gradientHartreePerBohr, 0.0);
        EXPECT_GT(thresholds.hessianHartreePerBohr2, 0.0);
    }

    const qcx::integrals::DerivativeScreenThresholds thresholds{1.0, 2.0, 3.0};
    EXPECT_TRUE(qcx::integrals::SurvivesKernelQuartetDerivativeScreen(
        qcx::integrals::KernelQuartetDerivativeBounds{1.5, 0.0, 0.0}, thresholds));
    EXPECT_TRUE(qcx::integrals::SurvivesKernelQuartetDerivativeScreen(
        qcx::integrals::KernelQuartetDerivativeBounds{0.0, 2.5, 0.0}, thresholds));
    EXPECT_FALSE(qcx::integrals::SurvivesKernelQuartetDerivativeScreen(
        qcx::integrals::KernelQuartetDerivativeBounds{0.5, 1.5, 3.5}, thresholds));
    EXPECT_TRUE(qcx::integrals::SurvivesKernelQuartetSecondDerivativeScreen(
        qcx::integrals::KernelQuartetDerivativeBounds{0.5, 1.5, 3.5}, thresholds));
}

TEST(RshPairDensityNormTest, WaterPQuartetBoundsDominateActualBlocks) {
    auto system = MakeWater();
    ASSERT_TRUE(system.has_value()) << system.error().message;
    auto norms = qcx::integrals::ComputePairDensityNormBoundsWithSecondDerivative(system->molecule,
                                                                                  system->basis);
    ASSERT_TRUE(norms.has_value()) << norms.error().message;

    std::size_t polarPair = system->pairs.pairs.size();

    for (std::size_t pair = 0; pair < system->pairs.pairs.size(); ++pair)
    {
        const qcx::integrals::ShellPairIndex& index = system->pairs.pairs[pair];
        const int lI = system->pairs.shells[index.i].angularMomentum;
        const int lJ = system->pairs.shells[index.j].angularMomentum;

        if (lI > 0 || lJ > 0)
        {
            polarPair = pair;
            break;
        }
    }

    ASSERT_LT(polarPair, system->pairs.pairs.size());
    const MdEriDerivativeQuartet quartet = PairQuartet(*system, polarPair, 0);
    const std::size_t atomCount = system->molecule.AtomCount();
    std::vector<std::size_t> firstCoordinates;

    for (std::size_t atom = 0; atom < atomCount; ++atom)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            firstCoordinates.push_back(3 * atom + static_cast<std::size_t>(axis));
        }
    }

    std::vector<std::size_t> secondCoordinates;

    for (const std::size_t first : firstCoordinates)
    {
        for (const std::size_t second : firstCoordinates)
        {
            secondCoordinates.push_back(first);
            secondCoordinates.push_back(second);
        }
    }

    MdEriDerivativeScratch scratch;
    const std::vector<TwoElectronKernel> kernels = {
        MakeKernel({KernelTerm{KernelKind::kCoulomb, 0.19, 0.0},
                    KernelTerm{KernelKind::kErf, 0.46, 0.33}}),
        MakeKernel(
            {KernelTerm{KernelKind::kCoulomb, 1.0, 0.0}, KernelTerm{KernelKind::kErf, -1.0, 0.33}}),
    };

    for (const TwoElectronKernel& kernel : kernels)
    {
        auto admitted = qcx::integrals::internal::MakeMdEriKernel(kernel);
        ASSERT_TRUE(admitted.has_value()) << admitted.error().message;
        const auto bound = qcx::integrals::KernelQuartetDerivativeProduct(
            (*norms)[polarPair], (*norms)[0], admitted->Majorant());
        const std::size_t elements = qcx::integrals::internal::EriQuartetBlockElements(quartet);
        std::vector<double> value(elements, 0.0);
        qcx::integrals::internal::BuildEriQuartetValue(quartet, 0, value, scratch, &*admitted);
        std::vector<double> first(qcx::integrals::internal::MdEriDerivativeBlockCount(
                                      quartet, 1, firstCoordinates.size()),
                                  0.0);
        auto builtFirst = qcx::integrals::internal::BuildEriQuartetDerivative(
            quartet, 1, firstCoordinates, first, scratch, atomCount, &*admitted);
        ASSERT_TRUE(builtFirst.has_value()) << builtFirst.error().message;
        std::vector<double> second(qcx::integrals::internal::MdEriDerivativeBlockCount(
                                       quartet, 2, secondCoordinates.size()),
                                   0.0);
        auto builtSecond = qcx::integrals::internal::BuildEriQuartetDerivative(
            quartet, 2, secondCoordinates, second, scratch, atomCount, &*admitted);
        ASSERT_TRUE(builtSecond.has_value()) << builtSecond.error().message;

        const auto largest = [](const std::vector<double>& block) {
            double valueMax = 0.0;

            for (const double entry : block)
            {
                valueMax = std::max(valueMax, std::abs(entry));
            }

            return valueMax;
        };
        EXPECT_LE(largest(value), bound.value * (1.0 + 1e-10) + 1e-15);
        EXPECT_LE(largest(first), bound.first * (1.0 + 1e-10) + 1e-15);
        EXPECT_LE(largest(second), bound.second * (1.0 + 1e-10) + 1e-15);
    }
}

} // namespace
