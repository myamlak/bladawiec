// The attenuated two-electron value engine: the erf ssss reference against
// 60-digit mpmath values, the dual-channel combined kernel against its two
// separate channels, the endpoint limits, and the kernel positivity cone and
// admission refusals.

#include "h2_sto3g.hpp"
#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/eri_batch.hpp"
#include "qcx/integrals/eri_block_layout.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/molecule/molecule.hpp"

#include <array>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <utility>
#include <vector>

namespace {

using qcx::integrals::EriBatchOptions;
using qcx::integrals::KernelKind;
using qcx::integrals::KernelTerm;
using qcx::integrals::ShellQuartet;
using qcx::integrals::TwoElectronKernel;

qcx::Result<double> EvaluateQuartet(const qcx::molecule::Molecule& molecule,
                                    const qcx::basisset::BasisSet& basis,
                                    const ShellQuartet& quartet,
                                    const TwoElectronKernel* kernel) {
    EriBatchOptions options;

    if (kernel != nullptr)
    {
        options.kernel = *kernel;
    }

    const std::vector<ShellQuartet> quartets = {quartet};
    auto batch = qcx::integrals::ComputeEriBatch(molecule, basis, quartets, options);

    if (!batch.has_value())
    {
        return std::unexpected(batch.error());
    }

    if (batch->values.size() != 1)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "one quartet must produce one integral value"});
    }

    return batch->values[0];
}

TEST(AttenuatedEriTest, ErfSsssMatchesTheHighPrecisionReference) {
    auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;

    auto kernel = TwoElectronKernel::Create({KernelTerm{KernelKind::kErf, 1.0, 0.33}});
    ASSERT_TRUE(kernel.has_value()) << kernel.error().message;
    ASSERT_TRUE(kernel->IsPositiveDefinite());

    // 60-digit mpmath values for H2/STO-3G at R = 1.4 bohr, kernel
    // erf(0.33 r)/r, in the quartet order (0,0,0,0), (0,0,0,1), (0,0,1,1),
    // (0,1,1,1), (1,1,1,1).
    const std::array<ShellQuartet, 5> quartets = {ShellQuartet{0, 0, 0, 0},
                                                  ShellQuartet{0, 0, 0, 1},
                                                  ShellQuartet{0, 0, 1, 1},
                                                  ShellQuartet{0, 1, 1, 1},
                                                  ShellQuartet{1, 1, 1, 1}};
    const std::array<double, 5> references = {0.33011861170359994812,
                                              0.21240072325532294608,
                                              0.31242658397802516279,
                                              0.21240072325532294608,
                                              0.33011861170359994812};

    for (std::size_t index = 0; index < quartets.size(); ++index)
    {
        auto value = EvaluateQuartet(*molecule, *basis, quartets[index], &*kernel);
        ASSERT_TRUE(value.has_value()) << value.error().message;
        EXPECT_NEAR(*value, references[index], 1e-14) << "quartet " << index;
    }
}

TEST(AttenuatedEriTest, CombinedKernelMatchesTheSeparateChannelContractions) {
    auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;

    constexpr double kCoulombCoefficient = 0.19;
    constexpr double kErfCoefficient = 0.46;
    constexpr double kOmega = 0.33;

    auto combined =
        TwoElectronKernel::Create({KernelTerm{KernelKind::kCoulomb, kCoulombCoefficient, 0.0},
                                   KernelTerm{KernelKind::kErf, kErfCoefficient, kOmega}});
    ASSERT_TRUE(combined.has_value());
    auto erfOnly = TwoElectronKernel::Create({KernelTerm{KernelKind::kErf, 1.0, kOmega}});
    ASSERT_TRUE(erfOnly.has_value());

    const std::array<ShellQuartet, 5> quartets = {ShellQuartet{0, 0, 0, 0},
                                                  ShellQuartet{0, 0, 0, 1},
                                                  ShellQuartet{0, 0, 1, 1},
                                                  ShellQuartet{0, 1, 1, 1},
                                                  ShellQuartet{1, 1, 1, 1}};

    for (const ShellQuartet& quartet : quartets)
    {
        auto coulombValue = EvaluateQuartet(*molecule, *basis, quartet, nullptr);
        ASSERT_TRUE(coulombValue.has_value()) << coulombValue.error().message;
        auto erfValue = EvaluateQuartet(*molecule, *basis, quartet, &*erfOnly);
        ASSERT_TRUE(erfValue.has_value()) << erfValue.error().message;
        auto combinedValue = EvaluateQuartet(*molecule, *basis, quartet, &*combined);
        ASSERT_TRUE(combinedValue.has_value()) << combinedValue.error().message;

        const double expected = kCoulombCoefficient * *coulombValue + kErfCoefficient * *erfValue;
        EXPECT_NEAR(*combinedValue, expected, 1e-13) << quartet.i << quartet.j << quartet.k;
    }
}

TEST(AttenuatedEriTest, TheErfEndpointLimitsApproachCoulombAndZero) {
    auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;

    auto largeOmega = TwoElectronKernel::Create({KernelTerm{KernelKind::kErf, 1.0, 1e8}});
    ASSERT_TRUE(largeOmega.has_value());
    auto smallOmega = TwoElectronKernel::Create({KernelTerm{KernelKind::kErf, 1.0, 1e-8}});
    ASSERT_TRUE(smallOmega.has_value());

    const ShellQuartet quartet{0, 0, 1, 1};
    auto coulomb = EvaluateQuartet(*molecule, *basis, quartet, nullptr);
    ASSERT_TRUE(coulomb.has_value()) << coulomb.error().message;
    auto large = EvaluateQuartet(*molecule, *basis, quartet, &*largeOmega);
    ASSERT_TRUE(large.has_value()) << large.error().message;
    auto small = EvaluateQuartet(*molecule, *basis, quartet, &*smallOmega);
    ASSERT_TRUE(small.has_value()) << small.error().message;

    EXPECT_NEAR(*large, *coulomb, 1e-10);
    EXPECT_GT(*small, 0.0);
    EXPECT_LT(*small, 1e-6);
}

TEST(AttenuatedEriTest, ErfPShellQuartetMatchesTheHighPrecisionReference) {
    // A p/s quartet on water/STO-3G (O 2p shell, O 2s shell, H 1s, H 1s)
    // exercises the recurrence and the two-channel sum at l = 1. The
    // reference values are 60-digit mpmath evaluations of the same
    // independent McMurchie-Davidson scheme (tools/gen_md_reference.py
    // functions), with the erf channel's kappa/alphaOmega seed and
    // recurrence. qcx canonicalizes (4,3|0,0) to (0,0|4,3), so the p
    // functions sit in the ket shell.
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto pairList = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairList.has_value()) << pairList.error().message;
    ASSERT_EQ(pairList->shells.size(), 5U);
    ASSERT_EQ(pairList->shells[4].angularMomentum, 1);

    const qcx::integrals::ShellQuartet requested{4, 3, 0, 0};
    const std::vector<qcx::integrals::ShellQuartet> quartets = {requested};

    auto erf = TwoElectronKernel::Create({KernelTerm{KernelKind::kErf, 1.0, 0.33}});
    ASSERT_TRUE(erf.has_value());
    EriBatchOptions erfOptions;
    erfOptions.kernel = *erf;
    auto erfBatch = qcx::integrals::ComputeEriBatch(*molecule, *basis, quartets, erfOptions);
    ASSERT_TRUE(erfBatch.has_value()) << erfBatch.error().message;
    ASSERT_EQ(erfBatch->computed.size(), 1U);
    const qcx::integrals::ShellQuartet computed = erfBatch->computed[0];
    ASSERT_EQ(computed.i, 0U);
    ASSERT_EQ(computed.j, 0U);
    ASSERT_EQ(computed.k, 3U);
    ASSERT_EQ(computed.l, 4U);
    ASSERT_EQ(erfBatch->values.size(), 3U);
    const double erfReference[3] = {0.011962384368948180186, 0.0, -0.015455205122766259129};

    for (std::size_t fk = 0; fk < 3; ++fk)
    {
        const std::size_t index = qcx::integrals::EriBlockIndex(0, 0, fk, 0, 1, 1, 3, 1);
        EXPECT_NEAR(erfBatch->values[index], erfReference[fk], 1e-14) << "fk " << fk;
    }

    auto cam = TwoElectronKernel::Create(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.33}});
    ASSERT_TRUE(cam.has_value());
    EriBatchOptions camOptions;
    camOptions.kernel = *cam;
    auto camBatch = qcx::integrals::ComputeEriBatch(*molecule, *basis, quartets, camOptions);
    ASSERT_TRUE(camBatch.has_value()) << camBatch.error().message;
    ASSERT_EQ(camBatch->values.size(), 3U);
    const double camReference[3] = {0.020453192823649922606, 0.0, -0.026425190894680715870};

    for (std::size_t fk = 0; fk < 3; ++fk)
    {
        const std::size_t index = qcx::integrals::EriBlockIndex(0, 0, fk, 0, 1, 1, 3, 1);
        EXPECT_NEAR(camBatch->values[index], camReference[fk], 1e-14) << "fk " << fk;
    }
}

TEST(AttenuatedEriTest, TheKernelConeIsExactAndTheBatchRefusesOutsideIt) {
    auto kernel = [](std::vector<KernelTerm> terms) {
        return TwoElectronKernel::Create(std::move(terms));
    };

    auto longRangeOnly = kernel({KernelTerm{KernelKind::kErf, 0.46, 0.33}});
    ASSERT_TRUE(longRangeOnly.has_value());
    EXPECT_TRUE(longRangeOnly->IsPositiveDefinite());

    auto erfc = kernel(
        {KernelTerm{KernelKind::kCoulomb, 1.0, 0.0}, KernelTerm{KernelKind::kErf, -1.0, 0.33}});
    ASSERT_TRUE(erfc.has_value());
    EXPECT_TRUE(erfc->IsPositiveDefinite());

    auto negativeCoulomb = kernel(
        {KernelTerm{KernelKind::kCoulomb, -0.1, 0.0}, KernelTerm{KernelKind::kErf, 1.5, 0.33}});
    ASSERT_TRUE(negativeCoulomb.has_value());
    EXPECT_FALSE(negativeCoulomb->IsPositiveDefinite());

    auto negativeEndpoint = kernel(
        {KernelTerm{KernelKind::kCoulomb, 0.1, 0.0}, KernelTerm{KernelKind::kErf, -0.2, 0.33}});
    ASSERT_TRUE(negativeEndpoint.has_value());
    EXPECT_FALSE(negativeEndpoint->IsPositiveDefinite());

    auto twoErfTerms =
        kernel({KernelTerm{KernelKind::kErf, 1.0, 0.33}, KernelTerm{KernelKind::kErf, -0.5, 0.5}});
    ASSERT_TRUE(twoErfTerms.has_value());
    EXPECT_FALSE(twoErfTerms->IsPositiveDefinite());

    // Any term outside the one-Coulomb-plus-one-erf family is uncertified:
    // a negative Coulomb or erf coefficient beside a positive Gaussian term
    // can turn the multiplier negative at large k.
    auto mixedNegativeCoulomb = kernel({KernelTerm{KernelKind::kCoulomb, -1.0, 0.0},
                                        KernelTerm{KernelKind::kErf, 2.0, 0.33},
                                        KernelTerm{KernelKind::kGaussian, 1.0, 0.5}});
    ASSERT_TRUE(mixedNegativeCoulomb.has_value());
    EXPECT_FALSE(mixedNegativeCoulomb->IsPositiveDefinite());
    auto mixedNegativeErf = kernel(
        {KernelTerm{KernelKind::kErf, -1.0, 0.33}, KernelTerm{KernelKind::kGaussian, 1.0, 0.5}});
    ASSERT_TRUE(mixedNegativeErf.has_value());
    EXPECT_FALSE(mixedNegativeErf->IsPositiveDefinite());
    auto gaussianOnly = kernel({KernelTerm{KernelKind::kGaussian, 1.0, 0.5}});
    ASSERT_TRUE(gaussianOnly.has_value());
    EXPECT_FALSE(gaussianOnly->IsPositiveDefinite());

    // Zero-weight terms are dropped before parameter validation: a zeroed
    // erf entry with a zero parameter leaves the pure Coulomb term.
    auto zeroWeight = kernel(
        {KernelTerm{KernelKind::kCoulomb, 1.0, 0.0}, KernelTerm{KernelKind::kErf, 0.0, 0.0}});
    ASSERT_TRUE(zeroWeight.has_value());
    EXPECT_TRUE(zeroWeight->IsPureCoulomb());

    EXPECT_FALSE(kernel({KernelTerm{KernelKind::kErf, 0.0, 0.0}}).has_value());

    auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(molecule.has_value());
    auto basis = qcx::testing::MakeSto3gBasis();
    ASSERT_TRUE(basis.has_value());
    const std::vector<ShellQuartet> quartets = {ShellQuartet{0, 0, 1, 1}};

    EriBatchOptions outsideCone;
    outsideCone.kernel = *negativeEndpoint;
    auto refused = qcx::integrals::ComputeEriBatch(*molecule, *basis, quartets, outsideCone);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(refused.error().id, qcx::integrals::refusal::kKernelKindUnserved.id);

    auto gaussian = kernel({KernelTerm{KernelKind::kGaussianR2, 1.0, 0.5}});
    ASSERT_TRUE(gaussian.has_value());
    EXPECT_FALSE(gaussian->IsPositiveDefinite());
    EriBatchOptions gaussianOptions;
    gaussianOptions.kernel = *gaussian;
    auto refusedGaussian =
        qcx::integrals::ComputeEriBatch(*molecule, *basis, quartets, gaussianOptions);
    ASSERT_FALSE(refusedGaussian.has_value());
    EXPECT_EQ(refusedGaussian.error().id, qcx::integrals::refusal::kKernelKindUnserved.id);

    auto erf = kernel({KernelTerm{KernelKind::kErf, 1.0, 0.33}});
    ASSERT_TRUE(erf.has_value());
    EriBatchOptions certifiedOptions;
    certifiedOptions.kernel = *erf;
    auto refusedCertified =
        qcx::integrals::ComputeEriBatchCertified(*molecule, *basis, quartets, certifiedOptions);
    ASSERT_FALSE(refusedCertified.has_value());
    EXPECT_EQ(refusedCertified.error().id, qcx::integrals::refusal::kKernelKindUnserved.id);
}

} // namespace
