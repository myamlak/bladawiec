// The attenuated two-electron value engine: the erf ssss reference against
// 60-digit mpmath values, the dual-channel combined kernel against its two
// separate channels, the endpoint limits, and the kernel positivity cone and
// admission refusals.

#include "h2_sto3g.hpp"
#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/eri_batch.hpp"
#include "qcx/integrals/eri_block_layout.hpp"
#include "qcx/integrals/limits.hpp"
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

TEST(AttenuatedEriTest, CombinedKernelIsLinearInItsChannels) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;

    auto coulomb = TwoElectronKernel::Coulomb();
    auto erf = TwoElectronKernel::Create({KernelTerm{KernelKind::kErf, 1.0, 0.33}});
    ASSERT_TRUE(erf.has_value());
    auto combined = TwoElectronKernel::Create(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.33}});
    ASSERT_TRUE(combined.has_value());
    auto shortRange = TwoElectronKernel::Create(
        {KernelTerm{KernelKind::kCoulomb, 0.3, 0.0}, KernelTerm{KernelKind::kErf, -0.3, 0.33}});
    ASSERT_TRUE(shortRange.has_value());

    const std::vector<ShellQuartet> quartets = {ShellQuartet{4, 4, 4, 4},
                                                ShellQuartet{4, 3, 0, 0},
                                                ShellQuartet{2, 2, 0, 0},
                                                ShellQuartet{1, 4, 1, 4}};

    const auto evaluateAll = [&](const TwoElectronKernel& kernel) {
        EriBatchOptions options;
        options.kernel = kernel;
        return qcx::integrals::ComputeEriBatch(*molecule, *basis, quartets, options);
    };

    auto coulombBatch = evaluateAll(coulomb);
    ASSERT_TRUE(coulombBatch.has_value()) << coulombBatch.error().message;
    auto erfBatch = evaluateAll(*erf);
    ASSERT_TRUE(erfBatch.has_value()) << erfBatch.error().message;
    auto combinedBatch = evaluateAll(*combined);
    ASSERT_TRUE(combinedBatch.has_value()) << combinedBatch.error().message;
    auto shortBatch = evaluateAll(*shortRange);
    ASSERT_TRUE(shortBatch.has_value()) << shortBatch.error().message;

    ASSERT_EQ(coulombBatch->values.size(), erfBatch->values.size());
    ASSERT_EQ(coulombBatch->values.size(), combinedBatch->values.size());
    ASSERT_EQ(coulombBatch->values.size(), shortBatch->values.size());

    for (std::size_t i = 0; i < coulombBatch->values.size(); ++i)
    {
        const double expected = 0.19 * coulombBatch->values[i] + 0.46 * erfBatch->values[i];
        EXPECT_NEAR(combinedBatch->values[i], expected, 1e-14) << "element " << i;
        const double expectedShort = 0.3 * (coulombBatch->values[i] - erfBatch->values[i]);
        EXPECT_NEAR(shortBatch->values[i], expectedShort, 1e-14) << "element " << i;
    }
}

TEST(AttenuatedEriTest, DAndFShellQuartetsMatchTheHighPrecisionReference) {
    if (qcx::integrals::kMaxEngineL < 3)
    {
        GTEST_SKIP() << "this build's kMaxEngineL is below the f shells";
    }

    // A synthetic two-atom H2 basis with S, D and F shells on each H atom at
    // R = 1.4 bohr. The d quartet (d0,d1|d0,d1) has L = 8 and the f quartet
    // L = 12; both values come from the independent 60-digit mpmath scheme
    // (tools/gen_md_reference.py functions with the erf channel's
    // kappa/alphaOmega seed and recurrence). Non-zero spot picks exercise
    // both channels of the combined CAM-B3LYP kernel.
    auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::basisset::ParseNwchemText(R"(BASIS "ao basis" SPHERICAL PRINT
H    S
      1.0000000000000000E+00       1.0000000000000000E+00
H    D
      8.0000000000000000E-01       1.0000000000000000E+00
H    F
      6.0000000000000000E-01       1.0000000000000000E+00
END
)");
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto pairList = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairList.has_value()) << pairList.error().message;

    std::size_t d0 = pairList->shells.size();
    std::size_t d1 = pairList->shells.size();
    std::size_t f0 = pairList->shells.size();
    std::size_t f1 = pairList->shells.size();

    for (std::size_t s = 0; s < pairList->shells.size(); ++s)
    {
        const qcx::integrals::ShellInfo& shell = pairList->shells[s];

        if (shell.angularMomentum == 2 && shell.atomIndex == 0)
        {
            d0 = s;
        }

        if (shell.angularMomentum == 2 && shell.atomIndex == 1)
        {
            d1 = s;
        }

        if (shell.angularMomentum == 3 && shell.atomIndex == 0)
        {
            f0 = s;
        }

        if (shell.angularMomentum == 3 && shell.atomIndex == 1)
        {
            f1 = s;
        }
    }

    ASSERT_LT(d0, pairList->shells.size());
    ASSERT_LT(d1, pairList->shells.size());
    ASSERT_LT(f0, pairList->shells.size());
    ASSERT_LT(f1, pairList->shells.size());
    ASSERT_LT(d0, d1);
    ASSERT_LT(f0, f1);

    auto erf = TwoElectronKernel::Create({KernelTerm{KernelKind::kErf, 1.0, 0.33}});
    ASSERT_TRUE(erf.has_value());
    auto cam = TwoElectronKernel::Create(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.33}});
    ASSERT_TRUE(cam.has_value());

    struct Pick {
        std::size_t fi;
        std::size_t fj;
        std::size_t fk;
        std::size_t fl;
        double erfValue;
        double camValue;
    };

    const auto checkQuartet = [&](const ShellQuartet& quartet,
                                  std::size_t n,
                                  const std::vector<Pick>& picks,
                                  double tolerance) {
        const std::vector<ShellQuartet> quartets = {quartet};

        for (const TwoElectronKernel* kernel : {&*erf, &*cam})
        {
            EriBatchOptions options;
            options.kernel = *kernel;
            auto batch = qcx::integrals::ComputeEriBatch(*molecule, *basis, quartets, options);
            ASSERT_TRUE(batch.has_value()) << batch.error().message;
            ASSERT_EQ(batch->computed.size(), 1U);
            EXPECT_EQ(batch->computed[0].i, quartet.i);
            EXPECT_EQ(batch->computed[0].j, quartet.j);
            EXPECT_EQ(batch->computed[0].k, quartet.k);
            EXPECT_EQ(batch->computed[0].l, quartet.l);
            ASSERT_EQ(batch->values.size(), n * n * n * n);

            for (const Pick& pick : picks)
            {
                const std::size_t index =
                    qcx::integrals::EriBlockIndex(pick.fi, pick.fj, pick.fk, pick.fl, n, n, n, n);
                const double expected = kernel == &*erf ? pick.erfValue : pick.camValue;
                EXPECT_NEAR(batch->values[index], expected, tolerance)
                    << "quartet " << quartet.i << quartet.j << quartet.k << quartet.l << " pick "
                    << pick.fi << "," << pick.fj << "," << pick.fk << "," << pick.fl;
            }
        }
    };

    checkQuartet(ShellQuartet{d0, d1, d0, d1},
                 5,
                 {{0,
                   0,
                   0,
                   0,
                   0.024292655033380413557569661164865453,
                   0.031378542628962899482805840707779565},
                  {2,
                   0,
                   0,
                   2,
                   -0.00044942245220345662235355153595264082,
                   -0.0031788761720198030460400185636482789},
                  {4,
                   4,
                   4,
                   4,
                   0.00011943093822530321801205974781861034,
                   0.0014540597811347579875401109722741059}},
                 1e-14);

    checkQuartet(ShellQuartet{f0, f1, f0, f1},
                 7,
                 {{0,
                   0,
                   0,
                   0,
                   0.0064481205626376514476256804999733628,
                   0.0082534050639433849883744061421461111},
                  {2,
                   0,
                   0,
                   2,
                   0.0097625962605857583883625537793289567,
                   0.006719216958836142322159003709646762},
                  {6,
                   6,
                   6,
                   6,
                   0.010538871353757404365648932886709741,
                   0.013154615031467398429054867175162207},
                  {1,
                   2,
                   3,
                   4,
                   -0.0053901588510532272135383249032211546,
                   -0.0078299671502304461514310291932025668},
                  {3,
                   1,
                   4,
                   2,
                   0.0010432878996123928017803280503898789,
                   0.0013678352404258286723187669366556396}},
                 1e-12);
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
