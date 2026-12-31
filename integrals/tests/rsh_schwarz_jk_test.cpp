// The kernel Schwarz bound and the direct J/K builder with an attenuated
// exchange kernel: the combined-kernel diagonal bounds every quartet element
// on the fast set, the bound refuses kernels outside the served cone, and
// BuildJkMany contracts a Coulomb J with a combined-kernel K, each on its own
// Schwarz bounds.

#include "alkane_sto3g.hpp"
#include "h2_sto3g.hpp"
#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/eri_batch.hpp"
#include "qcx/integrals/eri_cache.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/ri_engine.hpp"
#include "qcx/integrals/screening.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/memory/tensor.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <filesystem>
#include <gtest/gtest.h>
#include <span>
#include <utility>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using qcx::integrals::DensitySymmetry;
using qcx::integrals::DirectJkFockBuilder;
using qcx::integrals::EriBatchOptions;
using qcx::integrals::FockBuildOptions;
using qcx::integrals::JkRequest;
using qcx::integrals::KernelKind;
using qcx::integrals::KernelTerm;
using qcx::integrals::ShellQuartet;
using qcx::integrals::TwoElectronKernel;

TwoElectronKernel KernelOf(std::vector<KernelTerm> terms) {
    auto kernel = TwoElectronKernel::Create(std::move(terms));
    EXPECT_TRUE(kernel.has_value());

    if (!kernel.has_value())
    {
        return TwoElectronKernel::Coulomb();
    }

    return std::move(*kernel);
}

Eigen::MatrixXd MakeMatrix(std::size_t n, bool symmetric, unsigned seed) {
    Eigen::MatrixXd matrix(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (Eigen::Index i = 0; i < matrix.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < matrix.cols(); ++j)
        {
            const double value =
                std::sin(static_cast<double>(seed) * 0.37 + static_cast<double>(i * 11 + j * 7));
            matrix(i, j) = 0.25 * value;
        }
    }

    return symmetric ? Eigen::MatrixXd(0.5 * (matrix + matrix.transpose())) : matrix;
}

CpuTensor2 AsTensor(const Eigen::MatrixXd& matrix) {
    auto tensor = qcx::testing::ToTensor(matrix);
    EXPECT_TRUE(tensor.has_value());
    return std::move(*tensor);
}

double MaxAbsDiff(const CpuTensor2& a, const Eigen::MatrixXd& b) {
    return (qcx::testing::ToMatrix(a) - b).cwiseAbs().maxCoeff();
}

double MaxAbsDiff(const CpuTensor2& a, const CpuTensor2& b) {
    return MaxAbsDiff(a, qcx::testing::ToMatrix(b));
}

qcx::Result<DirectJkFockBuilder> MakeBuilder(const qcx::molecule::Molecule& molecule,
                                             const qcx::basisset::BasisSet& basisSet,
                                             std::size_t n) {
    auto zero =
        AsTensor(Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
    FockBuildOptions options;
    options.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.maxParallelChunks = 1;
    options.useCertifiedMixedPrecision = false;
    return DirectJkFockBuilder::Create(molecule, basisSet, zero, options);
}

std::size_t ShellFunctionCountOf(const qcx::integrals::ShellInfo& shell) {
    return shell.contractionCount *
           (shell.isSpherical ? static_cast<std::size_t>(2 * shell.angularMomentum + 1)
                              : static_cast<std::size_t>((shell.angularMomentum + 1) *
                                                         (shell.angularMomentum + 2) / 2));
}

TEST(RshSchwarzTest, CombinedKernelDiagonalBoundsEveryQuartetOrRefuses) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto pairList = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairList.has_value()) << pairList.error().message;

    const std::size_t nShells = pairList->shells.size();
    std::vector<ShellQuartet> quartets;

    for (std::size_t i = 0; i < nShells; ++i)
    {
        for (std::size_t j = i; j < nShells; ++j)
        {
            for (std::size_t k = 0; k < nShells; ++k)
            {
                for (std::size_t l = k; l < nShells; ++l)
                {
                    quartets.push_back(ShellQuartet{i, j, k, l});
                }
            }
        }
    }

    auto coulombBounds = qcx::integrals::ComputeSchwarzBounds(*molecule, *basis);
    ASSERT_TRUE(coulombBounds.has_value()) << coulombBounds.error().message;
    const TwoElectronKernel coulomb = TwoElectronKernel::Coulomb();
    auto coulombKernelBounds = qcx::integrals::ComputeSchwarzBounds(*molecule, *basis, coulomb);
    ASSERT_TRUE(coulombKernelBounds.has_value()) << coulombKernelBounds.error().message;
    ASSERT_EQ(coulombKernelBounds->size(), coulombBounds->size());

    for (std::size_t p = 0; p < coulombBounds->size(); ++p)
    {
        EXPECT_EQ((*coulombKernelBounds)[p], (*coulombBounds)[p]) << "pair " << p;
    }

    const std::vector<TwoElectronKernel> kernels = {
        KernelOf({KernelTerm{KernelKind::kCoulomb, 0.19, 0.0},
                  KernelTerm{KernelKind::kErf, 0.46, 0.33}}),
        KernelOf({KernelTerm{KernelKind::kErf, 1.0, 0.5}}),
        KernelOf(
            {KernelTerm{KernelKind::kCoulomb, 1.0, 0.0}, KernelTerm{KernelKind::kErf, -1.0, 0.7}}),
        KernelOf(
            {KernelTerm{KernelKind::kCoulomb, 0.3, 0.0}, KernelTerm{KernelKind::kErf, -0.3, 0.5}}),
        KernelOf(
            {KernelTerm{KernelKind::kCoulomb, 2.5, 0.0}, KernelTerm{KernelKind::kErf, 1.7, 0.4}}),
        KernelOf(
            {KernelTerm{KernelKind::kCoulomb, 1.0, 0.0}, KernelTerm{KernelKind::kErf, -1.0, 50.0}}),
    };

    for (const TwoElectronKernel& kernel : kernels)
    {
        ASSERT_TRUE(kernel.IsPositiveDefinite());
        auto bounds = qcx::integrals::ComputeSchwarzBounds(*molecule, *basis, kernel);
        ASSERT_TRUE(bounds.has_value()) << bounds.error().message;
        ASSERT_EQ(bounds->size(), pairList->pairs.size());

        EriBatchOptions options;
        options.kernel = kernel;
        auto batch = qcx::integrals::ComputeEriBatch(*molecule, *basis, quartets, options);
        ASSERT_TRUE(batch.has_value()) << batch.error().message;

        std::size_t offset = 0;
        double worstRatio = 0.0;

        for (const ShellQuartet& quartet : batch->computed)
        {
            const std::size_t braI = std::min(quartet.i, quartet.j);
            const std::size_t braJ = std::max(quartet.i, quartet.j);
            const std::size_t ketK = std::min(quartet.k, quartet.l);
            const std::size_t ketL = std::max(quartet.k, quartet.l);
            const double bound = (*bounds)[qcx::integrals::PairIndexOf(braI, braJ, *pairList)] *
                                 (*bounds)[qcx::integrals::PairIndexOf(ketK, ketL, *pairList)];
            const std::size_t block = ShellFunctionCountOf(pairList->shells[quartet.i]) *
                                      ShellFunctionCountOf(pairList->shells[quartet.j]) *
                                      ShellFunctionCountOf(pairList->shells[quartet.k]) *
                                      ShellFunctionCountOf(pairList->shells[quartet.l]);

            for (std::size_t e = 0; e < block; ++e)
            {
                const double magnitude = std::abs(batch->values[offset + e]);

                if (bound > 0.0)
                {
                    worstRatio = std::max(worstRatio, magnitude / bound);
                }

                EXPECT_LE(magnitude, bound) << "quartet (" << quartet.i << "," << quartet.j << "|"
                                            << quartet.k << "," << quartet.l << ") element " << e;
            }

            offset += block;
        }

        EXPECT_EQ(offset, batch->values.size());
        EXPECT_LE(worstRatio, 1.0);
    }

    auto negativeCoulomb = TwoElectronKernel::Create(
        {KernelTerm{KernelKind::kCoulomb, -0.5, 0.0}, KernelTerm{KernelKind::kErf, 1.0, 0.5}});
    ASSERT_TRUE(negativeCoulomb.has_value());
    auto refusedNegative =
        qcx::integrals::ComputeSchwarzBounds(*molecule, *basis, *negativeCoulomb);
    ASSERT_FALSE(refusedNegative.has_value());
    EXPECT_EQ(refusedNegative.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(refusedNegative.error().id, qcx::integrals::refusal::kKernelKindUnserved.id);

    auto outsideCone = TwoElectronKernel::Create(
        {KernelTerm{KernelKind::kCoulomb, 1.0, 0.0}, KernelTerm{KernelKind::kErf, -2.0, 0.5}});
    ASSERT_TRUE(outsideCone.has_value());
    auto refusedCone = qcx::integrals::ComputeSchwarzBounds(*molecule, *basis, *outsideCone);
    ASSERT_FALSE(refusedCone.has_value());
    EXPECT_EQ(refusedCone.error().id, qcx::integrals::refusal::kKernelKindUnserved.id);

    auto gaussian = TwoElectronKernel::Create({KernelTerm{KernelKind::kGaussianR2, 1.0, 1.0}});
    ASSERT_TRUE(gaussian.has_value());
    auto refusedGaussian = qcx::integrals::ComputeSchwarzBounds(*molecule, *basis, *gaussian);
    ASSERT_FALSE(refusedGaussian.has_value());
    EXPECT_EQ(refusedGaussian.error().id, qcx::integrals::refusal::kKernelKindUnserved.id);
}

TEST(RshSchwarzTest, ChunkedKernelSweepMatchesTheSingleChunk) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto cam = TwoElectronKernel::Create(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.33}});
    ASSERT_TRUE(cam.has_value());

    auto singleChunk = qcx::integrals::ComputeSchwarzBounds(*molecule, *basis, *cam, 0);
    ASSERT_TRUE(singleChunk.has_value()) << singleChunk.error().message;
    auto pairChunks = qcx::integrals::ComputeSchwarzBounds(*molecule, *basis, *cam, 1);
    ASSERT_TRUE(pairChunks.has_value()) << pairChunks.error().message;
    ASSERT_EQ(pairChunks->size(), singleChunk->size());

    for (std::size_t p = 0; p < singleChunk->size(); ++p)
    {
        EXPECT_EQ((*pairChunks)[p], (*singleChunk)[p]) << "pair " << p;
    }

    auto pureChunked = qcx::integrals::ComputeSchwarzBounds(*molecule, *basis, 1);
    ASSERT_TRUE(pureChunked.has_value()) << pureChunked.error().message;
    auto pureSingle = qcx::integrals::ComputeSchwarzBounds(*molecule, *basis);
    ASSERT_TRUE(pureSingle.has_value()) << pureSingle.error().message;
    ASSERT_EQ(pureChunked->size(), pureSingle->size());

    for (std::size_t p = 0; p < pureSingle->size(); ++p)
    {
        EXPECT_EQ((*pureChunked)[p], (*pureSingle)[p]) << "pair " << p;
    }
}

TEST(RshJkTest, BuildJkManyContractsCombinedExchangeOnItsOwnBounds) {
    auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto pairList = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairList.has_value()) << pairList.error().message;
    const std::size_t n = pairList->functionCount;
    auto builder = MakeBuilder(*molecule, *basis, n);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;

    const CpuTensor2 symmetric = AsTensor(MakeMatrix(n, true, 7U));
    const CpuTensor2 asymmetric = AsTensor(MakeMatrix(n, false, 13U));
    const CpuTensor2 antisymmetric =
        AsTensor(MakeMatrix(n, false, 19U) - MakeMatrix(n, false, 19U).transpose());

    const TwoElectronKernel coulomb = TwoElectronKernel::Coulomb();
    const TwoElectronKernel erf = KernelOf({KernelTerm{KernelKind::kErf, 1.0, 0.33}});
    const TwoElectronKernel cam = KernelOf(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.33}});
    const TwoElectronKernel scaled = KernelOf(
        {KernelTerm{KernelKind::kCoulomb, 4.0, 0.0}, KernelTerm{KernelKind::kErf, 4.0, 0.33}});

    const JkRequest kOnly{&symmetric, DensitySymmetry::kSymmetric, false, true};
    auto kCoulomb = builder->BuildJkMany(std::span<const JkRequest>(&kOnly, 1), &coulomb);
    ASSERT_TRUE(kCoulomb.has_value()) << kCoulomb.error().message;
    auto kErf = builder->BuildJkMany(std::span<const JkRequest>(&kOnly, 1), &erf);
    ASSERT_TRUE(kErf.has_value()) << kErf.error().message;
    auto kCam = builder->BuildJkMany(std::span<const JkRequest>(&kOnly, 1), &cam);
    ASSERT_TRUE(kCam.has_value()) << kCam.error().message;
    auto kScaled = builder->BuildJkMany(std::span<const JkRequest>(&kOnly, 1), &scaled);
    ASSERT_TRUE(kScaled.has_value()) << kScaled.error().message;

    const Eigen::MatrixXd coulombMatrix = qcx::testing::ToMatrix(*kCoulomb->matrices[0].exchange);
    const Eigen::MatrixXd erfMatrix = qcx::testing::ToMatrix(*kErf->matrices[0].exchange);
    const Eigen::MatrixXd camReference = 0.19 * coulombMatrix + 0.46 * erfMatrix;
    const Eigen::MatrixXd scaledReference = 4.0 * (coulombMatrix + erfMatrix);
    EXPECT_LE(MaxAbsDiff(*kCam->matrices[0].exchange, camReference), 1e-12);
    EXPECT_LE(MaxAbsDiff(*kScaled->matrices[0].exchange, scaledReference), 1e-11);

    const JkRequest jOnly{&symmetric, DensitySymmetry::kSymmetric, true, false};
    auto jPure = builder->BuildJkMany(std::span<const JkRequest>(&jOnly, 1));
    ASSERT_TRUE(jPure.has_value()) << jPure.error().message;
    const JkRequest both{&symmetric, DensitySymmetry::kSymmetric, true, true};
    auto mixed = builder->BuildJkMany(std::span<const JkRequest>(&both, 1), &cam);
    ASSERT_TRUE(mixed.has_value()) << mixed.error().message;
    ASSERT_TRUE(mixed->matrices[0].coulomb.has_value());
    ASSERT_TRUE(mixed->matrices[0].exchange.has_value());
    EXPECT_EQ(MaxAbsDiff(*mixed->matrices[0].coulomb, *jPure->matrices[0].coulomb), 0.0);
    EXPECT_EQ(MaxAbsDiff(*mixed->matrices[0].exchange, *kCam->matrices[0].exchange), 0.0);
    EXPECT_EQ(mixed->stats.parts, 2U);
    EXPECT_EQ(mixed->stats.quartetPasses, jPure->stats.quartetPasses + kCam->stats.quartetPasses);
    EXPECT_EQ(mixed->stats.unionQuartets, jPure->stats.unionQuartets + kCam->stats.unionQuartets);
    ASSERT_EQ(mixed->stats.partQuartets.size(), 2U);
    EXPECT_EQ(mixed->stats.partQuartets[0], jPure->stats.partQuartets[0]);
    EXPECT_EQ(mixed->stats.partQuartets[1], kCam->stats.partQuartets[0]);

    const JkRequest antiBoth{&antisymmetric, DensitySymmetry::kAntisymmetric, true, true};
    auto antiMixed = builder->BuildJkMany(std::span<const JkRequest>(&antiBoth, 1), &cam);
    ASSERT_TRUE(antiMixed.has_value()) << antiMixed.error().message;
    EXPECT_EQ(qcx::testing::ToMatrix(*antiMixed->matrices[0].coulomb).cwiseAbs().maxCoeff(), 0.0);
    const JkRequest antiK{&antisymmetric, DensitySymmetry::kAntisymmetric, false, true};
    auto antiKOnly = builder->BuildJkMany(std::span<const JkRequest>(&antiK, 1), &cam);
    ASSERT_TRUE(antiKOnly.has_value()) << antiKOnly.error().message;
    EXPECT_EQ(MaxAbsDiff(*antiMixed->matrices[0].exchange, *antiKOnly->matrices[0].exchange), 0.0);

    const JkRequest asymBoth{&asymmetric, DensitySymmetry::kAsymmetric, true, true};
    auto asymMixed = builder->BuildJkMany(std::span<const JkRequest>(&asymBoth, 1), &cam);
    ASSERT_TRUE(asymMixed.has_value()) << asymMixed.error().message;
    const JkRequest asymJ{&asymmetric, DensitySymmetry::kAsymmetric, true, false};
    auto asymJOnly = builder->BuildJkMany(std::span<const JkRequest>(&asymJ, 1));
    ASSERT_TRUE(asymJOnly.has_value()) << asymJOnly.error().message;
    const JkRequest asymK{&asymmetric, DensitySymmetry::kAsymmetric, false, true};
    auto asymKOnly = builder->BuildJkMany(std::span<const JkRequest>(&asymK, 1), &cam);
    ASSERT_TRUE(asymKOnly.has_value()) << asymKOnly.error().message;
    EXPECT_EQ(MaxAbsDiff(*asymMixed->matrices[0].coulomb, *asymJOnly->matrices[0].coulomb), 0.0);
    EXPECT_EQ(MaxAbsDiff(*asymMixed->matrices[0].exchange, *asymKOnly->matrices[0].exchange), 0.0);

    auto gaussian = TwoElectronKernel::Create({KernelTerm{KernelKind::kGaussianR2, 1.0, 1.0}});
    ASSERT_TRUE(gaussian.has_value());
    auto refusedGaussian = builder->BuildJkMany(std::span<const JkRequest>(&kOnly, 1), &*gaussian);
    ASSERT_FALSE(refusedGaussian.has_value());
    EXPECT_EQ(refusedGaussian.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(refusedGaussian.error().id, qcx::integrals::refusal::kKernelKindUnserved.id);

    auto outsideCone = TwoElectronKernel::Create(
        {KernelTerm{KernelKind::kCoulomb, 1.0, 0.0}, KernelTerm{KernelKind::kErf, -2.0, 0.33}});
    ASSERT_TRUE(outsideCone.has_value());
    auto refusedCone = builder->BuildJkMany(std::span<const JkRequest>(&kOnly, 1), &*outsideCone);
    ASSERT_FALSE(refusedCone.has_value());
    EXPECT_EQ(refusedCone.error().id, qcx::integrals::refusal::kKernelKindUnserved.id);
}

TEST(RshJkTest, CamExchangeScreeningErrorIsBoundedByTheThreshold) {
    // Butane/def2-SVP with the CAM-B3LYP kernel: the default density screen
    // (kNormal, tau = 1e-10) is compared with the same walk at an effective
    // 1e-16 threshold (the density is scaled by tau / 1e-16, which divides
    // the screen threshold by the same factor; K is linear in the density,
    // so the scaled result is divided back out). The dropped quartets are
    // weighted integrals, so the K-element error must stay under 100 tau.
    auto molecule = qcx::testing::MakeAlkaneSto3g(4);
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const std::filesystem::path root(QcxBasisDataDir);
    auto basis = qcx::basisset::ParseNwchemDirectoryFiltered((root / "def2-svp").string(),
                                                             std::array<int, 2>{1, 6});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto pairList = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairList.has_value()) << pairList.error().message;
    const std::size_t n = pairList->functionCount;

    FockBuildOptions options;
    options.accuracy = qcx::integrals::AccuracyPreset::kNormal;
    options.maxParallelChunks = 1;
    options.useCertifiedMixedPrecision = false;
    auto zero =
        AsTensor(Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
    auto builder = DirectJkFockBuilder::Create(*molecule, *basis, zero, options);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;

    Eigen::MatrixXd density = MakeMatrix(n, true, 311U);

    for (Eigen::Index i = 0; i < density.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < density.cols(); ++j)
        {
            density(i, j) *= std::exp(-0.05 * static_cast<double>(std::abs(i - j)));
        }
    }

    const TwoElectronKernel cam = KernelOf(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.33}});
    const double tau = qcx::integrals::DensityThreshold(options.accuracy);
    const double scale = tau / 1e-16;

    const CpuTensor2 densityTensor = AsTensor(density);
    const CpuTensor2 scaledTensor = AsTensor(scale * density);
    const JkRequest screenedRequest{&densityTensor, DensitySymmetry::kSymmetric, false, true};
    const JkRequest tightRequest{&scaledTensor, DensitySymmetry::kSymmetric, false, true};

    auto screened = builder->BuildJkMany(std::span<const JkRequest>(&screenedRequest, 1), &cam);
    ASSERT_TRUE(screened.has_value()) << screened.error().message;
    auto tight = builder->BuildJkMany(std::span<const JkRequest>(&tightRequest, 1), &cam);
    ASSERT_TRUE(tight.has_value()) << tight.error().message;

    ASSERT_TRUE(screened->matrices[0].exchange.has_value());
    ASSERT_TRUE(tight->matrices[0].exchange.has_value());
    const Eigen::MatrixXd screenedK = qcx::testing::ToMatrix(*screened->matrices[0].exchange);
    const Eigen::MatrixXd tightK =
        (1.0 / scale) * qcx::testing::ToMatrix(*tight->matrices[0].exchange);
    const double maxError = (screenedK - tightK).cwiseAbs().maxCoeff();
    EXPECT_LE(maxError, 100.0 * tau);
    EXPECT_LT(screened->stats.quartetsEvaluated, tight->stats.quartetsEvaluated);
}

TEST(RshJkTest, RiJLinkRoutesAttenuatedExchangeThroughTheDirectKernel) {
    auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto pairList = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairList.has_value()) << pairList.error().message;
    const std::size_t n = pairList->functionCount;
    const CpuTensor2 core = AsTensor(MakeMatrix(n, true, 3U) +
                                     0.5 * Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(n),
                                                                     static_cast<Eigen::Index>(n)));
    const CpuTensor2 density = AsTensor(MakeMatrix(n, true, 7U));
    const TwoElectronKernel cam = KernelOf(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.33}});

    qcx::integrals::RiEngineOptions options;
    options.accuracy = qcx::integrals::AccuracyPreset::kTight;
    auto baseline =
        qcx::integrals::RiJkFockBuilder::Create(*molecule, *basis, *basis, core, options);
    ASSERT_TRUE(baseline.has_value()) << baseline.error().message;
    qcx::integrals::RiEngineOptions attenuated = options;
    attenuated.exchangeKernel = cam;
    auto ri = qcx::integrals::RiJkFockBuilder::Create(*molecule, *basis, *basis, core, attenuated);
    ASSERT_TRUE(ri.has_value()) << ri.error().message;

    auto jBaseline = baseline->BuildCoulombOnly(density);
    auto jAttenuated = ri->BuildCoulombOnly(density);
    ASSERT_TRUE(jBaseline.has_value() && jAttenuated.has_value());
    EXPECT_EQ(MaxAbsDiff(*jAttenuated, *jBaseline), 0.0) << "RI-J stays pure Coulomb";

    auto direct = MakeBuilder(*molecule, *basis, n);
    ASSERT_TRUE(direct.has_value()) << direct.error().message;
    const JkRequest kOnly{&density, DensitySymmetry::kSymmetric, false, true};
    auto directK = direct->BuildJkMany(std::span<const JkRequest>(&kOnly, 1), &cam);
    ASSERT_TRUE(directK.has_value()) << directK.error().message;
    const Eigen::MatrixXd expectedHalf =
        qcx::testing::ToMatrix(core) - qcx::testing::ToMatrix(*directK->matrices[0].exchange);
    auto exchangeHalf = ri->BuildExchangeOnly(density);
    ASSERT_TRUE(exchangeHalf.has_value()) << exchangeHalf.error().message;
    EXPECT_LE(MaxAbsDiff(*exchangeHalf, expectedHalf), 1e-12);

    auto fused = ri->BuildFock(density);
    ASSERT_TRUE(fused.has_value()) << fused.error().message;
    const Eigen::MatrixXd splitSum =
        qcx::testing::ToMatrix(*exchangeHalf) + qcx::testing::ToMatrix(*jAttenuated);
    EXPECT_LE(MaxAbsDiff(*fused, splitSum), 1e-13);

    qcx::integrals::RiEngineOptions pureOptions = options;
    pureOptions.exchangeKernel = TwoElectronKernel::Coulomb();
    auto pure =
        qcx::integrals::RiJkFockBuilder::Create(*molecule, *basis, *basis, core, pureOptions);
    ASSERT_TRUE(pure.has_value()) << pure.error().message;
    auto pureHalf = pure->BuildExchangeOnly(density);
    auto baselineHalf = baseline->BuildExchangeOnly(density);
    ASSERT_TRUE(pureHalf.has_value() && baselineHalf.has_value());
    EXPECT_EQ(MaxAbsDiff(*pureHalf, *baselineHalf), 0.0);

    qcx::integrals::RiEngineOptions badOptions = options;
    badOptions.exchangeKernel = KernelOf({KernelTerm{KernelKind::kGaussianR2, 1.0, 1.0}});
    auto refused =
        qcx::integrals::RiJkFockBuilder::Create(*molecule, *basis, *basis, core, badOptions);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(refused.error().id, qcx::integrals::refusal::kKernelKindUnserved.id);
}

TEST(RshJkTest, TheEriValueCachesRefuseANonCoulombKernel) {
    auto molecule = qcx::testing::MakeH2Sto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = qcx::testing::MakeSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto pairList = qcx::integrals::BuildShellPairs(*molecule, *basis);
    ASSERT_TRUE(pairList.has_value()) << pairList.error().message;

    std::size_t fp64Calls = 0;
    qcx::integrals::EriBatchCache::UnderlyingEngine engine =
        [&](const std::vector<ShellQuartet>& request) -> qcx::Result<qcx::integrals::EriBatch> {
        ++fp64Calls;
        return qcx::integrals::ComputeEriBatch(*molecule, *basis, request);
    };
    qcx::integrals::EriBatchCache::UnderlyingCertifiedEngine certifiedEngine =
        [&](const std::vector<ShellQuartet>& request)
        -> qcx::Result<qcx::integrals::CertifiedBatch> {
        return qcx::integrals::ComputeEriBatchCertified(*molecule, *basis, request);
    };
    auto cache = qcx::integrals::EriBatchCache::Create(
        std::size_t{1024} * 1024, *pairList, engine, certifiedEngine);
    ASSERT_TRUE(cache.has_value()) << cache.error().message;

    const std::vector<ShellQuartet> quartets = {ShellQuartet{0, 0, 0, 0}};
    const TwoElectronKernel erf = KernelOf({KernelTerm{KernelKind::kErf, 1.0, 0.33}});
    EriBatchOptions options;
    options.kernel = erf;
    auto refused = cache->ComputeEriBatch(quartets, options);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(refused.error().id, qcx::integrals::refusal::kKernelKindUnserved.id);
    auto refusedCertified = cache->ComputeEriBatchCertified(quartets, options);
    ASSERT_FALSE(refusedCertified.has_value());
    EXPECT_EQ(refusedCertified.error().id, qcx::integrals::refusal::kKernelKindUnserved.id);
    EXPECT_EQ(fp64Calls, 0U) << "the refusal must precede any engine or stored-value read";

    EriBatchOptions pureOptions;
    pureOptions.kernel = TwoElectronKernel::Coulomb();
    auto served = cache->ComputeEriBatch(quartets, pureOptions);
    ASSERT_TRUE(served.has_value()) << served.error().message;
    EXPECT_EQ(fp64Calls, 1U);
}

} // namespace
