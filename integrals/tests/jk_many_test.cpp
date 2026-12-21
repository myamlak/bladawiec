// The many-density J/K entry (DirectJkFockBuilder::BuildJkMany): one screened
// quartet pass serves k densities.
//
// What is pinned here:
//  - a k-request call equals k one-request calls BIT FOR BIT (the package bar
//    is 1e-13; the construction gives each part its own quartets in its own
//    order, so the measured difference is exactly zero);
//  - at k = 1 a symmetric J-only (K-only) request equals BuildFock with
//    buildCoulombOnly (buildExchangeOnly) on a serial zero-H builder BIT FOR
//    BIT, on both kernel copies (AVX2 and scalar);
//  - "one pass" by the counters: every union quartet evaluated once, every
//    part's quartet contracted once;
//  - J and K for symmetric, antisymmetric and asymmetric densities against
//    the dense four-index reference;
//  - the refusals by name.

#include "alkane_sto3g.hpp"
#include "h2o_ccpvdz.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/memory/tensor.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <gtest/gtest.h>
#include <random>
#include <string>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using qcx::integrals::DensitySymmetry;
using qcx::integrals::DirectJkFockBuilder;
using qcx::integrals::FockBuildOptions;
using qcx::integrals::JkManyResult;
using qcx::integrals::JkRequest;

/// The package's bar for a k-density build against k single builds.
constexpr double kManyVersusSingleTolerance = 1e-13;

/// The bar against the dense four-index reference at kTight: the screen's
/// dropped quartets and the engine's own accuracy, measured at 1.8e-15 on this
/// fixture (whose screen keeps every candidate quartet).
constexpr double kDenseReferenceTolerance = 1e-10;

/// The water/cc-pVDZ fixture: molecule, basis, and a zero core Hamiltonian
/// (a zero H makes BuildFock return exactly its two-electron accumulation).
struct Fixture {
    qcx::molecule::Molecule molecule;
    qcx::basisset::BasisSet basis;
    std::size_t n = 0;
};

Fixture MakeFixture() {
    auto molecule = qcx::testing::MakeH2oCcpvdz();
    auto basis = qcx::testing::MakeH2oCcpvdzBasis();
    EXPECT_TRUE(molecule.has_value() && basis.has_value());
    auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    EXPECT_TRUE(overlap.has_value());
    const std::size_t n = overlap->Shape()[0];
    return Fixture{std::move(*molecule), std::move(*basis), n};
}

/// The tensor of a matrix (the conversion cannot fail for a finite n x n).
CpuTensor2 AsTensor(const Eigen::MatrixXd& matrix) {
    auto tensor = qcx::testing::ToTensor(matrix);
    EXPECT_TRUE(tensor.has_value());
    return std::move(*tensor);
}

/// A serial, fp64, kTight builder with a zero core Hamiltonian.
qcx::Result<DirectJkFockBuilder> MakeBuilder(const Fixture& fixture,
                                             bool coulombOnly,
                                             bool exchangeOnly,
                                             bool forceScalar) {
    auto zero = AsTensor(Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(fixture.n),
                                               static_cast<Eigen::Index>(fixture.n)));
    FockBuildOptions options;
    options.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.maxParallelChunks = 1;
    options.useCertifiedMixedPrecision = false;
    options.buildCoulombOnly = coulombOnly;
    options.buildExchangeOnly = exchangeOnly;
    options.forceScalarContract = forceScalar;
    return DirectJkFockBuilder::Create(fixture.molecule, fixture.basis, zero, options);
}

/// The test densities: a seeded random matrix of the asked symmetry, scaled
/// like an SCF density (entries in [-0.5, 0.5]).
Eigen::MatrixXd MakeDensity(std::size_t n, DensitySymmetry symmetry, unsigned seed) {
    std::mt19937 engine(seed);
    std::uniform_real_distribution<double> uniform(-0.5, 0.5);
    Eigen::MatrixXd matrix(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (Eigen::Index i = 0; i < matrix.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < matrix.cols(); ++j)
        {
            matrix(i, j) = uniform(engine);
        }
    }

    switch (symmetry)
    {
    case DensitySymmetry::kSymmetric:
        return 0.5 * (matrix + matrix.transpose());
    case DensitySymmetry::kAntisymmetric:
        return 0.5 * (matrix - matrix.transpose());
    case DensitySymmetry::kAsymmetric:
        return matrix;
    }

    return matrix;
}

/// A localized density: the seeded matrix of the asked symmetry restricted
/// to the function window [lo, hi), so densities on different windows screen
/// to different quartet lists on an extended molecule.
// The window and the seed are positional, in the fixture's own axis order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
Eigen::MatrixXd MakeWindowDensity(
    std::size_t n, DensitySymmetry symmetry, unsigned seed, std::size_t lo, std::size_t hi) {
    Eigen::MatrixXd full = MakeDensity(n, symmetry, seed);
    Eigen::MatrixXd window = Eigen::MatrixXd::Zero(full.rows(), full.cols());
    const auto begin = static_cast<Eigen::Index>(lo);
    const auto size = static_cast<Eigen::Index>(hi - lo);
    window.block(begin, begin, size, size) = full.block(begin, begin, size, size);
    return window;
}

// NOLINTEND(bugprone-easily-swappable-parameters)

double MaxAbsDiff(const CpuTensor2& a, const Eigen::MatrixXd& b) {
    return (qcx::testing::ToMatrix(a) - b).cwiseAbs().maxCoeff();
}

double MaxAbsDiff(const CpuTensor2& a, const CpuTensor2& b) {
    return MaxAbsDiff(a, qcx::testing::ToMatrix(b));
}

std::string Short(double value) {
    char text[32] = {};
    std::snprintf(text, sizeof(text), "%.3e", value);
    return text;
}

/// The mixed request set every many-versus-single check runs: every
/// symmetry, every J/K combination.
struct RequestSet {
    std::vector<CpuTensor2> densities;
    std::vector<JkRequest> requests;
};

// The function count and the request count, in fixture order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
RequestSet MakeRequests(std::size_t n, std::size_t k) {
    constexpr std::array<DensitySymmetry, 3> kKinds = {
        DensitySymmetry::kSymmetric, DensitySymmetry::kAntisymmetric, DensitySymmetry::kAsymmetric};
    RequestSet set;
    set.densities.reserve(k);

    for (std::size_t r = 0; r < k; ++r)
    {
        const DensitySymmetry kind = kKinds[r % kKinds.size()];
        set.densities.push_back(AsTensor(MakeDensity(n, kind, 1000U + static_cast<unsigned>(r))));
    }

    for (std::size_t r = 0; r < k; ++r)
    {
        const DensitySymmetry kind = kKinds[r % kKinds.size()];
        // J only, K only, both - rotating with a different period than the
        // symmetry so every pairing occurs in the k = 7 set.
        const std::size_t parts = r % 4;
        set.requests.push_back(JkRequest{&set.densities[r], kind, parts != 1, parts != 2});
    }

    return set;
    // NOLINTEND(bugprone-easily-swappable-parameters)
}

void ExpectEqualToSingles(const DirectJkFockBuilder& builder, std::size_t n, std::size_t k) {
    const RequestSet set = MakeRequests(n, k);
    auto many = builder.BuildJkMany(set.requests);
    ASSERT_TRUE(many.has_value()) << many.error().message;
    double worst = 0.0;

    for (std::size_t r = 0; r < k; ++r)
    {
        auto single = builder.BuildJkMany(std::span<const JkRequest>(&set.requests[r], 1));
        ASSERT_TRUE(single.has_value()) << single.error().message;
        const auto& got = many->matrices[r];
        const auto& want = single->matrices[0];
        ASSERT_EQ(got.coulomb.has_value(), want.coulomb.has_value());
        ASSERT_EQ(got.exchange.has_value(), want.exchange.has_value());

        if (got.coulomb.has_value())
        {
            worst = std::max(worst, MaxAbsDiff(*got.coulomb, *want.coulomb));
        }

        if (got.exchange.has_value())
        {
            worst = std::max(worst, MaxAbsDiff(*got.exchange, *want.exchange));
        }
    }

    std::printf("[jk-many] k = %zu: max |many - singles| = %s (union %zu quartets, %zu parts)\n",
                k,
                Short(worst).c_str(),
                many->stats.unionQuartets,
                many->stats.parts);
    EXPECT_LE(worst, kManyVersusSingleTolerance);
    EXPECT_EQ(worst, 0.0) << "the construction is bit-identical; a nonzero difference means "
                             "a part saw another part's quartets or order";
}

TEST(JkManyTest, AManyDensityBuildEqualsItsSingleBuilds) {
    const Fixture fixture = MakeFixture();
    auto builder = MakeBuilder(fixture, false, false, false);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;

    for (const std::size_t k : {std::size_t{1}, std::size_t{3}, std::size_t{7}})
    {
        ExpectEqualToSingles(*builder, fixture.n, k);
    }
}

TEST(JkManyTest, AtOneDensityTheSplitBuildsAreBitIdenticalToBuildFock) {
    const Fixture fixture = MakeFixture();
    const CpuTensor2 density = AsTensor(MakeDensity(fixture.n, DensitySymmetry::kSymmetric, 7U));

    for (const bool forceScalar : {false, true})
    {
        auto coulombBuilder = MakeBuilder(fixture, true, false, forceScalar);
        auto exchangeBuilder = MakeBuilder(fixture, false, true, forceScalar);
        auto fullBuilder = MakeBuilder(fixture, false, false, forceScalar);
        ASSERT_TRUE(coulombBuilder.has_value() && exchangeBuilder.has_value() &&
                    fullBuilder.has_value());

        auto twoJ = coulombBuilder->BuildFock(density);
        auto minusK = exchangeBuilder->BuildFock(density);
        auto full = fullBuilder->BuildFock(density);
        ASSERT_TRUE(twoJ.has_value() && minusK.has_value() && full.has_value());

        const JkRequest jOnly{&density, DensitySymmetry::kSymmetric, true, false};
        const JkRequest kOnly{&density, DensitySymmetry::kSymmetric, false, true};
        const JkRequest both{&density, DensitySymmetry::kSymmetric, true, true};
        auto j = fullBuilder->BuildJkMany(std::span<const JkRequest>(&jOnly, 1));
        auto k = fullBuilder->BuildJkMany(std::span<const JkRequest>(&kOnly, 1));
        auto jk = fullBuilder->BuildJkMany(std::span<const JkRequest>(&both, 1));
        ASSERT_TRUE(j.has_value() && k.has_value() && jk.has_value());

        const Eigen::MatrixXd jMatrix = qcx::testing::ToMatrix(*j->matrices[0].coulomb);
        const Eigen::MatrixXd kMatrix = qcx::testing::ToMatrix(*k->matrices[0].exchange);
        const double coulombGap = MaxAbsDiff(*twoJ, 2.0 * jMatrix);
        const double exchangeGap = MaxAbsDiff(*minusK, -kMatrix);
        // The combined request is the same two parts in the same call: equal
        // to the split calls bit for bit.
        const double combinedGap = std::max(MaxAbsDiff(*jk->matrices[0].coulomb, jMatrix),
                                            MaxAbsDiff(*jk->matrices[0].exchange, kMatrix));
        // Against the full BuildFock the sum is formed in another order
        // (BuildFock interleaves the J and K adds into one matrix): rounding.
        const double fullGap = MaxAbsDiff(*full, 2.0 * jMatrix - kMatrix);

        std::printf("[jk-many] %s: |BuildFock(J only) - 2J| = %s, |BuildFock(K only) + K| = %s, "
                    "|combined - split| = %s, |BuildFock - (2J - K)| = %s\n",
                    forceScalar ? "scalar" : "avx2",
                    Short(coulombGap).c_str(),
                    Short(exchangeGap).c_str(),
                    Short(combinedGap).c_str(),
                    Short(fullGap).c_str());
        EXPECT_EQ(coulombGap, 0.0);
        EXPECT_EQ(exchangeGap, 0.0);
        EXPECT_EQ(combinedGap, 0.0);
        EXPECT_LE(fullGap, kManyVersusSingleTolerance);
    }
}

TEST(JkManyTest, TheCountersShowOnePass) {
    const Fixture fixture = MakeFixture();
    auto builder = MakeBuilder(fixture, false, false, false);
    ASSERT_TRUE(builder.has_value());

    // Three copies of one density: the union is one density's list, so the
    // evaluated quartets stay put while the contractions triple.
    const CpuTensor2 density = AsTensor(MakeDensity(fixture.n, DensitySymmetry::kSymmetric, 11U));
    const std::array<JkRequest, 3> copies = {
        JkRequest{&density, DensitySymmetry::kSymmetric, true, true},
        JkRequest{&density, DensitySymmetry::kSymmetric, true, true},
        JkRequest{&density, DensitySymmetry::kSymmetric, true, true}};
    auto one = builder->BuildJkMany(std::span<const JkRequest>(copies.data(), 1));
    auto three = builder->BuildJkMany(copies);
    ASSERT_TRUE(one.has_value() && three.has_value());
    EXPECT_EQ(three->stats.quartetPasses, 1U);
    EXPECT_EQ(three->stats.quartetsEvaluated, one->stats.quartetsEvaluated);
    EXPECT_EQ(three->stats.batches, one->stats.batches);
    EXPECT_EQ(three->stats.blockVisits, 3 * one->stats.blockVisits);

    // The mixed set: every union quartet evaluated once, every part's
    // quartet contracted once.
    const RequestSet set = MakeRequests(fixture.n, 7);
    auto many = builder->BuildJkMany(set.requests);
    ASSERT_TRUE(many.has_value());
    const auto& stats = many->stats;
    std::size_t partSum = 0;
    std::size_t partMax = 0;

    for (const std::size_t count : stats.partQuartets)
    {
        partSum += count;
        partMax = std::max(partMax, count);
    }

    std::printf("[jk-many] k = 7: %zu parts, candidates %zu, part sum %zu, union %zu, evaluated "
                "%zu, batches %zu, block visits %zu\n",
                stats.parts,
                stats.candidateQuartets,
                partSum,
                stats.unionQuartets,
                stats.quartetsEvaluated,
                stats.batches,
                stats.blockVisits);
    EXPECT_EQ(stats.quartetPasses, 1U);
    EXPECT_EQ(stats.parts, stats.partQuartets.size());
    EXPECT_EQ(stats.coulombParts + stats.exchangeParts, stats.parts);
    EXPECT_EQ(stats.quartetsEvaluated, stats.unionQuartets);
    EXPECT_EQ(stats.blockVisits, partSum);
    EXPECT_GE(stats.unionQuartets, partMax);
    EXPECT_LE(stats.unionQuartets, partSum);
    EXPECT_LE(stats.unionQuartets, stats.candidateQuartets);
    EXPECT_FALSE(stats.certifiedLaneDemoted);
}

TEST(JkManyTest, CoulombAndExchangePartsCountTheDensityParts) {
    const Fixture fixture = MakeFixture();
    auto builder = MakeBuilder(fixture, false, false, false);
    ASSERT_TRUE(builder.has_value());
    const CpuTensor2 density = AsTensor(MakeDensity(fixture.n, DensitySymmetry::kSymmetric, 17U));
    const JkRequest exchangeOnly{&density, DensitySymmetry::kSymmetric, false, true};
    auto exchangeResult = builder->BuildJkMany(std::span<const JkRequest>(&exchangeOnly, 1));
    ASSERT_TRUE(exchangeResult.has_value()) << exchangeResult.error().message;
    EXPECT_EQ(exchangeResult->stats.densities, 1U);
    EXPECT_EQ(exchangeResult->stats.parts, 1U);
    EXPECT_EQ(exchangeResult->stats.coulombParts, 0U);
    EXPECT_EQ(exchangeResult->stats.exchangeParts, 1U);
    EXPECT_FALSE(exchangeResult->matrices[0].coulomb.has_value());
    EXPECT_TRUE(exchangeResult->matrices[0].exchange.has_value());

    const JkRequest coulombOnly{&density, DensitySymmetry::kSymmetric, true, false};
    auto coulombResult = builder->BuildJkMany(std::span<const JkRequest>(&coulombOnly, 1));
    ASSERT_TRUE(coulombResult.has_value()) << coulombResult.error().message;
    EXPECT_EQ(coulombResult->stats.parts, 1U);
    EXPECT_EQ(coulombResult->stats.coulombParts, 1U);
    EXPECT_EQ(coulombResult->stats.exchangeParts, 0U);
    EXPECT_TRUE(coulombResult->matrices[0].coulomb.has_value());
    EXPECT_FALSE(coulombResult->matrices[0].exchange.has_value());

    const JkRequest both{&density, DensitySymmetry::kSymmetric, true, true};
    const std::array<JkRequest, 3> mixed = {coulombOnly, exchangeOnly, both};
    auto mixedResult = builder->BuildJkMany(mixed);
    ASSERT_TRUE(mixedResult.has_value()) << mixedResult.error().message;
    EXPECT_EQ(mixedResult->stats.densities, 3U);
    EXPECT_EQ(mixedResult->stats.parts, 4U);
    EXPECT_EQ(mixedResult->stats.coulombParts, 2U);
    EXPECT_EQ(mixedResult->stats.exchangeParts, 2U);
    EXPECT_EQ(mixedResult->stats.coulombParts + mixedResult->stats.exchangeParts,
              mixedResult->stats.parts);

    // An antisymmetric density's J is exact zero, so its J request builds no
    // part; its K request does.
    const CpuTensor2 antisymmetric =
        AsTensor(MakeDensity(fixture.n, DensitySymmetry::kAntisymmetric, 18U));
    const JkRequest antisymmetricBoth{&antisymmetric, DensitySymmetry::kAntisymmetric, true, true};
    auto antisymmetricResult =
        builder->BuildJkMany(std::span<const JkRequest>(&antisymmetricBoth, 1));
    ASSERT_TRUE(antisymmetricResult.has_value()) << antisymmetricResult.error().message;
    EXPECT_EQ(antisymmetricResult->stats.parts, 1U);
    EXPECT_EQ(antisymmetricResult->stats.coulombParts, 0U);
    EXPECT_EQ(antisymmetricResult->stats.exchangeParts, 1U);
    EXPECT_TRUE(antisymmetricResult->matrices[0].coulomb.has_value());
    EXPECT_TRUE(antisymmetricResult->matrices[0].exchange.has_value());
}

TEST(JkManyTest, EverySymmetryMatchesTheDenseReference) {
    const Fixture fixture = MakeFixture();
    auto builder = MakeBuilder(fixture, false, false, false);
    ASSERT_TRUE(builder.has_value());
    auto eri = qcx::integrals::BuildEriTensorGeneral(fixture.molecule, fixture.basis);
    ASSERT_TRUE(eri.has_value()) << eri.error().message;
    const Eigen::Index n = static_cast<Eigen::Index>(fixture.n);

    for (const DensitySymmetry kind : {DensitySymmetry::kSymmetric,
                                       DensitySymmetry::kAntisymmetric,
                                       DensitySymmetry::kAsymmetric})
    {
        const Eigen::MatrixXd p = MakeDensity(fixture.n, kind, 23U);
        const CpuTensor2 density = AsTensor(p);
        const JkRequest request{&density, kind, true, true};
        auto built = builder->BuildJkMany(std::span<const JkRequest>(&request, 1));
        ASSERT_TRUE(built.has_value()) << built.error().message;
        Eigen::MatrixXd jReference = Eigen::MatrixXd::Zero(n, n);
        Eigen::MatrixXd kReference = Eigen::MatrixXd::Zero(n, n);

        for (Eigen::Index m = 0; m < n; ++m)
        {
            for (Eigen::Index v = 0; v < n; ++v)
            {
                for (Eigen::Index l = 0; l < n; ++l)
                {
                    for (Eigen::Index s = 0; s < n; ++s)
                    {
                        const auto mu = static_cast<std::size_t>(m);
                        const auto nu = static_cast<std::size_t>(v);
                        const auto la = static_cast<std::size_t>(l);
                        const auto si = static_cast<std::size_t>(s);
                        jReference(m, v) += (*eri)(mu, nu, la, si) * p(l, s);
                        kReference(m, v) += (*eri)(mu, la, nu, si) * p(l, s);
                    }
                }
            }
        }

        const double jGap = MaxAbsDiff(*built->matrices[0].coulomb, jReference);
        const double kGap = MaxAbsDiff(*built->matrices[0].exchange, kReference);
        std::printf("[jk-many] symmetry %d: |J - J_dense| = %s, |K - K_dense| = %s, "
                    "max|K| = %s\n",
                    static_cast<int>(kind),
                    Short(jGap).c_str(),
                    Short(kGap).c_str(),
                    Short(kReference.cwiseAbs().maxCoeff()).c_str());
        EXPECT_LE(jGap, kDenseReferenceTolerance);
        EXPECT_LE(kGap, kDenseReferenceTolerance);

        if (kind == DensitySymmetry::kAntisymmetric)
        {
            // J of an antisymmetric density is the exact zero, and K is
            // antisymmetric with it.
            EXPECT_EQ(qcx::testing::ToMatrix(*built->matrices[0].coulomb).cwiseAbs().maxCoeff(),
                      0.0);
            const Eigen::MatrixXd k = qcx::testing::ToMatrix(*built->matrices[0].exchange);
            EXPECT_LE((k + k.transpose()).cwiseAbs().maxCoeff(), 1e-14);
        }
    }
}

TEST(JkManyTest, TheRefusalsAreByName) {
    const Fixture fixture = MakeFixture();
    auto builder = MakeBuilder(fixture, false, false, false);
    ASSERT_TRUE(builder.has_value());

    // A density that breaks its asserted symmetry.
    const CpuTensor2 asymmetric =
        AsTensor(MakeDensity(fixture.n, DensitySymmetry::kAsymmetric, 31U));
    const JkRequest lying{&asymmetric, DensitySymmetry::kSymmetric, true, true};
    auto refused = builder->BuildJkMany(std::span<const JkRequest>(&lying, 1));
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().code, qcx::ErrorCode::kInvalidArgument);
    EXPECT_NE(refused.error().message.find("[integrals.jk-density-symmetry]"), std::string::npos);

    // A kernel this entry does not serve: refused, never evaluated as 1/r.
    auto attenuated = qcx::integrals::TwoElectronKernel::Create(
        {qcx::integrals::KernelTerm{qcx::integrals::KernelKind::kErf, 1.0, 0.33}});
    ASSERT_TRUE(attenuated.has_value());
    const JkRequest kOnly{&asymmetric, DensitySymmetry::kAsymmetric, false, true};
    auto unserved = builder->BuildJkMany(std::span<const JkRequest>(&kOnly, 1), &*attenuated);
    ASSERT_FALSE(unserved.has_value());
    EXPECT_EQ(unserved.error().code, qcx::ErrorCode::kUnimplemented);
    EXPECT_EQ(unserved.error().id, qcx::integrals::refusal::kKernelKindUnserved.id);

    // The pure Coulomb kernel is served, and is the null kernel's build.
    const qcx::integrals::TwoElectronKernel coulomb = qcx::integrals::TwoElectronKernel::Coulomb();
    auto served = builder->BuildJkMany(std::span<const JkRequest>(&kOnly, 1), &coulomb);
    auto plain = builder->BuildJkMany(std::span<const JkRequest>(&kOnly, 1));
    ASSERT_TRUE(served.has_value() && plain.has_value());
    EXPECT_EQ(MaxAbsDiff(*served->matrices[0].exchange, *plain->matrices[0].exchange), 0.0);

    // Empty, null, and over-long request lists.
    EXPECT_FALSE(builder->BuildJkMany(std::span<const JkRequest>()).has_value());
    const JkRequest null{nullptr, DensitySymmetry::kSymmetric, true, true};
    EXPECT_FALSE(builder->BuildJkMany(std::span<const JkRequest>(&null, 1)).has_value());
    const std::vector<JkRequest> tooMany(33, kOnly);
    EXPECT_FALSE(builder->BuildJkMany(tooMany).has_value());
}

TEST(JkManyTest, TheKernelTypeValidatesItsTerms) {
    using qcx::integrals::KernelKind;
    using qcx::integrals::KernelTerm;
    using qcx::integrals::TwoElectronKernel;
    EXPECT_TRUE(TwoElectronKernel::Coulomb().IsPureCoulomb());
    EXPECT_FALSE(TwoElectronKernel::Create({}).has_value());
    EXPECT_FALSE(TwoElectronKernel::Create({KernelTerm{KernelKind::kErf, 1.0, 0.0}}).has_value());
    EXPECT_FALSE(
        TwoElectronKernel::Create({KernelTerm{KernelKind::kCoulomb, NAN, 0.0}}).has_value());
    auto rangeSeparated = TwoElectronKernel::Create(
        {KernelTerm{KernelKind::kCoulomb, 0.19, 0.0}, KernelTerm{KernelKind::kErf, 0.46, 0.33}});
    ASSERT_TRUE(rangeSeparated.has_value());
    EXPECT_FALSE(rangeSeparated->IsPureCoulomb());
    EXPECT_TRUE(rangeSeparated->IsPositiveDefinite());
    EXPECT_NE(rangeSeparated->Fingerprint(), TwoElectronKernel::Coulomb().Fingerprint());
    auto r2 = TwoElectronKernel::Create({KernelTerm{KernelKind::kGaussianR2, 1.0, 1.0}});
    ASSERT_TRUE(r2.has_value());
    EXPECT_FALSE(r2->IsPositiveDefinite());
}

TEST(JkManyTest, OnAnExtendedMoleculeThePartsScreenApartAndStillMatchTheirSingles) {
    auto molecule = qcx::testing::MakeAlkaneSto3g(12);
    auto basis = qcx::testing::MakeAlkaneSto3gBasis();
    ASSERT_TRUE(molecule.has_value() && basis.has_value());
    auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    ASSERT_TRUE(overlap.has_value());
    const Fixture fixture{std::move(*molecule), std::move(*basis), overlap->Shape()[0]};
    auto builder = MakeBuilder(fixture, false, false, false);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;
    const std::size_t n = fixture.n;

    // Four densities on four overlapping windows, every symmetry.
    std::vector<CpuTensor2> densities;
    densities.push_back(AsTensor(MakeWindowDensity(n, DensitySymmetry::kSymmetric, 41U, 0, n / 3)));
    densities.push_back(
        AsTensor(MakeWindowDensity(n, DensitySymmetry::kAsymmetric, 42U, n / 4, n / 2)));
    densities.push_back(
        AsTensor(MakeWindowDensity(n, DensitySymmetry::kAntisymmetric, 43U, n / 2, n)));
    densities.push_back(
        AsTensor(MakeWindowDensity(n, DensitySymmetry::kSymmetric, 44U, 2 * n / 3, n)));
    const std::vector<JkRequest> requests = {
        JkRequest{&densities[0], DensitySymmetry::kSymmetric, true, true},
        JkRequest{&densities[1], DensitySymmetry::kAsymmetric, true, true},
        JkRequest{&densities[2], DensitySymmetry::kAntisymmetric, true, true},
        JkRequest{&densities[3], DensitySymmetry::kSymmetric, false, true}};
    auto many = builder->BuildJkMany(requests);
    ASSERT_TRUE(many.has_value()) << many.error().message;
    double worst = 0.0;
    std::size_t singleEvaluated = 0;

    for (std::size_t r = 0; r < requests.size(); ++r)
    {
        auto single = builder->BuildJkMany(std::span<const JkRequest>(&requests[r], 1));
        ASSERT_TRUE(single.has_value());
        singleEvaluated += single->stats.quartetsEvaluated;

        if (requests[r].coulomb)
        {
            worst = std::max(worst,
                             MaxAbsDiff(*many->matrices[r].coulomb, *single->matrices[0].coulomb));
        }

        worst =
            std::max(worst, MaxAbsDiff(*many->matrices[r].exchange, *single->matrices[0].exchange));
    }

    const auto& stats = many->stats;
    std::size_t partSum = 0;
    std::size_t partMax = 0;

    for (const std::size_t count : stats.partQuartets)
    {
        partSum += count;
        partMax = std::max(partMax, count);
    }

    std::printf("[jk-many] C12H26/STO-3G n = %zu, k = 4: candidates %zu, parts %zu, part max "
                "%zu, part sum %zu, union %zu, evaluated %zu (singles evaluate %zu), batches "
                "%zu, block visits %zu, max |many - singles| = %s\n",
                n,
                stats.candidateQuartets,
                stats.parts,
                partMax,
                partSum,
                stats.unionQuartets,
                stats.quartetsEvaluated,
                singleEvaluated,
                stats.batches,
                stats.blockVisits,
                Short(worst).c_str());
    EXPECT_EQ(worst, 0.0);
    EXPECT_LE(worst, kManyVersusSingleTolerance);
    // The parts screen apart (the union is larger than any part) and share
    // (it is smaller than their sum), and the call evaluates the union once.
    EXPECT_GT(stats.unionQuartets, partMax);
    EXPECT_LT(stats.unionQuartets, partSum);
    EXPECT_LT(stats.unionQuartets, stats.candidateQuartets);
    EXPECT_EQ(stats.quartetsEvaluated, stats.unionQuartets);
    EXPECT_LT(stats.quartetsEvaluated, singleEvaluated);
    EXPECT_EQ(stats.blockVisits, partSum);
}

/// The minimum wall time of \p repeats calls of \p call, in seconds.
template <typename Call> double MinSeconds(int repeats, Call&& call) {
    double best = 1e300;

    for (int repeat = 0; repeat < repeats; ++repeat)
    {
        const auto started = std::chrono::steady_clock::now();
        call();
        const std::chrono::duration<double> elapsed = std::chrono::steady_clock::now() - started;
        best = std::min(best, elapsed.count());
    }

    return best;
}

// The timing measurement behind the answer's k = 1 band. Opt-in
// (QCX_JK_MANY_TIMING=1): a clock is never a test assertion here - "one
// pass" is asserted by the counters above.
TEST(JkManyTest, TimingMeasurement) {
    if (std::getenv("QCX_JK_MANY_TIMING") == nullptr)
    {
        GTEST_SKIP() << "set QCX_JK_MANY_TIMING=1 to measure";
    }

    auto molecule = qcx::testing::MakeAlkaneSto3g(4);
    ASSERT_TRUE(molecule.has_value());
    const std::filesystem::path root(QcxBasisDataDir);
    auto basis = qcx::basisset::ParseNwchemDirectoryFiltered((root / "def2-svp").string(),
                                                             std::array<int, 2>{1, 6});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    ASSERT_TRUE(overlap.has_value());
    const Fixture fixture{std::move(*molecule), std::move(*basis), overlap->Shape()[0]};
    const std::size_t n = fixture.n;
    std::vector<CpuTensor2> densities;

    for (unsigned seed = 0; seed < 4; ++seed)
    {
        // An SCF-like scale: a decaying symmetric density.
        Eigen::MatrixXd p = MakeDensity(n, DensitySymmetry::kSymmetric, 300U + seed);

        for (Eigen::Index i = 0; i < p.rows(); ++i)
        {
            for (Eigen::Index j = 0; j < p.cols(); ++j)
            {
                p(i, j) *= std::exp(-0.05 * static_cast<double>(std::abs(i - j)));
            }
        }

        densities.push_back(AsTensor(p));
    }

    for (const std::size_t chunks : {std::size_t{1}, std::size_t{0}})
    {
        auto zero = AsTensor(
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
        FockBuildOptions options;
        options.accuracy = qcx::integrals::AccuracyPreset::kNormal;
        options.useCertifiedMixedPrecision = false;
        options.maxParallelChunks = chunks;
        auto builder = DirectJkFockBuilder::Create(fixture.molecule, fixture.basis, zero, options);
        ASSERT_TRUE(builder.has_value());
        constexpr int kRepeats = 3;
        const JkRequest one{&densities[0], DensitySymmetry::kSymmetric, true, true};
        std::vector<JkRequest> four;
        four.reserve(densities.size());

        for (const CpuTensor2& density : densities)
        {
            four.push_back(JkRequest{&density, DensitySymmetry::kSymmetric, true, true});
        }

        // Warm-up: first-touch and the engine tables.
        ASSERT_TRUE(builder->BuildFock(densities[0]).has_value());
        qcx::integrals::FockBuildStats fockStats;
        ASSERT_TRUE(builder->BuildFock(densities[0], nullptr, &fockStats).has_value());
        auto probe = builder->BuildJkMany(std::span<const JkRequest>(&one, 1));
        ASSERT_TRUE(probe.has_value());
        std::printf(
            "[jk-many timing] BuildFock stats: fp64 quartets %zu, eri %.3f s, contract %.3f "
            "s, total %.3f s; BuildJkMany union %zu\n",
            fockStats.fp64QuartetCount,
            std::chrono::duration<double>(fockStats.eriWallTime).count(),
            std::chrono::duration<double>(fockStats.contractWallTime).count(),
            std::chrono::duration<double>(fockStats.totalWallTime).count(),
            probe->stats.unionQuartets);
        const double fock = MinSeconds(
            kRepeats, [&] { ASSERT_TRUE(builder->BuildFock(densities[0]).has_value()); });
        const double many1 = MinSeconds(kRepeats, [&] {
            ASSERT_TRUE(builder->BuildJkMany(std::span<const JkRequest>(&one, 1)).has_value());
        });
        const double fock4 = MinSeconds(kRepeats, [&] {
            for (const CpuTensor2& density : densities)
            {
                ASSERT_TRUE(builder->BuildFock(density).has_value());
            }
        });
        const double many4 =
            MinSeconds(kRepeats, [&] { ASSERT_TRUE(builder->BuildJkMany(four).has_value()); });
        std::printf(
            "[jk-many timing] C4H10/def2-SVP n = %zu, %s: BuildFock %.4f s, BuildJkMany(k=1) "
            "%.4f s (ratio %.3f); 4 x BuildFock %.4f s, BuildJkMany(k=4) %.4f s (ratio "
            "%.3f)\n",
            n,
            chunks == 1 ? "serial (maxParallelChunks = 1)" : "threaded (team)",
            fock,
            many1,
            many1 / fock,
            fock4,
            many4,
            many4 / fock4);
    }
}

} // namespace
