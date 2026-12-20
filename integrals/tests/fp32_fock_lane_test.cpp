// The CPU Fock lane: the fp64 reference lane against the direct builder, the
// certified fp32 lane's bound against the exact Fock matrix, screening and
// validation.

#include "h2_sto3g.hpp"
#include "h2o_sto3g.hpp"
#include "hf_sto3g.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/fp32_fock_lane.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <limits>
#include <utility>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

qcx::Result<CpuTensor2> BuildCoreHamiltonian(const qcx::molecule::Molecule& molecule,
                                             const qcx::basisset::BasisSet& basisSet) {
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

    const std::size_t n = kinetic->Shape()[0];

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            (*kinetic)(i, j) += (*nuclear)(i, j);
        }
    }

    kinetic->MarkHostDirty();
    return std::move(*kinetic);
}

double MaximumDifference(const Eigen::MatrixXd& left, const Eigen::MatrixXd& right) {
    return (left - right).cwiseAbs().maxCoeff();
}

struct LaneFixture {
    qcx::molecule::Molecule molecule;
    qcx::basisset::BasisSet basis;

    LaneFixture(qcx::molecule::Molecule moleculeValue, qcx::basisset::BasisSet basisValue) :
        molecule(std::move(moleculeValue)), basis(std::move(basisValue)) {}
};

qcx::Result<LaneFixture> MakeWater() {
    auto molecule = qcx::testing::MakeH2oSto3g();
    auto basis = qcx::testing::MakeH2oSto3gBasis();

    if (!molecule.has_value())
    {
        return std::unexpected(molecule.error());
    }

    if (!basis.has_value())
    {
        return std::unexpected(basis.error());
    }

    return LaneFixture(std::move(*molecule), std::move(*basis));
}

qcx::Result<LaneFixture> MakeHydrogenFluoride() {
    auto molecule = qcx::testing::MakeHfSto3g();
    auto basis = qcx::testing::MakeHfSto3gBasis();

    if (!molecule.has_value())
    {
        return std::unexpected(molecule.error());
    }

    if (!basis.has_value())
    {
        return std::unexpected(basis.error());
    }

    return LaneFixture(std::move(*molecule), std::move(*basis));
}

TEST(Fp32FockLaneTest, Fp64LaneMatchesTheDirectBuilder) {
    auto fixture = MakeWater();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    auto core = BuildCoreHamiltonian(fixture->molecule, fixture->basis);
    ASSERT_TRUE(core.has_value()) << core.error().message;

    const std::size_t n = core->Shape()[0];
    const Eigen::MatrixXd density =
        0.5 * Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    auto densityTensor = qcx::testing::ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;

    qcx::integrals::FockBuildOptions buildOptions;
    buildOptions.accuracy = qcx::integrals::AccuracyPreset::kTight;
    auto builder = qcx::integrals::DirectJkFockBuilder::Create(
        fixture->molecule, fixture->basis, *core, buildOptions);
    ASSERT_TRUE(builder.has_value()) << builder.error().message;
    auto direct = builder->BuildFock(*densityTensor);
    ASSERT_TRUE(direct.has_value()) << direct.error().message;

    qcx::integrals::FockLaneOptions laneOptions;
    laneOptions.screen = false;
    auto lane = qcx::integrals::BuildFockLane(fixture->molecule,
                                              fixture->basis,
                                              *core,
                                              *densityTensor,
                                              qcx::integrals::FockLanePrecision::kFp64,
                                              laneOptions);
    ASSERT_TRUE(lane.has_value()) << lane.error().message;
    const Eigen::MatrixXd laneMatrix = qcx::testing::ToMatrix(lane->fock);
    const Eigen::MatrixXd directMatrix = qcx::testing::ToMatrix(*direct);
    EXPECT_EQ(lane->quartetsKept, lane->quartetsTotal);
    EXPECT_EQ(lane->quartetsDropped, 0U);
    EXPECT_GT(lane->roundingBound, 0.0);
    EXPECT_NEAR(lane->certifiedBound, lane->roundingBound, 1e-18);
    EXPECT_LE(MaximumDifference(laneMatrix, directMatrix), 1e-9);
}

TEST(Fp32FockLaneTest, Fp32LaneIsWithinItsCertifiedBound) {
    for (int which = 0; which < 2; ++which)
    {
        auto fixture = which == 0 ? MakeWater() : MakeHydrogenFluoride();
        ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
        auto core = BuildCoreHamiltonian(fixture->molecule, fixture->basis);
        ASSERT_TRUE(core.has_value()) << core.error().message;
        const std::size_t n = core->Shape()[0];
        Eigen::MatrixXd density = 0.5 * Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(n),
                                                                  static_cast<Eigen::Index>(n));

        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                density(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) +=
                    0.01 * std::sin(static_cast<double>(i * n + j + 1));
            }
        }

        const Eigen::MatrixXd symmetrised = 0.5 * (density + density.transpose());
        density = symmetrised;
        auto densityTensor = qcx::testing::ToTensor(density);
        ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;
        qcx::integrals::FockLaneOptions options;
        options.screen = false;

        auto fp64 = qcx::integrals::BuildFockLane(fixture->molecule,
                                                  fixture->basis,
                                                  *core,
                                                  *densityTensor,
                                                  qcx::integrals::FockLanePrecision::kFp64,
                                                  options);
        ASSERT_TRUE(fp64.has_value()) << fp64.error().message;
        auto fp32 = qcx::integrals::BuildFockLane(fixture->molecule,
                                                  fixture->basis,
                                                  *core,
                                                  *densityTensor,
                                                  qcx::integrals::FockLanePrecision::kFp32,
                                                  options);
        ASSERT_TRUE(fp32.has_value()) << fp32.error().message;
        const Eigen::MatrixXd fp64Matrix = qcx::testing::ToMatrix(fp64->fock);
        const Eigen::MatrixXd fp32Matrix = qcx::testing::ToMatrix(fp32->fock);
        EXPECT_EQ(fp32->quartetsDropped, 0U);
        EXPECT_TRUE(std::isfinite(fp32->certifiedBound));
        EXPECT_GT(fp32->valueErrorBound, 0.0);
        EXPECT_GT(fp32->roundingBound, 0.0);
        EXPECT_NEAR(fp32->certifiedBound, fp32->valueErrorBound + fp32->roundingBound, 1e-18);
        EXPECT_LE(MaximumDifference(fp32Matrix, fp64Matrix),
                  fp32->certifiedBound + fp64->certifiedBound + 1e-12)
            << "fixture " << which;
        // The fp32 lane's arithmetic is visible: the two matrices are not
        // bit-identical though they agree closely inside the loose certified
        // bound.
        const double difference = MaximumDifference(fp32Matrix, fp64Matrix);
        EXPECT_GT(difference, 0.0);
        EXPECT_LT(difference, 1e-4) << "diff=" << difference << " bound=" << fp32->certifiedBound
                                    << " rounding=" << fp32->roundingBound;
    }
}

TEST(Fp32FockLaneTest, ScreenedLaneBoundCoversTheScreenedDifference) {
    auto fixture = MakeWater();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    auto core = BuildCoreHamiltonian(fixture->molecule, fixture->basis);
    ASSERT_TRUE(core.has_value()) << core.error().message;
    const std::size_t n = core->Shape()[0];
    const Eigen::MatrixXd density =
        0.5 * Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    auto densityTensor = qcx::testing::ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value()) << densityTensor.error().message;

    qcx::integrals::FockLaneOptions exactOptions;
    exactOptions.screen = false;
    auto exact = qcx::integrals::BuildFockLane(fixture->molecule,
                                               fixture->basis,
                                               *core,
                                               *densityTensor,
                                               qcx::integrals::FockLanePrecision::kFp64,
                                               exactOptions);
    ASSERT_TRUE(exact.has_value()) << exact.error().message;

    qcx::integrals::FockLaneOptions screenedOptions;
    screenedOptions.accuracy = qcx::integrals::AccuracyPreset::kLoose;
    auto screened = qcx::integrals::BuildFockLane(fixture->molecule,
                                                  fixture->basis,
                                                  *core,
                                                  *densityTensor,
                                                  qcx::integrals::FockLanePrecision::kFp64,
                                                  screenedOptions);
    ASSERT_TRUE(screened.has_value()) << screened.error().message;
    EXPECT_EQ(screened->quartetsKept + screened->quartetsDropped, screened->quartetsTotal);
    EXPECT_GT(screened->quartetsDropped, 0U);
    EXPECT_LE(MaximumDifference(qcx::testing::ToMatrix(screened->fock),
                                qcx::testing::ToMatrix(exact->fock)),
              screened->certifiedBound + exact->certifiedBound + 1e-12);

    // A zero density screens every quartet out and leaves the core
    // Hamiltonian alone with a zero bound.
    auto zeroDensity = qcx::testing::ToTensor(
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
    ASSERT_TRUE(zeroDensity.has_value()) << zeroDensity.error().message;
    auto zero = qcx::integrals::BuildFockLane(fixture->molecule,
                                              fixture->basis,
                                              *core,
                                              *zeroDensity,
                                              qcx::integrals::FockLanePrecision::kFp32,
                                              screenedOptions);
    ASSERT_TRUE(zero.has_value()) << zero.error().message;
    EXPECT_EQ(zero->quartetsKept, 0U);
    EXPECT_EQ(zero->quartetsDropped, zero->quartetsTotal);
    EXPECT_DOUBLE_EQ(zero->valueErrorBound, 0.0);
    EXPECT_LE(zero->certifiedBound, 1e-12);
    EXPECT_LE(MaximumDifference(qcx::testing::ToMatrix(zero->fock), qcx::testing::ToMatrix(*core)),
              0.0);
}

TEST(Fp32FockLaneTest, InvalidInputsAreRefused) {
    auto fixture = MakeWater();
    ASSERT_TRUE(fixture.has_value()) << fixture.error().message;
    auto core = BuildCoreHamiltonian(fixture->molecule, fixture->basis);
    ASSERT_TRUE(core.has_value()) << core.error().message;
    const std::size_t n = core->Shape()[0];
    Eigen::MatrixXd density =
        Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    auto densityTensor = qcx::testing::ToTensor(density);
    ASSERT_TRUE(densityTensor.has_value());
    qcx::integrals::FockLaneOptions options;

    auto wrongShape = qcx::testing::ToTensor(Eigen::MatrixXd::Identity(2, 2));
    ASSERT_TRUE(wrongShape.has_value());
    auto result = qcx::integrals::BuildFockLane(fixture->molecule,
                                                fixture->basis,
                                                *core,
                                                *wrongShape,
                                                qcx::integrals::FockLanePrecision::kFp64,
                                                options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    Eigen::MatrixXd asymmetric = density;
    asymmetric(0, 1) += 1e-3;
    auto asymmetricTensor = qcx::testing::ToTensor(asymmetric);
    ASSERT_TRUE(asymmetricTensor.has_value());
    result = qcx::integrals::BuildFockLane(fixture->molecule,
                                           fixture->basis,
                                           *core,
                                           *asymmetricTensor,
                                           qcx::integrals::FockLanePrecision::kFp64,
                                           options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    Eigen::MatrixXd nonFinite = density;
    nonFinite(0, 0) = std::numeric_limits<double>::quiet_NaN();
    auto nonFiniteTensor = qcx::testing::ToTensor(nonFinite);
    ASSERT_TRUE(nonFiniteTensor.has_value());
    result = qcx::integrals::BuildFockLane(fixture->molecule,
                                           fixture->basis,
                                           *core,
                                           *nonFiniteTensor,
                                           qcx::integrals::FockLanePrecision::kFp64,
                                           options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    options.maxBatchBytes = 0;
    result = qcx::integrals::BuildFockLane(fixture->molecule,
                                           fixture->basis,
                                           *core,
                                           *densityTensor,
                                           qcx::integrals::FockLanePrecision::kFp64,
                                           options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);

    options.maxBatchBytes = 512 * 1024 * 1024;
    result = qcx::integrals::BuildFockLane(fixture->molecule,
                                           fixture->basis,
                                           *core,
                                           *densityTensor,
                                           static_cast<qcx::integrals::FockLanePrecision>(7),
                                           options);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().code, qcx::ErrorCode::kInvalidArgument);
}

} // namespace
