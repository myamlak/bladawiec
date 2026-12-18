// The device many-density J/K build (BuildJkMany(GpuJkFockBuilder&, ...)):
// one screened quartet pass serves every request and returns device
// tensors. The parity gate compares every result matrix and the call's
// counters against the host DirectJkFockBuilder::BuildJkMany; the contract
// gates pin the engagement of J/K slots, the antisymmetric zero J, the
// counter invariant against the process-wide TransferCounter, and the
// refusals by code and named marker. Results accumulate with fp64 atomicAdd,
// so the device-vs-host bar is an absolute tolerance, never bitwise.

#include "h2o_sto3g.hpp"
#include "qcx/backend/tags.hpp"
#include "qcx/integrals/eri_cuda.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/gpu_fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/memory/cuda_allocator_traits.hpp"
#include "qcx/memory/transfer_counter.hpp"
#include "tensor_conversions.hpp"

#include <Eigen/Core>
#include <cmath>
#include <cstddef>
#include <gtest/gtest.h>
#include <random>
#include <string>
#include <vector>

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using DeviceTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CudaTag>;
using qcx::integrals::DensitySymmetry;
using qcx::integrals::DirectJkFockBuilder;
using qcx::integrals::FockBuildOptions;
using qcx::integrals::GpuJkFockBuilder;
using qcx::integrals::JkRequest;
using qcx::integrals::JkRequestDevice;
using qcx::memory::TransferCounter;

/// The absolute parity bar against the host build: atomicAdd reduction order
/// differs at about 1e-15 relative; the matrices here are O(1).
constexpr double kParityTolerance = 1e-10;

struct Fixture {
    qcx::molecule::Molecule molecule;
    qcx::basisset::BasisSet basis;
    std::size_t n = 0;
};

Fixture MakeFixture() {
    auto molecule = qcx::testing::MakeH2oSto3g();
    auto basis = qcx::testing::MakeH2oSto3gBasis();
    EXPECT_TRUE(molecule.has_value() && basis.has_value());
    auto overlap = qcx::integrals::BuildOverlapMatrix(*molecule, *basis);
    EXPECT_TRUE(overlap.has_value());
    const std::size_t n = overlap->Shape()[0];
    return Fixture{std::move(*molecule), std::move(*basis), n};
}

FockBuildOptions MakeOptions() {
    FockBuildOptions options;
    options.accuracy = qcx::integrals::AccuracyPreset::kTight;
    options.maxParallelChunks = 1;
    options.useCertifiedMixedPrecision = false;
    // The device contraction does not run the per-element re-filter; the
    // shared screen runs the legacy single-level gate on both sides.
    options.usePerElementScreening = false;
    return options;
}

qcx::Result<DirectJkFockBuilder> MakeHostBuilder(const Fixture& fixture,
                                                 const FockBuildOptions& options) {
    auto zero = qcx::testing::ToTensor(Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(fixture.n),
                                                             static_cast<Eigen::Index>(fixture.n)));

    if (!zero.has_value())
    {
        return std::unexpected(zero.error());
    }

    return DirectJkFockBuilder::Create(fixture.molecule, fixture.basis, *zero, options);
}

qcx::Result<GpuJkFockBuilder> MakeDeviceBuilder(const Fixture& fixture,
                                                const FockBuildOptions& options) {
    auto zero = qcx::testing::ToTensor(Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(fixture.n),
                                                             static_cast<Eigen::Index>(fixture.n)));

    if (!zero.has_value())
    {
        return std::unexpected(zero.error());
    }

    return GpuJkFockBuilder::Create(fixture.molecule, fixture.basis, *zero, options);
}

void RequireCudaDevice(const qcx::Result<GpuJkFockBuilder>& builder) {
    if (!builder.has_value() && builder.error().code == qcx::ErrorCode::kDeviceError)
    {
        GTEST_SKIP() << "no CUDA device: " << builder.error().message;
    }
}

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

qcx::Result<CpuTensor2> ToHostTensor(const Eigen::MatrixXd& matrix) {
    return qcx::testing::ToTensor(matrix);
}

qcx::Result<DeviceTensor2> ToDeviceTensor(const Eigen::MatrixXd& matrix) {
    const std::size_t n = static_cast<std::size_t>(matrix.rows());
    const std::size_t m = static_cast<std::size_t>(matrix.cols());
    auto tensor = DeviceTensor2::Create({n, m});

    if (!tensor.has_value())
    {
        return std::unexpected(tensor.error());
    }

    std::vector<double>& host = tensor->HostView();

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < m; ++j)
        {
            host[i * m + j] = matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
        }
    }

    tensor->MarkHostDirty();
    auto uploaded = tensor->ToDevice();

    if (!uploaded.has_value())
    {
        return std::unexpected(uploaded.error());
    }

    return std::move(*tensor);
}

qcx::Result<Eigen::MatrixXd> DeviceToEigen(const DeviceTensor2& tensor) {
    auto synced = tensor.ToHost();

    if (!synced.has_value())
    {
        return std::unexpected(synced.error());
    }

    const std::size_t n = tensor.Shape()[0];
    const std::size_t m = tensor.Shape()[1];
    const std::vector<double>& host = tensor.HostView();
    Eigen::MatrixXd matrix(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(m));

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < m; ++j)
        {
            matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = host[i * m + j];
        }
    }

    return matrix;
}

void ExpectSameStats(const qcx::integrals::JkManyStats& device,
                     const qcx::integrals::JkManyStats& host) {
    EXPECT_EQ(device.densities, host.densities);
    EXPECT_EQ(device.parts, host.parts);
    EXPECT_EQ(device.candidateQuartets, host.candidateQuartets);
    EXPECT_EQ(device.partQuartets, host.partQuartets);
    EXPECT_EQ(device.unionQuartets, host.unionQuartets);
    EXPECT_EQ(device.quartetPasses, host.quartetPasses);
    EXPECT_EQ(device.quartetsEvaluated, host.quartetsEvaluated);
    EXPECT_EQ(device.blockVisits, host.blockVisits);
    EXPECT_EQ(device.certifiedLaneDemoted, host.certifiedLaneDemoted);
}

TEST(JkManyDeviceTest, EverySymmetryAndModeMatchesHost) {
    const Fixture fixture = MakeFixture();
    const FockBuildOptions options = MakeOptions();
    auto hostBuilder = MakeHostBuilder(fixture, options);
    ASSERT_TRUE(hostBuilder.has_value()) << hostBuilder.error().message;
    auto deviceBuilder = MakeDeviceBuilder(fixture, options);
    RequireCudaDevice(deviceBuilder);
    ASSERT_TRUE(deviceBuilder.has_value()) << deviceBuilder.error().message;

    // Eight requests covering every symmetry and every J/K combination.
    constexpr std::size_t kRequests = 8;
    const auto kindOf = [](std::size_t r) {
        return r % 3 == 0   ? DensitySymmetry::kSymmetric
               : r % 3 == 1 ? DensitySymmetry::kAntisymmetric
                            : DensitySymmetry::kAsymmetric;
    };
    std::vector<CpuTensor2> hostTensors;
    std::vector<DeviceTensor2> deviceTensors;
    hostTensors.reserve(kRequests);
    deviceTensors.reserve(kRequests);

    for (std::size_t r = 0; r < kRequests; ++r)
    {
        const Eigen::MatrixXd matrix =
            MakeDensity(fixture.n, kindOf(r), 100U + static_cast<unsigned>(r));
        auto hostTensor = ToHostTensor(matrix);
        ASSERT_TRUE(hostTensor.has_value());
        auto deviceTensor = ToDeviceTensor(matrix);
        ASSERT_TRUE(deviceTensor.has_value()) << deviceTensor.error().message;
        hostTensors.push_back(std::move(*hostTensor));
        deviceTensors.push_back(std::move(*deviceTensor));
    }

    std::vector<JkRequest> hostRequests;
    std::vector<JkRequestDevice> deviceRequests;

    for (std::size_t r = 0; r < kRequests; ++r)
    {
        const DensitySymmetry kind = kindOf(r);
        const bool coulomb = r % 4 != 1;
        const bool exchange = r % 4 != 2;
        hostRequests.push_back(JkRequest{&hostTensors[r], kind, coulomb, exchange});
        deviceRequests.push_back(JkRequestDevice{&deviceTensors[r], kind, coulomb, exchange});
    }

    auto hostResult = hostBuilder->BuildJkMany(hostRequests);
    ASSERT_TRUE(hostResult.has_value()) << hostResult.error().message;
    auto deviceResult = qcx::integrals::BuildJkMany(*deviceBuilder, deviceRequests);
    ASSERT_TRUE(deviceResult.has_value()) << deviceResult.error().message;

    ExpectSameStats(deviceResult->stats, hostResult->stats);
    EXPECT_EQ(deviceResult->j.size(), kRequests);
    EXPECT_EQ(deviceResult->k.size(), kRequests);

    for (std::size_t r = 0; r < kRequests; ++r)
    {
        const bool coulomb = r % 4 != 1;
        const bool exchange = r % 4 != 2;
        EXPECT_EQ(deviceResult->j[r].has_value(), hostResult->matrices[r].coulomb.has_value());
        EXPECT_EQ(deviceResult->k[r].has_value(), hostResult->matrices[r].exchange.has_value());

        if (coulomb)
        {
            ASSERT_TRUE(deviceResult->j[r].has_value());
            ASSERT_TRUE(hostResult->matrices[r].coulomb.has_value());
            const Eigen::MatrixXd hostJ = qcx::testing::ToMatrix(*hostResult->matrices[r].coulomb);
            auto deviceJ = DeviceToEigen(*deviceResult->j[r]);
            ASSERT_TRUE(deviceJ.has_value());
            EXPECT_LE((*deviceJ - hostJ).cwiseAbs().maxCoeff(), kParityTolerance)
                << "request " << r << " J";
        }

        if (exchange)
        {
            ASSERT_TRUE(deviceResult->k[r].has_value());
            ASSERT_TRUE(hostResult->matrices[r].exchange.has_value());
            const Eigen::MatrixXd hostK = qcx::testing::ToMatrix(*hostResult->matrices[r].exchange);
            auto deviceK = DeviceToEigen(*deviceResult->k[r]);
            ASSERT_TRUE(deviceK.has_value());
            EXPECT_LE((*deviceK - hostK).cwiseAbs().maxCoeff(), kParityTolerance)
                << "request " << r << " K";
        }
    }

    // Request 4 is antisymmetric and asks for J: its J is the exact zero on
    // the device too (request 1 is antisymmetric but asks for K only).
    ASSERT_TRUE(deviceResult->j[4].has_value());
    auto antisymmetricJ = DeviceToEigen(*deviceResult->j[4]);
    ASSERT_TRUE(antisymmetricJ.has_value());
    EXPECT_EQ(antisymmetricJ->cwiseAbs().maxCoeff(), 0.0);
}

TEST(JkManyDeviceTest, OnePassServesEveryDensityAndEqualsSingleCalls) {
    const Fixture fixture = MakeFixture();
    const FockBuildOptions options = MakeOptions();
    auto deviceBuilder = MakeDeviceBuilder(fixture, options);
    RequireCudaDevice(deviceBuilder);
    ASSERT_TRUE(deviceBuilder.has_value()) << deviceBuilder.error().message;

    auto firstTensor = ToDeviceTensor(MakeDensity(fixture.n, DensitySymmetry::kSymmetric, 201U));
    auto secondTensor = ToDeviceTensor(MakeDensity(fixture.n, DensitySymmetry::kSymmetric, 202U));
    ASSERT_TRUE(firstTensor.has_value() && secondTensor.has_value());

    const JkRequestDevice first{&*firstTensor, DensitySymmetry::kSymmetric, true, true};
    const JkRequestDevice second{&*secondTensor, DensitySymmetry::kSymmetric, true, true};
    const std::vector<JkRequestDevice> both = {first, second};

    auto many = qcx::integrals::BuildJkMany(*deviceBuilder, both);
    ASSERT_TRUE(many.has_value()) << many.error().message;
    EXPECT_EQ(many->stats.quartetPasses, 1u);
    EXPECT_EQ(many->stats.quartetsEvaluated, many->stats.unionQuartets);
    std::size_t blockVisits = 0;

    for (const std::size_t kept : many->stats.partQuartets)
    {
        blockVisits += kept;
    }

    EXPECT_EQ(many->stats.blockVisits, blockVisits);

    const std::vector<JkRequestDevice> one = {first};
    const std::vector<JkRequestDevice> two = {second};
    auto singleFirst = qcx::integrals::BuildJkMany(*deviceBuilder, one);
    auto singleSecond = qcx::integrals::BuildJkMany(*deviceBuilder, two);
    ASSERT_TRUE(singleFirst.has_value() && singleSecond.has_value());

    auto manyJ0 = DeviceToEigen(*many->j[0]);
    auto manyK0 = DeviceToEigen(*many->k[0]);
    auto manyJ1 = DeviceToEigen(*many->j[1]);
    auto manyK1 = DeviceToEigen(*many->k[1]);
    auto singleJ0 = DeviceToEigen(*singleFirst->j[0]);
    auto singleK0 = DeviceToEigen(*singleFirst->k[0]);
    auto singleJ1 = DeviceToEigen(*singleSecond->j[0]);
    auto singleK1 = DeviceToEigen(*singleSecond->k[0]);
    ASSERT_TRUE(manyJ0.has_value() && manyK0.has_value() && manyJ1.has_value() &&
                manyK1.has_value());
    ASSERT_TRUE(singleJ0.has_value() && singleK0.has_value() && singleJ1.has_value() &&
                singleK1.has_value());

    EXPECT_LE((*manyJ0 - *singleJ0).cwiseAbs().maxCoeff(), kParityTolerance);
    EXPECT_LE((*manyK0 - *singleK0).cwiseAbs().maxCoeff(), kParityTolerance);
    EXPECT_LE((*manyJ1 - *singleJ1).cwiseAbs().maxCoeff(), kParityTolerance);
    EXPECT_LE((*manyK1 - *singleK1).cwiseAbs().maxCoeff(), kParityTolerance);

    // The union pass evaluates no more quartets than the two single passes.
    EXPECT_LE(many->stats.quartetsEvaluated,
              singleFirst->stats.quartetsEvaluated + singleSecond->stats.quartetsEvaluated);
}

TEST(JkManyDeviceTest, AccountingMatchesTheCountedCopyLayer) {
    const Fixture fixture = MakeFixture();
    const FockBuildOptions options = MakeOptions();
    auto deviceBuilder = MakeDeviceBuilder(fixture, options);
    RequireCudaDevice(deviceBuilder);
    ASSERT_TRUE(deviceBuilder.has_value()) << deviceBuilder.error().message;

    const Eigen::MatrixXd matrix = MakeDensity(fixture.n, DensitySymmetry::kSymmetric, 301U);
    auto tensor = ToDeviceTensor(matrix);
    ASSERT_TRUE(tensor.has_value());
    // Simulate a density produced on the device: only the device copy is
    // canonical, so the host screen downloads it once.
    tensor->MarkDeviceDirty();

    const std::vector<JkRequestDevice> requests = {
        JkRequestDevice{&*tensor, DensitySymmetry::kSymmetric, true, true}};

    TransferCounter::BeginEpoch();
    auto result = qcx::integrals::BuildJkMany(*deviceBuilder, requests);
    const auto epoch = TransferCounter::EndEpoch();
    ASSERT_TRUE(result.has_value()) << result.error().message;
    const qcx::integrals::EriCudaTransferAccounting accounting =
        deviceBuilder->TransferAccounting();

    EXPECT_EQ(epoch.deviceToHostBytes, accounting.densityDownloadBytes);
    EXPECT_EQ(epoch.hostToDeviceBytes,
              accounting.densityUploadBytes + accounting.listUploadBytes +
                  accounting.staticsUploadBytes);
    EXPECT_EQ(epoch.Total(), accounting.Total());
    EXPECT_EQ(accounting.densityUploadBytes, 0u);
    EXPECT_EQ(accounting.densityDownloadBytes, fixture.n * fixture.n * sizeof(double));
    EXPECT_EQ(accounting.fockUploadBytes, 0u);
    EXPECT_EQ(accounting.fockDownloadBytes, 0u);

    // The result tensors stay device-canonical until the host asks.
    ASSERT_TRUE(result->j[0].has_value() && result->k[0].has_value());
    EXPECT_EQ(result->j[0]->CurrentResidency(), qcx::memory::Residency::kDeviceDirty);
    EXPECT_EQ(result->k[0]->CurrentResidency(), qcx::memory::Residency::kDeviceDirty);
    auto hostJ = DeviceToEigen(*result->j[0]);
    ASSERT_TRUE(hostJ.has_value());

    // A host-canonical density is uploaded instead of downloaded.
    auto hostResident = DeviceTensor2::Create({fixture.n, fixture.n});
    ASSERT_TRUE(hostResident.has_value());
    std::vector<double>& host = hostResident->HostView();

    for (std::size_t i = 0; i < fixture.n; ++i)
    {
        for (std::size_t j = 0; j < fixture.n; ++j)
        {
            host[i * fixture.n + j] =
                matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
        }
    }

    hostResident->MarkHostDirty();
    const std::vector<JkRequestDevice> uploadRequest = {
        JkRequestDevice{&*hostResident, DensitySymmetry::kSymmetric, true, true}};
    TransferCounter::BeginEpoch();
    auto uploadedResult = qcx::integrals::BuildJkMany(*deviceBuilder, uploadRequest);
    const auto uploadEpoch = TransferCounter::EndEpoch();
    ASSERT_TRUE(uploadedResult.has_value()) << uploadedResult.error().message;
    const qcx::integrals::EriCudaTransferAccounting uploadAccounting =
        deviceBuilder->TransferAccounting();

    EXPECT_EQ(uploadEpoch.Total(), uploadAccounting.Total());
    EXPECT_EQ(uploadAccounting.densityUploadBytes, fixture.n * fixture.n * sizeof(double));
    EXPECT_EQ(uploadAccounting.densityDownloadBytes, 0u);
}

TEST(JkManyDeviceTest, TheRefusalsAreByName) {
    const Fixture fixture = MakeFixture();
    const FockBuildOptions options = MakeOptions();
    auto deviceBuilder = MakeDeviceBuilder(fixture, options);
    RequireCudaDevice(deviceBuilder);
    ASSERT_TRUE(deviceBuilder.has_value()) << deviceBuilder.error().message;

    auto tensor = ToDeviceTensor(MakeDensity(fixture.n, DensitySymmetry::kSymmetric, 401U));
    ASSERT_TRUE(tensor.has_value());
    const JkRequestDevice good{&*tensor, DensitySymmetry::kSymmetric, true, true};

    // Empty and over-long request lists.
    EXPECT_FALSE(qcx::integrals::BuildJkMany(*deviceBuilder, std::span<const JkRequestDevice>())
                     .has_value());
    const std::vector<JkRequestDevice> tooMany(33, good);
    auto overLong = qcx::integrals::BuildJkMany(*deviceBuilder, tooMany);
    ASSERT_FALSE(overLong.has_value());
    EXPECT_EQ(overLong.error().code, qcx::ErrorCode::kInvalidArgument);

    // Null density.
    const JkRequestDevice null{nullptr, DensitySymmetry::kSymmetric, true, true};
    auto nullResult =
        qcx::integrals::BuildJkMany(*deviceBuilder, std::span<const JkRequestDevice>(&null, 1));
    ASSERT_FALSE(nullResult.has_value());
    EXPECT_EQ(nullResult.error().code, qcx::ErrorCode::kInvalidArgument);

    // Mis-shaped density.
    auto small = DeviceTensor2::Create({fixture.n - 1, fixture.n - 1});
    ASSERT_TRUE(small.has_value());
    const JkRequestDevice misShaped{&*small, DensitySymmetry::kSymmetric, true, true};
    auto shapeResult = qcx::integrals::BuildJkMany(*deviceBuilder,
                                                   std::span<const JkRequestDevice>(&misShaped, 1));
    ASSERT_FALSE(shapeResult.has_value());
    EXPECT_EQ(shapeResult.error().code, qcx::ErrorCode::kInvalidArgument);

    // A density that breaks its asserted symmetry.
    auto asymmetric = ToDeviceTensor(MakeDensity(fixture.n, DensitySymmetry::kAsymmetric, 402U));
    ASSERT_TRUE(asymmetric.has_value());
    const JkRequestDevice lying{&*asymmetric, DensitySymmetry::kSymmetric, true, true};
    auto symmetryResult =
        qcx::integrals::BuildJkMany(*deviceBuilder, std::span<const JkRequestDevice>(&lying, 1));
    ASSERT_FALSE(symmetryResult.has_value());
    EXPECT_EQ(symmetryResult.error().code, qcx::ErrorCode::kInvalidArgument);
    EXPECT_NE(symmetryResult.error().message.find("[integrals.jk-density-symmetry]"),
              std::string::npos);

    // The per-element screening re-filter is not implemented on the device
    // path: the default options (usePerElementScreening = true) are refused
    // rather than contracted with a different filter.
    const FockBuildOptions defaultOptions;
    auto defaultBuilder = MakeDeviceBuilder(fixture, defaultOptions);
    RequireCudaDevice(defaultBuilder);
    ASSERT_TRUE(defaultBuilder.has_value()) << defaultBuilder.error().message;
    auto screened =
        qcx::integrals::BuildJkMany(*defaultBuilder, std::span<const JkRequestDevice>(&good, 1));
    ASSERT_FALSE(screened.has_value());
    EXPECT_EQ(screened.error().code, qcx::ErrorCode::kUnimplemented);
}

} // namespace
