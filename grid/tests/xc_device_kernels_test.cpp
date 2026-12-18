// The device XC kernels' parity gate: the density contraction and the XC
// potential accumulation against the host XcGridEngine formulas over the same
// device AO batch. The suite self-skips without a CUDA device.

#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/grid/ao_evaluator.hpp"
#include "qcx/grid/ao_evaluator_cuda.hpp"
#include "qcx/grid/xc_device_kernels.hpp"
#include "qcx/memory/cuda_allocator_traits.hpp"
#include "qcx/memory/device_buffer.hpp"
#include "qcx/molecule/molecule.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <iomanip>
#include <memory>
#include <optional>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace qcx::grid {
namespace {

using CudaDoubleBuffer = qcx::memory::DeviceBuffer<double, qcx::backend::CudaTag>;

constexpr double kTolerance = 1e-11;

std::string Scientific(double value) {
    std::ostringstream stream;
    stream << std::scientific << std::setprecision(3) << value;
    return stream.str();
}

template <typename T>
qcx::Result<qcx::memory::DeviceBuffer<T, qcx::backend::CudaTag>> Upload(
    const std::vector<T>& host) {
    auto buffer = qcx::memory::DeviceBuffer<T, qcx::backend::CudaTag>::Create(host.size());

    if (!buffer.has_value())
    {
        return std::unexpected(buffer.error());
    }

    buffer->HostView() = host;
    buffer->MarkHostDirty();
    auto synced = buffer->SyncToDevice();

    if (!synced.has_value())
    {
        return std::unexpected(synced.error());
    }

    return std::move(*buffer);
}

qcx::Result<void> PullToHost(CudaDoubleBuffer& buffer) {
    buffer.MarkDeviceDirty();
    return buffer.SyncToHost();
}

std::vector<std::array<double, 3>> MakePoints(std::size_t count, double extent) {
    std::vector<std::array<double, 3>> points = {{{0.3, -0.2, 0.1}, {-0.7, 0.4, 0.9}}};
    std::mt19937_64 generator(0x5843475249445834ULL);
    std::uniform_real_distribution<double> uniform(-extent, extent);

    for (std::size_t i = 0; i < count; ++i)
    {
        points.push_back({uniform(generator), uniform(generator), uniform(generator)});
    }

    return points;
}

struct HostDensityPoint {
    double rho[2] = {};
    double gradient[2][3] = {};
    double tau[2] = {};
    double sigmaAa = 0.0;
    double sigmaAb = 0.0;
    double sigmaBb = 0.0;
};

// The host ContractSpinDensity formulas for one point: pointers address the
// point's own values (n doubles) and gradients (3n doubles).
HostDensityPoint HostContractPoint(const double* values,
                                   const double* gradients,
                                   const double* densityAlpha,
                                   const double* densityBeta,
                                   std::size_t n) {
    HostDensityPoint out;

    for (int spin = 0; spin < 2; ++spin)
    {
        const double* density = spin == 0 ? densityAlpha : densityBeta;
        double rho = 0.0;
        double gradient[3] = {};
        double tau = 0.0;

        for (std::size_t mu = 0; mu < n; ++mu)
        {
            double densityPhi = 0.0;
            double densityGradient[3] = {};

            for (std::size_t nu = 0; nu < n; ++nu)
            {
                const double d = density[mu * n + nu];
                densityPhi += d * values[nu];

                for (int axis = 0; axis < 3; ++axis)
                {
                    densityGradient[axis] += d * gradients[3 * nu + axis];
                }
            }

            const double phi = values[mu];
            rho += phi * densityPhi;

            for (int axis = 0; axis < 3; ++axis)
            {
                gradient[axis] +=
                    gradients[3 * mu + axis] * densityPhi + phi * densityGradient[axis];
                tau += gradients[3 * mu + axis] * densityGradient[axis];
            }
        }

        out.rho[spin] = rho;
        out.tau[spin] = 0.5 * tau;

        for (int axis = 0; axis < 3; ++axis)
        {
            out.gradient[spin][axis] = gradient[axis];
        }
    }

    out.sigmaAa = out.gradient[0][0] * out.gradient[0][0] +
                  out.gradient[0][1] * out.gradient[0][1] + out.gradient[0][2] * out.gradient[0][2];
    out.sigmaAb = out.gradient[0][0] * out.gradient[1][0] +
                  out.gradient[0][1] * out.gradient[1][1] + out.gradient[0][2] * out.gradient[1][2];
    out.sigmaBb = out.gradient[1][0] * out.gradient[1][0] +
                  out.gradient[1][1] * out.gradient[1][1] + out.gradient[1][2] * out.gradient[1][2];
    return out;
}

::testing::AssertionResult CloseEnough(const std::vector<double>& device,
                                       const std::vector<double>& host,
                                       const std::string& label,
                                       double& worstDifference) {
    if (device.size() != host.size())
    {
        return ::testing::AssertionFailure() << label << ": size mismatch";
    }

    worstDifference = 0.0;

    for (std::size_t i = 0; i < device.size(); ++i)
    {
        const double difference = std::abs(device[i] - host[i]);
        const double scale = std::max(1.0, std::abs(host[i]));
        worstDifference = std::max(worstDifference, difference);

        if (difference > kTolerance * scale)
        {
            return ::testing::AssertionFailure()
                   << label << " index " << i << ": device " << device[i] << " host " << host[i];
        }
    }

    return ::testing::AssertionSuccess();
}

// Builds the H2O/STO-3G device AO batch (values and gradients in device
// buffers) and the row-major density matrices.
struct DeviceBatchFixture {
    std::unique_ptr<AoEvaluatorCuda> device;
    std::unique_ptr<AoEvaluator> host;
    std::vector<std::array<double, 3>> points;
    std::vector<double> densityAlpha;
    std::vector<double> densityBeta;
    std::optional<CudaDoubleBuffer> values;
    std::optional<CudaDoubleBuffer> gradients;
    std::optional<CudaDoubleBuffer> deviceDensityAlpha;
    std::optional<CudaDoubleBuffer> deviceDensityBeta;
    std::vector<double> hostValues;
    std::vector<double> hostGradients;
};

qcx::Result<std::unique_ptr<DeviceBatchFixture>> MakeBatchFixture() {
    const auto molecule = qcx::testing::MakeH2oSto3g();

    if (!molecule.has_value())
    {
        return std::unexpected(molecule.error());
    }

    const auto basis = qcx::testing::MakeH2oSto3gBasis();

    if (!basis.has_value())
    {
        return std::unexpected(basis.error());
    }

    const auto host = AoEvaluator::Create(*molecule, *basis);

    if (!host.has_value())
    {
        return std::unexpected(host.error());
    }

    auto device = AoEvaluatorCuda::Create(*molecule, *basis);

    if (!device.has_value())
    {
        return std::unexpected(device.error());
    }

    auto fixture = std::make_unique<DeviceBatchFixture>();
    fixture->device = std::make_unique<AoEvaluatorCuda>(std::move(*device));
    fixture->host = std::make_unique<AoEvaluator>(std::move(*host));
    fixture->points = MakePoints(24, 2.0);

    const std::size_t pointCount = fixture->points.size();
    const std::size_t aoCount = fixture->host->AOCount();
    std::vector<double> pointData(3 * pointCount);

    for (std::size_t i = 0; i < pointCount; ++i)
    {
        pointData[3 * i + 0] = fixture->points[i][0];
        pointData[3 * i + 1] = fixture->points[i][1];
        pointData[3 * i + 2] = fixture->points[i][2];
    }

    auto devicePoints = Upload(pointData);

    if (!devicePoints.has_value())
    {
        return std::unexpected(devicePoints.error());
    }

    auto values = CudaDoubleBuffer::Create(pointCount * aoCount);

    if (!values.has_value())
    {
        return std::unexpected(values.error());
    }

    auto gradients = CudaDoubleBuffer::Create(3 * pointCount * aoCount);

    if (!gradients.has_value())
    {
        return std::unexpected(gradients.error());
    }

    fixture->values.emplace(std::move(*values));
    fixture->gradients.emplace(std::move(*gradients));
    auto evaluated = fixture->device->EvaluateGradientsDevice(
        static_cast<const double*>(devicePoints->DeviceHandle().Raw()),
        pointCount,
        static_cast<double*>(fixture->values->DeviceHandle().Raw()),
        static_cast<double*>(fixture->gradients->DeviceHandle().Raw()));

    if (!evaluated.has_value())
    {
        return std::unexpected(evaluated.error());
    }

    fixture->values->MarkDeviceDirty();
    fixture->gradients->MarkDeviceDirty();
    auto valuesCopied = fixture->values->SyncToHost();

    if (!valuesCopied.has_value())
    {
        return std::unexpected(valuesCopied.error());
    }

    auto gradientsCopied = fixture->gradients->SyncToHost();

    if (!gradientsCopied.has_value())
    {
        return std::unexpected(gradientsCopied.error());
    }

    fixture->hostValues = fixture->values->HostView();
    fixture->hostGradients = fixture->gradients->HostView();
    fixture->densityAlpha.assign(aoCount * aoCount, 0.0);
    fixture->densityBeta.assign(aoCount * aoCount, 0.0);
    std::mt19937_64 generator(0xD3A51B7ULL);
    std::uniform_real_distribution<double> uniform(-0.25, 0.25);

    for (std::size_t i = 0; i < aoCount * aoCount; ++i)
    {
        fixture->densityAlpha[i] = uniform(generator);
        fixture->densityBeta[i] = uniform(generator);
    }

    auto deviceDensityAlpha = Upload(fixture->densityAlpha);

    if (!deviceDensityAlpha.has_value())
    {
        return std::unexpected(deviceDensityAlpha.error());
    }

    auto deviceDensityBeta = Upload(fixture->densityBeta);

    if (!deviceDensityBeta.has_value())
    {
        return std::unexpected(deviceDensityBeta.error());
    }

    fixture->deviceDensityAlpha.emplace(std::move(*deviceDensityAlpha));
    fixture->deviceDensityBeta.emplace(std::move(*deviceDensityBeta));

    return fixture;
}

TEST(XcDeviceKernelsTest, ContractDensitiesMatchesHostFormula) {
    auto fixtureResult = MakeBatchFixture();

    if (auto probe = CudaDoubleBuffer::Create(1);
        !probe.has_value() && probe.error().code == qcx::ErrorCode::kDeviceError)
    {
        GTEST_SKIP() << probe.error().message;
    }

    ASSERT_TRUE(fixtureResult.has_value()) << fixtureResult.error().message;
    DeviceBatchFixture& fixture = **fixtureResult;
    const std::size_t pointCount = fixture.points.size();
    const std::size_t aoCount = fixture.host->AOCount();

    auto rhoAlpha = CudaDoubleBuffer::Create(pointCount);
    auto rhoBeta = CudaDoubleBuffer::Create(pointCount);
    auto sigmaAa = CudaDoubleBuffer::Create(pointCount);
    auto sigmaAb = CudaDoubleBuffer::Create(pointCount);
    auto sigmaBb = CudaDoubleBuffer::Create(pointCount);
    auto tauAlpha = CudaDoubleBuffer::Create(pointCount);
    auto tauBeta = CudaDoubleBuffer::Create(pointCount);
    auto gradientAlpha = CudaDoubleBuffer::Create(3 * pointCount);
    auto gradientBeta = CudaDoubleBuffer::Create(3 * pointCount);
    ASSERT_TRUE(rhoAlpha.has_value() && rhoBeta.has_value() && sigmaAa.has_value() &&
                sigmaAb.has_value() && sigmaBb.has_value() && tauAlpha.has_value() &&
                tauBeta.has_value() && gradientAlpha.has_value() && gradientBeta.has_value());

    const XcDeviceComponentView view{static_cast<double*>(rhoAlpha->DeviceHandle().Raw()),
                                     static_cast<double*>(rhoBeta->DeviceHandle().Raw()),
                                     static_cast<double*>(sigmaAa->DeviceHandle().Raw()),
                                     static_cast<double*>(sigmaAb->DeviceHandle().Raw()),
                                     static_cast<double*>(sigmaBb->DeviceHandle().Raw()),
                                     static_cast<double*>(tauAlpha->DeviceHandle().Raw()),
                                     static_cast<double*>(tauBeta->DeviceHandle().Raw()),
                                     static_cast<double*>(gradientAlpha->DeviceHandle().Raw()),
                                     static_cast<double*>(gradientBeta->DeviceHandle().Raw())};
    const auto contracted = ContractXcDensities(
        static_cast<const double*>(fixture.values->DeviceHandle().Raw()),
        static_cast<const double*>(fixture.gradients->DeviceHandle().Raw()),
        static_cast<const double*>(fixture.deviceDensityAlpha->DeviceHandle().Raw()),
        static_cast<const double*>(fixture.deviceDensityBeta->DeviceHandle().Raw()),
        pointCount,
        aoCount,
        view);
    ASSERT_TRUE(contracted.has_value()) << contracted.error().message;

    for (CudaDoubleBuffer* buffer : {&*rhoAlpha,
                                     &*rhoBeta,
                                     &*sigmaAa,
                                     &*sigmaAb,
                                     &*sigmaBb,
                                     &*tauAlpha,
                                     &*tauBeta,
                                     &*gradientAlpha,
                                     &*gradientBeta})
    {
        const auto pulled = PullToHost(*buffer);
        ASSERT_TRUE(pulled.has_value()) << pulled.error().message;
    }

    std::vector<double> hostRhoAlpha(pointCount);
    std::vector<double> hostRhoBeta(pointCount);
    std::vector<double> hostSigmaAa(pointCount);
    std::vector<double> hostSigmaAb(pointCount);
    std::vector<double> hostSigmaBb(pointCount);
    std::vector<double> hostTauAlpha(pointCount);
    std::vector<double> hostTauBeta(pointCount);
    std::vector<double> hostGradientAlpha(3 * pointCount);
    std::vector<double> hostGradientBeta(3 * pointCount);

    for (std::size_t point = 0; point < pointCount; ++point)
    {
        const HostDensityPoint reference =
            HostContractPoint(fixture.hostValues.data() + point * aoCount,
                              fixture.hostGradients.data() + 3 * point * aoCount,
                              fixture.densityAlpha.data(),
                              fixture.densityBeta.data(),
                              aoCount);
        hostRhoAlpha[point] = reference.rho[0];
        hostRhoBeta[point] = reference.rho[1];
        hostSigmaAa[point] = reference.sigmaAa;
        hostSigmaAb[point] = reference.sigmaAb;
        hostSigmaBb[point] = reference.sigmaBb;
        hostTauAlpha[point] = reference.tau[0];
        hostTauBeta[point] = reference.tau[1];

        for (int axis = 0; axis < 3; ++axis)
        {
            hostGradientAlpha[3 * point + axis] = reference.gradient[0][axis];
            hostGradientBeta[3 * point + axis] = reference.gradient[1][axis];
        }
    }

    double worst = 0.0;
    EXPECT_TRUE(CloseEnough(rhoAlpha->HostView(), hostRhoAlpha, "rhoAlpha", worst));
    EXPECT_TRUE(CloseEnough(rhoBeta->HostView(), hostRhoBeta, "rhoBeta", worst));
    EXPECT_TRUE(CloseEnough(sigmaAa->HostView(), hostSigmaAa, "sigmaAa", worst));
    EXPECT_TRUE(CloseEnough(sigmaAb->HostView(), hostSigmaAb, "sigmaAb", worst));
    EXPECT_TRUE(CloseEnough(sigmaBb->HostView(), hostSigmaBb, "sigmaBb", worst));
    EXPECT_TRUE(CloseEnough(tauAlpha->HostView(), hostTauAlpha, "tauAlpha", worst));
    EXPECT_TRUE(CloseEnough(tauBeta->HostView(), hostTauBeta, "tauBeta", worst));
    EXPECT_TRUE(CloseEnough(gradientAlpha->HostView(), hostGradientAlpha, "gradientAlpha", worst));
    EXPECT_TRUE(CloseEnough(gradientBeta->HostView(), hostGradientBeta, "gradientBeta", worst));
    RecordProperty("contract.worst_absolute_difference", Scientific(worst));
}

TEST(XcDeviceKernelsTest, AccumulatePotentialMatchesHostFormula) {
    auto fixtureResult = MakeBatchFixture();

    if (auto probe = CudaDoubleBuffer::Create(1);
        !probe.has_value() && probe.error().code == qcx::ErrorCode::kDeviceError)
    {
        GTEST_SKIP() << probe.error().message;
    }

    ASSERT_TRUE(fixtureResult.has_value()) << fixtureResult.error().message;
    DeviceBatchFixture& fixture = **fixtureResult;
    const std::size_t pointCount = fixture.points.size();
    const std::size_t aoCount = fixture.host->AOCount();

    auto rhoAlpha = CudaDoubleBuffer::Create(pointCount);
    auto rhoBeta = CudaDoubleBuffer::Create(pointCount);
    auto sigmaAa = CudaDoubleBuffer::Create(pointCount);
    auto sigmaAb = CudaDoubleBuffer::Create(pointCount);
    auto sigmaBb = CudaDoubleBuffer::Create(pointCount);
    auto tauAlpha = CudaDoubleBuffer::Create(pointCount);
    auto tauBeta = CudaDoubleBuffer::Create(pointCount);
    auto gradientAlpha = CudaDoubleBuffer::Create(3 * pointCount);
    auto gradientBeta = CudaDoubleBuffer::Create(3 * pointCount);
    ASSERT_TRUE(rhoAlpha.has_value() && rhoBeta.has_value() && sigmaAa.has_value() &&
                sigmaAb.has_value() && sigmaBb.has_value() && tauAlpha.has_value() &&
                tauBeta.has_value() && gradientAlpha.has_value() && gradientBeta.has_value());
    const XcDeviceComponentView view{static_cast<double*>(rhoAlpha->DeviceHandle().Raw()),
                                     static_cast<double*>(rhoBeta->DeviceHandle().Raw()),
                                     static_cast<double*>(sigmaAa->DeviceHandle().Raw()),
                                     static_cast<double*>(sigmaAb->DeviceHandle().Raw()),
                                     static_cast<double*>(sigmaBb->DeviceHandle().Raw()),
                                     static_cast<double*>(tauAlpha->DeviceHandle().Raw()),
                                     static_cast<double*>(tauBeta->DeviceHandle().Raw()),
                                     static_cast<double*>(gradientAlpha->DeviceHandle().Raw()),
                                     static_cast<double*>(gradientBeta->DeviceHandle().Raw())};
    const auto contracted = ContractXcDensities(
        static_cast<const double*>(fixture.values->DeviceHandle().Raw()),
        static_cast<const double*>(fixture.gradients->DeviceHandle().Raw()),
        static_cast<const double*>(fixture.deviceDensityAlpha->DeviceHandle().Raw()),
        static_cast<const double*>(fixture.deviceDensityBeta->DeviceHandle().Raw()),
        pointCount,
        aoCount,
        view);
    ASSERT_TRUE(contracted.has_value()) << contracted.error().message;

    for (CudaDoubleBuffer* buffer : {&*rhoAlpha,
                                     &*rhoBeta,
                                     &*sigmaAa,
                                     &*sigmaAb,
                                     &*sigmaBb,
                                     &*tauAlpha,
                                     &*tauBeta,
                                     &*gradientAlpha,
                                     &*gradientBeta})
    {
        const auto pulled = PullToHost(*buffer);
        ASSERT_TRUE(pulled.has_value()) << pulled.error().message;
    }

    // Synthetic kernel derivatives and weights; some points have a zero
    // vtau on each spin so the host's skip branch is exercised too.
    std::mt19937_64 generator(0x5A17EDULL);
    std::uniform_real_distribution<double> small(-0.4, 0.4);
    std::uniform_real_distribution<double> weightDistribution(0.0, 0.5);
    std::vector<double> vrhoA(pointCount);
    std::vector<double> vrhoB(pointCount);
    std::vector<double> vsigmaAaHost(pointCount);
    std::vector<double> vsigmaAbHost(pointCount);
    std::vector<double> vsigmaBbHost(pointCount);
    std::vector<double> vtauAHost(pointCount);
    std::vector<double> vtauBHost(pointCount);
    std::vector<double> weights(pointCount);

    for (std::size_t i = 0; i < pointCount; ++i)
    {
        vrhoA[i] = small(generator);
        vrhoB[i] = small(generator);
        vsigmaAaHost[i] = small(generator);
        vsigmaAbHost[i] = small(generator);
        vsigmaBbHost[i] = small(generator);
        vtauAHost[i] = i % 3 == 0 ? 0.0 : small(generator);
        vtauBHost[i] = i % 4 == 0 ? 0.0 : small(generator);
        weights[i] = i == 5 ? 0.0 : weightDistribution(generator);
    }

    auto deviceVrhoA = Upload(vrhoA);
    auto deviceVrhoB = Upload(vrhoB);
    auto deviceVsigmaAa = Upload(vsigmaAaHost);
    auto deviceVsigmaAb = Upload(vsigmaAbHost);
    auto deviceVsigmaBb = Upload(vsigmaBbHost);
    auto deviceVtauA = Upload(vtauAHost);
    auto deviceVtauB = Upload(vtauBHost);
    auto deviceWeights = Upload(weights);
    ASSERT_TRUE(deviceVrhoA.has_value() && deviceVrhoB.has_value() && deviceVsigmaAa.has_value() &&
                deviceVsigmaAb.has_value() && deviceVsigmaBb.has_value() &&
                deviceVtauA.has_value() && deviceVtauB.has_value() && deviceWeights.has_value());

    std::vector<double> baseAlpha(aoCount * aoCount);
    std::vector<double> baseBeta(aoCount * aoCount);

    for (std::size_t i = 0; i < aoCount * aoCount; ++i)
    {
        baseAlpha[i] = 0.01 * static_cast<double>(i);
        baseBeta[i] = -0.02 * static_cast<double>(i);
    }

    auto potentialAlpha = Upload(baseAlpha);
    auto potentialBeta = Upload(baseBeta);
    ASSERT_TRUE(potentialAlpha.has_value() && potentialBeta.has_value());

    const XcDevicePointDerivativesView derivatives{
        static_cast<const double*>(deviceVrhoA->DeviceHandle().Raw()),
        static_cast<const double*>(deviceVrhoB->DeviceHandle().Raw()),
        static_cast<const double*>(deviceVsigmaAa->DeviceHandle().Raw()),
        static_cast<const double*>(deviceVsigmaAb->DeviceHandle().Raw()),
        static_cast<const double*>(deviceVsigmaBb->DeviceHandle().Raw()),
        static_cast<const double*>(deviceVtauA->DeviceHandle().Raw()),
        static_cast<const double*>(deviceVtauB->DeviceHandle().Raw())};
    const auto accumulated =
        AccumulateXcPotential(static_cast<const double*>(fixture.values->DeviceHandle().Raw()),
                              static_cast<const double*>(fixture.gradients->DeviceHandle().Raw()),
                              static_cast<const double*>(gradientAlpha->DeviceHandle().Raw()),
                              static_cast<const double*>(gradientBeta->DeviceHandle().Raw()),
                              derivatives,
                              static_cast<const double*>(deviceWeights->DeviceHandle().Raw()),
                              pointCount,
                              aoCount,
                              static_cast<double*>(potentialAlpha->DeviceHandle().Raw()),
                              static_cast<double*>(potentialBeta->DeviceHandle().Raw()));
    ASSERT_TRUE(accumulated.has_value()) << accumulated.error().message;
    ASSERT_TRUE(PullToHost(*potentialAlpha).has_value());
    ASSERT_TRUE(PullToHost(*potentialBeta).has_value());

    // Host reference: the host Contraction for the gradients, then the host
    // AccumulatePotential formula with the same derivatives and weights. The
    // omitted-tau control drops the tau term from the reference; it must
    // differ from the device result beyond the tolerance.
    std::vector<double> hostAlpha = baseAlpha;
    std::vector<double> hostBeta = baseBeta;
    std::vector<double> hostAlphaNoTau = baseAlpha;

    for (std::size_t point = 0; point < pointCount; ++point)
    {
        const HostDensityPoint reference =
            HostContractPoint(fixture.hostValues.data() + point * aoCount,
                              fixture.hostGradients.data() + 3 * point * aoCount,
                              fixture.densityAlpha.data(),
                              fixture.densityBeta.data(),
                              aoCount);
        const double* values = fixture.hostValues.data() + point * aoCount;
        const double* gradients = fixture.hostGradients.data() + 3 * point * aoCount;
        const double weight = weights[point];
        const double gradientWeight[2][3] = {{2.0 * vsigmaAaHost[point] * reference.gradient[0][0] +
                                                  vsigmaAbHost[point] * reference.gradient[1][0],
                                              2.0 * vsigmaAaHost[point] * reference.gradient[0][1] +
                                                  vsigmaAbHost[point] * reference.gradient[1][1],
                                              2.0 * vsigmaAaHost[point] * reference.gradient[0][2] +
                                                  vsigmaAbHost[point] * reference.gradient[1][2]},
                                             {2.0 * vsigmaBbHost[point] * reference.gradient[1][0] +
                                                  vsigmaAbHost[point] * reference.gradient[0][0],
                                              2.0 * vsigmaBbHost[point] * reference.gradient[1][1] +
                                                  vsigmaAbHost[point] * reference.gradient[0][1],
                                              2.0 * vsigmaBbHost[point] * reference.gradient[1][2] +
                                                  vsigmaAbHost[point] * reference.gradient[0][2]}};
        const double vrho[2] = {vrhoA[point], vrhoB[point]};
        const double vtau[2] = {vtauAHost[point], vtauBHost[point]};

        for (int spin = 0; spin < 2; ++spin)
        {
            std::vector<double>& target = spin == 0 ? hostAlpha : hostBeta;

            for (std::size_t mu = 0; mu < aoCount; ++mu)
            {
                const double phiMu = values[mu];
                const double* gradientMu = gradients + 3 * mu;
                const double weightedMu = gradientMu[0] * gradientWeight[spin][0] +
                                          gradientMu[1] * gradientWeight[spin][1] +
                                          gradientMu[2] * gradientWeight[spin][2];

                for (std::size_t nu = 0; nu < aoCount; ++nu)
                {
                    const double phiNu = values[nu];
                    const double* gradientNu = gradients + 3 * nu;
                    const double weightedNu = gradientNu[0] * gradientWeight[spin][0] +
                                              gradientNu[1] * gradientWeight[spin][1] +
                                              gradientNu[2] * gradientWeight[spin][2];
                    double term = (vrho[spin] * phiMu + weightedMu) * phiNu + phiMu * weightedNu;
                    const double tauTerm = vtau[spin] != 0.0 ? 0.5 * vtau[spin] *
                                                                   (gradientMu[0] * gradientNu[0] +
                                                                    gradientMu[1] * gradientNu[1] +
                                                                    gradientMu[2] * gradientNu[2])
                                                             : 0.0;
                    target[mu * aoCount + nu] += weight * (term + tauTerm);

                    if (spin == 0)
                    {
                        hostAlphaNoTau[mu * aoCount + nu] += weight * term;
                    }
                }
            }
        }
    }

    double worst = 0.0;
    EXPECT_TRUE(CloseEnough(potentialAlpha->HostView(), hostAlpha, "potentialAlpha", worst));
    EXPECT_TRUE(CloseEnough(potentialBeta->HostView(), hostBeta, "potentialBeta", worst));
    RecordProperty("potential.worst_absolute_difference", Scientific(worst));

    double controlDifference = 0.0;

    for (std::size_t i = 0; i < hostAlpha.size(); ++i)
    {
        controlDifference = std::max(controlDifference,
                                     std::abs(potentialAlpha->HostView()[i] - hostAlphaNoTau[i]));
    }

    EXPECT_GT(controlDifference, 1e-9) << "the tau term must move the alpha potential";
}

TEST(XcDeviceKernelsTest, ZeroPointBatchIsNoOpAndNullBuffersRejected) {
    if (auto probe = CudaDoubleBuffer::Create(1);
        !probe.has_value() && probe.error().code == qcx::ErrorCode::kDeviceError)
    {
        GTEST_SKIP() << probe.error().message;
    }

    const XcDeviceComponentView emptyComponents;
    const XcDevicePointDerivativesView emptyDerivatives;
    EXPECT_TRUE(
        ContractXcDensities(nullptr, nullptr, nullptr, nullptr, 0, 7, emptyComponents).has_value());
    EXPECT_TRUE(
        AccumulateXcPotential(
            nullptr, nullptr, nullptr, nullptr, emptyDerivatives, nullptr, 0, 7, nullptr, nullptr)
            .has_value());

    const auto zeroAo =
        ContractXcDensities(nullptr, nullptr, nullptr, nullptr, 1, 0, emptyComponents);
    ASSERT_FALSE(zeroAo.has_value());
    EXPECT_EQ(zeroAo.error().code, qcx::ErrorCode::kInvalidArgument);

    const auto nullBuffer =
        ContractXcDensities(nullptr, nullptr, nullptr, nullptr, 1, 7, emptyComponents);
    ASSERT_FALSE(nullBuffer.has_value());
    EXPECT_EQ(nullBuffer.error().code, qcx::ErrorCode::kInvalidArgument);

    const auto nullPotential = AccumulateXcPotential(
        nullptr, nullptr, nullptr, nullptr, emptyDerivatives, nullptr, 1, 7, nullptr, nullptr);
    ASSERT_FALSE(nullPotential.has_value());
    EXPECT_EQ(nullPotential.error().code, qcx::ErrorCode::kInvalidArgument);
}

} // namespace
} // namespace qcx::grid
