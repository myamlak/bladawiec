// The device AO evaluator's parity gate: values and first derivatives on the
// CUDA device against the host AoEvaluator for the same molecule and basis,
// over spherical and Cartesian shells, general contractions and the deepest
// shipped angular momentum (l = 6). The suite self-skips without a CUDA
// device (Create answers kDeviceError).

#include "h2o_sto3g.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/grid/ao_evaluator.hpp"
#include "qcx/grid/ao_evaluator_cuda.hpp"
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
#include <random>
#include <sstream>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qcx::grid {
namespace {

using CudaDoubleBuffer = qcx::memory::DeviceBuffer<double, qcx::backend::CudaTag>;

// The device-vs-host acceptance bar for one component: |device - host| <=
// kRelativeTolerance * max(1, |host|). Two roundings of the same expression
// can differ by an ulp or a few (the device uses its own exp and fused
// multiply-add), so the gate is a bound, never bitwise equality; the bar
// sits inside the plan's 1e-8 device tolerance, and the tests record the
// measured worst difference.
constexpr double kRelativeTolerance = 1e-11;

constexpr std::string_view kSto3gH = R"(
BASIS "ao basis" SPHERICAL PRINT
H S
3.42525091 0.15432897
0.62391373 0.53532814
0.16885540 0.44463454
END
)";

constexpr std::string_view kP1 = R"(
BASIS "ao basis" SPHERICAL PRINT
H P
1.0 1.0
END
)";

constexpr std::string_view kP1Cartesian = R"(
BASIS "ao basis" CARTESIAN PRINT
H P
1.0 1.0
END
)";

constexpr std::string_view kI1 = R"(
BASIS "ao basis" SPHERICAL PRINT
H I
1.0 1.0
END
)";

qcx::Result<qcx::molecule::Molecule> MakeSingleHydrogen() {
    auto coordinates = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({1, 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    (*coordinates)(0, 0) = 0.0;
    (*coordinates)(0, 1) = 0.0;
    (*coordinates)(0, 2) = 0.0;
    coordinates->MarkHostDirty();
    return qcx::molecule::Molecule::Create(
        std::vector<qcx::molecule::Atom>{{"H", 1, 0.0}}, std::move(*coordinates), 0, 1);
}

// Deterministic points: a fixed set pinning axes and signs, a seeded uniform
// cube, and points close to the given centres (the tight core primitives
// only show their scale near a nucleus).
std::vector<std::array<double, 3>> MakePoints(const std::vector<std::array<double, 3>>& centres,
                                              double extent,
                                              std::size_t randomCount) {
    std::vector<std::array<double, 3>> points = {
        {0.3, -0.2, 0.1}, {-0.7, 0.4, 0.9}, {1.1, 0.7, -0.9}, {0.0, 0.0, 0.0}};
    std::mt19937_64 generator(0xA0C0A0C0ULL);
    std::uniform_real_distribution<double> uniform(-extent, extent);
    std::uniform_real_distribution<double> near(-0.25, 0.25);

    for (std::size_t i = 0; i < randomCount; ++i)
    {
        points.push_back({uniform(generator), uniform(generator), uniform(generator)});
    }

    for (const auto& centre : centres)
    {
        for (int i = 0; i < 2; ++i)
        {
            points.push_back({centre[0] + near(generator),
                              centre[1] + near(generator),
                              centre[2] + near(generator)});
        }
    }

    return points;
}

struct BatchPair {
    std::vector<double> deviceValues;
    std::vector<double> deviceGradients;
    std::vector<double> hostValues;
    std::vector<double> hostGradients;
};

// Runs the device batch and the host evaluation over the same points.
qcx::Result<BatchPair> EvaluateBoth(AoEvaluatorCuda& device,
                                    const AoEvaluator& host,
                                    const std::vector<std::array<double, 3>>& points) {
    const std::size_t pointCount = points.size();
    const std::size_t aoCount = host.AOCount();
    std::vector<double> pointData(3 * pointCount);

    for (std::size_t i = 0; i < pointCount; ++i)
    {
        pointData[3 * i + 0] = points[i][0];
        pointData[3 * i + 1] = points[i][1];
        pointData[3 * i + 2] = points[i][2];
    }

    auto devicePoints = CudaDoubleBuffer::Create(3 * pointCount);

    if (!devicePoints.has_value())
    {
        return std::unexpected(devicePoints.error());
    }

    devicePoints->HostView() = pointData;
    devicePoints->MarkHostDirty();
    auto uploaded = devicePoints->SyncToDevice();

    if (!uploaded.has_value())
    {
        return std::unexpected(uploaded.error());
    }

    auto deviceValues = CudaDoubleBuffer::Create(pointCount * aoCount);

    if (!deviceValues.has_value())
    {
        return std::unexpected(deviceValues.error());
    }

    auto deviceGradients = CudaDoubleBuffer::Create(3 * pointCount * aoCount);

    if (!deviceGradients.has_value())
    {
        return std::unexpected(deviceGradients.error());
    }

    auto evaluated = device.EvaluateGradientsDevice(
        static_cast<const double*>(devicePoints->DeviceHandle().Raw()),
        pointCount,
        static_cast<double*>(deviceValues->DeviceHandle().Raw()),
        static_cast<double*>(deviceGradients->DeviceHandle().Raw()));

    if (!evaluated.has_value())
    {
        return std::unexpected(evaluated.error());
    }

    deviceValues->MarkDeviceDirty();
    deviceGradients->MarkDeviceDirty();
    auto valuesBack = deviceValues->SyncToHost();

    if (!valuesBack.has_value())
    {
        return std::unexpected(valuesBack.error());
    }

    auto gradientsBack = deviceGradients->SyncToHost();

    if (!gradientsBack.has_value())
    {
        return std::unexpected(gradientsBack.error());
    }

    BatchPair pair;
    pair.deviceValues = deviceValues->HostView();
    pair.deviceGradients = deviceGradients->HostView();
    pair.hostValues.assign(pointCount * aoCount, 0.0);
    pair.hostGradients.assign(3 * pointCount * aoCount, 0.0);

    for (std::size_t i = 0; i < pointCount; ++i)
    {
        host.EvaluateGradients(
            points[i],
            std::span<double>(pair.hostValues.data() + i * aoCount, aoCount),
            std::span<double>(pair.hostGradients.data() + 3 * i * aoCount, 3 * aoCount));
    }

    return pair;
}

struct WorstDifference {
    double worstAbsolute = 0.0;
    double worstScaled = 0.0;
    std::size_t worstIndex = 0;
};

// Three significant digits: the recorded property is evidence of the
// measured order of magnitude, not a gate value (the gate is the bound in
// ComponentsWithinTolerance).
std::string Scientific(double value) {
    std::ostringstream stream;
    stream << std::scientific << std::setprecision(3) << value;
    return stream.str();
}

// Gates every component against |device - host| <= tolerance * max(1, |host|).
::testing::AssertionResult ComponentsWithinTolerance(const std::vector<double>& device,
                                                     const std::vector<double>& host,
                                                     std::string_view label,
                                                     WorstDifference& worst) {
    if (device.size() != host.size())
    {
        return ::testing::AssertionFailure()
               << label << ": size mismatch " << device.size() << " vs " << host.size();
    }

    std::size_t failures = 0;

    for (std::size_t i = 0; i < device.size(); ++i)
    {
        const double difference = std::abs(device[i] - host[i]);
        const double scale = std::max(1.0, std::abs(host[i]));
        const double scaled = difference / scale;

        if (scaled > worst.worstScaled)
        {
            worst.worstScaled = scaled;
            worst.worstAbsolute = difference;
            worst.worstIndex = i;
        }

        if (difference > kRelativeTolerance * scale)
        {
            ++failures;
        }
    }

    if (failures != 0)
    {
        return ::testing::AssertionFailure()
               << label << ": " << failures << " of " << device.size()
               << " components exceed the tolerance; worst at index " << worst.worstIndex
               << " (device " << device[worst.worstIndex] << ", host " << host[worst.worstIndex]
               << ", |device - host| " << worst.worstAbsolute << ")";
    }

    return ::testing::AssertionSuccess();
}

} // namespace

TEST(AoEvaluatorCudaTest, ShellLayoutMatchesHostOnH2oSto3g) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto host = AoEvaluator::Create(*molecule, *basis);
    ASSERT_TRUE(host.has_value()) << host.error().message;
    const auto device = AoEvaluatorCuda::Create(*molecule, *basis);

    if (!device.has_value() && device.error().code == qcx::ErrorCode::kDeviceError)
    {
        GTEST_SKIP() << device.error().message;
    }

    ASSERT_TRUE(device.has_value()) << device.error().message;
    EXPECT_EQ(device->AOCount(), host->AOCount());
    ASSERT_EQ(device->ShellRanges().size(), host->ShellRanges().size());

    for (std::size_t i = 0; i < host->ShellRanges().size(); ++i)
    {
        EXPECT_EQ(device->ShellRanges()[i].aoOffset, host->ShellRanges()[i].aoOffset) << i;
        EXPECT_EQ(device->ShellRanges()[i].functionCount, host->ShellRanges()[i].functionCount)
            << i;
    }
}

TEST(AoEvaluatorCudaTest, H2oSto3gValuesAndGradientsMatchHost) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto host = AoEvaluator::Create(*molecule, *basis);
    ASSERT_TRUE(host.has_value()) << host.error().message;
    auto device = AoEvaluatorCuda::Create(*molecule, *basis);

    if (!device.has_value() && device.error().code == qcx::ErrorCode::kDeviceError)
    {
        GTEST_SKIP() << device.error().message;
    }

    ASSERT_TRUE(device.has_value()) << device.error().message;

    const std::vector<std::array<double, 3>> centres = {
        {0.0, 0.0, 0.0},
        {1.430428808474167, 1.107157044080814, 0.0},
        {-1.430428808474167, 1.107157044080814, 0.0}};
    const auto points = MakePoints(centres, 2.5, 96);
    const auto pair = EvaluateBoth(*device, *host, points);
    ASSERT_TRUE(pair.has_value()) << pair.error().message;
    EXPECT_EQ(pair->deviceValues.size(), points.size() * host->AOCount());
    EXPECT_EQ(pair->deviceGradients.size(), 3 * points.size() * host->AOCount());

    WorstDifference valueWorst;
    WorstDifference gradientWorst;
    EXPECT_TRUE(
        ComponentsWithinTolerance(pair->deviceValues, pair->hostValues, "values", valueWorst));
    EXPECT_TRUE(ComponentsWithinTolerance(
        pair->deviceGradients, pair->hostGradients, "gradients", gradientWorst));
    RecordProperty("values.worst_scaled_difference", Scientific(valueWorst.worstScaled));
    RecordProperty("values.worst_absolute_difference", Scientific(valueWorst.worstAbsolute));
    RecordProperty("gradients.worst_scaled_difference", Scientific(gradientWorst.worstScaled));
    RecordProperty("gradients.worst_absolute_difference", Scientific(gradientWorst.worstAbsolute));
}

TEST(AoEvaluatorCudaTest, SphericalCartesianAndDeepShellsMatchHost) {
    const auto molecule = MakeSingleHydrogen();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;

    struct ShellCase {
        std::string_view label;
        std::string_view basis;
    };

    const std::array<ShellCase, 4> shellCases = {{
        {"s-contracted", kSto3gH},
        {"p-spherical", kP1},
        {"p-cartesian", kP1Cartesian},
        {"i-spherical", kI1},
    }};
    const auto points = MakePoints({{0.0, 0.0, 0.0}}, 1.5, 48);

    for (const ShellCase& shellCase : shellCases)
    {
        const auto basis = qcx::basisset::ParseNwchemText(shellCase.basis);
        ASSERT_TRUE(basis.has_value()) << shellCase.label << ": " << basis.error().message;
        const auto host = AoEvaluator::Create(*molecule, *basis);
        ASSERT_TRUE(host.has_value()) << shellCase.label << ": " << host.error().message;
        auto device = AoEvaluatorCuda::Create(*molecule, *basis);

        if (!device.has_value() && device.error().code == qcx::ErrorCode::kDeviceError)
        {
            GTEST_SKIP() << device.error().message;
        }

        ASSERT_TRUE(device.has_value()) << shellCase.label << ": " << device.error().message;
        EXPECT_EQ(device->AOCount(), host->AOCount()) << shellCase.label;

        const auto pair = EvaluateBoth(*device, *host, points);
        ASSERT_TRUE(pair.has_value()) << shellCase.label << ": " << pair.error().message;

        WorstDifference valueWorst;
        WorstDifference gradientWorst;
        const std::string label(shellCase.label);
        EXPECT_TRUE(ComponentsWithinTolerance(
            pair->deviceValues, pair->hostValues, label + ".values", valueWorst));
        EXPECT_TRUE(ComponentsWithinTolerance(
            pair->deviceGradients, pair->hostGradients, label + ".gradients", gradientWorst));
        RecordProperty(label + ".values.worst_scaled_difference",
                       Scientific(valueWorst.worstScaled));
        RecordProperty(label + ".gradients.worst_scaled_difference",
                       Scientific(gradientWorst.worstScaled));
        RecordProperty(label + ".gradients.worst_absolute_difference",
                       Scientific(gradientWorst.worstAbsolute));
    }
}

TEST(AoEvaluatorCudaTest, ZeroPointBatchIsNoOpAndNullBuffersAreRejected) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto basis = qcx::testing::MakeH2oSto3gBasis();
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    auto device = AoEvaluatorCuda::Create(*molecule, *basis);

    if (!device.has_value() && device.error().code == qcx::ErrorCode::kDeviceError)
    {
        GTEST_SKIP() << device.error().message;
    }

    ASSERT_TRUE(device.has_value()) << device.error().message;
    const auto empty = device->EvaluateGradientsDevice(nullptr, 0, nullptr, nullptr);
    EXPECT_TRUE(empty.has_value()) << empty.error().message;

    auto points = CudaDoubleBuffer::Create(3);
    ASSERT_TRUE(points.has_value()) << points.error().message;
    const auto rejected = device->EvaluateGradientsDevice(
        static_cast<const double*>(points->DeviceHandle().Raw()), 1, nullptr, nullptr);
    ASSERT_FALSE(rejected.has_value());
    EXPECT_EQ(rejected.error().code, qcx::ErrorCode::kInvalidArgument);

    const std::size_t aoCount = device->AOCount();
    AoEvaluatorCuda moved(std::move(*device));
    EXPECT_EQ(device->AOCount(), 0u);
    EXPECT_FALSE(device->EvaluateGradientsDevice(nullptr, 0, nullptr, nullptr).has_value());
    EXPECT_TRUE(moved.EvaluateGradientsDevice(nullptr, 0, nullptr, nullptr).has_value());
    EXPECT_EQ(moved.AOCount(), aoCount);
}

TEST(AoEvaluatorCudaTest, MissingBasisElementIsRejected) {
    const auto molecule = qcx::testing::MakeH2oSto3g();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    const auto basis = qcx::basisset::ParseNwchemText(kSto3gH);
    ASSERT_TRUE(basis.has_value()) << basis.error().message;
    const auto device = AoEvaluatorCuda::Create(*molecule, *basis);

    if (!device.has_value() && device.error().code == qcx::ErrorCode::kDeviceError)
    {
        GTEST_SKIP() << device.error().message;
    }

    ASSERT_FALSE(device.has_value());
    EXPECT_EQ(device.error().code, qcx::ErrorCode::kInvalidArgument);
}

} // namespace qcx::grid
