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

struct Fp32Pair {
    std::vector<float> values;
    std::vector<float> gradients;
    std::vector<double> valueBounds;
    std::vector<double> gradientBounds;
};

// Runs the certified single-precision batch on the device.
qcx::Result<Fp32Pair> DeviceEvaluateF32(AoEvaluatorCuda& device,
                                        std::size_t aoCount,
                                        const std::vector<std::array<double, 3>>& points) {
    const std::size_t pointCount = points.size();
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

    auto values =
        qcx::memory::DeviceBuffer<float, qcx::backend::CudaTag>::Create(pointCount * aoCount);

    if (!values.has_value())
    {
        return std::unexpected(values.error());
    }

    auto gradients =
        qcx::memory::DeviceBuffer<float, qcx::backend::CudaTag>::Create(3 * pointCount * aoCount);

    if (!gradients.has_value())
    {
        return std::unexpected(gradients.error());
    }

    auto valueBounds = CudaDoubleBuffer::Create(pointCount * aoCount);

    if (!valueBounds.has_value())
    {
        return std::unexpected(valueBounds.error());
    }

    auto gradientBounds = CudaDoubleBuffer::Create(3 * pointCount * aoCount);

    if (!gradientBounds.has_value())
    {
        return std::unexpected(gradientBounds.error());
    }

    auto evaluated = device.EvaluateGradientsDeviceF32(
        static_cast<const double*>(devicePoints->DeviceHandle().Raw()),
        pointCount,
        static_cast<float*>(values->DeviceHandle().Raw()),
        static_cast<float*>(gradients->DeviceHandle().Raw()),
        static_cast<double*>(valueBounds->DeviceHandle().Raw()),
        static_cast<double*>(gradientBounds->DeviceHandle().Raw()));

    if (!evaluated.has_value())
    {
        return std::unexpected(evaluated.error());
    }

    values->MarkDeviceDirty();
    gradients->MarkDeviceDirty();
    valueBounds->MarkDeviceDirty();
    gradientBounds->MarkDeviceDirty();
    auto valuesBack = values->SyncToHost();

    if (!valuesBack.has_value())
    {
        return std::unexpected(valuesBack.error());
    }

    auto gradientsBack = gradients->SyncToHost();

    if (!gradientsBack.has_value())
    {
        return std::unexpected(gradientsBack.error());
    }

    auto valueBoundsBack = valueBounds->SyncToHost();

    if (!valueBoundsBack.has_value())
    {
        return std::unexpected(valueBoundsBack.error());
    }

    auto gradientBoundsBack = gradientBounds->SyncToHost();

    if (!gradientBoundsBack.has_value())
    {
        return std::unexpected(gradientBoundsBack.error());
    }

    Fp32Pair pair;
    pair.values = values->HostView();
    pair.gradients = gradients->HostView();
    pair.valueBounds = valueBounds->HostView();
    pair.gradientBounds = gradientBounds->HostView();
    return pair;
}

struct BoundStatistics {
    std::size_t violations = 0;
    std::size_t boundViolations = 0;
    double worstRatio = 0.0; ///< max |float - reference| / bound.
    double worstBoundOverScale = 0.0; ///< max bound / max(1, |reference|).
    std::size_t worstIndex = 0;
};

// Gates |float component - reference| <= bound for every component and
// reports the tightness statistics; \p boundScale multiplies the bounds
// (1.0 is the real gate, a small factor is the planted too-small control).
BoundStatistics CheckCertifiedBounds(const std::vector<float>& fp32,
                                     const std::vector<double>& reference,
                                     const std::vector<double>& bounds,
                                     double boundScale = 1.0) {
    BoundStatistics stats;
    EXPECT_EQ(fp32.size(), reference.size());
    EXPECT_EQ(bounds.size(), reference.size());

    for (std::size_t i = 0; i < fp32.size(); ++i)
    {
        const double difference = std::abs(static_cast<double>(fp32[i]) - reference[i]);
        const double bound = bounds[i] * boundScale;
        const double scale = std::max(1.0, std::abs(reference[i]));

        if (bounds[i] < 0.0)
        {
            ++stats.boundViolations;
        }

        if (difference > bound || bound <= 0.0)
        {
            if (difference > bound)
            {
                ++stats.violations;
            }
        }

        const double ratio = bound > 0.0 ? difference / bound : 0.0;

        if (ratio > stats.worstRatio)
        {
            stats.worstRatio = ratio;
            stats.worstIndex = i;
        }

        stats.worstBoundOverScale = std::max(stats.worstBoundOverScale, bounds[i] / scale);
    }

    return stats;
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

TEST(AoEvaluatorCudaTest, Fp32H2oValuesAndGradientsStayInsideCertifiedBounds) {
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
    auto points = MakePoints(centres, 2.5, 96);
    points.push_back({3.0, 3.0, 3.0});

    const auto reference = EvaluateBoth(*device, *host, points);
    ASSERT_TRUE(reference.has_value()) << reference.error().message;
    const auto fp32 = DeviceEvaluateF32(*device, host->AOCount(), points);
    ASSERT_TRUE(fp32.has_value()) << fp32.error().message;
    ASSERT_EQ(fp32->values.size(), reference->hostValues.size());
    ASSERT_EQ(fp32->gradients.size(), reference->hostGradients.size());

    const BoundStatistics values =
        CheckCertifiedBounds(fp32->values, reference->hostValues, fp32->valueBounds);
    const BoundStatistics gradients =
        CheckCertifiedBounds(fp32->gradients, reference->hostGradients, fp32->gradientBounds);
    EXPECT_EQ(values.violations, 0u) << "worst index " << values.worstIndex;
    EXPECT_EQ(gradients.violations, 0u) << "worst index " << gradients.worstIndex;
    EXPECT_EQ(values.boundViolations, 0u);
    EXPECT_EQ(gradients.boundViolations, 0u);

    // Planted control: a bound shrunk by 64 must be crossed, so the gate
    // cannot pass on a vacuous bound.
    const BoundStatistics shrunkValues =
        CheckCertifiedBounds(fp32->values, reference->hostValues, fp32->valueBounds, 1.0 / 64.0);
    const BoundStatistics shrunkGradients = CheckCertifiedBounds(
        fp32->gradients, reference->hostGradients, fp32->gradientBounds, 1.0 / 64.0);
    EXPECT_GT(shrunkValues.violations + shrunkGradients.violations, 0u);

    RecordProperty("fp32.values.worst_ratio_to_bound", Scientific(values.worstRatio));
    RecordProperty("fp32.values.worst_bound_over_scale", Scientific(values.worstBoundOverScale));
    RecordProperty("fp32.gradients.worst_ratio_to_bound", Scientific(gradients.worstRatio));
    RecordProperty("fp32.gradients.worst_bound_over_scale",
                   Scientific(gradients.worstBoundOverScale));
}

TEST(AoEvaluatorCudaTest, Fp32ShellKindsStayInsideCertifiedBounds) {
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
    auto points = MakePoints({{0.0, 0.0, 0.0}}, 1.5, 48);
    points.push_back({3.0, 3.0, 3.0});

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
        const auto reference = EvaluateBoth(*device, *host, points);
        ASSERT_TRUE(reference.has_value()) << shellCase.label << ": " << reference.error().message;
        const auto fp32 = DeviceEvaluateF32(*device, host->AOCount(), points);
        ASSERT_TRUE(fp32.has_value()) << shellCase.label << ": " << fp32.error().message;

        const BoundStatistics values =
            CheckCertifiedBounds(fp32->values, reference->hostValues, fp32->valueBounds);
        const BoundStatistics gradients =
            CheckCertifiedBounds(fp32->gradients, reference->hostGradients, fp32->gradientBounds);
        const std::string label(shellCase.label);
        EXPECT_EQ(values.violations, 0u) << label << " worst index " << values.worstIndex;
        EXPECT_EQ(gradients.violations, 0u) << label << " worst index " << gradients.worstIndex;
        RecordProperty(label + ".fp32.values.worst_ratio_to_bound", Scientific(values.worstRatio));
        RecordProperty(label + ".fp32.gradients.worst_ratio_to_bound",
                       Scientific(gradients.worstRatio));
    }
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
