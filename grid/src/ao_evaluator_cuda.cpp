#include "qcx/grid/ao_evaluator_cuda.hpp"

#include "internal/ao_cuda_detail.hpp"
#include "qcx/grid/internal/solid_harmonics.hpp"
#include "qcx/grid/refusals.hpp"
#include "qcx/memory/cuda_allocator_traits.hpp"
#include "qcx/memory/device_buffer.hpp"

#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace qcx::grid {

namespace {

constexpr double kPi = 3.14159265358979323846;

// The host evaluator's radial normalization (ao_evaluator.cpp): unit
// self-overlap for spherical shells, the plain radial factor for Cartesian
// ones. Repeated here so the device evaluator carries the same convention
// without sharing the host's private tables; the parity test pins the two.
double RadialNormalization(int angularMomentum, double exponent, bool solidHarmonic) {
    if (!solidHarmonic)
    {
        return std::pow(2.0 * exponent / kPi, 0.75);
    }

    double doubleFactorial = 1.0;

    for (int k = 3; k <= 2 * angularMomentum - 1; k += 2)
    {
        doubleFactorial *= static_cast<double>(k);
    }

    return std::pow(2.0, angularMomentum + 1.25) *
           std::pow(exponent, 0.5 * angularMomentum + 0.75) /
           std::sqrt(2.0 * std::pow(kPi, 1.5) * doubleFactorial);
}

std::size_t FunctionCount(int angularMomentum, bool isSpherical) {
    if (isSpherical)
    {
        return 2 * static_cast<std::size_t>(angularMomentum) + 1;
    }

    const std::size_t l = static_cast<std::size_t>(angularMomentum);
    return (l + 1) * (l + 2) / 2;
}

// Allocates a device buffer for \p host and uploads it (memory module's
// exclusive allocation site).
template <typename T>
qcx::Result<qcx::memory::DeviceBuffer<T, qcx::backend::CudaTag>> Upload(std::vector<T> host) {
    auto buffer = qcx::memory::DeviceBuffer<T, qcx::backend::CudaTag>::Create(host.size());

    if (!buffer.has_value())
    {
        return std::unexpected(buffer.error());
    }

    buffer->HostView() = std::move(host);
    buffer->MarkHostDirty();
    auto synced = buffer->SyncToDevice();

    if (!synced.has_value())
    {
        return std::unexpected(synced.error());
    }

    return std::move(*buffer);
}

} // namespace

struct AoEvaluatorCuda::State {
    std::size_t aoCount = 0;
    std::vector<ShellRange> shellRanges;
    int shellCount = 0;
    std::optional<qcx::memory::DeviceBuffer<internal::cuda::AoShell, qcx::backend::CudaTag>> shells;
    std::optional<qcx::memory::DeviceBuffer<internal::cuda::AoPrimitive, qcx::backend::CudaTag>>
        primitives;
    std::optional<qcx::memory::DeviceBuffer<internal::cuda::SolidRow, qcx::backend::CudaTag>> rows;
    std::optional<qcx::memory::DeviceBuffer<internal::cuda::SolidTerm, qcx::backend::CudaTag>>
        terms;
};

qcx::Result<AoEvaluatorCuda> AoEvaluatorCuda::Create(const qcx::molecule::Molecule& molecule,
                                                     const qcx::basisset::BasisSet& basis) {
    int deviceCount = 0;
    const cudaError_t probe = cudaGetDeviceCount(&deviceCount);

    if (probe != cudaSuccess)
    {
        return std::unexpected(Error{ErrorCode::kDeviceError,
                                     std::string{"AoEvaluatorCuda: no CUDA device available: "} +
                                         cudaGetErrorString(probe)});
    }

    if (deviceCount == 0)
    {
        return std::unexpected(
            Error{ErrorCode::kDeviceError, "AoEvaluatorCuda: no CUDA device available"});
    }

    std::vector<internal::cuda::AoShell> shells;
    std::vector<internal::cuda::AoPrimitive> primitives;
    std::vector<ShellRange> shellRanges;
    std::size_t aoCount = 0;

    const auto& atoms = molecule.Atoms();
    const auto& coordinates = molecule.CoordinatesBohr();

    for (std::size_t atomIndex = 0; atomIndex < atoms.size(); ++atomIndex)
    {
        const qcx::basisset::ElementBasis* element = basis.Find(atoms[atomIndex].atomicNumber);

        if (element == nullptr)
        {
            return std::unexpected(Error{ErrorCode::kInvalidArgument,
                                         "AoEvaluatorCuda: no basis entry for element Z=" +
                                             std::to_string(atoms[atomIndex].atomicNumber)});
        }

        for (const qcx::basisset::Shell& shell : element->shells)
        {
            if (shell.angularMomentum > internal::kMaxSolidHarmonicL)
            {
                return std::unexpected(qcx::Refuse(
                    refusal::kAoAngularMomentum,
                    "AoEvaluatorCuda: angular momentum " + std::to_string(shell.angularMomentum) +
                        " is not supported (max " + std::to_string(internal::kMaxSolidHarmonicL) +
                        ")"));
            }

            internal::cuda::AoShell data{};
            data.center[0] = coordinates(atomIndex, 0);
            data.center[1] = coordinates(atomIndex, 1);
            data.center[2] = coordinates(atomIndex, 2);
            data.angularMomentum = shell.angularMomentum;
            data.isSpherical = shell.isSpherical ? 1 : 0;
            data.functionCount =
                static_cast<int>(FunctionCount(shell.angularMomentum, shell.isSpherical));
            data.contractionCount = static_cast<int>(shell.coefficients.size());
            data.primitiveCount = static_cast<int>(shell.exponents.size());
            data.aoOffset = aoCount;
            data.primitiveOffset = primitives.size();

            // One contraction per coefficient row; general contractions
            // become consecutive function blocks of the same shell.
            for (const auto& coefficients : shell.coefficients)
            {
                for (std::size_t i = 0; i < shell.exponents.size(); ++i)
                {
                    primitives.push_back(internal::cuda::AoPrimitive{
                        shell.exponents[i],
                        coefficients[i] * RadialNormalization(shell.angularMomentum,
                                                              shell.exponents[i],
                                                              shell.isSpherical)});
                }
            }

            const std::size_t shellFunctions = static_cast<std::size_t>(data.contractionCount) *
                                               static_cast<std::size_t>(data.functionCount);
            aoCount += shellFunctions;
            shellRanges.push_back(ShellRange{data.aoOffset, shellFunctions});
            shells.push_back(data);
        }
    }

    auto state = std::make_unique<State>();
    state->aoCount = aoCount;
    state->shellRanges = std::move(shellRanges);
    state->shellCount = static_cast<int>(shells.size());

    if (!shells.empty())
    {
        std::vector<internal::cuda::SolidRow> rows;
        rows.reserve(internal::kSolidHarmonicRows.size());

        for (const internal::SolidHarmonicRow& row : internal::kSolidHarmonicRows)
        {
            rows.push_back(internal::cuda::SolidRow{row.offset, row.count});
        }

        std::vector<internal::cuda::SolidTerm> terms;
        terms.reserve(internal::kSolidHarmonicTerms.size());

        for (const internal::SolidHarmonicTerm& term : internal::kSolidHarmonicTerms)
        {
            terms.push_back(internal::cuda::SolidTerm{term.coefficient, term.ix, term.iy, term.iz});
        }

        auto deviceShells = Upload(std::move(shells));

        if (!deviceShells.has_value())
        {
            return std::unexpected(deviceShells.error());
        }

        auto devicePrimitives = Upload(std::move(primitives));

        if (!devicePrimitives.has_value())
        {
            return std::unexpected(devicePrimitives.error());
        }

        auto deviceRows = Upload(std::move(rows));

        if (!deviceRows.has_value())
        {
            return std::unexpected(deviceRows.error());
        }

        auto deviceTerms = Upload(std::move(terms));

        if (!deviceTerms.has_value())
        {
            return std::unexpected(deviceTerms.error());
        }

        state->shells.emplace(std::move(*deviceShells));
        state->primitives.emplace(std::move(*devicePrimitives));
        state->rows.emplace(std::move(*deviceRows));
        state->terms.emplace(std::move(*deviceTerms));
    }

    return AoEvaluatorCuda{std::move(state)};
}

AoEvaluatorCuda::AoEvaluatorCuda(std::unique_ptr<State> state) noexcept :
    _state(std::move(state)) {}

AoEvaluatorCuda::AoEvaluatorCuda(AoEvaluatorCuda&& other) noexcept = default;

AoEvaluatorCuda& AoEvaluatorCuda::operator=(AoEvaluatorCuda&& other) noexcept = default;

AoEvaluatorCuda::~AoEvaluatorCuda() = default;

std::size_t AoEvaluatorCuda::AOCount() const noexcept {
    return _state != nullptr ? _state->aoCount : 0;
}

std::span<const ShellRange> AoEvaluatorCuda::ShellRanges() const noexcept {
    if (_state == nullptr)
    {
        return {};
    }

    return _state->shellRanges;
}

qcx::Result<void> AoEvaluatorCuda::EvaluateGradientsDevice(const double* devicePointsBohr,
                                                           std::size_t pointCount,
                                                           double* deviceValues,
                                                           double* deviceGradients,
                                                           void* stream) const {
    if (_state == nullptr)
    {
        return std::unexpected(
            Error{ErrorCode::kInvalidArgument, "AoEvaluatorCuda: the evaluator is not created"});
    }

    if (pointCount == 0 || _state->aoCount == 0 || _state->shellCount == 0)
    {
        return {};
    }

    if (devicePointsBohr == nullptr || deviceValues == nullptr || deviceGradients == nullptr)
    {
        return std::unexpected(
            Error{ErrorCode::kInvalidArgument,
                  "AoEvaluatorCuda: a null device buffer was given for a non-empty batch"});
    }

    const int code = internal::cuda::LaunchEvaluateGradients(
        static_cast<const internal::cuda::AoShell*>(_state->shells->DeviceHandle().Raw()),
        _state->shellCount,
        static_cast<const internal::cuda::AoPrimitive*>(_state->primitives->DeviceHandle().Raw()),
        static_cast<const internal::cuda::SolidRow*>(_state->rows->DeviceHandle().Raw()),
        static_cast<const internal::cuda::SolidTerm*>(_state->terms->DeviceHandle().Raw()),
        devicePointsBohr,
        pointCount,
        _state->aoCount,
        deviceValues,
        deviceGradients,
        stream);

    if (code != static_cast<int>(cudaSuccess))
    {
        return std::unexpected(Error{ErrorCode::kDeviceError,
                                     std::string{"AoEvaluatorCuda: kernel launch failed: "} +
                                         cudaGetErrorString(static_cast<cudaError_t>(code))});
    }

    return {};
}

qcx::Result<void> AoEvaluatorCuda::EvaluateGradientsDeviceF32(const double* devicePointsBohr,
                                                              std::size_t pointCount,
                                                              float* deviceValues,
                                                              float* deviceGradients,
                                                              double* deviceValueBounds,
                                                              double* deviceGradientBounds,
                                                              void* stream) const {
    if (_state == nullptr)
    {
        return std::unexpected(
            Error{ErrorCode::kInvalidArgument, "AoEvaluatorCuda: the evaluator is not created"});
    }

    if (pointCount == 0 || _state->aoCount == 0 || _state->shellCount == 0)
    {
        return {};
    }

    if (devicePointsBohr == nullptr || deviceValues == nullptr || deviceGradients == nullptr ||
        deviceValueBounds == nullptr || deviceGradientBounds == nullptr)
    {
        return std::unexpected(
            Error{ErrorCode::kInvalidArgument,
                  "AoEvaluatorCuda: a null device buffer was given for a non-empty batch"});
    }

    const int code = internal::cuda::LaunchEvaluateGradientsF32(
        static_cast<const internal::cuda::AoShell*>(_state->shells->DeviceHandle().Raw()),
        _state->shellCount,
        static_cast<const internal::cuda::AoPrimitive*>(_state->primitives->DeviceHandle().Raw()),
        static_cast<const internal::cuda::SolidRow*>(_state->rows->DeviceHandle().Raw()),
        static_cast<const internal::cuda::SolidTerm*>(_state->terms->DeviceHandle().Raw()),
        devicePointsBohr,
        pointCount,
        _state->aoCount,
        deviceValues,
        deviceGradients,
        deviceValueBounds,
        deviceGradientBounds,
        stream);

    if (code != static_cast<int>(cudaSuccess))
    {
        return std::unexpected(Error{ErrorCode::kDeviceError,
                                     std::string{"AoEvaluatorCuda: kernel launch failed: "} +
                                         cudaGetErrorString(static_cast<cudaError_t>(code))});
    }

    return {};
}

} // namespace qcx::grid
