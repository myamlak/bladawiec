#pragma once

// Plain-data tables and the launcher shared between the host side of the
// device AO evaluator (ao_evaluator_cuda.cpp) and its CUDA translation unit
// (ao_evaluator_cuda.cu). The header is CUDA-safe C++20 and includes no qcx
// header, so the nvcc TU stays free of the C++23 host surface.

#include <cstddef>
#include <cstdint>

namespace qcx::grid::internal::cuda {

/// One contracted Gaussian primitive. The radial normalization is folded into
/// the weight so the kernel multiplies one number per primitive.
struct AoPrimitive {
    double exponent;
    double weight;
};

/// One basis shell in the flattened device table. Contraction row c owns the
/// primitives at primitiveOffset + c * primitiveCount .. + primitiveCount and
/// the AO slots at aoOffset + c * functionCount .. + functionCount.
struct AoShell {
    double center[3];
    std::size_t aoOffset;
    std::size_t primitiveOffset;
    int angularMomentum;
    int functionCount;
    int contractionCount;
    int primitiveCount;
    int isSpherical;
};

/// Device copy of internal::SolidHarmonicRow (same fields and meaning).
struct SolidRow {
    std::uint32_t offset;
    std::uint8_t count;
};

/// Device copy of internal::SolidHarmonicTerm (same fields and meaning).
struct SolidTerm {
    double coefficient;
    std::uint8_t ix;
    std::uint8_t iy;
    std::uint8_t iz;
};

/// Launches the values-and-gradients kernel over a batch of device points.
///
/// All pointers are device pointers, except \p stream, which is an opaque
/// cudaStream_t (nullptr = the default stream). The output layout is
/// point-major: values[i * aoCount + mu] and
/// gradients[(i * aoCount + mu) * 3 + c] for point i, AO mu, axis c.
/// \param shells The flattened shell table.
/// \param shellCount Number of shells.
/// \param primitives The flattened primitive table.
/// \param rows The solid-harmonic row table.
/// \param terms The solid-harmonic term table.
/// \param points pointCount points, three coordinates each (Bohr).
/// \param pointCount Number of points in the batch.
/// \param aoCount Number of AO functions.
/// \param values Output values, pointCount * aoCount entries.
/// \param gradients Output gradients, pointCount * aoCount * 3 entries.
/// \param stream The stream to launch on.
/// \returns cudaSuccess as int, or the CUDA error code of the launch.
int LaunchEvaluateGradients(const AoShell* shells,
                            int shellCount,
                            const AoPrimitive* primitives,
                            const SolidRow* rows,
                            const SolidTerm* terms,
                            const double* points,
                            std::size_t pointCount,
                            std::size_t aoCount,
                            double* values,
                            double* gradients,
                            void* stream) noexcept;

/// Launches the single-precision values-and-gradients kernel together with
/// the certified per-component absolute error bounds.
///
/// Same tables and point layout as LaunchEvaluateGradients; \p values and
/// \p gradients are float arrays of the same shapes as the double lane, and
/// \p valueBounds (pointCount * aoCount doubles) and \p gradientBounds
/// (pointCount * aoCount * 3 doubles) receive, per component, an upper bound
/// on |computed float value - exact value at the double-precision point|.
/// \param shells The flattened shell table.
/// \param shellCount Number of shells.
/// \param primitives The flattened primitive table.
/// \param rows The solid-harmonic row table.
/// \param terms The solid-harmonic term table.
/// \param points pointCount points, three coordinates each (Bohr, double).
/// \param pointCount Number of points in the batch.
/// \param aoCount Number of AO functions.
/// \param values Output values, pointCount * aoCount floats.
/// \param gradients Output gradients, pointCount * aoCount * 3 floats.
/// \param valueBounds Output value bounds, pointCount * aoCount doubles.
/// \param gradientBounds Output gradient bounds, pointCount * aoCount * 3 doubles.
/// \param stream The stream to launch on.
/// \returns cudaSuccess as int, or the CUDA error code of the launch.
int LaunchEvaluateGradientsF32(const AoShell* shells,
                               int shellCount,
                               const AoPrimitive* primitives,
                               const SolidRow* rows,
                               const SolidTerm* terms,
                               const double* points,
                               std::size_t pointCount,
                               std::size_t aoCount,
                               float* values,
                               float* gradients,
                               double* valueBounds,
                               double* gradientBounds,
                               void* stream) noexcept;

} // namespace qcx::grid::internal::cuda
