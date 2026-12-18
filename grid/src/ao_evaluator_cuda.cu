// The device AO evaluator's kernel: values and first derivatives of every
// contracted Gaussian AO at a batch of grid points.
//
// One thread block per point; the block's threads walk the shells with a
// grid-stride loop. A thread computes the shell's angular factors (solid
// harmonics or Cartesian monomials) and their first derivatives once, then
// each contraction row's radial factor and its derivative from the shared
// primitives, and writes the products to the point-major output layout the
// host header documents. The arithmetic is the host evaluator's
// (grid/src/ao_evaluator.cpp): same solid-harmonic rows, same radial
// normalization folded into the weights, same product rule
//     grad phi = R grad S + S grad R,   grad R = -2 sum_i w_i zeta_i
//                                          exp(-zeta_i r^2) Delta.
// C++20 and this file's include list only: the host side owns the qcx
// headers.

#include "internal/ao_cuda_detail.hpp"

#include <cmath>
#include <cstddef>
#include <cuda_runtime.h>

namespace qcx::grid::internal::cuda {
namespace {

constexpr int kMaxSolidHarmonicL = 6;
constexpr int kMaxFunctions = 28; ///< Cartesian l = 6 count: (6+1)(6+2)/2.
constexpr int kRowSlotsPerL = 13; ///< internal::kSolidHarmonicRowSlotsPerL.

// Fills one shell's angular factors and their first derivatives: \p values
// holds functionCount entries, \p gradients 3 * functionCount entries
// (function-major: x, y, z per function).
__device__ void EvaluateAngular(double x,
                                double y,
                                double z,
                                int l,
                                bool spherical,
                                const SolidRow* rows,
                                const SolidTerm* terms,
                                double* values,
                                double* gradients) {
    double powX[kMaxSolidHarmonicL + 1];
    double powY[kMaxSolidHarmonicL + 1];
    double powZ[kMaxSolidHarmonicL + 1];
    powX[0] = 1.0;
    powY[0] = 1.0;
    powZ[0] = 1.0;

    for (int n = 1; n <= l; ++n)
    {
        powX[n] = powX[n - 1] * x;
        powY[n] = powY[n - 1] * y;
        powZ[n] = powZ[n - 1] * z;
    }

    if (!spherical)
    {
        // Cartesian monomials x^a y^b z^c, a descending then b descending.
        int index = 0;

        for (int a = l; a >= 0; --a)
        {
            for (int b = l - a; b >= 0; --b)
            {
                const int c = l - a - b;
                values[index] = powX[a] * powY[b] * powZ[c];
                gradients[3 * index + 0] =
                    a > 0 ? static_cast<double>(a) * powX[a - 1] * powY[b] * powZ[c] : 0.0;
                gradients[3 * index + 1] =
                    b > 0 ? static_cast<double>(b) * powX[a] * powY[b - 1] * powZ[c] : 0.0;
                gradients[3 * index + 2] =
                    c > 0 ? static_cast<double>(c) * powX[a] * powY[b] * powZ[c - 1] : 0.0;
                ++index;
            }
        }

        return;
    }

    const int count = 2 * l + 1;

    for (int m = 0; m < count; ++m)
    {
        const SolidRow& row = rows[static_cast<std::size_t>(l) * kRowSlotsPerL + m];
        double value = 0.0;
        double gx = 0.0;
        double gy = 0.0;
        double gz = 0.0;

        for (int i = 0; i < static_cast<int>(row.count); ++i)
        {
            const SolidTerm& term = terms[row.offset + static_cast<std::uint32_t>(i)];
            const int ix = static_cast<int>(term.ix);
            const int iy = static_cast<int>(term.iy);
            const int iz = static_cast<int>(term.iz);
            value += term.coefficient * powX[ix] * powY[iy] * powZ[iz];

            if (ix > 0)
            {
                gx +=
                    term.coefficient * static_cast<double>(ix) * powX[ix - 1] * powY[iy] * powZ[iz];
            }

            if (iy > 0)
            {
                gy +=
                    term.coefficient * static_cast<double>(iy) * powX[ix] * powY[iy - 1] * powZ[iz];
            }

            if (iz > 0)
            {
                gz +=
                    term.coefficient * static_cast<double>(iz) * powX[ix] * powY[iy] * powZ[iz - 1];
            }
        }

        values[m] = value;
        gradients[3 * m + 0] = gx;
        gradients[3 * m + 1] = gy;
        gradients[3 * m + 2] = gz;
    }
}

__global__ void EvaluateGradientsKernel(const AoShell* shells,
                                        int shellCount,
                                        const AoPrimitive* primitives,
                                        const SolidRow* rows,
                                        const SolidTerm* terms,
                                        const double* points,
                                        std::size_t pointCount,
                                        std::size_t aoCount,
                                        double* values,
                                        double* gradients) {
    const std::size_t point = static_cast<std::size_t>(blockIdx.x);

    if (point >= pointCount)
    {
        return;
    }

    const double px = points[3 * point + 0];
    const double py = points[3 * point + 1];
    const double pz = points[3 * point + 2];

    for (int s = static_cast<int>(threadIdx.x); s < shellCount; s += static_cast<int>(blockDim.x))
    {
        const AoShell& shell = shells[s];
        const double dx = px - shell.center[0];
        const double dy = py - shell.center[1];
        const double dz = pz - shell.center[2];
        const double r2 = dx * dx + dy * dy + dz * dz;

        double angular[kMaxFunctions];
        double angularGradients[3 * kMaxFunctions];
        EvaluateAngular(dx,
                        dy,
                        dz,
                        shell.angularMomentum,
                        shell.isSpherical != 0,
                        rows,
                        terms,
                        angular,
                        angularGradients);

        for (int c = 0; c < shell.contractionCount; ++c)
        {
            const std::size_t base =
                shell.primitiveOffset + static_cast<std::size_t>(c) * shell.primitiveCount;
            double radial = 0.0;
            double gradientX = 0.0;
            double gradientY = 0.0;
            double gradientZ = 0.0;

            for (int i = 0; i < shell.primitiveCount; ++i)
            {
                const AoPrimitive& primitive = primitives[base + i];
                const double factor = primitive.weight * exp(-primitive.exponent * r2);
                const double twoZeta = 2.0 * primitive.exponent;
                radial += factor;
                gradientX += -twoZeta * dx * factor;
                gradientY += -twoZeta * dy * factor;
                gradientZ += -twoZeta * dz * factor;
            }

            const std::size_t block =
                shell.aoOffset + static_cast<std::size_t>(c) * shell.functionCount;

            for (int i = 0; i < shell.functionCount; ++i)
            {
                const double angularValue = angular[i];
                const std::size_t ao = point * aoCount + block + static_cast<std::size_t>(i);
                values[ao] = angularValue * radial;
                gradients[3 * ao + 0] =
                    radial * angularGradients[3 * i + 0] + angularValue * gradientX;
                gradients[3 * ao + 1] =
                    radial * angularGradients[3 * i + 1] + angularValue * gradientY;
                gradients[3 * ao + 2] =
                    radial * angularGradients[3 * i + 2] + angularValue * gradientZ;
            }
        }
    }
}

} // namespace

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
                            void* stream) noexcept {
    if (pointCount == 0 || shellCount <= 0 || aoCount == 0)
    {
        return static_cast<int>(cudaSuccess);
    }

    const int blockThreads = shellCount < 256 ? ((shellCount + 31) / 32) * 32 : 256;
    const dim3 grid(static_cast<unsigned int>(pointCount));
    const dim3 block(static_cast<unsigned int>(blockThreads));
    EvaluateGradientsKernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(shells,
                                                                                   shellCount,
                                                                                   primitives,
                                                                                   rows,
                                                                                   terms,
                                                                                   points,
                                                                                   pointCount,
                                                                                   aoCount,
                                                                                   values,
                                                                                   gradients);
    return static_cast<int>(cudaGetLastError());
}

// ---- single-precision lane with certified bounds -------------------------
//
// Rounding model: IEEE binary32 round-to-nearest with unit roundoff
// u = 2^-24. Every operation in the float kernel contributes at most a
// factor (1 + u) (a fused multiply-add adds one rounding instead of two, so
// the per-operation count below is an upper bound for both codes); expf is
// assumed within 8u relative error (CUDA documents a few ulp, far below
// this). The point coordinates and centres are doubles; the delta is formed
// in double and converted once to float, which changes it by at most u per
// axis, and the squared radius is formed in float, which adds at most a few
// more u. Each bound is the sum over terms of their magnitude times an
// operation-count factor, and the final bound carries a factor 2 margin for
// the cross terms and the small double-side slack. Bounds are absolute
// errors against the exact value at the double-precision point.

namespace {

constexpr double kUnitRoundoff = 5.9604644775390625e-08; // 2^-24.
constexpr double kExpFloor = 2.0e-38; // covers the expf underflow region.

// Fills the float angular values and gradients and their absolute error
// bounds for one shell at the float-rounded delta (xf, yf, zf).
__device__ void EvaluateAngularF32(float xf,
                                   float yf,
                                   float zf,
                                   int l,
                                   bool spherical,
                                   const SolidRow* rows,
                                   const SolidTerm* terms,
                                   float* values,
                                   float* gradients,
                                   double* valueBounds,
                                   double* gradientBounds) {
    float powX[kMaxSolidHarmonicL + 1];
    float powY[kMaxSolidHarmonicL + 1];
    float powZ[kMaxSolidHarmonicL + 1];
    powX[0] = 1.0f;
    powY[0] = 1.0f;
    powZ[0] = 1.0f;

    for (int n = 1; n <= l; ++n)
    {
        powX[n] = powX[n - 1] * xf;
        powY[n] = powY[n - 1] * yf;
        powZ[n] = powZ[n - 1] * zf;
    }

    double absPowX[kMaxSolidHarmonicL + 1];
    double absPowY[kMaxSolidHarmonicL + 1];
    double absPowZ[kMaxSolidHarmonicL + 1];
    const double ax = fabs(static_cast<double>(xf));
    const double ay = fabs(static_cast<double>(yf));
    const double az = fabs(static_cast<double>(zf));
    absPowX[0] = 1.0;
    absPowY[0] = 1.0;
    absPowZ[0] = 1.0;

    for (int n = 1; n <= l; ++n)
    {
        absPowX[n] = absPowX[n - 1] * ax;
        absPowY[n] = absPowY[n - 1] * ay;
        absPowZ[n] = absPowZ[n - 1] * az;
    }

    const double u = kUnitRoundoff;

    if (!spherical)
    {
        int index = 0;

        for (int a = l; a >= 0; --a)
        {
            for (int b = l - a; b >= 0; --b)
            {
                const int c = l - a - b;
                values[index] = powX[a] * powY[b] * powZ[c];
                gradients[3 * index + 0] =
                    a > 0 ? static_cast<float>(a) * powX[a - 1] * powY[b] * powZ[c] : 0.0f;
                gradients[3 * index + 1] =
                    b > 0 ? static_cast<float>(b) * powX[a] * powY[b - 1] * powZ[c] : 0.0f;
                gradients[3 * index + 2] =
                    c > 0 ? static_cast<float>(c) * powX[a] * powY[b] * powZ[c - 1] : 0.0f;

                // Power products: up to l multiplications plus the delta
                // perturbation; a 4l + 8 operation factor plus the 2x margin.
                const double eta = (4.0 * l + 8.0) * u;
                const double magnitude = absPowX[a] * absPowY[b] * absPowZ[c];
                valueBounds[index] = 2.0 * magnitude * eta;
                gradientBounds[3 * index + 0] =
                    (a > 0 ? 2.0 * static_cast<double>(a) * absPowX[a - 1] * absPowY[b] *
                                 absPowZ[c] * eta
                           : 0.0);
                gradientBounds[3 * index + 1] = (b > 0 ? 2.0 * static_cast<double>(b) * absPowX[a] *
                                                             absPowY[b - 1] * absPowZ[c] * eta
                                                       : 0.0);
                gradientBounds[3 * index + 2] = (c > 0 ? 2.0 * static_cast<double>(c) * absPowX[a] *
                                                             absPowY[b] * absPowZ[c - 1] * eta
                                                       : 0.0);
                ++index;
            }
        }

        return;
    }

    const int count = 2 * l + 1;

    for (int m = 0; m < count; ++m)
    {
        const SolidRow& row = rows[static_cast<std::size_t>(l) * kRowSlotsPerL + m];
        float value = 0.0f;
        float gx = 0.0f;
        float gy = 0.0f;
        float gz = 0.0f;
        double magnitude = 0.0;
        double magnitudeGx = 0.0;
        double magnitudeGy = 0.0;
        double magnitudeGz = 0.0;

        for (int i = 0; i < static_cast<int>(row.count); ++i)
        {
            const SolidTerm& term = terms[row.offset + static_cast<std::uint32_t>(i)];
            const int ix = static_cast<int>(term.ix);
            const int iy = static_cast<int>(term.iy);
            const int iz = static_cast<int>(term.iz);
            const float coefficient = static_cast<float>(term.coefficient);
            value += coefficient * powX[ix] * powY[iy] * powZ[iz];

            if (ix > 0)
            {
                gx += coefficient * static_cast<float>(ix) * powX[ix - 1] * powY[iy] * powZ[iz];
            }

            if (iy > 0)
            {
                gy += coefficient * static_cast<float>(iy) * powX[ix] * powY[iy - 1] * powZ[iz];
            }

            if (iz > 0)
            {
                gz += coefficient * static_cast<float>(iz) * powX[ix] * powY[iy] * powZ[iz - 1];
            }

            const double absCoefficient = fabs(term.coefficient);
            magnitude += absCoefficient * absPowX[ix] * absPowY[iy] * absPowZ[iz];

            if (ix > 0)
            {
                magnitudeGx += absCoefficient * static_cast<double>(ix) * absPowX[ix - 1] *
                               absPowY[iy] * absPowZ[iz];
            }

            if (iy > 0)
            {
                magnitudeGy += absCoefficient * static_cast<double>(iy) * absPowX[ix] *
                               absPowY[iy - 1] * absPowZ[iz];
            }

            if (iz > 0)
            {
                magnitudeGz += absCoefficient * static_cast<double>(iz) * absPowX[ix] *
                               absPowY[iy] * absPowZ[iz - 1];
            }
        }

        // Per-term: powers (l multiplications), coefficient rounding (u),
        // the term product and sum, the coordinate perturbation and the
        // term count; 4l + 16 + row.count covers them, then the 2x margin.
        const double eta = (4.0 * l + 16.0 + static_cast<double>(row.count)) * u;
        values[m] = value;
        gradients[3 * m + 0] = gx;
        gradients[3 * m + 1] = gy;
        gradients[3 * m + 2] = gz;
        valueBounds[m] = 2.0 * magnitude * eta;
        gradientBounds[3 * m + 0] = 2.0 * magnitudeGx * eta;
        gradientBounds[3 * m + 1] = 2.0 * magnitudeGy * eta;
        gradientBounds[3 * m + 2] = 2.0 * magnitudeGz * eta;
    }
}

__global__ void EvaluateGradientsF32Kernel(const AoShell* shells,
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
                                           double* gradientBounds) {
    const std::size_t point = static_cast<std::size_t>(blockIdx.x);

    if (point >= pointCount)
    {
        return;
    }

    const double px = points[3 * point + 0];
    const double py = points[3 * point + 1];
    const double pz = points[3 * point + 2];
    const double u = kUnitRoundoff;

    for (int s = static_cast<int>(threadIdx.x); s < shellCount; s += static_cast<int>(blockDim.x))
    {
        const AoShell& shell = shells[s];
        const float xf = static_cast<float>(px - shell.center[0]);
        const float yf = static_cast<float>(py - shell.center[1]);
        const float zf = static_cast<float>(pz - shell.center[2]);
        const float r2f = xf * xf + yf * yf + zf * zf;

        float angular[kMaxFunctions];
        float angularGradients[3 * kMaxFunctions];
        double angularBounds[kMaxFunctions];
        double angularGradientBounds[3 * kMaxFunctions];
        EvaluateAngularF32(xf,
                           yf,
                           zf,
                           shell.angularMomentum,
                           shell.isSpherical != 0,
                           rows,
                           terms,
                           angular,
                           angularGradients,
                           angularBounds,
                           angularGradientBounds);

        for (int c = 0; c < shell.contractionCount; ++c)
        {
            const std::size_t base =
                shell.primitiveOffset + static_cast<std::size_t>(c) * shell.primitiveCount;
            const int primitiveCount = shell.primitiveCount;
            float radial = 0.0f;
            float gradientX = 0.0f;
            float gradientY = 0.0f;
            float gradientZ = 0.0f;
            double boundRadial = 0.0;
            double boundGradientX = 0.0;
            double boundGradientY = 0.0;
            double boundGradientZ = 0.0;

            for (int i = 0; i < primitiveCount; ++i)
            {
                const AoPrimitive& primitive = primitives[base + i];
                const float zeta = static_cast<float>(primitive.exponent);
                const float weight = static_cast<float>(primitive.weight);
                const float exponentArgument = -zeta * r2f;
                const float exponential = expf(exponentArgument);
                const float factor = weight * exponential;
                const float twoZeta = 2.0f * zeta;
                radial += factor;
                gradientX += -twoZeta * xf * factor;
                gradientY += -twoZeta * yf * factor;
                gradientZ += -twoZeta * zf * factor;

                // Factor rounding (zeta, weight), the squared-radius and
                // exponent-argument roundings, expf's own error, the product
                // and the sum over primitives.
                const double magnitude =
                    fabs(static_cast<double>(weight)) * static_cast<double>(exponential);
                const double absArgument = fabs(static_cast<double>(exponentArgument));
                const double eta =
                    8.0 * u + 20.0 * absArgument * u + (16.0 + 4.0 * primitiveCount) * u;
                const double floor = fabs(primitive.weight) * kExpFloor;
                const double gradEta = eta + 6.0 * u;
                const double twoZetaAbs = 2.0 * fabs(static_cast<double>(zeta));
                boundRadial += magnitude * eta + floor;
                boundGradientX +=
                    twoZetaAbs * fabs(static_cast<double>(xf)) * (magnitude * gradEta + floor);
                boundGradientY +=
                    twoZetaAbs * fabs(static_cast<double>(yf)) * (magnitude * gradEta + floor);
                boundGradientZ +=
                    twoZetaAbs * fabs(static_cast<double>(zf)) * (magnitude * gradEta + floor);
            }

            const std::size_t block =
                shell.aoOffset + static_cast<std::size_t>(c) * shell.functionCount;

            for (int i = 0; i < shell.functionCount; ++i)
            {
                const float angularValue = angular[i];
                const float angularGradientX = angularGradients[3 * i + 0];
                const float angularGradientY = angularGradients[3 * i + 1];
                const float angularGradientZ = angularGradients[3 * i + 2];
                const std::size_t ao = point * aoCount + block + static_cast<std::size_t>(i);
                const float value = angularValue * radial;
                const float gx = radial * angularGradientX + angularValue * gradientX;
                const float gy = radial * angularGradientY + angularValue * gradientY;
                const float gz = radial * angularGradientZ + angularValue * gradientZ;
                values[ao] = value;
                gradients[3 * ao + 0] = gx;
                gradients[3 * ao + 1] = gy;
                gradients[3 * ao + 2] = gz;

                const double angularBound = angularBounds[i];
                const double radialTerm = fabs(static_cast<double>(radial));
                const double valueMagnitude = radialTerm * fabs(static_cast<double>(angularValue));
                valueBounds[ao] = 2.0 * (radialTerm * angularBound +
                                         fabs(static_cast<double>(angularValue)) * boundRadial +
                                         angularBound * boundRadial + 4.0 * u * valueMagnitude);

                const auto gradientBound = [&](float angularGradient,
                                               int axisIndex,
                                               float radialGradient,
                                               double boundRadialGradient) {
                    const double angularGradientBound = angularGradientBounds[3 * i + axisIndex];
                    const double angularGradientTerm = fabs(static_cast<double>(angularGradient));
                    const double radialGradientTerm = fabs(static_cast<double>(radialGradient));
                    const double scale =
                        radialTerm * angularGradientTerm +
                        fabs(static_cast<double>(angularValue)) * radialGradientTerm;
                    return 2.0 *
                           (radialTerm * angularGradientBound + angularGradientTerm * boundRadial +
                            angularGradientBound * boundRadial +
                            fabs(static_cast<double>(angularValue)) * boundRadialGradient +
                            radialGradientTerm * angularBound + angularBound * boundRadialGradient +
                            4.0 * u * scale);
                };

                gradientBounds[3 * ao + 0] =
                    gradientBound(angularGradientX, 0, gradientX, boundGradientX);
                gradientBounds[3 * ao + 1] =
                    gradientBound(angularGradientY, 1, gradientY, boundGradientY);
                gradientBounds[3 * ao + 2] =
                    gradientBound(angularGradientZ, 2, gradientZ, boundGradientZ);
            }
        }
    }
}

} // namespace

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
                               void* stream) noexcept {
    if (pointCount == 0 || shellCount <= 0 || aoCount == 0)
    {
        return static_cast<int>(cudaSuccess);
    }

    const int blockThreads = shellCount < 256 ? ((shellCount + 31) / 32) * 32 : 256;
    const dim3 grid(static_cast<unsigned int>(pointCount));
    const dim3 block(static_cast<unsigned int>(blockThreads));
    EvaluateGradientsF32Kernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        shells,
        shellCount,
        primitives,
        rows,
        terms,
        points,
        pointCount,
        aoCount,
        values,
        gradients,
        valueBounds,
        gradientBounds);
    return static_cast<int>(cudaGetLastError());
}

} // namespace qcx::grid::internal::cuda
