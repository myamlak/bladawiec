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

} // namespace qcx::grid::internal::cuda
