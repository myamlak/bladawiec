// The device XC kernels around the AO evaluator: the per-point collinear
// density contraction and the XC potential accumulation.
//
// Both kernels are the host XcGridEngine arithmetic moved to the device:
// ContractXcDensitiesKernel evaluates, per point, the factorised density
// contraction of ContractSpinDensity (one thread block per point, one
// thread per AO row, block reduction of the five per-spin scalars);
// AccumulateXcPotentialKernel adds, per point, the rank-1 plus rank-3
// potential terms of AccumulatePotential into the device matrices with
// double atomic additions. The layouts are those the public header
// (qcx/grid/xc_device_kernels.hpp) documents.
//
// C++20 and this file's include list only: the host wrappers own the qcx
// headers and the error mapping.

#include "internal/xc_device_cuda_detail.hpp"

#include <cstddef>
#include <cuda_runtime.h>

namespace qcx::grid::internal::cuda {
namespace {

constexpr int kBlockThreads = 128;

__global__ void ContractXcDensitiesKernel(const double* values,
                                          const double* gradients,
                                          const double* densityAlpha,
                                          const double* densityBeta,
                                          std::size_t pointCount,
                                          std::size_t aoCount,
                                          double* rhoAlpha,
                                          double* rhoBeta,
                                          double* sigmaAa,
                                          double* sigmaAb,
                                          double* sigmaBb,
                                          double* tauAlpha,
                                          double* tauBeta,
                                          double* gradientAlpha,
                                          double* gradientBeta) {
    const std::size_t point = static_cast<std::size_t>(blockIdx.x);

    if (point >= pointCount)
    {
        return;
    }

    __shared__ double reduce[5 * kBlockThreads];
    const int thread = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    const double* valuesPoint = values + point * aoCount;
    const double* gradientsPoint = gradients + point * 3 * aoCount;
    double spinValues[2][5] = {};

    for (int spin = 0; spin < 2; ++spin)
    {
        const double* density = spin == 0 ? densityAlpha : densityBeta;
        double rhoPartial = 0.0;
        double gxPartial = 0.0;
        double gyPartial = 0.0;
        double gzPartial = 0.0;
        double tauPartial = 0.0;

        for (std::size_t mu = static_cast<std::size_t>(thread); mu < aoCount;
             mu += static_cast<std::size_t>(threads))
        {
            const double* row = density + mu * aoCount;
            double densityPhi = 0.0;
            double densityGx = 0.0;
            double densityGy = 0.0;
            double densityGz = 0.0;

            for (std::size_t nu = 0; nu < aoCount; ++nu)
            {
                const double d = row[nu];
                densityPhi += d * valuesPoint[nu];
                densityGx += d * gradientsPoint[3 * nu + 0];
                densityGy += d * gradientsPoint[3 * nu + 1];
                densityGz += d * gradientsPoint[3 * nu + 2];
            }

            const double phi = valuesPoint[mu];
            const double gx = gradientsPoint[3 * mu + 0];
            const double gy = gradientsPoint[3 * mu + 1];
            const double gz = gradientsPoint[3 * mu + 2];
            rhoPartial += phi * densityPhi;
            gxPartial += gx * densityPhi + phi * densityGx;
            gyPartial += gy * densityPhi + phi * densityGy;
            gzPartial += gz * densityPhi + phi * densityGz;
            tauPartial += gx * densityGx + gy * densityGy + gz * densityGz;
        }

        reduce[0 * kBlockThreads + thread] = rhoPartial;
        reduce[1 * kBlockThreads + thread] = gxPartial;
        reduce[2 * kBlockThreads + thread] = gyPartial;
        reduce[3 * kBlockThreads + thread] = gzPartial;
        reduce[4 * kBlockThreads + thread] = tauPartial;
        __syncthreads();

        if (thread == 0)
        {
            double sums[5] = {0.0, 0.0, 0.0, 0.0, 0.0};

            for (int t = 0; t < threads; ++t)
            {
                for (int k = 0; k < 5; ++k)
                {
                    sums[k] += reduce[k * kBlockThreads + t];
                }
            }

            spinValues[spin][0] = sums[0];
            spinValues[spin][1] = sums[1];
            spinValues[spin][2] = sums[2];
            spinValues[spin][3] = sums[3];
            spinValues[spin][4] = 0.5 * sums[4];
        }

        __syncthreads();
    }

    if (thread == 0)
    {
        rhoAlpha[point] = spinValues[0][0];
        rhoBeta[point] = spinValues[1][0];
        gradientAlpha[3 * point + 0] = spinValues[0][1];
        gradientAlpha[3 * point + 1] = spinValues[0][2];
        gradientAlpha[3 * point + 2] = spinValues[0][3];
        gradientBeta[3 * point + 0] = spinValues[1][1];
        gradientBeta[3 * point + 1] = spinValues[1][2];
        gradientBeta[3 * point + 2] = spinValues[1][3];
        tauAlpha[point] = spinValues[0][4];
        tauBeta[point] = spinValues[1][4];
        sigmaAa[point] = spinValues[0][1] * spinValues[0][1] + spinValues[0][2] * spinValues[0][2] +
                         spinValues[0][3] * spinValues[0][3];
        sigmaAb[point] = spinValues[0][1] * spinValues[1][1] + spinValues[0][2] * spinValues[1][2] +
                         spinValues[0][3] * spinValues[1][3];
        sigmaBb[point] = spinValues[1][1] * spinValues[1][1] + spinValues[1][2] * spinValues[1][2] +
                         spinValues[1][3] * spinValues[1][3];
    }
}

__global__ void AccumulateXcPotentialKernel(const double* values,
                                            const double* gradients,
                                            const double* gradientAlpha,
                                            const double* gradientBeta,
                                            const double* vrhoAlpha,
                                            const double* vrhoBeta,
                                            const double* vsigmaAa,
                                            const double* vsigmaAb,
                                            const double* vsigmaBb,
                                            const double* vtauAlpha,
                                            const double* vtauBeta,
                                            const double* weights,
                                            std::size_t pointCount,
                                            std::size_t aoCount,
                                            double* potentialAlpha,
                                            double* potentialBeta) {
    const std::size_t point = static_cast<std::size_t>(blockIdx.x);

    if (point >= pointCount)
    {
        return;
    }

    const int thread = static_cast<int>(threadIdx.x);
    const int threads = static_cast<int>(blockDim.x);
    const double* valuesPoint = values + point * aoCount;
    const double* gradientsPoint = gradients + point * 3 * aoCount;
    const double weight = weights[point];

    const double gradientWeight[2][3] = {{2.0 * vsigmaAa[point] * gradientAlpha[3 * point + 0] +
                                              vsigmaAb[point] * gradientBeta[3 * point + 0],
                                          2.0 * vsigmaAa[point] * gradientAlpha[3 * point + 1] +
                                              vsigmaAb[point] * gradientBeta[3 * point + 1],
                                          2.0 * vsigmaAa[point] * gradientAlpha[3 * point + 2] +
                                              vsigmaAb[point] * gradientBeta[3 * point + 2]},
                                         {2.0 * vsigmaBb[point] * gradientBeta[3 * point + 0] +
                                              vsigmaAb[point] * gradientAlpha[3 * point + 0],
                                          2.0 * vsigmaBb[point] * gradientBeta[3 * point + 1] +
                                              vsigmaAb[point] * gradientAlpha[3 * point + 1],
                                          2.0 * vsigmaBb[point] * gradientBeta[3 * point + 2] +
                                              vsigmaAb[point] * gradientAlpha[3 * point + 2]}};
    const std::size_t pairs = aoCount * aoCount;

    for (int spin = 0; spin < 2; ++spin)
    {
        const double vrho = spin == 0 ? vrhoAlpha[point] : vrhoBeta[point];
        const double vtau = spin == 0 ? vtauAlpha[point] : vtauBeta[point];
        double* potential = spin == 0 ? potentialAlpha : potentialBeta;

        for (std::size_t index = static_cast<std::size_t>(thread); index < pairs;
             index += static_cast<std::size_t>(threads))
        {
            const std::size_t mu = index / aoCount;
            const std::size_t nu = index - mu * aoCount;
            const double phiMu = valuesPoint[mu];
            const double phiNu = valuesPoint[nu];
            const double* gradientMu = gradientsPoint + 3 * mu;
            const double* gradientNu = gradientsPoint + 3 * nu;
            const double weightedMu = gradientMu[0] * gradientWeight[spin][0] +
                                      gradientMu[1] * gradientWeight[spin][1] +
                                      gradientMu[2] * gradientWeight[spin][2];
            const double weightedNu = gradientNu[0] * gradientWeight[spin][0] +
                                      gradientNu[1] * gradientWeight[spin][1] +
                                      gradientNu[2] * gradientWeight[spin][2];
            double term = (vrho * phiMu + weightedMu) * phiNu + phiMu * weightedNu;

            if (vtau != 0.0)
            {
                term += 0.5 * vtau *
                        (gradientMu[0] * gradientNu[0] + gradientMu[1] * gradientNu[1] +
                         gradientMu[2] * gradientNu[2]);
            }

            atomicAdd(&potential[mu * aoCount + nu], weight * term);
        }
    }
}

} // namespace

int LaunchContractXcDensities(const double* values,
                              const double* gradients,
                              const double* densityAlpha,
                              const double* densityBeta,
                              std::size_t pointCount,
                              std::size_t aoCount,
                              double* rhoAlpha,
                              double* rhoBeta,
                              double* sigmaAa,
                              double* sigmaAb,
                              double* sigmaBb,
                              double* tauAlpha,
                              double* tauBeta,
                              double* gradientAlpha,
                              double* gradientBeta,
                              void* stream) noexcept {
    if (pointCount == 0 || aoCount == 0)
    {
        return static_cast<int>(cudaSuccess);
    }

    const dim3 grid(static_cast<unsigned int>(pointCount));
    const dim3 block(static_cast<unsigned int>(kBlockThreads));
    ContractXcDensitiesKernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(values,
                                                                                     gradients,
                                                                                     densityAlpha,
                                                                                     densityBeta,
                                                                                     pointCount,
                                                                                     aoCount,
                                                                                     rhoAlpha,
                                                                                     rhoBeta,
                                                                                     sigmaAa,
                                                                                     sigmaAb,
                                                                                     sigmaBb,
                                                                                     tauAlpha,
                                                                                     tauBeta,
                                                                                     gradientAlpha,
                                                                                     gradientBeta);
    return static_cast<int>(cudaGetLastError());
}

int LaunchAccumulateXcPotential(const double* values,
                                const double* gradients,
                                const double* gradientAlpha,
                                const double* gradientBeta,
                                const double* vrhoAlpha,
                                const double* vrhoBeta,
                                const double* vsigmaAa,
                                const double* vsigmaAb,
                                const double* vsigmaBb,
                                const double* vtauAlpha,
                                const double* vtauBeta,
                                const double* weights,
                                std::size_t pointCount,
                                std::size_t aoCount,
                                double* potentialAlpha,
                                double* potentialBeta,
                                void* stream) noexcept {
    if (pointCount == 0 || aoCount == 0)
    {
        return static_cast<int>(cudaSuccess);
    }

    const dim3 grid(static_cast<unsigned int>(pointCount));
    const dim3 block(static_cast<unsigned int>(kBlockThreads));
    AccumulateXcPotentialKernel<<<grid, block, 0, static_cast<cudaStream_t>(stream)>>>(
        values,
        gradients,
        gradientAlpha,
        gradientBeta,
        vrhoAlpha,
        vrhoBeta,
        vsigmaAa,
        vsigmaAb,
        vsigmaBb,
        vtauAlpha,
        vtauBeta,
        weights,
        pointCount,
        aoCount,
        potentialAlpha,
        potentialBeta);
    return static_cast<int>(cudaGetLastError());
}

} // namespace qcx::grid::internal::cuda
