// The many-density GPU J/K contraction: one kernel block per screened union
// quartet, iterating the parts (J/K accumulators) whose mask bit the quartet
// carries and contracting the same integral block against each part's
// density. One integral evaluation therefore serves every density in the
// call. The J and symmetric-K loops are the elementwise formulas of the
// Fock contraction kernel of eri_cuda_fock.cu (AccumulateBlock's J and K
// phases) with the Fock factor of two removed from J and the Fock sign
// removed from K, so the result matrices are J and K themselves; the general
// K loops are the elementwise port of the non-symmetric exchange contraction
// (AccumulateGeneralExchange), reading both orientations of every density
// block and writing the transpose target from the transposed density block.
//
// C++20 and a CUDA-safe include list only.

#include "internal/eri_cuda_jk_many.hpp"

#include <cstddef>
#include <cuda_runtime.h>

namespace qcx::integrals::internal::cuda {
namespace {

// The packed-block offset of the (fa, fb | fc, fd) element (EriBlockIndex).
__device__ std::size_t JkBlockIndex(std::size_t fa,
                                    std::size_t fb,
                                    std::size_t fc,
                                    std::size_t fd,
                                    std::size_t nA,
                                    std::size_t nB,
                                    std::size_t nC,
                                    std::size_t nD) {
    return (fb * nA + fa) * (nC * nD) + (fd * nC + fc);
}

// J(P)_mn = sum_ls (mn|ls) P_ls over the canonical pair folds: the bra
// target (a, b) and its transpose are written with the density folded over
// both ket orientations, and the ket targets (c, d) likewise over the bra
// fold, unless the quartet is its own ket. No orbit divisor applies to J.
__device__ void ContractJkCoulomb(const EriCudaFockTaskMeta& meta,
                                  const double* block,
                                  const double* density,
                                  double* matrix,
                                  std::size_t n) {
    const std::size_t nA = static_cast<std::size_t>(meta.nA);
    const std::size_t nB = static_cast<std::size_t>(meta.nB);
    const std::size_t nC = static_cast<std::size_t>(meta.nC);
    const std::size_t nD = static_cast<std::size_t>(meta.nD);
    const std::size_t offsetA = static_cast<std::size_t>(meta.offsetA);
    const std::size_t offsetB = static_cast<std::size_t>(meta.offsetB);
    const std::size_t offsetC = static_cast<std::size_t>(meta.offsetC);
    const std::size_t offsetD = static_cast<std::size_t>(meta.offsetD);
    const std::size_t jBraSize = nA * nB;

    for (std::size_t slot = static_cast<std::size_t>(threadIdx.x); slot < jBraSize;
         slot += blockDim.x)
    {
        const std::size_t fa = slot / nB;
        const std::size_t fb = slot % nB;
        double j = 0.0;

        for (std::size_t fc = 0; fc < nC; ++fc)
        {
            for (std::size_t fd = 0; fd < nD; ++fd)
            {
                const double densityElement =
                    meta.sameKetPair ? density[(offsetC + fc) * n + (offsetD + fd)]
                                     : density[(offsetC + fc) * n + (offsetD + fd)] +
                                           density[(offsetD + fd) * n + (offsetC + fc)];
                j += block[JkBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)] * densityElement;
            }
        }

        atomicAdd(&matrix[(offsetA + fa) * n + (offsetB + fb)], j);

        if (!meta.sameBraPair)
        {
            atomicAdd(&matrix[(offsetB + fb) * n + (offsetA + fa)], j);
        }
    }

    if (!meta.isDiagonal)
    {
        const std::size_t jKetSize = nC * nD;

        for (std::size_t slot = static_cast<std::size_t>(threadIdx.x); slot < jKetSize;
             slot += blockDim.x)
        {
            const std::size_t fc = slot / nD;
            const std::size_t fd = slot % nD;
            double j = 0.0;

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                for (std::size_t fb = 0; fb < nB; ++fb)
                {
                    const double densityElement =
                        meta.sameBraPair ? density[(offsetA + fa) * n + (offsetB + fb)]
                                         : density[(offsetA + fa) * n + (offsetB + fb)] +
                                               density[(offsetB + fb) * n + (offsetA + fa)];
                    j += block[JkBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)] * densityElement;
                }
            }

            atomicAdd(&matrix[(offsetC + fc) * n + (offsetD + fd)], j);

            if (!meta.sameKetPair)
            {
                atomicAdd(&matrix[(offsetD + fd) * n + (offsetC + fc)], j);
            }
        }
    }
}

// The symmetric-density exchange contraction: the four K targets, each split
// over the two summed shell indices with the orbit divisor, writing the
// target and its transpose from one sum (the symmetric density makes the
// transposed density element equal).
__device__ void ContractJkExchangeSymmetric(const EriCudaFockTaskMeta& meta,
                                            const double* block,
                                            const double* density,
                                            double* matrix,
                                            std::size_t n) {
    const std::size_t nA = static_cast<std::size_t>(meta.nA);
    const std::size_t nB = static_cast<std::size_t>(meta.nB);
    const std::size_t nC = static_cast<std::size_t>(meta.nC);
    const std::size_t nD = static_cast<std::size_t>(meta.nD);
    const std::size_t offsetA = static_cast<std::size_t>(meta.offsetA);
    const std::size_t offsetB = static_cast<std::size_t>(meta.offsetB);
    const std::size_t offsetC = static_cast<std::size_t>(meta.offsetC);
    const std::size_t offsetD = static_cast<std::size_t>(meta.offsetD);
    const double kScaledFactor = 1.0 / meta.kMultiplicity;

    // K1: targets (A, C) with the density d(B, D).
    const std::size_t k1Size = nA * nC;

    for (std::size_t slot = static_cast<std::size_t>(threadIdx.x); slot < k1Size;
         slot += blockDim.x)
    {
        const std::size_t fa = slot / nC;
        const std::size_t fc = slot % nC;
        double k = 0.0;

        for (std::size_t fb = 0; fb < nB; ++fb)
        {
            for (std::size_t fd = 0; fd < nD; ++fd)
            {
                k += block[JkBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)] *
                     density[(offsetB + fb) * n + (offsetD + fd)];
            }
        }

        const double kScaled = k * kScaledFactor;
        atomicAdd(&matrix[(offsetA + fa) * n + (offsetC + fc)], kScaled);
        atomicAdd(&matrix[(offsetC + fc) * n + (offsetA + fa)], kScaled);
    }

    // K2: targets (A, D) with the density d(B, C).
    const std::size_t k2Size = nA * nD;

    for (std::size_t slot = static_cast<std::size_t>(threadIdx.x); slot < k2Size;
         slot += blockDim.x)
    {
        const std::size_t fa = slot / nD;
        const std::size_t fd = slot % nD;
        double k = 0.0;

        for (std::size_t fb = 0; fb < nB; ++fb)
        {
            for (std::size_t fc = 0; fc < nC; ++fc)
            {
                k += block[JkBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)] *
                     density[(offsetB + fb) * n + (offsetC + fc)];
            }
        }

        const double kScaled = k * kScaledFactor;
        atomicAdd(&matrix[(offsetA + fa) * n + (offsetD + fd)], kScaled);
        atomicAdd(&matrix[(offsetD + fd) * n + (offsetA + fa)], kScaled);
    }

    // K3: targets (B, C) with the density d(A, D).
    const std::size_t k3Size = nB * nC;

    for (std::size_t slot = static_cast<std::size_t>(threadIdx.x); slot < k3Size;
         slot += blockDim.x)
    {
        const std::size_t fb = slot / nC;
        const std::size_t fc = slot % nC;
        double k = 0.0;

        for (std::size_t fa = 0; fa < nA; ++fa)
        {
            for (std::size_t fd = 0; fd < nD; ++fd)
            {
                k += block[JkBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)] *
                     density[(offsetA + fa) * n + (offsetD + fd)];
            }
        }

        const double kScaled = k * kScaledFactor;
        atomicAdd(&matrix[(offsetB + fb) * n + (offsetC + fc)], kScaled);
        atomicAdd(&matrix[(offsetC + fc) * n + (offsetB + fb)], kScaled);
    }

    // K4: targets (B, D) with the density d(A, C).
    const std::size_t k4Size = nB * nD;

    for (std::size_t slot = static_cast<std::size_t>(threadIdx.x); slot < k4Size;
         slot += blockDim.x)
    {
        const std::size_t fb = slot / nD;
        const std::size_t fd = slot % nD;
        double k = 0.0;

        for (std::size_t fa = 0; fa < nA; ++fa)
        {
            for (std::size_t fc = 0; fc < nC; ++fc)
            {
                k += block[JkBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)] *
                     density[(offsetA + fa) * n + (offsetC + fc)];
            }
        }

        const double kScaled = k * kScaledFactor;
        atomicAdd(&matrix[(offsetB + fb) * n + (offsetD + fd)], kScaled);
        atomicAdd(&matrix[(offsetD + fd) * n + (offsetB + fb)], kScaled);
    }
}

// The general (non-symmetric) exchange contraction: the four targets, each
// reading the assigned density block for the target and the transposed
// density block for its transpose target, with the orbit divisor applied to
// both sums.
__device__ void ContractJkExchangeGeneral(const EriCudaFockTaskMeta& meta,
                                          const double* block,
                                          const double* density,
                                          double* matrix,
                                          std::size_t n) {
    const std::size_t nA = static_cast<std::size_t>(meta.nA);
    const std::size_t nB = static_cast<std::size_t>(meta.nB);
    const std::size_t nC = static_cast<std::size_t>(meta.nC);
    const std::size_t nD = static_cast<std::size_t>(meta.nD);
    const std::size_t offsetA = static_cast<std::size_t>(meta.offsetA);
    const std::size_t offsetB = static_cast<std::size_t>(meta.offsetB);
    const std::size_t offsetC = static_cast<std::size_t>(meta.offsetC);
    const std::size_t offsetD = static_cast<std::size_t>(meta.offsetD);
    const double kScaledFactor = 1.0 / meta.kMultiplicity;

    // K1: targets (A, C) <- d(B, D) and (C, A) <- d(D, B).
    const std::size_t k1Size = nA * nC;

    for (std::size_t slot = static_cast<std::size_t>(threadIdx.x); slot < k1Size;
         slot += blockDim.x)
    {
        const std::size_t fa = slot / nC;
        const std::size_t fc = slot % nC;
        double forward = 0.0;
        double transpose = 0.0;

        for (std::size_t fb = 0; fb < nB; ++fb)
        {
            for (std::size_t fd = 0; fd < nD; ++fd)
            {
                const double value = block[JkBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)];
                forward += value * density[(offsetB + fb) * n + (offsetD + fd)];
                transpose += value * density[(offsetD + fd) * n + (offsetB + fb)];
            }
        }

        atomicAdd(&matrix[(offsetA + fa) * n + (offsetC + fc)], forward * kScaledFactor);
        atomicAdd(&matrix[(offsetC + fc) * n + (offsetA + fa)], transpose * kScaledFactor);
    }

    // K2: targets (A, D) <- d(B, C) and (D, A) <- d(C, B).
    const std::size_t k2Size = nA * nD;

    for (std::size_t slot = static_cast<std::size_t>(threadIdx.x); slot < k2Size;
         slot += blockDim.x)
    {
        const std::size_t fa = slot / nD;
        const std::size_t fd = slot % nD;
        double forward = 0.0;
        double transpose = 0.0;

        for (std::size_t fb = 0; fb < nB; ++fb)
        {
            for (std::size_t fc = 0; fc < nC; ++fc)
            {
                const double value = block[JkBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)];
                forward += value * density[(offsetB + fb) * n + (offsetC + fc)];
                transpose += value * density[(offsetC + fc) * n + (offsetB + fb)];
            }
        }

        atomicAdd(&matrix[(offsetA + fa) * n + (offsetD + fd)], forward * kScaledFactor);
        atomicAdd(&matrix[(offsetD + fd) * n + (offsetA + fa)], transpose * kScaledFactor);
    }

    // K3: targets (B, C) <- d(A, D) and (C, B) <- d(D, A).
    const std::size_t k3Size = nB * nC;

    for (std::size_t slot = static_cast<std::size_t>(threadIdx.x); slot < k3Size;
         slot += blockDim.x)
    {
        const std::size_t fb = slot / nC;
        const std::size_t fc = slot % nC;
        double forward = 0.0;
        double transpose = 0.0;

        for (std::size_t fa = 0; fa < nA; ++fa)
        {
            for (std::size_t fd = 0; fd < nD; ++fd)
            {
                const double value = block[JkBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)];
                forward += value * density[(offsetA + fa) * n + (offsetD + fd)];
                transpose += value * density[(offsetD + fd) * n + (offsetA + fa)];
            }
        }

        atomicAdd(&matrix[(offsetB + fb) * n + (offsetC + fc)], forward * kScaledFactor);
        atomicAdd(&matrix[(offsetC + fc) * n + (offsetB + fb)], transpose * kScaledFactor);
    }

    // K4: targets (B, D) <- d(A, C) and (D, B) <- d(C, A).
    const std::size_t k4Size = nB * nD;

    for (std::size_t slot = static_cast<std::size_t>(threadIdx.x); slot < k4Size;
         slot += blockDim.x)
    {
        const std::size_t fb = slot / nD;
        const std::size_t fd = slot % nD;
        double forward = 0.0;
        double transpose = 0.0;

        for (std::size_t fa = 0; fa < nA; ++fa)
        {
            for (std::size_t fc = 0; fc < nC; ++fc)
            {
                const double value = block[JkBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)];
                forward += value * density[(offsetA + fa) * n + (offsetC + fc)];
                transpose += value * density[(offsetC + fc) * n + (offsetA + fa)];
            }
        }

        atomicAdd(&matrix[(offsetB + fb) * n + (offsetD + fd)], forward * kScaledFactor);
        atomicAdd(&matrix[(offsetD + fd) * n + (offsetB + fb)], transpose * kScaledFactor);
    }
}

__global__ void EriJkManyContractKernel(const EriCudaJkManyArgs args) {
    const std::size_t t = static_cast<std::size_t>(blockIdx.x);

    if (t >= args.nTasks)
    {
        return;
    }

    const EriCudaJkManyTaskMeta& task = args.tasks[t];
    const EriCudaFockTaskMeta& geometry = task.geometry;
    const std::size_t n = static_cast<std::size_t>(args.n);
    const double* block = args.integralsF64 + static_cast<std::size_t>(geometry.outputOffset);

    for (int p = 0; p < 64; ++p)
    {
        if ((task.partMask & (static_cast<unsigned long long>(1) << p)) == 0)
        {
            continue;
        }

        const EriCudaJkPartMeta part = args.parts[p];

        if (part.exchange == 0)
        {
            ContractJkCoulomb(geometry, block, part.density, part.matrix, n);
        } else if (part.general == 0)
        {
            ContractJkExchangeSymmetric(geometry, block, part.density, part.matrix, n);
        } else
        {
            ContractJkExchangeGeneral(geometry, block, part.density, part.matrix, n);
        }
    }
}

} // namespace

extern "C" int QcxEriCudaJkManyContraction(EriCudaJkManyArgs& args) {
    if (args.nTasks == 0 || args.threads < 1)
    {
        return 0;
    }

    EriJkManyContractKernel<<<static_cast<unsigned int>(args.nTasks),
                              static_cast<unsigned int>(args.threads),
                              0,
                              static_cast<cudaStream_t>(args.stream)>>>(args);
    return static_cast<int>(cudaGetLastError());
}

} // namespace qcx::integrals::internal::cuda
