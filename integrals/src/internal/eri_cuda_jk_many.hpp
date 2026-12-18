#pragma once

// The shared host/device contract of the many-density device J/K build:
// one block per screened union quartet, contracting its integral block with
// every part (request's J or K) whose mask bit the quartet carries. CUDA-safe
// C++20 only - this header is compiled by nvcc, so no qcx host headers.

#include "eri_cuda_fock.hpp"

#include <cstddef>

namespace qcx::integrals::internal::cuda {

/// One part of a many-density build: a request's Coulomb (J) or exchange (K)
/// matrix. Parts are ordered as the host build orders them - request order,
/// J before K within a request - and the mask bit of part p is 1 << p.
struct EriCudaJkPartMeta {
    const double* density; ///< The request's device density, row-major n x n.
    double* matrix; ///< The part's device accumulator, row-major n x n, pre-zeroed.
    int exchange; ///< 1 for K, 0 for J.
    int general; ///< 1 for the general (non-symmetric) exchange contraction, else 0.
};

/// One union-quartet task of the many-density contraction: the Fock task
/// geometry plus the mask of parts that keep this quartet.
struct EriCudaJkManyTaskMeta {
    EriCudaFockTaskMeta geometry; ///< Quartet geometry and orbit multiplicity.
    unsigned long long partMask; ///< Bits over the call's parts (EriCudaJkPartMeta order).
};

/// The launch arguments of the many-density contraction kernel.
struct EriCudaJkManyArgs {
    const EriCudaJkManyTaskMeta* tasks; ///< This batch's tasks (task order).
    const EriCudaJkPartMeta* parts; ///< The call's parts (part order).
    const double* integralsF64; ///< This batch's integral blocks (fp64).
    std::size_t nTasks; ///< Number of tasks (= grid blocks).
    int n; ///< Total function count (the density/matrix row stride).
    int threads; ///< Block size (256; one block per quartet).
    void* stream; ///< The engine's stream (cudaStream_t).
};

} // namespace qcx::integrals::internal::cuda

extern "C" {
/// Launches the many-density contraction for one batch: one block per task,
/// every accumulation an fp64 atomicAdd (within one quartet the targets can
/// collide, and distinct quartets map onto shared elements).
/// \param args The launch arguments (EriCudaJkManyArgs above).
/// \returns 0 on success, or the positive cudaError_t of the launch.
int QcxEriCudaJkManyContraction(qcx::integrals::internal::cuda::EriCudaJkManyArgs& args);
} // extern "C"
