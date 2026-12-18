#pragma once

// Launchers of the device XC kernels shared between the host wrappers
// (xc_device_kernels.cpp) and the CUDA translation unit
// (xc_device_kernels.cu). CUDA-safe C++20 and free of qcx headers.

#include <cstddef>

namespace qcx::grid::internal::cuda {

/// Launches the spin density contraction kernel. All pointers are device
/// pointers; the layouts are those the public header documents.
/// \returns cudaSuccess as int, or the CUDA error code of the launch.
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
                              void* stream) noexcept;

/// Launches the XC potential accumulation kernel. All pointers are device
/// pointers; the layouts are those the public header documents.
/// \returns cudaSuccess as int, or the CUDA error code of the launch.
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
                                void* stream) noexcept;

} // namespace qcx::grid::internal::cuda
