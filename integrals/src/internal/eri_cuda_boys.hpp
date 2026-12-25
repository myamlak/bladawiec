#pragma once

// The Boys library's tables on the CUDA device, for the ERI kernels. This
// header is safe for the host compiler and for nvcc; eri_cuda_boys.cu holds
// what needs nvcc.

#include <boys/defaults.hpp>
#include <boys/device.hpp>
#include <cstddef>
#include <memory>
#include <string>

namespace qcx::integrals::internal::cuda {

/// The library's default option for all orders at one argument on a device.
/// \tparam Real double or float.
template <typename Real>
using EriCudaBoysOption =
    boys::DefaultOption<boys::Target::kCuda, Real, boys::Call::kAllOrders>::Type;

/// The device pointers a kernel gets by value.
struct EriCudaBoysTables {
    boys::device::Tables<double, EriCudaBoysOption<double>> f64;
    boys::device::Tables<float, EriCudaBoysOption<float>> f32;
};

/// Owns the tables on the device that was current when it was made. An engine
/// holds one as long as its kernels run.
struct EriCudaBoysMemory {
    std::shared_ptr<const void> owner; ///< Frees the device memory.
    EriCudaBoysTables tables; ///< Points into it.
    std::size_t bytes = 0; ///< Its size.
};

/// Copies the tables to the current device.
/// \param memory Receives them.
/// \param error Receives CUDA's message when the copy failed.
/// \returns Whether the tables are on the device.
bool MakeEriCudaBoysMemory(EriCudaBoysMemory& memory, std::string& error);

} // namespace qcx::integrals::internal::cuda
