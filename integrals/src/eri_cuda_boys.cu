// The Boys library's tables on the CUDA device (internal/eri_cuda_boys.hpp).

#include "internal/eri_cuda_boys.hpp"

#include <boys/cuda.hpp>
#include <exception>

namespace qcx::integrals::internal::cuda {
namespace {

/// Both precisions: the double pipeline and the certified fp32 pipeline.
struct BothMemories {
    boys::cuda::Memory<double, EriCudaBoysOption<double>> f64;
    boys::cuda::Memory<float, EriCudaBoysOption<float>> f32;
};

} // namespace

bool MakeEriCudaBoysMemory(EriCudaBoysMemory& memory, std::string& error) {
    // The library reports a failure as an exception, which must not leave this
    // module.
    try
    {
        const auto both = std::make_shared<const BothMemories>();
        memory.tables = {both->f64.Tables(), both->f32.Tables()};
        memory.bytes = both->f64.Bytes() + both->f32.Bytes();
        memory.owner = both;
        return true;
    } catch (const std::exception& failure)
    {
        error = failure.what();
        return false;
    }
}

} // namespace qcx::integrals::internal::cuda
