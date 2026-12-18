#include "qcx/grid/xc_device_kernels.hpp"

#include "internal/xc_device_cuda_detail.hpp"

#include <cstddef>
#include <cuda_runtime.h>
#include <string>

namespace qcx::grid {

namespace {

qcx::Result<void> CheckLaunch(int code, const char* what) {
    if (code == static_cast<int>(cudaSuccess))
    {
        return {};
    }

    return std::unexpected(
        Error{ErrorCode::kDeviceError,
              std::string{what} + ": " + cudaGetErrorString(static_cast<cudaError_t>(code))});
}

} // namespace

qcx::Result<void> ContractXcDensities(const double* deviceValues,
                                      const double* deviceGradients,
                                      const double* deviceDensityAlpha,
                                      const double* deviceDensityBeta,
                                      std::size_t pointCount,
                                      std::size_t aoCount,
                                      const XcDeviceComponentView& outputs,
                                      void* stream) {
    if (pointCount == 0)
    {
        return {};
    }

    if (aoCount == 0)
    {
        return std::unexpected(
            Error{ErrorCode::kInvalidArgument, "ContractXcDensities: aoCount must be positive"});
    }

    if (deviceValues == nullptr || deviceGradients == nullptr || deviceDensityAlpha == nullptr ||
        deviceDensityBeta == nullptr || outputs.rhoAlpha == nullptr || outputs.rhoBeta == nullptr ||
        outputs.sigmaAa == nullptr || outputs.sigmaAb == nullptr || outputs.sigmaBb == nullptr ||
        outputs.tauAlpha == nullptr || outputs.tauBeta == nullptr ||
        outputs.gradientAlpha == nullptr || outputs.gradientBeta == nullptr)
    {
        return std::unexpected(Error{ErrorCode::kInvalidArgument,
                                     "ContractXcDensities: a null device buffer was given for a "
                                     "non-empty batch"});
    }

    const int code = internal::cuda::LaunchContractXcDensities(deviceValues,
                                                               deviceGradients,
                                                               deviceDensityAlpha,
                                                               deviceDensityBeta,
                                                               pointCount,
                                                               aoCount,
                                                               outputs.rhoAlpha,
                                                               outputs.rhoBeta,
                                                               outputs.sigmaAa,
                                                               outputs.sigmaAb,
                                                               outputs.sigmaBb,
                                                               outputs.tauAlpha,
                                                               outputs.tauBeta,
                                                               outputs.gradientAlpha,
                                                               outputs.gradientBeta,
                                                               stream);
    return CheckLaunch(code, "ContractXcDensities: kernel launch failed");
}

qcx::Result<void> AccumulateXcPotential(const double* deviceValues,
                                        const double* deviceGradients,
                                        const double* deviceGradientAlpha,
                                        const double* deviceGradientBeta,
                                        const XcDevicePointDerivativesView& derivatives,
                                        const double* deviceWeights,
                                        std::size_t pointCount,
                                        std::size_t aoCount,
                                        double* devicePotentialAlpha,
                                        double* devicePotentialBeta,
                                        void* stream) {
    if (pointCount == 0)
    {
        return {};
    }

    if (aoCount == 0)
    {
        return std::unexpected(
            Error{ErrorCode::kInvalidArgument, "AccumulateXcPotential: aoCount must be positive"});
    }

    if (deviceValues == nullptr || deviceGradients == nullptr || deviceGradientAlpha == nullptr ||
        deviceGradientBeta == nullptr || derivatives.vrhoAlpha == nullptr ||
        derivatives.vrhoBeta == nullptr || derivatives.vsigmaAa == nullptr ||
        derivatives.vsigmaAb == nullptr || derivatives.vsigmaBb == nullptr ||
        derivatives.vtauAlpha == nullptr || derivatives.vtauBeta == nullptr ||
        deviceWeights == nullptr || devicePotentialAlpha == nullptr ||
        devicePotentialBeta == nullptr)
    {
        return std::unexpected(Error{ErrorCode::kInvalidArgument,
                                     "AccumulateXcPotential: a null device buffer was given for a "
                                     "non-empty batch"});
    }

    const int code = internal::cuda::LaunchAccumulateXcPotential(deviceValues,
                                                                 deviceGradients,
                                                                 deviceGradientAlpha,
                                                                 deviceGradientBeta,
                                                                 derivatives.vrhoAlpha,
                                                                 derivatives.vrhoBeta,
                                                                 derivatives.vsigmaAa,
                                                                 derivatives.vsigmaAb,
                                                                 derivatives.vsigmaBb,
                                                                 derivatives.vtauAlpha,
                                                                 derivatives.vtauBeta,
                                                                 deviceWeights,
                                                                 pointCount,
                                                                 aoCount,
                                                                 devicePotentialAlpha,
                                                                 devicePotentialBeta,
                                                                 stream);
    return CheckLaunch(code, "AccumulateXcPotential: kernel launch failed");
}

} // namespace qcx::grid
