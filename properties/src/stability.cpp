#include "qcx/properties/stability.hpp"

#include "internal/spin_reference.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/eigen_solver.hpp"
#include "qcx/response/refusals.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>

namespace qcx::properties {
namespace {

qcx::Error Invalid(std::string message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument, std::move(message)};
}

qcx::Result<StabilityResult> AnalyzeStabilitySpin(const qcx::molecule::Molecule& molecule,
                                                  const qcx::basisset::BasisSet& basisSet,
                                                  const qcx::scf::SpinGradientReference& reference,
                                                  qcx::response::SpinCoupling coupling,
                                                  qcx::response::ResponseSymmetry symmetry,
                                                  const StabilityOptions& options) {
    if (!(options.stationarityTolerance > 0.0) || !(options.eigenvalueTolerance > 0.0) ||
        options.maxIterations == 0 || options.maxSubspace == 0 || options.initialGuessCount == 0)
    {
        return std::unexpected(
            Invalid("stability analysis: the stationarity gate, eigenpair tolerance, iteration "
                    "cap, subspace cap and guess count must all be positive"));
    }

    if (symmetry == qcx::response::ResponseSymmetry::kTamm)
    {
        return std::unexpected(qcx::Refuse(
            qcx::response::refusal::kCombinationUnserved,
            "stability analysis: the Tamm-Dancoff combination is not an orbital Hessian"));
    }

    if (reference.kind == qcx::scf::SpinReferenceKind::kUnrestricted &&
        coupling != qcx::response::SpinCoupling::kUnrestricted)
    {
        return std::unexpected(qcx::Refuse(
            qcx::response::refusal::kCombinationUnserved,
            "stability analysis: an unrestricted reference is analyzed in the unrestricted "
            "coupling"));
    }

    internal::SpinReferenceBuildOptions buildOptions;
    buildOptions.eri = options.eri;
    buildOptions.xc = options.xc;
    buildOptions.stationarityTolerance = options.stationarityTolerance;
    buildOptions.entry = "stability analysis";
    buildOptions.restrictedRefusal = &refusal::kStabilityRestrictedOpenShell;
    buildOptions.rangeSeparatedExchange = true;
    auto data = internal::BuildSpinReferenceData(molecule, basisSet, reference, buildOptions);

    if (!data.has_value())
    {
        return std::unexpected(data.error());
    }

    std::optional<qcx::grid::XcKernelMany> kernel;

    if (symmetry == qcx::response::ResponseSymmetry::kPlus)
    {
        auto builtKernel = internal::BuildSpinKernel(reference, *data, options.xc);

        if (!builtKernel.has_value())
        {
            return std::unexpected(builtKernel.error());
        }

        kernel = std::move(*builtKernel);
    }

    const bool unrestrictedCoupling = coupling == qcx::response::SpinCoupling::kUnrestricted;
    const std::size_t numBasis = reference.numBasisFunctions;
    const std::size_t numOccupiedAlpha = reference.numAlpha;
    const std::size_t numVirtualAlpha = numBasis - numOccupiedAlpha;
    const std::size_t numOccupiedBeta = reference.numBeta;
    const std::size_t numVirtualBeta = numBasis - numOccupiedBeta;

    qcx::response::ResponseReference responseReference = data->response;
    qcx::response::RotationSpace space;
    space.occupiedAlpha = numOccupiedAlpha;
    space.virtualAlpha = numVirtualAlpha;
    space.coupling = coupling;

    if (unrestrictedCoupling)
    {
        space.occupiedBeta = numOccupiedBeta;
        space.virtualBeta = numVirtualBeta;
    } else
    {
        responseReference.beta.reset();
    }

    qcx::response::DirectPairedResponseOptions operatorOptions;
    operatorOptions.accuracy = options.eri.accuracy;
    operatorOptions.useDensityScreening = options.eri.screen;
    operatorOptions.usePerElementScreening = options.eri.screen;
    auto operatorPair =
        qcx::response::DirectPairedResponse::Create(molecule,
                                                    basisSet,
                                                    responseReference,
                                                    space,
                                                    kernel.has_value() ? &*kernel : nullptr,
                                                    operatorOptions);

    if (!operatorPair.has_value())
    {
        return std::unexpected(operatorPair.error());
    }

    qcx::response::DavidsonOptions davidson;
    davidson.residualTolerance = options.eigenvalueTolerance;
    davidson.maxIterations = options.maxIterations;
    davidson.maxSubspace = options.maxSubspace;
    davidson.initialGuessCount = options.initialGuessCount;
    auto solved = qcx::response::SolveLowestEigenpairs(*operatorPair, symmetry, 1, davidson);

    if (!solved.has_value())
    {
        return std::unexpected(solved.error());
    }

    if (solved->eigenvalues.empty() || solved->eigenvectors.empty())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError,
                       "stability analysis: the eigenpair solver returned no root"});
    }

    StabilityResult result;
    result.coupling = coupling;
    result.symmetry = symmetry;
    result.lowestEigenvalue = solved->eigenvalues.front();
    const std::vector<double>& vector = solved->eigenvectors.front();
    result.lowestEigenvector =
        Eigen::Map<const Eigen::VectorXd>(vector.data(), static_cast<Eigen::Index>(vector.size()));
    result.residual = solved->residuals.front();
    result.iterations = solved->iterations;
    result.builderCalls = solved->work.builderCalls;
    result.densities = solved->work.densities;
    result.kernelCalls = solved->work.kernelCalls;
    result.gridPasses = solved->work.gridPasses;
    return result;
}

} // namespace

qcx::Result<StabilityResult> AnalyzeStability(const qcx::molecule::Molecule& molecule,
                                              const qcx::basisset::BasisSet& basisSet,
                                              const qcx::scf::SpinGradientReference& reference,
                                              qcx::response::SpinCoupling coupling,
                                              qcx::response::ResponseSymmetry symmetry,
                                              const StabilityOptions& options) {
    return AnalyzeStabilitySpin(molecule, basisSet, reference, coupling, symmetry, options);
}

qcx::Result<StabilityResult> AnalyzeStability(const qcx::molecule::Molecule& molecule,
                                              const qcx::basisset::BasisSet& basisSet,
                                              const qcx::scf::ScfGradientReference& reference,
                                              qcx::response::SpinCoupling coupling,
                                              qcx::response::ResponseSymmetry symmetry,
                                              const StabilityOptions& options) {
    return AnalyzeStabilitySpin(molecule,
                                basisSet,
                                qcx::scf::ToSpinGradientReference(reference),
                                coupling,
                                symmetry,
                                options);
}

} // namespace qcx::properties
