#include "qcx/properties/polarizability.hpp"

#include "internal/spin_reference.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/response/block_solver.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/response/response_gradient.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace qcx::properties {
namespace {

qcx::Error Invalid(std::string message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument, std::move(message)};
}

std::vector<double> RowMajor(const Eigen::MatrixXd& matrix) {
    std::vector<double> flat(static_cast<std::size_t>(matrix.size()), 0.0);

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < matrix.cols(); ++column)
        {
            flat[static_cast<std::size_t>(row * matrix.cols() + column)] = matrix(row, column);
        }
    }

    return flat;
}

qcx::Result<StaticPolarizability> ComputePolarizabilitySpin(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const StaticPolarizabilityOptions& options) {
    if (!(options.stationarityTolerance > 0.0) || !(options.responseTolerance > 0.0) ||
        options.responseMaxIterations == 0 || options.responseBatchSize == 0)
    {
        return std::unexpected(
            Invalid("static polarizability: the stationarity gate and the response solver's "
                    "tolerance and limits must be positive"));
    }

    internal::SpinReferenceBuildOptions buildOptions;
    buildOptions.eri = options.eri;
    buildOptions.xc = options.xc;
    buildOptions.stationarityTolerance = options.stationarityTolerance;
    buildOptions.entry = "static polarizability";
    buildOptions.restrictedRefusal = &refusal::kPolarizabilityRestrictedOpenShell;
    buildOptions.rangeSeparatedExchange = true;
    auto data = internal::BuildSpinReferenceData(molecule, basisSet, reference, buildOptions);

    if (!data.has_value())
    {
        return std::unexpected(data.error());
    }

    auto kernel = internal::BuildSpinKernel(reference, *data, options.xc);

    if (!kernel.has_value())
    {
        return std::unexpected(kernel.error());
    }

    const std::optional<qcx::grid::XcKernelMany>& kernelAction = *kernel;

    const std::size_t numBasis = reference.numBasisFunctions;
    auto dipole = qcx::integrals::BuildDipoleMatrix(molecule, basisSet);

    if (!dipole.has_value())
    {
        return std::unexpected(dipole.error());
    }

    std::array<std::vector<double>, 3> dipoleFlat;

    for (std::size_t direction = 0; direction < 3; ++direction)
    {
        dipoleFlat[direction].resize(numBasis * numBasis);

        for (std::size_t row = 0; row < numBasis; ++row)
        {
            for (std::size_t column = 0; column < numBasis; ++column)
            {
                dipoleFlat[direction][row * numBasis + column] = (*dipole)[direction](row, column);
            }
        }
    }

    const bool closed = reference.kind == qcx::scf::SpinReferenceKind::kRestrictedClosedShell;
    const std::size_t numOccupiedAlpha = reference.numAlpha;
    const std::size_t numOccupiedBeta = reference.numBeta;
    const std::size_t numVirtualAlpha = numBasis - numOccupiedAlpha;
    const std::size_t numVirtualBeta = numBasis - numOccupiedBeta;
    const std::size_t dimensionAlpha = numOccupiedAlpha * numVirtualAlpha;
    const std::size_t dimensionBeta = numOccupiedBeta * numVirtualBeta;
    const std::size_t dimension = dimensionAlpha + (closed ? 0 : dimensionBeta);

    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    const auto assembleFieldBlock =
        [&](const Eigen::MatrixXd& coefficients,
            std::size_t occupied,
            std::size_t virtuals) -> qcx::Result<std::vector<std::vector<double>>> {
        const qcx::response::ResponseLayout layout{occupied, virtuals};
        auto seam = qcx::response::ElectricFieldRightHandSide::Create(
            layout,
            numBasis,
            {std::span<const double>(dipoleFlat[0]),
             std::span<const double>(dipoleFlat[1]),
             std::span<const double>(dipoleFlat[2])});

        if (!seam.has_value())
        {
            return std::unexpected(seam.error());
        }

        std::vector<std::vector<double>> blocks(3, std::vector<double>(layout.Dimension(), 0.0));
        const std::vector<double> moCoefficients = RowMajor(coefficients);

        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            qcx::response::ElectricFieldRequest request;
            request.layout = layout;
            request.field = qcx::response::ElectricField{direction};
            request.numBasisFunctions = numBasis;
            request.moCoefficients = moCoefficients;
            auto assembled = seam->Assemble(request, blocks[direction]);

            if (!assembled.has_value())
            {
                return std::unexpected(assembled.error());
            }
        }

        return blocks;
    };

    auto fieldAlpha =
        assembleFieldBlock(reference.coefficientsAlpha, numOccupiedAlpha, numVirtualAlpha);

    if (!fieldAlpha.has_value())
    {
        return std::unexpected(fieldAlpha.error());
    }

    std::vector<std::vector<double>> fieldBeta;

    if (!closed)
    {
        auto assembled =
            assembleFieldBlock(reference.coefficientsBeta, numOccupiedBeta, numVirtualBeta);

        if (!assembled.has_value())
        {
            return std::unexpected(assembled.error());
        }

        fieldBeta = std::move(*assembled);
    }

    qcx::response::ResponseReference responseReference = data->response;
    qcx::response::RotationSpace space;
    space.occupiedAlpha = numOccupiedAlpha;
    space.virtualAlpha = numVirtualAlpha;

    if (closed)
    {
        responseReference.beta.reset();
        space.coupling = qcx::response::SpinCoupling::kSinglet;
    } else
    {
        space.occupiedBeta = numOccupiedBeta;
        space.virtualBeta = numVirtualBeta;
        space.coupling = qcx::response::SpinCoupling::kUnrestricted;
    }

    qcx::response::DirectPairedResponseOptions operatorOptions;
    operatorOptions.accuracy = options.eri.accuracy;
    operatorOptions.useDensityScreening = options.eri.screen;
    operatorOptions.usePerElementScreening = options.eri.screen;
    auto operatorPair = qcx::response::DirectPairedResponse::Create(
        molecule,
        basisSet,
        responseReference,
        space,
        kernelAction.has_value() ? &*kernelAction : nullptr,
        operatorOptions);

    if (!operatorPair.has_value())
    {
        return std::unexpected(operatorPair.error());
    }

    std::vector<std::vector<double>> rightHandSide(3, std::vector<double>(dimension, 0.0));

    for (std::size_t direction = 0; direction < 3; ++direction)
    {
        for (std::size_t k = 0; k < dimensionAlpha; ++k)
        {
            rightHandSide[direction][k] = -(*fieldAlpha)[direction][k];
        }

        if (!closed)
        {
            for (std::size_t k = 0; k < dimensionBeta; ++k)
            {
                rightHandSide[direction][dimensionAlpha + k] = -fieldBeta[direction][k];
            }
        }
    }

    qcx::response::BlockSolveOptions solveOptions;
    solveOptions.residualTolerance = options.responseTolerance;
    solveOptions.maxIterations = options.responseMaxIterations;
    solveOptions.batchSize = options.responseBatchSize;
    auto solved = qcx::response::SolveBlock(
        *operatorPair, qcx::response::ResponseSymmetry::kPlus, rightHandSide, solveOptions);

    if (!solved.has_value())
    {
        return std::unexpected(solved.error());
    }

    StaticPolarizability result;

    for (std::size_t row = 0; row < 3; ++row)
    {
        for (std::size_t column = 0; column < 3; ++column)
        {
            double contraction = 0.0;

            for (std::size_t k = 0; k < dimensionAlpha; ++k)
            {
                contraction += (*fieldAlpha)[row][k] * solved->solutions[column][k];
            }

            if (!closed)
            {
                for (std::size_t k = 0; k < dimensionBeta; ++k)
                {
                    contraction +=
                        fieldBeta[row][k] * solved->solutions[column][dimensionAlpha + k];
                }
            }

            result.tensor(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                (closed ? -4.0 : -2.0) * contraction;
        }
    }

    result.responseAsymmetry = (result.tensor - result.tensor.transpose()).cwiseAbs().maxCoeff();
    result.responseIterations = solved->iterations;
    result.responseResiduals = solved->residuals;
    result.responseBuilderCalls = solved->work.builderCalls;
    result.responseDensities = solved->work.densities;
    result.responseKernelCalls = solved->work.kernelCalls;
    result.responseGridPasses = solved->work.gridPasses;
    return result;
}

} // namespace

qcx::Result<StaticPolarizability> ComputeStaticPolarizability(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const StaticPolarizabilityOptions& options) {
    return ComputePolarizabilitySpin(
        molecule, basisSet, qcx::scf::ToSpinGradientReference(reference), options);
}

qcx::Result<StaticPolarizability> ComputeStaticPolarizability(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const StaticPolarizabilityOptions& options) {
    return ComputePolarizabilitySpin(molecule, basisSet, reference, options);
}

} // namespace qcx::properties
