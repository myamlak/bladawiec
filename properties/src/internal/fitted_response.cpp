// The shared fitted-response context: one builder, one metric factorisation,
// one auxiliary basis and one exchange fraction for the fitted reference Fock,
// the response action and the Hessian assembly.

#include "fitted_response.hpp"

#include "qcx/integrals/one_electron.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/response/response_gradient.hpp"
#include "qcx/scf/gradient_reference.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace qcx::properties::internal {
namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

qcx::Result<CpuTensor2> MatrixTensor(const Eigen::MatrixXd& matrix) {
    auto tensor = CpuTensor2::Create(
        {static_cast<std::size_t>(matrix.rows()), static_cast<std::size_t>(matrix.cols())});

    if (!tensor.has_value())
    {
        return std::unexpected(tensor.error());
    }

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < matrix.cols(); ++column)
        {
            (*tensor)(static_cast<std::size_t>(row), static_cast<std::size_t>(column)) =
                matrix(row, column);
        }
    }

    tensor->MarkHostDirty();
    return std::move(*tensor);
}

Eigen::MatrixXd TensorMatrix(const CpuTensor2& tensor) {
    const std::size_t rows = tensor.Shape()[0];
    const std::size_t columns = tensor.Shape()[1];
    Eigen::MatrixXd matrix =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(columns));

    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                tensor(row, column);
        }
    }

    return matrix;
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

std::vector<double> CoordinatesRowMajor(const qcx::molecule::Molecule& molecule) {
    const auto& coordinates = molecule.CoordinatesBohr();
    std::vector<double> flat;
    flat.reserve(3 * molecule.AtomCount());

    for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            flat.push_back(coordinates(atom, axis));
        }
    }

    return flat;
}

double LargestMagnitude(const std::vector<double>& values) {
    double largest = 0.0;

    for (const double value : values)
    {
        largest = std::max(largest, std::abs(value));
    }

    return largest;
}

} // namespace

qcx::Result<FittedResponseContext> FittedResponseContext::Create(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::size_t numBasis,
    const FittedResponseSettings& settings,
    const Eigen::MatrixXd* oneBody) {
    if (settings.route != TwoElectronGradientRoute::kRiJLink)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kResponseReferenceRouteUnserved,
                        "fitted response context: only the ri_j_link fitted route is served"));
    }

    if (settings.auxBasis == nullptr)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "fitted response context: a fitted route needs the auxiliary basis the SCF fitted "
            "with"});
    }

    const auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basisSet);

    if (!kinetic.has_value())
    {
        return std::unexpected(kinetic.error());
    }

    const auto nuclearAttraction = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basisSet);

    if (!nuclearAttraction.has_value())
    {
        return std::unexpected(nuclearAttraction.error());
    }

    auto coreTensor = CpuTensor2::Create({numBasis, numBasis});

    if (!coreTensor.has_value())
    {
        return std::unexpected(coreTensor.error());
    }

    Eigen::MatrixXd core(static_cast<Eigen::Index>(numBasis), static_cast<Eigen::Index>(numBasis));

    for (std::size_t row = 0; row < numBasis; ++row)
    {
        for (std::size_t column = 0; column < numBasis; ++column)
        {
            double value = (*kinetic)(row, column) + (*nuclearAttraction)(row, column);

            if (oneBody != nullptr)
            {
                value +=
                    (*oneBody)(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column));
            }

            (*coreTensor)(row, column) = value;
            core(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) = value;
        }
    }

    coreTensor->MarkHostDirty();

    qcx::integrals::RiEngineOptions engine;
    engine.accuracy = settings.accuracy;
    engine.maxBatchBytes = settings.maxBatchBytes;
    engine.metricFloorEpsilon = settings.metricFloorEpsilon;
    auto builder = qcx::integrals::RiJkFockBuilder::Create(
        molecule, basisSet, *settings.auxBasis, *coreTensor, engine);

    if (!builder.has_value())
    {
        return std::unexpected(builder.error());
    }

    FittedResponseContext context;
    context._settings = settings;
    context._core = std::move(core);
    context._builder = std::make_shared<qcx::integrals::RiJkFockBuilder>(std::move(*builder));
    return context;
}

qcx::Result<FittedResponseContext> FittedResponseContext::CreateWithBuilderForTesting(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::size_t numBasis,
    const FittedResponseSettings& settings,
    std::shared_ptr<const qcx::integrals::RiJkFockBuilder> builder,
    const Eigen::MatrixXd* oneBody) {
    if (settings.route != TwoElectronGradientRoute::kRiJLink)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kResponseReferenceRouteUnserved,
                        "fitted response context: only the ri_j_link fitted route is served"));
    }

    if (builder == nullptr)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "fitted response context: the test builder is null"});
    }

    const auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basisSet);

    if (!kinetic.has_value())
    {
        return std::unexpected(kinetic.error());
    }

    const auto nuclearAttraction = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basisSet);

    if (!nuclearAttraction.has_value())
    {
        return std::unexpected(nuclearAttraction.error());
    }

    Eigen::MatrixXd core = TensorMatrix(*kinetic) + TensorMatrix(*nuclearAttraction);

    if (oneBody != nullptr)
    {
        core += *oneBody;
    }

    FittedResponseContext context;
    context._settings = settings;
    context._core = std::move(core);
    context._builder = std::move(builder);
    return context;
}

qcx::Result<Eigen::MatrixXd> FittedResponseContext::ReferenceFock(
    const Eigen::MatrixXd& spinSummedDensity,
    const Eigen::MatrixXd* potential,
    double exchangeFraction) const {
    if (_builder == nullptr)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "fitted response context: the context is empty"});
    }

    auto spatialDensity = MatrixTensor(0.5 * spinSummedDensity);

    if (!spatialDensity.has_value())
    {
        return std::unexpected(spatialDensity.error());
    }

    if (potential == nullptr)
    {
        auto fused = _builder->BuildFock(*spatialDensity);

        if (!fused.has_value())
        {
            return std::unexpected(fused.error());
        }

        return TensorMatrix(*fused);
    }

    auto coulomb = _builder->BuildCoulombOnly(*spatialDensity);

    if (!coulomb.has_value())
    {
        return std::unexpected(coulomb.error());
    }

    Eigen::MatrixXd fock = _core + TensorMatrix(*coulomb) + *potential;

    if (exchangeFraction != 0.0)
    {
        auto exchangeOnly = _builder->BuildExchangeOnly(*spatialDensity);

        if (!exchangeOnly.has_value())
        {
            return std::unexpected(exchangeOnly.error());
        }

        fock -= exchangeFraction * (_core - TensorMatrix(*exchangeOnly));
    }

    return fock;
}

qcx::Result<void> ValidateClosedShellReference(const qcx::molecule::Molecule& molecule,
                                               const qcx::scf::ScfGradientReference& reference) {
    const std::size_t numBasis = reference.numBasisFunctions;
    const Eigen::Index basis = static_cast<Eigen::Index>(numBasis);
    const auto invalid = [](std::string message) {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument, std::move(message)});
    };

    if (reference.coefficients.rows() != basis || reference.coefficients.cols() != basis)
    {
        return invalid(
            "total gradient: the reference MO coefficients must be numBasis x numBasis = " +
            std::to_string(numBasis) + " x " + std::to_string(numBasis) +
            "; the reference carries " + std::to_string(reference.coefficients.rows()) + " x " +
            std::to_string(reference.coefficients.cols()));
    }

    if (reference.density.rows() != basis || reference.density.cols() != basis)
    {
        return invalid("total gradient: the reference density must be numBasis x numBasis = " +
                       std::to_string(numBasis) + " x " + std::to_string(numBasis) +
                       "; the reference carries " + std::to_string(reference.density.rows()) +
                       " x " + std::to_string(reference.density.cols()));
    }

    if (reference.orbitalEnergies.size() != basis)
    {
        return invalid("total gradient: the reference orbital energies must have numBasis = " +
                       std::to_string(numBasis) + " entries; the reference carries " +
                       std::to_string(reference.orbitalEnergies.size()));
    }

    if (reference.numOccupied == 0 || reference.numOccupied + reference.numVirtual != numBasis)
    {
        return invalid(
            "total gradient: the occupied and virtual counts must partition the orbital count, "
            "with at least one occupied orbital; the reference states " +
            std::to_string(reference.numOccupied) + " occupied and " +
            std::to_string(reference.numVirtual) + " virtual of " + std::to_string(numBasis));
    }

    const std::size_t electrons = static_cast<std::size_t>(molecule.ElectronCount());

    if (electrons % 2 != 0)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kGradientOpenShell,
            "total gradient: the molecule has " + std::to_string(electrons) +
                " electrons, so it is not a closed shell; the total gradient is closed-shell "
                "only (an open-shell response is not implemented)"));
    }

    if (electrons != 2 * reference.numOccupied)
    {
        return invalid("total gradient: the molecule's " + std::to_string(electrons) +
                       " electrons need " + std::to_string(electrons / 2) +
                       " occupied spatial orbitals, but the reference states " +
                       std::to_string(reference.numOccupied) +
                       "; the reference belongs to another system");
    }

    return {};
}

qcx::Result<qcx::response::ResponseReference> BuildPairedReferenceFromFock(
    const qcx::molecule::Molecule& molecule,
    const qcx::scf::ScfGradientReference& reference,
    const Eigen::MatrixXd& fock,
    double exchangeFraction,
    double stationarityTolerance) {
    const Eigen::Index occupied = static_cast<Eigen::Index>(reference.numOccupied);
    const Eigen::Index virtuals = static_cast<Eigen::Index>(reference.numVirtual);
    const qcx::response::ResponseLayout layout{reference.numOccupied, reference.numVirtual};
    const Eigen::MatrixXd moFock =
        reference.coefficients.transpose() * fock * reference.coefficients;
    std::vector<double> orbitalGradient(layout.Dimension(), 0.0);
    auto extracted = qcx::response::OrbitalGradient(RowMajor(moFock), layout, orbitalGradient);

    if (!extracted.has_value())
    {
        return std::unexpected(extracted.error());
    }

    const double stationarityResidual = LargestMagnitude(orbitalGradient);

    if (stationarityResidual > stationarityTolerance)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kResponseReferenceNotStationary,
            "paired response reference: the reference is not stationary - max|2 F_ai| = " +
                std::to_string(stationarityResidual) + " exceeds the tolerance " +
                std::to_string(stationarityTolerance) +
                " - the SCF setting records an achieved energy delta of " +
                std::to_string(reference.achievedEnergyDelta) + " and an RMS density change of " +
                std::to_string(reference.achievedRmsDensityChange) +
                "; converge the reference tighter, or pass the tolerance the run needs"));
    }

    const std::vector<double> coordinates = CoordinatesRowMajor(molecule);
    const std::vector<double> density = RowMajor(reference.density);
    auto identity = qcx::response::MakeResponseReferenceIdentity(coordinates, density);

    if (!identity.has_value())
    {
        return std::unexpected(identity.error());
    }

    qcx::response::SpinBlocks blocks;
    blocks.occupied = reference.coefficients.leftCols(occupied);
    blocks.virtuals = reference.coefficients.rightCols(virtuals);
    blocks.fockOcc = blocks.occupied.transpose() * fock * blocks.occupied;
    blocks.fockVir = blocks.virtuals.transpose() * fock * blocks.virtuals;

    qcx::response::ResponseReference built;
    built.alpha = std::move(blocks);
    built.densityAlpha = 0.5 * reference.density;
    built.densityBeta = 0.5 * reference.density;
    built.exchange = qcx::response::ExactExchangeSplit{exchangeFraction, 0.0, 0.0};
    built.stationarityResidual = stationarityResidual;
    built.identity = *identity;
    return built;
}

} // namespace qcx::properties::internal
