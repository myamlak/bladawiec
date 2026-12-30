#include "spin_reference.hpp"

#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/properties/xc_symmetry.hpp"

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace qcx::properties::internal {
namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

qcx::Error Invalid(std::string message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument, std::move(message)};
}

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

Eigen::MatrixXd MatrixOf(const CpuTensor2& tensor) {
    const std::size_t rows = tensor.Shape()[0];
    const std::size_t columns = tensor.Shape()[1];
    Eigen::MatrixXd matrix(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(columns));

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

qcx::Result<CpuTensor2> BuildCoreTensor(const qcx::molecule::Molecule& molecule,
                                        const qcx::basisset::BasisSet& basisSet,
                                        std::size_t numBasis) {
    const auto kinetic = qcx::integrals::BuildKineticMatrix(molecule, basisSet);

    if (!kinetic.has_value())
    {
        return std::unexpected(kinetic.error());
    }

    const auto nuclear = qcx::integrals::BuildNuclearAttractionMatrix(molecule, basisSet);

    if (!nuclear.has_value())
    {
        return std::unexpected(nuclear.error());
    }

    auto core = CpuTensor2::Create({numBasis, numBasis});

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    for (std::size_t row = 0; row < numBasis; ++row)
    {
        for (std::size_t column = 0; column < numBasis; ++column)
        {
            (*core)(row, column) = (*kinetic)(row, column) + (*nuclear)(row, column);
        }
    }

    core->MarkHostDirty();
    return std::move(*core);
}

qcx::Result<Eigen::MatrixXd> BuildFockOf(const qcx::integrals::DirectJkFockBuilder& builder,
                                         const CpuTensor2& density) {
    auto built = builder.BuildFock(density);

    if (!built.has_value())
    {
        return std::unexpected(built.error());
    }

    return MatrixOf(*built);
}

// The two Focks from the builder the response uses: h + J(Da + Db) - c K(Ds).
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
qcx::Result<std::array<Eigen::MatrixXd, 2>> BuildFocksWith(
    const qcx::response::ResponseBuilder& builder,
    const qcx::scf::SpinGradientReference& reference,
    const Eigen::MatrixXd& coreMatrix,
    const qcx::response::ExactExchangeSplit& exchange,
    const std::optional<Eigen::MatrixXd>& potentialAlpha,
    const std::optional<Eigen::MatrixXd>& potentialBeta) {
    using qcx::integrals::DensitySymmetry;
    auto total = MatrixTensor(reference.TotalDensity());
    auto alpha = MatrixTensor(reference.densityAlpha);
    auto beta = MatrixTensor(reference.densityBeta);

    if (!total.has_value() || !alpha.has_value() || !beta.has_value())
    {
        return std::unexpected(!total.has_value()   ? total.error()
                               : !alpha.has_value() ? alpha.error()
                                                    : beta.error());
    }

    std::vector<qcx::integrals::JkRequest> requests{
        {&*total, DensitySymmetry::kSymmetric, true, false}};
    std::optional<qcx::integrals::TwoElectronKernel> kernel;
    double factor = exchange.fullRange;

    if (exchange.longRange != 0.0)
    {
        std::vector<qcx::integrals::KernelTerm> terms;

        if (exchange.fullRange != 0.0)
        {
            terms.push_back({qcx::integrals::KernelKind::kCoulomb, exchange.fullRange, 0.0});
        }

        terms.push_back({qcx::integrals::KernelKind::kErf, exchange.longRange, exchange.omega});
        auto created = qcx::integrals::TwoElectronKernel::Create(std::move(terms));

        if (!created.has_value())
        {
            return std::unexpected(
                qcx::WithContext(created.error(), "spin reference: exact-exchange kernel: "));
        }

        kernel = std::move(*created);
        factor = 1.0;
    }

    if (factor != 0.0)
    {
        requests.push_back({&*alpha, DensitySymmetry::kSymmetric, false, true});
        requests.push_back({&*beta, DensitySymmetry::kSymmetric, false, true});
    }

    auto built = builder.Build(requests, kernel.has_value() ? &*kernel : nullptr);

    if (!built.has_value())
    {
        return std::unexpected(built.error());
    }

    const Eigen::MatrixXd common = coreMatrix + MatrixOf(*built->matrices[0].coulomb);
    std::array<Eigen::MatrixXd, 2> focks = {common, common};

    for (std::size_t spin = 0; spin < 2; ++spin)
    {
        if (factor != 0.0)
        {
            focks[spin] -= factor * MatrixOf(*built->matrices[1 + spin].exchange);
        }

        const std::optional<Eigen::MatrixXd>& potential =
            spin == 0 ? potentialAlpha : potentialBeta;

        if (potential.has_value())
        {
            focks[spin] += *potential;
        }
    }

    return focks;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
qcx::Result<std::array<Eigen::MatrixXd, 2>> BuildFocks(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const qcx::integrals::EriDenseOptions& eriOptions,
    const qcx::response::ExactExchangeSplit& exchange,
    const qcx::response::ResponseBuilder* builder,
    const std::optional<Eigen::MatrixXd>& potentialAlpha,
    const std::optional<Eigen::MatrixXd>& potentialBeta) {
    const std::size_t numBasis = reference.numBasisFunctions;
    const Eigen::Index basis = static_cast<Eigen::Index>(numBasis);
    auto core = BuildCoreTensor(molecule, basisSet, numBasis);

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    const Eigen::MatrixXd coreMatrix = MatrixOf(*core);

    if (builder != nullptr)
    {
        return BuildFocksWith(
            *builder, reference, coreMatrix, exchange, potentialAlpha, potentialBeta);
    }

    auto halfTotal = MatrixTensor(0.5 * reference.TotalDensity());

    if (!halfTotal.has_value())
    {
        return std::unexpected(halfTotal.error());
    }

    qcx::integrals::FockBuildOptions buildOptions;
    buildOptions.accuracy = eriOptions.accuracy;
    buildOptions.useDensityScreening = eriOptions.screen;
    buildOptions.usePerElementScreening = eriOptions.screen;
    buildOptions.useCertifiedMixedPrecision = false;
    buildOptions.maxBatchBytes = eriOptions.maxBatchBytes;

    auto coulombOptions = buildOptions;
    coulombOptions.buildCoulombOnly = true;
    auto coulombBuilder =
        qcx::integrals::DirectJkFockBuilder::Create(molecule, basisSet, *core, coulombOptions);

    if (!coulombBuilder.has_value())
    {
        return std::unexpected(coulombBuilder.error());
    }

    auto coulombOnly = BuildFockOf(*coulombBuilder, *halfTotal);

    if (!coulombOnly.has_value())
    {
        return std::unexpected(coulombOnly.error());
    }

    std::array<Eigen::MatrixXd, 2> focks = {*coulombOnly, *coulombOnly};

    if (exchange.fullRange != 0.0 || exchange.longRange != 0.0)
    {
        auto exchangeOptions = buildOptions;
        exchangeOptions.buildExchangeOnly = true;
        auto exchangeBuilder =
            qcx::integrals::DirectJkFockBuilder::Create(molecule, basisSet, *core, exchangeOptions);

        if (!exchangeBuilder.has_value())
        {
            return std::unexpected(exchangeBuilder.error());
        }

        const Eigen::MatrixXd* densities[2] = {&reference.densityAlpha, &reference.densityBeta};

        if (exchange.longRange != 0.0)
        {
            std::vector<qcx::integrals::KernelTerm> terms;

            if (exchange.fullRange != 0.0)
            {
                terms.push_back(qcx::integrals::KernelTerm{
                    qcx::integrals::KernelKind::kCoulomb, exchange.fullRange, 0.0});
            }

            terms.push_back(qcx::integrals::KernelTerm{
                qcx::integrals::KernelKind::kErf, exchange.longRange, exchange.omega});
            auto kernel = qcx::integrals::TwoElectronKernel::Create(std::move(terms));

            if (!kernel.has_value())
            {
                return std::unexpected(
                    qcx::WithContext(kernel.error(), "spin reference: exact-exchange kernel: "));
            }

            for (std::size_t spin = 0; spin < 2; ++spin)
            {
                auto density = MatrixTensor(*densities[spin]);

                if (!density.has_value())
                {
                    return std::unexpected(density.error());
                }

                const qcx::integrals::JkRequest request{
                    &*density, qcx::integrals::DensitySymmetry::kSymmetric, false, true};
                auto built = exchangeBuilder->BuildJkMany(
                    std::span<const qcx::integrals::JkRequest>(&request, 1), &*kernel);

                if (!built.has_value())
                {
                    return std::unexpected(built.error());
                }

                if (built->matrices.size() != 1 || !built->matrices[0].exchange.has_value())
                {
                    return std::unexpected(Invalid(
                        "spin reference: the exchange builder returned no exchange matrix"));
                }

                focks[spin] -= MatrixOf(*built->matrices[0].exchange);
            }
        } else
        {
            for (std::size_t spin = 0; spin < 2; ++spin)
            {
                auto density = MatrixTensor(*densities[spin]);

                if (!density.has_value())
                {
                    return std::unexpected(density.error());
                }

                auto exchangeOnly = BuildFockOf(*exchangeBuilder, *density);

                if (!exchangeOnly.has_value())
                {
                    return std::unexpected(exchangeOnly.error());
                }

                focks[spin] += exchange.fullRange * (*exchangeOnly - coreMatrix);
            }
        }
    }

    if (potentialAlpha.has_value() && potentialBeta.has_value())
    {
        if (potentialAlpha->rows() != basis || potentialAlpha->cols() != basis ||
            potentialBeta->rows() != basis || potentialBeta->cols() != basis)
        {
            return std::unexpected(
                Invalid("spin reference: the exchange-correlation potentials must be "
                        "numBasis x numBasis"));
        }

        focks[0] += *potentialAlpha;
        focks[1] += *potentialBeta;
    }

    return focks;
}

} // namespace

qcx::Result<void> ValidateSpinReference(const qcx::molecule::Molecule& molecule,
                                        const qcx::scf::SpinGradientReference& reference,
                                        bool spinFlip) {
    const std::size_t numBasis = reference.numBasisFunctions;
    const Eigen::Index basis = static_cast<Eigen::Index>(numBasis);

    for (const Eigen::MatrixXd* matrix : {&reference.coefficientsAlpha,
                                          &reference.coefficientsBeta,
                                          &reference.densityAlpha,
                                          &reference.densityBeta})
    {
        if (matrix->rows() != basis || matrix->cols() != basis)
        {
            return std::unexpected(Invalid(
                "spin reference: the coefficients and densities must be numBasis x numBasis = " +
                std::to_string(numBasis) + " x " + std::to_string(numBasis) + "; one carries " +
                std::to_string(matrix->rows()) + " x " + std::to_string(matrix->cols())));
        }
    }

    if (reference.numAlpha == 0 || reference.numAlpha > numBasis ||
        reference.numBeta > reference.numAlpha)
    {
        return std::unexpected(Invalid(
            "spin reference: needs 0 <= numBeta <= numAlpha <= numBasis with at least one alpha "
            "electron; it states " +
            std::to_string(reference.numAlpha) + " alpha and " + std::to_string(reference.numBeta) +
            " beta of " + std::to_string(numBasis)));
    }

    if (reference.numBeta == 0 && !spinFlip)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kEmptyBetaBlock,
            "spin reference: the spin-resolved entries need a non-empty beta occupied block; this "
            "reference has an empty beta occupied block (numBeta = 0)"));
    }

    const std::size_t electrons = static_cast<std::size_t>(molecule.ElectronCount());
    const std::size_t unpaired = static_cast<std::size_t>(molecule.Multiplicity() - 1);

    if (electrons != reference.numAlpha + reference.numBeta ||
        unpaired != reference.numAlpha - reference.numBeta)
    {
        return std::unexpected(Invalid(
            "spin reference: the molecule's " + std::to_string(electrons) +
            " electrons at multiplicity " + std::to_string(molecule.Multiplicity()) +
            " do not match the reference's " + std::to_string(reference.numAlpha) + " alpha and " +
            std::to_string(reference.numBeta) + " beta; the reference belongs to another system"));
    }

    if (reference.kind == qcx::scf::SpinReferenceKind::kRestrictedClosedShell &&
        reference.numAlpha != reference.numBeta)
    {
        return std::unexpected(
            Invalid("spin reference: a closed-shell reference needs numAlpha = numBeta"));
    }

    return {};
}

qcx::Result<SpinReferenceData> BuildSpinReferenceData(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const SpinReferenceBuildOptions& options) {
    if (reference.kind == qcx::scf::SpinReferenceKind::kRestrictedOpenShell && !options.spinFlip)
    {
        const std::string message =
            std::string(options.entry) +
            ": a restricted open-shell reference is not served by the spin-resolved analytic "
            "entries";

        if (options.restrictedRefusal != nullptr &&
            options.restrictedRefusal->id == refusal::kPolarizabilityRestrictedOpenShell.id)
        {
            return std::unexpected(
                qcx::Refuse(refusal::kPolarizabilityRestrictedOpenShell, message));
        }

        if (options.restrictedRefusal != nullptr &&
            options.restrictedRefusal->id == refusal::kStabilityRestrictedOpenShell.id)
        {
            return std::unexpected(qcx::Refuse(refusal::kStabilityRestrictedOpenShell, message));
        }

        return std::unexpected(qcx::Refuse(refusal::kHessianRestrictedOpenShell, message));
    }

    auto validated = ValidateSpinReference(molecule, reference, options.spinFlip);

    if (!validated.has_value())
    {
        return std::unexpected(validated.error());
    }

    const std::size_t numBasis = reference.numBasisFunctions;

    if ((reference.numAlpha >= numBasis && !options.spinFlip) || reference.numBeta >= numBasis)
    {
        return std::unexpected(Invalid("spin reference: each spin needs at least one virtual "
                                       "orbital; an occupied count reached the basis size"));
    }

    SpinReferenceData data;
    std::optional<Eigen::MatrixXd> potentialAlpha;
    std::optional<Eigen::MatrixXd> potentialBeta;

    if (options.xc.has_value())
    {
        const TotalGradientXcOptions& xcOptions = *options.xc;
        auto created =
            CreateXcGridEngine(molecule,
                               basisSet,
                               xcOptions.functional,
                               xcOptions.grid,
                               reference.densityAlpha,
                               reference.densityBeta,
                               excgrid::ConsumerSupport{/*rangeSeparatedExchange=*/true});

        if (!created.has_value())
        {
            return std::unexpected(created.error());
        }

        data.engine = std::make_shared<qcx::grid::XcGridEngine>(std::move(*created));

        if (data.engine->AOCount() != numBasis)
        {
            return std::unexpected(Invalid(
                "spin reference: the basis set spans " + std::to_string(data.engine->AOCount()) +
                " basis functions but the reference states " + std::to_string(numBasis) +
                "; the reference belongs to another basis"));
        }

        auto evaluation = data.engine->EvaluateScreened(reference.densityAlpha,
                                                        reference.densityBeta,
                                                        xcOptions.screeningTolerance,
                                                        xcOptions.batch);

        if (!evaluation.has_value())
        {
            return std::unexpected(evaluation.error());
        }

        potentialAlpha = std::move(evaluation->potentialAlpha);
        potentialBeta = std::move(evaluation->potentialBeta);
        const excgrid::ExactExchange parts = data.engine->Functional().ExactExchangeParts();
        data.exchange =
            qcx::response::ExactExchangeSplit{parts.fullRange, parts.longRange, parts.omega};
        data.exchangeFraction = data.exchange.fullRange;
    }

    auto focks = BuildFocks(molecule,
                            basisSet,
                            reference,
                            options.eri,
                            data.exchange,
                            options.builder,
                            potentialAlpha,
                            potentialBeta);

    if (!focks.has_value())
    {
        return std::unexpected(focks.error());
    }

    data.focks = std::move(*focks);
    data.stationarityResidual =
        qcx::scf::SpinStationarityResidual(reference, data.focks[0], data.focks[1]);

    if (data.stationarityResidual > options.stationarityTolerance)
    {
        const std::string message =
            std::string(options.entry) + ": the spin reference is not stationary - max|2 F_ai| = " +
            std::to_string(data.stationarityResidual) + " exceeds the tolerance " +
            std::to_string(options.stationarityTolerance) +
            "; tighten scf.convergence.orbital_gradient and rerun";

        if (options.stationarityRefusal != nullptr &&
            options.stationarityRefusal->id == refusal::kHessianReferenceNotStationary.id)
        {
            return std::unexpected(qcx::Refuse(refusal::kHessianReferenceNotStationary, message));
        }

        return std::unexpected(qcx::Refuse(refusal::kResponseReferenceNotStationary, message));
    }

    const std::size_t numOccupiedAlpha = reference.numAlpha;
    const std::size_t numOccupiedBeta = reference.numBeta;
    const std::size_t numVirtualAlpha = numBasis - numOccupiedAlpha;
    const std::size_t numVirtualBeta = numBasis - numOccupiedBeta;
    const Eigen::MatrixXd occupiedAlpha =
        reference.coefficientsAlpha.leftCols(static_cast<Eigen::Index>(numOccupiedAlpha));
    const Eigen::MatrixXd virtualAlpha =
        reference.coefficientsAlpha.rightCols(static_cast<Eigen::Index>(numVirtualAlpha));
    const Eigen::MatrixXd occupiedBeta =
        reference.coefficientsBeta.leftCols(static_cast<Eigen::Index>(numOccupiedBeta));
    const Eigen::MatrixXd virtualBeta =
        reference.coefficientsBeta.rightCols(static_cast<Eigen::Index>(numVirtualBeta));
    const Eigen::MatrixXd alphaMo =
        reference.coefficientsAlpha.transpose() * data.focks[0] * reference.coefficientsAlpha;
    const Eigen::MatrixXd betaMo =
        reference.coefficientsBeta.transpose() * data.focks[1] * reference.coefficientsBeta;

    qcx::response::SpinBlocks alphaBlocks;
    alphaBlocks.occupied = occupiedAlpha;
    alphaBlocks.virtuals = virtualAlpha;
    alphaBlocks.fockOcc = alphaMo.topLeftCorner(static_cast<Eigen::Index>(numOccupiedAlpha),
                                                static_cast<Eigen::Index>(numOccupiedAlpha));
    alphaBlocks.fockVir = alphaMo.bottomRightCorner(static_cast<Eigen::Index>(numVirtualAlpha),
                                                    static_cast<Eigen::Index>(numVirtualAlpha));

    qcx::response::SpinBlocks betaBlocks;
    betaBlocks.occupied = occupiedBeta;
    betaBlocks.virtuals = virtualBeta;
    betaBlocks.fockOcc = betaMo.topLeftCorner(static_cast<Eigen::Index>(numOccupiedBeta),
                                              static_cast<Eigen::Index>(numOccupiedBeta));
    betaBlocks.fockVir = betaMo.bottomRightCorner(static_cast<Eigen::Index>(numVirtualBeta),
                                                  static_cast<Eigen::Index>(numVirtualBeta));

    data.response.alpha = std::move(alphaBlocks);
    data.response.beta = std::move(betaBlocks);
    data.response.densityAlpha = reference.densityAlpha;
    data.response.densityBeta = reference.densityBeta;
    data.response.exchange = data.exchange;
    data.response.stationarityResidual = data.stationarityResidual;
    return data;
}

qcx::Result<std::shared_ptr<const qcx::response::ResponseBuilder>> MakeRouteBuilder(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::integrals::EriDenseOptions& eri,
    const ResponseRouteOptions& route) {
    qcx::response::ResponseBuilderOptions options =
        route.builder.value_or(qcx::response::ResponseBuilderOptions{});
    options.accuracy = eri.accuracy;
    options.useDensityScreening = eri.screen;
    options.usePerElementScreening = eri.screen;
    options.maxBatchBytes = eri.maxBatchBytes;
    return qcx::response::CreateResponseBuilder(molecule, basisSet, options);
}

qcx::response::ExcitationStorage KeyedStorage(
    const qcx::response::ExcitationStorage& storage,
    const qcx::response::ResponseReferenceIdentity& identity,
    const qcx::response::ResponseBuilder& builder) {
    qcx::response::ExcitationStorage keyed = storage;
    keyed.runKey = "geometry=" + std::to_string(identity.geometry) +
                   " density=" + std::to_string(identity.density) +
                   " coulomb=" + std::string(qcx::response::ToString(builder.Coulomb())) +
                   " exchange=" + std::string(qcx::response::ToString(builder.Exchange())) + " " +
                   storage.runKey;
    return keyed;
}

ResponseRouteRecord RecordRoute(const qcx::response::ResponseBuilder& builder,
                                const qcx::response::ExcitationResult& solved) {
    ResponseRouteRecord record;
    record.coulomb = builder.Coulomb();
    record.exchange = builder.Exchange();
    record.builderWork = builder.Work();
    record.storage = solved.storage;
    record.resumedIterations = solved.resumedIterations;
    return record;
}

qcx::Result<std::optional<qcx::grid::XcKernelMany>> BuildSpinKernel(
    const qcx::scf::SpinGradientReference& reference,
    const SpinReferenceData& data,
    const std::optional<TotalGradientXcOptions>& xc) {
    if (!xc.has_value())
    {
        return std::optional<qcx::grid::XcKernelMany>{};
    }

    if (data.engine == nullptr)
    {
        return std::unexpected(Invalid("spin reference: the grid engine is missing"));
    }

    auto kernel =
        qcx::grid::XcKernelMany::Create(*data.engine,
                                        reference.densityAlpha,
                                        reference.densityBeta,
                                        qcx::grid::XcKernelSettings{xc->screeningTolerance});

    if (!kernel.has_value())
    {
        return std::unexpected(kernel.error());
    }

    return std::optional<qcx::grid::XcKernelMany>(std::move(*kernel));
}

} // namespace qcx::properties::internal
