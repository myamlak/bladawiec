// The closed-shell analytic nuclear Hessian in the first-order form
//     H_xy = E_xy|_D - Tr(W S^xy) + 1/2 (T_xy + T_yx),
//     T_xy = Tr(F^x D^(y)) - Tr(W^(y) S^x),
// with E_xy|_D the fixed-density second derivative, W = 1/2 D F D, and the
// coupled-perturbed density response from the corrected CPHF equation.

#include "qcx/properties/hessian.hpp"

#include "internal/fitted_response.hpp"
#include "internal/fock_response.hpp"
#include "internal/hessian_symmetry.hpp"
#include "internal/hessian_terms.hpp"
#include "internal/reference_validation.hpp"
#include "qcx/grid/geometry_translation.hpp"
#include "qcx/grid/xc_gradient.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_gradient.hpp"
#include "qcx/grid/xc_kernel_many.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/ri_gradient.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/response/block_solver.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/response/response_gradient.hpp"
#include "qcx/scf/symmetry_labels.hpp"
#include "qcx/symmetry/character_tables.hpp"
#include "qcx/symmetry/detection.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <excgrid/grid_derivatives.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace qcx::properties {
namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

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

} // namespace

namespace {

qcx::Result<TotalHessian> ComputeTotalHessianCore(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const TotalHessianOptions& options,
    std::vector<Eigen::MatrixXd>* densityDerivativesOut,
    internal::HessianResponseRoute responseRoute = internal::HessianResponseRoute::kMatch,
    const internal::HessianRiProviderForTesting* riProvider = nullptr) {
    if (!(options.stationarityTolerance > 0.0) || !(options.responseTolerance > 0.0) ||
        options.responseMaxIterations == 0 || options.responseBatchSize == 0)
    {
        return std::unexpected(
            Invalid("total hessian: the stationarity gate and the response solver's "
                    "tolerance and limits must be positive"));
    }

    if (molecule.ElectronCount() % 2 != 0 || molecule.Multiplicity() != 1)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kHessianOpenShell,
                        "total hessian: the closed-shell Hessian serves RHF and RKS references; "
                        "this molecule is open shell"));
    }

    auto validated = internal::ValidateClosedShellReference(molecule, reference, "total hessian");

    if (!validated.has_value())
    {
        return std::unexpected(validated.error());
    }

    const std::size_t numBasis = reference.numBasisFunctions;
    const std::size_t numOccupied = reference.numOccupied;
    const std::size_t numVirtual = reference.numVirtual;
    const std::size_t numOrbitals = numOccupied + numVirtual;
    const std::size_t displacements = 3 * molecule.AtomCount();
    const Eigen::Index occupied = static_cast<Eigen::Index>(numOccupied);
    const Eigen::Index virtuals = static_cast<Eigen::Index>(numVirtual);
    const Eigen::Index orbitals = static_cast<Eigen::Index>(numOrbitals);
    const std::size_t dimension = numOccupied * numVirtual;

    auto densityTensor = MatrixTensor(reference.density);

    if (!densityTensor.has_value())
    {
        return std::unexpected(densityTensor.error());
    }

    std::unique_ptr<qcx::grid::XcGridEngine> engine;
    std::unique_ptr<excgrid::GridDerivativeProvider> provider;
    std::unique_ptr<qcx::grid::XcKernelMany> kernel;
    std::optional<qcx::grid::XcKernelDerivativeBlock> xcBlock;
    std::optional<ResponseReferenceKohnSham> kohnSham;
    double exchangeFraction = 1.0;

    const Eigen::MatrixXd coefficients = reference.coefficients.leftCols(orbitals);

    if (options.xc.has_value())
    {
        const TotalGradientXcOptions& xcOptions = *options.xc;
        auto created = qcx::grid::XcGridEngine::Create(
            molecule, basisSet, xcOptions.functional, xcOptions.grid);

        if (!created.has_value())
        {
            return std::unexpected(created.error());
        }

        engine = std::make_unique<qcx::grid::XcGridEngine>(std::move(*created));

        if (engine->AOCount() != numBasis)
        {
            return std::unexpected(
                Invalid("total hessian: the basis set spans " + std::to_string(engine->AOCount()) +
                        " basis functions but the reference states " + std::to_string(numBasis) +
                        "; the reference belongs to another basis"));
        }

        const Eigen::MatrixXd halfDensity = 0.5 * reference.density;
        auto evaluation = engine->EvaluateScreened(
            halfDensity, halfDensity, xcOptions.screeningTolerance, xcOptions.batch);

        if (!evaluation.has_value())
        {
            return std::unexpected(evaluation.error());
        }

        auto geometry = qcx::grid::ToExcgridGeometry(molecule);

        if (!geometry.has_value())
        {
            return std::unexpected(geometry.error());
        }

        auto builtProvider =
            excgrid::CreateGridDerivativeProvider(*geometry,
                                                  qcx::grid::ToExcgridParams(xcOptions.grid),
                                                  excgrid::DerivativeOrder::kSecond);

        if (!builtProvider.has_value())
        {
            return std::unexpected(qcx::grid::TranslateExcgridError(
                builtProvider.error(), "total hessian: the grid's derivative provider failed"));
        }

        provider = std::move(*builtProvider);
        exchangeFraction = engine->Functional().ExchangeFraction();
        kohnSham = ResponseReferenceKohnSham{
            exchangeFraction, 0.5 * (evaluation->potentialAlpha + evaluation->potentialBeta)};
    }

    if (options.route == TwoElectronGradientRoute::kQfmm ||
        options.route == TwoElectronGradientRoute::kSnK)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kHessianBuilderUnserved,
                        "total hessian: the closed-shell Hessian serves the direct and ri_j_link "
                        "two-electron routes; the requested builder is not served"));
    }

    if (options.route == TwoElectronGradientRoute::kRiJk)
    {
        if (exchangeFraction != 0.0)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kHessianRiJkExchangeUnserved,
                "total hessian: the ri_jk route with nonzero exact exchange needs an RI-K "
                "Hessian and RI-K response action, which are not implemented"));
        }

        return std::unexpected(
            qcx::Refuse(refusal::kHessianBuilderUnserved,
                        "total hessian: the ri_jk route is not served by the fitted Hessian"));
    }

    const bool fittedGround = options.route == TwoElectronGradientRoute::kRiJLink;

    if (fittedGround && (!options.ri.has_value() || options.ri->auxBasis == nullptr))
    {
        return std::unexpected(
            Invalid("total hessian: a fitted two-electron route needs the auxiliary basis the "
                    "SCF fitted with; none was given, and a Hessian of another fit would "
                    "differentiate an energy the reference did not converge"));
    }

    if (reference.oneBodyTermDigest != 0)
    {
        if (fittedGround)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kHessianRiOneBodyMismatch,
                "total hessian: the reference was converged with one-body terms (digest " +
                    std::to_string(reference.oneBodyTermDigest) +
                    "), which the RI-J Hessian cannot reconstruct from its own context"));
        }

        return std::unexpected(
            qcx::Refuse(refusal::kHessianOneBodyTermsUnserved,
                        "total hessian: the reference was converged with one-body terms, which the "
                        "closed-shell Hessian does not serve yet"));
    }

    if (fittedGround)
    {
        const qcx::scf::ScfFockProvenance& provenance = reference.fockProvenance;
        std::string mismatch;

        if (provenance.family != "ri_j_link")
        {
            mismatch = "the reference builder family is '" +
                       (provenance.family.empty() ? std::string("<absent>") : provenance.family) +
                       "', not 'ri_j_link'";
        } else if (provenance.auxiliaryBasisDigest !=
                   qcx::basisset::BasisSetDigest(*options.ri->auxBasis))
        {
            mismatch = "the reference auxiliary-basis digest " +
                       std::to_string(provenance.auxiliaryBasisDigest) +
                       " differs from the Hessian auxiliary basis's digest " +
                       std::to_string(qcx::basisset::BasisSetDigest(*options.ri->auxBasis));
        } else if (provenance.metricFloorEpsilon != options.ri->metricFloorEpsilon)
        {
            mismatch = "the reference metric floor " +
                       std::to_string(provenance.metricFloorEpsilon) +
                       " differs from the Hessian metric floor " +
                       std::to_string(options.ri->metricFloorEpsilon);
        } else if (provenance.accuracyPreset !=
                   std::string(qcx::integrals::AccuracyPresetName(options.eri.accuracy)))
        {
            mismatch = "the reference accuracy preset '" +
                       (provenance.accuracyPreset.empty() ? std::string("<absent>")
                                                          : provenance.accuracyPreset) +
                       "' differs from the Hessian accuracy preset '" +
                       qcx::integrals::AccuracyPresetName(options.eri.accuracy) + "'";
        }

        if (!mismatch.empty())
        {
            return std::unexpected(qcx::Refuse(
                refusal::kHessianRiReferenceProvenanceMissing,
                "total hessian: the RI-J reference carries no compatible builder provenance: " +
                    mismatch));
        }

        if (provenance.oneBodyTermDigest != reference.oneBodyTermDigest)
        {
            return std::unexpected(qcx::Refuse(refusal::kHessianRiOneBodyMismatch,
                                               "total hessian: the reference one-body digest " +
                                                   std::to_string(reference.oneBodyTermDigest) +
                                                   " differs from the provenance one-body digest " +
                                                   std::to_string(provenance.oneBodyTermDigest)));
        }
    }

    const bool responseUsesFitted =
        responseRoute == internal::HessianResponseRoute::kMatch
            ? fittedGround
            : responseRoute == internal::HessianResponseRoute::kFittedRiJ;

    if (responseUsesFitted && (!options.ri.has_value() || options.ri->auxBasis == nullptr))
    {
        return std::unexpected(
            Invalid("total hessian: the fitted response route needs the auxiliary basis the "
                    "response action fits with; none was given"));
    }

    std::optional<internal::FittedResponseContext> fittedContext;

    if (fittedGround || responseUsesFitted)
    {
        internal::FittedResponseSettings settings;
        settings.route = TwoElectronGradientRoute::kRiJLink;
        settings.auxBasis = options.ri->auxBasis;
        settings.metricFloorEpsilon = options.ri->metricFloorEpsilon;
        settings.accuracy = options.eri.accuracy;
        settings.maxBatchBytes = options.eri.maxBatchBytes;

        if (riProvider != nullptr)
        {
            if (riProvider->builder == nullptr)
            {
                return std::unexpected(
                    Invalid("total hessian: the test RI provider carries no builder"));
            }

            std::shared_ptr<const qcx::integrals::RiJkFockBuilder> builder(
                riProvider->builder, [](const qcx::integrals::RiJkFockBuilder*) {});
            auto created = internal::FittedResponseContext::CreateWithBuilderForTesting(
                molecule, basisSet, numBasis, settings, std::move(builder));

            if (!created.has_value())
            {
                return std::unexpected(created.error());
            }

            fittedContext.emplace(std::move(*created));
        } else
        {
            auto created =
                internal::FittedResponseContext::Create(molecule, basisSet, numBasis, settings);

            if (!created.has_value())
            {
                return std::unexpected(created.error());
            }

            fittedContext.emplace(std::move(*created));
        }
    }

    std::optional<qcx::response::ResponseReference> pairedReference;

    if (fittedGround)
    {
        auto validated = internal::ValidateClosedShellReference(molecule, reference);

        if (!validated.has_value())
        {
            return std::unexpected(validated.error());
        }

        auto fittedFock =
            fittedContext->ReferenceFock(reference.density,
                                         kohnSham.has_value() ? &kohnSham->potential : nullptr,
                                         exchangeFraction);

        if (!fittedFock.has_value())
        {
            return std::unexpected(fittedFock.error());
        }

        auto built = internal::BuildPairedReferenceFromFock(
            molecule, reference, *fittedFock, exchangeFraction, std::numeric_limits<double>::max());

        if (!built.has_value())
        {
            return std::unexpected(built.error());
        }

        pairedReference.emplace(std::move(*built));
    } else
    {
        TotalGradientOptions referenceOptions;
        referenceOptions.eri = options.eri;
        referenceOptions.stationarityTolerance = std::numeric_limits<double>::max();
        referenceOptions.route = TwoElectronGradientRoute::kExact;
        auto built =
            BuildResponseReference(molecule, basisSet, reference, referenceOptions, kohnSham);

        if (!built.has_value())
        {
            return std::unexpected(built.error());
        }

        pairedReference.emplace(std::move(*built));
    }

    if (pairedReference->stationarityResidual > options.stationarityTolerance)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kHessianReferenceNotStationary,
            "total hessian: the reference's orbital gradient max|2 F_ai| = " +
                std::to_string(pairedReference->stationarityResidual) +
                " exceeds the stationarity gate " + std::to_string(options.stationarityTolerance) +
                "; tighten scf.convergence.orbital_gradient (the SCF stopped with an energy "
                "change of " +
                std::to_string(reference.achievedEnergyDelta) + " and an RMS density change of " +
                std::to_string(reference.achievedRmsDensityChange) + ") and rerun"));
    }

    const Eigen::MatrixXd& fockOcc = pairedReference->alpha.fockOcc;
    const Eigen::MatrixXd& fockVir = pairedReference->alpha.fockVir;
    const Eigen::MatrixXd occupiedCoefficients = coefficients.leftCols(occupied);
    const Eigen::MatrixXd overlapWeight =
        2.0 * occupiedCoefficients * fockOcc * occupiedCoefficients.transpose();
    auto overlapWeightTensor = MatrixTensor(overlapWeight);

    if (!overlapWeightTensor.has_value())
    {
        return std::unexpected(overlapWeightTensor.error());
    }

    auto oneElectron = qcx::integrals::ComputeOneElectronHessian(
        molecule, basisSet, *densityTensor, *overlapWeightTensor);

    if (!oneElectron.has_value())
    {
        return std::unexpected(oneElectron.error());
    }

    const qcx::integrals::TwoElectronDensityPair pair{&reference.density, nullptr, 1.0, 0.5};
    qcx::integrals::TwoElectronHessianOptions twoElectronOptions;
    twoElectronOptions.accuracy = options.eri.accuracy;
    twoElectronOptions.useDensityScreening = options.useDensityScreening;
    const std::vector<double> screenCoefficients = RowMajor(coefficients);
    auto twoElectron = qcx::integrals::ComputeTwoElectronPairHessian(
        molecule,
        basisSet,
        std::span<const qcx::integrals::TwoElectronDensityPair>(&pair, 1),
        screenCoefficients,
        numOrbitals,
        twoElectronOptions);

    if (!twoElectron.has_value())
    {
        return std::unexpected(twoElectron.error());
    }

    std::optional<qcx::integrals::RiCoulombDerivative> riCoulombHessian;
    Eigen::MatrixXd coulombHessian;
    qcx::integrals::RiMetricGate metricGate;
    qcx::integrals::RiScreeningGate screeningGate;
    const auto metricFloorActive = [](const qcx::integrals::RiMetricGate& gate) {
        return gate.truncatedEigenvalues != 0 || !(gate.distanceToFloor > 0.0);
    };

    if (fittedGround)
    {
        qcx::integrals::RiCoulombDerivativeOptions derivativeOptions;
        derivativeOptions.order = 2;
        derivativeOptions.useDensityScreening = options.useDensityScreening;
        derivativeOptions.accuracy = options.eri.accuracy;
        derivativeOptions.metricFloorEpsilon = options.ri->metricFloorEpsilon;
        derivativeOptions.maxBatchBytes = options.eri.maxBatchBytes;
        auto derivative =
            riProvider != nullptr && riProvider->coulombDerivative
                ? riProvider->coulombDerivative(
                      molecule, basisSet, *densityTensor, derivativeOptions)
                : qcx::integrals::ComputeRiCoulombDerivative(
                      molecule, basisSet, *options.ri->auxBasis, *densityTensor, derivativeOptions);

        if (!derivative.has_value())
        {
            return std::unexpected(derivative.error());
        }

        metricGate = derivative->metricGate;
        screeningGate = derivative->screeningGate;

        if (metricFloorActive(metricGate))
        {
            return std::unexpected(qcx::Refuse(
                refusal::kHessianRiMetricFloorActive,
                "total hessian: the RI-J auxiliary metric has " +
                    std::to_string(metricGate.truncatedEigenvalues) +
                    " eigenvalue(s) at or below the floor " +
                    std::to_string(metricGate.floorThreshold) + " (smallest retained " +
                    std::to_string(metricGate.smallestRetainedEigenvalue) +
                    "); the analytic Hessian does not differentiate an active metric truncation"));
        }

        if (screeningGate.active && screeningGate.boundary)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kHessianRiScreenBoundary,
                "total hessian: an RI-J derivative task sits within relative margin " +
                    std::to_string(screeningGate.minimumRelativeMargin) +
                    " of the screening threshold " + std::to_string(screeningGate.threshold) +
                    "; the retained set can change under displacement"));
        }

        coulombHessian = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(displacements),
                                               static_cast<Eigen::Index>(displacements));

        for (std::size_t row = 0; row < displacements; ++row)
        {
            for (std::size_t column = 0; column < displacements; ++column)
            {
                coulombHessian(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                    derivative->values(static_cast<Eigen::Index>(row * displacements + column));
            }
        }

        riCoulombHessian = std::move(*derivative);
    } else
    {
        coulombHessian = twoElectron->coulombHessian;
    }

    Eigen::MatrixXd explicitHessian = oneElectron->kineticHessian + oneElectron->nuclearHessian -
                                      oneElectron->overlapHessian + coulombHessian -
                                      exchangeFraction * twoElectron->exchangeHessian +
                                      internal::NuclearRepulsionHessian(molecule);

    if (options.xc.has_value())
    {
        const TotalGradientXcOptions& xcOptions = *options.xc;
        const Eigen::MatrixXd halfDensity = 0.5 * reference.density;
        const auto thresholds = qcx::grid::XcIntegrationThresholds::FromEnergyPath(
            xcOptions.grid, xcOptions.screeningTolerance);
        auto motion = qcx::grid::EvaluateXcGridMotionHessian(
            *engine, halfDensity, halfDensity, *provider, thresholds);

        if (!motion.has_value())
        {
            return std::unexpected(motion.error());
        }

        explicitHessian += motion->hessian;

        auto block = qcx::grid::EvaluateXcKernelDerivativeBlock(
            *engine,
            *provider,
            coefficients,
            reference.density,
            numOccupied,
            numVirtual,
            qcx::grid::XcKernelSettings{xcOptions.screeningTolerance});

        if (!block.has_value())
        {
            return std::unexpected(block.error());
        }

        xcBlock = std::move(*block);
        auto createdKernel = qcx::grid::XcKernelMany::Create(
            *engine,
            halfDensity,
            halfDensity,
            qcx::grid::XcKernelSettings{xcOptions.screeningTolerance});

        if (!createdKernel.has_value())
        {
            return std::unexpected(createdKernel.error());
        }

        kernel = std::make_unique<qcx::grid::XcKernelMany>(std::move(*createdKernel));
    }

    if (options.dispersion.has_value())
    {
        auto dispersion = qcx::dispersion::EvaluateDispersionHessian(molecule, *options.dispersion);

        if (!dispersion.has_value())
        {
            return std::unexpected(dispersion.error());
        }

        explicitHessian += dispersion->hessian;
    }

    auto oneDerivative = qcx::integrals::ComputeOneElectronFockDerivative(
        molecule, basisSet, RowMajor(coefficients), numOccupied, numVirtual);

    if (!oneDerivative.has_value())
    {
        return std::unexpected(oneDerivative.error());
    }

    qcx::integrals::TwoElectronFockDerivativeOptions twoDerivativeOptions;
    twoDerivativeOptions.accuracy = options.eri.accuracy;
    twoDerivativeOptions.useDensityScreening = options.useDensityScreening;
    auto twoDerivative = qcx::integrals::ComputeTwoElectronFockDerivative(molecule,
                                                                          basisSet,
                                                                          *densityTensor,
                                                                          RowMajor(coefficients),
                                                                          numOccupied,
                                                                          numVirtual,
                                                                          twoDerivativeOptions);

    if (!twoDerivative.has_value())
    {
        return std::unexpected(twoDerivative.error());
    }

    std::optional<qcx::integrals::RiCoulombFockDerivative> riDerivative;

    if (fittedGround)
    {
        qcx::integrals::RiCoulombFockDerivativeOptions derivativeOptions;
        derivativeOptions.accuracy = options.eri.accuracy;
        derivativeOptions.useDensityScreening = options.useDensityScreening;
        derivativeOptions.metricFloorEpsilon = options.ri->metricFloorEpsilon;
        derivativeOptions.maxBatchBytes = options.eri.maxBatchBytes;
        auto derivative =
            riProvider != nullptr && riProvider->fockDerivative
                ? riProvider->fockDerivative(molecule,
                                             basisSet,
                                             *densityTensor,
                                             std::span<const double>(RowMajor(coefficients)),
                                             numOccupied,
                                             numVirtual,
                                             derivativeOptions)
                : qcx::integrals::ComputeRiCoulombFockDerivative(molecule,
                                                                 basisSet,
                                                                 *options.ri->auxBasis,
                                                                 *densityTensor,
                                                                 RowMajor(coefficients),
                                                                 numOccupied,
                                                                 numVirtual,
                                                                 derivativeOptions);

        if (!derivative.has_value())
        {
            return std::unexpected(derivative.error());
        }

        if (metricFloorActive(derivative->metricGate))
        {
            return std::unexpected(
                qcx::Refuse(refusal::kHessianRiMetricFloorActive,
                            "total hessian: the RI-J derivative Fock metric has " +
                                std::to_string(derivative->metricGate.truncatedEigenvalues) +
                                " eigenvalue(s) at or below the floor " +
                                std::to_string(derivative->metricGate.floorThreshold)));
        }

        if (derivative->screeningGate.active && derivative->screeningGate.boundary)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kHessianRiScreenBoundary,
                "total hessian: a second RI-J derivative task sits within relative margin " +
                    std::to_string(derivative->screeningGate.minimumRelativeMargin) +
                    " of the screening threshold"));
        }

        if (derivative->screeningGate.active)
        {
            screeningGate = derivative->screeningGate;
        }

        riDerivative = std::move(*derivative);
    }

    const Eigen::MatrixXd& coulombOccupiedVirtual =
        fittedGround ? riDerivative->occupiedVirtual : twoDerivative->coulombOccupiedVirtual;
    const Eigen::MatrixXd& coulombOccupiedOccupied =
        fittedGround ? riDerivative->occupiedOccupied : twoDerivative->coulombOccupiedOccupied;
    const std::string builderFamily = fittedGround ? "ri_j_link" : "direct";
    const double metricFloorEpsilon = fittedGround ? options.ri->metricFloorEpsilon : 0.0;
    const double riCoulombEnergy = riCoulombHessian ? riCoulombHessian->energy : 0.0;
    const std::size_t riCoulombTensorQuartets =
        riCoulombHessian ? riCoulombHessian->counts.tensorQuartets : 0;
    const std::size_t riCoulombMetricQuartets =
        riCoulombHessian ? riCoulombHessian->counts.metricQuartets : 0;
    const std::size_t riFockDerivativeTensorQuartets =
        riDerivative ? riDerivative->counts.tensorQuartets : 0;

    std::vector<Eigen::MatrixXd> overlapDerivative(displacements);
    std::vector<Eigen::MatrixXd> fockOccDerivative(displacements);
    std::vector<std::vector<double>> rawRightHandSide(displacements,
                                                      std::vector<double>(dimension, 0.0));
    std::vector<Eigen::MatrixXd> symmetricOverlapDensity(displacements);
    const std::vector<double>& derivativeOverlap = oneDerivative->moOverlapDerivative;
    const std::size_t overlapBlock = numOrbitals * numOrbitals;
    const Eigen::MatrixXd& referenceOcc = fockOcc;

    for (std::size_t coordinate = 0; coordinate < displacements; ++coordinate)
    {
        Eigen::MatrixXd overlapMatrix(orbitals, orbitals);

        for (std::size_t p = 0; p < numOrbitals; ++p)
        {
            for (std::size_t q = 0; q < numOrbitals; ++q)
            {
                overlapMatrix(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q)) =
                    derivativeOverlap[coordinate * overlapBlock + p * numOrbitals + q];
            }
        }

        overlapDerivative[coordinate] = std::move(overlapMatrix);

        Eigen::MatrixXd foo = Eigen::MatrixXd::Zero(occupied, occupied);

        for (std::size_t i = 0; i < numOccupied; ++i)
        {
            for (std::size_t j = 0; j < numOccupied; ++j)
            {
                const Eigen::Index row = static_cast<Eigen::Index>(coordinate * numOccupied + i);
                double value =
                    oneDerivative->occupiedOccupied(row, static_cast<Eigen::Index>(j)) +
                    coulombOccupiedOccupied(row, static_cast<Eigen::Index>(j)) -
                    0.5 * exchangeFraction *
                        twoDerivative->exchangeOccupiedOccupied(row, static_cast<Eigen::Index>(j));

                if (xcBlock.has_value())
                {
                    value += xcBlock->OccupiedOccupiedAt(coordinate, i, j);
                }

                foo(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = value;
            }
        }

        fockOccDerivative[coordinate] = std::move(foo);

        for (std::size_t i = 0; i < numOccupied; ++i)
        {
            for (std::size_t a = 0; a < numVirtual; ++a)
            {
                const Eigen::Index row = static_cast<Eigen::Index>(coordinate * numVirtual + a);
                double value =
                    oneDerivative->occupiedVirtual(row, static_cast<Eigen::Index>(i)) +
                    coulombOccupiedVirtual(row, static_cast<Eigen::Index>(i)) -
                    0.5 * exchangeFraction *
                        twoDerivative->exchangeOccupiedVirtual(row, static_cast<Eigen::Index>(i));

                if (xcBlock.has_value())
                {
                    value += xcBlock->At(coordinate, i, a);
                }

                rawRightHandSide[coordinate][i * numVirtual + a] = value;
            }
        }

        const Eigen::MatrixXd overlapOcc = overlapDerivative[coordinate].block(
            static_cast<Eigen::Index>(0), static_cast<Eigen::Index>(0), occupied, occupied);
        symmetricOverlapDensity[coordinate] =
            -2.0 * occupiedCoefficients * overlapOcc * occupiedCoefficients.transpose();
    }

    qcx::integrals::FockBuildOptions fockBuildOptions;
    fockBuildOptions.accuracy = options.eri.accuracy;
    fockBuildOptions.maxBatchBytes = options.eri.maxBatchBytes;
    fockBuildOptions.useDensityScreening = options.eri.screen;
    fockBuildOptions.usePerElementScreening = options.eri.screen;
    fockBuildOptions.useCertifiedMixedPrecision = false;
    auto fockResponse =
        internal::FockResponse::Create(molecule,
                                       basisSet,
                                       numBasis,
                                       exchangeFraction,
                                       kernel.get(),
                                       fockBuildOptions,
                                       responseUsesFitted ? fittedContext->Builder() : nullptr);

    if (!fockResponse.has_value())
    {
        return std::unexpected(fockResponse.error());
    }

    // R^x = FockResponse(Dsym_oo^x), the response of the occupied-occupied
    // symmetric overlap density, needed by the CPHF right-hand side and by
    // Tr(W^(y) S^x).
    auto responseOfOverlapDensity = fockResponse->Apply(numBasis, symmetricOverlapDensity);

    if (!responseOfOverlapDensity.has_value())
    {
        return std::unexpected(responseOfOverlapDensity.error());
    }

    std::vector<Eigen::MatrixXd> responseOverlapMono(displacements);

    for (std::size_t coordinate = 0; coordinate < displacements; ++coordinate)
    {
        responseOverlapMono[coordinate] =
            coefficients.transpose() * (*responseOfOverlapDensity)[coordinate] * coefficients;
    }

    // The named right-hand-side contributions' column norms, in the Cartesian
    // basis: invariant under the SALC change of basis, so both response paths
    // record the same quantities.
    double cartesianSkeletonNorm = 0.0;
    double cartesianOrbitalNorm = 0.0;
    double cartesianDensityNorm = 0.0;

    for (std::size_t coordinate = 0; coordinate < displacements; ++coordinate)
    {
        double skeletonSquared = 0.0;

        for (std::size_t k = 0; k < dimension; ++k)
        {
            skeletonSquared += rawRightHandSide[coordinate][k] * rawRightHandSide[coordinate][k];
        }

        const Eigen::MatrixXd orbitalMatrix =
            -overlapDerivative[coordinate].block(occupied, 0, virtuals, occupied) * referenceOcc;
        const Eigen::MatrixXd densityBlock =
            responseOverlapMono[coordinate].block(occupied, 0, virtuals, occupied);
        cartesianSkeletonNorm = std::max(cartesianSkeletonNorm, std::sqrt(skeletonSquared));
        cartesianOrbitalNorm = std::max(cartesianOrbitalNorm, orbitalMatrix.norm());
        cartesianDensityNorm = std::max(cartesianDensityNorm, densityBlock.norm());
    }

    // The symmetry-adapted path: when the computational group is not C1 and
    // the flag is on, the Cartesian derivative blocks are transformed to
    // SALCs and the coupled-perturbed solves run per irrep block.
    if (options.symmetryAdapted)
    {
        const auto analysis = qcx::symmetry::DetectPointGroup(molecule);

        if (analysis.computational != qcx::symmetry::PointGroup::kC1)
        {
            auto symmetry = internal::BuildHessianSymmetry(molecule, analysis);

            if (!symmetry.has_value())
            {
                return std::unexpected(symmetry.error());
            }

            if (options.xc.has_value() && !symmetry->operationsAxisAligned)
            {
                return std::unexpected(qcx::Refuse(
                    refusal::kHessianGridNotSymmetric,
                    "total hessian: the symmetry-adapted path needs a grid invariant under the "
                    "computational group; this molecule's symmetry elements are not aligned with "
                    "the lab grid axes, so the grid-motion Hessian breaks the symmetry; use the "
                    "Cartesian path (symmetryAdapted = false)"));
            }

            const auto& table = qcx::symmetry::CharacterTableFor(symmetry->group);
            const int order = table.order;
            auto labels =
                qcx::scf::LabelVectors(coefficients, molecule, basisSet, symmetry->orbitalAnalysis);

            if (!labels.has_value())
            {
                return std::unexpected(labels.error());
            }

            if (labels->size() != numOrbitals)
            {
                return std::unexpected(Invalid("total hessian: the orbital labelling returned " +
                                               std::to_string(labels->size()) + " labels for " +
                                               std::to_string(numOrbitals) + " orbitals"));
            }

            std::vector<int> orbitalIrrep(numOrbitals, -1);
            std::vector<std::size_t> unknownOrbitals;

            for (std::size_t p = 0; p < numOrbitals; ++p)
            {
                const qcx::scf::VectorLabel& label = (*labels)[p];

                int tableRow = -1;

                if (label.outcome == qcx::scf::LabelOutcome::kDetermined && label.irrepIndex >= 0)
                {
                    for (int row = 0; row < order; ++row)
                    {
                        if (table.irrepLabels[static_cast<std::size_t>(row)] == label.label)
                        {
                            tableRow = row;
                            break;
                        }
                    }
                }

                if (tableRow < 0)
                {
                    unknownOrbitals.push_back(p);
                } else
                {
                    orbitalIrrep[p] = tableRow;
                }
            }

            if (!unknownOrbitals.empty())
            {
                std::string named;

                for (const std::size_t orbital : unknownOrbitals)
                {
                    named += (named.empty() ? "" : ", ") + std::to_string(orbital);
                }

                return std::unexpected(qcx::Refuse(
                    refusal::kHessianOrbitalIrrepUnknown,
                    "total hessian: the symmetry-adapted path needs a determined irrep label "
                    "for every occupied and virtual orbital; unknown for orbitals " +
                        named));
            }

            std::vector<std::vector<int>> product(
                static_cast<std::size_t>(order),
                std::vector<int>(static_cast<std::size_t>(order), -1));

            for (int left = 0; left < order; ++left)
            {
                for (int right = 0; right < order; ++right)
                {
                    for (int row = 0; row < order; ++row)
                    {
                        bool matches = true;

                        for (int g = 0; g < order; ++g)
                        {
                            if (table.characters[static_cast<std::size_t>(row)]
                                                [static_cast<std::size_t>(g)] !=
                                table.characters[static_cast<std::size_t>(left)]
                                                [static_cast<std::size_t>(g)] *
                                    table.characters[static_cast<std::size_t>(right)]
                                                    [static_cast<std::size_t>(g)])
                            {
                                matches = false;
                                break;
                            }
                        }

                        if (matches)
                        {
                            product[static_cast<std::size_t>(left)]
                                   [static_cast<std::size_t>(right)] = row;
                            break;
                        }
                    }
                }
            }

            const Eigen::MatrixXd& basis = symmetry->salcBasis;
            std::vector<Eigen::MatrixXd> salcOverlap(displacements);
            std::vector<Eigen::MatrixXd> salcFockOcc(displacements);
            std::vector<Eigen::MatrixXd> salcResponse(displacements);
            std::vector<std::vector<double>> salcRaw(displacements,
                                                     std::vector<double>(dimension, 0.0));

            for (std::size_t salc = 0; salc < displacements; ++salc)
            {
                Eigen::MatrixXd overlap = Eigen::MatrixXd::Zero(orbitals, orbitals);
                Eigen::MatrixXd fockOccSalc = Eigen::MatrixXd::Zero(occupied, occupied);
                Eigen::MatrixXd response = Eigen::MatrixXd::Zero(orbitals, orbitals);

                for (std::size_t y = 0; y < displacements; ++y)
                {
                    const double coefficient =
                        basis(static_cast<Eigen::Index>(y), static_cast<Eigen::Index>(salc));

                    if (coefficient == 0.0)
                    {
                        continue;
                    }

                    overlap += coefficient * overlapDerivative[y];
                    fockOccSalc += coefficient * fockOccDerivative[y];
                    response += coefficient * responseOverlapMono[y];

                    for (std::size_t k = 0; k < dimension; ++k)
                    {
                        salcRaw[salc][k] += coefficient * rawRightHandSide[y][k];
                    }
                }

                salcOverlap[salc] = std::move(overlap);
                salcFockOcc[salc] = std::move(fockOccSalc);
                salcResponse[salc] = std::move(response);
            }

            qcx::response::BlockSolveOptions solveOptions;
            solveOptions.residualTolerance = options.responseTolerance;
            solveOptions.maxIterations = options.responseMaxIterations;
            solveOptions.batchSize = options.responseBatchSize;

            Eigen::MatrixXd responseSalc = Eigen::MatrixXd::Zero(
                static_cast<Eigen::Index>(displacements), static_cast<Eigen::Index>(displacements));
            std::vector<std::size_t> iterations(displacements, 0);
            std::vector<double> residuals(displacements, 0.0);
            TotalHessianCounts counts;
            counts.oneElectronPairs = oneElectron->counts.orbitalPairs;
            counts.twoElectronQuartets = twoElectron->counts.quartets;
            counts.riCoulombTensorQuartets = riCoulombTensorQuartets;
            counts.riCoulombMetricQuartets = riCoulombMetricQuartets;
            counts.riFockDerivativeTensorQuartets = riFockDerivativeTensorQuartets;
            double asymmetry = 0.0;

            for (int irrep = 0; irrep < order; ++irrep)
            {
                const std::size_t irrepIndex = static_cast<std::size_t>(irrep);
                const std::size_t startCol = symmetry->blockStart[irrepIndex];
                const std::size_t endCol = symmetry->blockStart[irrepIndex + 1];
                const std::size_t blockSize = endCol - startCol;

                if (blockSize == 0)
                {
                    continue;
                }

                std::vector<std::size_t> active;

                for (std::size_t i = 0; i < numOccupied; ++i)
                {
                    for (std::size_t a = 0; a < numVirtual; ++a)
                    {
                        const int left = orbitalIrrep[i];
                        const int right = orbitalIrrep[numOccupied + a];
                        const int pair = product[static_cast<std::size_t>(left)]
                                                [static_cast<std::size_t>(right)];

                        if (pair == irrep)
                        {
                            active.push_back(i * numVirtual + a);
                        }
                    }
                }

                std::vector<std::vector<double>> amplitudes(blockSize,
                                                            std::vector<double>(dimension, 0.0));

                if (!active.empty())
                {
                    qcx::response::RotationSpace space;
                    space.occupiedAlpha = numOccupied;
                    space.virtualAlpha = numVirtual;
                    space.occupiedBeta = numOccupied;
                    space.virtualBeta = numVirtual;
                    space.coupling = qcx::response::SpinCoupling::kSinglet;
                    space.irrep = irrep;
                    space.activeIndices = active;
                    qcx::response::DirectPairedResponseOptions operatorOptions;
                    operatorOptions.accuracy = options.eri.accuracy;
                    operatorOptions.maxBatchBytes = options.eri.maxBatchBytes;
                    operatorOptions.useDensityScreening = options.eri.screen;
                    operatorOptions.usePerElementScreening = options.eri.screen;
                    operatorOptions.fittedBuilder =
                        responseUsesFitted ? fittedContext->Builder() : nullptr;
                    auto operatorPair = qcx::response::DirectPairedResponse::Create(
                        molecule, basisSet, *pairedReference, space, kernel.get(), operatorOptions);

                    if (!operatorPair.has_value())
                    {
                        return std::unexpected(operatorPair.error());
                    }

                    std::vector<std::vector<double>> rhs(blockSize,
                                                         std::vector<double>(active.size(), 0.0));

                    for (std::size_t local = 0; local < blockSize; ++local)
                    {
                        const std::size_t salc = startCol + local;
                        const Eigen::MatrixXd overlapVirtualOccupied =
                            salcOverlap[salc].block(occupied, 0, virtuals, occupied);
                        const Eigen::MatrixXd orbitalTerm = overlapVirtualOccupied * referenceOcc;

                        for (std::size_t entry = 0; entry < active.size(); ++entry)
                        {
                            const std::size_t index = active[entry];
                            const std::size_t i = index / numVirtual;
                            const std::size_t a = index % numVirtual;
                            const double skeleton = salcRaw[salc][index];
                            const double overlapOrbital = -orbitalTerm(
                                static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(i));
                            const double overlapDensity =
                                salcResponse[salc](static_cast<Eigen::Index>(numOccupied + a),
                                                   static_cast<Eigen::Index>(i));
                            rhs[local][entry] = -(skeleton + overlapOrbital + overlapDensity);
                        }
                    }

                    auto solvedBlock = qcx::response::SolveBlock(
                        *operatorPair, qcx::response::ResponseSymmetry::kPlus, rhs, solveOptions);

                    if (!solvedBlock.has_value())
                    {
                        return std::unexpected(solvedBlock.error());
                    }

                    for (std::size_t local = 0; local < blockSize; ++local)
                    {
                        for (std::size_t entry = 0; entry < active.size(); ++entry)
                        {
                            amplitudes[local][active[entry]] = solvedBlock->solutions[local][entry];
                        }

                        iterations[startCol + local] = solvedBlock->iterations[local];
                        residuals[startCol + local] = solvedBlock->residuals[local];
                    }

                    counts.responseBuilderCalls += solvedBlock->work.builderCalls;
                    counts.responseQuartetPasses += solvedBlock->work.quartetPasses;
                    counts.responseDensities += solvedBlock->work.densities;
                    counts.responseKernelCalls += solvedBlock->work.kernelCalls;
                    counts.responseGridPasses += solvedBlock->work.gridPasses;
                }

                Eigen::MatrixXd tBlock = Eigen::MatrixXd::Zero(
                    static_cast<Eigen::Index>(blockSize), static_cast<Eigen::Index>(blockSize));
                std::vector<Eigen::MatrixXd> overlapOccBlock(blockSize);
                std::vector<Eigen::MatrixXd> amplitudeMatricesBlock(blockSize);

                for (std::size_t sy = 0; sy < blockSize; ++sy)
                {
                    const std::size_t y = startCol + sy;
                    overlapOccBlock[sy] = salcOverlap[y].block(0, 0, occupied, occupied);
                    amplitudeMatricesBlock[sy] = Eigen::MatrixXd(virtuals, occupied);
                    const std::vector<double>& amplitude = amplitudes[sy];

                    for (std::size_t i = 0; i < numOccupied; ++i)
                    {
                        for (std::size_t a = 0; a < numVirtual; ++a)
                        {
                            amplitudeMatricesBlock[sy](static_cast<Eigen::Index>(a),
                                                       static_cast<Eigen::Index>(i)) =
                                amplitude[i * numVirtual + a];
                        }
                    }
                }

                for (std::size_t sx = 0; sx < blockSize; ++sx)
                {
                    const std::size_t x = startCol + sx;
                    const Eigen::MatrixXd& overlapX = salcOverlap[x];
                    const Eigen::MatrixXd& fockOccX = salcFockOcc[x];
                    const Eigen::MatrixXd& responseX = salcResponse[x];
                    const Eigen::MatrixXd& overlapOccX = overlapOccBlock[sx];
                    const Eigen::MatrixXd overlapVoX =
                        overlapX.block(occupied, 0, virtuals, occupied);
                    const Eigen::MatrixXd responseOccX =
                        responseX.topLeftCorner(occupied, occupied);
                    const Eigen::MatrixXd responseVoX =
                        responseX.block(occupied, 0, virtuals, occupied);

                    for (std::size_t sy = 0; sy < blockSize; ++sy)
                    {
                        const std::size_t y = startCol + sy;
                        const Eigen::MatrixXd& fockOccY = salcFockOcc[y];
                        const Eigen::MatrixXd& overlapOccY = overlapOccBlock[sy];
                        const std::vector<double>& amplitude = amplitudes[sy];
                        const Eigen::MatrixXd& amplitudeMatrix = amplitudeMatricesBlock[sy];
                        double traceFxDy = 0.0;

                        for (std::size_t k = 0; k < dimension; ++k)
                        {
                            traceFxDy += 4.0 * salcRaw[x][k] * amplitude[k];
                        }

                        traceFxDy -= 2.0 * overlapOccY.cwiseProduct(fockOccX).sum();
                        const double a1 =
                            (amplitudeMatrix * referenceOcc).cwiseProduct(overlapVoX).sum();
                        const double a2 =
                            (overlapOccY * referenceOcc).cwiseProduct(overlapOccX).sum();
                        const double a3 = fockOccY.cwiseProduct(overlapOccX).sum();
                        double a4 = overlapOccY.cwiseProduct(responseOccX).sum();

                        for (std::size_t i = 0; i < numOccupied; ++i)
                        {
                            for (std::size_t a = 0; a < numVirtual; ++a)
                            {
                                a4 -= 2.0 * amplitude[i * numVirtual + a] *
                                      responseVoX(static_cast<Eigen::Index>(a),
                                                  static_cast<Eigen::Index>(i));
                            }
                        }

                        const double a5 = (overlapOccY * referenceOcc + referenceOcc * overlapOccY)
                                              .cwiseProduct(overlapOccX)
                                              .sum();
                        const double traceWySx = 4.0 * (a1 - 0.5 * a2) + 2.0 * (a3 + a4 - 0.5 * a5);
                        tBlock(static_cast<Eigen::Index>(sx), static_cast<Eigen::Index>(sy)) =
                            traceFxDy - traceWySx;
                    }
                }

                const Eigen::MatrixXd symmetrized = 0.5 * (tBlock + tBlock.transpose());
                asymmetry =
                    std::max(asymmetry, (tBlock - tBlock.transpose()).cwiseAbs().maxCoeff());
                responseSalc.block(static_cast<Eigen::Index>(startCol),
                                   static_cast<Eigen::Index>(startCol),
                                   static_cast<Eigen::Index>(blockSize),
                                   static_cast<Eigen::Index>(blockSize)) = symmetrized;
            }

            Eigen::MatrixXd hessianSalc =
                basis.transpose() * explicitHessian * basis + responseSalc;
            hessianSalc = 0.5 * (hessianSalc + hessianSalc.transpose());
            Eigen::MatrixXd hessianCartesian = basis * hessianSalc * basis.transpose();
            hessianCartesian = 0.5 * (hessianCartesian + hessianCartesian.transpose());
            Eigen::MatrixXd responseCartesian = basis * responseSalc * basis.transpose();
            responseCartesian = 0.5 * (responseCartesian + responseCartesian.transpose());

            TotalHessian result;
            result.hessian = std::move(hessianCartesian);
            result.responseContraction = std::move(responseCartesian);
            result.responseAsymmetry = asymmetry;
            result.path = "irrep";
            result.gridSymmetric = !options.xc.has_value() || symmetry->operationsAxisAligned;
            result.hessianSalc = std::move(hessianSalc);
            result.irrepLabels.reserve(static_cast<std::size_t>(order));
            result.irrepBlockSizes.reserve(static_cast<std::size_t>(order));

            for (int irrep = 0; irrep < order; ++irrep)
            {
                const std::size_t irrepIndex = static_cast<std::size_t>(irrep);
                result.irrepLabels.emplace_back(table.irrepLabels[irrepIndex]);
                result.irrepBlockSizes.push_back(symmetry->blockStart[irrepIndex + 1] -
                                                 symmetry->blockStart[irrepIndex]);
            }

            result.stationarityResidual = pairedReference->stationarityResidual;
            result.rightHandSideSkeletonNorm = cartesianSkeletonNorm;
            result.rightHandSideOrbitalNorm = cartesianOrbitalNorm;
            result.rightHandSideDensityNorm = cartesianDensityNorm;
            result.responseIterations = std::move(iterations);
            result.responseResiduals = std::move(residuals);
            result.counts = counts;
            result.builderFamily = builderFamily;
            result.exchangeFraction = exchangeFraction;
            result.metricFloorEpsilon = metricFloorEpsilon;
            result.metricGate = metricGate;
            result.screeningGate = screeningGate;
            result.riCoulombEnergy = riCoulombEnergy;
            return result;
        }
    }

    // The corrected CPHF right-hand side:
    //   -[F^y_vo - S^y_vo F_oo + R^y_vo],
    // assembled through the response module's right-hand-side seam with the
    // three contributions named.
    std::vector<Eigen::MatrixXd> orbitalResponse(displacements);
    std::vector<Eigen::MatrixXd> densityResponse(displacements);

    for (std::size_t coordinate = 0; coordinate < displacements; ++coordinate)
    {
        const Eigen::MatrixXd overlapVirtualOccupied =
            overlapDerivative[coordinate].block(occupied, 0, virtuals, occupied);
        orbitalResponse[coordinate] = -overlapVirtualOccupied * referenceOcc;
        densityResponse[coordinate] =
            responseOverlapMono[coordinate].block(occupied, 0, virtuals, occupied);
    }

    const qcx::response::ResponseLayout responseLayout{numOccupied, numVirtual};
    auto rightHandSideSeam =
        qcx::response::NuclearDisplacementRightHandSide::Create(responseLayout, numBasis);

    if (!rightHandSideSeam.has_value())
    {
        return std::unexpected(rightHandSideSeam.error());
    }

    auto skeletonAdded =
        rightHandSideSeam->Add("skeleton",
                               [&rawRightHandSide, numOccupied, numVirtual](
                                   const qcx::response::FockDerivativeRequest& request,
                                   std::span<double> out) -> qcx::Result<void> {
                                   const std::size_t coordinate = 3 * request.displacement.atom +
                                                                  request.displacement.direction;
                                   const std::size_t dimension = numOccupied * numVirtual;

                                   for (std::size_t k = 0; k < dimension; ++k)
                                   {
                                       out[k] += rawRightHandSide[coordinate][k];
                                   }

                                   return {};
                               });

    if (!skeletonAdded.has_value())
    {
        return std::unexpected(skeletonAdded.error());
    }

    const auto addBlockContribution = [&](std::string_view name,
                                          const std::vector<Eigen::MatrixXd>& blocks) {
        return rightHandSideSeam->Add(
            name,
            [&blocks, numOccupied, numVirtual](const qcx::response::FockDerivativeRequest& request,
                                               std::span<double> out) -> qcx::Result<void> {
                const std::size_t coordinate =
                    3 * request.displacement.atom + request.displacement.direction;

                for (std::size_t i = 0; i < numOccupied; ++i)
                {
                    for (std::size_t a = 0; a < numVirtual; ++a)
                    {
                        out[i * numVirtual + a] += blocks[coordinate](static_cast<Eigen::Index>(a),
                                                                      static_cast<Eigen::Index>(i));
                    }
                }

                return {};
            });
    };

    for (auto added : {addBlockContribution("overlap_orbital", orbitalResponse),
                       addBlockContribution("overlap_density", densityResponse)})
    {
        if (!added.has_value())
        {
            return std::unexpected(added.error());
        }
    }

    const std::vector<double> moCoefficientsFlat = RowMajor(coefficients);
    const std::vector<double> referenceDensityFlat = RowMajor(reference.density);
    std::vector<std::vector<double>> rightHandSide(displacements,
                                                   std::vector<double>(dimension, 0.0));
    double skeletonNorm = 0.0;
    double orbitalNorm = 0.0;
    double densityNorm = 0.0;

    for (std::size_t coordinate = 0; coordinate < displacements; ++coordinate)
    {
        qcx::response::FockDerivativeRequest request;
        request.layout = responseLayout;
        request.displacement = qcx::response::NuclearDisplacement{coordinate / 3, coordinate % 3};
        request.numBasisFunctions = numBasis;
        request.moCoefficients = moCoefficientsFlat;
        request.density = referenceDensityFlat;
        std::vector<double> assembled(dimension, 0.0);
        auto assembledStatus = rightHandSideSeam->Assemble(request, assembled);

        if (!assembledStatus.has_value())
        {
            return std::unexpected(assembledStatus.error());
        }

        double skeletonColumn = 0.0;
        double orbitalColumn = 0.0;
        double densityColumn = 0.0;

        for (std::size_t k = 0; k < dimension; ++k)
        {
            rightHandSide[coordinate][k] = -assembled[k];
            skeletonColumn += rawRightHandSide[coordinate][k] * rawRightHandSide[coordinate][k];
        }

        for (std::size_t i = 0; i < numOccupied; ++i)
        {
            for (std::size_t a = 0; a < numVirtual; ++a)
            {
                const double orbital = orbitalResponse[coordinate](static_cast<Eigen::Index>(a),
                                                                   static_cast<Eigen::Index>(i));
                const double density = densityResponse[coordinate](static_cast<Eigen::Index>(a),
                                                                   static_cast<Eigen::Index>(i));
                orbitalColumn += orbital * orbital;
                densityColumn += density * density;
            }
        }

        skeletonNorm = std::max(skeletonNorm, std::sqrt(skeletonColumn));
        orbitalNorm = std::max(orbitalNorm, std::sqrt(orbitalColumn));
        densityNorm = std::max(densityNorm, std::sqrt(densityColumn));
    }

    qcx::response::RotationSpace space;
    space.occupiedAlpha = numOccupied;
    space.virtualAlpha = numVirtual;
    space.occupiedBeta = numOccupied;
    space.virtualBeta = numVirtual;
    space.coupling = qcx::response::SpinCoupling::kSinglet;
    qcx::response::DirectPairedResponseOptions operatorOptions;
    operatorOptions.accuracy = options.eri.accuracy;
    operatorOptions.maxBatchBytes = options.eri.maxBatchBytes;
    operatorOptions.useDensityScreening = options.eri.screen;
    operatorOptions.usePerElementScreening = options.eri.screen;
    operatorOptions.fittedBuilder = responseUsesFitted ? fittedContext->Builder() : nullptr;
    auto operatorPair = qcx::response::DirectPairedResponse::Create(
        molecule, basisSet, *pairedReference, space, kernel.get(), operatorOptions);

    if (!operatorPair.has_value())
    {
        return std::unexpected(operatorPair.error());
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

    // The response amplitudes U^y_ai (virtual row a, occupied column i) and
    // the total density derivatives D^(y) = C D^(y)_MO C^T.
    std::vector<Eigen::MatrixXd> densityDerivative;

    if (densityDerivativesOut != nullptr)
    {
        densityDerivative.resize(displacements);

        for (std::size_t coordinate = 0; coordinate < displacements; ++coordinate)
        {
            const Eigen::MatrixXd& overlapMatrix = overlapDerivative[coordinate];
            const std::vector<double>& amplitude = solved->solutions[coordinate];
            Eigen::MatrixXd u = Eigen::MatrixXd::Zero(orbitals, orbitals);

            for (std::size_t i = 0; i < numOccupied; ++i)
            {
                for (std::size_t j = 0; j < numOccupied; ++j)
                {
                    u(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) =
                        -0.5 *
                        overlapMatrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
                }
            }

            for (std::size_t i = 0; i < numOccupied; ++i)
            {
                for (std::size_t a = 0; a < numVirtual; ++a)
                {
                    const double value = amplitude[i * numVirtual + a];
                    u(static_cast<Eigen::Index>(numOccupied + a), static_cast<Eigen::Index>(i)) =
                        value;
                    u(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(numOccupied + a)) =
                        -value - overlapMatrix(static_cast<Eigen::Index>(numOccupied + a),
                                               static_cast<Eigen::Index>(i));
                }
            }

            Eigen::MatrixXd mono = Eigen::MatrixXd::Zero(orbitals, orbitals);

            for (std::size_t p = 0; p < numOrbitals; ++p)
            {
                for (std::size_t q = 0; q < numOrbitals; ++q)
                {
                    const double fromRow = q < numOccupied ? u(static_cast<Eigen::Index>(p),
                                                               static_cast<Eigen::Index>(q))
                                                           : 0.0;
                    const double fromColumn = p < numOccupied ? u(static_cast<Eigen::Index>(q),
                                                                  static_cast<Eigen::Index>(p))
                                                              : 0.0;
                    mono(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q)) =
                        2.0 * (fromRow + fromColumn);
                }
            }

            densityDerivative[coordinate] = coefficients * mono * coefficients.transpose();
        }
    }

    // T_xy = Tr(F^x D^(y)) - Tr(W^(y) S^x) in MO blocks.
    Eigen::MatrixXd responseAsymmetrySource = Eigen::MatrixXd::Zero(
        static_cast<Eigen::Index>(displacements), static_cast<Eigen::Index>(displacements));

    std::vector<Eigen::MatrixXd> overlapOccAll(displacements);
    std::vector<Eigen::MatrixXd> amplitudeMatrices(displacements);

    for (std::size_t y = 0; y < displacements; ++y)
    {
        overlapOccAll[y] = overlapDerivative[y].block(0, 0, occupied, occupied);
        amplitudeMatrices[y] = Eigen::MatrixXd(virtuals, occupied);
        const std::vector<double>& amplitude = solved->solutions[y];

        for (std::size_t i = 0; i < numOccupied; ++i)
        {
            for (std::size_t a = 0; a < numVirtual; ++a)
            {
                amplitudeMatrices[y](static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(i)) =
                    amplitude[i * numVirtual + a];
            }
        }
    }

    for (std::size_t x = 0; x < displacements; ++x)
    {
        const Eigen::MatrixXd& overlapOccX = overlapOccAll[x];
        const Eigen::MatrixXd overlapVoX =
            overlapDerivative[x].block(occupied, 0, virtuals, occupied);
        const Eigen::MatrixXd responseOccX =
            responseOverlapMono[x].topLeftCorner(occupied, occupied);
        const Eigen::MatrixXd responseVoX =
            responseOverlapMono[x].block(occupied, 0, virtuals, occupied);

        for (std::size_t y = 0; y < displacements; ++y)
        {
            const Eigen::MatrixXd& overlapOccY = overlapOccAll[y];
            const std::vector<double>& amplitude = solved->solutions[y];
            const Eigen::MatrixXd& amplitudeMatrix = amplitudeMatrices[y];
            double traceFxDy = 0.0;

            for (std::size_t k = 0; k < dimension; ++k)
            {
                traceFxDy += 4.0 * rawRightHandSide[x][k] * amplitude[k];
            }

            traceFxDy -= 2.0 * overlapOccY.cwiseProduct(fockOccDerivative[x]).sum();

            const double a1 = (amplitudeMatrix * referenceOcc).cwiseProduct(overlapVoX).sum();
            const double a2 = (overlapOccY * referenceOcc).cwiseProduct(overlapOccX).sum();
            const double a3 = fockOccDerivative[y].cwiseProduct(overlapOccX).sum();
            double a4 = overlapOccY.cwiseProduct(responseOccX).sum();

            for (std::size_t i = 0; i < numOccupied; ++i)
            {
                for (std::size_t a = 0; a < numVirtual; ++a)
                {
                    a4 -= 2.0 * amplitude[i * numVirtual + a] *
                          responseVoX(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(i));
                }
            }

            const double a5 = (overlapOccY * referenceOcc + referenceOcc * overlapOccY)
                                  .cwiseProduct(overlapOccX)
                                  .sum();
            const double traceWySx = 4.0 * (a1 - 0.5 * a2) + 2.0 * (a3 + a4 - 0.5 * a5);
            responseAsymmetrySource(static_cast<Eigen::Index>(x), static_cast<Eigen::Index>(y)) =
                traceFxDy - traceWySx;
        }
    }

    const Eigen::MatrixXd responseContraction =
        0.5 * (responseAsymmetrySource + responseAsymmetrySource.transpose());
    const double responseAsymmetry =
        (responseAsymmetrySource - responseAsymmetrySource.transpose()).cwiseAbs().maxCoeff();

    if (densityDerivativesOut != nullptr)
    {
        *densityDerivativesOut = densityDerivative;
    }

    TotalHessian result;
    const Eigen::MatrixXd totalHessian = explicitHessian + responseContraction;
    result.hessian = 0.5 * (totalHessian + totalHessian.transpose());
    result.responseContraction = responseContraction;
    result.responseAsymmetry = responseAsymmetry;
    result.stationarityResidual = pairedReference->stationarityResidual;
    result.rightHandSideSkeletonNorm = skeletonNorm;
    result.rightHandSideOrbitalNorm = orbitalNorm;
    result.rightHandSideDensityNorm = densityNorm;
    result.responseIterations = solved->iterations;
    result.responseResiduals = solved->residuals;
    result.counts.oneElectronPairs = oneElectron->counts.orbitalPairs;
    result.counts.twoElectronQuartets = twoElectron->counts.quartets;
    result.counts.responseBuilderCalls = solved->work.builderCalls;
    result.counts.responseQuartetPasses = solved->work.quartetPasses;
    result.counts.responseDensities = solved->work.densities;
    result.counts.responseKernelCalls = solved->work.kernelCalls;
    result.counts.responseGridPasses = solved->work.gridPasses;
    result.counts.riCoulombTensorQuartets = riCoulombTensorQuartets;
    result.counts.riCoulombMetricQuartets = riCoulombMetricQuartets;
    result.counts.riFockDerivativeTensorQuartets = riFockDerivativeTensorQuartets;
    result.builderFamily = builderFamily;
    result.exchangeFraction = exchangeFraction;
    result.metricFloorEpsilon = metricFloorEpsilon;
    result.metricGate = metricGate;
    result.screeningGate = screeningGate;
    result.riCoulombEnergy = riCoulombEnergy;
    return result;
}

} // namespace

qcx::Result<TotalHessian> ComputeTotalHessian(const qcx::molecule::Molecule& molecule,
                                              const qcx::basisset::BasisSet& basisSet,
                                              const qcx::scf::ScfGradientReference& reference,
                                              const TotalHessianOptions& options) {
    return ComputeTotalHessianCore(molecule, basisSet, reference, options, nullptr);
}

namespace internal {

qcx::Result<TotalHessian> ComputeHessianWithDensityDerivatives(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const TotalHessianOptions& options,
    std::vector<Eigen::MatrixXd>& densityDerivatives) {
    TotalHessianOptions cartesianOptions = options;
    cartesianOptions.symmetryAdapted = false;
    return ComputeTotalHessianCore(
        molecule, basisSet, reference, cartesianOptions, &densityDerivatives);
}

qcx::Result<TotalHessian> ComputeTotalHessianWithResponseRoute(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const TotalHessianOptions& options,
    HessianResponseRoute responseRoute) {
    TotalHessianOptions cartesianOptions = options;
    cartesianOptions.symmetryAdapted = false;
    return ComputeTotalHessianCore(
        molecule, basisSet, reference, cartesianOptions, nullptr, responseRoute);
}

qcx::Result<TotalHessian> ComputeTotalHessianWithRiProviderForTesting(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const TotalHessianOptions& options,
    const HessianRiProviderForTesting& provider) {
    TotalHessianOptions cartesianOptions = options;
    cartesianOptions.symmetryAdapted = false;
    return ComputeTotalHessianCore(molecule,
                                   basisSet,
                                   reference,
                                   cartesianOptions,
                                   nullptr,
                                   HessianResponseRoute::kMatch,
                                   &provider);
}

} // namespace internal

} // namespace qcx::properties
