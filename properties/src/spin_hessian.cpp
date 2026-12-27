// The unrestricted analytic nuclear Hessian in the first-order form
//     H_xy = E_xy|_D - Tr(W S^xy) + 1/2 (T_xy + T_yx),
//     T_xy = sum_s (Tr(F_s^x D_s^(y)) - Tr(W_s^(y) S_s^x)),
//     W = sum_s D_s F_s D_s,
// with E_xy|_D the fixed-density second derivative of the spin-resolved
// energy and the coupled-perturbed density response from
//     A U^y_vo = -(F_s^y_vo - S_s^y_vo F_s,oo + R_s^y_vo),
//     R_s^y = G_s(Dsym_alpha^y, Dsym_beta^y).

#include "internal/hessian_terms.hpp"
#include "internal/spin_fock_response.hpp"
#include "internal/spin_reference.hpp"
#include "qcx/grid/geometry_translation.hpp"
#include "qcx/grid/xc_gradient.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_gradient.hpp"
#include "qcx/grid/xc_kernel_many.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/hessian.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/response/block_solver.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/response/response_gradient.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <excgrid/grid_derivatives.hpp>
#include <excgrid/kernel.hpp>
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

struct DerivativeBlocks {
    std::vector<Eigen::MatrixXd> overlapDerivative; ///< S_s^x in this spin's MO basis.
    std::vector<Eigen::MatrixXd> fockOccDerivative; ///< F_s^x,oo skeleton blocks.
    std::vector<std::vector<double>> skeletonRhs; ///< F_s^x,vo in the response layout.
};

struct ExchangeTreatment {
    double fraction = 0.0;
    std::optional<qcx::integrals::TwoElectronKernel> kernel;
};

qcx::Result<ExchangeTreatment> ResolveExchangeTreatment(
    const qcx::response::ExactExchangeSplit& exchange) {
    ExchangeTreatment treatment;
    treatment.fraction = exchange.fullRange;

    if (exchange.longRange == 0.0)
    {
        return treatment;
    }

    std::vector<qcx::integrals::KernelTerm> terms;

    if (exchange.fullRange != 0.0)
    {
        terms.push_back(qcx::integrals::KernelTerm{
            qcx::integrals::KernelKind::kCoulomb, exchange.fullRange, 0.0});
    }

    terms.push_back(qcx::integrals::KernelTerm{
        qcx::integrals::KernelKind::kErf, exchange.longRange, exchange.omega});
    auto created = qcx::integrals::TwoElectronKernel::Create(std::move(terms));

    if (!created.has_value())
    {
        return std::unexpected(qcx::WithContext(created.error(), "total hessian exact exchange: "));
    }

    treatment.kernel = std::move(*created);
    treatment.fraction = 1.0;
    return treatment;
}

qcx::Result<DerivativeBlocks> BuildSpinDerivativeBlocks(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): fixed spin, occ, vir order.
    std::size_t spin,
    std::size_t numOccupied,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): fixed count, exchange order.
    std::size_t numVirtual,
    const ExchangeTreatment& exchange,
    const CpuTensor2& totalDensity,
    const qcx::grid::XcSpinKernelDerivativeBlocks* xcBlocks,
    const TotalHessianOptions& options) {
    const std::size_t numBasis = reference.numBasisFunctions;
    const std::size_t displacements = 3 * molecule.AtomCount();
    const std::size_t dimension = numOccupied * numVirtual;
    const Eigen::MatrixXd& coefficients =
        spin == 0 ? reference.coefficientsAlpha : reference.coefficientsBeta;
    const Eigen::MatrixXd& density = spin == 0 ? reference.densityAlpha : reference.densityBeta;
    const std::vector<double> coefficientFlat = RowMajor(coefficients);

    auto oneDerivative = qcx::integrals::ComputeOneElectronFockDerivative(
        molecule, basisSet, coefficientFlat, numOccupied, numVirtual);

    if (!oneDerivative.has_value())
    {
        return std::unexpected(oneDerivative.error());
    }

    qcx::integrals::TwoElectronFockDerivativeOptions coulombOptions;
    coulombOptions.accuracy = options.eri.accuracy;
    coulombOptions.useDensityScreening = options.useDensityScreening;
    auto coulombDerivative = qcx::integrals::ComputeTwoElectronFockDerivative(
        molecule, basisSet, totalDensity, coefficientFlat, numOccupied, numVirtual, coulombOptions);

    if (!coulombDerivative.has_value())
    {
        return std::unexpected(coulombDerivative.error());
    }

    std::optional<qcx::integrals::TwoElectronFockDerivative> exchangeDerivative;
    const bool wantExchange = exchange.kernel.has_value() || exchange.fraction != 0.0;

    if (wantExchange)
    {
        auto densityTensor = MatrixTensor(density);

        if (!densityTensor.has_value())
        {
            return std::unexpected(densityTensor.error());
        }

        auto exchangeOptions = coulombOptions;
        exchangeOptions.exchangeKernel = exchange.kernel;
        auto built = qcx::integrals::ComputeTwoElectronFockDerivative(molecule,
                                                                      basisSet,
                                                                      *densityTensor,
                                                                      coefficientFlat,
                                                                      numOccupied,
                                                                      numVirtual,
                                                                      exchangeOptions);

        if (!built.has_value())
        {
            return std::unexpected(built.error());
        }

        exchangeDerivative = std::move(*built);
    }

    const auto nOcc = static_cast<Eigen::Index>(numOccupied);

    DerivativeBlocks blocks;
    blocks.overlapDerivative.resize(displacements);
    blocks.fockOccDerivative.resize(displacements);
    blocks.skeletonRhs.assign(displacements, std::vector<double>(dimension, 0.0));
    const std::vector<double>& overlapRaw = oneDerivative->moOverlapDerivative;

    for (std::size_t coordinate = 0; coordinate < displacements; ++coordinate)
    {
        Eigen::MatrixXd overlap(static_cast<Eigen::Index>(numBasis),
                                static_cast<Eigen::Index>(numBasis));
        const std::size_t offset = coordinate * numBasis * numBasis;

        for (std::size_t row = 0; row < numBasis; ++row)
        {
            for (std::size_t column = 0; column < numBasis; ++column)
            {
                overlap(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                    overlapRaw[offset + row * numBasis + column];
            }
        }

        blocks.overlapDerivative[coordinate] = std::move(overlap);

        Eigen::MatrixXd foo = Eigen::MatrixXd::Zero(nOcc, nOcc);

        for (std::size_t i = 0; i < numOccupied; ++i)
        {
            for (std::size_t j = 0; j < numOccupied; ++j)
            {
                const Eigen::Index row = static_cast<Eigen::Index>(coordinate * numOccupied + i);
                double value =
                    oneDerivative->occupiedOccupied(row, static_cast<Eigen::Index>(j)) +
                    coulombDerivative->coulombOccupiedOccupied(row, static_cast<Eigen::Index>(j));

                if (wantExchange)
                {
                    value -= exchange.fraction * exchangeDerivative->exchangeOccupiedOccupied(
                                                     row, static_cast<Eigen::Index>(j));
                }

                if (xcBlocks != nullptr)
                {
                    value += spin == 0 ? xcBlocks->AlphaOccupiedOccupiedAt(coordinate, i, j)
                                       : xcBlocks->BetaOccupiedOccupiedAt(coordinate, i, j);
                }

                foo(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = value;
            }
        }

        blocks.fockOccDerivative[coordinate] = std::move(foo);

        for (std::size_t i = 0; i < numOccupied; ++i)
        {
            for (std::size_t a = 0; a < numVirtual; ++a)
            {
                const Eigen::Index row = static_cast<Eigen::Index>(coordinate * numVirtual + a);
                double value =
                    oneDerivative->occupiedVirtual(row, static_cast<Eigen::Index>(i)) +
                    coulombDerivative->coulombOccupiedVirtual(row, static_cast<Eigen::Index>(i));

                if (wantExchange)
                {
                    value -= exchange.fraction * exchangeDerivative->exchangeOccupiedVirtual(
                                                     row, static_cast<Eigen::Index>(i));
                }

                if (xcBlocks != nullptr)
                {
                    value += spin == 0 ? xcBlocks->AlphaAt(coordinate, i, a)
                                       : xcBlocks->BetaAt(coordinate, i, a);
                }

                blocks.skeletonRhs[coordinate][i * numVirtual + a] = value;
            }
        }
    }

    return blocks;
}

} // namespace

qcx::Result<TotalHessian> ComputeTotalHessian(const qcx::molecule::Molecule& molecule,
                                              const qcx::basisset::BasisSet& basisSet,
                                              const qcx::scf::SpinGradientReference& reference,
                                              const TotalHessianOptions& options) {
    if (!(options.stationarityTolerance > 0.0) || !(options.responseTolerance > 0.0) ||
        options.responseMaxIterations == 0 || options.responseBatchSize == 0)
    {
        return std::unexpected(
            Invalid("total hessian: the stationarity gate and the response solver's "
                    "tolerance and limits must be positive"));
    }

    if (options.spinSymmetryAdapted)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kHessianSpinSymmetryUnserved,
            "total hessian: the spin-resolved Hessian serves the Cartesian path only; the "
            "requested spin-adapted displacement path is not implemented"));
    }

    if (reference.oneBodyTermDigest != 0)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kHessianOneBodyTermsUnserved,
            "total hessian: the spin-resolved Hessian does not include one-body terms; a "
            "reference converged with them is not served"));
    }

    // The spin-resolved nuclear derivative repairs the two-electron derivative
    // and response walks. A range-separated functional reaches this entry
    // before the grid engine refuses it, so the refusal names the Hessian row
    // rather than looking like a grid failure; the range-separated path below
    // is retained for the follow-up validation gate.
    if (options.xc.has_value())
    {
        const auto resolved = excgrid::ResolveFunctional(
            options.xc->functional, excgrid::ConsumerSupport{/*rangeSeparatedExchange=*/true});

        if (resolved.has_value() && (*resolved)->IsRangeSeparated())
        {
            return std::unexpected(qcx::Refuse(
                refusal::kHessianSpinRangeSeparatedUnserved,
                "total hessian: the spin-resolved Hessian does not yet differentiate the "
                "attenuated long-range exchange kernel"));
        }
    }

    internal::SpinReferenceBuildOptions buildOptions;
    buildOptions.eri = options.eri;
    buildOptions.xc = options.xc;
    buildOptions.stationarityTolerance = options.stationarityTolerance;
    buildOptions.entry = "total hessian";
    buildOptions.restrictedRefusal = &refusal::kHessianRestrictedOpenShell;
    buildOptions.stationarityRefusal = &refusal::kHessianReferenceNotStationary;
    buildOptions.rangeSeparatedExchange = true;
    auto data = internal::BuildSpinReferenceData(molecule, basisSet, reference, buildOptions);

    if (!data.has_value())
    {
        return std::unexpected(data.error());
    }

    if (data->exchange.longRange != 0.0)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kHessianSpinRangeSeparatedUnserved,
            "total hessian: the spin-resolved Hessian does not yet differentiate the attenuated "
            "long-range exchange kernel"));
    }

    const std::size_t numBasis = reference.numBasisFunctions;
    const std::size_t numOccupiedAlpha = reference.numAlpha;
    const std::size_t numOccupiedBeta = reference.numBeta;
    const std::size_t numVirtualAlpha = numBasis - numOccupiedAlpha;
    const std::size_t numVirtualBeta = numBasis - numOccupiedBeta;
    const std::size_t displacements = 3 * molecule.AtomCount();
    const std::size_t dimensionAlpha = numOccupiedAlpha * numVirtualAlpha;
    const std::size_t dimensionBeta = numOccupiedBeta * numVirtualBeta;
    const std::size_t dimension = dimensionAlpha + dimensionBeta;
    const Eigen::Index basis = static_cast<Eigen::Index>(numBasis);

    std::unique_ptr<excgrid::GridDerivativeProvider> provider;
    std::optional<qcx::grid::XcSpinKernelDerivativeBlocks> xcBlocks;
    std::optional<qcx::grid::XcKernelMany> kernel;
    auto exchangeTreatment = ResolveExchangeTreatment(data->exchange);

    if (!exchangeTreatment.has_value())
    {
        return std::unexpected(exchangeTreatment.error());
    }

    if (options.xc.has_value())
    {
        const TotalGradientXcOptions& xcOptions = *options.xc;
        auto geometry = qcx::grid::ToExcgridGeometry(molecule);

        if (!geometry.has_value())
        {
            return std::unexpected(geometry.error());
        }

        auto builtProvider = excgrid::CreateGridDerivativeProvider(
            *geometry, data->engine->GridParameters(), excgrid::DerivativeOrder::kSecond);

        if (!builtProvider.has_value())
        {
            return std::unexpected(qcx::grid::TranslateExcgridError(
                builtProvider.error(), "total hessian: the grid's derivative provider failed"));
        }

        provider = std::move(*builtProvider);
    }

    const Eigen::MatrixXd& fockAlphaAo = data->focks[0];
    const Eigen::MatrixXd& fockBetaAo = data->focks[1];
    const double stationarityResidual = data->stationarityResidual;
    const Eigen::MatrixXd& coefficientsAlpha = reference.coefficientsAlpha;
    const Eigen::MatrixXd& coefficientsBeta = reference.coefficientsBeta;
    const Eigen::MatrixXd& occupiedAlpha = data->response.alpha.occupied;
    const Eigen::MatrixXd& occupiedBeta = data->response.beta->occupied;
    const Eigen::MatrixXd& fockOccAlpha = data->response.alpha.fockOcc;
    const Eigen::MatrixXd& fockOccBeta = data->response.beta->fockOcc;

    const Eigen::MatrixXd energyWeighted =
        qcx::scf::AssembleLagrangian(reference, fockAlphaAo, fockBetaAo);
    const Eigen::MatrixXd totalDensity = reference.TotalDensity();
    auto densityTensor = MatrixTensor(totalDensity);
    auto overlapWeightTensor = MatrixTensor(energyWeighted);

    if (!densityTensor.has_value() || !overlapWeightTensor.has_value())
    {
        return std::unexpected(!densityTensor.has_value() ? densityTensor.error()
                                                          : overlapWeightTensor.error());
    }

    auto oneElectron = qcx::integrals::ComputeOneElectronHessian(
        molecule, basisSet, *densityTensor, *overlapWeightTensor);

    if (!oneElectron.has_value())
    {
        return std::unexpected(oneElectron.error());
    }

    const qcx::integrals::TwoElectronDensityPair pairs[3] = {
        qcx::integrals::TwoElectronDensityPair{&totalDensity, nullptr, 1.0, 0.0},
        qcx::integrals::TwoElectronDensityPair{&reference.densityAlpha, nullptr, 0.0, 1.0},
        qcx::integrals::TwoElectronDensityPair{&reference.densityBeta, nullptr, 0.0, 1.0}};
    Eigen::MatrixXd screenOrbitals(basis, static_cast<Eigen::Index>(2 * numBasis));
    screenOrbitals << coefficientsAlpha, coefficientsBeta;
    const std::vector<double> screenCoefficients = RowMajor(screenOrbitals);
    qcx::integrals::TwoElectronHessianOptions twoElectronOptions;
    twoElectronOptions.accuracy = options.eri.accuracy;
    twoElectronOptions.useDensityScreening = options.useDensityScreening;
    twoElectronOptions.exchangeKernel = exchangeTreatment->kernel;
    auto twoElectron = qcx::integrals::ComputeTwoElectronPairHessian(
        molecule,
        basisSet,
        std::span<const qcx::integrals::TwoElectronDensityPair>(pairs, 3),
        screenCoefficients,
        2 * numBasis,
        twoElectronOptions);

    if (!twoElectron.has_value())
    {
        return std::unexpected(twoElectron.error());
    }

    Eigen::MatrixXd explicitHessian = oneElectron->kineticHessian + oneElectron->nuclearHessian -
                                      oneElectron->overlapHessian + twoElectron->coulombHessian -
                                      exchangeTreatment->fraction * twoElectron->exchangeHessian +
                                      internal::NuclearRepulsionHessian(molecule);

    if (options.xc.has_value())
    {
        const TotalGradientXcOptions& xcOptions = *options.xc;
        const auto thresholds = qcx::grid::XcIntegrationThresholds::FromEnergyPath(
            xcOptions.grid, xcOptions.screeningTolerance);
        auto motion = qcx::grid::EvaluateXcGridMotionHessian(
            *data->engine, reference.densityAlpha, reference.densityBeta, *provider, thresholds);

        if (!motion.has_value())
        {
            return std::unexpected(motion.error());
        }

        explicitHessian += motion->hessian;

        auto spinBlocks = qcx::grid::EvaluateXcSpinKernelDerivativeBlock(
            *data->engine,
            *provider,
            coefficientsAlpha,
            coefficientsBeta,
            reference.densityAlpha,
            reference.densityBeta,
            numOccupiedAlpha,
            numVirtualAlpha,
            numOccupiedBeta,
            numVirtualBeta,
            qcx::grid::XcKernelSettings{xcOptions.screeningTolerance});

        if (!spinBlocks.has_value())
        {
            return std::unexpected(spinBlocks.error());
        }

        xcBlocks = std::move(*spinBlocks);
        auto builtKernel = internal::BuildSpinKernel(reference, *data, options.xc);

        if (!builtKernel.has_value())
        {
            return std::unexpected(builtKernel.error());
        }

        kernel = std::move(*builtKernel);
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

    auto alphaBlocks = BuildSpinDerivativeBlocks(molecule,
                                                 basisSet,
                                                 reference,
                                                 0,
                                                 numOccupiedAlpha,
                                                 numVirtualAlpha,
                                                 *exchangeTreatment,
                                                 *densityTensor,
                                                 xcBlocks.has_value() ? &*xcBlocks : nullptr,
                                                 options);

    if (!alphaBlocks.has_value())
    {
        return std::unexpected(alphaBlocks.error());
    }

    auto betaBlocks = BuildSpinDerivativeBlocks(molecule,
                                                basisSet,
                                                reference,
                                                1,
                                                numOccupiedBeta,
                                                numVirtualBeta,
                                                *exchangeTreatment,
                                                *densityTensor,
                                                xcBlocks.has_value() ? &*xcBlocks : nullptr,
                                                options);

    if (!betaBlocks.has_value())
    {
        return std::unexpected(betaBlocks.error());
    }

    // The symmetric occupied-occupied overlap rotation density of each spin:
    // Dsym_s = -C_{s,o} S_{s,oo}^x C_{s,o}^T.
    std::vector<Eigen::MatrixXd> symmetricOverlapDensityAlpha(displacements);
    std::vector<Eigen::MatrixXd> symmetricOverlapDensityBeta(displacements);

    for (std::size_t coordinate = 0; coordinate < displacements; ++coordinate)
    {
        const Eigen::MatrixXd overlapOccAlpha =
            alphaBlocks->overlapDerivative[coordinate].topLeftCorner(
                static_cast<Eigen::Index>(numOccupiedAlpha),
                static_cast<Eigen::Index>(numOccupiedAlpha));
        symmetricOverlapDensityAlpha[coordinate] =
            -occupiedAlpha * overlapOccAlpha * occupiedAlpha.transpose();
        const Eigen::MatrixXd overlapOccBeta =
            betaBlocks->overlapDerivative[coordinate].topLeftCorner(
                static_cast<Eigen::Index>(numOccupiedBeta),
                static_cast<Eigen::Index>(numOccupiedBeta));
        symmetricOverlapDensityBeta[coordinate] =
            -occupiedBeta * overlapOccBeta * occupiedBeta.transpose();
    }

    qcx::integrals::FockBuildOptions fockBuildOptions;
    fockBuildOptions.accuracy = options.eri.accuracy;
    fockBuildOptions.useDensityScreening = options.eri.screen;
    fockBuildOptions.usePerElementScreening = options.eri.screen;
    fockBuildOptions.useCertifiedMixedPrecision = false;
    fockBuildOptions.maxBatchBytes = options.eri.maxBatchBytes;
    auto spinFockResponse =
        internal::SpinFockResponse::Create(molecule,
                                           basisSet,
                                           numBasis,
                                           data->exchange,
                                           kernel.has_value() ? &*kernel : nullptr,
                                           fockBuildOptions);

    if (!spinFockResponse.has_value())
    {
        return std::unexpected(spinFockResponse.error());
    }

    auto responseOfOverlapDensity = spinFockResponse->Apply(
        numBasis, symmetricOverlapDensityAlpha, symmetricOverlapDensityBeta);

    if (!responseOfOverlapDensity.has_value())
    {
        return std::unexpected(responseOfOverlapDensity.error());
    }

    const std::vector<Eigen::MatrixXd>& responseAlphaAo = responseOfOverlapDensity->first;
    const std::vector<Eigen::MatrixXd>& responseBetaAo = responseOfOverlapDensity->second;
    std::vector<Eigen::MatrixXd> responseOverlapMonoAlpha(displacements);
    std::vector<Eigen::MatrixXd> responseOverlapMonoBeta(displacements);

    for (std::size_t coordinate = 0; coordinate < displacements; ++coordinate)
    {
        responseOverlapMonoAlpha[coordinate] =
            coefficientsAlpha.transpose() * responseAlphaAo[coordinate] * coefficientsAlpha;
        responseOverlapMonoBeta[coordinate] =
            coefficientsBeta.transpose() * responseBetaAo[coordinate] * coefficientsBeta;
    }

    std::vector<std::vector<double>> rightHandSide(displacements,
                                                   std::vector<double>(dimension, 0.0));
    double skeletonNorm = 0.0;
    double orbitalNorm = 0.0;
    double densityNorm = 0.0;

    const auto fillRightHandSide = [&](const DerivativeBlocks& blocks,
                                       // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
                                       std::size_t numOccupied,
                                       std::size_t numVirtual,
                                       const Eigen::MatrixXd& referenceOcc,
                                       const std::vector<Eigen::MatrixXd>& responseMono,
                                       std::size_t fullOffset) {
        const auto occ = static_cast<Eigen::Index>(numOccupied);
        const auto vir = static_cast<Eigen::Index>(numVirtual);

        for (std::size_t coordinate = 0; coordinate < displacements; ++coordinate)
        {
            const Eigen::MatrixXd overlapVo =
                blocks.overlapDerivative[coordinate].block(occ, 0, vir, occ);
            const Eigen::MatrixXd orbitalResponse = -overlapVo * referenceOcc;
            const Eigen::MatrixXd responseVo = responseMono[coordinate].block(occ, 0, vir, occ);
            double skeletonColumn = 0.0;
            double orbitalColumn = 0.0;
            double densityColumn = 0.0;

            for (std::size_t i = 0; i < numOccupied; ++i)
            {
                for (std::size_t a = 0; a < numVirtual; ++a)
                {
                    const std::size_t local = i * numVirtual + a;
                    const double raw = blocks.skeletonRhs[coordinate][local];
                    const double orbital =
                        orbitalResponse(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(i));
                    const double density =
                        responseVo(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(i));
                    rightHandSide[coordinate][fullOffset + local] = -(raw + orbital + density);
                    skeletonColumn += raw * raw;
                    orbitalColumn += orbital * orbital;
                    densityColumn += density * density;
                }
            }

            skeletonNorm = std::max(skeletonNorm, std::sqrt(skeletonColumn));
            orbitalNorm = std::max(orbitalNorm, std::sqrt(orbitalColumn));
            densityNorm = std::max(densityNorm, std::sqrt(densityColumn));
        }
    };

    fillRightHandSide(
        *alphaBlocks, numOccupiedAlpha, numVirtualAlpha, fockOccAlpha, responseOverlapMonoAlpha, 0);
    fillRightHandSide(*betaBlocks,
                      numOccupiedBeta,
                      numVirtualBeta,
                      fockOccBeta,
                      responseOverlapMonoBeta,
                      dimensionAlpha);

    const qcx::response::ResponseReference& responseReference = data->response;

    qcx::response::RotationSpace space;
    space.occupiedAlpha = numOccupiedAlpha;
    space.virtualAlpha = numVirtualAlpha;
    space.occupiedBeta = numOccupiedBeta;
    space.virtualBeta = numVirtualBeta;
    space.coupling = qcx::response::SpinCoupling::kUnrestricted;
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

    const auto buildAmplitudeMatrices =
        // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): fixed slot order.
        [&](std::size_t offset, std::size_t numOccupied, std::size_t numVirtual) {
            const auto occ = static_cast<Eigen::Index>(numOccupied);
            const auto vir = static_cast<Eigen::Index>(numVirtual);
            std::vector<Eigen::MatrixXd> matrices;
            matrices.reserve(displacements);

            for (std::size_t coordinate = 0; coordinate < displacements; ++coordinate)
            {
                Eigen::MatrixXd amplitude = Eigen::MatrixXd::Zero(vir, occ);

                for (std::size_t i = 0; i < numOccupied; ++i)
                {
                    for (std::size_t a = 0; a < numVirtual; ++a)
                    {
                        amplitude(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(i)) =
                            solved->solutions[coordinate][offset + i * numVirtual + a];
                    }
                }

                matrices.push_back(std::move(amplitude));
            }

            return matrices;
        };
    const std::vector<Eigen::MatrixXd> amplitudeAlpha =
        buildAmplitudeMatrices(0, numOccupiedAlpha, numVirtualAlpha);
    const std::vector<Eigen::MatrixXd> amplitudeBeta =
        buildAmplitudeMatrices(dimensionAlpha, numOccupiedBeta, numVirtualBeta);

    const auto spinContraction = [&](std::size_t x,
                                     std::size_t y,
                                     const DerivativeBlocks& blocks,
                                     const Eigen::MatrixXd& amplitude,
                                     std::size_t numOccupied,
                                     // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
                                     std::size_t numVirtual,
                                     std::size_t solutionOffset,
                                     const Eigen::MatrixXd& referenceOcc,
                                     const std::vector<Eigen::MatrixXd>& responseMono) {
        const auto occ = static_cast<Eigen::Index>(numOccupied);
        const auto vir = static_cast<Eigen::Index>(numVirtual);
        const std::size_t dimensionSpin = numOccupied * numVirtual;
        double traceFxDy = 0.0;

        for (std::size_t k = 0; k < dimensionSpin; ++k)
        {
            traceFxDy += 2.0 * blocks.skeletonRhs[x][k] * solved->solutions[y][solutionOffset + k];
        }

        const Eigen::MatrixXd overlapOccX = blocks.overlapDerivative[x].block(0, 0, occ, occ);
        const Eigen::MatrixXd overlapVoX = blocks.overlapDerivative[x].block(occ, 0, vir, occ);
        const Eigen::MatrixXd overlapOccY = blocks.overlapDerivative[y].block(0, 0, occ, occ);
        traceFxDy -= blocks.fockOccDerivative[x].cwiseProduct(overlapOccY).sum();

        const double a1 = (amplitude * referenceOcc).cwiseProduct(overlapVoX).sum();
        const double a2 = (overlapOccY * referenceOcc).cwiseProduct(overlapOccX).sum();
        const double a3 = blocks.fockOccDerivative[y].cwiseProduct(overlapOccX).sum();
        const Eigen::MatrixXd responseOccX = responseMono[x].block(0, 0, occ, occ);
        const Eigen::MatrixXd responseVoX = responseMono[x].block(occ, 0, vir, occ);
        double a4 = overlapOccY.cwiseProduct(responseOccX).sum();
        a4 -= 2.0 * amplitude.cwiseProduct(responseVoX).sum();
        const double a5 = (overlapOccY * referenceOcc + referenceOcc * overlapOccY)
                              .cwiseProduct(overlapOccX)
                              .sum();
        const double traceWySx = 2.0 * a1 - a2 + a3 + a4 - 0.5 * a5;
        return traceFxDy - traceWySx;
    };

    Eigen::MatrixXd responseSource = Eigen::MatrixXd::Zero(
        static_cast<Eigen::Index>(displacements), static_cast<Eigen::Index>(displacements));

    for (std::size_t x = 0; x < displacements; ++x)
    {
        for (std::size_t y = 0; y < displacements; ++y)
        {
            responseSource(static_cast<Eigen::Index>(x), static_cast<Eigen::Index>(y)) =
                spinContraction(x,
                                y,
                                *alphaBlocks,
                                amplitudeAlpha[y],
                                numOccupiedAlpha,
                                numVirtualAlpha,
                                0,
                                fockOccAlpha,
                                responseOverlapMonoAlpha) +
                spinContraction(x,
                                y,
                                *betaBlocks,
                                amplitudeBeta[y],
                                numOccupiedBeta,
                                numVirtualBeta,
                                dimensionAlpha,
                                fockOccBeta,
                                responseOverlapMonoBeta);
        }
    }

    Eigen::MatrixXd responseContraction = 0.5 * (responseSource + responseSource.transpose());
    const double responseAsymmetry =
        (responseSource - responseSource.transpose()).cwiseAbs().maxCoeff();

    TotalHessian result;
    result.hessian = explicitHessian + responseContraction;
    result.responseContraction = std::move(responseContraction);
    result.responseAsymmetry = responseAsymmetry;
    result.stationarityResidual = stationarityResidual;
    result.rightHandSideSkeletonNorm = skeletonNorm;
    result.rightHandSideOrbitalNorm = orbitalNorm;
    result.rightHandSideDensityNorm = densityNorm;
    result.path = "c1";
    result.gridSymmetric = false;
    result.responseIterations = solved->iterations;
    result.responseResiduals = solved->residuals;
    result.counts.oneElectronPairs = oneElectron->counts.orbitalPairs;
    result.counts.twoElectronQuartets = twoElectron->counts.quartets;
    result.counts.responseBuilderCalls = solved->work.builderCalls;
    result.counts.responseQuartetPasses = solved->work.quartetPasses;
    result.counts.responseDensities = solved->work.densities;
    result.counts.responseKernelCalls = solved->work.kernelCalls;
    result.counts.responseGridPasses = solved->work.gridPasses;
    return result;
}

} // namespace qcx::properties
