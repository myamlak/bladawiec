// The closed-shell analytic nuclear Hessian: explicit second-derivative walks
// plus the response terms of the exact density-derivative identity.

#include "qcx/properties/hessian.hpp"

#include "qcx/grid/geometry_translation.hpp"
#include "qcx/grid/xc_gradient.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_gradient.hpp"
#include "qcx/grid/xc_kernel_many.hpp"
#include "qcx/integrals/dipole_derivative.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/mass_properties.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/response/block_solver.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/paired_response.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <excgrid/grid_derivatives.hpp>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace qcx::properties {
namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

// The most requests one BuildJkMany call takes: the builder's request cap.
inline constexpr std::size_t kMaxRequestsPerBuild = 32;

qcx::Error Invalid(std::string message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument, std::move(message)};
}

// A matrix's entries, row-major.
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

Eigen::MatrixXd MatrixOf(const CpuTensor2& tensor) {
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

// The analytic nuclear-repulsion Hessian: for each pair A < B,
//     Z_A Z_B (3 R_i R_j / R^5 - delta_ij / R^3)
// on both diagonal blocks and its negative on both cross blocks, with
// R = R_A - R_B.
Eigen::MatrixXd NuclearRepulsionHessian(const qcx::molecule::Molecule& molecule) {
    const std::size_t atoms = molecule.AtomCount();
    const Eigen::Index coordinates = static_cast<Eigen::Index>(3 * atoms);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(coordinates, coordinates);
    const auto& positions = molecule.CoordinatesBohr();

    for (std::size_t atomA = 0; atomA < atoms; ++atomA)
    {
        for (std::size_t atomB = atomA + 1; atomB < atoms; ++atomB)
        {
            const double charge = static_cast<double>(molecule.Atoms()[atomA].atomicNumber) *
                                  static_cast<double>(molecule.Atoms()[atomB].atomicNumber);

            if (charge == 0.0)
            {
                continue;
            }

            Eigen::Vector3d separation;

            for (int axis = 0; axis < 3; ++axis)
            {
                separation(axis) = positions(atomA, static_cast<std::size_t>(axis)) -
                                   positions(atomB, static_cast<std::size_t>(axis));
            }

            const double distance = separation.norm();
            const double inverse = 1.0 / distance;
            const double inverseCubed = inverse * inverse * inverse;
            const double inverseFifth = inverseCubed * inverse * inverse;

            for (int row = 0; row < 3; ++row)
            {
                for (int column = 0; column < 3; ++column)
                {
                    const double value =
                        charge * (3.0 * separation(row) * separation(column) * inverseFifth -
                                  (row == column ? inverseCubed : 0.0));
                    const Eigen::Index aRow = static_cast<Eigen::Index>(3 * atomA) + row;
                    const Eigen::Index aColumn = static_cast<Eigen::Index>(3 * atomA) + column;
                    const Eigen::Index bRow = static_cast<Eigen::Index>(3 * atomB) + row;
                    const Eigen::Index bColumn = static_cast<Eigen::Index>(3 * atomB) + column;
                    hessian(aRow, aColumn) += value;
                    hessian(bRow, bColumn) += value;
                    hessian(aRow, bColumn) -= value;
                    hessian(bRow, aColumn) -= value;
                }
            }
        }
    }

    return hessian;
}

} // namespace

qcx::Result<TotalHessian> ComputeTotalHessian(const qcx::molecule::Molecule& molecule,
                                              const qcx::basisset::BasisSet& basisSet,
                                              const qcx::scf::ScfGradientReference& reference,
                                              const TotalHessianOptions& options) {
    if (!(options.stationarityTolerance > 0.0) || !(options.responseTolerance > 0.0) ||
        options.responseMaxIterations == 0 || options.responseBatchSize == 0)
    {
        return std::unexpected(
            Invalid("total hessian: the stationarity gate and the response solver's "
                    "tolerance and limits must be positive"));
    }

    const std::size_t numBasis = reference.numBasisFunctions;
    const std::size_t numOccupied = reference.numOccupied;
    const std::size_t numVirtual = reference.numVirtual;
    const std::size_t numOrbitals = numOccupied + numVirtual;
    const std::size_t displacements = 3 * molecule.AtomCount();
    const Eigen::Index basis = static_cast<Eigen::Index>(numBasis);
    const Eigen::Index occupied = static_cast<Eigen::Index>(numOccupied);
    const Eigen::Index virtuals = static_cast<Eigen::Index>(numVirtual);
    const Eigen::Index orbitals = static_cast<Eigen::Index>(numOrbitals);
    const std::size_t dimension = numOccupied * numVirtual;

    auto densityTensor = MatrixTensor(reference.density);

    if (!densityTensor.has_value())
    {
        return std::unexpected(densityTensor.error());
    }

    // The Kohn-Sham half: engine, potential, second-order provider, potential
    // derivative block and the batched kernel action, declared before the
    // reference and operator that borrow them.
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

    TotalGradientOptions referenceOptions;
    referenceOptions.eri = options.eri;
    referenceOptions.stationarityTolerance = options.stationarityTolerance;
    referenceOptions.route = TwoElectronGradientRoute::kExact;
    auto pairedReference =
        BuildResponseReference(molecule, basisSet, reference, referenceOptions, kohnSham);

    if (!pairedReference.has_value())
    {
        return std::unexpected(pairedReference.error());
    }

    const Eigen::MatrixXd& fockOcc = pairedReference->alpha.fockOcc;
    const Eigen::MatrixXd& fockVir = pairedReference->alpha.fockVir;

    // The explicit fixed-density second derivatives. The two-argument
    // one-electron walk contracts the kinetic and nuclear-attraction blocks
    // with the density and the overlap blocks with X = C_occ F_oo C_occ^T,
    // whose overlap Hessian is the S^{xy} contraction of Tr(F D^{xy}).
    const Eigen::MatrixXd occupiedCoefficients = coefficients.leftCols(occupied);
    const Eigen::MatrixXd overlapWeight =
        occupiedCoefficients * fockOcc * occupiedCoefficients.transpose();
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

    const qcx::integrals::TwoElectronDensityPair pair{
        &reference.density, nullptr, 1.0, -0.5 * exchangeFraction};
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

    Eigen::MatrixXd explicitHessian = oneElectron->kineticHessian + oneElectron->nuclearHessian +
                                      twoElectron->coulombHessian + twoElectron->exchangeHessian +
                                      NuclearRepulsionHessian(molecule);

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

    // The derivative Fock blocks at all nuclear coordinates: the fixed-density
    // derivative of the reference Fock in the occupied-virtual and
    // occupied-occupied blocks.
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

    std::vector<Eigen::MatrixXd> overlapDerivative(displacements);
    std::vector<Eigen::MatrixXd> fockOccDerivative(displacements);
    std::vector<std::vector<double>> rawRightHandSide(displacements,
                                                      std::vector<double>(dimension, 0.0));
    std::vector<Eigen::MatrixXd> symmetricDirection(displacements);
    const std::vector<double>& derivativeOverlap = oneDerivative->moOverlapDerivative;
    const std::size_t overlapBlock = numOrbitals * numOrbitals;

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
                    twoDerivative->coulombOccupiedOccupied(row, static_cast<Eigen::Index>(j)) -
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
                    twoDerivative->coulombOccupiedVirtual(row, static_cast<Eigen::Index>(i)) -
                    0.5 * exchangeFraction *
                        twoDerivative->exchangeOccupiedVirtual(row, static_cast<Eigen::Index>(i));

                if (xcBlock.has_value())
                {
                    value += xcBlock->At(coordinate, i, a);
                }

                rawRightHandSide[coordinate][i * numVirtual + a] = value;
            }
        }

        // The symmetric overlap-rotation density direction.
        const Eigen::MatrixXd symmetricRotation = -0.5 * overlapDerivative[coordinate];
        Eigen::MatrixXd directionMono = Eigen::MatrixXd::Zero(orbitals, orbitals);

        for (std::size_t p = 0; p < numOrbitals; ++p)
        {
            for (std::size_t q = 0; q < numOrbitals; ++q)
            {
                const double fromRow = q < numOccupied
                                           ? symmetricRotation(static_cast<Eigen::Index>(p),
                                                               static_cast<Eigen::Index>(q))
                                           : 0.0;
                const double fromColumn = p < numOccupied
                                              ? symmetricRotation(static_cast<Eigen::Index>(q),
                                                                  static_cast<Eigen::Index>(p))
                                              : 0.0;
                directionMono(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q)) =
                    2.0 * (fromRow + fromColumn);
            }
        }

        symmetricDirection[coordinate] = coefficients * directionMono * coefficients.transpose();
    }

    // The two-electron response of a list of symmetric AO density directions,
    // built by the same zero-core direct builder the operator uses.
    auto zeroCore = MatrixTensor(Eigen::MatrixXd::Zero(basis, basis));

    if (!zeroCore.has_value())
    {
        return std::unexpected(zeroCore.error());
    }

    qcx::integrals::FockBuildOptions buildOptions;
    buildOptions.accuracy = options.eri.accuracy;
    buildOptions.useDensityScreening = options.eri.screen;
    buildOptions.usePerElementScreening = options.eri.screen;
    buildOptions.useCertifiedMixedPrecision = false;
    auto jkBuilder =
        qcx::integrals::DirectJkFockBuilder::Create(molecule, basisSet, *zeroCore, buildOptions);

    if (!jkBuilder.has_value())
    {
        return std::unexpected(jkBuilder.error());
    }

    const auto applyResponse = [&](const std::vector<Eigen::MatrixXd>& directions)
        -> qcx::Result<std::vector<Eigen::MatrixXd>> {
        std::vector<Eigen::MatrixXd> result(directions.size(), Eigen::MatrixXd::Zero(basis, basis));

        for (std::size_t start = 0; start < directions.size(); start += kMaxRequestsPerBuild)
        {
            const std::size_t count = std::min(kMaxRequestsPerBuild, directions.size() - start);
            std::vector<CpuTensor2> tensors;
            std::vector<qcx::integrals::JkRequest> requests;
            tensors.reserve(count);

            for (std::size_t k = 0; k < count; ++k)
            {
                auto tensor = MatrixTensor(directions[start + k]);

                if (!tensor.has_value())
                {
                    return std::unexpected(tensor.error());
                }

                tensors.push_back(std::move(*tensor));
            }

            for (std::size_t k = 0; k < count; ++k)
            {
                requests.push_back(
                    qcx::integrals::JkRequest{&tensors[k],
                                              qcx::integrals::DensitySymmetry::kSymmetric,
                                              true,
                                              exchangeFraction != 0.0});
            }

            auto built = jkBuilder->BuildJkMany(requests);

            if (!built.has_value())
            {
                return std::unexpected(built.error());
            }

            for (std::size_t k = 0; k < count; ++k)
            {
                Eigen::MatrixXd response = MatrixOf(*built->matrices[k].coulomb);

                if (exchangeFraction != 0.0)
                {
                    response -= 0.5 * exchangeFraction * MatrixOf(*built->matrices[k].exchange);
                }

                result[start + k] = std::move(response);
            }
        }

        return result;
    };

    const auto applyKernelResponse = [&](const std::vector<Eigen::MatrixXd>& directions)
        -> qcx::Result<std::vector<Eigen::MatrixXd>> {
        std::vector<Eigen::MatrixXd> result(directions.size(), Eigen::MatrixXd::Zero(basis, basis));

        if (kernel == nullptr)
        {
            return result;
        }

        std::vector<Eigen::MatrixXd> trialsData(directions.size());
        std::vector<qcx::grid::KernelTrial> trials(directions.size());

        for (std::size_t k = 0; k < directions.size(); ++k)
        {
            trialsData[k] = 0.5 * directions[k];
            trials[k] = qcx::grid::KernelTrial{&trialsData[k], nullptr};
        }

        std::vector<Eigen::MatrixXd> noBeta;
        auto applied =
            kernel->ApplyMany(qcx::grid::KernelSpinPattern::kSinglet, trials, result, noBeta);

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }

        for (Eigen::MatrixXd& matrix : result)
        {
            matrix *= 0.5;
        }

        return result;
    };

    const auto symmetricResponse2e = applyResponse(symmetricDirection);

    if (!symmetricResponse2e.has_value())
    {
        return std::unexpected(symmetricResponse2e.error());
    }

    const auto symmetricResponseXc = applyKernelResponse(symmetricDirection);

    if (!symmetricResponseXc.has_value())
    {
        return std::unexpected(symmetricResponseXc.error());
    }

    qcx::response::RotationSpace space;
    space.occupiedAlpha = numOccupied;
    space.virtualAlpha = numVirtual;
    space.occupiedBeta = numOccupied;
    space.virtualBeta = numVirtual;
    space.coupling = qcx::response::SpinCoupling::kSinglet;
    qcx::response::DirectPairedResponseOptions operatorOptions;
    operatorOptions.accuracy = options.eri.accuracy;
    operatorOptions.useDensityScreening = options.eri.screen;
    operatorOptions.usePerElementScreening = options.eri.screen;
    auto operatorPair = qcx::response::DirectPairedResponse::Create(
        molecule, basisSet, *pairedReference, space, kernel.get(), operatorOptions);

    if (!operatorPair.has_value())
    {
        return std::unexpected(operatorPair.error());
    }

    // The corrected right-hand sides and the block solve.
    std::vector<std::vector<double>> rightHandSide(displacements,
                                                   std::vector<double>(dimension, 0.0));
    const Eigen::MatrixXd fockOccVirtual = fockOcc;

    for (std::size_t coordinate = 0; coordinate < displacements; ++coordinate)
    {
        const Eigen::MatrixXd responseMatrix =
            (*symmetricResponse2e)[coordinate] + (*symmetricResponseXc)[coordinate];
        const Eigen::MatrixXd responseMono =
            coefficients.transpose() * responseMatrix * coefficients;
        const Eigen::MatrixXd overlapVirtualOccupied =
            overlapDerivative[coordinate].block(occupied, 0, virtuals, occupied);
        const Eigen::MatrixXd symmetricOrbital =
            -0.5 * (overlapVirtualOccupied * fockOccVirtual + fockVir * overlapVirtualOccupied);

        for (std::size_t i = 0; i < numOccupied; ++i)
        {
            for (std::size_t a = 0; a < numVirtual; ++a)
            {
                const double correction =
                    responseMono(static_cast<Eigen::Index>(numOccupied + a),
                                 static_cast<Eigen::Index>(i)) +
                    symmetricOrbital(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(i));
                rightHandSide[coordinate][i * numVirtual + a] =
                    -(rawRightHandSide[coordinate][i * numVirtual + a] + correction);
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

    // The total rotations U, the MO density derivatives and their AO images.
    std::vector<Eigen::MatrixXd> rotation(displacements);
    std::vector<Eigen::MatrixXd> monoDensityDerivative(displacements);
    std::vector<Eigen::MatrixXd> densityDerivative(displacements);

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

        for (std::size_t a = 0; a < numVirtual; ++a)
        {
            for (std::size_t b = 0; b < numVirtual; ++b)
            {
                u(static_cast<Eigen::Index>(numOccupied + a),
                  static_cast<Eigen::Index>(numOccupied + b)) =
                    -0.5 * overlapMatrix(static_cast<Eigen::Index>(numOccupied + a),
                                         static_cast<Eigen::Index>(numOccupied + b));
            }
        }

        for (std::size_t i = 0; i < numOccupied; ++i)
        {
            for (std::size_t a = 0; a < numVirtual; ++a)
            {
                const double amplitudeValue = amplitude[i * numVirtual + a];
                const double symmetric =
                    -0.5 * overlapMatrix(static_cast<Eigen::Index>(numOccupied + a),
                                         static_cast<Eigen::Index>(i));
                u(static_cast<Eigen::Index>(numOccupied + a), static_cast<Eigen::Index>(i)) =
                    amplitudeValue + symmetric;
                u(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(numOccupied + a)) =
                    -amplitudeValue + symmetric;
            }
        }

        rotation[coordinate] = u;
        Eigen::MatrixXd mono = Eigen::MatrixXd::Zero(orbitals, orbitals);

        for (std::size_t p = 0; p < numOrbitals; ++p)
        {
            for (std::size_t q = 0; q < numOrbitals; ++q)
            {
                const double fromRow =
                    q < numOccupied ? u(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q))
                                    : 0.0;
                const double fromColumn =
                    p < numOccupied ? u(static_cast<Eigen::Index>(q), static_cast<Eigen::Index>(p))
                                    : 0.0;
                mono(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q)) =
                    2.0 * (fromRow + fromColumn);
            }
        }

        monoDensityDerivative[coordinate] = mono;
        densityDerivative[coordinate] = coefficients * mono * coefficients.transpose();
    }

    // The molecular dipole derivatives: the nuclear-charge term, the
    // derivative dipole integrals contracted with the fixed density, and the
    // derivative dipole integrals contracted with the density response.
    Eigen::MatrixXd dipoleDerivative =
        Eigen::MatrixXd::Zero(3, static_cast<Eigen::Index>(displacements));
    const std::array<double, 3> dipoleOrigin{0.0, 0.0, 0.0};
    auto fixedDipole = qcx::integrals::ComputeDipoleDerivativeContraction(
        molecule, basisSet, *densityTensor, dipoleOrigin);

    if (!fixedDipole.has_value())
    {
        return std::unexpected(fixedDipole.error());
    }

    auto dipoleMatrices = qcx::integrals::BuildDipoleMatrix(molecule, basisSet, dipoleOrigin);

    if (!dipoleMatrices.has_value())
    {
        return std::unexpected(dipoleMatrices.error());
    }

    for (int axis = 0; axis < 3; ++axis)
    {
        const Eigen::MatrixXd dipoleMatrix =
            MatrixOf((*dipoleMatrices)[static_cast<std::size_t>(axis)]);

        for (std::size_t coordinate = 0; coordinate < displacements; ++coordinate)
        {
            double value = -(densityDerivative[coordinate].cwiseProduct(dipoleMatrix)).sum() -
                           (*fixedDipole)[static_cast<std::size_t>(axis)](
                               static_cast<Eigen::Index>(coordinate));

            if (static_cast<int>(coordinate % 3) == axis)
            {
                value += static_cast<double>(molecule.Atoms()[coordinate / 3].atomicNumber);
            }

            dipoleDerivative(static_cast<Eigen::Index>(axis),
                             static_cast<Eigen::Index>(coordinate)) = value;
        }
    }

    const auto response2e = applyResponse(densityDerivative);

    if (!response2e.has_value())
    {
        return std::unexpected(response2e.error());
    }

    const auto responseXc = applyKernelResponse(densityDerivative);

    if (!responseXc.has_value())
    {
        return std::unexpected(responseXc.error());
    }

    std::vector<Eigen::MatrixXd> totalResponse(displacements);

    for (std::size_t coordinate = 0; coordinate < displacements; ++coordinate)
    {
        totalResponse[coordinate] = (*response2e)[coordinate] + (*responseXc)[coordinate];
    }

    // Tr(F^x D^y): the occupied-occupied block against the derivative Fock's
    // occupied-occupied block and the symmetric occupied-virtual density
    // against the derivative Fock's occupied-virtual block.
    const auto contractionFxDy = [&](std::size_t x, std::size_t y) {
        double value = 0.0;

        for (std::size_t i = 0; i < numOccupied; ++i)
        {
            for (std::size_t j = 0; j < numOccupied; ++j)
            {
                value += fockOccDerivative[x](static_cast<Eigen::Index>(i),
                                              static_cast<Eigen::Index>(j)) *
                         monoDensityDerivative[y](static_cast<Eigen::Index>(j),
                                                  static_cast<Eigen::Index>(i));
            }
        }

        for (std::size_t i = 0; i < numOccupied; ++i)
        {
            for (std::size_t a = 0; a < numVirtual; ++a)
            {
                value += 2.0 * rawRightHandSide[x][i * numVirtual + a] *
                         monoDensityDerivative[y](static_cast<Eigen::Index>(numOccupied + a),
                                                  static_cast<Eigen::Index>(i));
            }
        }

        return value;
    };

    // Tr(F D^xy): the second-order density contraction in first-order pieces.
    const Eigen::MatrixXd& referenceOcc = fockOcc;
    const Eigen::MatrixXd& referenceVir = fockVir;
    const auto contractionFDxy = [&](std::size_t x, std::size_t y) {
        Eigen::MatrixXd bMatrix = Eigen::MatrixXd::Zero(occupied, occupied);
        Eigen::MatrixXd cMatrix = Eigen::MatrixXd::Zero(occupied, occupied);
        const Eigen::MatrixXd& ux = rotation[x];
        const Eigen::MatrixXd& uy = rotation[y];
        const Eigen::MatrixXd& smx = overlapDerivative[x];
        const Eigen::MatrixXd& smy = overlapDerivative[y];

        for (std::size_t j = 0; j < numOccupied; ++j)
        {
            for (std::size_t jp = 0; jp < numOccupied; ++jp)
            {
                double bValue = 0.0;
                double cValue = 0.0;

                for (std::size_t p = 0; p < numOrbitals; ++p)
                {
                    bValue += ux(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(j)) *
                                  uy(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(jp)) +
                              uy(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(j)) *
                                  ux(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(jp));
                    cValue += ux(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(j)) *
                                  smy(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(jp)) +
                              smy(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(p)) *
                                  ux(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(jp)) +
                              uy(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(j)) *
                                  smx(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(jp)) +
                              smx(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(p)) *
                                  uy(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(jp));
                }

                bMatrix(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(jp)) = bValue;
                cMatrix(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(jp)) = cValue;
            }
        }

        const double overlapTerm =
            oneElectron->overlapHessian(static_cast<Eigen::Index>(x), static_cast<Eigen::Index>(y));
        double value = -2.0 * (referenceOcc.cwiseProduct(bMatrix + cMatrix).sum() + overlapTerm);

        const Eigen::MatrixXd axOcc = ux.topLeftCorner(occupied, occupied);
        const Eigen::MatrixXd ayOcc = uy.topLeftCorner(occupied, occupied);
        const Eigen::MatrixXd axVir = ux.bottomLeftCorner(virtuals, occupied);
        const Eigen::MatrixXd ayVir = uy.bottomLeftCorner(virtuals, occupied);
        value += 4.0 * (referenceOcc.cwiseProduct(ayOcc * axOcc.transpose()).sum() +
                        referenceVir.cwiseProduct(ayVir * axVir.transpose()).sum());
        return value;
    };

    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(displacements),
                                                    static_cast<Eigen::Index>(displacements));
    Eigen::MatrixXd responseContraction = Eigen::MatrixXd::Zero(
        static_cast<Eigen::Index>(displacements), static_cast<Eigen::Index>(displacements));

    for (std::size_t x = 0; x < displacements; ++x)
    {
        for (std::size_t y = x; y < displacements; ++y)
        {
            const double responseValue = contractionFxDy(x, y) + contractionFxDy(y, x) +
                                         densityDerivative[x].cwiseProduct(totalResponse[y]).sum() +
                                         contractionFDxy(x, y);
            const double value =
                explicitHessian(static_cast<Eigen::Index>(x), static_cast<Eigen::Index>(y)) +
                responseValue;
            hessian(static_cast<Eigen::Index>(x), static_cast<Eigen::Index>(y)) = value;
            hessian(static_cast<Eigen::Index>(y), static_cast<Eigen::Index>(x)) = value;
            responseContraction(static_cast<Eigen::Index>(x), static_cast<Eigen::Index>(y)) =
                responseValue;
            responseContraction(static_cast<Eigen::Index>(y), static_cast<Eigen::Index>(x)) =
                responseValue;
        }
    }

    TotalHessian result;
    result.hessian = std::move(hessian);
    result.responseContraction = std::move(responseContraction);
    result.dipoleDerivative = std::move(dipoleDerivative);
    result.stationarityResidual = pairedReference->stationarityResidual;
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
