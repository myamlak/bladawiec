// The total analytic nuclear gradient: the reference Fock at the converged
// density (the direct builder, no dense tensor), the energy-weighted density
// W = 1/2 D F D, the Kohn-Sham half when a density functional is integrated
// (the grid engine, the fixed-density potential, the grid walk), the two
// integral skeleton walks, the two refusal gates, and the sum of the terms
// into the emitted gradient. The response state's build stays here as well:
// it is a public entry of its own, read by the response consumers and by the
// tests' cross-check of the orbital term, and the gradient no longer calls it.

#include "qcx/properties/gradient.hpp"

#include "internal/reference_validation.hpp"
#include "qcx/grid/geometry_translation.hpp"
#include "qcx/grid/xc_gradient.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_action.hpp"
#include "qcx/grid/xc_kernel_gradient.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/ri_engine.hpp"
#include "qcx/integrals/ri_exchange_gradient.hpp"
#include "qcx/integrals/ri_full_fock.hpp"
#include "qcx/integrals/ri_gradient.hpp"
#include "qcx/integrals/screening.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/two_electron.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/molecule/mass_properties.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/properties/xc_symmetry.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/response/refusals.hpp"
#include "qcx/response/response_gradient.hpp"
#include "qcx/response/response_operator.hpp"
#include "qcx/scf/density_energy.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <excgrid/grid_derivatives.hpp>
#include <iomanip>
#include <memory>
#include <optional>
#include <span>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace qcx::properties {
namespace {

qcx::Error Invalid(std::string message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument, std::move(message)};
}

// The energy gate compares a residual against a tolerance, both of which are
// far below the default six decimals; print them so a refusal stays readable.
std::string Scientific(double value) {
    std::ostringstream stream;
    stream << std::scientific << std::setprecision(6) << value;
    return stream.str();
}

// The row-major n x n flattening every state input and every response entry
// reads; Eigen stores column-major, so the copy is explicit rather than a
// reinterpretation of the buffer.
std::vector<double> RowMajor(const Eigen::MatrixXd& matrix) {
    const std::size_t rows = static_cast<std::size_t>(matrix.rows());
    const std::size_t columns = static_cast<std::size_t>(matrix.cols());
    std::vector<double> flat(rows * columns, 0.0);

    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            flat[row * columns + column] =
                matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column));
        }
    }

    return flat;
}

// The inverse of RowMajor for the square matrices the MO-basis reads need.
Eigen::MatrixXd FromRowMajor(std::span<const double> flat, std::size_t size) {
    Eigen::MatrixXd matrix(static_cast<Eigen::Index>(size), static_cast<Eigen::Index>(size));

    for (std::size_t row = 0; row < size; ++row)
    {
        for (std::size_t column = 0; column < size; ++column)
        {
            matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                flat[row * size + column];
        }
    }

    return matrix;
}

// A rank-2 CPU tensor from a row-major span - the shape the derivative walks
// take their density in.
qcx::Result<qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>> DensityTensor(
    std::span<const double> density, std::size_t numBasis) {
    if (density.size() != numBasis * numBasis)
    {
        return std::unexpected(Invalid(
            "the reference density is not numBasis^2 = " + std::to_string(numBasis * numBasis) +
            " values; it carries " + std::to_string(density.size())));
    }

    auto tensor =
        qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({numBasis, numBasis});

    if (!tensor.has_value())
    {
        return std::unexpected(tensor.error());
    }

    for (std::size_t row = 0; row < numBasis; ++row)
    {
        for (std::size_t column = 0; column < numBasis; ++column)
        {
            (*tensor)(row, column) = density[row * numBasis + column];
        }
    }

    tensor->MarkHostDirty();
    return std::move(*tensor);
}

// The molecule's nuclear coordinates, flat and atom-major.
std::vector<double> CoordinatesRowMajor(const qcx::molecule::Molecule& molecule) {
    const auto& coordinates = molecule.CoordinatesBohr();
    std::vector<double> flat(3 * molecule.AtomCount(), 0.0);

    for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
    {
        for (std::size_t direction = 0; direction < 3; ++direction)
        {
            flat[3 * atom + direction] = coordinates(atom, direction);
        }
    }

    return flat;
}

// The axis a quarter-transform contracts and the basis dimension it runs over.
struct AxisContraction {
    std::size_t axis = 0;
    std::size_t numBasis = 0;
};

// One quarter-transform of the AO two-electron tensor: contracts one of its
// four axes with the MO coefficients. The tensor is row-major, so axis k has
// stride numBasis^(3-k); the three free axes are decoded from a counter and
// the summed axis is the innermost loop.
std::vector<double> ContractAxis(const std::vector<double>& tensor,
                                 std::span<const double> coefficients,
                                 AxisContraction contraction) {
    const std::size_t numBasis = contraction.numBasis;
    const std::size_t axis = contraction.axis;
    const std::array<std::size_t, 4> strides{
        numBasis * numBasis * numBasis, numBasis * numBasis, numBasis, 1};
    const std::size_t axisStride = strides[axis];
    std::vector<double> transformed(tensor.size(), 0.0);
    std::array<std::size_t, 4> index{};
    const std::size_t freeCount = numBasis * numBasis * numBasis;

    for (std::size_t free = 0; free < freeCount; ++free)
    {
        // Decode the counter into the three axes this transform does not sum
        // over, in storage order.
        std::size_t remaining = free;
        std::size_t offset = 0;

        for (std::size_t dimension = 4; dimension-- > 0;)
        {
            if (dimension == axis)
            {
                continue;
            }

            index[dimension] = remaining % numBasis;
            remaining /= numBasis;
            offset += index[dimension] * strides[dimension];
        }

        for (std::size_t target = 0; target < numBasis; ++target)
        {
            double sum = 0.0;

            for (std::size_t source = 0; source < numBasis; ++source)
            {
                sum +=
                    coefficients[source * numBasis + target] * tensor[offset + source * axisStride];
            }

            transformed[offset + target * axisStride] = sum;
        }
    }

    return transformed;
}

// Transforms the AO tensor (uv|ls) into the MO tensor (pq|rs), chemists'
// notation, by the four quarter-transforms the state's input declares. A
// direct four-index transform would be numBasis^8 operations; this is four
// numBasis^5 passes.
std::vector<double> TransformEriToMo(const std::vector<double>& aoTensor,
                                     std::span<const double> coefficients,
                                     std::size_t numBasis) {
    const std::vector<double> lastAxis = ContractAxis(aoTensor, coefficients, {3, numBasis});
    const std::vector<double> thirdAxis = ContractAxis(lastAxis, coefficients, {2, numBasis});
    const std::vector<double> secondAxis = ContractAxis(thirdAxis, coefficients, {1, numBasis});
    return ContractAxis(secondAxis, coefficients, {0, numBasis});
}

// The screening structure the response state carries: its geometry digest,
// and one bound per AO pair, mu <= nu, each AO pair taking its containing
// shell pair's bound (the shell pair's own maximum over that block).
qcx::Result<response::ResponseScreening> BuildScreening(const qcx::molecule::Molecule& molecule,
                                                        const qcx::basisset::BasisSet& basisSet,
                                                        std::span<const double> coordinatesBohr,
                                                        std::span<const double> density,
                                                        std::size_t numBasis) {
    auto shellPairs = integrals::BuildShellPairs(molecule, basisSet);

    if (!shellPairs.has_value())
    {
        return std::unexpected(shellPairs.error());
    }

    auto bounds = integrals::ComputeTwoElectronPairBounds(molecule, basisSet);

    if (!bounds.has_value())
    {
        return std::unexpected(bounds.error());
    }

    if (bounds->size() != shellPairs->pairs.size())
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInternalError,
            "total gradient: the pair-bound build returned " + std::to_string(bounds->size()) +
                " bounds for " + std::to_string(shellPairs->pairs.size()) + " shell pairs"});
    }

    // The shell list is the basis set's own statement of how many functions it
    // spans: a reference shaped by another basis is refused here, before a
    // bound is written into an array of the wrong length.
    if (shellPairs->functionCount != numBasis)
    {
        return std::unexpected(Invalid("total gradient: the reference states " +
                                       std::to_string(numBasis) +
                                       " basis functions but the basis set spans " +
                                       std::to_string(shellPairs->functionCount) +
                                       "; the reference belongs to another basis"));
    }

    auto identity = response::MakeResponseReferenceIdentity(coordinatesBohr, density);

    if (!identity.has_value())
    {
        return std::unexpected(identity.error());
    }

    response::ResponseScreening screening;
    screening.geometry = identity->geometry;
    const std::size_t pairCount = numBasis * (numBasis + 1) / 2;
    screening.pairValues.assign(pairCount, 0.0);
    screening.pairDerivativeBounds.assign(pairCount, 0.0);

    for (std::size_t pair = 0; pair < shellPairs->pairs.size(); ++pair)
    {
        const integrals::ShellInfo& left = shellPairs->shells[shellPairs->pairs[pair].i];
        const integrals::ShellInfo& right = shellPairs->shells[shellPairs->pairs[pair].j];
        const std::size_t leftCount = integrals::ShellFunctionCount(left);
        const std::size_t rightCount = integrals::ShellFunctionCount(right);

        for (std::size_t rowOffset = 0; rowOffset < leftCount; ++rowOffset)
        {
            for (std::size_t columnOffset = 0; columnOffset < rightCount; ++columnOffset)
            {
                const std::size_t row = left.functionOffset + rowOffset;
                const std::size_t column = right.functionOffset + columnOffset;

                // A shell pair with i == j also carries its block's lower
                // triangle; the pair set is the upper one.
                if (row > column)
                {
                    continue;
                }

                const std::size_t index = row * (2 * numBasis - row + 1) / 2 + (column - row);
                screening.pairValues[index] = (*bounds)[pair].value;
                screening.pairDerivativeBounds[index] = (*bounds)[pair].derivative;
            }
        }
    }

    return screening;
}

// dE_nuc/dR for E_nuc = sum_{A<B} Z_A Z_B / |R_A - R_B|: the analytic
// derivative of the pair sum. The molecule module exposes the energy and no
// derivative of it, so the closed form is written here rather than reached
// through a second integral path.
Eigen::VectorXd NuclearRepulsionGradient(const qcx::molecule::Molecule& molecule) {
    const std::size_t atoms = molecule.AtomCount();
    const auto& coordinates = molecule.CoordinatesBohr();
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * atoms));

    for (std::size_t atom = 0; atom < atoms; ++atom)
    {
        for (std::size_t other = 0; other < atoms; ++other)
        {
            if (atom == other)
            {
                continue;
            }

            std::array<double, 3> delta{};
            double distanceSquared = 0.0;

            for (std::size_t direction = 0; direction < 3; ++direction)
            {
                delta[direction] = coordinates(atom, direction) - coordinates(other, direction);
                distanceSquared += delta[direction] * delta[direction];
            }

            const double distance = std::sqrt(distanceSquared);
            const double charges = static_cast<double>(molecule.Atoms()[atom].atomicNumber) *
                                   static_cast<double>(molecule.Atoms()[other].atomicNumber);
            const double factor = charges / (distanceSquared * distance);

            for (std::size_t direction = 0; direction < 3; ++direction)
            {
                gradient(static_cast<Eigen::Index>(3 * atom + direction)) -=
                    factor * delta[direction];
            }
        }
    }

    return gradient;
}

// The largest absolute entry of a block.
double LargestMagnitude(std::span<const double> values) {
    double largest = 0.0;

    for (const double value : values)
    {
        largest = std::max(largest, std::abs(value));
    }

    return largest;
}

// The exact-exchange treatment of one Kohn-Sham gradient: the functional's
// split, the weighted combined kernel when the long-range channel is active,
// and the scalar factor the legacy unit-Coulomb paths multiply by.
struct GradientExchange {
    response::ExactExchangeSplit split{1.0, 0.0, 0.0};
    std::optional<integrals::TwoElectronKernel> kernel;
    double fraction = 1.0;
};

qcx::Result<GradientExchange> MakeGradientExchange(const excgrid::ExactExchange& parts) {
    GradientExchange exchange;
    exchange.split = response::ExactExchangeSplit{parts.fullRange, parts.longRange, parts.omega};
    auto splitValid = response::ValidateExactExchangeSplit(exchange.split);

    if (!splitValid.has_value())
    {
        return std::unexpected(
            qcx::WithContext(splitValid.error(), "total gradient exact exchange: "));
    }

    if (parts.longRange == 0.0)
    {
        exchange.fraction = parts.fullRange;
        return exchange;
    }

    std::vector<integrals::KernelTerm> terms;

    if (parts.fullRange != 0.0)
    {
        terms.push_back(
            integrals::KernelTerm{integrals::KernelKind::kCoulomb, parts.fullRange, 0.0});
    }

    terms.push_back(
        integrals::KernelTerm{integrals::KernelKind::kErf, parts.longRange, parts.omega});
    auto kernel = integrals::TwoElectronKernel::Create(std::move(terms));

    if (!kernel.has_value())
    {
        return std::unexpected(qcx::WithContext(kernel.error(), "total gradient exact exchange: "));
    }

    exchange.kernel = std::move(*kernel);
    exchange.fraction = 1.0;
    return exchange;
}

qcx::Result<GradientExchange> ResolveGradientExchange(const qcx::grid::XcGridEngine& engine) {
    return MakeGradientExchange(engine.Functional().ExactExchangeParts());
}

qcx::Result<GradientExchange> ResolveGradientExchange(const TotalGradientOptions& options) {
    if (!options.xc.has_value())
    {
        return GradientExchange{};
    }

    auto resolved = excgrid::ResolveFunctional(options.xc->functional,
                                               excgrid::ConsumerSupport{/*rangeSeparatedExchange=*/
                                                                        true});

    if (!resolved.has_value())
    {
        return std::unexpected(Invalid("total gradient: cannot resolve the exchange-correlation "
                                       "functional '" +
                                       options.xc->functional + "'"));
    }

    return MakeGradientExchange((*resolved)->ExactExchangeParts());
}

// One restricted Kohn-Sham gradient's exchange-correlation half: the run's
// grid engine, that grid's geometric derivative provider, the fixed-density
// potential at the reference density, and the thresholds every walk screens
// under.
//
// The engine, the provider and the thresholds are built from ONE settings
// object and ONE tolerance - the same pair the energy path was handed. A
// gradient that re-derived either would differentiate a different energy,
// and every number in it would still look reasonable; that is the risk this
// struct exists to make unrepresentable.
struct KohnShamContext {
    std::shared_ptr<qcx::grid::XcGridEngine> engine;
    std::unique_ptr<excgrid::GridDerivativeProvider> provider;
    Eigen::MatrixXd potential;
    qcx::grid::XcIntegrationThresholds thresholds;
    GradientExchange exchange;
};

// The same half resolved by spin: one potential per spin density.
struct SpinKohnShamContext {
    std::shared_ptr<qcx::grid::XcGridEngine> engine;
    std::unique_ptr<excgrid::GridDerivativeProvider> provider;
    Eigen::MatrixXd potentialAlpha;
    Eigen::MatrixXd potentialBeta;
    qcx::grid::XcIntegrationThresholds thresholds;
    GradientExchange exchange;
};

qcx::Result<SpinKohnShamContext> BuildSpinKohnShamContext(const qcx::molecule::Molecule& molecule,
                                                          const qcx::basisset::BasisSet& basisSet,
                                                          std::size_t numBasis,
                                                          const Eigen::MatrixXd& densityAlpha,
                                                          const Eigen::MatrixXd& densityBeta,
                                                          const TotalGradientXcOptions& xcOptions);

// Builds the exchange-correlation half from the reference and the run's own
// keys.
//
// The potential is evaluated exactly as the energy path evaluates it: the
// closed-shell split (D/2, D/2) through EvaluateScreened at the run's
// screening tolerance and batch, with the restricted potential recovered as
// V = (V_alpha + V_beta) / 2 - the engine's own chain rule for the split.
//
// \param molecule The reference molecule.
// \param basisSet The basis the reference was run in.
// \param reference The validated reference state.
// \param xcOptions The run's functional, grid, tolerance and batch.
// \returns The context, or an Error: whatever the engine, the geometry
// translation or the provider refuse, plus kInvalidArgument
// when the grid's AO count is not the reference's basis-function count - a
// reference and a basis that describe different dimensions.
qcx::Result<KohnShamContext> BuildKohnShamContext(const qcx::molecule::Molecule& molecule,
                                                  const qcx::basisset::BasisSet& basisSet,
                                                  const qcx::scf::ScfGradientReference& reference,
                                                  const TotalGradientXcOptions& xcOptions) {
    const std::size_t numBasis = reference.numBasisFunctions;
    const Eigen::Index basis = static_cast<Eigen::Index>(numBasis);

    if (reference.density.rows() != basis || reference.density.cols() != basis)
    {
        return std::unexpected(
            Invalid("total gradient: the reference density must be numBasis x numBasis = " +
                    std::to_string(numBasis) + " x " + std::to_string(numBasis) +
                    " for the exchange-correlation potential; the reference carries " +
                    std::to_string(reference.density.rows()) + " x " +
                    std::to_string(reference.density.cols())));
    }

    // The closed-shell split and the restricted chain rule, exactly as the
    // energy path evaluates the potential: EvaluateScreened(D/2, D/2, ...)
    // with the run's own batch and tolerance, and V = (V_alpha + V_beta) / 2.
    const Eigen::MatrixXd halfDensity = 0.5 * reference.density;
    auto spin =
        BuildSpinKohnShamContext(molecule, basisSet, numBasis, halfDensity, halfDensity, xcOptions);

    if (!spin.has_value())
    {
        return std::unexpected(spin.error());
    }

    Eigen::MatrixXd potential = 0.5 * (spin->potentialAlpha + spin->potentialBeta);
    return KohnShamContext{std::move(spin->engine),
                           std::move(spin->provider),
                           std::move(potential),
                           spin->thresholds,
                           std::move(spin->exchange)};
}

// The spin-resolved form of the exchange-correlation half: the same engine,
// provider and thresholds, and the potential of each spin at the reference's
// spin densities, evaluated as the unrestricted energy path evaluates it.
qcx::Result<SpinKohnShamContext> BuildSpinKohnShamContext(const qcx::molecule::Molecule& molecule,
                                                          const qcx::basisset::BasisSet& basisSet,
                                                          std::size_t numBasis,
                                                          const Eigen::MatrixXd& densityAlpha,
                                                          const Eigen::MatrixXd& densityBeta,
                                                          const TotalGradientXcOptions& xcOptions) {
    // The engine and the provider take the SAME settings object: the
    // provider answers for a block only when it was built from the parameters
    // that produced the block, so a second derivation of them would let the
    // two disagree about which points exist.
    auto engine = CreateXcGridEngine(molecule,
                                     basisSet,
                                     xcOptions.functional,
                                     xcOptions.grid,
                                     densityAlpha,
                                     densityBeta,
                                     excgrid::ConsumerSupport{/*rangeSeparatedExchange=*/true});

    if (!engine.has_value())
    {
        return std::unexpected(engine.error());
    }

    // The engine is shared because the context is moved into the caller's
    // optional and the grid walks read it after the potential is formed.
    std::shared_ptr<qcx::grid::XcGridEngine> sharedEngine =
        std::make_shared<qcx::grid::XcGridEngine>(std::move(*engine));

    if (sharedEngine->AOCount() != numBasis)
    {
        return std::unexpected(Invalid(
            "total gradient: the basis set spans " + std::to_string(sharedEngine->AOCount()) +
            " basis functions but the reference states " + std::to_string(numBasis) +
            "; the reference belongs to another basis"));
    }

    auto evaluation = sharedEngine->EvaluateScreened(
        densityAlpha, densityBeta, xcOptions.screeningTolerance, xcOptions.batch);

    if (!evaluation.has_value())
    {
        return std::unexpected(evaluation.error());
    }

    auto geometry = qcx::grid::ToExcgridGeometry(molecule);

    if (!geometry.has_value())
    {
        return std::unexpected(geometry.error());
    }

    auto provider =
        excgrid::CreateGridDerivativeProvider(*geometry, sharedEngine->GridParameters());

    if (!provider.has_value())
    {
        return std::unexpected(qcx::grid::TranslateExcgridError(
            provider.error(),
            "total gradient: the grid's geometric derivative provider could "
            "not be built"));
    }

    auto exchange = ResolveGradientExchange(*sharedEngine);

    if (!exchange.has_value())
    {
        return std::unexpected(exchange.error());
    }

    return SpinKohnShamContext{std::move(sharedEngine),
                               std::move(*provider),
                               std::move(evaluation->potentialAlpha),
                               std::move(evaluation->potentialBeta),
                               qcx::grid::XcIntegrationThresholds::FromEnergyPath(
                                   xcOptions.grid, xcOptions.screeningTolerance),
                               std::move(*exchange)};
}

// A rank-2 CPU tensor holding an Eigen matrix: the shape the direct builder
// and the derivative walks take their operands in.
qcx::Result<qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>> MatrixTensor(
    const Eigen::MatrixXd& matrix) {
    const std::size_t rows = static_cast<std::size_t>(matrix.rows());
    const std::size_t columns = static_cast<std::size_t>(matrix.cols());
    auto tensor = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({rows, columns});

    if (!tensor.has_value())
    {
        return std::unexpected(tensor.error());
    }

    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            (*tensor)(row, column) =
                matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column));
        }
    }

    tensor->MarkHostDirty();
    return std::move(*tensor);
}

Eigen::MatrixXd MatrixOfTensor(const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& tensor) {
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

// One direct build of the closed-shell Fock at the spatial density rho = D/2,
// with the core Hamiltonian the builder was created with already added.
qcx::Result<Eigen::MatrixXd> BuildDirectFock(
    const integrals::DirectJkFockBuilder& builder,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& spatialDensity,
    std::size_t numBasis) {
    auto built = builder.BuildFock(spatialDensity);

    if (!built.has_value())
    {
        return std::unexpected(built.error());
    }

    Eigen::MatrixXd fock(static_cast<Eigen::Index>(numBasis), static_cast<Eigen::Index>(numBasis));

    for (std::size_t row = 0; row < numBasis; ++row)
    {
        for (std::size_t column = 0; column < numBasis; ++column)
        {
            fock(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                (*built)(row, column);
        }
    }

    return fock;
}

// The core Hamiltonian H = T + V as the direct builder takes it.
qcx::Result<qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>> BuildCoreTensor(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::size_t numBasis,
    const Eigen::MatrixXd* oneBody = nullptr) {
    const auto kinetic = integrals::BuildKineticMatrix(molecule, basisSet);

    if (!kinetic.has_value())
    {
        return std::unexpected(kinetic.error());
    }

    const auto nuclearAttraction = integrals::BuildNuclearAttractionMatrix(molecule, basisSet);

    if (!nuclearAttraction.has_value())
    {
        return std::unexpected(nuclearAttraction.error());
    }

    auto core = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({numBasis, numBasis});

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    for (std::size_t row = 0; row < numBasis; ++row)
    {
        for (std::size_t column = 0; column < numBasis; ++column)
        {
            (*core)(row, column) = (*kinetic)(row, column) + (*nuclearAttraction)(row, column);
        }
    }

    // The one-body terms the SCF assembled, added after T + V in the
    // assembly's own order (AssembleCoreHamiltonian: (T + V) + sum V_term).
    if (oneBody != nullptr)
    {
        for (std::size_t row = 0; row < numBasis; ++row)
        {
            for (std::size_t column = 0; column < numBasis; ++column)
            {
                (*core)(row, column) +=
                    (*oneBody)(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column));
            }
        }
    }

    core->MarkHostDirty();
    return std::move(*core);
}

// The direct builder's mapping of the run's one screening decision: the
// preset's Schwarz threshold, the density and per-element screens on
// `eri.screen`, the batch cap, and the certified fp32 lane pinned off so the
// arithmetic does not depend on the density's routing.
integrals::FockBuildOptions DirectBuildOptions(const integrals::EriDenseOptions& eriOptions) {
    integrals::FockBuildOptions buildOptions;
    buildOptions.accuracy = eriOptions.accuracy;
    buildOptions.useDensityScreening = eriOptions.screen;
    buildOptions.usePerElementScreening = eriOptions.screen;
    buildOptions.useCertifiedMixedPrecision = false;
    buildOptions.maxBatchBytes = eriOptions.maxBatchBytes;
    return buildOptions;
}

// The reference's own Fock, evaluated at its density by the direct screened
// builder - the matrix the SCF converged against, formed without the dense
// tensor.
//
// The Hartree-Fock route is the full build, H + 2 J(rho) - K(rho). A
// restricted Kohn-Sham reference was converged against
//     F_KS = (H + J) + V_xc - c_HF ((H + J) - F_RHF),
// so the Coulomb-only build supplies (H + J), the route's potential V_xc,
// and the full build the exchange the functional scales; a functional with
// c_HF = 0 never forms the full build.
qcx::Result<Eigen::MatrixXd> BuildReferenceFock(const qcx::molecule::Molecule& molecule,
                                                const qcx::basisset::BasisSet& basisSet,
                                                const qcx::scf::ScfGradientReference& reference,
                                                const integrals::EriDenseOptions& eriOptions,
                                                const Eigen::MatrixXd* potential,
                                                const GradientExchange& exchange,
                                                const Eigen::MatrixXd* oneBody) {
    const std::size_t numBasis = reference.numBasisFunctions;
    auto core = BuildCoreTensor(molecule, basisSet, numBasis, oneBody);

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    // The builder's density argument is the spatial closed-shell density
    // rho = D / 2, so the reference's spin-summed D is halved here once.
    auto spatialDensity = MatrixTensor(0.5 * reference.density);

    if (!spatialDensity.has_value())
    {
        return std::unexpected(spatialDensity.error());
    }

    const integrals::FockBuildOptions buildOptions = DirectBuildOptions(eriOptions);

    const bool kohnSham = potential != nullptr;
    const bool weightedExchange = exchange.kernel.has_value();
    std::optional<Eigen::MatrixXd> fullFock;

    if (!kohnSham || (!weightedExchange && exchange.fraction != 0.0))
    {
        auto full = integrals::DirectJkFockBuilder::Create(molecule, basisSet, *core, buildOptions);

        if (!full.has_value())
        {
            return std::unexpected(full.error());
        }

        auto built = BuildDirectFock(*full, *spatialDensity, numBasis);

        if (!built.has_value())
        {
            return std::unexpected(built.error());
        }

        fullFock = std::move(*built);
    }

    if (!kohnSham)
    {
        return std::move(*fullFock);
    }

    auto coulombOptions = buildOptions;
    coulombOptions.buildCoulombOnly = true;
    auto coulomb =
        integrals::DirectJkFockBuilder::Create(molecule, basisSet, *core, coulombOptions);

    if (!coulomb.has_value())
    {
        return std::unexpected(coulomb.error());
    }

    auto coulombOnly = BuildDirectFock(*coulomb, *spatialDensity, numBasis);

    if (!coulombOnly.has_value())
    {
        return std::unexpected(coulombOnly.error());
    }

    Eigen::MatrixXd fock = *coulombOnly + *potential;

    if (weightedExchange)
    {
        auto exchangeBuilder =
            integrals::DirectJkFockBuilder::Create(molecule, basisSet, *core, buildOptions);

        if (!exchangeBuilder.has_value())
        {
            return std::unexpected(exchangeBuilder.error());
        }

        const integrals::JkRequest request{
            &*spatialDensity, integrals::DensitySymmetry::kSymmetric, false, true};
        auto built = exchangeBuilder->BuildJkMany(
            std::span<const integrals::JkRequest>(&request, 1), &*exchange.kernel);

        if (!built.has_value())
        {
            return std::unexpected(built.error());
        }

        if (!built->matrices[0].exchange.has_value())
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "total gradient: the exchange kernel build returned no exchange "
                           "matrix"});
        }

        fock -= MatrixOfTensor(*built->matrices[0].exchange);
    } else if (exchange.fraction != 0.0)
    { fock -= exchange.fraction * (*coulombOnly - *fullFock); }

    return fock;
}

// The reference Fock of a fitted route, rebuilt by the SCF's own builder
// family: ri_j_link through RiJkFockBuilder (RI-J beside the direct
// exchange-only builder), ri_jk through RiFullFockBuilder (both halves from
// the metric-transformed tensor). The halves are assembled as the SCF's
// seam assembles them: F = H + 2 J(rho) - c K(rho) (+ V for Kohn-Sham), with
// rho = D / 2. The Hartree-Fock ri_j_link Fock is the builder's own fused
// BuildFock, so it is the matrix the SCF iterated with.
qcx::Result<Eigen::MatrixXd> BuildFittedReferenceFock(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const TotalGradientOptions& options,
    const Eigen::MatrixXd* potential,
    const GradientExchange& exchange,
    const Eigen::MatrixXd* oneBody) {
    if (options.route == TwoElectronGradientRoute::kRiJk && exchange.kernel.has_value())
    {
        return std::unexpected(qcx::Refuse(
            refusal::kGradientRangeSeparatedRiJkUnserved,
            "total gradient: range-separated exact exchange is not served on the ri_jk route"));
    }

    const std::size_t numBasis = reference.numBasisFunctions;
    auto core = BuildCoreTensor(molecule, basisSet, numBasis, oneBody);

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    auto spatialDensity = MatrixTensor(0.5 * reference.density);

    if (!spatialDensity.has_value())
    {
        return std::unexpected(spatialDensity.error());
    }

    integrals::RiEngineOptions engine;
    engine.accuracy = options.eri.accuracy;
    engine.maxBatchBytes = options.eri.maxBatchBytes;
    engine.metricFloorEpsilon = options.ri->metricFloorEpsilon;
    engine.exchangeKernel = exchange.kernel;
    Eigen::MatrixXd hamiltonian(static_cast<Eigen::Index>(numBasis),
                                static_cast<Eigen::Index>(numBasis));

    for (std::size_t u = 0; u < numBasis; ++u)
    {
        for (std::size_t v = 0; v < numBasis; ++v)
        {
            hamiltonian(static_cast<Eigen::Index>(u), static_cast<Eigen::Index>(v)) = (*core)(u, v);
        }
    }

    const auto toMatrix = [numBasis](
                              const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& t) {
        Eigen::MatrixXd m(static_cast<Eigen::Index>(numBasis), static_cast<Eigen::Index>(numBasis));

        for (std::size_t u = 0; u < numBasis; ++u)
        {
            for (std::size_t v = 0; v < numBasis; ++v)
            {
                m(static_cast<Eigen::Index>(u), static_cast<Eigen::Index>(v)) = t(u, v);
            }
        }

        return m;
    };

    Eigen::MatrixXd twoCoulomb;
    Eigen::MatrixXd exchangeMatrix;

    if (options.route == TwoElectronGradientRoute::kRiJLink)
    {
        auto builder = integrals::RiJkFockBuilder::Create(
            molecule, basisSet, *options.ri->auxBasis, *core, engine);

        if (!builder.has_value())
        {
            return std::unexpected(builder.error());
        }

        if (potential == nullptr)
        {
            auto fused = builder->BuildFock(*spatialDensity);

            if (!fused.has_value())
            {
                return std::unexpected(fused.error());
            }

            return toMatrix(*fused);
        }

        auto coulomb = builder->BuildCoulombOnly(*spatialDensity);

        if (!coulomb.has_value())
        {
            return std::unexpected(coulomb.error());
        }

        twoCoulomb = toMatrix(*coulomb);

        if (exchange.fraction != 0.0)
        {
            auto exchangeOnly = builder->BuildExchangeOnly(*spatialDensity);

            if (!exchangeOnly.has_value())
            {
                return std::unexpected(exchangeOnly.error());
            }

            exchangeMatrix = hamiltonian - toMatrix(*exchangeOnly);
        }
    } else
    {
        auto zero = MatrixTensor(Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(numBasis),
                                                       static_cast<Eigen::Index>(numBasis)));

        if (!zero.has_value())
        {
            return std::unexpected(zero.error());
        }

        auto builder = integrals::RiFullFockBuilder::Create(
            molecule, basisSet, *options.ri->auxBasis, *zero, engine);

        if (!builder.has_value())
        {
            return std::unexpected(builder.error());
        }

        const Eigen::MatrixXd occupied =
            reference.coefficients.leftCols(static_cast<Eigen::Index>(reference.numOccupied));
        auto halves = builder->BuildFockHalves(*spatialDensity, occupied);

        if (!halves.has_value())
        {
            return std::unexpected(halves.error());
        }

        twoCoulomb = 2.0 * toMatrix(halves->coulomb);
        exchangeMatrix = toMatrix(halves->exchange);
    }

    Eigen::MatrixXd fock = hamiltonian + twoCoulomb;

    if (potential != nullptr)
    {
        fock += *potential;

        if (exchange.fraction != 0.0)
        {
            fock -= exchange.fraction * exchangeMatrix;
        }
    } else
    {
        fock -= exchangeMatrix;
    }

    return fock;
}

// The fitted routes' skeleton: the RI-J gradient of E_J = 1/2 d^T M^-1 d,
// and either the four-index exchange skeleton (ri_j_link) or the RI-K one
// (ri_jk), in the four-index walk's conventions (E_K = 1/2 sum D D (ul|vs)).
qcx::Result<integrals::TwoElectronSkeletonGradient> FittedSkeleton(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const TotalGradientOptions& options,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& densityTensor,
    const GradientExchange& exchange) {
    if (options.route == TwoElectronGradientRoute::kRiJk && exchange.kernel.has_value())
    {
        return std::unexpected(qcx::Refuse(
            refusal::kGradientRangeSeparatedRiJkUnserved,
            "total gradient: range-separated exact exchange is not served on the ri_jk route"));
    }

    integrals::RiEngineOptions engine;
    engine.accuracy = options.eri.accuracy;
    engine.maxBatchBytes = options.eri.maxBatchBytes;
    engine.metricFloorEpsilon = options.ri->metricFloorEpsilon;
    auto coulomb = integrals::ComputeRiCoulombGradient(
        molecule, basisSet, *options.ri->auxBasis, densityTensor, engine);

    if (!coulomb.has_value())
    {
        return std::unexpected(coulomb.error());
    }

    integrals::TwoElectronSkeletonGradient skeleton;
    skeleton.coulombSkeleton = std::move(coulomb->gradient);
    skeleton.coulombEnergy = coulomb->energy;

    if (options.route == TwoElectronGradientRoute::kRiJLink)
    {
        integrals::TwoElectronFockDerivativeOptions twoElectronOptions;
        twoElectronOptions.accuracy = options.eri.accuracy;
        twoElectronOptions.useDensityScreening = options.useDensityScreening;
        twoElectronOptions.exchangeKernel = exchange.kernel;
        auto exact = integrals::ComputeTwoElectronSkeletonGradient(molecule,
                                                                   basisSet,
                                                                   densityTensor,
                                                                   RowMajor(reference.coefficients),
                                                                   reference.numBasisFunctions,
                                                                   twoElectronOptions);

        if (!exact.has_value())
        {
            return std::unexpected(exact.error());
        }

        skeleton.exchangeSkeleton = std::move(exact->exchangeSkeleton);
        skeleton.exchangeEnergy = exact->exchangeEnergy;
        skeleton.counts = exact->counts;
        return skeleton;
    }

    integrals::RiExchangeGradientOptions exchangeOptions;
    exchangeOptions.accuracy = options.eri.accuracy;
    exchangeOptions.metricFloorEpsilon = options.ri->metricFloorEpsilon;
    auto riExchange = integrals::ComputeRiExchangeGradient(
        molecule, basisSet, *options.ri->auxBasis, densityTensor, exchangeOptions);

    if (!riExchange.has_value())
    {
        return std::unexpected(riExchange.error());
    }

    skeleton.exchangeSkeleton = std::move(riExchange->gradient);
    skeleton.exchangeEnergy = riExchange->energy;
    return skeleton;
}

// The one-body terms' side of a gradient: their summed matrix (the part of
// the core Hamiltonian the SCF assembled), and at the reference density their
// energies and gradients.
struct OneBodyGradientPart {
    Eigen::MatrixXd termMatrix;
    double electronic = 0.0;
    double constant = 0.0;
    Eigen::VectorXd nuclear;
    Eigen::VectorXd external;
};

// The exactly-once check: the term list handed to the gradient is the list
// the reference's SCF assembled, by digest, both ways.
qcx::Result<void> CheckOneBodyTerms(const qcx::scf::OneBodyTermList* terms,
                                    std::uint64_t referenceDigest) {
    const std::uint64_t listDigest = terms != nullptr ? terms->Digest() : 0;

    if (listDigest == referenceDigest)
    {
        return {};
    }

    if (referenceDigest == 0)
    {
        return std::unexpected(Invalid(
            std::string(kRefusalOneBodyTermNotInScf) + ": the gradient was given the term(s) '" +
            terms->Names() +
            "' but the reference's SCF assembled no term, so the gradient would differentiate an "
            "energy that state is not the minimum of; assemble the terms into the SCF "
            "Hamiltonian (scf::AssembleCoreHamiltonian) and stamp the reference with the "
            "assembly's digest"));
    }

    if (listDigest == 0)
    {
        return std::unexpected(Invalid(
            std::string(kRefusalOneBodyTermMissingFromGradient) +
            ": the reference was converged with one-body terms but the gradient was given none; "
            "pass the same list through TotalGradientOptions::oneBodyTerms"));
    }

    return std::unexpected(
        Invalid(std::string(kRefusalOneBodyTermMismatch) + ": the gradient's term(s) '" +
                terms->Names() + "' differ from the ones the reference's SCF assembled (digest " +
                std::to_string(listDigest) + " against " + std::to_string(referenceDigest) +
                "): a parameter, a term or the order changed between the two"));
}

qcx::Result<OneBodyGradientPart> EvaluateOneBodyTerms(const qcx::molecule::Molecule& molecule,
                                                      const qcx::basisset::BasisSet& basisSet,
                                                      const qcx::scf::OneBodyTermList& terms,
                                                      const Eigen::MatrixXd& densityAlpha,
                                                      const Eigen::MatrixXd& densityBeta) {
    const std::size_t n = static_cast<std::size_t>(densityAlpha.rows());
    const std::vector<double> alpha = RowMajor(densityAlpha);
    const std::vector<double> beta = RowMajor(densityBeta);
    qcx::scf::OneBodyContext context;
    context.molecule = &molecule;
    context.basisSet = &basisSet;
    context.numBasisFunctions = n;

    OneBodyGradientPart part;
    std::vector<double> termMatrix(n * n, 0.0);
    part.nuclear = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * molecule.AtomCount()));
    part.external =
        Eigen::VectorXd::Zero(static_cast<Eigen::Index>(terms.ExternalCoordinateCount()));
    std::size_t externalOffset = 0;

    for (const auto& term : terms.Terms())
    {
        // The static assembly first, with no density, exactly as the SCF's.
        context.densityAlpha = {};
        context.densityBeta = {};
        auto added = term->AddFock(context, termMatrix);

        if (!added.has_value())
        {
            return std::unexpected(added.error());
        }

        context.densityAlpha = alpha;
        context.densityBeta = beta;
        auto energy = term->Energy(context);

        if (!energy.has_value())
        {
            return std::unexpected(energy.error());
        }

        part.electronic += energy->electronic;
        part.constant += energy->constant;
        const std::size_t externalCount = term->ExternalCoordinateCount();
        auto gradient = term->AddGradient(
            context,
            std::span<double>(part.nuclear.data(), static_cast<std::size_t>(part.nuclear.size())),
            std::span<double>(part.external.data() + externalOffset, externalCount));

        if (!gradient.has_value())
        {
            return std::unexpected(gradient.error());
        }

        externalOffset += externalCount;
    }

    part.termMatrix = Eigen::Map<const Eigen::MatrixXd>(
        termMatrix.data(), static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    return part;
}

} // namespace

qcx::Result<response::ResponseOperatorBand> ResolveOperatorBand(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const integrals::EriDenseOptions& eriOptions) {
    auto pairList = integrals::BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    // The same estimate and cap BuildEriTensorGeneral applies before it
    // enumerates, so the automatic choice cannot select a dense build that
    // the engine would then refuse.
    const std::size_t estimateBytes =
        integrals::DenseEriTensorEstimateBytes(pairList->functionCount, pairList->pairs.size());

    if (estimateBytes <= eriOptions.maxTensorBytes)
    {
        return response::ResponseOperatorBand::kDenseTensor;
    }

    return response::ResponseOperatorBand::kMatrixFree;
}

qcx::Result<response::ResponseState> BuildResponseState(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const integrals::EriDenseOptions& eriOptions,
    const response::ResponseSolveOptions& solverOptions,
    std::optional<TotalGradientKohnShamRoute> kohnSham,
    response::ResponseOperatorBand band) {
    const std::size_t numBasis = reference.numBasisFunctions;
    const Eigen::Index basis = static_cast<Eigen::Index>(numBasis);

    if (!internal::IsClosedShellMolecule(molecule))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kGradientOpenShell,
                        "total gradient: the molecule is not a closed shell; the total gradient is "
                        "closed-shell only (an open-shell response is not implemented)"));
    }

    auto validated = internal::ValidateClosedShellReference(molecule, reference, "total gradient");

    if (!validated.has_value())
    {
        return std::unexpected(validated.error());
    }

    if (kohnSham.has_value() &&
        (kohnSham->potential.rows() != basis || kohnSham->potential.cols() != basis))
    {
        return std::unexpected(
            Invalid("total gradient: the Kohn-Sham potential must be numBasis x numBasis = " +
                    std::to_string(numBasis) + " x " + std::to_string(numBasis) +
                    "; the route carries " + std::to_string(kohnSham->potential.rows()) + " x " +
                    std::to_string(kohnSham->potential.cols())));
    }

    const auto kinetic = integrals::BuildKineticMatrix(molecule, basisSet);

    if (!kinetic.has_value())
    {
        return std::unexpected(kinetic.error());
    }

    const auto nuclearAttraction = integrals::BuildNuclearAttractionMatrix(molecule, basisSet);

    if (!nuclearAttraction.has_value())
    {
        return std::unexpected(nuclearAttraction.error());
    }

    Eigen::MatrixXd core(static_cast<Eigen::Index>(numBasis), static_cast<Eigen::Index>(numBasis));

    for (std::size_t row = 0; row < numBasis; ++row)
    {
        for (std::size_t column = 0; column < numBasis; ++column)
        {
            core(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                (*kinetic)(row, column) + (*nuclearAttraction)(row, column);
        }
    }

    const std::vector<double> density = RowMajor(reference.density);
    const std::vector<double> coefficients = RowMajor(reference.coefficients);
    const std::vector<double> orbitalEnergies(reference.orbitalEnergies.data(),
                                              reference.orbitalEnergies.data() +
                                                  reference.orbitalEnergies.size());
    const std::vector<double> coordinates = CoordinatesRowMajor(molecule);

    auto screening = BuildScreening(molecule, basisSet, coordinates, density, numBasis);

    if (!screening.has_value())
    {
        return std::unexpected(screening.error());
    }

    response::ResponseStateReference input;
    input.converged = true;
    input.numBasisFunctions = numBasis;
    input.numOccupied = reference.numOccupied;
    input.numVirtual = reference.numVirtual;
    input.coordinatesBohr = coordinates;
    input.moCoefficients = coefficients;
    input.orbitalEnergies = orbitalEnergies;
    input.density = density;
    input.history.scfIterations = static_cast<std::size_t>(reference.iterations);
    input.history.achievedEnergyDelta = reference.achievedEnergyDelta;
    input.history.achievedRmsDensityChange = reference.achievedRmsDensityChange;

    // The automatic policy: the dense tensor where the engine's own estimate
    // admits it, the matrix-free band where it does not. Resolving here means
    // every caller - the benchmark's two arms and the gradient tests' oracle -
    // gets the faster per-application representation whenever the tensor fits.
    if (band == response::ResponseOperatorBand::kAuto)
    {
        auto resolved = ResolveOperatorBand(molecule, basisSet, eriOptions);

        if (!resolved.has_value())
        {
            return std::unexpected(resolved.error());
        }

        band = *resolved;
    }

    // The matrix-free band: the derivative owns the direct screened Fock
    // engine, which supplies the reference Fock here and every operator
    // application after. No dense ERI tensor is built, and the state's input
    // carries no MO tensor - that array is exactly what this band does not
    // have.
    if (band == response::ResponseOperatorBand::kMatrixFree)
    {
        response::MatrixFreeEriDerivativeOptions derivativeOptions;
        derivativeOptions.accuracy = eriOptions.accuracy;
        // The dense build's Schwarz switch is the one screening decision the
        // run states; on this band it becomes the builder's density and
        // per-element screening. With it off the action is the exact
        // contraction, which is the agreement test's configuration.
        derivativeOptions.useDensityScreening = eriOptions.screen;
        derivativeOptions.usePerElementScreening = eriOptions.screen;
        derivativeOptions.maxBatchBytes = eriOptions.maxBatchBytes;

        // The operator's fraction is the method's: the Roothaan reference is
        // unscaled, the Kohn-Sham one carries the functional's c_HF.
        const double exchangeFraction = kohnSham.has_value() ? kohnSham->exchangeFraction : 1.0;
        const std::vector<double> coreRowMajor = RowMajor(core);
        auto derivative = response::MatrixFreeEriDerivative::Create(
            molecule,
            basisSet,
            coreRowMajor,
            response::ResponseLayout{reference.numOccupied, reference.numVirtual},
            numBasis,
            coefficients,
            exchangeFraction,
            derivativeOptions);

        if (!derivative.has_value())
        {
            return std::unexpected(derivative.error());
        }

        // The Fock at the reference density, from the same builder the action
        // runs: one engine, one screen, so the reference and the operator
        // cannot be two different contractions.
        //
        // The builder's density argument is the spatial closed-shell density
        // rho = D / 2, so the reference's spin-summed D is halved here once.
        // The Hartree-Fock route reads the full Roothaan Fock. A restricted
        // Kohn-Sham reference was converged against
        //     F_KS = (H + J) + V_xc - c_HF ((H + J) - F_RHF),
        // so the derivative's Coulomb Fock is (H + J), its full Fock is
        // F_RHF, and the parenthesised difference is the exchange the
        // functional scales. A functional with c_HF = 0 carries no exchange
        // at all, and the full Fock is then never formed.
        std::vector<double> fock;
        const std::size_t matrixSize = numBasis * numBasis;
        std::vector<double> spatialDensity(matrixSize, 0.0);

        for (std::size_t index = 0; index < matrixSize; ++index)
        {
            spatialDensity[index] = 0.5 * density[index];
        }

        if (kohnSham.has_value())
        {
            auto coulombOnly = derivative->CoulombFock(spatialDensity);

            if (!coulombOnly.has_value())
            {
                return std::unexpected(coulombOnly.error());
            }

            const std::vector<double> potential = RowMajor(kohnSham->potential);
            fock.assign(matrixSize, 0.0);

            for (std::size_t index = 0; index < matrixSize; ++index)
            {
                fock[index] = (*coulombOnly)[index] + potential[index];
            }

            if (kohnSham->exchangeFraction != 0.0)
            {
                auto evaluated = derivative->ReferenceFock(spatialDensity);

                if (!evaluated.has_value())
                {
                    return std::unexpected(evaluated.error());
                }

                for (std::size_t index = 0; index < matrixSize; ++index)
                {
                    fock[index] -=
                        kohnSham->exchangeFraction * ((*coulombOnly)[index] - (*evaluated)[index]);
                }
            }
        } else
        {
            auto evaluated = derivative->ReferenceFock(spatialDensity);

            if (!evaluated.has_value())
            {
                return std::unexpected(evaluated.error());
            }

            fock = std::move(*evaluated);
        }

        input.fock = fock;

        // The operator's callback captures a copy of the shared pointer, so
        // the derivative lives exactly as long as the state can apply it.
        auto sharedDerivative =
            std::make_shared<response::MatrixFreeEriDerivative>(std::move(*derivative));

        // The state copies every array at construction, so the locals above
        // only have to outlive this call. The callback's captures (the
        // Kohn-Sham engine and action) are the caller's to keep alive.
        if (kohnSham.has_value())
        {
            return response::ResponseState::CreateMatrixFree(input,
                                                             std::move(*screening),
                                                             std::move(sharedDerivative),
                                                             solverOptions,
                                                             std::move(kohnSham->kernel));
        }

        return response::ResponseState::CreateMatrixFree(
            input, std::move(*screening), std::move(sharedDerivative), solverOptions);
    }

    // The dense-tensor band: the admission-capped AO tensor, its MO
    // transform, and the SCF module's own evaluator for the reference Fock.
    auto eriTensor = integrals::BuildEriTensorGeneral(molecule, basisSet, eriOptions);

    if (!eriTensor.has_value())
    {
        return std::unexpected(eriTensor.error());
    }

    const auto& shape = eriTensor->Shape();

    if (shape[0] != numBasis || shape[1] != numBasis || shape[2] != numBasis ||
        shape[3] != numBasis)
    {
        return std::unexpected(
            Invalid("total gradient: the reference states " + std::to_string(numBasis) +
                    " basis functions but the basis set spans " + std::to_string(shape[0]) +
                    "; the reference belongs to another basis"));
    }

    // The Fock at the reference density, through the SCF module's own
    // evaluator: the same Roothaan contraction the SCF loop runs, so the
    // response operator and the energy-weighted term read the matrix the
    // reference was converged against.
    //
    // The Hartree-Fock route reads that evaluator's Fock as it stands. A
    // restricted Kohn-Sham reference was converged against
    //     F_KS = (H + J) + V_xc - c_HF ((H + J) - F_RHF),
    // so that is what the operator must read: the evaluator's Coulomb-only
    // call is H + J, the route's potential is V_xc at the reference density,
    // and the parenthesised difference is K/2 - the exchange the functional
    // scales. A functional with c_HF = 0 carries no exchange at all, and the
    // full Fock is then never evaluated.
    std::vector<double> fock;

    if (kohnSham.has_value())
    {
        auto coulombOnly = scf::EvaluateRhfDensityEnergy(
            molecule, core, *eriTensor, reference.density, /*includeExchange=*/false);

        if (!coulombOnly.has_value())
        {
            return std::unexpected(coulombOnly.error());
        }

        Eigen::MatrixXd referenceFock = coulombOnly->fock + kohnSham->potential;

        if (kohnSham->exchangeFraction != 0.0)
        {
            auto evaluated =
                scf::EvaluateRhfDensityEnergy(molecule, core, *eriTensor, reference.density);

            if (!evaluated.has_value())
            {
                return std::unexpected(evaluated.error());
            }

            referenceFock -= kohnSham->exchangeFraction * (coulombOnly->fock - evaluated->fock);
        }

        fock = RowMajor(referenceFock);
    } else
    {
        auto evaluated =
            scf::EvaluateRhfDensityEnergy(molecule, core, *eriTensor, reference.density);

        if (!evaluated.has_value())
        {
            return std::unexpected(evaluated.error());
        }

        fock = RowMajor(evaluated->fock);
    }

    const std::vector<double>& aoTensor = eriTensor->HostView();
    const std::vector<double> moTensor = TransformEriToMo(aoTensor, coefficients, numBasis);
    input.fock = fock;
    input.moTwoElectron = moTensor;

    // The state copies every array at construction, so the locals above only
    // have to outlive this call. The Hartree-Fock call site is the one it
    // always was; the Kohn-Sham one adds the exchange fraction and the kernel,
    // and the callback's captures (the engine and the action) are the
    // caller's to keep alive.
    if (kohnSham.has_value())
    {
        return response::ResponseState::Create(input,
                                               std::move(*screening),
                                               solverOptions,
                                               kohnSham->exchangeFraction,
                                               std::move(kohnSham->kernel));
    }

    return response::ResponseState::Create(input, std::move(*screening), solverOptions);
}

qcx::Result<TotalGradient> ComputeTotalGradient(const qcx::molecule::Molecule& molecule,
                                                const qcx::basisset::BasisSet& basisSet,
                                                const qcx::scf::ScfGradientReference& reference,
                                                const TotalGradientOptions& options) {
    if (!(options.stationarityTolerance > 0.0) || !(options.energyTolerance > 0.0))
    {
        return std::unexpected(
            Invalid("total gradient: both gate tolerances must be positive; the request states " +
                    std::to_string(options.stationarityTolerance) + " (stationarity) and " +
                    std::to_string(options.energyTolerance) + " (energy)"));
    }

    if (!internal::IsClosedShellMolecule(molecule))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kGradientOpenShell,
                        "total gradient: the molecule is not a closed shell; the total gradient is "
                        "closed-shell only (an open-shell response is not implemented)"));
    }

    auto validated = internal::ValidateClosedShellReference(molecule, reference, "total gradient");

    if (!validated.has_value())
    {
        return std::unexpected(validated.error());
    }

    // The one-body terms: the list must be the one the SCF assembled, checked
    // before any build so an omitted term is refused by name, not by a
    // stationarity or energy residual.
    auto termsChecked = CheckOneBodyTerms(options.oneBodyTerms, reference.oneBodyTermDigest);

    if (!termsChecked.has_value())
    {
        return std::unexpected(termsChecked.error());
    }

    std::optional<OneBodyGradientPart> oneBody;

    if (options.oneBodyTerms != nullptr && !options.oneBodyTerms->Empty())
    {
        auto evaluated = EvaluateOneBodyTerms(molecule,
                                              basisSet,
                                              *options.oneBodyTerms,
                                              0.5 * reference.density,
                                              0.5 * reference.density);

        if (!evaluated.has_value())
        {
            return std::unexpected(evaluated.error());
        }

        oneBody = std::move(*evaluated);
    }

    const bool fitted = options.route != TwoElectronGradientRoute::kExact;

    if (fitted && (!options.ri.has_value() || options.ri->auxBasis == nullptr))
    {
        return std::unexpected(
            Invalid("total gradient: a fitted two-electron route needs the auxiliary basis the "
                    "SCF fitted with; none was given, and a gradient of another fit would "
                    "differentiate an energy the reference did not converge"));
    }

    // The dispersion correction first: it is cheap, and a D4 request the
    // module cannot take (an uncovered element, a kernel-level refusal)
    // refuses here by name before any heavy build runs. A D4 request otherwise
    // takes the charge-relaxed gradient tier.
    std::optional<dispersion::DispersionGradient> dispersion;

    if (options.dispersion.has_value())
    {
        auto evaluated = dispersion::EvaluateDispersionGradient(molecule, *options.dispersion);

        if (!evaluated.has_value())
        {
            return std::unexpected(evaluated.error());
        }

        dispersion = *evaluated;
    }

    // The Kohn-Sham half comes before the Fock, because the reference Fock
    // of a Kohn-Sham reference carries its potential.
    std::optional<KohnShamContext> kohnSham;
    GradientExchange exchange;

    if (options.xc.has_value())
    {
        auto context = BuildKohnShamContext(molecule, basisSet, reference, *options.xc);

        if (!context.has_value())
        {
            return std::unexpected(context.error());
        }

        kohnSham = std::move(*context);
        exchange = kohnSham->exchange;
    }

    const std::size_t numBasis = reference.numBasisFunctions;
    const std::size_t atoms = molecule.AtomCount();
    const std::size_t displacements = 3 * atoms;
    const std::size_t numOccupied = reference.numOccupied;
    const std::size_t numVirtual = reference.numVirtual;

    // The basis set's own statement of its size: a reference shaped by
    // another basis is refused before any matrix of the wrong order is
    // contracted with this basis' integrals.
    auto shellPairs = integrals::BuildShellPairs(molecule, basisSet);

    if (!shellPairs.has_value())
    {
        return std::unexpected(shellPairs.error());
    }

    if (shellPairs->functionCount != numBasis)
    {
        return std::unexpected(Invalid("total gradient: the reference states " +
                                       std::to_string(numBasis) +
                                       " basis functions but the basis set spans " +
                                       std::to_string(shellPairs->functionCount) +
                                       "; the reference belongs to another basis"));
    }

    const Eigen::MatrixXd* potential = kohnSham.has_value() ? &kohnSham->potential : nullptr;
    auto fock = fitted
                    ? BuildFittedReferenceFock(molecule,
                                               basisSet,
                                               reference,
                                               options,
                                               potential,
                                               exchange,
                                               oneBody.has_value() ? &oneBody->termMatrix : nullptr)
                    : BuildReferenceFock(molecule,
                                         basisSet,
                                         reference,
                                         options.eri,
                                         potential,
                                         exchange,
                                         oneBody.has_value() ? &oneBody->termMatrix : nullptr);

    if (!fock.has_value())
    {
        return std::unexpected(fock.error());
    }

    // The stationarity gate: a reference whose occupied-virtual Fock block is
    // not zero is not the stationary point this gradient belongs to. It is
    // the precondition of the orbital term below in a sharper sense than it
    // was for a solved response: -Tr(W dS/dR) IS the orbital term only where
    // the energy is stationary in every occupied-virtual rotation, and the
    // error of the substitution is first order in the residual this gate
    // reads.
    const response::ResponseLayout layout{numOccupied, numVirtual};
    const Eigen::MatrixXd moFock =
        reference.coefficients.transpose() * (*fock) * reference.coefficients;
    std::vector<double> orbitalGradient(layout.Dimension(), 0.0);
    auto extracted = response::OrbitalGradient(RowMajor(moFock), layout, orbitalGradient);

    if (!extracted.has_value())
    {
        return std::unexpected(extracted.error());
    }

    const double stationarityResidual = LargestMagnitude(orbitalGradient);

    if (stationarityResidual > options.stationarityTolerance)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kGradientNotStationary,
            "total gradient: the reference is not stationary - max|2 F_ai| = " +
                std::to_string(stationarityResidual) + " exceeds the tolerance " +
                std::to_string(options.stationarityTolerance) +
                " - so the gradient would differentiate an energy this density is not the minimum "
                "of; converge the reference tighter, or pass the tolerance the run needs"));
    }

    // The energy-weighted density. At a stationary closed-shell reference the
    // orbitals' coordinate response enters the gradient only through the
    // orthonormality constraint, as -Tr(W dS/dR) with W = 1/2 D F D
    // [Pople1979]: 2 sum_i eps_i C_ui C_vi for canonical orbitals, and the
    // same matrix for any rotation of the occupied space, because D F D sees
    // the occupied block of F only. No response is solved and no orbital
    // Hessian is applied.
    const Eigen::MatrixXd energyWeighted = 0.5 * (reference.density * (*fock) * reference.density);

    auto densityTensor = MatrixTensor(reference.density);

    if (!densityTensor.has_value())
    {
        return std::unexpected(densityTensor.error());
    }

    auto energyWeightedTensor = MatrixTensor(energyWeighted);

    if (!energyWeightedTensor.has_value())
    {
        return std::unexpected(energyWeightedTensor.error());
    }

    // One walk: the kinetic and attraction blocks at D, the overlap blocks at
    // W. Its overlap gradient is d Tr(W S)/dR at fixed W, the orbital term's
    // negative.
    auto oneElectron = integrals::ComputeOneElectronGradient(
        molecule, basisSet, *densityTensor, *energyWeightedTensor);

    if (!oneElectron.has_value())
    {
        return std::unexpected(oneElectron.error());
    }

    // The two-electron skeletons. The MO coefficients reach the walk's screen
    // only - the largest coefficient per basis function bounds the exchange
    // derivative's weights - and they are the full set the Fock-block walk
    // was given, so the retained quartets and the skeletons are that walk's.
    integrals::TwoElectronFockDerivativeOptions twoElectronOptions;
    twoElectronOptions.accuracy = options.eri.accuracy;
    twoElectronOptions.useDensityScreening = options.useDensityScreening;
    twoElectronOptions.exchangeKernel = exchange.kernel;
    auto twoElectron =
        fitted ? FittedSkeleton(molecule, basisSet, reference, options, *densityTensor, exchange)
               : integrals::ComputeTwoElectronSkeletonGradient(molecule,
                                                               basisSet,
                                                               *densityTensor,
                                                               RowMajor(reference.coefficients),
                                                               numBasis,
                                                               twoElectronOptions);

    if (!twoElectron.has_value())
    {
        return std::unexpected(twoElectron.error());
    }

    // The exchange-correlation skeleton, at the same reference density the
    // walks above read, on the engine's grid and under its thresholds, so it
    // differentiates - and screens - the energy the reference converged.
    std::optional<qcx::grid::XcGradientEvaluation> xcGradient;

    if (kohnSham.has_value())
    {
        const Eigen::MatrixXd halfDensity = 0.5 * reference.density;
        auto walk = qcx::grid::EvaluateXcGradient(*kohnSham->engine,
                                                  halfDensity,
                                                  halfDensity,
                                                  *kohnSham->provider,
                                                  kohnSham->thresholds,
                                                  options.xc->batch);

        if (!walk.has_value())
        {
            return std::unexpected(walk.error());
        }

        xcGradient = std::move(*walk);
    }

    // The energy-reconstruction gate: the derivative walks' own energies must
    // reproduce the reference's electronic energy. One density, one set of
    // terms - a mismatch is a reference (or a term) that belongs elsewhere.
    double reconstructedElectronic = oneElectron->kineticContraction +
                                     oneElectron->nuclearContraction + twoElectron->coulombEnergy -
                                     0.5 * exchange.fraction * twoElectron->exchangeEnergy;

    if (xcGradient.has_value())
    {
        reconstructedElectronic += xcGradient->energy;
    }

    if (oneBody.has_value())
    {
        reconstructedElectronic += oneBody->electronic;
    }

    const double energyResidual = std::abs(reconstructedElectronic - reference.electronicEnergy);

    if (energyResidual > options.energyTolerance)
    {
        return std::unexpected(
            Invalid("total gradient: the derivative terms rebuild an electronic energy of " +
                    std::to_string(reconstructedElectronic) + " Hartree against the reference's " +
                    std::to_string(reference.electronicEnergy) + " (residual " +
                    Scientific(energyResidual) + " exceeds the tolerance " +
                    Scientific(options.energyTolerance) +
                    "); the reference and the molecule or basis do not describe one state"));
    }

    TotalGradient result;
    result.terms.oneElectron = oneElectron->kineticGradient + oneElectron->nuclearGradient;
    result.terms.nuclearRepulsion = NuclearRepulsionGradient(molecule);
    result.terms.coulomb = twoElectron->coulombSkeleton;
    result.terms.exchange = -0.5 * exchange.fraction * twoElectron->exchangeSkeleton;

    // The exchange-correlation skeleton is present exactly when a functional
    // was integrated: an absent term stays absent rather than being a zero a
    // consumer could read as a computed one.
    if (xcGradient.has_value())
    {
        result.terms.xc = std::move(xcGradient->gradient);
    }

    result.terms.energyWeighted = -oneElectron->overlapGradient;

    // The total is the terms summed in the documented order - never an
    // independently assembled number, so the decomposition and the total
    // cannot disagree.
    Eigen::VectorXd total = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(displacements));
    total += result.terms.oneElectron;
    total += result.terms.nuclearRepulsion;
    total += result.terms.coulomb;
    total += result.terms.exchange;

    if (xcGradient.has_value())
    {
        total += result.terms.xc;
    }

    total += result.terms.energyWeighted;

    if (dispersion.has_value())
    {
        result.terms.dispersion = dispersion->gradient;
        total += result.terms.dispersion;
    }

    if (oneBody.has_value())
    {
        result.terms.oneBody = oneBody->nuclear;
        total += result.terms.oneBody;
        result.externalGradient = oneBody->external;
        result.energies.oneBodyElectronic = oneBody->electronic;
        result.energies.oneBodyConstant = oneBody->constant;
    }

    result.energies.electronic = reference.electronicEnergy;
    result.energies.reconstructedElectronic = reconstructedElectronic;
    result.energies.nuclearRepulsion = qcx::molecule::NuclearRepulsionEnergy(molecule);
    result.energies.dispersion = dispersion.has_value() ? dispersion->energy : 0.0;
    result.energies.total = result.energies.electronic + result.energies.nuclearRepulsion +
                            result.energies.dispersion + result.energies.oneBodyConstant;
    result.counts.oneElectron = oneElectron->counts;
    result.counts.twoElectron = twoElectron->counts;
    result.atomCount = atoms;
    result.numBasisFunctions = numBasis;
    result.numOccupied = numOccupied;
    result.numVirtual = numVirtual;
    result.stationarityResidual = stationarityResidual;
    result.energyResidual = energyResidual;
    result.gradient = std::move(total);
    return result;
}

qcx::Result<response::ResponseReference> BuildResponseReference(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const TotalGradientOptions& options,
    std::optional<ResponseReferenceKohnSham> kohnSham) {
    if (!(options.stationarityTolerance > 0.0))
    {
        return std::unexpected(
            Invalid("paired response reference: the stationarity tolerance must be positive; "
                    "the request states " +
                    std::to_string(options.stationarityTolerance)));
    }

    if (options.route != TwoElectronGradientRoute::kExact)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kResponseReferenceRouteUnserved,
            "paired response reference: the exact two-electron route is the one the response "
            "operator builds; a fitted route is not served"));
    }

    if (!internal::IsClosedShellMolecule(molecule))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kResponseReferenceOpenShell,
                        "paired response reference: the molecule is not a closed shell; the paired "
                        "response reference is closed-shell only (an open-shell response is not "
                        "implemented)"));
    }

    auto validated =
        internal::ValidateClosedShellReference(molecule, reference, "paired response reference");

    if (!validated.has_value())
    {
        return std::unexpected(validated.error());
    }

    auto termsChecked = CheckOneBodyTerms(options.oneBodyTerms, reference.oneBodyTermDigest);

    if (!termsChecked.has_value())
    {
        return std::unexpected(termsChecked.error());
    }

    const std::size_t numBasis = reference.numBasisFunctions;
    const Eigen::Index basis = static_cast<Eigen::Index>(numBasis);
    const Eigen::Index occupied = static_cast<Eigen::Index>(reference.numOccupied);
    const Eigen::Index virtuals = static_cast<Eigen::Index>(reference.numVirtual);

    std::optional<OneBodyGradientPart> oneBody;

    if (options.oneBodyTerms != nullptr && !options.oneBodyTerms->Empty())
    {
        auto evaluated = EvaluateOneBodyTerms(molecule,
                                              basisSet,
                                              *options.oneBodyTerms,
                                              0.5 * reference.density,
                                              0.5 * reference.density);

        if (!evaluated.has_value())
        {
            return std::unexpected(evaluated.error());
        }

        oneBody = std::move(*evaluated);
    }

    double exchangeFraction = 1.0;
    const Eigen::MatrixXd* potential = nullptr;

    if (kohnSham.has_value())
    {
        if (kohnSham->potential.rows() != basis || kohnSham->potential.cols() != basis)
        {
            return std::unexpected(
                Invalid("paired response reference: the Kohn-Sham potential must be numBasis x "
                        "numBasis = " +
                        std::to_string(numBasis) + " x " + std::to_string(numBasis) +
                        "; the route carries " + std::to_string(kohnSham->potential.rows()) +
                        " x " + std::to_string(kohnSham->potential.cols())));
        }

        if (!(kohnSham->exchangeFraction >= 0.0 && kohnSham->exchangeFraction <= 1.0))
        {
            return std::unexpected(Invalid(
                "paired response reference: the exact-exchange fraction must be in [0, 1]"));
        }

        exchangeFraction = kohnSham->exchangeFraction;
        potential = &kohnSham->potential;
    }

    GradientExchange exchange;
    exchange.fraction = exchangeFraction;
    exchange.split = response::ExactExchangeSplit{exchangeFraction, 0.0, 0.0};
    auto fock = BuildReferenceFock(molecule,
                                   basisSet,
                                   reference,
                                   options.eri,
                                   potential,
                                   exchange,
                                   oneBody.has_value() ? &oneBody->termMatrix : nullptr);

    if (!fock.has_value())
    {
        return std::unexpected(fock.error());
    }

    const response::ResponseLayout layout{reference.numOccupied, reference.numVirtual};
    const Eigen::MatrixXd moFock =
        reference.coefficients.transpose() * (*fock) * reference.coefficients;
    std::vector<double> orbitalGradient(layout.Dimension(), 0.0);
    auto extracted = response::OrbitalGradient(RowMajor(moFock), layout, orbitalGradient);

    if (!extracted.has_value())
    {
        return std::unexpected(extracted.error());
    }

    const double stationarityResidual = LargestMagnitude(orbitalGradient);

    if (stationarityResidual > options.stationarityTolerance)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kResponseReferenceNotStationary,
            "paired response reference: the reference is not stationary - max|2 F_ai| = " +
                std::to_string(stationarityResidual) + " exceeds the tolerance " +
                std::to_string(options.stationarityTolerance) +
                " - the SCF setting records an achieved energy delta of " +
                std::to_string(reference.achievedEnergyDelta) + " and an RMS density change of " +
                std::to_string(reference.achievedRmsDensityChange) +
                "; converge the reference tighter, or pass the tolerance the run needs"));
    }

    const std::vector<double> coordinates = CoordinatesRowMajor(molecule);
    const std::vector<double> density = RowMajor(reference.density);
    auto identity = response::MakeResponseReferenceIdentity(coordinates, density);

    if (!identity.has_value())
    {
        return std::unexpected(identity.error());
    }

    response::SpinBlocks blocks;
    blocks.occupied = reference.coefficients.leftCols(occupied);
    blocks.virtuals = reference.coefficients.rightCols(virtuals);
    blocks.fockOcc = blocks.occupied.transpose() * (*fock) * blocks.occupied;
    blocks.fockVir = blocks.virtuals.transpose() * (*fock) * blocks.virtuals;

    response::ResponseReference built;
    built.alpha = std::move(blocks);
    built.densityAlpha = 0.5 * reference.density;
    built.densityBeta = 0.5 * reference.density;
    built.exchange = exchange.split;
    built.stationarityResidual = stationarityResidual;
    built.identity = *identity;
    return built;
}

namespace {

// The reference's two spin Focks at its spin densities, by the direct
// screened builder:
//     F_s = H + J[D_t] - c_HF K[D_s] + V_xc,s.
// The Coulomb-only build at rho = D_t / 2 supplies H + J[D_t]; the
// exchange-only build at rho = D_s supplies H - K[D_s], so
// F_s = (H + J[D_t]) + c_HF ((H - K[D_s]) - H) + V_xc,s. A functional with
// c_HF = 0 never forms an exchange build.
qcx::Result<std::array<Eigen::MatrixXd, 2>> BuildSpinReferenceFock(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const integrals::EriDenseOptions& eriOptions,
    const SpinKohnShamContext* kohnSham,
    const GradientExchange& exchange,
    const Eigen::MatrixXd* oneBody) {
    const std::size_t numBasis = reference.numBasisFunctions;
    auto core = BuildCoreTensor(molecule, basisSet, numBasis, oneBody);

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    Eigen::MatrixXd coreMatrix(static_cast<Eigen::Index>(numBasis),
                               static_cast<Eigen::Index>(numBasis));

    for (std::size_t row = 0; row < numBasis; ++row)
    {
        for (std::size_t column = 0; column < numBasis; ++column)
        {
            coreMatrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                (*core)(row, column);
        }
    }

    auto halfTotal = MatrixTensor(0.5 * reference.TotalDensity());

    if (!halfTotal.has_value())
    {
        return std::unexpected(halfTotal.error());
    }

    const integrals::FockBuildOptions buildOptions = DirectBuildOptions(eriOptions);
    auto coulombOptions = buildOptions;
    coulombOptions.buildCoulombOnly = true;
    auto coulomb =
        integrals::DirectJkFockBuilder::Create(molecule, basisSet, *core, coulombOptions);

    if (!coulomb.has_value())
    {
        return std::unexpected(coulomb.error());
    }

    auto coulombOnly = BuildDirectFock(*coulomb, *halfTotal, numBasis);

    if (!coulombOnly.has_value())
    {
        return std::unexpected(coulombOnly.error());
    }

    std::array<Eigen::MatrixXd, 2> focks = {*coulombOnly, *coulombOnly};

    if (exchange.kernel.has_value())
    {
        auto exchangeBuilder =
            integrals::DirectJkFockBuilder::Create(molecule, basisSet, *core, buildOptions);

        if (!exchangeBuilder.has_value())
        {
            return std::unexpected(exchangeBuilder.error());
        }

        const Eigen::MatrixXd* spinDensities[2] = {&reference.densityAlpha, &reference.densityBeta};
        std::vector<qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>> tensors;
        tensors.reserve(2);

        for (std::size_t spin = 0; spin < 2; ++spin)
        {
            auto density = MatrixTensor(*spinDensities[spin]);

            if (!density.has_value())
            {
                return std::unexpected(density.error());
            }

            tensors.push_back(std::move(*density));
        }

        const std::array<integrals::JkRequest, 2> requests = {
            integrals::JkRequest{&tensors[0], integrals::DensitySymmetry::kSymmetric, false, true},
            integrals::JkRequest{&tensors[1], integrals::DensitySymmetry::kSymmetric, false, true}};
        auto built = exchangeBuilder->BuildJkMany(requests, &*exchange.kernel);

        if (!built.has_value())
        {
            return std::unexpected(built.error());
        }

        for (std::size_t spin = 0; spin < 2; ++spin)
        {
            if (!built->matrices[spin].exchange.has_value())
            {
                return std::unexpected(
                    qcx::Error{qcx::ErrorCode::kInternalError,
                               "total gradient: the exchange kernel build returned no exchange "
                               "matrix"});
            }

            focks[spin] -= MatrixOfTensor(*built->matrices[spin].exchange);
        }
    } else if (exchange.fraction != 0.0)
    {
        auto exchangeOptions = buildOptions;
        exchangeOptions.buildExchangeOnly = true;
        auto exchangeBuilder =
            integrals::DirectJkFockBuilder::Create(molecule, basisSet, *core, exchangeOptions);

        if (!exchangeBuilder.has_value())
        {
            return std::unexpected(exchangeBuilder.error());
        }

        const Eigen::MatrixXd* spinDensities[2] = {&reference.densityAlpha, &reference.densityBeta};

        for (std::size_t spin = 0; spin < 2; ++spin)
        {
            auto density = MatrixTensor(*spinDensities[spin]);

            if (!density.has_value())
            {
                return std::unexpected(density.error());
            }

            auto exchangeOnly = BuildDirectFock(*exchangeBuilder, *density, numBasis);

            if (!exchangeOnly.has_value())
            {
                return std::unexpected(exchangeOnly.error());
            }

            focks[spin] += exchange.fraction * (*exchangeOnly - coreMatrix);
        }
    }

    if (kohnSham != nullptr)
    {
        focks[0] += kohnSham->potentialAlpha;
        focks[1] += kohnSham->potentialBeta;
    }

    return focks;
}

// The checks a spin-resolved reference must pass before it is read: square
// n x n arrays, occupied counts inside the basis with numBeta <= numAlpha,
// and an electron count and spin the molecule agrees with.
qcx::Result<void> ValidateSpinReference(const qcx::molecule::Molecule& molecule,
                                        const qcx::scf::SpinGradientReference& reference) {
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
                "total gradient: the spin reference's coefficients and densities must be "
                "numBasis x numBasis = " +
                std::to_string(numBasis) + " x " + std::to_string(numBasis) + "; one carries " +
                std::to_string(matrix->rows()) + " x " + std::to_string(matrix->cols())));
        }
    }

    if (reference.numAlpha == 0 || reference.numAlpha > numBasis ||
        reference.numBeta > reference.numAlpha)
    {
        return std::unexpected(Invalid(
            "total gradient: the spin reference needs 0 <= numBeta <= numAlpha <= numBasis with "
            "at least one alpha electron; it states " +
            std::to_string(reference.numAlpha) + " alpha and " + std::to_string(reference.numBeta) +
            " beta of " + std::to_string(numBasis)));
    }

    const std::size_t electrons = static_cast<std::size_t>(molecule.ElectronCount());
    const std::size_t unpaired = static_cast<std::size_t>(molecule.Multiplicity() - 1);

    if (electrons != reference.numAlpha + reference.numBeta ||
        unpaired != reference.numAlpha - reference.numBeta)
    {
        return std::unexpected(Invalid(
            "total gradient: the molecule's " + std::to_string(electrons) +
            " electrons at multiplicity " + std::to_string(molecule.Multiplicity()) +
            " do not match the reference's " + std::to_string(reference.numAlpha) + " alpha and " +
            std::to_string(reference.numBeta) + " beta; the reference belongs to another system"));
    }

    if (reference.kind == qcx::scf::SpinReferenceKind::kRestrictedClosedShell &&
        reference.numAlpha != reference.numBeta)
    {
        return std::unexpected(
            Invalid("total gradient: a closed-shell reference needs numAlpha = numBeta"));
    }

    return {};
}

} // namespace

qcx::Result<TotalGradient> ComputeTotalGradient(const qcx::molecule::Molecule& molecule,
                                                const qcx::basisset::BasisSet& basisSet,
                                                const qcx::scf::SpinGradientReference& reference,
                                                const TotalGradientOptions& options) {
    if (!(options.stationarityTolerance > 0.0) || !(options.energyTolerance > 0.0))
    {
        return std::unexpected(
            Invalid("total gradient: both gate tolerances must be positive; the request states " +
                    std::to_string(options.stationarityTolerance) + " (stationarity) and " +
                    std::to_string(options.energyTolerance) + " (energy)"));
    }

    // The fitted routes are the closed-shell entry's: the spin entry
    // differentiates the four-index energy only, and a fitted SCF's spin
    // gradient is refused by name rather than evaluated on another energy.
    if (options.route != TwoElectronGradientRoute::kExact)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kGradientSpinFittedRoute,
            "total gradient [properties.spin-gradient-fitted-route]: the open-shell gradient "
            "differentiates the four-index two-electron energy only; an ri_j_link or ri_jk "
            "open-shell reference is not served yet (owning phase 3)"));
    }

    auto validated = ValidateSpinReference(molecule, reference);

    if (!validated.has_value())
    {
        return std::unexpected(validated.error());
    }

    // The one-body terms: the list must be the one the SCF assembled, checked
    // before any build so an omitted term is refused by name, not by a
    // stationarity or energy residual.
    auto termsChecked = CheckOneBodyTerms(options.oneBodyTerms, reference.oneBodyTermDigest);

    if (!termsChecked.has_value())
    {
        return std::unexpected(termsChecked.error());
    }

    std::optional<OneBodyGradientPart> oneBody;

    if (options.oneBodyTerms != nullptr && !options.oneBodyTerms->Empty())
    {
        auto evaluated = EvaluateOneBodyTerms(molecule,
                                              basisSet,
                                              *options.oneBodyTerms,
                                              reference.densityAlpha,
                                              reference.densityBeta);

        if (!evaluated.has_value())
        {
            return std::unexpected(evaluated.error());
        }

        oneBody = std::move(*evaluated);
    }

    // The dispersion correction first, as on the closed-shell entry: a D4
    // request the module cannot take refuses before any heavy build runs.
    std::optional<dispersion::DispersionGradient> dispersion;

    if (options.dispersion.has_value())
    {
        auto evaluated = dispersion::EvaluateDispersionGradient(molecule, *options.dispersion);

        if (!evaluated.has_value())
        {
            return std::unexpected(evaluated.error());
        }

        dispersion = *evaluated;
    }

    const std::size_t numBasis = reference.numBasisFunctions;
    std::optional<SpinKohnShamContext> kohnSham;
    GradientExchange exchange;

    if (options.xc.has_value())
    {
        auto context = BuildSpinKohnShamContext(molecule,
                                                basisSet,
                                                numBasis,
                                                reference.densityAlpha,
                                                reference.densityBeta,
                                                *options.xc);

        if (!context.has_value())
        {
            return std::unexpected(context.error());
        }

        kohnSham = std::move(*context);
        exchange = kohnSham->exchange;
    }

    const std::size_t atoms = molecule.AtomCount();
    const std::size_t displacements = 3 * atoms;
    auto shellPairs = integrals::BuildShellPairs(molecule, basisSet);

    if (!shellPairs.has_value())
    {
        return std::unexpected(shellPairs.error());
    }

    if (shellPairs->functionCount != numBasis)
    {
        return std::unexpected(Invalid("total gradient: the reference states " +
                                       std::to_string(numBasis) +
                                       " basis functions but the basis set spans " +
                                       std::to_string(shellPairs->functionCount) +
                                       "; the reference belongs to another basis"));
    }

    auto focks = BuildSpinReferenceFock(molecule,
                                        basisSet,
                                        reference,
                                        options.eri,
                                        kohnSham.has_value() ? &*kohnSham : nullptr,
                                        exchange,
                                        oneBody.has_value() ? &oneBody->termMatrix : nullptr);

    if (!focks.has_value())
    {
        return std::unexpected(focks.error());
    }

    // The stationarity gate over the rotations the reference's constraint
    // allows (SpinStationarityResidual): the energy-weighted term below is
    // the orbital response only at a point stationary in all of them.
    const double stationarityResidual =
        qcx::scf::SpinStationarityResidual(reference, (*focks)[0], (*focks)[1]);

    if (stationarityResidual > options.stationarityTolerance)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kGradientNotStationary,
            std::string("total gradient: the ") + qcx::scf::SpinReferenceKindName(reference.kind) +
                " reference is not stationary - its largest allowed-rotation gradient " +
                Scientific(stationarityResidual) + " exceeds the tolerance " +
                Scientific(options.stationarityTolerance) +
                " - so the gradient would differentiate an energy this state is not the minimum "
                "of; converge the reference tighter, or pass the tolerance the run needs"));
    }

    // W = sum_s D_s F_s D_s, the one Lagrangian of every kind
    // [Pople1979; Helgaker2000].
    const Eigen::MatrixXd energyWeighted =
        qcx::scf::AssembleLagrangian(reference, (*focks)[0], (*focks)[1]);
    const Eigen::MatrixXd totalDensity = reference.TotalDensity();
    auto totalTensor = MatrixTensor(totalDensity);
    auto energyWeightedTensor = MatrixTensor(energyWeighted);

    if (!totalTensor.has_value() || !energyWeightedTensor.has_value())
    {
        return std::unexpected(!totalTensor.has_value() ? totalTensor.error()
                                                        : energyWeightedTensor.error());
    }

    auto oneElectron = integrals::ComputeOneElectronGradient(
        molecule, basisSet, *totalTensor, *energyWeightedTensor);

    if (!oneElectron.has_value())
    {
        return std::unexpected(oneElectron.error());
    }

    // The two-electron term through the density-pair seam: the spin
    // reference's three diagonal pairs, both channels' orbitals for the
    // screen. The walk is ComputeTwoElectronSpinSkeletonGradient's to the bit.
    Eigen::MatrixXd screenOrbitals(static_cast<Eigen::Index>(numBasis),
                                   static_cast<Eigen::Index>(2 * numBasis));
    screenOrbitals << reference.coefficientsAlpha, reference.coefficientsBeta;
    const std::vector<double> screenCoefficients = RowMajor(screenOrbitals);
    auto twoElectron =
        ComputeTwoElectronGradientSkeleton(molecule,
                                           basisSet,
                                           qcx::scf::SpinGradientDensities(reference),
                                           screenCoefficients,
                                           2 * numBasis,
                                           options);

    if (!twoElectron.has_value())
    {
        return std::unexpected(twoElectron.error());
    }

    std::optional<qcx::grid::XcGradientEvaluation> xcGradient;

    if (kohnSham.has_value())
    {
        auto walk = qcx::grid::EvaluateXcGradient(*kohnSham->engine,
                                                  reference.densityAlpha,
                                                  reference.densityBeta,
                                                  *kohnSham->provider,
                                                  kohnSham->thresholds,
                                                  options.xc->batch);

        if (!walk.has_value())
        {
            return std::unexpected(walk.error());
        }

        xcGradient = std::move(*walk);
    }

    // The energy-reconstruction gate. The spin walk's exchange energy is
    // sum_s 1/2 Tr(D_s K[D_s]), so the exchange enters with -c_HF.
    double reconstructedElectronic = oneElectron->kineticContraction +
                                     oneElectron->nuclearContraction + twoElectron->coulombEnergy -
                                     exchange.fraction * twoElectron->exchangeEnergy;

    if (xcGradient.has_value())
    {
        reconstructedElectronic += xcGradient->energy;
    }

    if (oneBody.has_value())
    {
        reconstructedElectronic += oneBody->electronic;
    }

    const double energyResidual = std::abs(reconstructedElectronic - reference.electronicEnergy);

    if (energyResidual > options.energyTolerance)
    {
        return std::unexpected(
            Invalid("total gradient: the derivative terms rebuild an electronic energy of " +
                    std::to_string(reconstructedElectronic) + " Hartree against the reference's " +
                    std::to_string(reference.electronicEnergy) + " (residual " +
                    Scientific(energyResidual) + " exceeds the tolerance " +
                    Scientific(options.energyTolerance) +
                    "); the reference and the molecule or basis do not describe one state"));
    }

    TotalGradient result;
    result.terms.oneElectron = oneElectron->kineticGradient + oneElectron->nuclearGradient;
    result.terms.nuclearRepulsion = NuclearRepulsionGradient(molecule);
    result.terms.coulomb = twoElectron->coulombSkeleton;
    result.terms.exchange = -exchange.fraction * twoElectron->exchangeSkeleton;

    if (xcGradient.has_value())
    {
        result.terms.xc = std::move(xcGradient->gradient);
    }

    result.terms.energyWeighted = -oneElectron->overlapGradient;

    Eigen::VectorXd total = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(displacements));
    total += result.terms.oneElectron;
    total += result.terms.nuclearRepulsion;
    total += result.terms.coulomb;
    total += result.terms.exchange;

    if (xcGradient.has_value())
    {
        total += result.terms.xc;
    }

    total += result.terms.energyWeighted;

    if (dispersion.has_value())
    {
        result.terms.dispersion = dispersion->gradient;
        total += result.terms.dispersion;
    }

    if (oneBody.has_value())
    {
        result.terms.oneBody = oneBody->nuclear;
        total += result.terms.oneBody;
        result.externalGradient = oneBody->external;
        result.energies.oneBodyElectronic = oneBody->electronic;
        result.energies.oneBodyConstant = oneBody->constant;
    }

    result.energies.electronic = reference.electronicEnergy;
    result.energies.reconstructedElectronic = reconstructedElectronic;
    result.energies.nuclearRepulsion = qcx::molecule::NuclearRepulsionEnergy(molecule);
    result.energies.dispersion = dispersion.has_value() ? dispersion->energy : 0.0;
    result.energies.total = result.energies.electronic + result.energies.nuclearRepulsion +
                            result.energies.dispersion + result.energies.oneBodyConstant;
    result.counts.oneElectron = oneElectron->counts;
    result.counts.twoElectron = twoElectron->counts;
    result.atomCount = atoms;
    result.numBasisFunctions = numBasis;
    result.numOccupied = reference.numAlpha;
    result.numOccupiedBeta = reference.numBeta;
    result.numVirtual = numBasis - reference.numAlpha;
    result.referenceKind = reference.kind;
    result.spinSquared = reference.spinSquared;
    result.stationarityResidual = stationarityResidual;
    result.energyResidual = energyResidual;
    result.gradient = std::move(total);
    return result;
}

qcx::Result<qcx::integrals::TwoElectronSkeletonGradient> ComputeTwoElectronGradientSkeleton(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::GradientDensities& densities,
    std::span<const double> screenCoefficients,
    std::size_t screenColumns,
    const TotalGradientOptions& options) {
    // The RI slot first: a correlated gradient that filled it must not get a
    // number with its non-separable term silently missing.
    if (densities.ri.has_value())
    {
        return std::unexpected(qcx::Refuse(
            refusal::kGradientRiTwoParticle,
            "properties.gradient-ri-two-particle: the non-separable RI two-particle gradient "
            "term (three-index and metric derivatives) is not served before Phase 3; only "
            "density pairs are contracted"));
    }

    if (densities.pairs.empty())
    {
        return std::unexpected(Invalid("the gradient density list has no pair"));
    }

    std::vector<integrals::TwoElectronDensityPair> pairs;
    pairs.reserve(densities.pairs.size());

    for (const qcx::scf::GradientDensityPair& pair : densities.pairs)
    {
        pairs.push_back(
            integrals::TwoElectronDensityPair{&pair.left,
                                              pair.right.size() == 0 ? nullptr : &pair.right,
                                              pair.coulombWeight,
                                              pair.exchangeWeight});
    }

    integrals::TwoElectronFockDerivativeOptions twoElectronOptions;
    twoElectronOptions.accuracy = options.eri.accuracy;
    twoElectronOptions.useDensityScreening = options.useDensityScreening;
    auto exchange = ResolveGradientExchange(options);

    if (!exchange.has_value())
    {
        return std::unexpected(exchange.error());
    }

    twoElectronOptions.exchangeKernel = std::move(exchange->kernel);
    return integrals::ComputeTwoElectronPairSkeletonGradient(
        molecule, basisSet, pairs, screenCoefficients, screenColumns, twoElectronOptions);
}

} // namespace qcx::properties
