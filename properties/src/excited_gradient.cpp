#include "qcx/properties/excited_gradient.hpp"

#include "internal/reference_identity.hpp"
#include "internal/spin_reference.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/grid/geometry_translation.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_transition_density.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/response/block_solver.hpp"
#include "qcx/response/direct_paired_response.hpp"

#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <excgrid/grid_derivatives.hpp>
#include <excgrid/kernel.hpp>
#include <limits>
#include <memory>
#include <optional>
#include <sstream>
#include <string>
#include <utility>

namespace qcx::properties {
namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using SpinPair = std::array<Eigen::MatrixXd, 2>; ///< Alpha, beta.

qcx::Error Invalid(std::string message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument,
                      "excited-state gradient: " + std::move(message)};
}

std::string Scientific(double value) {
    std::ostringstream text;
    text << std::scientific << value;
    return text.str();
}

Eigen::Index Signed(std::size_t value) {
    return static_cast<Eigen::Index>(value);
}

Eigen::MatrixXd MatrixOf(const CpuTensor2& tensor) {
    const std::size_t rows = tensor.Shape()[0];
    const std::size_t columns = tensor.Shape()[1];
    Eigen::MatrixXd matrix(Signed(rows), Signed(columns));

    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            matrix(Signed(row), Signed(column)) = tensor(row, column);
        }
    }

    return matrix;
}

qcx::Result<CpuTensor2> TensorOf(const Eigen::MatrixXd& matrix) {
    const auto rows = static_cast<std::size_t>(matrix.rows());
    const auto columns = static_cast<std::size_t>(matrix.cols());
    auto tensor = CpuTensor2::Create({rows, columns});

    if (!tensor.has_value())
    {
        return std::unexpected(tensor.error());
    }

    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            (*tensor)(row, column) = matrix(Signed(row), Signed(column));
        }
    }

    tensor->MarkHostDirty();
    return std::move(*tensor);
}

Eigen::MatrixXd Symmetric(const Eigen::MatrixXd& matrix) {
    return 0.5 * (matrix + matrix.transpose());
}

Eigen::MatrixXd Antisymmetric(const Eigen::MatrixXd& matrix) {
    return 0.5 * (matrix - matrix.transpose());
}

/// One spin's orbitals and occupied count.
struct SpinOrbitals {
    const Eigen::MatrixXd* coefficients = nullptr;
    Eigen::Index occupied = 0;

    [[nodiscard]] Eigen::Index Virtuals() const {
        return coefficients->cols() - occupied;
    }

    [[nodiscard]] auto Occupied() const {
        return coefficients->leftCols(occupied);
    }

    [[nodiscard]] auto Virtual() const {
        return coefficients->rightCols(Virtuals());
    }
};

std::array<SpinOrbitals, 2> OrbitalsOf(const scf::SpinGradientReference& reference) {
    return {SpinOrbitals{&reference.coefficientsAlpha, Signed(reference.numAlpha)},
            SpinOrbitals{&reference.coefficientsBeta, Signed(reference.numBeta)}};
}

/// Reads an occupied-major block of a response vector.
Eigen::MatrixXd BlockOf(const std::vector<double>& vector,
                        std::size_t offset,
                        Eigen::Index occupied,
                        Eigen::Index virtuals) {
    Eigen::MatrixXd block(occupied, virtuals);

    for (Eigen::Index i = 0; i < occupied; ++i)
    {
        for (Eigen::Index a = 0; a < virtuals; ++a)
        {
            block(i, a) = vector[offset + static_cast<std::size_t>(i * virtuals + a)];
        }
    }

    return block;
}

void AppendBlock(std::vector<double>& vector, const Eigen::MatrixXd& block) {
    for (Eigen::Index i = 0; i < block.rows(); ++i)
    {
        for (Eigen::Index a = 0; a < block.cols(); ++a)
        {
            vector.push_back(block(i, a));
        }
    }
}

/// X + Y and X - Y by spin, occupied by virtual, normalised over both spins.
struct SpinAmplitudes {
    SpinPair plus;
    SpinPair minus;
};

qcx::Result<SpinAmplitudes> AmplitudesOf(const ExcitedStatesResult& spectrum,
                                         std::size_t root,
                                         const std::array<SpinOrbitals, 2>& orbitals) {
    const ExcitedStateRecord& state = spectrum.states[root];
    const bool unrestricted = spectrum.coupling == response::SpinCoupling::kUnrestricted;
    const std::size_t alphaSize =
        static_cast<std::size_t>(orbitals[0].occupied * orbitals[0].Virtuals());
    const std::size_t betaSize =
        static_cast<std::size_t>(orbitals[1].occupied * orbitals[1].Virtuals());
    const std::size_t size = unrestricted ? alphaSize + betaSize : alphaSize;

    if (state.x.size() != size || (!state.y.empty() && state.y.size() != size) ||
        spectrum.space.frozenCore != 0 || !spectrum.space.activeIndices.empty())
    {
        return std::unexpected(Invalid("the state's amplitudes do not span all occupied-virtual "
                                       "pairs of the reference"));
    }

    std::vector<double> plus = state.x;
    std::vector<double> minus = state.x;

    for (std::size_t entry = 0; entry < state.y.size(); ++entry)
    {
        plus[entry] += state.y[entry];
        minus[entry] -= state.y[entry];
    }

    SpinAmplitudes amplitudes;

    if (unrestricted)
    {
        for (std::size_t spin = 0; spin < 2; ++spin)
        {
            const std::size_t offset = spin == 0 ? 0 : alphaSize;
            amplitudes.plus[spin] =
                BlockOf(plus, offset, orbitals[spin].occupied, orbitals[spin].Virtuals());
            amplitudes.minus[spin] =
                BlockOf(minus, offset, orbitals[spin].occupied, orbitals[spin].Virtuals());
        }

        return amplitudes;
    }

    // A spin-adapted state is (alpha +- beta) / sqrt(2) of one spatial vector.
    const double betaSign = spectrum.coupling == response::SpinCoupling::kSinglet ? 1.0 : -1.0;
    const double scale = 1.0 / std::sqrt(2.0);
    amplitudes.plus[0] = scale * BlockOf(plus, 0, orbitals[0].occupied, orbitals[0].Virtuals());
    amplitudes.minus[0] = scale * BlockOf(minus, 0, orbitals[0].occupied, orbitals[0].Virtuals());
    amplitudes.plus[1] = betaSign * amplitudes.plus[0];
    amplitudes.minus[1] = betaSign * amplitudes.minus[0];
    return amplitudes;
}

/// The spin Fock response of symmetric densities, and the exchange of
/// antisymmetric ones, from one many-density build.
class ResponsePotentials {
public:
    static qcx::Result<ResponsePotentials> Create(const qcx::molecule::Molecule& molecule,
                                                  const qcx::basisset::BasisSet& basisSet,
                                                  std::size_t numBasis,
                                                  double exchangeFraction,
                                                  const integrals::EriDenseOptions& eri) {
        auto zeroCore = TensorOf(Eigen::MatrixXd::Zero(Signed(numBasis), Signed(numBasis)));

        if (!zeroCore.has_value())
        {
            return std::unexpected(zeroCore.error());
        }

        integrals::FockBuildOptions options;
        options.accuracy = eri.accuracy;
        options.useDensityScreening = eri.screen;
        options.usePerElementScreening = eri.screen;
        options.useCertifiedMixedPrecision = false;
        options.maxBatchBytes = eri.maxBatchBytes;
        auto builder =
            integrals::DirectJkFockBuilder::Create(molecule, basisSet, *zeroCore, options);

        if (!builder.has_value())
        {
            return std::unexpected(builder.error());
        }

        return ResponsePotentials(std::move(*builder), exchangeFraction);
    }

    struct Request {
        std::vector<const SpinPair*> symmetric;
        std::vector<const SpinPair*> antisymmetric;
    };

    struct Answer {
        std::vector<SpinPair> symmetric; ///< J[D_a + D_b] - c K[D_s].
        std::vector<SpinPair> antisymmetric; ///< -c K[D_s].
    };

    qcx::Result<Answer> Build(const Request& request) {
        std::vector<CpuTensor2> densities;
        std::vector<integrals::JkRequest> requests;
        densities.reserve(3 * request.symmetric.size() + 2 * request.antisymmetric.size());
        const bool exchange = _exchangeFraction != 0.0;
        const auto add = [&](const Eigen::MatrixXd& matrix,
                             integrals::DensitySymmetry symmetry,
                             bool coulomb) -> qcx::Result<void> {
            auto tensor = TensorOf(matrix);

            if (!tensor.has_value())
            {
                return std::unexpected(tensor.error());
            }

            densities.push_back(std::move(*tensor));
            requests.push_back(
                integrals::JkRequest{&densities.back(), symmetry, coulomb, !coulomb});
            return {};
        };

        for (const SpinPair* pair : request.symmetric)
        {
            auto status =
                add((*pair)[0] + (*pair)[1], integrals::DensitySymmetry::kSymmetric, true);

            for (std::size_t spin = 0; status.has_value() && exchange && spin < 2; ++spin)
            {
                status = add((*pair)[spin], integrals::DensitySymmetry::kSymmetric, false);
            }

            if (!status.has_value())
            {
                return std::unexpected(status.error());
            }
        }

        for (const SpinPair* pair : request.antisymmetric)
        {
            for (std::size_t spin = 0; exchange && spin < 2; ++spin)
            {
                auto status = add((*pair)[spin], integrals::DensitySymmetry::kAntisymmetric, false);

                if (!status.has_value())
                {
                    return std::unexpected(status.error());
                }
            }
        }

        std::vector<integrals::JkMatrices> built;

        if (!requests.empty())
        {
            auto result = _builder.BuildJkMany(requests);

            if (!result.has_value())
            {
                return std::unexpected(result.error());
            }

            built = std::move(result->matrices);
            ++_calls;
        }

        Answer answer;
        std::size_t next = 0;

        for (std::size_t index = 0; index < request.symmetric.size(); ++index)
        {
            const Eigen::MatrixXd coulomb = MatrixOf(*built[next++].coulomb);
            SpinPair potentials{coulomb, coulomb};

            for (std::size_t spin = 0; exchange && spin < 2; ++spin)
            {
                potentials[spin] -= _exchangeFraction * MatrixOf(*built[next++].exchange);
            }

            answer.symmetric.push_back(std::move(potentials));
        }

        for (const SpinPair* pair : request.antisymmetric)
        {
            SpinPair potentials{Eigen::MatrixXd::Zero((*pair)[0].rows(), (*pair)[0].cols()),
                                Eigen::MatrixXd::Zero((*pair)[1].rows(), (*pair)[1].cols())};

            for (std::size_t spin = 0; exchange && spin < 2; ++spin)
            {
                potentials[spin] = -_exchangeFraction * MatrixOf(*built[next++].exchange);
            }

            answer.antisymmetric.push_back(std::move(potentials));
        }

        return answer;
    }

    [[nodiscard]] std::size_t Calls() const noexcept {
        return _calls;
    }

private:
    ResponsePotentials(integrals::DirectJkFockBuilder&& builder, double exchangeFraction) :
        _builder(std::move(builder)), _exchangeFraction(exchangeFraction) {}

    integrals::DirectJkFockBuilder _builder;
    double _exchangeFraction = 1.0;
    std::size_t _calls = 0;
};

/// The derivative of the two-electron part of the excitation energy with
/// respect to an orbital change C -> C (1 + U), by spin: element (q, p)
/// belongs to U_qp. The potentials are those of the symmetric and the
/// antisymmetric transition density.
SpinPair AmplitudeDerivative(const std::array<SpinOrbitals, 2>& orbitals,
                             const SpinAmplitudes& amplitudes,
                             const SpinPair& plusPotential,
                             const SpinPair& minusPotential) {
    SpinPair derivative;

    for (std::size_t spin = 0; spin < 2; ++spin)
    {
        const SpinOrbitals& orbital = orbitals[spin];
        const Eigen::Index occupied = orbital.occupied;
        const Eigen::Index virtuals = orbital.Virtuals();
        // dw = V+ : dP+ + V- : dP-, with V twice the response potential of the
        // symmetric and of the antisymmetric transition density.
        const Eigen::MatrixXd plus =
            2.0 * orbital.coefficients->transpose() * plusPotential[spin] * *orbital.coefficients;
        const Eigen::MatrixXd minus =
            2.0 * orbital.coefficients->transpose() * minusPotential[spin] * *orbital.coefficients;
        Eigen::MatrixXd& out = derivative[spin];
        out.resize(plus.rows(), plus.cols());
        out.leftCols(occupied) = plus.rightCols(virtuals) * amplitudes.plus[spin].transpose() +
                                 minus.rightCols(virtuals) * amplitudes.minus[spin].transpose();
        out.rightCols(virtuals) = plus.topRows(occupied).transpose() * amplitudes.plus[spin] +
                                  minus.topRows(occupied).transpose() * amplitudes.minus[spin];
    }

    return derivative;
}

/// The part of the same derivative that comes from Tr P F[D] for a difference
/// density P given in the orbital basis, with its response potential.
SpinPair DensityDerivative(const std::array<SpinOrbitals, 2>& orbitals,
                           const SpinPair& focksMo,
                           const SpinPair& densityMo,
                           const SpinPair& responsePotential) {
    SpinPair derivative;

    for (std::size_t spin = 0; spin < 2; ++spin)
    {
        const SpinOrbitals& orbital = orbitals[spin];
        derivative[spin] = 2.0 * focksMo[spin] * densityMo[spin];
        derivative[spin].leftCols(orbital.occupied) +=
            2.0 * orbital.coefficients->transpose() * responsePotential[spin] * orbital.Occupied();
    }

    return derivative;
}

struct ZVector {
    SpinPair amplitudes; ///< Z, occupied by virtual, by spin.
    std::size_t iterations = 0;
    double residual = 0.0;
    std::size_t builderCalls = 0;
};

/// Solves (A + B) Z = -(M_vo - M_ov^T).
qcx::Result<ZVector> SolveZVector(const qcx::molecule::Molecule& molecule,
                                  const qcx::basisset::BasisSet& basisSet,
                                  const internal::SpinReferenceData& data,
                                  const std::array<SpinOrbitals, 2>& orbitals,
                                  const SpinPair& derivative,
                                  bool closedShell,
                                  const grid::XcKernelMany* kernel,
                                  const ExcitedGradientOptions& options) {
    std::vector<double> rightHandSide;
    const std::size_t spins = closedShell ? 1 : 2;

    for (std::size_t spin = 0; spin < spins; ++spin)
    {
        const Eigen::Index occupied = orbitals[spin].occupied;
        const Eigen::Index virtuals = orbitals[spin].Virtuals();
        AppendBlock(rightHandSide,
                    derivative[spin].topRightCorner(occupied, virtuals) -
                        derivative[spin].bottomLeftCorner(virtuals, occupied).transpose());
    }

    response::ResponseReference reference = data.response;
    response::RotationSpace space;
    space.occupiedAlpha = static_cast<std::size_t>(orbitals[0].occupied);
    space.virtualAlpha = static_cast<std::size_t>(orbitals[0].Virtuals());
    space.coupling =
        closedShell ? response::SpinCoupling::kSinglet : response::SpinCoupling::kUnrestricted;

    if (closedShell)
    {
        // The Z-vector of a closed-shell reference is the same in both spins,
        // for triplet states too: the energy is even in the spin direction.
        reference.beta.reset();
    } else
    {
        space.occupiedBeta = static_cast<std::size_t>(orbitals[1].occupied);
        space.virtualBeta = static_cast<std::size_t>(orbitals[1].Virtuals());
    }

    response::DirectPairedResponseOptions operatorOptions;
    operatorOptions.accuracy = options.ground.eri.accuracy;
    operatorOptions.useDensityScreening = options.ground.eri.screen;
    operatorOptions.usePerElementScreening = options.ground.eri.screen;
    auto op = response::DirectPairedResponse::Create(
        molecule, basisSet, reference, space, kernel, operatorOptions);

    if (!op.has_value())
    {
        return std::unexpected(op.error());
    }

    response::BlockSolveOptions solverOptions;
    solverOptions.residualTolerance = options.zVectorTolerance;
    solverOptions.maxIterations = options.zVectorIterations;
    auto solved = response::SolveBlock(*op,
                                       response::ResponseSymmetry::kPlus,
                                       std::span<const std::vector<double>>(&rightHandSide, 1),
                                       solverOptions);

    if (!solved.has_value())
    {
        return std::unexpected(solved.error());
    }

    ZVector z;
    z.iterations = solved->iterations.front();
    z.residual = solved->residuals.front();
    z.builderCalls = solved->work.builderCalls;
    std::size_t offset = 0;

    for (std::size_t spin = 0; spin < 2; ++spin)
    {
        const Eigen::Index occupied = orbitals[spin].occupied;
        const Eigen::Index virtuals = orbitals[spin].Virtuals();
        z.amplitudes[spin] = BlockOf(solved->solutions.front(), offset, occupied, virtuals);

        if (!closedShell)
        {
            offset += static_cast<std::size_t>(occupied * virtuals);
        }
    }

    return z;
}

qcx::Result<void> CheckRequest(const qcx::molecule::Molecule& molecule,
                               const scf::SpinGradientReference& reference,
                               const ExcitedStatesResult& spectrum,
                               std::size_t root,
                               const ExcitedGradientOptions& options) {
    if (!(options.zVectorTolerance > 0.0) || options.zVectorIterations == 0 ||
        !(options.minimumRootGap >= 0.0) || !(options.energyTolerance > 0.0))
    {
        return std::unexpected(Invalid("the Z-vector and energy tolerances and the iteration "
                                       "budget must be positive and the root gap non-negative"));
    }

    if (root >= spectrum.states.size())
    {
        return std::unexpected(Invalid("root " + std::to_string(root) + " of a spectrum with " +
                                       std::to_string(spectrum.states.size()) + " states"));
    }

    if (options.ground.xc.has_value())
    {
        auto admitted = CheckExcitedGradientFunctional(options.ground.xc->functional);

        if (!admitted.has_value())
        {
            return admitted;
        }
    }

    if (reference.oneBodyTermDigest != 0 || options.ground.oneBodyTerms != nullptr)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kExcitedGradientOneBodyTerms,
            "excited-state gradient: a reference converged with external one-body terms is not "
            "served"));
    }

    const auto identity = internal::SpinReferenceIdentity(molecule, reference);

    if (!identity.has_value())
    {
        return std::unexpected(identity.error());
    }

    if (*identity != spectrum.referenceIdentity)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kExcitedGradientReferenceMismatch,
            "excited-state gradient: the spectrum was not solved at this geometry and density"));
    }

    if (spectrum.route.coulomb != response::ResponseCoulomb::kDirect ||
        (spectrum.route.exchange != response::ResponseExchange::kDirect &&
         spectrum.route.exchange != response::ResponseExchange::kLink))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kResponseReferenceRouteUnserved,
            "excited-state gradient: the spectrum was solved with fitted, multipole or "
            "semi-numerical builders; the gradient differentiates exact integrals only"));
    }

    const double energy = spectrum.states[root].energy;
    double gap = std::numeric_limits<double>::infinity();

    if (root > 0)
    {
        gap = std::min(gap, energy - spectrum.states[root - 1].energy);
    }

    if (root + 1 < spectrum.states.size())
    {
        gap = std::min(gap, spectrum.states[root + 1].energy - energy);
    }

    if (spectrum.states[root].degenerateGroupId.has_value() || gap < options.minimumRootGap)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kExcitedGradientDegenerateRoot,
                        "excited-state gradient: root " + std::to_string(root) +
                            " is degenerate or closer than " + Scientific(options.minimumRootGap) +
                            " Hartree to its neighbour, so its energy has no gradient of its own"));
    }

    return {};
}

/// The exchange-correlation part of the Lagrangian on the run's grid.
///
/// The grid is not reduced by symmetry, because a transition density need not
/// be totally symmetric. Its points are those of the reduced grid and their
/// images, so the potentials agree with the ones the reference was built with.
class ExchangeCorrelation {
public:
    static qcx::Result<ExchangeCorrelation> Create(const qcx::molecule::Molecule& molecule,
                                                   const qcx::basisset::BasisSet& basisSet,
                                                   const TotalGradientXcOptions& options) {
        auto engine =
            grid::XcGridEngine::Create(molecule, basisSet, options.functional, options.grid);

        if (!engine.has_value())
        {
            return std::unexpected(engine.error());
        }

        auto geometry = grid::ToExcgridGeometry(molecule);

        if (!geometry.has_value())
        {
            return std::unexpected(geometry.error());
        }

        auto provider = excgrid::CreateGridDerivativeProvider(*geometry, engine->GridParameters());

        if (!provider.has_value())
        {
            return std::unexpected(grid::TranslateExcgridError(
                provider.error(), "excited-state gradient: the grid's derivative provider"));
        }

        return ExchangeCorrelation(
            std::move(*engine), std::move(*provider), options.screeningTolerance);
    }

    qcx::Result<grid::XcTransitionEvaluation> Evaluate(const scf::SpinGradientReference& reference,
                                                       const SpinPair& difference,
                                                       const SpinPair& transition,
                                                       bool withGradient) const {
        // C T C^T is symmetric up to the last digit; the walk wants it exact.
        const SpinPair symmetric{Symmetric(difference[0]), Symmetric(difference[1])};
        grid::XcTransitionRequest request;
        request.potentials = true;
        request.provider = withGradient ? _provider.get() : nullptr;
        request.settings.screeningTolerance = _screeningTolerance;
        return grid::EvaluateXcTransitionDensity(
            _engine,
            grid::XcTransitionDensities{{&reference.densityAlpha, &reference.densityBeta},
                                        {&symmetric[0], &symmetric[1]},
                                        {&transition[0], &transition[1]}},
            request);
    }

private:
    ExchangeCorrelation(grid::XcGridEngine&& engine,
                        std::unique_ptr<excgrid::GridDerivativeProvider>&& provider,
                        double screeningTolerance) :
        _engine(std::move(engine)), _provider(std::move(provider)),
        _screeningTolerance(screeningTolerance) {}

    grid::XcGridEngine _engine;
    std::unique_ptr<excgrid::GridDerivativeProvider> _provider;
    double _screeningTolerance = 0.0;
};

qcx::Result<std::array<Eigen::MatrixXd, 3>> DipoleMatrices(
    const qcx::molecule::Molecule& molecule, const qcx::basisset::BasisSet& basisSet) {
    auto tensors = integrals::BuildDipoleMatrix(molecule, basisSet);

    if (!tensors.has_value())
    {
        return std::unexpected(tensors.error());
    }

    return std::array<Eigen::MatrixXd, 3>{
        MatrixOf((*tensors)[0]), MatrixOf((*tensors)[1]), MatrixOf((*tensors)[2])};
}

Eigen::Vector3d ElectronicDipole(const std::array<Eigen::MatrixXd, 3>& dipoles,
                                 const Eigen::MatrixXd& density) {
    Eigen::Vector3d moment;

    for (Eigen::Index axis = 0; axis < 3; ++axis)
    {
        moment(axis) = -dipoles[static_cast<std::size_t>(axis)].cwiseProduct(density).sum();
    }

    return moment;
}

Eigen::Vector3d NuclearDipole(const qcx::molecule::Molecule& molecule) {
    Eigen::Vector3d moment = Eigen::Vector3d::Zero();

    for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            moment(Signed(axis)) += static_cast<double>(molecule.Atoms()[atom].atomicNumber) *
                                    molecule.CoordinatesBohr()(atom, axis);
        }
    }

    return moment;
}

} // namespace

qcx::Result<void> CheckExcitedGradientFunctional(std::string_view functional) {
    const auto resolved = excgrid::ResolveFunctional(
        functional, excgrid::ConsumerSupport{.rangeSeparatedExchange = true});

    if (!resolved.has_value())
    {
        return std::unexpected(Invalid("unknown functional " + std::string(functional)));
    }

    if ((*resolved)->IsRangeSeparated())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kExcitedGradientFunctionalUnserved,
                        "excited-state gradient: " + std::string(functional) +
                            " needs the derivative of long-range exchange integrals, which the "
                            "two-electron derivative walk does not form"));
    }

    auto tiers = grid::CheckXcTransitionTiers(**resolved);

    if (!tiers.has_value())
    {
        return std::unexpected(qcx::Refuse(refusal::kExcitedGradientFunctionalUnserved,
                                           "excited-state gradient: " + std::string(functional) +
                                               ": " + tiers.error().message));
    }

    return {};
}

qcx::Result<ExcitedStateGradient> ComputeExcitedStateGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const ExcitedStatesResult& spectrum,
    std::size_t root,
    const ExcitedGradientOptions& options) {
    auto checked = CheckRequest(molecule, reference, spectrum, root, options);

    if (!checked.has_value())
    {
        return std::unexpected(checked.error());
    }

    auto ground = ComputeTotalGradient(molecule, basisSet, reference, options.ground);

    if (!ground.has_value())
    {
        return std::unexpected(ground.error());
    }

    internal::SpinReferenceBuildOptions buildOptions;
    buildOptions.eri = options.ground.eri;
    buildOptions.xc = options.ground.xc;
    buildOptions.stationarityTolerance = options.ground.stationarityTolerance;
    buildOptions.entry = "excited-state gradient";
    auto data = internal::BuildSpinReferenceData(molecule, basisSet, reference, buildOptions);

    if (!data.has_value())
    {
        return std::unexpected(data.error());
    }

    auto kernel = internal::BuildSpinKernel(reference, *data, options.ground.xc);

    if (!kernel.has_value())
    {
        return std::unexpected(kernel.error());
    }

    std::optional<ExchangeCorrelation> exchangeCorrelation;

    if (options.ground.xc.has_value())
    {
        auto created = ExchangeCorrelation::Create(molecule, basisSet, *options.ground.xc);

        if (!created.has_value())
        {
            return std::unexpected(created.error());
        }

        exchangeCorrelation.emplace(std::move(*created));
    }

    const std::array<SpinOrbitals, 2> orbitals = OrbitalsOf(reference);
    const bool closedShell = reference.kind == scf::SpinReferenceKind::kRestrictedClosedShell &&
                             spectrum.coupling != response::SpinCoupling::kUnrestricted;
    auto amplitudes = AmplitudesOf(spectrum, root, orbitals);

    if (!amplitudes.has_value())
    {
        return std::unexpected(amplitudes.error());
    }

    // The densities at fixed orbitals: T, S and A.
    SpinPair focksMo;
    SpinPair differenceMo;
    SpinPair difference;
    SpinPair transitionPlus;
    SpinPair transitionMinus;

    for (std::size_t spin = 0; spin < 2; ++spin)
    {
        const SpinOrbitals& orbital = orbitals[spin];
        const Eigen::MatrixXd& coefficients = *orbital.coefficients;
        const Eigen::MatrixXd& plus = amplitudes->plus[spin];
        const Eigen::MatrixXd& minus = amplitudes->minus[spin];
        focksMo[spin] = coefficients.transpose() * data->focks[spin] * coefficients;
        differenceMo[spin] = Eigen::MatrixXd::Zero(coefficients.cols(), coefficients.cols());
        differenceMo[spin].topLeftCorner(orbital.occupied, orbital.occupied) =
            -0.5 * (plus * plus.transpose() + minus * minus.transpose());
        differenceMo[spin].bottomRightCorner(orbital.Virtuals(), orbital.Virtuals()) =
            0.5 * (plus.transpose() * plus + minus.transpose() * minus);
        difference[spin] = coefficients * differenceMo[spin] * coefficients.transpose();
        transitionPlus[spin] = Symmetric(orbital.Occupied() * plus * orbital.Virtual().transpose());
        transitionMinus[spin] =
            Antisymmetric(orbital.Occupied() * minus * orbital.Virtual().transpose());
    }

    auto potentials = ResponsePotentials::Create(molecule,
                                                 basisSet,
                                                 reference.numBasisFunctions,
                                                 data->exchangeFraction,
                                                 options.ground.eri);

    if (!potentials.has_value())
    {
        return std::unexpected(potentials.error());
    }

    auto fixed = potentials->Build({{&transitionPlus, &difference}, {&transitionMinus}});

    if (!fixed.has_value())
    {
        return std::unexpected(fixed.error());
    }

    if (exchangeCorrelation.has_value())
    {
        const auto local =
            exchangeCorrelation->Evaluate(reference, difference, transitionPlus, false);

        if (!local.has_value())
        {
            return std::unexpected(local.error());
        }

        for (std::size_t spin = 0; spin < 2; ++spin)
        {
            // The response potential of S is half the derivative of the
            // quadratic form.
            fixed->symmetric[0][spin] += 0.5 * local->transitionPotential[spin];
            fixed->symmetric[1][spin] += local->groundPotential[spin];
        }
    }

    const SpinPair amplitudeDerivative =
        AmplitudeDerivative(orbitals, *amplitudes, fixed->symmetric[0], fixed->antisymmetric[0]);
    SpinPair unrelaxed = DensityDerivative(orbitals, focksMo, differenceMo, fixed->symmetric[1]);

    for (std::size_t spin = 0; spin < 2; ++spin)
    {
        unrelaxed[spin] += amplitudeDerivative[spin];
    }

    auto z = SolveZVector(molecule,
                          basisSet,
                          *data,
                          orbitals,
                          unrelaxed,
                          closedShell,
                          kernel->has_value() ? &**kernel : nullptr,
                          options);

    if (!z.has_value())
    {
        return std::unexpected(z.error());
    }

    SpinPair relaxedMo = differenceMo;
    SpinPair relaxed;

    for (std::size_t spin = 0; spin < 2; ++spin)
    {
        const SpinOrbitals& orbital = orbitals[spin];
        relaxedMo[spin].topRightCorner(orbital.occupied, orbital.Virtuals()) =
            0.5 * z->amplitudes[spin];
        relaxedMo[spin].bottomLeftCorner(orbital.Virtuals(), orbital.occupied) =
            0.5 * z->amplitudes[spin].transpose();
        relaxed[spin] = *orbital.coefficients * relaxedMo[spin] * orbital.coefficients->transpose();
    }

    auto response = potentials->Build({{&relaxed}, {}});

    if (!response.has_value())
    {
        return std::unexpected(response.error());
    }

    std::optional<grid::XcTransitionEvaluation> local;

    if (exchangeCorrelation.has_value())
    {
        auto evaluated = exchangeCorrelation->Evaluate(reference, relaxed, transitionPlus, true);

        if (!evaluated.has_value())
        {
            return std::unexpected(evaluated.error());
        }

        local = std::move(*evaluated);

        for (std::size_t spin = 0; spin < 2; ++spin)
        {
            response->symmetric[0][spin] += local->groundPotential[spin];
        }
    }

    // W = sym(M) / 2 at the stationary point; M is symmetric there up to the
    // Z-vector residual, except inside the occupied and the virtual block,
    // where the rotations are redundant and only the symmetric part counts.
    const SpinPair full = DensityDerivative(orbitals, focksMo, relaxedMo, response->symmetric[0]);
    ExcitedStateGradient result;
    Eigen::MatrixXd energyWeighted = Eigen::MatrixXd::Zero(relaxed[0].rows(), relaxed[0].cols());

    for (std::size_t spin = 0; spin < 2; ++spin)
    {
        const SpinOrbitals& orbital = orbitals[spin];
        const Eigen::MatrixXd derivative = full[spin] + amplitudeDerivative[spin];
        result.lagrangianAsymmetry =
            std::max(result.lagrangianAsymmetry,
                     (derivative.topRightCorner(orbital.occupied, orbital.Virtuals()) -
                      derivative.bottomLeftCorner(orbital.Virtuals(), orbital.occupied).transpose())
                         .cwiseAbs()
                         .maxCoeff());
        energyWeighted +=
            0.5 * *orbital.coefficients * Symmetric(derivative) * orbital.coefficients->transpose();
    }

    const Eigen::MatrixXd relaxedTotal = Symmetric(relaxed[0] + relaxed[1]);
    auto relaxedTensor = TensorOf(relaxedTotal);
    auto weightedTensor = TensorOf(Symmetric(energyWeighted));

    if (!relaxedTensor.has_value() || !weightedTensor.has_value())
    {
        return std::unexpected(!relaxedTensor.has_value() ? relaxedTensor.error()
                                                          : weightedTensor.error());
    }

    auto oneElectron =
        integrals::ComputeOneElectronGradient(molecule, basisSet, *relaxedTensor, *weightedTensor);

    if (!oneElectron.has_value())
    {
        return std::unexpected(oneElectron.error());
    }

    const Eigen::MatrixXd groundTotal = reference.TotalDensity();
    const Eigen::MatrixXd transitionTotal = transitionPlus[0] + transitionPlus[1];
    std::vector<integrals::TwoElectronDensityPair> pairs{{&relaxedTotal, &groundTotal, 2.0, 0.0},
                                                         {&transitionTotal, nullptr, 2.0, 0.0}};
    const std::array<const Eigen::MatrixXd*, 2> groundSpin{&reference.densityAlpha,
                                                           &reference.densityBeta};

    for (std::size_t spin = 0; spin < 2; ++spin)
    {
        pairs.push_back({&relaxed[spin], groundSpin[spin], 0.0, 2.0});
        pairs.push_back({&transitionPlus[spin], nullptr, 0.0, 2.0});
        // An antisymmetric density changes sign with its two indices, and the
        // exchange contraction reads two such factors in matching order, so
        // the walk serves it as a pair of its own.
        pairs.push_back({&transitionMinus[spin], nullptr, 0.0, 2.0});
    }

    const std::size_t numBasis = reference.numBasisFunctions;
    std::vector<double> screenCoefficients;
    screenCoefficients.reserve(2 * numBasis * numBasis);

    for (std::size_t function = 0; function < numBasis; ++function)
    {
        for (const SpinOrbitals& orbital : orbitals)
        {
            for (std::size_t column = 0; column < numBasis; ++column)
            {
                screenCoefficients.push_back(
                    (*orbital.coefficients)(Signed(function), Signed(column)));
            }
        }
    }

    integrals::TwoElectronFockDerivativeOptions walkOptions;
    walkOptions.accuracy = options.ground.eri.accuracy;
    walkOptions.useDensityScreening = options.ground.useDensityScreening;
    auto twoElectron = integrals::ComputeTwoElectronPairSkeletonGradient(
        molecule, basisSet, pairs, screenCoefficients, 2 * numBasis, walkOptions);

    if (!twoElectron.has_value())
    {
        return std::unexpected(twoElectron.error());
    }

    const ExcitedStateRecord& state = spectrum.states[root];
    const double exchangeFraction = data->exchangeFraction;
    result.root = root;
    result.excitationEnergy = state.energy;
    result.totalEnergy = ground->energies.total + state.energy;
    result.terms.oneElectron = oneElectron->kineticGradient + oneElectron->nuclearGradient;
    result.terms.coulomb = twoElectron->coulombSkeleton;
    result.terms.exchange = -exchangeFraction * twoElectron->exchangeSkeleton;
    result.terms.energyWeighted = -oneElectron->overlapGradient;
    result.terms.exchangeCorrelation = Eigen::VectorXd::Zero(ground->gradient.size());
    result.terms.gridWeights = Eigen::VectorXd::Zero(ground->gradient.size());

    if (local.has_value())
    {
        result.terms.exchangeCorrelation = local->gradient;
        result.terms.gridWeights = local->weightGradient;
    }

    // The rebuilt value is Tr P F + the two-electron part. Tr P F equals Tr T F
    // because F_ov vanishes at the reference.
    result.reconstructedEnergy = oneElectron->kineticContraction + oneElectron->nuclearContraction +
                                 twoElectron->coulombEnergy -
                                 exchangeFraction * twoElectron->exchangeEnergy +
                                 (local.has_value() ? local->linear + local->quadratic : 0.0);

    if (std::abs(result.reconstructedEnergy - state.energy) > options.energyTolerance)
    {
        return std::unexpected(Invalid("the derivative walks rebuild an excitation energy of " +
                                       std::to_string(result.reconstructedEnergy) +
                                       " Hartree against the state's " +
                                       std::to_string(state.energy) +
                                       "; the spectrum was solved with another "
                                       "functional or is not converged"));
    }

    result.excitationGradient = result.terms.oneElectron + result.terms.coulomb +
                                result.terms.exchange + result.terms.exchangeCorrelation +
                                result.terms.energyWeighted;
    result.groundGradient = ground->gradient;
    result.gradient = result.groundGradient + result.excitationGradient;
    auto dipoles = DipoleMatrices(molecule, basisSet);

    if (!dipoles.has_value())
    {
        return std::unexpected(dipoles.error());
    }

    result.groundDipole = NuclearDipole(molecule) + ElectronicDipole(*dipoles, groundTotal);
    result.relaxedDipole = result.groundDipole + ElectronicDipole(*dipoles, relaxedTotal);
    result.unrelaxedDipole =
        result.groundDipole + ElectronicDipole(*dipoles, difference[0] + difference[1]);
    result.relaxedDifferenceAlpha = std::move(relaxed[0]);
    result.relaxedDifferenceBeta = std::move(relaxed[1]);
    result.unrelaxedDifferenceAlpha = std::move(difference[0]);
    result.unrelaxedDifferenceBeta = std::move(difference[1]);
    result.zVectorIterations = z->iterations;
    result.zVectorResidual = z->residual;
    result.builderCalls = potentials->Calls() + z->builderCalls;
    return result;
}

qcx::Result<ExcitedStateMatch> MatchExcitedState(const qcx::basisset::BasisSet& basisSet,
                                                 const SpectrumPoint& from,
                                                 std::size_t root,
                                                 const SpectrumPoint& to,
                                                 double minimumOverlap) {
    if (from.molecule == nullptr || from.reference == nullptr || from.spectrum == nullptr ||
        to.molecule == nullptr || to.reference == nullptr || to.spectrum == nullptr ||
        root >= from.spectrum->states.size() || to.spectrum->states.empty() ||
        from.spectrum->coupling != to.spectrum->coupling ||
        from.reference->numBasisFunctions != to.reference->numBasisFunctions)
    {
        return std::unexpected(Invalid("the two spectra cannot be compared: a part is missing, the "
                                       "root is outside the first one, or the spin couplings or "
                                       "basis sizes differ"));
    }

    // Row vectors of S^(1/2) P S^(1/2) for the wanted states, both spins.
    const auto metricStates = [&](const SpectrumPoint& point,
                                  std::size_t first,
                                  std::size_t count) -> qcx::Result<std::vector<SpinPair>> {
        auto overlap = integrals::BuildOverlapMatrix(*point.molecule, basisSet);

        if (!overlap.has_value())
        {
            return std::unexpected(overlap.error());
        }

        const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(MatrixOf(*overlap));

        if (solver.info() != Eigen::Success)
        {
            return std::unexpected(Invalid("the overlap matrix did not diagonalise"));
        }

        const Eigen::MatrixXd root2 = solver.operatorSqrt();
        const std::array<SpinOrbitals, 2> orbitals = OrbitalsOf(*point.reference);
        std::vector<SpinPair> states;

        for (std::size_t index = first; index < first + count; ++index)
        {
            auto amplitudes = AmplitudesOf(*point.spectrum, index, orbitals);

            if (!amplitudes.has_value())
            {
                return std::unexpected(amplitudes.error());
            }

            SpinPair state;
            double norm = 0.0;

            for (std::size_t spin = 0; spin < 2; ++spin)
            {
                state[spin] = root2 * orbitals[spin].Occupied() * amplitudes->plus[spin] *
                              orbitals[spin].Virtual().transpose() * root2;
                norm += state[spin].squaredNorm();
            }

            for (Eigen::MatrixXd& block : state)
            {
                block /= std::sqrt(norm);
            }

            states.push_back(std::move(state));
        }

        return states;
    };
    auto old = metricStates(from, root, 1);

    if (!old.has_value())
    {
        return std::unexpected(old.error());
    }

    auto candidates = metricStates(to, 0, to.spectrum->states.size());

    if (!candidates.has_value())
    {
        return std::unexpected(candidates.error());
    }

    ExcitedStateMatch match;

    for (std::size_t index = 0; index < candidates->size(); ++index)
    {
        const double overlap = std::abs((*old)[0][0].cwiseProduct((*candidates)[index][0]).sum() +
                                        (*old)[0][1].cwiseProduct((*candidates)[index][1]).sum());
        match.overlaps.push_back(overlap);

        if (overlap > match.overlap)
        {
            match.overlap = overlap;
            match.root = index;
        }
    }

    if (match.overlap < minimumOverlap)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kExcitedStateMatchAmbiguous,
                        "excited-state gradient: no state of the new spectrum continues root " +
                            std::to_string(root) + "; the largest overlap is " +
                            std::to_string(match.overlap)));
    }

    return match;
}

} // namespace qcx::properties
