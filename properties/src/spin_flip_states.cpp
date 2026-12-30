#include "qcx/properties/spin_flip_states.hpp"

#include "internal/irrep_block_labels.hpp"
#include "internal/reference_identity.hpp"
#include "internal/spin_reference.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/response/refusals.hpp"
#include "qcx/response/spin_flip_response.hpp"
#include "qcx/symmetry/character_tables.hpp"

#include <Eigen/SVD>
#include <algorithm>
#include <array>
#include <cmath>
#include <utility>

namespace qcx::properties {
namespace {

// Pairs below this share of the state are not listed.
constexpr double kDominantWeight = 0.1;
// Natural transition orbitals below this share are not kept.
constexpr double kNtoWeightFloor = 1e-12;

qcx::Error Invalid(std::string message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument, "spin-flip states: " + std::move(message)};
}

Eigen::Index Signed(std::size_t value) {
    return static_cast<Eigen::Index>(value);
}

template <class Tensor> Eigen::MatrixXd MatrixOf(const Tensor& tensor) {
    const std::size_t size = tensor.Shape()[0];
    Eigen::MatrixXd matrix(Signed(size), Signed(size));

    for (std::size_t row = 0; row < size; ++row)
    {
        for (std::size_t column = 0; column < size; ++column)
        {
            matrix(Signed(row), Signed(column)) = tensor(row, column);
        }
    }

    return matrix;
}

// The amplitudes over all alpha occupied orbitals, frozen rows zero.
Eigen::MatrixXd FullAmplitudes(const response::RotationSpace& space, const std::vector<double>& x) {
    Eigen::MatrixXd full =
        Eigen::MatrixXd::Zero(Signed(space.occupiedAlpha), Signed(space.virtualBeta));

    for (std::size_t entry = 0; entry < x.size(); ++entry)
    {
        full(Signed(space.frozenCore + entry / space.virtualBeta),
             Signed(entry % space.virtualBeta)) = x[entry];
    }

    return full;
}

std::optional<int> SpinLabel(double spinSquared, bool evenElectrons, double tolerance) {
    // The nearest S for S(S + 1) = <S^2>, among the values the electron count
    // allows.
    const double spin = 0.5 * (std::sqrt(1.0 + 4.0 * std::max(spinSquared, 0.0)) - 1.0);
    const double offset = evenElectrons ? 0.0 : 0.5;
    const double nearest = std::max(0.0, std::round(spin - offset)) + offset;

    if (std::abs(nearest * (nearest + 1.0) - spinSquared) > tolerance)
    {
        return std::nullopt;
    }

    return static_cast<int>(std::lround(2.0 * nearest)) + 1;
}

// Irrep row of the reference determinant times one flipped pair, or -1.
class StateIrreps {
public:
    StateIrreps(const internal::OrbitalIrrepLabels& labels,
                const scf::SpinGradientReference& reference) :
        _labels(labels), _numBeta(reference.numBeta) {
        if (!labels.available || labels.table == nullptr ||
            labels.alpha.size() < reference.numAlpha ||
            labels.beta.size() < reference.numBasisFunctions)
        {
            return;
        }

        int row = TotallySymmetricRow();

        for (std::size_t orbital = 0; orbital < reference.numAlpha; ++orbital)
        {
            row = Product(row, labels.alpha[orbital]);
        }

        for (std::size_t orbital = 0; orbital < reference.numBeta; ++orbital)
        {
            row = Product(row, labels.beta[orbital]);
        }

        _reference = row;
    }

    [[nodiscard]] int Row(const std::vector<response::DominantPair>& pairs) const {
        int common = -1;

        for (const response::DominantPair& pair : pairs)
        {
            const int row = _reference < 0
                                ? -1
                                : Product(Product(_reference, _labels.alpha[pair.occupied]),
                                          _labels.beta[_numBeta + pair.virtualIndex]);

            if (row < 0 || (common >= 0 && row != common))
            {
                return -1;
            }

            common = row;
        }

        return common;
    }

private:
    [[nodiscard]] int TotallySymmetricRow() const {
        for (int row = 0; row < _labels.table->order; ++row)
        {
            if (_labels.product[static_cast<std::size_t>(row)][static_cast<std::size_t>(row)] ==
                row)
            {
                return row;
            }
        }

        return -1;
    }

    [[nodiscard]] int Product(int left, int right) const {
        return left < 0 || right < 0
                   ? -1
                   : _labels
                         .product[static_cast<std::size_t>(left)][static_cast<std::size_t>(right)];
    }

    const internal::OrbitalIrrepLabels& _labels;
    std::size_t _numBeta = 0;
    int _reference = -1;
};

qcx::Result<void> CheckRequest(const scf::SpinGradientReference& reference,
                               const SpinFlipOptions& options) {
    if (options.method != response::ExcitationMethod::kTda)
    {
        return std::unexpected(
            qcx::Refuse(response::refusal::kSpinFlipTammDancoffOnly,
                        "spin-flip states: only the Tamm-Dancoff method is served"));
    }

    if (reference.kind == scf::SpinReferenceKind::kRestrictedClosedShell ||
        reference.numAlpha < reference.numBeta + 2)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kSpinFlipReferenceSpin,
            "spin-flip states: the reference must be a high-spin state with two or more unpaired "
            "electrons; this one has " +
                std::to_string(reference.numAlpha) + " alpha and " +
                std::to_string(reference.numBeta) + " beta electrons"));
    }

    if (options.roots == 0 || options.maxIterations == 0 || options.maxSubspace == 0 ||
        !(options.stationarityTolerance > 0.0) || !(options.residualTolerance > 0.0) ||
        !(options.energyTolerance >= 0.0) || !(options.degenerateTolerance >= 0.0) ||
        !(options.spinLabelTolerance >= 0.0) || options.frozenCore >= reference.numAlpha)
    {
        return std::unexpected(
            Invalid("the root, iteration and subspace counts, the stationarity and the residual "
                    "tolerance must be positive, the other tolerances non-negative, and the "
                    "frozen core smaller than the alpha occupied count"));
    }

    return {};
}

} // namespace

qcx::Result<SpinFlipResult> ComputeSpinFlipStates(const qcx::molecule::Molecule& molecule,
                                                  const qcx::basisset::BasisSet& basisSet,
                                                  const qcx::scf::SpinGradientReference& reference,
                                                  const SpinFlipOptions& options) {
    auto checked = CheckRequest(reference, options);

    if (!checked.has_value())
    {
        return std::unexpected(checked.error());
    }

    auto builder = internal::MakeRouteBuilder(molecule, basisSet, options.eri, options.route);

    if (!builder.has_value())
    {
        return std::unexpected(builder.error());
    }

    auto identity = internal::SpinReferenceIdentity(molecule, reference);

    if (!identity.has_value())
    {
        return std::unexpected(identity.error());
    }

    internal::SpinReferenceBuildOptions buildOptions;
    buildOptions.builder = options.route.builder.has_value() ? builder->get() : nullptr;
    buildOptions.eri = options.eri;
    buildOptions.xc = options.xc;
    buildOptions.stationarityTolerance = options.stationarityTolerance;
    buildOptions.entry = "spin-flip states";
    buildOptions.spinFlip = true;
    auto data = internal::BuildSpinReferenceData(molecule, basisSet, reference, buildOptions);

    if (!data.has_value())
    {
        return std::unexpected(data.error());
    }

    const std::size_t numBasis = reference.numBasisFunctions;
    SpinFlipResult result;
    result.stationarityResidual = data->stationarityResidual;
    response::RotationSpace& space = result.space;
    space.coupling = response::SpinCoupling::kSpinFlip;
    space.occupiedAlpha = reference.numAlpha;
    space.virtualAlpha = numBasis - reference.numAlpha;
    space.occupiedBeta = reference.numBeta;
    space.virtualBeta = numBasis - reference.numBeta;
    space.frozenCore = options.frozenCore;
    const internal::OrbitalIrrepLabels labels =
        internal::BuildOrbitalIrrepLabels(molecule, basisSet, reference);

    if (internal::FillBlockLabels(labels, space, options.xc.has_value()) ==
        internal::BlockLabelFill::kError)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "spin-flip states: the orbital irrep table is "
                                          "inconsistent"});
    }

    response::DirectPairedResponseOptions operatorOptions;
    operatorOptions.accuracy = options.eri.accuracy;
    operatorOptions.useDensityScreening = options.eri.screen;
    operatorOptions.usePerElementScreening = options.eri.screen;
    operatorOptions.builder = *builder;
    auto op = response::SpinFlipResponse::Create(
        molecule, basisSet, data->response, space, operatorOptions);

    if (!op.has_value())
    {
        return std::unexpected(op.error());
    }

    response::ExcitationOptions solverOptions;
    solverOptions.roots = options.roots;
    solverOptions.guardRoots = options.guardRoots;
    solverOptions.residualTolerance = options.residualTolerance;
    solverOptions.energyTolerance = options.energyTolerance;
    solverOptions.maxIterations = options.maxIterations;
    solverOptions.maxSubspace = options.maxSubspace;
    solverOptions.degenerateTolerance = options.degenerateTolerance;
    solverOptions.signedRoots = true;
    solverOptions.blockVectors = options.route.blockVectors;
    solverOptions.storage = internal::KeyedStorage(options.route.storage, *identity, **builder);
    auto solved = response::SolveExcitations(*op, response::ExcitationMethod::kTda, solverOptions);

    if (!solved.has_value())
    {
        return std::unexpected(solved.error());
    }

    const auto overlapTensor = integrals::BuildOverlapMatrix(molecule, basisSet);
    const auto dipoleTensors = integrals::BuildDipoleMatrix(molecule, basisSet);

    if (!overlapTensor.has_value() || !dipoleTensors.has_value())
    {
        return std::unexpected(!overlapTensor.has_value() ? overlapTensor.error()
                                                          : dipoleTensors.error());
    }

    const Eigen::MatrixXd orbitalOverlap = reference.coefficientsAlpha.transpose() *
                                           MatrixOf(*overlapTensor) * reference.coefficientsBeta;
    const double alphaCount = static_cast<double>(reference.numAlpha);
    const double betaCount = static_cast<double>(reference.numBeta);
    const double projection = 0.5 * (alphaCount - betaCount);
    result.referenceSpinSquared =
        projection * (projection + 1.0) + betaCount -
        orbitalOverlap.topLeftCorner(Signed(reference.numAlpha), Signed(reference.numBeta))
            .squaredNorm();
    result.degenerateGroups = solved->degenerateGroups;
    result.iterations = solved->iterations;
    result.builderCalls = solved->work.builderCalls;
    result.densities = solved->work.densities;
    result.route = internal::RecordRoute(**builder, *solved);

    // The dipole blocks the state-to-state densities contract with: alpha
    // holes among the occupied orbitals, beta particles among the virtual ones.
    std::array<Eigen::MatrixXd, 3> dipoleOcc;
    std::array<Eigen::MatrixXd, 3> dipoleVir;
    const auto occupied = reference.coefficientsAlpha.leftCols(Signed(space.occupiedAlpha));
    const auto virtuals = reference.coefficientsBeta.rightCols(Signed(space.virtualBeta));

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        const Eigen::MatrixXd dipole = MatrixOf((*dipoleTensors)[axis]);
        dipoleOcc[axis] = occupied.transpose() * dipole * occupied;
        dipoleVir[axis] = virtuals.transpose() * dipole * virtuals;
    }

    const StateIrreps irreps(labels, reference);
    const bool evenElectrons = (reference.numAlpha + reference.numBeta) % 2 == 0;
    Eigen::MatrixXd lowest;
    result.states.reserve(solved->states.size());

    for (const response::ExcitedState& solution : solved->states)
    {
        SpinFlipState state;
        state.energy = solution.energy;
        state.relativeEnergy = solution.energy - solved->states.front().energy;
        state.totalEnergy = reference.totalEnergy + solution.energy;
        state.x = solution.x;
        state.residual = solution.residual;
        state.degenerateGroupId = solution.degenerateGroupId;
        state.completedByDegeneracy = solution.completedByDegeneracy;
        const Eigen::MatrixXd amplitudes = FullAmplitudes(space, solution.x);
        auto spinSquared = response::SpinFlipSpinSquared(
            amplitudes, orbitalOverlap, reference.numAlpha, reference.numBeta);

        if (!spinSquared.has_value())
        {
            return std::unexpected(spinSquared.error());
        }

        state.spinSquared = *spinSquared;
        state.multiplicity = SpinLabel(*spinSquared, evenElectrons, options.spinLabelTolerance);
        const Eigen::JacobiSVD<Eigen::MatrixXd> svd(amplitudes,
                                                    Eigen::ComputeThinU | Eigen::ComputeThinV);
        const Eigen::VectorXd weights =
            svd.singularValues().array().square() / svd.singularValues().squaredNorm();
        const Eigen::Index kept = (weights.array() >= kNtoWeightFloor).count();
        state.nto.weights.assign(weights.data(), weights.data() + kept);
        state.nto.holes = occupied * svd.matrixU().leftCols(kept);
        state.nto.particles = virtuals * svd.matrixV().leftCols(kept);

        for (Eigen::Index i = 0; i < amplitudes.rows(); ++i)
        {
            for (Eigen::Index a = 0; a < amplitudes.cols(); ++a)
            {
                const double weight = amplitudes(i, a) * amplitudes(i, a);

                if (weight >= kDominantWeight)
                {
                    state.dominantPairs.push_back(response::DominantPair{
                        static_cast<std::size_t>(i), static_cast<std::size_t>(a), 0, weight});
                }
            }
        }

        std::stable_sort(
            state.dominantPairs.begin(),
            state.dominantPairs.end(),
            [](const response::DominantPair& left, const response::DominantPair& right) {
                return left.weight > right.weight;
            });
        const int row = irreps.Row(state.dominantPairs);

        if (row >= 0)
        {
            state.irrepLabel =
                std::string(labels.table->irrepLabels[static_cast<std::size_t>(row)]);
            state.irrepSubgroup = labels.subgroup;
        }

        if (result.states.empty())
        {
            lowest = amplitudes;
        } else
        {
            // <K| r |L> = sum_ab (X_K^T X_L)_ab r_ab - sum_ij (X_K X_L^T)_ij r_ij,
            // times the electron charge.
            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const double particle =
                    (lowest.transpose() * amplitudes).cwiseProduct(dipoleVir[axis]).sum();
                const double hole =
                    (lowest * amplitudes.transpose()).cwiseProduct(dipoleOcc[axis]).sum();
                state.transitionDipole(Signed(axis)) = hole - particle;
            }

            state.oscillatorStrength =
                2.0 / 3.0 * state.relativeEnergy * state.transitionDipole.squaredNorm();
        }

        result.states.push_back(std::move(state));
    }

    return result;
}

} // namespace qcx::properties
