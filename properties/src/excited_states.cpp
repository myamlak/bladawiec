#include "qcx/properties/excited_states.hpp"

#include "internal/hessian_symmetry.hpp"
#include "internal/spin_reference.hpp"
#include "qcx/grid/xc_kernel_many.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/refusals.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"
#include "qcx/scf/symmetry_labels.hpp"
#include "qcx/symmetry/character_tables.hpp"
#include "qcx/symmetry/detection.hpp"
#include "qcx/symmetry/point_group.hpp"

#include <Eigen/Core>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace qcx::properties {
namespace {

qcx::Error Invalid(std::string message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument, std::move(message)};
}

std::vector<int> MapOrbitalLabels(const std::vector<qcx::scf::VectorLabel>& labels,
                                  const qcx::symmetry::CharacterTable& table) {
    std::vector<int> rows(labels.size(), -1);

    for (std::size_t orbital = 0; orbital < labels.size(); ++orbital)
    {
        const qcx::scf::VectorLabel& label = labels[orbital];

        if (label.outcome != qcx::scf::LabelOutcome::kDetermined || label.irrepIndex < 0)
        {
            continue;
        }

        for (int row = 0; row < table.order; ++row)
        {
            if (table.irrepLabels[static_cast<std::size_t>(row)] == label.label)
            {
                rows[orbital] = row;
                break;
            }
        }
    }

    return rows;
}

// The Abelian-subgroup irrep labels of the reference orbitals and the product
// table of that subgroup; empty (available = false) when the molecule has no
// symmetry beyond C1 or the labelling cannot be realized. A missing label
// leaves that orbital's row at -1 and the states that depend on it unlabeled.
struct IrrepLabeler {
    bool available = false;
    bool hasBeta = false;
    std::string subgroup;
    const qcx::symmetry::CharacterTable* table = nullptr;
    std::vector<std::vector<int>> product;
    std::vector<int> alpha;
    std::vector<int> beta;
};

IrrepLabeler BuildLabeler(const qcx::molecule::Molecule& molecule,
                          const qcx::basisset::BasisSet& basisSet,
                          const qcx::scf::SpinGradientReference& reference) {
    IrrepLabeler labeler;
    const auto analysis = qcx::symmetry::DetectPointGroup(molecule);

    if (analysis.computational == qcx::symmetry::PointGroup::kC1)
    {
        return labeler;
    }

    auto symmetry = internal::BuildHessianSymmetry(molecule, analysis);

    if (!symmetry.has_value())
    {
        return labeler;
    }

    const auto& table = qcx::symmetry::CharacterTableFor(symmetry->group);
    const int order = table.order;
    labeler.table = &table;
    labeler.product.assign(static_cast<std::size_t>(order), std::vector<int>(order, -1));

    for (int left = 0; left < order; ++left)
    {
        for (int right = 0; right < order; ++right)
        {
            for (int row = 0; row < order; ++row)
            {
                bool matches = true;

                for (int g = 0; g < order; ++g)
                {
                    if (table.characters[static_cast<std::size_t>(row)][static_cast<std::size_t>(
                            g)] != table.characters[static_cast<std::size_t>(left)]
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
                    labeler
                        .product[static_cast<std::size_t>(left)][static_cast<std::size_t>(right)] =
                        row;
                    break;
                }
            }
        }
    }

    auto alphaLabels = qcx::scf::LabelVectors(
        reference.coefficientsAlpha, molecule, basisSet, symmetry->orbitalAnalysis);

    if (!alphaLabels.has_value() || alphaLabels->size() != reference.numBasisFunctions)
    {
        return labeler;
    }

    labeler.alpha = MapOrbitalLabels(*alphaLabels, table);

    if (reference.kind == qcx::scf::SpinReferenceKind::kUnrestricted)
    {
        auto betaLabels = qcx::scf::LabelVectors(
            reference.coefficientsBeta, molecule, basisSet, symmetry->orbitalAnalysis);

        if (!betaLabels.has_value() || betaLabels->size() != reference.numBasisFunctions)
        {
            labeler.alpha.clear();
            return labeler;
        }

        labeler.beta = MapOrbitalLabels(*betaLabels, table);
        labeler.hasBeta = true;
    }

    labeler.subgroup = std::string(qcx::symmetry::ToString(symmetry->group));
    labeler.available = true;
    return labeler;
}

void DecorateStateIrrep(const IrrepLabeler& labeler,
                        const qcx::scf::SpinGradientReference& reference,
                        ExcitedStateRecord& record) {
    if (!labeler.available || labeler.table == nullptr || record.transition.dominantPairs.empty())
    {
        return;
    }

    int stateRow = -1;

    for (const response::DominantPair& pair : record.transition.dominantPairs)
    {
        const bool useBeta = pair.spin == 1 && labeler.hasBeta;
        const std::vector<int>& orbitalIrrep = useBeta ? labeler.beta : labeler.alpha;
        const std::size_t occupiedCount = useBeta ? reference.numBeta : reference.numAlpha;
        const std::size_t occupiedColumn = pair.occupied;
        const std::size_t virtualColumn = occupiedCount + pair.virtualIndex;

        if (occupiedColumn >= orbitalIrrep.size() || virtualColumn >= orbitalIrrep.size())
        {
            return;
        }

        const int left = orbitalIrrep[occupiedColumn];
        const int right = orbitalIrrep[virtualColumn];

        if (left < 0 || right < 0)
        {
            return;
        }

        const int row =
            labeler.product[static_cast<std::size_t>(left)][static_cast<std::size_t>(right)];

        if (row < 0)
        {
            return;
        }

        if (stateRow < 0)
        {
            stateRow = row;
        } else if (stateRow != row)
        { return; }
    }

    if (stateRow >= 0)
    {
        record.irrepLabel =
            std::string(labeler.table->irrepLabels[static_cast<std::size_t>(stateRow)]);
        record.irrepSubgroup = labeler.subgroup;
    }
}

qcx::Result<ExcitedStatesResult> ComputeExcitedStatesSpin(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    qcx::response::SpinCoupling coupling,
    const ExcitedStatesOptions& options) {
    if (!(options.stationarityTolerance > 0.0) || !(options.residualTolerance > 0.0) ||
        !(options.energyTolerance >= 0.0) || !(options.degenerateTolerance >= 0.0) ||
        options.roots == 0 || options.maxIterations == 0 || options.maxSubspace == 0)
    {
        return std::unexpected(
            Invalid("excited states: the stationarity gate, residual tolerance, iteration cap, "
                    "subspace cap and root count must be positive and the energy and degeneracy "
                    "tolerances non-negative"));
    }

    if (coupling == qcx::response::SpinCoupling::kSpinFlip)
    {
        return std::unexpected(qcx::Refuse(
            qcx::response::refusal::kCombinationUnserved,
            "excited states: spin-flip rotations are not served by the excitation entries"));
    }

    if (reference.kind == qcx::scf::SpinReferenceKind::kRestrictedOpenShell)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kExcitationRestrictedOpenShell,
            "excited states: a restricted open-shell reference is not served; the excitation "
            "entries serve closed-shell and unrestricted references"));
    }

    if (reference.kind == qcx::scf::SpinReferenceKind::kUnrestricted &&
        coupling != qcx::response::SpinCoupling::kUnrestricted)
    {
        return std::unexpected(qcx::Refuse(
            qcx::response::refusal::kCombinationUnserved,
            "excited states: an unrestricted reference is solved in the unrestricted coupling; "
            "the closed-shell singlet and triplet channels need one spatial orbital set"));
    }

    internal::SpinReferenceBuildOptions buildOptions;
    buildOptions.eri = options.eri;
    buildOptions.xc = options.xc;
    buildOptions.stationarityTolerance = options.stationarityTolerance;
    buildOptions.entry = "excited states";
    buildOptions.restrictedRefusal = nullptr;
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

    const bool unrestrictedCoupling = coupling == qcx::response::SpinCoupling::kUnrestricted;
    const std::size_t numBasis = reference.numBasisFunctions;
    const std::size_t occupiedAlpha = reference.numAlpha;
    const std::size_t virtualAlpha = numBasis - occupiedAlpha;
    const std::size_t occupiedBeta = reference.numBeta;
    const std::size_t virtualBeta = numBasis - occupiedBeta;

    qcx::response::ResponseReference responseReference = data->response;
    qcx::response::RotationSpace space;
    space.occupiedAlpha = occupiedAlpha;
    space.virtualAlpha = virtualAlpha;
    space.coupling = coupling;

    if (unrestrictedCoupling)
    {
        space.occupiedBeta = occupiedBeta;
        space.virtualBeta = virtualBeta;
    } else
    {
        responseReference.beta.reset();
    }

    qcx::response::DirectPairedResponseOptions operatorOptions;
    operatorOptions.accuracy = options.eri.accuracy;
    operatorOptions.useDensityScreening = options.eri.screen;
    operatorOptions.usePerElementScreening = options.eri.screen;
    auto paired =
        qcx::response::DirectPairedResponse::Create(molecule,
                                                    basisSet,
                                                    responseReference,
                                                    space,
                                                    kernel->has_value() ? &**kernel : nullptr,
                                                    operatorOptions);

    if (!paired.has_value())
    {
        return std::unexpected(paired.error());
    }

    qcx::response::ExcitationOptions excitationOptions;
    excitationOptions.roots = options.roots;
    excitationOptions.guardRoots = options.guardRoots;
    excitationOptions.residualTolerance = options.residualTolerance;
    excitationOptions.energyTolerance = options.energyTolerance;
    excitationOptions.maxIterations = options.maxIterations;
    excitationOptions.maxSubspace = options.maxSubspace;
    excitationOptions.degenerateTolerance = options.degenerateTolerance;
    auto solved = qcx::response::SolveExcitations(*paired, options.method, excitationOptions);

    if (!solved.has_value())
    {
        return std::unexpected(solved.error());
    }

    ExcitedStatesResult result;
    result.method = options.method;
    result.coupling = coupling;
    result.space = space;
    result.iterations = solved->iterations;
    result.guesses = solved->guesses;
    result.droppedVectors = solved->droppedVectors;
    result.requestedRoots = solved->requestedRoots;
    result.returnedRoots = solved->returnedRoots;
    result.completedDegenerateRoots = solved->completedDegenerateRoots;
    result.stationarityResidual = data->stationarityResidual;
    result.builderCalls = solved->work.builderCalls;
    result.densities = solved->work.densities;
    result.kernelCalls = solved->work.kernelCalls;
    result.gridPasses = solved->work.gridPasses;
    result.states.reserve(solved->states.size());

    IrrepLabeler labeler;

    if (options.transitionProperties)
    {
        labeler = BuildLabeler(molecule, basisSet, reference);
    }

    for (const qcx::response::ExcitedState& state : solved->states)
    {
        ExcitedStateRecord record;
        record.energy = state.energy;
        record.x = state.x;
        record.y = state.y;
        record.residual = state.residual;

        if (options.transitionProperties)
        {
            auto properties = qcx::response::ComputeTransitionProperties(
                molecule, basisSet, responseReference, space, state);

            if (!properties.has_value())
            {
                return std::unexpected(properties.error());
            }

            record.transition = std::move(*properties);
            DecorateStateIrrep(labeler, reference, record);
        }

        result.states.push_back(std::move(record));
    }

    return result;
}

inline constexpr double kAveragedNtoWeightFloor = 1e-12;

struct AveragedOrbital {
    double weight = 0.0;
    Eigen::VectorXd ao;
    std::string irrep;
};

qcx::Result<std::vector<double>> ExpandStateVector(const qcx::response::RotationSpace& space,
                                                   const std::vector<double>& vector) {
    if (vector.size() != space.Dimension())
    {
        return std::unexpected(
            Invalid("averaged transition orbitals: a state vector does not hold the space "
                    "dimension"));
    }

    if (space.activeIndices.empty())
    {
        return vector;
    }

    std::vector<double> full(space.FullDimension(), 0.0);

    for (std::size_t entry = 0; entry < space.activeIndices.size(); ++entry)
    {
        if (space.activeIndices[entry] >= full.size())
        {
            return std::unexpected(Invalid(
                "averaged transition orbitals: an active index lies outside the full space"));
        }

        full[space.activeIndices[entry]] = vector[entry];
    }

    return full;
}

Eigen::MatrixXd StateAmplitudeBlock(const std::vector<double>& full,
                                    std::size_t occupied,
                                    std::size_t virtuals) {
    Eigen::MatrixXd block = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(occupied),
                                                  static_cast<Eigen::Index>(virtuals));

    for (std::size_t row = 0; row < occupied; ++row)
    {
        for (std::size_t column = 0; column < virtuals; ++column)
        {
            block(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                full[row * virtuals + column];
        }
    }

    return block;
}

qcx::Result<std::vector<AveragedOrbital>> DiagonalizeOrbitalBlocks(
    const Eigen::MatrixXd& density,
    const Eigen::MatrixXd& aoOrbitals,
    const std::vector<int>& irrepRows,
    const qcx::symmetry::CharacterTable* table,
    bool symmetryAvailable) {
    const auto orbitals = static_cast<std::size_t>(density.rows());
    std::vector<std::pair<int, std::vector<Eigen::Index>>> groups;
    std::map<int, std::vector<Eigen::Index>> byRow;

    if (symmetryAvailable)
    {
        for (std::size_t index = 0; index < orbitals; ++index)
        {
            const int row = irrepRows[index];
            byRow[row].push_back(static_cast<Eigen::Index>(index));
        }

        for (const auto& [row, indices] : byRow)
        {
            groups.emplace_back(row, indices);
        }
    } else
    {
        std::vector<Eigen::Index> all(orbitals);

        for (std::size_t index = 0; index < orbitals; ++index)
        {
            all[index] = static_cast<Eigen::Index>(index);
        }

        groups.emplace_back(-1, std::move(all));
    }

    std::vector<AveragedOrbital> collected;

    for (const auto& [row, indices] : groups)
    {
        const auto blockSize = static_cast<Eigen::Index>(indices.size());
        Eigen::MatrixXd block(blockSize, blockSize);

        for (Eigen::Index left = 0; left < blockSize; ++left)
        {
            for (Eigen::Index right = 0; right < blockSize; ++right)
            {
                block(left, right) = density(indices[static_cast<std::size_t>(left)],
                                             indices[static_cast<std::size_t>(right)]);
            }
        }

        Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> solver(block);

        if (solver.info() != Eigen::Success)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "averaged transition orbitals: an orbital density block did not "
                           "diagonalize"});
        }

        std::string irrep;

        if (row >= 0 && table != nullptr)
        {
            irrep = std::string(table->irrepLabels[static_cast<std::size_t>(row)]);
        }

        for (Eigen::Index mode = blockSize - 1; mode >= 0; --mode)
        {
            const double weight = solver.eigenvalues()(mode);

            if (!(weight >= kAveragedNtoWeightFloor))
            {
                continue;
            }

            const Eigen::VectorXd local = solver.eigenvectors().col(mode);
            Eigen::VectorXd ao = Eigen::VectorXd::Zero(aoOrbitals.rows());

            for (Eigen::Index localIndex = 0; localIndex < blockSize; ++localIndex)
            {
                ao += local(localIndex) *
                      aoOrbitals.col(indices[static_cast<std::size_t>(localIndex)]);
            }

            collected.push_back(AveragedOrbital{weight, std::move(ao), irrep});
        }
    }

    if (collected.empty())
    {
        return std::unexpected(
            Invalid("averaged transition orbitals: the averaged orbital density has no positive "
                    "weight"));
    }

    std::stable_sort(collected.begin(),
                     collected.end(),
                     [](const AveragedOrbital& left, const AveragedOrbital& right) {
                         return left.weight > right.weight;
                     });

    double total = 0.0;

    for (const AveragedOrbital& orbital : collected)
    {
        total += orbital.weight;
    }

    for (AveragedOrbital& orbital : collected)
    {
        orbital.weight /= total;
    }

    return collected;
}

qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitalsSpin(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const qcx::response::RotationSpace& space,
    std::span<const qcx::response::ExcitedState> states) {
    if (reference.kind != qcx::scf::SpinReferenceKind::kRestrictedClosedShell ||
        (space.coupling != qcx::response::SpinCoupling::kSinglet &&
         space.coupling != qcx::response::SpinCoupling::kTriplet))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kAveragedNtoOpenShell,
            "averaged transition orbitals: only the closed-shell singlet and triplet channels "
            "of a closed-shell reference are served"));
    }

    if (states.empty())
    {
        return std::unexpected(
            Invalid("averaged transition orbitals: at least one state is required"));
    }

    const std::size_t numBasis = reference.numBasisFunctions;

    if (reference.coefficientsAlpha.rows() != static_cast<Eigen::Index>(numBasis) ||
        reference.coefficientsAlpha.cols() != static_cast<Eigen::Index>(numBasis) ||
        space.occupiedAlpha != reference.numAlpha || space.frozenCore > space.occupiedAlpha ||
        space.occupiedAlpha + space.virtualAlpha != numBasis)
    {
        return std::unexpected(
            Invalid("averaged transition orbitals: the reference orbitals and the rotation space "
                    "do not describe the same orbital set"));
    }

    const std::size_t activeOccupied = space.occupiedAlpha - space.frozenCore;
    const std::size_t virtuals = space.virtualAlpha;
    const Eigen::MatrixXd occupiedAo = reference.coefficientsAlpha.middleCols(
        static_cast<Eigen::Index>(space.frozenCore), static_cast<Eigen::Index>(activeOccupied));
    const Eigen::MatrixXd virtualAo =
        reference.coefficientsAlpha.rightCols(static_cast<Eigen::Index>(virtuals));

    const IrrepLabeler labeler = BuildLabeler(molecule, basisSet, reference);
    const bool symmetryAvailable =
        labeler.available && labeler.table != nullptr && labeler.alpha.size() >= numBasis;
    std::vector<int> occupiedRows(activeOccupied, -1);
    std::vector<int> virtualRows(virtuals, -1);

    if (symmetryAvailable)
    {
        for (std::size_t index = 0; index < activeOccupied; ++index)
        {
            occupiedRows[index] = labeler.alpha[space.frozenCore + index];
        }

        for (std::size_t index = 0; index < virtuals; ++index)
        {
            virtualRows[index] = labeler.alpha[space.occupiedAlpha + index];
        }
    }

    Eigen::MatrixXd occupiedDensity = Eigen::MatrixXd::Zero(
        static_cast<Eigen::Index>(activeOccupied), static_cast<Eigen::Index>(activeOccupied));
    Eigen::MatrixXd virtualDensity = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(virtuals),
                                                           static_cast<Eigen::Index>(virtuals));

    for (const qcx::response::ExcitedState& state : states)
    {
        auto expandedX = ExpandStateVector(space, state.x);

        if (!expandedX.has_value())
        {
            return std::unexpected(expandedX.error());
        }

        std::vector<double> expandedY(expandedX->size(), 0.0);

        if (!state.y.empty())
        {
            auto expanded = ExpandStateVector(space, state.y);

            if (!expanded.has_value())
            {
                return std::unexpected(expanded.error());
            }

            expandedY = std::move(*expanded);
        }

        Eigen::MatrixXd amplitude = StateAmplitudeBlock(*expandedX, activeOccupied, virtuals) +
                                    StateAmplitudeBlock(expandedY, activeOccupied, virtuals);
        const double norm = amplitude.norm();

        if (!(norm > 0.0))
        {
            return std::unexpected(Invalid(
                "averaged transition orbitals: a zero state vector has no orbitals to average"));
        }

        amplitude /= norm;
        occupiedDensity += amplitude * amplitude.transpose();
        virtualDensity += amplitude.transpose() * amplitude;
    }

    const double count = static_cast<double>(states.size());
    occupiedDensity /= count;
    virtualDensity /= count;

    auto occupied = DiagonalizeOrbitalBlocks(
        occupiedDensity, occupiedAo, occupiedRows, labeler.table, symmetryAvailable);

    if (!occupied.has_value())
    {
        return std::unexpected(occupied.error());
    }

    auto virtualOrbitals = DiagonalizeOrbitalBlocks(
        virtualDensity, virtualAo, virtualRows, labeler.table, symmetryAvailable);

    if (!virtualOrbitals.has_value())
    {
        return std::unexpected(virtualOrbitals.error());
    }

    AveragedTransitionOrbitals result;
    const auto occCount = static_cast<Eigen::Index>(occupied->size());
    const auto virCount = static_cast<Eigen::Index>(virtualOrbitals->size());
    result.occupied.resize(static_cast<Eigen::Index>(numBasis), occCount);
    result.virtuals.resize(static_cast<Eigen::Index>(numBasis), virCount);
    result.occupiedWeights.reserve(occupied->size());
    result.virtualWeights.reserve(virtualOrbitals->size());
    result.occupiedIrreps.reserve(occupied->size());
    result.virtualIrreps.reserve(virtualOrbitals->size());

    for (Eigen::Index column = 0; column < occCount; ++column)
    {
        const AveragedOrbital& orbital = (*occupied)[static_cast<std::size_t>(column)];
        result.occupied.col(column) = orbital.ao;
        result.occupiedWeights.push_back(orbital.weight);
        result.occupiedIrreps.push_back(orbital.irrep);
    }

    for (Eigen::Index column = 0; column < virCount; ++column)
    {
        const AveragedOrbital& orbital = (*virtualOrbitals)[static_cast<std::size_t>(column)];
        result.virtuals.col(column) = orbital.ao;
        result.virtualWeights.push_back(orbital.weight);
        result.virtualIrreps.push_back(orbital.irrep);
    }

    return result;
}
} // namespace

qcx::Result<ExcitedStatesResult> ComputeExcitedStates(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    qcx::response::SpinCoupling coupling,
    const ExcitedStatesOptions& options) {
    return ComputeExcitedStatesSpin(
        molecule, basisSet, qcx::scf::ToSpinGradientReference(reference), coupling, options);
}

qcx::Result<ExcitedStatesResult> ComputeExcitedStates(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    qcx::response::SpinCoupling coupling,
    const ExcitedStatesOptions& options) {
    return ComputeExcitedStatesSpin(molecule, basisSet, reference, coupling, options);
}

qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const qcx::response::RotationSpace& space,
    std::span<const qcx::response::ExcitedState> states) {
    return AverageTransitionOrbitalsSpin(molecule, basisSet, reference, space, states);
}

qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const ExcitedStatesResult& spectrum) {
    std::vector<qcx::response::ExcitedState> states;
    states.reserve(spectrum.states.size());

    for (const ExcitedStateRecord& record : spectrum.states)
    {
        qcx::response::ExcitedState state;
        state.energy = record.energy;
        state.x = record.x;
        state.y = record.y;
        state.residual = record.residual;
        states.push_back(std::move(state));
    }

    return AverageTransitionOrbitalsSpin(molecule, basisSet, reference, spectrum.space, states);
}

qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const qcx::response::RotationSpace& space,
    std::span<const qcx::response::ExcitedState> states) {
    return AverageTransitionOrbitals(
        molecule, basisSet, qcx::scf::ToSpinGradientReference(reference), space, states);
}

qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const ExcitedStatesResult& spectrum) {
    return AverageTransitionOrbitals(
        molecule, basisSet, qcx::scf::ToSpinGradientReference(reference), spectrum);
}

} // namespace qcx::properties
