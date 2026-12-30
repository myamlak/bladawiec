#include "qcx/properties/excited_states.hpp"

#include "internal/hessian_symmetry.hpp"
#include "internal/irrep_block_labels.hpp"
#include "internal/reference_identity.hpp"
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
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <map>
#include <optional>
#include <sstream>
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

} // namespace

namespace internal {

OrbitalIrrepLabels BuildOrbitalIrrepLabels(const qcx::molecule::Molecule& molecule,
                                           const qcx::basisset::BasisSet& basisSet,
                                           const qcx::scf::SpinGradientReference& reference) {
    OrbitalIrrepLabels labeler;
    const auto analysis = qcx::symmetry::DetectPointGroup(molecule);

    if (analysis.computational == qcx::symmetry::PointGroup::kC1)
    {
        return labeler;
    }

    auto symmetry = BuildHessianSymmetry(molecule, analysis);

    if (!symmetry.has_value())
    {
        return labeler;
    }

    const auto& table = qcx::symmetry::CharacterTableFor(symmetry->group);
    const int order = table.order;
    labeler.table = &table;
    labeler.operationsAxisAligned = symmetry->operationsAxisAligned;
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
    } else
    {
        // A closed-shell reference has one spatial orbital set; the
        // unrestricted coupling viewed through it uses the same orbital
        // irreps for both spins.
        labeler.beta = labeler.alpha;
        labeler.hasBeta = true;
    }

    labeler.subgroup = std::string(qcx::symmetry::ToString(symmetry->group));
    labeler.available = true;
    return labeler;
}

BlockLabelFill FillBlockLabels(const OrbitalIrrepLabels& labeler,
                               qcx::response::RotationSpace& space,
                               bool requireGridSymmetry) {
    if (!labeler.available || labeler.table == nullptr)
    {
        return BlockLabelFill::kUnavailable;
    }

    if (requireGridSymmetry && !labeler.operationsAxisAligned)
    {
        return BlockLabelFill::kGridNotSymmetric;
    }

    const int order = labeler.table->order;

    if (order <= 0 || labeler.product.size() != static_cast<std::size_t>(order))
    {
        return BlockLabelFill::kError;
    }

    for (const std::vector<int>& row : labeler.product)
    {
        if (row.size() != static_cast<std::size_t>(order))
        {
            return BlockLabelFill::kError;
        }
    }

    std::vector<int> labels;
    labels.reserve(space.Dimension());
    // The virtual orbitals are the last virtualCount rows of their own spin's
    // labels; a spin-flip space takes them from the other spin.
    const auto appendPairs = [&](const std::vector<int>& orbitalRows,
                                 std::size_t occupiedTotal,
                                 const std::vector<int>& virtualRows,
                                 std::size_t virtualBegin,
                                 std::size_t virtualCount) -> BlockLabelFill {
        if (orbitalRows.size() < occupiedTotal ||
            virtualRows.size() < virtualBegin + virtualCount || occupiedTotal < space.frozenCore)
        {
            return BlockLabelFill::kError;
        }

        const std::size_t activeOccupied = occupiedTotal - space.frozenCore;

        for (std::size_t occupied = 0; occupied < activeOccupied; ++occupied)
        {
            const int left = orbitalRows[space.frozenCore + occupied];

            if (left < 0)
            {
                return BlockLabelFill::kIncomplete;
            }

            if (left >= order)
            {
                return BlockLabelFill::kError;
            }

            for (std::size_t virtualIndex = 0; virtualIndex < virtualCount; ++virtualIndex)
            {
                const int right = virtualRows[virtualBegin + virtualIndex];

                if (right < 0)
                {
                    return BlockLabelFill::kIncomplete;
                }

                if (right >= order)
                {
                    return BlockLabelFill::kError;
                }

                const int product =
                    labeler
                        .product[static_cast<std::size_t>(left)][static_cast<std::size_t>(right)];

                if (product < 0 || product >= order)
                {
                    return BlockLabelFill::kError;
                }

                labels.push_back(product);
            }
        }

        return BlockLabelFill::kFilled;
    };
    const auto appendSpin = [&](const std::vector<int>& orbitalRows,
                                std::size_t occupiedTotal,
                                std::size_t virtualCount) {
        return appendPairs(orbitalRows, occupiedTotal, orbitalRows, occupiedTotal, virtualCount);
    };

    if (space.coupling == qcx::response::SpinCoupling::kSpinFlip)
    {
        if (!labeler.hasBeta || labeler.beta.empty())
        {
            return BlockLabelFill::kIncomplete;
        }

        const BlockLabelFill flipFill = appendPairs(labeler.alpha,
                                                    space.occupiedAlpha,
                                                    labeler.beta,
                                                    space.occupiedBeta,
                                                    space.virtualBeta);

        if (flipFill != BlockLabelFill::kFilled)
        {
            return flipFill;
        }
    } else if (space.coupling == qcx::response::SpinCoupling::kUnrestricted)
    {
        if (!labeler.hasBeta || labeler.beta.empty())
        {
            return BlockLabelFill::kIncomplete;
        }

        const BlockLabelFill alphaFill =
            appendSpin(labeler.alpha, space.occupiedAlpha, space.virtualAlpha);

        if (alphaFill != BlockLabelFill::kFilled)
        {
            return alphaFill;
        }

        const BlockLabelFill betaFill =
            appendSpin(labeler.beta, space.occupiedBeta, space.virtualBeta);

        if (betaFill != BlockLabelFill::kFilled)
        {
            return betaFill;
        }
    } else
    {
        const BlockLabelFill alphaFill =
            appendSpin(labeler.alpha, space.occupiedAlpha, space.virtualAlpha);

        if (alphaFill != BlockLabelFill::kFilled)
        {
            return alphaFill;
        }
    }

    if (labels.size() != space.Dimension())
    {
        return BlockLabelFill::kError;
    }

    space.blockLabels = std::move(labels);
    return BlockLabelFill::kFilled;
}

} // namespace internal

namespace {

void DecorateStateIrrep(const internal::OrbitalIrrepLabels& labeler,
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
    internal::OrbitalIrrepLabels labeler =
        internal::BuildOrbitalIrrepLabels(molecule, basisSet, reference);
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

    const internal::BlockLabelFill blockFill =
        internal::FillBlockLabels(labeler, space, options.xc.has_value());

    if (blockFill == internal::BlockLabelFill::kError)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError,
                       "excited states: the symmetry block labels could not be filled from the "
                       "available orbital irrep table"});
    }

    qcx::response::DirectPairedResponseOptions operatorOptions;
    operatorOptions.accuracy = options.eri.accuracy;
    operatorOptions.useDensityScreening = options.eri.screen;
    operatorOptions.usePerElementScreening = options.eri.screen;
    operatorOptions.builder = *builder;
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
    excitationOptions.blockVectors = options.route.blockVectors;
    excitationOptions.storage = internal::KeyedStorage(options.route.storage, *identity, **builder);
    auto solved = qcx::response::SolveExcitations(*paired, options.method, excitationOptions);

    if (!solved.has_value())
    {
        return std::unexpected(solved.error());
    }

    ExcitedStatesResult result;
    result.referenceIdentity = *identity;
    result.method = options.method;
    result.coupling = coupling;
    result.space = space;
    result.iterations = solved->iterations;
    result.guesses = solved->guesses;
    result.droppedVectors = solved->droppedVectors;
    result.rootsRequested = solved->rootsRequested;
    result.rootsReturned = solved->rootsReturned;
    result.rootsCompleted = solved->rootsCompleted;
    result.degenerateGroups = solved->degenerateGroups;
    result.reachedRotationSpaceEnd = solved->reachedRotationSpaceEnd;
    result.stationarityResidual = data->stationarityResidual;
    result.builderCalls = solved->work.builderCalls;
    result.densities = solved->work.densities;
    result.kernelCalls = solved->work.kernelCalls;
    result.gridPasses = solved->work.gridPasses;
    result.route = internal::RecordRoute(**builder, *solved);
    result.states.reserve(solved->states.size());

    for (const qcx::response::ExcitedState& state : solved->states)
    {
        ExcitedStateRecord record;
        record.energy = state.energy;
        record.x = state.x;
        record.y = state.y;
        record.residual = state.residual;
        record.degenerateGroupId = state.degenerateGroupId;
        record.completedByDegeneracy = state.completedByDegeneracy;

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
    bool symmetryAvailable,
    double weightFloor) {
    const auto orbitals = static_cast<std::size_t>(density.rows());
    std::map<int, std::vector<Eigen::Index>> byRow;

    if (symmetryAvailable)
    {
        for (std::size_t index = 0; index < orbitals; ++index)
        {
            if (irrepRows[index] < 0)
            {
                return std::unexpected(
                    Invalid("averaged transition orbitals: an orbital irrep label is unknown "
                            "inside a block-projected space"));
            }

            byRow[irrepRows[index]].push_back(static_cast<Eigen::Index>(index));
        }
    } else
    {
        std::vector<Eigen::Index> all(orbitals);

        for (std::size_t index = 0; index < orbitals; ++index)
        {
            all[index] = static_cast<Eigen::Index>(index);
        }

        byRow[-1] = std::move(all);
    }

    std::vector<AveragedOrbital> collected;

    for (const auto& [row, indices] : byRow)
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

            if (!(weight >= weightFloor))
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
        return std::unexpected(qcx::Refuse(
            refusal::kAveragedNtoEmpty,
            "averaged transition orbitals: the averaged orbital density has no weight above "
            "the numerical floor"));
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

    if (!(total > 0.0) || !std::isfinite(total))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kAveragedNtoEmpty,
                        "averaged transition orbitals: the retained weights do not form a positive "
                        "spectrum"));
    }

    for (AveragedOrbital& orbital : collected)
    {
        orbital.weight /= total;
    }

    return collected;
}

qcx::Result<std::pair<Eigen::MatrixXd, double>> ProjectOntoOrbitalBlocks(
    const Eigen::MatrixXd& density,
    const std::vector<int>& irrepRows,
    const StateAveragedNtoOptions& options,
    const char* label) {
    const auto orbitals = static_cast<std::size_t>(density.rows());
    Eigen::MatrixXd projected = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(orbitals),
                                                      static_cast<Eigen::Index>(orbitals));

    for (std::size_t left = 0; left < orbitals; ++left)
    {
        for (std::size_t right = 0; right < orbitals; ++right)
        {
            if (irrepRows[left] >= 0 && irrepRows[left] == irrepRows[right])
            {
                projected(static_cast<Eigen::Index>(left), static_cast<Eigen::Index>(right)) =
                    density(static_cast<Eigen::Index>(left), static_cast<Eigen::Index>(right));
            }
        }
    }

    const double totalNorm = density.norm();

    if (!(totalNorm > 0.0) || !std::isfinite(totalNorm))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kAveragedNtoEmpty,
                        std::string("averaged transition orbitals: the averaged ") + label +
                            " transition density is zero"));
    }

    const double leakage = (density - projected).norm() / totalNorm;

    if (leakage > options.symmetryLeakageTolerance)
    {
        std::ostringstream message;
        message << "averaged transition orbitals: the averaged " << label
                << " density loses relative Frobenius weight " << std::scientific
                << std::setprecision(6) << leakage << " in the irrep projection, above the leakage "
                << "tolerance " << options.symmetryLeakageTolerance;
        return std::unexpected(qcx::Refuse(refusal::kAveragedNtoSymmetryLeakage, message.str()));
    }

    return std::make_pair(std::move(projected), leakage);
}

qcx::Result<void> ValidateNtoOptions(const StateAveragedNtoOptions& options) {
    if (!(options.numericalWeightFloor > 0.0) || !(options.symmetryLeakageTolerance >= 0.0))
    {
        return std::unexpected(
            Invalid("averaged transition orbitals: the numerical weight floor must be positive "
                    "and the symmetry leakage tolerance non-negative"));
    }

    return {};
}

qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitalsSpin(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const qcx::response::RotationSpace& space,
    std::span<const qcx::response::ExcitedState> states,
    std::span<const std::string> stateIrrepLabels,
    std::span<const std::string> stateIrrepSubgroups,
    const StateAveragedNtoOptions& options) {
    auto valid = ValidateNtoOptions(options);

    if (!valid.has_value())
    {
        return std::unexpected(valid.error());
    }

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

    if ((!stateIrrepLabels.empty() && stateIrrepLabels.size() != states.size()) ||
        (!stateIrrepSubgroups.empty() && stateIrrepSubgroups.size() != states.size()))
    {
        return std::unexpected(
            Invalid("averaged transition orbitals: the state irrep metadata does not match the "
                    "state count"));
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

    std::size_t tdaCount = 0;
    std::size_t rpaCount = 0;

    for (const qcx::response::ExcitedState& state : states)
    {
        if (state.y.empty())
        {
            ++tdaCount;
        } else
        {
            ++rpaCount;
        }
    }

    if (tdaCount != 0 && rpaCount != 0)
    {
        return std::unexpected(
            Invalid("averaged transition orbitals: cannot mix Tamm-Dancoff and RPA states in one "
                    "average"));
    }

    const std::size_t activeOccupied = space.occupiedAlpha - space.frozenCore;
    const std::size_t virtuals = space.virtualAlpha;
    const Eigen::MatrixXd occupiedAo = reference.coefficientsAlpha.middleCols(
        static_cast<Eigen::Index>(space.frozenCore), static_cast<Eigen::Index>(activeOccupied));
    const Eigen::MatrixXd virtualAo =
        reference.coefficientsAlpha.rightCols(static_cast<Eigen::Index>(virtuals));

    const internal::OrbitalIrrepLabels labeler =
        internal::BuildOrbitalIrrepLabels(molecule, basisSet, reference);
    bool symmetryAvailable =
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

        for (const int row : occupiedRows)
        {
            if (row < 0)
            {
                symmetryAvailable = false;
                break;
            }
        }

        if (symmetryAvailable)
        {
            for (const int row : virtualRows)
            {
                if (row < 0)
                {
                    symmetryAvailable = false;
                    break;
                }
            }
        }
    }

    if (!options.blockByIrrep)
    {
        symmetryAvailable = false;
    }

    if (!symmetryAvailable)
    {
        std::fill(occupiedRows.begin(), occupiedRows.end(), -1);
        std::fill(virtualRows.begin(), virtualRows.end(), -1);
    }

    Eigen::MatrixXd occupiedDensity = Eigen::MatrixXd::Zero(
        static_cast<Eigen::Index>(activeOccupied), static_cast<Eigen::Index>(activeOccupied));
    Eigen::MatrixXd virtualDensity = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(virtuals),
                                                           static_cast<Eigen::Index>(virtuals));

    for (std::size_t stateIndex = 0; stateIndex < states.size(); ++stateIndex)
    {
        const qcx::response::ExcitedState& state = states[stateIndex];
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

        // The canonical solver amplitudes: M = X for TDA, M = X + Y for RPA.
        // No per-state Frobenius normalization is applied here; the raw equal
        // average is invariant under rotations inside an exact degenerate
        // eigenspace and the spectra are normalized only after averaging.
        Eigen::MatrixXd amplitude = StateAmplitudeBlock(*expandedX, activeOccupied, virtuals) +
                                    StateAmplitudeBlock(expandedY, activeOccupied, virtuals);

        if (symmetryAvailable && !stateIrrepLabels.empty() && !stateIrrepLabels[stateIndex].empty())
        {
            const bool subgroupMatches = stateIrrepSubgroups.empty() ||
                                         stateIrrepSubgroups[stateIndex].empty() ||
                                         stateIrrepSubgroups[stateIndex] == labeler.subgroup;
            int stateRow = -1;

            if (subgroupMatches)
            {
                for (int row = 0; row < labeler.table->order; ++row)
                {
                    if (labeler.table->irrepLabels[static_cast<std::size_t>(row)] ==
                        stateIrrepLabels[stateIndex])
                    {
                        stateRow = row;
                        break;
                    }
                }
            }

            if (stateRow >= 0)
            {
                for (std::size_t occupied = 0; occupied < activeOccupied; ++occupied)
                {
                    for (std::size_t virtualColumn = 0; virtualColumn < virtuals; ++virtualColumn)
                    {
                        const int product =
                            labeler.product[static_cast<std::size_t>(occupiedRows[occupied])]
                                           [static_cast<std::size_t>(virtualRows[virtualColumn])];

                        if (product != stateRow)
                        {
                            amplitude(static_cast<Eigen::Index>(occupied),
                                      static_cast<Eigen::Index>(virtualColumn)) = 0.0;
                        }
                    }
                }
            }
        }

        occupiedDensity += amplitude * amplitude.transpose();
        virtualDensity += amplitude.transpose() * amplitude;
    }

    const double count = static_cast<double>(states.size());
    occupiedDensity /= count;
    virtualDensity /= count;

    double occupiedLeakage = 0.0;
    double virtualLeakage = 0.0;

    if (symmetryAvailable)
    {
        auto projectedOccupied =
            ProjectOntoOrbitalBlocks(occupiedDensity, occupiedRows, options, "occupied");

        if (!projectedOccupied.has_value())
        {
            return std::unexpected(projectedOccupied.error());
        }

        occupiedDensity = std::move(projectedOccupied->first);
        occupiedLeakage = projectedOccupied->second;

        auto projectedVirtual =
            ProjectOntoOrbitalBlocks(virtualDensity, virtualRows, options, "virtual");

        if (!projectedVirtual.has_value())
        {
            return std::unexpected(projectedVirtual.error());
        }

        virtualDensity = std::move(projectedVirtual->first);
        virtualLeakage = projectedVirtual->second;
    } else
    {
        const double occupiedNorm = occupiedDensity.norm();
        const double virtualNorm = virtualDensity.norm();

        if (!(occupiedNorm > 0.0) || !std::isfinite(occupiedNorm))
        {
            return std::unexpected(qcx::Refuse(
                refusal::kAveragedNtoEmpty,
                "averaged transition orbitals: the averaged occupied transition density is "
                "zero"));
        }

        if (!(virtualNorm > 0.0) || !std::isfinite(virtualNorm))
        {
            return std::unexpected(qcx::Refuse(
                refusal::kAveragedNtoEmpty,
                "averaged transition orbitals: the averaged virtual transition density is "
                "zero"));
        }
    }

    auto occupied = DiagonalizeOrbitalBlocks(occupiedDensity,
                                             occupiedAo,
                                             occupiedRows,
                                             labeler.table,
                                             symmetryAvailable,
                                             options.numericalWeightFloor);

    if (!occupied.has_value())
    {
        return std::unexpected(occupied.error());
    }

    auto virtualOrbitals = DiagonalizeOrbitalBlocks(virtualDensity,
                                                    virtualAo,
                                                    virtualRows,
                                                    labeler.table,
                                                    symmetryAvailable,
                                                    options.numericalWeightFloor);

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
    result.irrepSubgroup = symmetryAvailable ? labeler.subgroup : std::string{};
    result.occupiedSymmetryLeakage = occupiedLeakage;
    result.virtualSymmetryLeakage = virtualLeakage;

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

qcx::Result<void> CheckDegenerateGroupSelection(const ExcitedStatesResult& spectrum,
                                                std::span<const std::size_t> stateIndices,
                                                const StateAveragedNtoOptions& options) {
    if (!options.requireCompleteDegenerateGroups)
    {
        return {};
    }

    std::vector<bool> selected(spectrum.states.size(), false);

    for (const std::size_t index : stateIndices)
    {
        selected[index] = true;
    }

    for (const qcx::response::DegenerateRootGroup& group : spectrum.degenerateGroups)
    {
        if (group.rootCount == 0 || group.firstRoot >= spectrum.states.size() ||
            group.rootCount > spectrum.states.size() - group.firstRoot)
        {
            return std::unexpected(
                Invalid("averaged transition orbitals: a recorded degenerate group lies outside "
                        "the spectrum"));
        }

        std::size_t count = 0;

        for (std::size_t member = group.firstRoot; member < group.firstRoot + group.rootCount;
             ++member)
        {
            if (selected[member])
            {
                ++count;
            }
        }

        if (count != 0 && count != group.rootCount)
        {
            std::ostringstream message;
            message << "averaged transition orbitals: the selected states contain " << count
                    << " of the " << group.rootCount << " members of the degenerate group starting "
                    << "at root " << group.firstRoot
                    << "; a complete degenerate group is required for an invariant average";
            return std::unexpected(
                qcx::Refuse(refusal::kAveragedNtoIncompleteGroup, message.str()));
        }
    }

    return {};
}

qcx::Result<std::vector<std::size_t>> ValidateStateSelection(
    const ExcitedStatesResult& spectrum, std::span<const std::size_t> stateIndices) {
    std::vector<bool> seen(spectrum.states.size(), false);

    for (const std::size_t index : stateIndices)
    {
        if (index >= spectrum.states.size())
        {
            return std::unexpected(
                Invalid("averaged transition orbitals: a selected state index lies outside the "
                        "spectrum"));
        }

        if (seen[index])
        {
            return std::unexpected(
                Invalid("averaged transition orbitals: a state index is selected more than once"));
        }

        seen[index] = true;
    }

    return std::vector<std::size_t>(stateIndices.begin(), stateIndices.end());
}

qcx::Result<AveragedTransitionOrbitals> AverageSelectedStates(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const ExcitedStatesResult& spectrum,
    std::span<const std::size_t> stateIndices,
    const StateAveragedNtoOptions& options) {
    auto checked = CheckDegenerateGroupSelection(spectrum, stateIndices, options);

    if (!checked.has_value())
    {
        return std::unexpected(checked.error());
    }

    if (stateIndices.empty())
    {
        return std::unexpected(
            Invalid("averaged transition orbitals: at least one state is required"));
    }

    std::vector<qcx::response::ExcitedState> states;
    std::vector<std::string> labels;
    std::vector<std::string> subgroups;
    states.reserve(stateIndices.size());
    labels.reserve(stateIndices.size());
    subgroups.reserve(stateIndices.size());

    for (const std::size_t index : stateIndices)
    {
        const ExcitedStateRecord& record = spectrum.states[index];
        qcx::response::ExcitedState state;
        state.energy = record.energy;
        state.x = record.x;
        state.y = record.y;
        state.residual = record.residual;
        state.degenerateGroupId = record.degenerateGroupId;
        state.completedByDegeneracy = record.completedByDegeneracy;
        states.push_back(std::move(state));
        labels.push_back(record.irrepLabel);
        subgroups.push_back(record.irrepSubgroup);
    }

    return AverageTransitionOrbitalsSpin(
        molecule, basisSet, reference, spectrum.space, states, labels, subgroups, options);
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
    std::span<const qcx::response::ExcitedState> states,
    const StateAveragedNtoOptions& options) {
    return AverageTransitionOrbitalsSpin(molecule,
                                         basisSet,
                                         reference,
                                         space,
                                         states,
                                         std::span<const std::string>{},
                                         std::span<const std::string>{},
                                         options);
}

qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const ExcitedStatesResult& spectrum,
    const StateAveragedNtoOptions& options) {
    std::vector<std::size_t> indices(spectrum.states.size());

    for (std::size_t index = 0; index < indices.size(); ++index)
    {
        indices[index] = index;
    }

    return AverageSelectedStates(molecule, basisSet, reference, spectrum, indices, options);
}

qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::SpinGradientReference& reference,
    const ExcitedStatesResult& spectrum,
    std::span<const std::size_t> stateIndices,
    const StateAveragedNtoOptions& options) {
    auto checked = ValidateStateSelection(spectrum, stateIndices);

    if (!checked.has_value())
    {
        return std::unexpected(checked.error());
    }

    return AverageSelectedStates(molecule, basisSet, reference, spectrum, *checked, options);
}

qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const qcx::response::RotationSpace& space,
    std::span<const qcx::response::ExcitedState> states,
    const StateAveragedNtoOptions& options) {
    return AverageTransitionOrbitals(
        molecule, basisSet, qcx::scf::ToSpinGradientReference(reference), space, states, options);
}

qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const ExcitedStatesResult& spectrum,
    const StateAveragedNtoOptions& options) {
    return AverageTransitionOrbitals(
        molecule, basisSet, qcx::scf::ToSpinGradientReference(reference), spectrum, options);
}

qcx::Result<AveragedTransitionOrbitals> AverageTransitionOrbitals(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::scf::ScfGradientReference& reference,
    const ExcitedStatesResult& spectrum,
    std::span<const std::size_t> stateIndices,
    const StateAveragedNtoOptions& options) {
    return AverageTransitionOrbitals(molecule,
                                     basisSet,
                                     qcx::scf::ToSpinGradientReference(reference),
                                     spectrum,
                                     stateIndices,
                                     options);
}

} // namespace qcx::properties
