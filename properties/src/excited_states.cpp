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
#include <cstddef>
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
        !(options.energyTolerance >= 0.0) || options.roots == 0 || options.maxIterations == 0 ||
        options.maxSubspace == 0)
    {
        return std::unexpected(
            Invalid("excited states: the stationarity gate, residual tolerance, iteration cap, "
                    "subspace cap and root count must be positive and the energy tolerance "
                    "non-negative"));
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
    auto solved = qcx::response::SolveExcitations(*paired, options.method, excitationOptions);

    if (!solved.has_value())
    {
        return std::unexpected(solved.error());
    }

    ExcitedStatesResult result;
    result.method = options.method;
    result.coupling = coupling;
    result.iterations = solved->iterations;
    result.guesses = solved->guesses;
    result.droppedVectors = solved->droppedVectors;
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

} // namespace qcx::properties
