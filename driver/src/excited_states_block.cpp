#include "internal/excited_states_block.hpp"

#include "internal/ks_composition.hpp"
#include "qcx/properties/excited_gradient.hpp"
#include "qcx/properties/excited_states.hpp"
#include "qcx/properties/spin_flip_states.hpp"
#include "qcx/response/refusals.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <string>
#include <utility>
#include <vector>

namespace qcx::driver::internal {

namespace {

/// Electronvolts per Hartree, CODATA 2018.
constexpr double kElectronvoltsPerHartree = 27.211386245988;

/// The residual gates of a run without and with a gradient, Hartree.
constexpr double kStateResidual = 1e-6;
constexpr double kGradientResidual = 1e-8;

/// The state solver stops a state on its energy change as well; this keeps
/// that test behind the residual's.
constexpr double kEnergyChange = 1e-9;

std::vector<double> ToVector(const Eigen::VectorXd& values) {
    return {values.data(), values.data() + values.size()};
}

std::vector<double> ToVector(const Eigen::Vector3d& values) {
    return {values.x(), values.y(), values.z()};
}

// The record counts orbitals from 1 and the virtual ones after the occupied
// ones of their spin.
qcx::io::RunExcitedPair ToPair(const qcx::response::DominantPair& pair,
                               qcx::io::ExcitedCoupling coupling,
                               const qcx::scf::SpinGradientReference& reference) {
    qcx::io::RunExcitedPair record;
    std::size_t occupied = reference.numAlpha;

    if (coupling == qcx::io::ExcitedCoupling::kSpinFlip)
    {
        record.spin = "alpha_to_beta";
        occupied = reference.numBeta;
    } else if (coupling != qcx::io::ExcitedCoupling::kUnrestricted)
    {
        record.spin = "spatial";
    } else if (pair.spin == 0)
    {
        record.spin = "alpha";
    } else
    {
        record.spin = "beta";
        occupied = reference.numBeta;
    }

    record.occupied = pair.occupied + 1;
    record.virtualOrbital = occupied + pair.virtualIndex + 1;
    record.weight = pair.weight;
    return record;
}

qcx::io::RunResponseWork RecordWork(const qcx::properties::ResponseRouteRecord& route,
                                    const ResponseSetup& setup) {
    qcx::io::RunResponseWork record;
    record.coulomb = std::string(qcx::response::ToString(route.coulomb));
    record.exchange = std::string(qcx::response::ToString(route.exchange));
    record.store = std::string(qcx::io::ToString(setup.plan.store.value));
    record.batch = setup.plan.batch.value;
    record.resumedIterations = route.resumedIterations;
    record.coulombDensities = route.builderWork.coulombDensities;
    record.exchangeDensities = route.builderWork.exchangeDensities;
    record.quartets = route.builderWork.quartets;
    record.fittedElements = route.builderWork.fittedElements;
    record.gridPotentialBlocks = route.builderWork.gridPotentialBlocks;
    record.coulombSeconds = route.builderWork.coulombSeconds;
    record.exchangeSeconds = route.builderWork.exchangeSeconds;
    record.vectorsWritten = route.storage.vectorsWritten;
    record.vectorsRead = route.storage.vectorsRead;
    record.bytesWritten = route.storage.bytesWritten;
    record.bytesRead = route.storage.bytesRead;
    record.peakMemoryBytes = route.storage.peakMemoryBytes;
    record.peakDiskBytes = route.storage.peakDiskBytes;
    record.checkpoints = route.storage.checkpoints;
    return record;
}

qcx::Result<qcx::io::RunExcitedStates> SpinFlipBlock(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basis,
    const qcx::scf::SpinGradientReference& reference,
    const qcx::io::RunInput& input,
    const std::optional<qcx::properties::TotalGradientXcOptions>& xc,
    const ResponseSetup& setup,
    double totalEnergy) {
    const qcx::response::ExcitationOptions solver =
        ExcitedSolverOptions(*input.excitedStates, qcx::io::ExcitedCoupling::kSpinFlip);
    qcx::properties::SpinFlipOptions options;
    options.eri.accuracy = input.method.accuracy;
    options.xc = xc;
    options.roots = solver.roots;
    options.residualTolerance = solver.residualTolerance;
    options.energyTolerance = solver.energyTolerance;
    options.route = setup.Route();
    auto spectrum = qcx::properties::ComputeSpinFlipStates(molecule, basis, reference, options);

    if (!spectrum.has_value())
    {
        return std::unexpected(qcx::WithContext(spectrum.error(), "excited_states: "));
    }

    qcx::io::RunExcitedStates block;
    block.iterations = spectrum->iterations;
    block.builderCalls = spectrum->builderCalls;
    block.densities = spectrum->densities;
    block.stationarityResidual = spectrum->stationarityResidual;
    block.response = RecordWork(spectrum->route, setup);

    for (const qcx::properties::SpinFlipState& state : spectrum->states)
    {
        qcx::io::RunExcitedState record;
        record.state = block.states.size() + 1;
        record.energyHartree = state.energy;
        record.energyEv = state.energy * kElectronvoltsPerHartree;
        record.totalEnergyHartree = totalEnergy + state.energy;
        record.relativeEnergyHartree = state.relativeEnergy;
        record.residual = state.residual;
        record.oscillatorStrength = state.oscillatorStrength;
        record.transitionDipole = ToVector(state.transitionDipole);
        record.spinSquared = state.spinSquared;
        record.multiplicity = state.multiplicity;
        record.irrep = state.irrepLabel;
        record.irrepGroup = state.irrepSubgroup;
        record.ntoWeights = state.nto.weights;

        for (const qcx::response::DominantPair& pair : state.dominantPairs)
        {
            record.pairs.push_back(ToPair(pair, qcx::io::ExcitedCoupling::kSpinFlip, reference));
        }

        block.states.push_back(std::move(record));
    }

    return block;
}

qcx::Result<qcx::io::RunExcitedGradient> GradientBlock(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basis,
    const qcx::scf::SpinGradientReference& reference,
    const qcx::properties::ExcitedStatesResult& spectrum,
    const qcx::io::RunInput& input,
    const std::optional<qcx::properties::TotalGradientXcOptions>& xc,
    const std::optional<qcx::dispersion::ResolvedDispersion>& dispersion) {
    const auto state = static_cast<std::size_t>(*input.excitedStates->gradientRoot);

    if (state > spectrum.states.size())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "the basis set gives " +
                                              std::to_string(spectrum.states.size()) +
                                              " states, fewer than " + std::to_string(state)});
    }

    qcx::properties::ExcitedGradientOptions options;
    options.ground.eri.accuracy = input.method.accuracy;
    options.ground.xc = xc;
    options.ground.dispersion = dispersion;
    auto gradient = qcx::properties::ComputeExcitedStateGradient(
        molecule, basis, reference, spectrum, state - 1, options);

    if (!gradient.has_value())
    {
        return std::unexpected(gradient.error());
    }

    qcx::io::RunExcitedGradient record;
    record.state = state;
    record.totalEnergyHartree = gradient->totalEnergy;
    record.gradient = ToVector(gradient->gradient);
    record.groundGradient = ToVector(gradient->groundGradient);
    record.excitationGradient = ToVector(gradient->excitationGradient);
    record.dipole = ToVector(gradient->relaxedDipole);
    record.unrelaxedDipole = ToVector(gradient->unrelaxedDipole);
    record.reconstructedEnergyHartree = gradient->reconstructedEnergy;
    record.lagrangianAsymmetry = gradient->lagrangianAsymmetry;
    record.zVectorIterations = gradient->zVectorIterations;
    record.zVectorResidual = gradient->zVectorResidual;
    return record;
}

} // namespace

qcx::response::SpinCoupling CouplingOf(qcx::io::ExcitedCoupling coupling) noexcept {
    switch (coupling)
    {
    case qcx::io::ExcitedCoupling::kSinglet:
        return qcx::response::SpinCoupling::kSinglet;
    case qcx::io::ExcitedCoupling::kTriplet:
        return qcx::response::SpinCoupling::kTriplet;
    case qcx::io::ExcitedCoupling::kUnrestricted:
        return qcx::response::SpinCoupling::kUnrestricted;
    case qcx::io::ExcitedCoupling::kSpinFlip:
        return qcx::response::SpinCoupling::kSpinFlip;
    }

    return qcx::response::SpinCoupling::kSinglet;
}

qcx::response::ExcitationOptions ExcitedSolverOptions(const qcx::io::RunExcitedStatesInput& request,
                                                      qcx::io::ExcitedCoupling coupling) {
    qcx::response::ExcitationOptions options;

    // The gradient compares its state with the next one, so that is calculated
    // too.
    const int needed = request.gradientRoot.has_value() ? *request.gradientRoot + 1 : 1;
    options.roots = static_cast<std::size_t>(std::max(request.roots, needed));
    options.residualTolerance = request.residualTolerance.value_or(
        request.gradientRoot.has_value() ? kGradientResidual : kStateResidual);
    options.energyTolerance = std::min(options.energyTolerance, kEnergyChange);
    options.signedRoots = coupling == qcx::io::ExcitedCoupling::kSpinFlip;
    return options;
}

qcx::Result<void> CheckExcitedStatesRequest(const qcx::io::RunInput& input) {
    if (!input.method.functional.has_value())
    {
        return {};
    }

    auto functional = ResolveKsFunctional(*input.method.functional);

    if (!functional.has_value())
    {
        return std::unexpected(functional.error());
    }

    const qcx::io::ExcitedCoupling coupling =
        qcx::io::ResolveExcitedCoupling(*input.excitedStates, input.method.method);

    if (coupling == qcx::io::ExcitedCoupling::kSpinFlip && functional->exchange.fullRange == 0.0 &&
        functional->exchange.longRange == 0.0)
    {
        return std::unexpected(qcx::Refuse(
            qcx::response::refusal::kSpinFlipPureFunctional,
            "excited_states.coupling: spin_flip couples the orbital pairs by exact exchange only, "
            "and " +
                *input.method.functional + " has none"));
    }

    if (input.excitedStates->gradientRoot.has_value())
    {
        auto served = qcx::properties::CheckExcitedGradientFunctional(functional->name);

        if (!served.has_value())
        {
            return std::unexpected(
                qcx::WithContext(served.error(), "excited_states.gradient_root: "));
        }
    }

    return {};
}

qcx::Result<qcx::io::RunExcitedStates> BuildExcitedStatesBlock(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basis,
    const qcx::scf::SpinGradientReference& reference,
    const qcx::io::RunInput& input,
    const std::optional<qcx::properties::TotalGradientXcOptions>& xc,
    const std::optional<qcx::dispersion::ResolvedDispersion>& dispersion,
    const ResponseSetup& setup,
    double totalEnergy) {
    const qcx::io::RunExcitedStatesInput& request = *input.excitedStates;
    const qcx::io::ExcitedCoupling coupling =
        qcx::io::ResolveExcitedCoupling(request, input.method.method);
    const qcx::io::ExcitedMethod method = qcx::io::ResolveExcitedMethod(request, coupling);
    const qcx::response::ExcitationOptions solver = ExcitedSolverOptions(request, coupling);
    qcx::io::RunExcitedStates block;

    if (coupling == qcx::io::ExcitedCoupling::kSpinFlip)
    {
        auto flipped = SpinFlipBlock(molecule, basis, reference, input, xc, setup, totalEnergy);

        if (!flipped.has_value())
        {
            return flipped;
        }

        block = std::move(*flipped);
    } else
    {
        qcx::properties::ExcitedStatesOptions options;
        options.eri.accuracy = input.method.accuracy;
        options.xc = xc;
        options.method = method == qcx::io::ExcitedMethod::kRpa
                             ? qcx::response::ExcitationMethod::kRpa
                             : qcx::response::ExcitationMethod::kTda;
        options.residualTolerance = solver.residualTolerance;
        options.energyTolerance = solver.energyTolerance;
        options.roots = solver.roots;
        options.route = setup.Route();
        auto spectrum = qcx::properties::ComputeExcitedStates(
            molecule, basis, reference, CouplingOf(coupling), options);

        if (!spectrum.has_value())
        {
            return std::unexpected(qcx::WithContext(spectrum.error(), "excited_states: "));
        }

        block.iterations = spectrum->iterations;
        block.builderCalls = spectrum->builderCalls;
        block.densities = spectrum->densities;
        block.kernelCalls = spectrum->kernelCalls;
        block.gridPasses = spectrum->gridPasses;
        block.stationarityResidual = spectrum->stationarityResidual;
        block.response = RecordWork(spectrum->route, setup);

        for (const qcx::properties::ExcitedStateRecord& state : spectrum->states)
        {
            qcx::io::RunExcitedState record;
            record.state = block.states.size() + 1;
            record.energyHartree = state.energy;
            record.energyEv = state.energy * kElectronvoltsPerHartree;
            record.totalEnergyHartree = totalEnergy + state.energy;
            record.residual = state.residual;
            record.oscillatorStrength = state.transition.oscillatorStrengthLength;
            record.oscillatorStrengthVelocity = state.transition.oscillatorStrengthVelocity;
            record.transitionDipole = ToVector(state.transition.lengthDipole);

            if (state.transition.spinSquaredComputed)
            {
                record.spinSquared = state.transition.spinSquared;
            }

            if (coupling != qcx::io::ExcitedCoupling::kUnrestricted)
            {
                record.multiplicity = coupling == qcx::io::ExcitedCoupling::kSinglet ? 1 : 3;
            }

            record.irrep = state.irrepLabel;
            record.irrepGroup = state.irrepSubgroup;
            record.ntoWeights = state.transition.nto.weights;

            for (const qcx::response::DominantPair& pair : state.transition.dominantPairs)
            {
                record.pairs.push_back(ToPair(pair, coupling, reference));
            }

            block.states.push_back(std::move(record));
        }

        if (request.gradientRoot.has_value())
        {
            auto gradient =
                GradientBlock(molecule, basis, reference, *spectrum, input, xc, dispersion);

            if (!gradient.has_value())
            {
                return std::unexpected(
                    qcx::WithContext(gradient.error(), "excited_states.gradient_root: "));
            }

            block.gradient = std::move(*gradient);
        }
    }

    block.coupling = std::string(qcx::io::ToString(coupling));
    block.method = std::string(qcx::io::ToString(method));
    block.referenceKind = std::string(qcx::scf::SpinReferenceKindName(reference.kind));
    block.residualTolerance = solver.residualTolerance;
    return block;
}

} // namespace qcx::driver::internal
