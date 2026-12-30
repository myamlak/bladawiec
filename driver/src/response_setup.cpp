#include "internal/response_setup.hpp"

#include "internal/excited_states_block.hpp"
#include "qcx/molecule/molecule.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>

namespace qcx::driver::internal {

namespace {

constexpr double kBytesPerGiB = 1073741824.0;

template <typename T>
qcx::io::RunPlanAxis Axis(std::string name, std::string value, const PlanAxis<T>& axis) {
    return {std::move(name),
            std::move(value),
            std::string(ToString(axis.source)),
            axis.predictedSeconds};
}

} // namespace

qcx::properties::ResponseRouteOptions ResponseSetup::Route() const {
    qcx::properties::ResponseRouteOptions complete = route;
    complete.builder = builder;
    complete.builder->coulombAuxiliary =
        coulombAuxiliary.has_value() ? &*coulombAuxiliary : nullptr;

    // One basis for both halves means one three-index tensor.
    complete.builder->exchangeAuxiliary =
        exchangeAuxiliary.has_value() ? &*exchangeAuxiliary : nullptr;

    if (builder.coulomb == response::ResponseCoulomb::kRiJ && !coulombAuxiliary.has_value())
    {
        complete.builder->coulombAuxiliary = complete.builder->exchangeAuxiliary;
    }

    complete.builder->snkGrid = snkGrid.has_value() ? &*snkGrid : nullptr;
    return complete;
}

ResponseFamilies FamiliesOf(qcx::io::BuilderKind kind,
                            const FockBuildPlan* fockPlan,
                            qcx::integrals::ExchangeScreen screen) {
    ResponseFamilies families;
    const bool link = screen == qcx::integrals::ExchangeScreen::kLink;

    if (fockPlan != nullptr)
    {
        const std::string& coulomb = fockPlan->coulomb.provider;
        families.coulomb = coulomb == "ri_j_link" || coulomb == "ri_jk"
                               ? response::ResponseCoulomb::kRiJ
                           : coulomb == "qfmm" ? response::ResponseCoulomb::kQfmm
                                               : response::ResponseCoulomb::kDirect;

        if (fockPlan->exchange.has_value())
        {
            const std::string& exchange = fockPlan->exchange->provider;
            families.exchange = exchange == "ri_jk"  ? response::ResponseExchange::kRiK
                                : exchange == "sn_k" ? response::ResponseExchange::kSnK
                                : link               ? response::ResponseExchange::kLink
                                                     : response::ResponseExchange::kDirect;
        }

        return families;
    }

    families.exchange =
        link ? response::ResponseExchange::kLink : response::ResponseExchange::kDirect;

    switch (kind)
    {
    case qcx::io::BuilderKind::kDirect:
    case qcx::io::BuilderKind::kGpu:
    case qcx::io::BuilderKind::kGpuSplit:
        break;
    case qcx::io::BuilderKind::kRiJLink:
        families.coulomb = response::ResponseCoulomb::kRiJ;
        break;
    case qcx::io::BuilderKind::kRiJk:
        families.coulomb = response::ResponseCoulomb::kRiJ;
        families.exchange = response::ResponseExchange::kRiK;
        break;
    case qcx::io::BuilderKind::kQfmm:
        families.coulomb = response::ResponseCoulomb::kQfmm;
        break;
    }

    return families;
}

ResponsePlanRequest MakeResponsePlanRequest(const qcx::io::RunInput& input,
                                            const qcx::molecule::Molecule& molecule,
                                            std::size_t basisFunctions,
                                            const ResponseFamilies& families,
                                            bool exactExchange,
                                            const qcx::integrals::PlanCounts& counts) {
    const qcx::io::RunExcitedStatesInput& excited = *input.excitedStates;
    const qcx::io::ExcitedCoupling coupling =
        qcx::io::ResolveExcitedCoupling(excited, input.method.method);
    const auto electrons = static_cast<std::size_t>(molecule.ElectronCount());
    const auto unpaired = static_cast<std::size_t>(molecule.Multiplicity() - 1);
    const std::size_t alpha = std::min(basisFunctions, (electrons + unpaired) / 2);
    const std::size_t beta = std::min(basisFunctions, (electrons - unpaired) / 2);
    ResponsePlanRequest request;
    request.basisFunctions = basisFunctions;
    request.method =
        qcx::io::ResolveExcitedMethod(excited, coupling) == qcx::io::ExcitedMethod::kRpa
            ? response::ExcitationMethod::kRpa
            : response::ExcitationMethod::kTda;
    request.coupling = CouplingOf(coupling);

    switch (coupling)
    {
    case qcx::io::ExcitedCoupling::kSinglet:
    case qcx::io::ExcitedCoupling::kTriplet:
        request.dimension = alpha * (basisFunctions - alpha);
        break;
    case qcx::io::ExcitedCoupling::kUnrestricted:
        request.dimension = alpha * (basisFunctions - alpha) + beta * (basisFunctions - beta);
        break;
    case qcx::io::ExcitedCoupling::kSpinFlip:
        request.dimension = alpha * (basisFunctions - beta);
        break;
    }

    request.solver = ExcitedSolverOptions(excited, coupling);
    request.exactExchange = exactExchange;
    request.coulomb = families.coulomb;
    request.exchange = families.exchange;
    request.store = excited.store;
    request.diskAvailable = !excited.storeDirectory.empty();
    request.counts = counts;
    request.accuracy = input.method.accuracy;

    if (excited.batch.has_value())
    {
        request.batch = static_cast<std::size_t>(*excited.batch);
    }

    if (input.resources.memoryCapGiB > 0.0)
    {
        request.memoryBudgetBytes =
            static_cast<std::uint64_t>(input.resources.memoryCapGiB * kBytesPerGiB);
    }

    if (excited.diskLimitGiB > 0.0)
    {
        request.diskBudgetBytes = static_cast<std::uint64_t>(excited.diskLimitGiB * kBytesPerGiB);
    }

    return request;
}

qcx::io::RunPlanResponse RecordResponsePlan(const ResponsePlan& plan) {
    qcx::io::RunPlanResponse record;
    record.axes = {
        Axis("coulomb", std::string(response::ToString(plan.coulomb.value)), plan.coulomb),
        Axis("exchange", std::string(response::ToString(plan.exchange.value)), plan.exchange),
        Axis("store", std::string(qcx::io::ToString(plan.store.value)), plan.store),
        Axis("batch", std::to_string(plan.batch.value), plan.batch)};
    record.dimension = plan.dimension;
    record.densitiesPerVector = plan.densitiesPerVector;
    record.vectorsPerIteration = plan.vectorsPerIteration;
    record.calibration = plan.calibration;
    record.nIter = plan.nIter;
    record.log = plan.log;

    for (const ResponsePlanCandidate& candidate : plan.candidates)
    {
        record.candidates.push_back({std::string(qcx::io::ToString(candidate.store)),
                                     candidate.batch,
                                     candidate.memoryBytes,
                                     candidate.diskBytes,
                                     candidate.builderCalls,
                                     candidate.readBytesPerIteration,
                                     candidate.writtenBytesPerIteration,
                                     candidate.fits,
                                     candidate.predictedSeconds});
    }

    return record;
}

} // namespace qcx::driver::internal
