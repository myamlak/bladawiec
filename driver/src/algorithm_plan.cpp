// The algorithm plan (algorithm_plan.hpp): the fallback ladder, the
// deterministic planning-pass counts, the admissibility hook and the budget
// refusal. No calibration is installed in this tree, so every plan resolves
// by the fallback ladder and claims no prediction.

#include "qcx/driver/algorithm_plan.hpp"

#include "qcx/driver/refusals.hpp"

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace qcx::driver {
namespace {

// The exchange screen's fallback value: the direct builder's quartet screen.
constexpr std::size_t kDefaultResponseBatch = 32;

// The fixed axis order the plan record lists its axes in.
std::string PlanLabel(const AlgorithmPlan& plan) {
    return std::string(ToString(plan.coulomb.value)) + "/" +
           std::string(ToString(plan.exchange.value)) + "/" +
           std::string(ToString(plan.exchangeScreen.value));
}

// The capability table: whether a provider pair can serve the requested
// properties. It is the same table the driver's gradient route states
// (properties.total_gradient: direct, ri_j_link and ri_jk have routes; qfmm
// and the device builders have none) and the frequencies rule (RI-K is not
// admissible for a frequency run; only the exact direct plan is admitted for
// a Hessian or response request in v1).
struct CapabilityVerdict {
    bool admissible = true;
    std::string reason;
};

CapabilityVerdict CheckCapabilities(const PlanRequest& request,
                                    CoulombBuilder coulomb,
                                    ExchangeBuilder exchange) {
    const bool exactDirect =
        coulomb == CoulombBuilder::kDirect && exchange == ExchangeBuilder::kDirect;

    if (request.hessianRequested || request.responseRequested)
    {
        if (!exactDirect)
        {
            return CapabilityVerdict{
                false, "a Hessian or response request requires the exact direct plan"};
        }
    }

    if (request.gradientRequested && coulomb == CoulombBuilder::kQfmm)
    {
        return CapabilityVerdict{false,
                                 "the qfmm family has no gradient route; the exact direct, "
                                 "ri_j_link and ri_jk plans have one"};
    }

    return CapabilityVerdict{};
}

// The accuracy-admissibility hook: an approximate builder (RI-J, QFMM) is
// admissible at a preset only where its recorded error budget fits that
// preset. The measured budgets land with the calibration record; until then
// every preset admits the exact direct plan and the fitted plans the ladder
// already wires. A future narrowing lands here, ahead of the cost ranking.
bool AccuracyAdmissible(qcx::integrals::AccuracyPreset preset, CoulombBuilder coulomb) noexcept {
    (void)preset;
    (void)coulomb;
    return true;
}

// Maps a resolved builder selection onto the plan's builder axes. With
// \p setSources true (the plan resolution) the axes' sources are set; a
// later sync keeps the sources already recorded.
void SetBuilderAxes(AlgorithmPlan& plan,
                    const ResolvedBuilderSelection& resolved,
                    const qcx::io::RunInput& input,
                    bool setSources) {
    const PlanSource builderSource = (resolved.explicitBuilder || input.method.leanDirect)
                                         ? PlanSource::kUser
                                         : PlanSource::kFallback;

    if (setSources)
    {
        plan.coulomb.source = builderSource;
        plan.exchange.source = builderSource;
    }

    plan.exchangeScreen.value = ExchangeScreen::kQuartet;

    switch (resolved.kind)
    {
    case qcx::io::BuilderKind::kDirect:
        plan.coulomb.value = CoulombBuilder::kDirect;
        plan.exchange.value = ExchangeBuilder::kDirect;
        plan.integralStore.value =
            resolved.leanMember ? qcx::io::StorageTier::kLean : qcx::io::StorageTier::kInMemory;
        plan.device.value = qcx::io::ExecutionBackend::kCpu;
        break;
    case qcx::io::BuilderKind::kRiJLink:
        plan.coulomb.value = CoulombBuilder::kRiJ;
        plan.exchange.value = ExchangeBuilder::kDirect;
        plan.integralStore.value = input.method.riTensorMode == qcx::io::RiTensorMode::kDisk ||
                                           input.diagnostics.forceDiskRi
                                       ? qcx::io::StorageTier::kDisk
                                       : qcx::io::StorageTier::kInMemory;
        plan.device.value = qcx::io::ExecutionBackend::kCpu;
        break;
    case qcx::io::BuilderKind::kRiJk:
        plan.coulomb.value = CoulombBuilder::kRiJ;
        plan.exchange.value = ExchangeBuilder::kRiJk;
        plan.integralStore.value = qcx::io::StorageTier::kInMemory;
        plan.device.value = qcx::io::ExecutionBackend::kCpu;
        break;
    case qcx::io::BuilderKind::kQfmm:
        plan.coulomb.value = CoulombBuilder::kQfmm;
        plan.exchange.value = ExchangeBuilder::kDirect;
        plan.integralStore.value = qcx::io::StorageTier::kInMemory;
        plan.device.value = qcx::io::ExecutionBackend::kCpu;
        break;
    case qcx::io::BuilderKind::kGpu:
        plan.coulomb.value = CoulombBuilder::kDirect;
        plan.exchange.value = ExchangeBuilder::kDirect;
        plan.integralStore.value = qcx::io::StorageTier::kInMemory;
        plan.device.value = qcx::io::ExecutionBackend::kGpu;
        break;
    case qcx::io::BuilderKind::kGpuSplit:
        plan.coulomb.value = CoulombBuilder::kDirect;
        plan.exchange.value = ExchangeBuilder::kDirect;
        plan.integralStore.value = qcx::io::StorageTier::kInMemory;
        plan.device.value = qcx::io::ExecutionBackend::kGpuSplit;
        break;
    }
}

} // namespace

std::string_view ToString(PlanSource source) noexcept {
    switch (source)
    {
    case PlanSource::kUser:
        return "user";
    case PlanSource::kPreset:
        return "preset";
    case PlanSource::kModel:
        return "model";
    case PlanSource::kFallback:
        return "fallback";
    }

    return "fallback";
}

std::string_view ToString(CoulombBuilder builder) noexcept {
    switch (builder)
    {
    case CoulombBuilder::kDirect:
        return "direct";
    case CoulombBuilder::kRiJ:
        return "ri_j";
    case CoulombBuilder::kQfmm:
        return "qfmm";
    }

    return "direct";
}

std::string_view ToString(ExchangeBuilder builder) noexcept {
    switch (builder)
    {
    case ExchangeBuilder::kDirect:
        return "direct";
    case ExchangeBuilder::kRiJk:
        return "ri_jk";
    }

    return "direct";
}

std::string_view ToString(ExchangeScreen screen) noexcept {
    switch (screen)
    {
    case ExchangeScreen::kQuartet:
        return "quartet";
    case ExchangeScreen::kLink:
        return "link";
    }

    return "quartet";
}

std::string_view PlanSourceWord(const AlgorithmPlan& plan) noexcept {
    bool hasModel = false;

    for (const PlanSource source : {plan.coulomb.source,
                                    plan.exchange.source,
                                    plan.exchangeScreen.source,
                                    plan.integralStore.source,
                                    plan.responseStore.source,
                                    plan.device.source,
                                    plan.responseBatch.source})
    {
        if (source == PlanSource::kModel)
        {
            hasModel = true;
            break;
        }
    }

    if (!hasModel)
    {
        return "fallback";
    }

    const bool hasFixed =
        plan.coulomb.source == PlanSource::kUser || plan.coulomb.source == PlanSource::kPreset ||
        plan.exchange.source == PlanSource::kUser || plan.exchange.source == PlanSource::kPreset ||
        plan.exchangeScreen.source == PlanSource::kUser ||
        plan.exchangeScreen.source == PlanSource::kPreset ||
        plan.integralStore.source == PlanSource::kUser ||
        plan.integralStore.source == PlanSource::kPreset ||
        plan.responseStore.source == PlanSource::kUser ||
        plan.responseStore.source == PlanSource::kPreset ||
        plan.device.source == PlanSource::kUser || plan.device.source == PlanSource::kPreset ||
        plan.responseBatch.source == PlanSource::kUser ||
        plan.responseBatch.source == PlanSource::kPreset;
    return hasFixed ? "mixed" : "model";
}

qcx::Result<AlgorithmPlan> ResolvePlan(const PlanRequest& request,
                                       const CalibrationRecord* calibration) {
    // The fallback ladder's policy, unchanged: the same resolution the
    // driver wired before the plan existed (explicit requests honoured, the
    // size ladder on the auto path, demotions disclosed). One call site of
    // the policy, not two.
    auto resolved = ResolveBuilderSelection(request.resolution);

    if (!resolved.has_value())
    {
        return std::unexpected(resolved.error());
    }

    const qcx::io::RunInput& input = request.resolution.input;
    const bool explicitBuilder = resolved->explicitBuilder || input.method.leanDirect;

    AlgorithmPlan plan;
    plan.resolved = *resolved;
    plan.calibration = std::nullopt;
    plan.estimatedSeconds = std::nullopt;
    plan.nIter = std::nullopt;
    plan.crossoverIterations = std::nullopt;

    const PlanSource builderSource = explicitBuilder ? PlanSource::kUser : PlanSource::kFallback;
    plan.coulomb.source = builderSource;
    plan.exchange.source = builderSource;
    plan.exchangeScreen.value = ExchangeScreen::kQuartet;
    plan.exchangeScreen.source = PlanSource::kFallback;
    plan.responseStore.value = qcx::io::StorageTier::kInMemory;
    plan.responseStore.source = PlanSource::kFallback;
    plan.responseBatch.value = kDefaultResponseBatch;
    plan.responseBatch.source = PlanSource::kFallback;

    const bool explicitDevice =
        input.builder.executionBackend.has_value() || input.builder.device.has_value();
    plan.device.source = explicitDevice ? PlanSource::kUser : PlanSource::kFallback;
    const bool explicitStore = input.builder.storageTier.has_value() ||
                               input.method.riTensorMode == qcx::io::RiTensorMode::kDisk ||
                               input.diagnostics.forceDiskRi;
    plan.integralStore.source = explicitStore ? PlanSource::kUser : PlanSource::kFallback;

    switch (resolved->kind)
    {
    case qcx::io::BuilderKind::kDirect:
        plan.coulomb.value = CoulombBuilder::kDirect;
        plan.exchange.value = ExchangeBuilder::kDirect;
        plan.integralStore.value =
            resolved->leanMember ? qcx::io::StorageTier::kLean : qcx::io::StorageTier::kInMemory;
        plan.device.value = qcx::io::ExecutionBackend::kCpu;
        break;
    case qcx::io::BuilderKind::kRiJLink:
        plan.coulomb.value = CoulombBuilder::kRiJ;
        plan.exchange.value = ExchangeBuilder::kDirect;
        plan.integralStore.value = input.method.riTensorMode == qcx::io::RiTensorMode::kDisk ||
                                           input.diagnostics.forceDiskRi
                                       ? qcx::io::StorageTier::kDisk
                                       : qcx::io::StorageTier::kInMemory;
        plan.device.value = qcx::io::ExecutionBackend::kCpu;
        break;
    case qcx::io::BuilderKind::kRiJk:
        plan.coulomb.value = CoulombBuilder::kRiJ;
        plan.exchange.value = ExchangeBuilder::kRiJk;
        plan.integralStore.value = qcx::io::StorageTier::kInMemory;
        plan.device.value = qcx::io::ExecutionBackend::kCpu;
        break;
    case qcx::io::BuilderKind::kQfmm:
        plan.coulomb.value = CoulombBuilder::kQfmm;
        plan.exchange.value = ExchangeBuilder::kDirect;
        plan.integralStore.value = qcx::io::StorageTier::kInMemory;
        plan.device.value = qcx::io::ExecutionBackend::kCpu;
        break;
    case qcx::io::BuilderKind::kGpu:
        plan.coulomb.value = CoulombBuilder::kDirect;
        plan.exchange.value = ExchangeBuilder::kDirect;
        plan.integralStore.value = qcx::io::StorageTier::kInMemory;
        plan.device.value = qcx::io::ExecutionBackend::kGpu;
        break;
    case qcx::io::BuilderKind::kGpuSplit:
        plan.coulomb.value = CoulombBuilder::kDirect;
        plan.exchange.value = ExchangeBuilder::kDirect;
        plan.integralStore.value = qcx::io::StorageTier::kInMemory;
        plan.device.value = qcx::io::ExecutionBackend::kGpuSplit;
        break;
    }

    // Admissibility ahead of any cost: an explicit choice that cannot serve
    // the request is refused by name, never demoted, and names the
    // alternative. (The ladder's own demotion of an unwireable tier keeps
    // running inside ResolveBuilderSelection and is disclosed in its
    // warning.)
    const CapabilityVerdict verdict =
        CheckCapabilities(request, plan.coulomb.value, plan.exchange.value);

    if (!verdict.admissible && explicitBuilder)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kPlanExplicitInadmissible,
            "plan: the explicit builder choice cannot serve this run: " + verdict.reason +
                "; remove the explicit builder choice so the size ladder or the model picks an "
                "admissible plan"));
    }

    if (!AccuracyAdmissible(request.accuracy, plan.coulomb.value) && explicitBuilder)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kPlanExplicitInadmissible,
            "plan: the explicit builder choice does not meet the requested accuracy preset; the "
            "exact direct plan does"));
    }

    // The deterministic planning pass: counts before the SCF, no timing.
    if (request.molecule != nullptr && request.basisSet != nullptr)
    {
        const auto merge = [&plan](const qcx::integrals::PlanCounts& counts) {
            plan.counts.pairs = counts.pairs;

            for (std::size_t i = 0; i < qcx::integrals::kPlanWorkBuckets; ++i)
            {
                plan.counts.wQ[i] += counts.wQ[i];
                plan.counts.w3c[i] += counts.w3c[i];
            }

            plan.counts.visits += counts.visits;
            plan.counts.farPairs += counts.farPairs;
            plan.counts.m2l += counts.m2l;
            plan.counts.storeBytes += counts.storeBytes;
        };

        if (plan.coulomb.value == CoulombBuilder::kRiJ && request.auxBasisSet != nullptr)
        {
            auto ri = qcx::integrals::CountRiWork(
                *request.molecule, *request.basisSet, *request.auxBasisSet, request.accuracy, true);

            if (!ri.has_value())
            {
                return std::unexpected(ri.error());
            }

            merge(*ri);
        }

        if (plan.coulomb.value == CoulombBuilder::kQfmm)
        {
            auto qfmm = qcx::integrals::CountQfmmWork(
                *request.molecule, *request.basisSet, request.accuracy);

            if (!qfmm.has_value())
            {
                return std::unexpected(qfmm.error());
            }

            merge(*qfmm);
        }

        // The exact direct screened work is charged for a direct Coulomb half
        // and for the direct exchange half of the ri_j_link family; the QFMM
        // Coulomb half already carries its near-field quartets in its own
        // count.
        const bool directPart = plan.coulomb.value == CoulombBuilder::kDirect ||
                                (plan.coulomb.value == CoulombBuilder::kRiJ &&
                                 plan.exchange.value == ExchangeBuilder::kDirect);

        if (directPart)
        {
            auto direct = qcx::integrals::CountDirectWork(
                *request.molecule, *request.basisSet, request.accuracy);

            if (!direct.has_value())
            {
                return std::unexpected(direct.error());
            }

            merge(*direct);
        }
    }

    // Budget admissibility on the counted bytes. The counted store is the
    // dense integral tensor of a fitted plan; an explicit or ladder plan whose
    // counted bytes exceed the budget refuses by name with the byte counts.
    if (plan.integralStore.value != qcx::io::StorageTier::kLean && plan.counts.storeBytes > 0)
    {
        const bool disk = plan.integralStore.value == qcx::io::StorageTier::kDisk;

        if (!disk && request.memoryBudgetBytes.has_value() &&
            plan.counts.storeBytes > *request.memoryBudgetBytes)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kPlanBudgetExceeded,
                "plan: the counted integral store (" + std::to_string(plan.counts.storeBytes) +
                    " bytes) exceeds the memory budget (" +
                    std::to_string(*request.memoryBudgetBytes) +
                    " bytes); free memory or store the tensor on disk"));
        }

        if (disk && request.diskBudgetBytes.has_value() &&
            plan.counts.storeBytes > *request.diskBudgetBytes)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kPlanBudgetExceeded,
                "plan: the counted integral store (" + std::to_string(plan.counts.storeBytes) +
                    " bytes) exceeds the disk budget (" + std::to_string(*request.diskBudgetBytes) +
                    " bytes)"));
        }
    }

    plan.log = "plan: " + PlanLabel(plan) +
               " integralStore=" + std::string(qcx::io::ToString(plan.integralStore.value)) +
               " device=" + std::string(qcx::io::ToString(plan.device.value)) +
               " by the size ladder (no calibration installed); no time prediction";

    if (calibration != nullptr)
    {
        plan.log += "; calibration record " + calibration->id +
                    " was not applied (the calibrated path is not installed)";
    }

    return plan;
}

void SyncPlanAxesWithSelection(AlgorithmPlan& plan,
                               const ResolvedBuilderSelection& selection,
                               const qcx::io::RunInput& input) {
    SetBuilderAxes(plan, selection, input, false);
    plan.log = "plan: " + PlanLabel(plan) +
               " integralStore=" + std::string(qcx::io::ToString(plan.integralStore.value)) +
               " device=" + std::string(qcx::io::ToString(plan.device.value)) +
               " by the size ladder (no calibration installed); no time prediction";
}

} // namespace qcx::driver
