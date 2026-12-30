#include "qcx/driver/response_plan.hpp"

#include "qcx/driver/refusals.hpp"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <utility>

namespace qcx::driver {

namespace {

// BuildJkMany takes 32 densities at most.
constexpr std::size_t kDensitiesPerCall = 32;

constexpr std::array<std::size_t, 6> kBatches{32, 16, 8, 4, 2, 1};

constexpr double kSecondsPerNanosecond = 1e-9;

std::uint64_t CeilDivide(std::uint64_t count, std::uint64_t size) noexcept {
    return (count + size - 1) / size;
}

std::string_view PresetWord(qcx::integrals::AccuracyPreset accuracy) noexcept {
    switch (accuracy)
    {
    case qcx::integrals::AccuracyPreset::kLoose:
        return "kLoose";
    case qcx::integrals::AccuracyPreset::kNormal:
        return "kNormal";
    case qcx::integrals::AccuracyPreset::kTight:
        return "kTight";
    }

    return "kNormal";
}

std::string_view MethodWord(response::ExcitationMethod method) noexcept {
    return method == response::ExcitationMethod::kRpa ? "rpa" : "tda";
}

// Why the record cannot price this response; empty when it can.
std::string CalibrationGap(const ResponsePlanRequest& request,
                           const CalibrationRecord* calibration) {
    if (calibration == nullptr)
    {
        return "no calibration installed";
    }

    const std::string prefix = "calibration " + calibration->id + " not applied: ";
    const RunFingerprint& run = request.run;

    if (calibration->cpu != run.cpu || calibration->isa != run.isa)
    {
        return prefix + "measured on another processor";
    }

    if (calibration->qcxCommit != run.qcxCommit)
    {
        return prefix + "measured with another build";
    }

    if (calibration->threads != run.threads)
    {
        return prefix + "measured with " + std::to_string(calibration->threads) + " threads";
    }

    const std::string preset(PresetWord(request.accuracy));

    if (!calibration->ratesNs.contains(preset))
    {
        return prefix + "no rates for " + preset;
    }

    const std::string method(MethodWord(request.method));
    const auto iterations = calibration->nIter.find(method);

    if (iterations == calibration->nIter.end() || iterations->second <= 0)
    {
        return prefix + "no iteration count for " + method;
    }

    if (request.coulomb == response::ResponseCoulomb::kQfmm ||
        (request.exactExchange && request.exchange != response::ResponseExchange::kDirect))
    {
        return prefix + "no rates for " + std::string(response::ToString(request.coulomb)) + "/" +
               std::string(response::ToString(request.exchange));
    }

    return {};
}

// Integrals once per call, the contraction once per density, and the bytes
// moved. The subspace grows by `vectors` per iteration up to its cap; the bytes
// of the candidate are the ones at the cap, so they are scaled down to the
// average size.
double PredictSeconds(const ResponsePlanRequest& request,
                      const CalibrationRates& rates,
                      int iterations,
                      std::size_t vectors,
                      std::size_t densitiesPerVector,
                      const ResponsePlanCandidate& candidate) {
    double call = rates.pair * static_cast<double>(request.counts.pairs);

    for (std::size_t bucket = 0; bucket < qcx::integrals::kPlanWorkBuckets; ++bucket)
    {
        call += rates.q[bucket] * static_cast<double>(request.counts.wQ[bucket]);
        call += rates.c3[bucket] * static_cast<double>(request.counts.w3c[bucket]);
    }

    const double contraction = rates.contract * static_cast<double>(request.counts.visits) *
                               static_cast<double>(vectors * densitiesPerVector);
    const double largest = static_cast<double>(
        std::max<std::size_t>(1, std::min(request.solver.maxSubspace, request.dimension)));
    double nanoseconds = 0.0;

    for (int iteration = 1; iteration <= iterations; ++iteration)
    {
        const double filled =
            std::min(1.0, static_cast<double>(vectors) * static_cast<double>(iteration) / largest);
        nanoseconds +=
            static_cast<double>(candidate.builderCalls) * call + contraction +
            rates.readByte * filled * static_cast<double>(candidate.readBytesPerIteration) +
            rates.writeByte * static_cast<double>(candidate.writtenBytesPerIteration);
    }

    return nanoseconds * kSecondsPerNanosecond;
}

ResponsePlanCandidate CountCandidate(const ResponsePlanRequest& request,
                                     qcx::io::StorageTier store,
                                     std::size_t batch,
                                     std::size_t vectors,
                                     std::size_t densitiesPerVector) {
    const bool disk = store == qcx::io::StorageTier::kDisk;
    response::ExcitationOptions solver = request.solver;
    solver.blockVectors = batch;
    solver.storage = {};

    if (disk)
    {
        solver.storage.directory = "disk";
    }

    const response::ExcitationStorageEstimate estimate =
        response::EstimateExcitationStorage(request.dimension, request.method, solver);
    ResponsePlanCandidate candidate;
    candidate.store = store;
    candidate.batch = batch;

    // A call holds a density, a Coulomb and an exchange matrix per request.
    const std::uint64_t matrix = static_cast<std::uint64_t>(request.basisFunctions) *
                                 request.basisFunctions * sizeof(double);
    const std::uint64_t densities =
        std::min<std::uint64_t>(kDensitiesPerCall, batch * densitiesPerVector);
    candidate.memoryBytes = estimate.memoryBytes + 3 * densities * matrix;
    candidate.diskBytes = estimate.diskBytes;

    if (densitiesPerVector > 0)
    {
        const std::uint64_t perCall = std::max<std::uint64_t>(
            1, std::min<std::uint64_t>(batch, kDensitiesPerCall / densitiesPerVector));
        candidate.builderCalls = CeilDivide(vectors, perCall);
    }

    if (disk)
    {
        const std::uint64_t vector = static_cast<std::uint64_t>(request.dimension) * sizeof(double);
        const std::uint64_t subspace = std::min(request.solver.maxSubspace, request.dimension);
        const std::uint64_t images = request.method == response::ExcitationMethod::kRpa ? 2 : 1;

        // Every new vector is orthogonalised twice against the basis, and its
        // images need the basis once more for the projected matrix; the Ritz
        // vectors and their images read both sets once.
        candidate.readBytesPerIteration =
            (2 * vectors + images) * subspace * vector + 2 * images * subspace * vector;
        candidate.writtenBytesPerIteration = vectors * (1 + images) * vector;
    }

    candidate.fits =
        (!request.memoryBudgetBytes.has_value() ||
         candidate.memoryBytes <= *request.memoryBudgetBytes) &&
        (!request.diskBudgetBytes.has_value() || candidate.diskBytes <= *request.diskBudgetBytes);
    return candidate;
}

} // namespace

std::size_t DensitiesPerTrialVector(response::ExcitationMethod method,
                                    response::SpinCoupling coupling,
                                    bool exactExchange) noexcept {
    // The difference A - B of the RPA has an exchange part alone.
    const std::size_t minus = method == response::ExcitationMethod::kRpa && exactExchange ? 1 : 0;

    switch (coupling)
    {
    case response::SpinCoupling::kSinglet:
        return 1 + minus;
    case response::SpinCoupling::kTriplet:
        return (exactExchange ? 1 : 0) + minus;
    case response::SpinCoupling::kUnrestricted:
        return (exactExchange ? 3 : 1) + 2 * minus;
    case response::SpinCoupling::kSpinFlip:
        return exactExchange ? 1 : 0;
    }

    return 1;
}

qcx::Result<ResponsePlan> PlanResponse(const ResponsePlanRequest& request,
                                       const CalibrationRecord* calibration) {
    if (request.basisFunctions == 0 || request.dimension == 0 || request.solver.roots == 0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "response plan: needs basis functions, a rotation space and a root"});
    }

    if (request.batch == 0U)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "response plan: the batch must hold a vector"});
    }

    if (request.store.has_value() && *request.store != qcx::io::StorageTier::kInMemory &&
        *request.store != qcx::io::StorageTier::kDisk)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "response plan: trial vectors live in memory or on disk, not in the store " +
                           std::string(qcx::io::ToString(*request.store))});
    }

    ResponsePlan plan;
    plan.coulomb = {request.coulomb, PlanSource::kReference, std::nullopt};
    plan.exchange = {request.exchange, PlanSource::kReference, std::nullopt};
    plan.dimension = request.dimension;
    plan.densitiesPerVector =
        DensitiesPerTrialVector(request.method, request.coupling, request.exactExchange);

    // One correction per wanted and guarded root, two for a pair of the RPA.
    const std::size_t sides = request.method == response::ExcitationMethod::kRpa ? 2 : 1;
    plan.vectorsPerIteration = std::min(
        request.dimension,
        sides * (request.solver.roots + std::max<std::size_t>(1, request.solver.guardRoots)));

    std::vector<std::size_t> batches(kBatches.begin(), kBatches.end());

    if (request.batch.has_value())
    {
        batches = {*request.batch};
    }

    for (const qcx::io::StorageTier store :
         {qcx::io::StorageTier::kInMemory, qcx::io::StorageTier::kDisk})
    {
        if ((request.store.has_value() && *request.store != store) ||
            (store == qcx::io::StorageTier::kDisk && !request.diskAvailable))
        {
            continue;
        }

        for (const std::size_t batch : batches)
        {
            plan.candidates.push_back(CountCandidate(
                request, store, batch, plan.vectorsPerIteration, plan.densitiesPerVector));
        }
    }

    const std::string gap = CalibrationGap(request, calibration);

    if (gap.empty())
    {
        plan.calibration = calibration->id;
        plan.nIter = calibration->nIter.at(std::string(MethodWord(request.method)));
        const CalibrationRates& rates =
            calibration->ratesNs.at(std::string(PresetWord(request.accuracy)));

        for (ResponsePlanCandidate& candidate : plan.candidates)
        {
            candidate.predictedSeconds = PredictSeconds(request,
                                                        rates,
                                                        *plan.nIter,
                                                        plan.vectorsPerIteration,
                                                        plan.densitiesPerVector,
                                                        candidate);
        }
    }

    const ResponsePlanCandidate* best = nullptr;

    for (const ResponsePlanCandidate& candidate : plan.candidates)
    {
        if (candidate.fits &&
            (best == nullptr || (candidate.predictedSeconds.has_value() &&
                                 *candidate.predictedSeconds < *best->predictedSeconds)))
        {
            best = &candidate;
        }
    }

    if (plan.candidates.empty())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "response plan: trial vectors on disk need a directory"});
    }

    if (best == nullptr)
    {
        const auto smallest = std::min_element(
            plan.candidates.begin(),
            plan.candidates.end(),
            [](const ResponsePlanCandidate& left, const ResponsePlanCandidate& right) {
                return left.memoryBytes < right.memoryBytes;
            });
        const auto limit = [](const std::optional<std::uint64_t>& bytes) {
            return bytes.has_value() ? std::to_string(*bytes) + " bytes" : std::string("no limit");
        };

        return std::unexpected(
            qcx::Refuse(refusal::kPlanBudgetExceeded,
                        "response plan: no store and batch size fits the budgets of " +
                            limit(request.memoryBudgetBytes) + " in memory and " +
                            limit(request.diskBudgetBytes) + " on disk; the smallest one, " +
                            std::string(qcx::io::ToString(smallest->store)) + " with " +
                            std::to_string(smallest->batch) + " vectors per call, needs " +
                            std::to_string(smallest->memoryBytes) + " and " +
                            std::to_string(smallest->diskBytes)));
    }

    plan.chosen = *best;
    const PlanSource planned = gap.empty() ? PlanSource::kModel : PlanSource::kFallback;
    plan.store = {best->store,
                  request.store.has_value() ? PlanSource::kUser : planned,
                  best->predictedSeconds};
    plan.batch = {best->batch,
                  request.batch.has_value() ? PlanSource::kUser : planned,
                  best->predictedSeconds};
    plan.log = "response plan: " + std::string(response::ToString(request.coulomb)) + "/" +
               std::string(response::ToString(request.exchange)) +
               " store=" + std::string(qcx::io::ToString(best->store)) +
               " batch=" + std::to_string(best->batch) +
               (gap.empty() ? " by calibration " + *plan.calibration
                            : " by the fixed order (" + gap + "); no time prediction");
    return plan;
}

} // namespace qcx::driver
