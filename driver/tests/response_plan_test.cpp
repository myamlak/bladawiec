#include "qcx/driver/refusals.hpp"
#include "qcx/driver/response_plan.hpp"

#include <cstddef>
#include <cstdint>
#include <gtest/gtest.h>
#include <string>

namespace qcx::driver {
namespace {

using response::ExcitationMethod;
using response::SpinCoupling;

ResponsePlanRequest Request() {
    ResponsePlanRequest request;
    request.basisFunctions = 200;
    request.dimension = 20U * 180U;
    request.solver.roots = 5;
    request.solver.guardRoots = 3;
    request.solver.maxSubspace = 120;
    request.counts.pairs = 1000;
    request.counts.wQ[2] = 4000000;
    request.counts.visits = 500000;
    request.run = {"test processor", "avx2", "abc", 4};
    return request;
}

// Rates made up for this test alone, to follow the arithmetic of the model.
CalibrationRecord MadeUpCalibration() {
    CalibrationRecord record;
    record.id = "made-up";
    record.cpu = "test processor";
    record.isa = "avx2";
    record.qcxCommit = "abc";
    record.threads = 4;
    record.nIter = {{"tda", 10}, {"rpa", 12}};
    CalibrationRates rates;
    rates.pair = 1.0;
    rates.q[2] = 2.0;
    rates.contract = 0.5;
    rates.readByte = 0.001;
    rates.writeByte = 0.002;
    record.ratesNs = {{"kNormal", rates}};
    return record;
}

std::string Text(const ResponsePlan& plan) {
    std::string text = plan.log + '\n';

    for (const ResponsePlanCandidate& candidate : plan.candidates)
    {
        text += std::string(qcx::io::ToString(candidate.store)) + ' ' +
                std::to_string(candidate.batch) + ' ' + std::to_string(candidate.memoryBytes) +
                ' ' + std::to_string(candidate.diskBytes) + ' ' +
                std::to_string(candidate.builderCalls) + ' ' +
                std::to_string(candidate.readBytesPerIteration) + ' ' +
                std::to_string(candidate.writtenBytesPerIteration) + '\n';
    }

    return text;
}

TEST(ResponsePlanTest, WithoutACalibrationTheFirstFittingCandidateWins) {
    auto plan = PlanResponse(Request());
    ASSERT_TRUE(plan.has_value()) << plan.error().message;
    EXPECT_EQ(plan->store.value, qcx::io::StorageTier::kInMemory);
    EXPECT_EQ(plan->batch.value, 32U);
    EXPECT_EQ(plan->store.source, PlanSource::kFallback);
    EXPECT_EQ(plan->batch.source, PlanSource::kFallback);
    EXPECT_EQ(plan->coulomb.source, PlanSource::kReference);
    EXPECT_EQ(plan->exchange.source, PlanSource::kReference);
    EXPECT_FALSE(plan->calibration.has_value());
    EXPECT_FALSE(plan->nIter.has_value());
    EXPECT_FALSE(plan->store.predictedSeconds.has_value());
    EXPECT_NE(plan->log.find("no calibration installed"), std::string::npos);
    ASSERT_EQ(plan->candidates.size(), 12U);

    for (const ResponsePlanCandidate& candidate : plan->candidates)
    {
        EXPECT_FALSE(candidate.predictedSeconds.has_value());
    }
}

TEST(ResponsePlanTest, TheSameRequestGivesTheSameBytes) {
    const auto one = PlanResponse(Request());
    const auto two = PlanResponse(Request());
    ASSERT_TRUE(one.has_value() && two.has_value());
    EXPECT_EQ(Text(*one), Text(*two));
}

TEST(ResponsePlanTest, ATightBudgetMovesToSmallerBatchesAndThenToDisk) {
    const auto open = PlanResponse(Request());
    ASSERT_TRUE(open.has_value());

    // One byte below a candidate excludes it, in every position of the order.
    std::size_t disk = 0;
    std::size_t memory = 0;

    for (const ResponsePlanCandidate& candidate : open->candidates)
    {
        ResponsePlanRequest request = Request();
        request.memoryBudgetBytes = candidate.memoryBytes;
        const auto exact = PlanResponse(request);
        ASSERT_TRUE(exact.has_value()) << exact.error().message;
        EXPECT_LE(exact->chosen.memoryBytes, candidate.memoryBytes);
        (exact->store.value == qcx::io::StorageTier::kDisk ? disk : memory) += 1;
        request.memoryBudgetBytes = candidate.memoryBytes - 1;
        const auto below = PlanResponse(request);

        if (below.has_value())
        {
            EXPECT_LT(below->chosen.memoryBytes, candidate.memoryBytes);
        } else
        {
            EXPECT_EQ(below.error().id, refusal::kPlanBudgetExceeded.id);
        }
    }

    EXPECT_GT(disk, 0U);
    EXPECT_GT(memory, 0U);
}

TEST(ResponsePlanTest, AUsersChoiceStaysOrIsRefused) {
    ResponsePlanRequest request = Request();
    request.store = qcx::io::StorageTier::kDisk;
    request.batch = 4;
    auto plan = PlanResponse(request);
    ASSERT_TRUE(plan.has_value());
    ASSERT_EQ(plan->candidates.size(), 1U);
    EXPECT_EQ(plan->store.value, qcx::io::StorageTier::kDisk);
    EXPECT_EQ(plan->store.source, PlanSource::kUser);
    EXPECT_EQ(plan->batch.value, 4U);
    EXPECT_EQ(plan->batch.source, PlanSource::kUser);

    request.diskBudgetBytes = plan->chosen.diskBytes - 1;
    auto refused = PlanResponse(request);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, refusal::kPlanBudgetExceeded.id);

    request.diskBudgetBytes.reset();
    request.diskAvailable = false;
    EXPECT_FALSE(PlanResponse(request).has_value());
    request.diskAvailable = true;
    request.store = qcx::io::StorageTier::kLean;
    EXPECT_FALSE(PlanResponse(request).has_value());
    request.store.reset();
    request.batch = 0;
    EXPECT_FALSE(PlanResponse(request).has_value());
}

TEST(ResponsePlanTest, WithoutADirectoryNothingIsPlannedOnDisk) {
    ResponsePlanRequest request = Request();
    request.diskAvailable = false;
    auto plan = PlanResponse(request);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->candidates.size(), 6U);
    request.memoryBudgetBytes = 1;
    auto refused = PlanResponse(request);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, refusal::kPlanBudgetExceeded.id);
}

TEST(ResponsePlanTest, TheDensitiesOfAVectorFollowTheOperator) {
    EXPECT_EQ(DensitiesPerTrialVector(ExcitationMethod::kTda, SpinCoupling::kSinglet, true), 1U);
    EXPECT_EQ(DensitiesPerTrialVector(ExcitationMethod::kRpa, SpinCoupling::kSinglet, true), 2U);
    EXPECT_EQ(DensitiesPerTrialVector(ExcitationMethod::kRpa, SpinCoupling::kSinglet, false), 1U);
    EXPECT_EQ(DensitiesPerTrialVector(ExcitationMethod::kTda, SpinCoupling::kTriplet, false), 0U);
    EXPECT_EQ(DensitiesPerTrialVector(ExcitationMethod::kRpa, SpinCoupling::kUnrestricted, true),
              5U);
    EXPECT_EQ(DensitiesPerTrialVector(ExcitationMethod::kTda, SpinCoupling::kSpinFlip, true), 1U);
}

TEST(ResponsePlanTest, TheBuilderCallsRespectTheDensityLimitOfACall) {
    ResponsePlanRequest request = Request();
    request.method = ExcitationMethod::kRpa;
    request.coupling = SpinCoupling::kUnrestricted;
    auto plan = PlanResponse(request);
    ASSERT_TRUE(plan.has_value());

    // 16 vectors with 5 densities each: 6 vectors fill a call of 32.
    EXPECT_EQ(plan->vectorsPerIteration, 16U);
    EXPECT_EQ(plan->chosen.builderCalls, 3U);
    EXPECT_EQ(plan->candidates[5].batch, 1U);
    EXPECT_EQ(plan->candidates[5].builderCalls, 16U);
}

TEST(ResponsePlanTest, ACalibrationPricesEveryCandidate) {
    const CalibrationRecord record = MadeUpCalibration();
    auto plan = PlanResponse(Request(), &record);
    ASSERT_TRUE(plan.has_value());
    EXPECT_EQ(plan->store.source, PlanSource::kModel);
    EXPECT_EQ(plan->calibration, "made-up");
    EXPECT_EQ(plan->nIter, 10);

    // Eight vectors in one call and nothing read: ten times the pairs, the
    // integrals and eight contractions.
    ASSERT_TRUE(plan->chosen.predictedSeconds.has_value());
    EXPECT_DOUBLE_EQ(*plan->chosen.predictedSeconds,
                     10.0 * (1000.0 + 2.0 * 4000000.0 + 0.5 * 500000.0 * 8.0) * 1e-9);

    for (const ResponsePlanCandidate& candidate : plan->candidates)
    {
        ASSERT_TRUE(candidate.predictedSeconds.has_value());
        EXPECT_GE(*candidate.predictedSeconds, *plan->chosen.predictedSeconds);
    }
}

TEST(ResponsePlanTest, TheModelPrefersFilesToRepeatedIntegrals) {
    // The memory holds the subspace with single vectors, or files with large
    // batches. The fixed order takes the first, the rates know better.
    const auto open = PlanResponse(Request());
    ASSERT_TRUE(open.has_value());
    ResponsePlanRequest request = Request();
    request.memoryBudgetBytes = open->candidates[5].memoryBytes;
    const CalibrationRecord record = MadeUpCalibration();
    const auto fallback = PlanResponse(request);
    const auto model = PlanResponse(request, &record);
    ASSERT_TRUE(fallback.has_value() && model.has_value());
    EXPECT_EQ(fallback->store.value, qcx::io::StorageTier::kInMemory);
    EXPECT_EQ(fallback->batch.value, 1U);
    EXPECT_EQ(model->store.value, qcx::io::StorageTier::kDisk);
    EXPECT_GT(model->batch.value, 1U);
}

TEST(ResponsePlanTest, AForeignCalibrationIsNotApplied) {
    const auto expectFallback = [](const ResponsePlanRequest& request,
                                   const CalibrationRecord& record,
                                   const std::string& reason) {
        auto plan = PlanResponse(request, &record);
        ASSERT_TRUE(plan.has_value());
        EXPECT_EQ(plan->store.source, PlanSource::kFallback);
        EXPECT_FALSE(plan->store.predictedSeconds.has_value());
        EXPECT_FALSE(plan->calibration.has_value());
        EXPECT_NE(plan->log.find(reason), std::string::npos) << plan->log;
    };
    CalibrationRecord record = MadeUpCalibration();
    record.cpu = "other";
    expectFallback(Request(), record, "processor");
    record = MadeUpCalibration();
    record.qcxCommit = "def";
    expectFallback(Request(), record, "build");
    record = MadeUpCalibration();
    record.threads = 8;
    expectFallback(Request(), record, "8 threads");
    record = MadeUpCalibration();
    record.ratesNs.clear();
    expectFallback(Request(), record, "no rates for kNormal");
    record = MadeUpCalibration();
    record.nIter.clear();
    expectFallback(Request(), record, "iteration count for tda");
    ResponsePlanRequest semiNumerical = Request();
    semiNumerical.exchange = response::ResponseExchange::kSnK;
    expectFallback(semiNumerical, MadeUpCalibration(), "no rates for direct/sn_k");
}

} // namespace
} // namespace qcx::driver
