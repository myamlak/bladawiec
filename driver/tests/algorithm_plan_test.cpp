// The algorithm plan (items 1.8 PR A): the fallback-only planner.
//
// What is pinned here:
//  - determinism: the same request resolves to identical plan bytes across
//    three calls and three effective thread counts (integer counts, fixed
//    order, no timing);
//  - explicit never demoted: an explicit builder choice stays the plan's
//    choice (source user), and an explicit choice that cannot serve the
//    request refuses with driver.plan.explicit-inadmissible, naming the
//    alternative, before any SCF;
//  - the fallback: without a calibration record the source is "fallback",
//    every prediction is absent (not zero), and the log line says so;
//  - the planning-pass counts: CountDirectWork's candidate visits equal the
//    real BuildJkMany candidateQuartets on water and benzene with the density
//    screen off, and the work histogram is deterministic and non-empty;
//  - budget refusals: counted bytes above the memory budget refuse with
//    driver.plan.budget-exceeded;
//  - the calibration record parser: a valid record round-trips, a wrong
//    schema, a missing validation case and a malformed rate string fail.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/driver/algorithm_plan.hpp"
#include "qcx/driver/calibration_record.hpp"
#include "qcx/driver/refusals.hpp"
#include "qcx/driver/run_driver.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/plan_counts.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/io/parse_input.hpp"
#include "qcx/io/result_json.hpp"
#include "qcx/io/validate_input.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/elements.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Dense>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <sstream>
#include <string>
#include <string_view>
#include <vector>

namespace {

using qcx::basisset::BasisSet;
using qcx::driver::AlgorithmPlan;
using qcx::driver::CalibrationRecord;
using qcx::driver::PlanRequest;
using qcx::driver::PlanSource;
using qcx::integrals::AccuracyPreset;
using qcx::integrals::DirectJkFockBuilder;
using qcx::integrals::FockBuildOptions;
using qcx::integrals::JkRequest;
using qcx::integrals::PlanCounts;
using qcx::memory::Tensor;
using CpuTensor2 = Tensor<double, 2, qcx::backend::CpuTag>;
using Molecule = qcx::molecule::Molecule;

const std::filesystem::path kBasisRoot = std::filesystem::path(QcxSourceDir) / "data" / "basis";

qcx::Result<Molecule> MakeWaterMolecule() {
    auto coordinates = CpuTensor2::Create({3, 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    std::vector<qcx::molecule::Atom> atoms{{"O", 8, 0.0}, {"H", 1, 0.0}, {"H", 1, 0.0}};
    (*coordinates)(0, 0) = 0.0;
    (*coordinates)(0, 1) = 0.0;
    (*coordinates)(0, 2) = 0.0;
    (*coordinates)(1, 0) = 0.7569503270127429 * qcx::molecule::kAngstromToBohr;
    (*coordinates)(1, 1) = 0.58588227657553 * qcx::molecule::kAngstromToBohr;
    (*coordinates)(1, 2) = 0.0;
    (*coordinates)(2, 0) = -0.7569503270127429 * qcx::molecule::kAngstromToBohr;
    (*coordinates)(2, 1) = 0.58588227657553 * qcx::molecule::kAngstromToBohr;
    (*coordinates)(2, 2) = 0.0;
    coordinates->MarkHostDirty();
    return Molecule::Create(std::move(atoms), std::move(*coordinates), 0, 1);
}

// Benzene/STO-3G in the ring plane (Angstrom), atoms in the order C6 then H6.
qcx::Result<Molecule> MakeBenzeneMolecule() {
    constexpr double kRadius = 1.39;
    auto coordinates = CpuTensor2::Create({12, 3});

    if (!coordinates.has_value())
    {
        return std::unexpected(coordinates.error());
    }

    std::vector<qcx::molecule::Atom> atoms;

    for (int i = 0; i < 6; ++i)
    {
        const double angle = 3.14159265358979323846 * static_cast<double>(i) / 3.0;
        atoms.push_back({"C", 6, 0.0});
        (*coordinates)(static_cast<std::size_t>(i), 0) =
            kRadius * std::cos(angle) * qcx::molecule::kAngstromToBohr;
        (*coordinates)(static_cast<std::size_t>(i), 1) =
            kRadius * std::sin(angle) * qcx::molecule::kAngstromToBohr;
        (*coordinates)(static_cast<std::size_t>(i), 2) = 0.0;
    }

    for (int i = 0; i < 6; ++i)
    {
        const double angle = 3.14159265358979323846 * static_cast<double>(i) / 3.0;
        const std::size_t row = static_cast<std::size_t>(6 + i);
        atoms.push_back({"H", 1, 0.0});
        (*coordinates)(row, 0) =
            (kRadius + 1.09) * std::cos(angle) * qcx::molecule::kAngstromToBohr;
        (*coordinates)(row, 1) =
            (kRadius + 1.09) * std::sin(angle) * qcx::molecule::kAngstromToBohr;
        (*coordinates)(row, 2) = 0.0;
    }

    coordinates->MarkHostDirty();
    return Molecule::Create(std::move(atoms), std::move(*coordinates), 0, 1);
}

qcx::Result<BasisSet> LoadBasis(std::string_view name, const std::vector<int>& elements) {
    return qcx::basisset::ParseNwchemDirectoryFiltered((kBasisRoot / name).string(), elements);
}

// The water/STO-3G input the plan requests are built from.
std::string WaterToml(std::string_view methodExtra = {}) {
    return std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.7569503270127429, 0.58588227657553, 0.0], ["H", -0.7569503270127429, 0.58588227657553, 0.0]]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
accuracy = "kNormal"
)") + std::string(methodExtra);
}

qcx::Result<qcx::io::RunInput> ParseInput(std::string_view toml) {
    auto input = qcx::io::ParseRunInput(toml);

    if (!input.has_value())
    {
        return input;
    }

    const auto validation = qcx::io::ValidateInput(*input);

    if (!validation.IsValid())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "validation: " + validation.issues.front()});
    }

    return input;
}

PlanRequest MakeWaterRequest(const qcx::io::RunInput& input,
                             const Molecule& molecule,
                             const BasisSet& basis,
                             const BasisSet* auxBasis = nullptr) {
    PlanRequest request;
    request.resolution.input = input;
    auto pairList = qcx::integrals::BuildShellPairs(molecule, basis);

    if (pairList.has_value())
    {
        request.resolution.nBasis = pairList->functionCount;
        request.resolution.nPairs = pairList->pairs.size();
    }

    request.molecule = &molecule;
    request.basisSet = &basis;
    request.auxBasisSet = auxBasis;
    request.accuracy = AccuracyPreset::kNormal;
    return request;
}

// The plan's bytes in a canonical text form (everything except the wiring
// carrier): equal strings mean identical plans.
std::string PlanSignature(const AlgorithmPlan& plan) {
    std::ostringstream out;
    out << qcx::driver::PlanSourceWord(plan) << '\n';
    out << qcx::driver::ToString(plan.coulomb.value) << ':'
        << qcx::driver::ToString(plan.coulomb.source) << '\n';
    out << qcx::driver::ToString(plan.exchange.value) << ':'
        << qcx::driver::ToString(plan.exchange.source) << '\n';
    out << qcx::driver::ToString(plan.exchangeScreen.value) << ':'
        << qcx::driver::ToString(plan.exchangeScreen.source) << '\n';
    out << qcx::io::ToString(plan.integralStore.value) << ':'
        << qcx::driver::ToString(plan.integralStore.source) << '\n';
    out << qcx::io::ToString(plan.responseStore.value) << ':'
        << qcx::driver::ToString(plan.responseStore.source) << '\n';
    out << qcx::io::ToString(plan.device.value) << ':' << qcx::driver::ToString(plan.device.source)
        << '\n';
    out << plan.responseBatch.value << ':' << qcx::driver::ToString(plan.responseBatch.source)
        << '\n';
    out << plan.counts.pairs;
    out << '|' << plan.counts.visits;

    for (const std::uint64_t value : plan.counts.wQ)
    {
        out << ',' << value;
    }

    out << '|';

    for (const std::uint64_t value : plan.counts.w3c)
    {
        out << ',' << value;
    }

    out << '|' << plan.counts.farPairs << ',' << plan.counts.m2l << ',' << plan.counts.storeBytes
        << '\n';
    out << plan.log;
    return out.str();
}

// A minimal valid calibration record text: six validation cases, one preset.
std::string ValidCalibrationText() {
    nlohmann::json cases = nlohmann::json::array();

    for (int i = 1; i <= 6; ++i)
    {
        cases.push_back({{"id", "V" + std::to_string(i)},
                         {"pred_s", 10.5},
                         {"meas_s", 10.0},
                         {"rel_err", 0.05}});
    }

    const nlohmann::json zeroNine =
        nlohmann::json::array({"0", "0", "0", "0", "0", "0", "0", "0", "0"});
    const nlohmann::json rates = {{"pair", "1.5"},
                                  {"q", zeroNine},
                                  {"contract", "2.5"},
                                  {"screen", "0.5"},
                                  {"link", "0.0"},
                                  {"3c", zeroNine},
                                  {"chol", "3.0"},
                                  {"riasm", "4.0"},
                                  {"box", "5.0"},
                                  {"tab", "6.0"},
                                  {"p2m", "7.0"},
                                  {"m2l", "8.0"},
                                  {"l2p", "9.0"},
                                  {"grid", "0.0"},
                                  {"write_byte", "0.01"},
                                  {"read_byte", "0.02"}};
    const nlohmann::json document = {
        {"schema", "qcx.calibration/1"},
        {"id", "qcx-cal-1-test"},
        {"supersedes", nullptr},
        {"machine",
         {{"cpu", "test"}, {"cores", 8}, {"memory_gib", 32.0}, {"os", "testos"}, {"disk", "nvme"}}},
        {"build",
         {{"compiler", "msvc"},
          {"flags_hash", "abc"},
          {"qcx_commit", "abc123"},
          {"isa", "avx2"},
          {"boys", "5.4.0"},
          {"excgrid", "0.26.2"}}},
        {"threads", 8},
        {"presets", {"kNormal"}},
        {"n_iter", {{"rhf", 14}}},
        {"rates_ns", {{"kNormal", rates}}},
        {"fit",
         {{"estimator", "nnls-logres"},
          {"observations", 100},
          {"calibration_fixtures", {"water"}},
          {"fixture_hashes", {"h1"}}}},
        {"validation", {{"cases", cases}, {"max_rel_err", 0.05}}},
        {"sha256_of_inputs", "0123456789abcdef0123456789abcdef0123456789abcdef0123456789abcdef"}};
    return document.dump();
}

} // namespace

TEST(AlgorithmPlanTest, ThePlanIsDeterministicAcrossCallsAndThreadCounts) {
    auto input = ParseInput(WaterToml());
    ASSERT_TRUE(input.has_value()) << input.error().message;
    auto molecule = MakeWaterMolecule();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = LoadBasis("sto-3g", {1, 8});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;

    PlanRequest request = MakeWaterRequest(*input, *molecule, *basis);
    std::string reference;

    for (int call = 0; call < 3; ++call)
    {
        auto plan = qcx::driver::ResolvePlan(request, nullptr);
        ASSERT_TRUE(plan.has_value()) << plan.error().message;

        if (call == 0)
        {
            reference = PlanSignature(*plan);
        } else
        {
            EXPECT_EQ(PlanSignature(*plan), reference);
        }
    }

    for (const int threads : {1, 4, 12})
    {
        request.resolution.effectiveThreads = threads;
        auto plan = qcx::driver::ResolvePlan(request, nullptr);
        ASSERT_TRUE(plan.has_value()) << plan.error().message;
        EXPECT_EQ(PlanSignature(*plan), reference) << "threads " << threads;
    }
}

TEST(AlgorithmPlanTest, AnExplicitChoiceIsKeptAndAnInadmissibleOneRefusesByName) {
    // Explicit direct on a 7-function water: the ladder would pick the lean
    // member, the explicit request must keep the machinery member (never
    // demoted) with source user.
    auto directInput = ParseInput(WaterToml("fock_builder = \"direct\"\n"));
    ASSERT_TRUE(directInput.has_value()) << directInput.error().message;
    auto molecule = MakeWaterMolecule();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = LoadBasis("sto-3g", {1, 8});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;

    PlanRequest request = MakeWaterRequest(*directInput, *molecule, *basis);
    auto plan = qcx::driver::ResolvePlan(request, nullptr);
    ASSERT_TRUE(plan.has_value()) << plan.error().message;
    EXPECT_EQ(plan->coulomb.source, PlanSource::kUser);
    EXPECT_EQ(plan->coulomb.value, qcx::driver::CoulombBuilder::kDirect);
    EXPECT_EQ(plan->resolved.kind, qcx::io::BuilderKind::kDirect);
    EXPECT_FALSE(plan->resolved.leanMember)
        << "the explicit direct request must not be demoted to lean";

    // Auto on the same water is the ladder's lean member, source fallback.
    auto autoInput = ParseInput(WaterToml());
    ASSERT_TRUE(autoInput.has_value());
    PlanRequest autoRequest = MakeWaterRequest(*autoInput, *molecule, *basis);
    auto autoPlan = qcx::driver::ResolvePlan(autoRequest, nullptr);
    ASSERT_TRUE(autoPlan.has_value()) << autoPlan.error().message;
    EXPECT_EQ(autoPlan->coulomb.source, PlanSource::kFallback);
    EXPECT_TRUE(autoPlan->resolved.leanMember);

    // An explicit choice that cannot serve a gradient request refuses by
    // name before the SCF instead of being demoted.
    auto qfmmInput = ParseInput(WaterToml("fock_builder = \"qfmm\"\n"));
    ASSERT_TRUE(qfmmInput.has_value()) << qfmmInput.error().message;
    PlanRequest gradientRequest = MakeWaterRequest(*qfmmInput, *molecule, *basis);
    gradientRequest.gradientRequested = true;
    auto refused = qcx::driver::ResolvePlan(gradientRequest, nullptr);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::driver::refusal::kPlanExplicitInadmissible.id);
    EXPECT_NE(refused.error().message.find("gradient"), std::string::npos);
}

TEST(AlgorithmPlanTest, TheFallbackClaimsNoPredictionAndSaysSo) {
    auto input = ParseInput(WaterToml());
    ASSERT_TRUE(input.has_value()) << input.error().message;
    auto molecule = MakeWaterMolecule();
    ASSERT_TRUE(molecule.has_value()) << molecule.error().message;
    auto basis = LoadBasis("sto-3g", {1, 8});
    ASSERT_TRUE(basis.has_value()) << basis.error().message;

    PlanRequest request = MakeWaterRequest(*input, *molecule, *basis);
    auto plan = qcx::driver::ResolvePlan(request, nullptr);
    ASSERT_TRUE(plan.has_value()) << plan.error().message;
    EXPECT_EQ(qcx::driver::PlanSourceWord(*plan), "fallback");
    EXPECT_FALSE(plan->calibration.has_value());
    EXPECT_FALSE(plan->estimatedSeconds.has_value());
    EXPECT_FALSE(plan->nIter.has_value());
    EXPECT_FALSE(plan->crossoverIterations.has_value());
    EXPECT_FALSE(plan->coulomb.predictedSeconds.has_value());
    EXPECT_FALSE(plan->exchange.predictedSeconds.has_value());
    EXPECT_FALSE(plan->exchangeScreen.predictedSeconds.has_value());
    EXPECT_FALSE(plan->integralStore.predictedSeconds.has_value());
    EXPECT_FALSE(plan->responseStore.predictedSeconds.has_value());
    EXPECT_FALSE(plan->device.predictedSeconds.has_value());
    EXPECT_FALSE(plan->responseBatch.predictedSeconds.has_value());
    EXPECT_NE(plan->log.find("by the size ladder (no calibration installed); no time prediction"),
              std::string::npos);
    EXPECT_GT(plan->counts.pairs, 0u);
    EXPECT_GT(plan->counts.visits, 0u);
    EXPECT_GT(plan->counts.wQ[0] + plan->counts.wQ[1] + plan->counts.wQ[2] + plan->counts.wQ[3],
              0u);

    // The record carries no prediction key at all (absent, never zero).
    qcx::io::RunResult result;
    qcx::io::RunPlan record;
    record.version = plan->version;
    record.source = std::string(qcx::driver::PlanSourceWord(*plan));
    record.log = plan->log;
    record.counts.pairs = plan->counts.pairs;
    record.counts.wQ = plan->counts.wQ;
    record.counts.visits = plan->counts.visits;
    result.plan = record;
    const std::string json = qcx::io::SerializeRunResultJson(result);
    const nlohmann::json document = nlohmann::json::parse(json);
    ASSERT_TRUE(document.contains("plan"));
    EXPECT_EQ(document["plan"]["source"], "fallback");
    EXPECT_TRUE(document["plan"]["calibration"] == nullptr);
    EXPECT_FALSE(document["plan"].contains("estimatedSeconds"));
    EXPECT_FALSE(document["plan"].contains("predictedSeconds"));
    EXPECT_EQ(document["plan"]["counts"]["w_q"].size(), 9u);
}

TEST(AlgorithmPlanTest, ThePlannedCandidateVisitsEqualTheRealBuildCounts) {
    auto water = MakeWaterMolecule();
    ASSERT_TRUE(water.has_value());
    auto waterBasis = LoadBasis("sto-3g", {1, 8});
    ASSERT_TRUE(waterBasis.has_value());
    auto benzene = MakeBenzeneMolecule();
    ASSERT_TRUE(benzene.has_value());
    auto benzeneBasis = LoadBasis("sto-3g", {1, 6});
    ASSERT_TRUE(benzeneBasis.has_value());

    const auto check = [](const Molecule& molecule, const BasisSet& basis) {
        auto counts = qcx::integrals::CountDirectWork(molecule, basis, AccuracyPreset::kNormal);
        ASSERT_TRUE(counts.has_value()) << counts.error().message;
        auto pairList = qcx::integrals::BuildShellPairs(molecule, basis);
        ASSERT_TRUE(pairList.has_value());
        EXPECT_EQ(counts->pairs, pairList->pairs.size());

        FockBuildOptions options;
        options.accuracy = AccuracyPreset::kNormal;
        options.useDensityScreening = false;
        options.useCertifiedMixedPrecision = false;
        const std::size_t n = pairList->functionCount;
        auto core = CpuTensor2::Create({n, n});
        ASSERT_TRUE(core.has_value());

        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                (*core)(i, j) = 0.0;
            }
        }

        core->MarkHostDirty();
        auto builder = DirectJkFockBuilder::Create(molecule, basis, *core, options);
        ASSERT_TRUE(builder.has_value()) << builder.error().message;
        auto densityTensor = CpuTensor2::Create({n, n});
        ASSERT_TRUE(densityTensor.has_value());
        Eigen::MatrixXd density =
            Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)) *
            0.5;

        for (std::size_t i = 0; i < n; ++i)
        {
            for (std::size_t j = 0; j < n; ++j)
            {
                (*densityTensor)(i, j) =
                    density(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
            }
        }

        densityTensor->MarkHostDirty();
        const JkRequest request{
            &*densityTensor, qcx::integrals::DensitySymmetry::kSymmetric, true, true};
        auto many = builder->BuildJkMany(std::span<const JkRequest>(&request, 1));
        ASSERT_TRUE(many.has_value()) << many.error().message;
        EXPECT_EQ(counts->visits, many->stats.candidateQuartets);
        EXPECT_EQ(counts->visits, many->stats.unionQuartets);
        std::uint64_t workSum = 0;

        for (const std::uint64_t value : counts->wQ)
        {
            workSum += value;
        }

        EXPECT_GT(workSum, 0u);
    };

    check(*water, *waterBasis);
    check(*benzene, *benzeneBasis);
}

TEST(AlgorithmPlanTest, TheCountedBytesOverABudgetRefuseByName) {
    auto input = ParseInput(std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.7569503270127429, 0.58588227657553, 0.0], ["H", -0.7569503270127429, 0.58588227657553, 0.0]]

[basis]
orbital = "sto-3g"
aux = "def2-universal-jfit"

[method]
type = "rhf"
fock_builder = "ri_j_link"
accuracy = "kNormal"
)"));
    ASSERT_TRUE(input.has_value()) << input.error().message;
    auto molecule = MakeWaterMolecule();
    ASSERT_TRUE(molecule.has_value());
    auto basis = LoadBasis("sto-3g", {1, 8});
    ASSERT_TRUE(basis.has_value());
    auto auxBasis = LoadBasis("def2-universal-jfit", {1, 8});
    ASSERT_TRUE(auxBasis.has_value()) << auxBasis.error().message;

    PlanRequest request = MakeWaterRequest(*input, *molecule, *basis, &*auxBasis);
    request.memoryBudgetBytes = 1;
    auto refused = qcx::driver::ResolvePlan(request, nullptr);
    ASSERT_FALSE(refused.has_value());
    EXPECT_EQ(refused.error().id, qcx::driver::refusal::kPlanBudgetExceeded.id);

    // With the budget removed the same plan resolves and carries its counts.
    request.memoryBudgetBytes.reset();
    auto plan = qcx::driver::ResolvePlan(request, nullptr);
    ASSERT_TRUE(plan.has_value()) << plan.error().message;
    EXPECT_EQ(plan->coulomb.value, qcx::driver::CoulombBuilder::kRiJ);
    EXPECT_GT(plan->counts.storeBytes, 0u);
    EXPECT_GT(plan->counts.w3c[0] + plan->counts.w3c[1] + plan->counts.w3c[2], 0u);
}

TEST(AlgorithmPlanTest, TheCalibrationParserIsStrict) {
    auto parsed = qcx::driver::ParseCalibrationRecord(ValidCalibrationText());
    ASSERT_TRUE(parsed.has_value()) << parsed.error().message;
    EXPECT_EQ(parsed->id, "qcx-cal-1-test");
    EXPECT_EQ(parsed->threads, 8u);
    EXPECT_EQ(parsed->validationCases.size(), 6u);
    ASSERT_EQ(parsed->presets.size(), 1u);
    EXPECT_DOUBLE_EQ(parsed->ratesNs.at("kNormal").pair, 1.5);
    EXPECT_DOUBLE_EQ(parsed->ratesNs.at("kNormal").readByte, 0.02);

    // A wrong schema, a missing validation case and a malformed rate fail.
    std::string wrongSchema = ValidCalibrationText();
    wrongSchema.replace(wrongSchema.find("qcx.calibration/1"), 17, "qcx.calibration/2");
    EXPECT_FALSE(qcx::driver::ParseCalibrationRecord(wrongSchema).has_value());

    std::string missingCase = ValidCalibrationText();
    const std::size_t lastCase = missingCase.find(",{\"id\":\"V6\"");
    const std::size_t endCases = missingCase.find("]", lastCase);
    missingCase.erase(lastCase, endCases - lastCase);
    EXPECT_FALSE(qcx::driver::ParseCalibrationRecord(missingCase).has_value());

    std::string badRate = ValidCalibrationText();
    badRate.replace(badRate.find("\"1.5\""), 5, "\"1.5x\"");
    EXPECT_FALSE(qcx::driver::ParseCalibrationRecord(badRate).has_value());

    // A fractional core count, a rel_err that disagrees with its numbers and a
    // short digest are refused too.
    std::string fractionalCores = ValidCalibrationText();
    fractionalCores.replace(fractionalCores.find("\"cores\":8"), 10, "\"cores\":8.5");
    EXPECT_FALSE(qcx::driver::ParseCalibrationRecord(fractionalCores).has_value());

    std::string wrongRel = ValidCalibrationText();
    wrongRel.replace(wrongRel.find("\"rel_err\":0.05"), 15, "\"rel_err\":0.04");
    EXPECT_FALSE(qcx::driver::ParseCalibrationRecord(wrongRel).has_value());

    std::string shortDigest = ValidCalibrationText();
    shortDigest.replace(shortDigest.find("0123456789abcdef"), 16, "0123");
    EXPECT_FALSE(qcx::driver::ParseCalibrationRecord(shortDigest).has_value());
}

TEST(AlgorithmPlanTest, TheRunRecordCarriesTheFallbackPlanBlock) {
    auto input = ParseInput(std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["H", 0.0, 0.0, 0.0], ["H", 0.0, 0.0, 0.74]]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
accuracy = "kNormal"
)"));
    ASSERT_TRUE(input.has_value()) << input.error().message;

    std::string firstPlan;

    for (int run = 0; run < 3; ++run)
    {
        auto outcome = qcx::driver::RunDriverOutcome(*input);
        ASSERT_TRUE(outcome.has_value()) << outcome.error().message;
        const nlohmann::json document = nlohmann::json::parse(outcome->json);
        ASSERT_TRUE(document.contains("plan"));
        const nlohmann::json& plan = document.at("plan");
        EXPECT_EQ(plan.at("source"), "fallback");
        EXPECT_TRUE(plan.at("calibration") == nullptr);
        EXPECT_FALSE(plan.contains("estimatedSeconds"));
        EXPECT_FALSE(plan.contains("predictedSeconds"));
        EXPECT_EQ(plan.at("axes").size(), 7u);
        EXPECT_EQ(plan.at("admissible").size(), 0u);
        EXPECT_NE(plan.at("log").get<std::string>().find("by the size ladder (no calibration "
                                                         "installed); no time prediction"),
                  std::string::npos);
        EXPECT_GT(plan.at("counts").at("pairs").get<std::uint64_t>(), 0u);

        for (const auto& axis : plan.at("axes"))
        {
            EXPECT_FALSE(axis.contains("predictedSeconds"));
            EXPECT_EQ(axis.at("source"), "fallback");
        }

        if (run == 0)
        {
            firstPlan = plan.dump();
        } else
        {
            EXPECT_EQ(plan.dump(), firstPlan);
        }
    }
}

TEST(AlgorithmPlanTest, APlanCarriesItsStorageAndDeviceAxisSources) {
    auto input = ParseInput(std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.7569503270127429, 0.58588227657553, 0.0], ["H", -0.7569503270127429, 0.58588227657553, 0.0]]

[basis]
orbital = "sto-3g"

[method]
type = "rhf"
accuracy = "kNormal"

[builder]
storage_tier = "in_memory"
execution_backend = "cpu"
)"));
    ASSERT_TRUE(input.has_value()) << input.error().message;
    auto molecule = MakeWaterMolecule();
    ASSERT_TRUE(molecule.has_value());
    auto basis = LoadBasis("sto-3g", {1, 8});
    ASSERT_TRUE(basis.has_value());

    PlanRequest request = MakeWaterRequest(*input, *molecule, *basis);
    auto plan = qcx::driver::ResolvePlan(request, nullptr);
    ASSERT_TRUE(plan.has_value()) << plan.error().message;
    EXPECT_EQ(plan->integralStore.source, PlanSource::kUser);
    EXPECT_EQ(plan->integralStore.value, qcx::io::StorageTier::kInMemory);
    EXPECT_EQ(plan->device.source, PlanSource::kUser);
    EXPECT_EQ(plan->device.value, qcx::io::ExecutionBackend::kCpu);
    EXPECT_EQ(plan->responseStore.source, PlanSource::kFallback);
    EXPECT_EQ(plan->responseBatch.source, PlanSource::kFallback);
    EXPECT_EQ(plan->responseBatch.value, 32u);
}

TEST(AlgorithmPlanTest, AnInadmissibleFallbackPlanIsDemotedDownTheLadder) {
    auto input = ParseInput(WaterToml());
    ASSERT_TRUE(input.has_value()) << input.error().message;
    auto molecule = MakeWaterMolecule();
    ASSERT_TRUE(molecule.has_value());
    auto basis = LoadBasis("sto-3g", {1, 8});
    ASSERT_TRUE(basis.has_value());

    // A size that puts the fallback ladder on qfmm; the gradient request makes
    // that ladder pick inadmissible, so the fallback demotes it with the
    // reason recorded instead of pricing an inadmissible plan.
    PlanRequest gradient = MakeWaterRequest(*input, *molecule, *basis);
    gradient.resolution.nBasis = 3000;
    gradient.gradientRequested = true;
    auto gradientPlan = qcx::driver::ResolvePlan(gradient, nullptr);
    ASSERT_TRUE(gradientPlan.has_value()) << gradientPlan.error().message;
    EXPECT_EQ(qcx::driver::PlanSourceWord(*gradientPlan), "fallback");
    EXPECT_NE(gradientPlan->coulomb.value, qcx::driver::CoulombBuilder::kQfmm);
    EXPECT_NE(gradientPlan->log.find("a fallback tier was demoted:"), std::string::npos);

    // A Hessian request admits only the exact direct plan: qfmm then ri_j_link
    // are both demoted, ending on the lean direct member.
    PlanRequest hessian = MakeWaterRequest(*input, *molecule, *basis);
    hessian.resolution.nBasis = 3000;
    hessian.hessianRequested = true;
    auto hessianPlan = qcx::driver::ResolvePlan(hessian, nullptr);
    ASSERT_TRUE(hessianPlan.has_value()) << hessianPlan.error().message;
    EXPECT_EQ(hessianPlan->coulomb.value, qcx::driver::CoulombBuilder::kDirect);
    EXPECT_EQ(hessianPlan->exchange.value, qcx::driver::ExchangeBuilder::kDirect);
    EXPECT_EQ(hessianPlan->resolved.kind, qcx::io::BuilderKind::kDirect);
    EXPECT_TRUE(hessianPlan->resolved.leanMember);
    EXPECT_NE(hessianPlan->log.find("a fallback tier was demoted:"), std::string::npos);
}

TEST(AlgorithmPlanTest, AQfmmPlanChargesItsDirectExchangeHalf) {
    auto input = ParseInput(WaterToml("fock_builder = \"qfmm\"\n"));
    ASSERT_TRUE(input.has_value()) << input.error().message;
    auto molecule = MakeWaterMolecule();
    ASSERT_TRUE(molecule.has_value());
    auto basis = LoadBasis("sto-3g", {1, 8});
    ASSERT_TRUE(basis.has_value());

    PlanRequest request = MakeWaterRequest(*input, *molecule, *basis);
    auto plan = qcx::driver::ResolvePlan(request, nullptr);
    ASSERT_TRUE(plan.has_value()) << plan.error().message;
    EXPECT_EQ(plan->coulomb.value, qcx::driver::CoulombBuilder::kQfmm);
    EXPECT_EQ(plan->exchange.value, qcx::driver::ExchangeBuilder::kDirect);

    auto qfmmCounts = qcx::integrals::CountQfmmWork(*molecule, *basis, AccuracyPreset::kNormal);
    ASSERT_TRUE(qfmmCounts.has_value());
    auto directCounts = qcx::integrals::CountDirectWork(*molecule, *basis, AccuracyPreset::kNormal);
    ASSERT_TRUE(directCounts.has_value());
    EXPECT_EQ(plan->counts.visits, qfmmCounts->visits + directCounts->visits);
    EXPECT_EQ(plan->counts.farPairs, qfmmCounts->farPairs);
    EXPECT_EQ(plan->counts.m2l, qfmmCounts->m2l);

    for (std::size_t i = 0; i < qcx::integrals::kPlanWorkBuckets; ++i)
    {
        EXPECT_EQ(plan->counts.wQ[i], qfmmCounts->wQ[i] + directCounts->wQ[i]);
    }
}

TEST(AlgorithmPlanTest, APureKohnShamFittedPlanChargesNoDirectExchange) {
    auto input = ParseInput(std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.7569503270127429, 0.58588227657553, 0.0], ["H", -0.7569503270127429, 0.58588227657553, 0.0]]

[basis]
orbital = "sto-3g"
aux = "def2-universal-jfit"

[method]
type = "rks"
functional = "pbe"
fock_builder = "ri_j_link"
accuracy = "kNormal"
)"));
    ASSERT_TRUE(input.has_value()) << input.error().message;
    auto molecule = MakeWaterMolecule();
    ASSERT_TRUE(molecule.has_value());
    auto basis = LoadBasis("sto-3g", {1, 8});
    ASSERT_TRUE(basis.has_value());
    auto auxBasis = LoadBasis("def2-universal-jfit", {1, 8});
    ASSERT_TRUE(auxBasis.has_value());

    PlanRequest request = MakeWaterRequest(*input, *molecule, *basis, &*auxBasis);
    request.resolution.nonHybridKohnSham = true;
    auto plan = qcx::driver::ResolvePlan(request, nullptr);
    ASSERT_TRUE(plan.has_value()) << plan.error().message;
    EXPECT_EQ(plan->coulomb.value, qcx::driver::CoulombBuilder::kRiJ);

    auto riCounts =
        qcx::integrals::CountRiWork(*molecule, *basis, *auxBasis, AccuracyPreset::kNormal, true);
    ASSERT_TRUE(riCounts.has_value());
    EXPECT_EQ(plan->counts.visits, riCounts->visits);
    EXPECT_EQ(plan->counts.pairs, riCounts->pairs);
    EXPECT_EQ(plan->counts.storeBytes, riCounts->storeBytes);
    EXPECT_EQ(plan->counts.wQ[0] + plan->counts.wQ[1] + plan->counts.wQ[2] + plan->counts.wQ[3], 0u)
        << "a pure Kohn-Sham run builds no exchange half, so no direct quartets are charged";
}

TEST(AlgorithmPlanTest, AHybridRiJLinkPlanChargesBothHalves) {
    auto input = ParseInput(std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.7569503270127429, 0.58588227657553, 0.0], ["H", -0.7569503270127429, 0.58588227657553, 0.0]]

[basis]
orbital = "sto-3g"
aux = "def2-universal-jfit"

[method]
type = "rhf"
fock_builder = "ri_j_link"
accuracy = "kNormal"
)"));
    ASSERT_TRUE(input.has_value()) << input.error().message;
    auto molecule = MakeWaterMolecule();
    ASSERT_TRUE(molecule.has_value());
    auto basis = LoadBasis("sto-3g", {1, 8});
    ASSERT_TRUE(basis.has_value());
    auto auxBasis = LoadBasis("def2-universal-jfit", {1, 8});
    ASSERT_TRUE(auxBasis.has_value());

    PlanRequest request = MakeWaterRequest(*input, *molecule, *basis, &*auxBasis);
    auto plan = qcx::driver::ResolvePlan(request, nullptr);
    ASSERT_TRUE(plan.has_value()) << plan.error().message;
    auto riCounts =
        qcx::integrals::CountRiWork(*molecule, *basis, *auxBasis, AccuracyPreset::kNormal, true);
    ASSERT_TRUE(riCounts.has_value());
    auto directCounts = qcx::integrals::CountDirectWork(*molecule, *basis, AccuracyPreset::kNormal);
    ASSERT_TRUE(directCounts.has_value());
    EXPECT_EQ(plan->counts.visits, riCounts->visits + directCounts->visits);
    EXPECT_EQ(plan->counts.pairs, directCounts->pairs);
    EXPECT_GT(plan->counts.storeBytes, 0u);
}

TEST(AlgorithmPlanTest, TheSyncKeepsTheCalibrationNoteAndTheLog) {
    auto input = ParseInput(WaterToml());
    ASSERT_TRUE(input.has_value());
    auto molecule = MakeWaterMolecule();
    ASSERT_TRUE(molecule.has_value());
    auto basis = LoadBasis("sto-3g", {1, 8});
    ASSERT_TRUE(basis.has_value());
    auto record = qcx::driver::ParseCalibrationRecord(ValidCalibrationText());
    ASSERT_TRUE(record.has_value()) << record.error().message;

    PlanRequest request = MakeWaterRequest(*input, *molecule, *basis);
    auto plan = qcx::driver::ResolvePlan(request, &*record);
    ASSERT_TRUE(plan.has_value()) << plan.error().message;
    EXPECT_EQ(qcx::driver::PlanSourceWord(*plan), "fallback");
    EXPECT_FALSE(plan->calibration.has_value());
    EXPECT_NE(plan->log.find("was not applied"), std::string::npos);

    const std::string before = plan->log;
    qcx::driver::SyncPlanAxesWithSelection(*plan, plan->resolved, *input);
    EXPECT_EQ(plan->log, before);
    EXPECT_NE(plan->log.find("was not applied"), std::string::npos);
    EXPECT_NE(plan->log.find("by the size ladder"), std::string::npos);
}

TEST(AlgorithmPlanTest, TheDriverRefusesAnRiPlanOverItsMemoryBudget) {
#if defined(_WIN32)
    GTEST_SKIP() << "the driver applies memory_cap_gib as a process-wide job-object cap on "
                    "Windows, which cannot be set below the test process's own commit; the "
                    "ResolvePlan budget refusal is covered in-process above";
#else
    auto input = ParseInput(std::string(R"(
[molecule]
charge = 0
multiplicity = 1
atoms = [["O", 0.0, 0.0, 0.0], ["H", 0.7569503270127429, 0.58588227657553, 0.0], ["H", -0.7569503270127429, 0.58588227657553, 0.0]]

[basis]
orbital = "sto-3g"
aux = "def2-universal-jfit"

[method]
type = "rhf"
fock_builder = "ri_j_link"
accuracy = "kNormal"

[resources]
memory_cap_gib = 0.000001
)"));
    ASSERT_TRUE(input.has_value()) << input.error().message;
    auto outcome = qcx::driver::RunDriverOutcome(*input);
    ASSERT_FALSE(outcome.has_value());
    EXPECT_EQ(outcome.error().id, qcx::driver::refusal::kPlanBudgetExceeded.id);
#endif
}
