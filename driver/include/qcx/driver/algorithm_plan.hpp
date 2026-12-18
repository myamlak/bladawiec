#pragma once

/// \file
/// The algorithm plan: the SCF axes one run resolves before the SCF, the
/// calibrated cost model's inputs, and the fallback ladder.
///
/// A plan is a decision, not a substitution: every axis is either the user's
/// explicit choice (never demoted; an inadmissible explicit choice refuses by
/// name before the SCF, naming the alternative), the preset's, the model's,
/// or the fallback ladder's. The fallback ladder (`ResolvePlan(request,
/// nullptr)`) is the owner's 2026-09-13 size ladder, unchanged: the direct
/// family's lean member at nBasis <= 1000, ri_j_link up to 2000, qfmm above,
/// the non-hybrid Kohn-Sham promotion of ri_j_link, explicit device-less GPU
/// fallback retargeting and demotions disclosed. No calibration record is
/// installed in this tree, so every non-user axis resolves with
/// PlanSource::kFallback, every time prediction is absent, and the plan's log
/// line says so.
///
/// The deterministic planning pass (qcx::integrals::CountDirectWork,
/// CountRiWork, CountQfmmWork) counts the plan's work before the SCF; the
/// counts are recorded with every plan and carry no timing and no rate.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/driver/calibration_record.hpp"
#include "qcx/driver/selection_resolution.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/accuracy.hpp"
#include "qcx/integrals/plan_counts.hpp"
#include "qcx/io/run_input.hpp"
#include "qcx/molecule/molecule.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qcx::driver {

/// Where one plan axis's value came from.
/// \ingroup qcx-driver
enum class PlanSource : std::uint8_t {
    kUser = 0, ///< Fixed by the caller's explicit request.
    kPreset = 1, ///< Fixed by the preset (accuracy or method profile).
    kModel = 2, ///< Chosen by the calibrated cost model.
    kFallback = 3, ///< Chosen by the fallback ladder (no calibration installed).
};

/// \param source The plan source.
/// \returns Its record word ("user", "preset", "model", "fallback").
/// \ingroup qcx-driver
std::string_view ToString(PlanSource source) noexcept;

/// The Coulomb-half provider axis of a v1 plan.
/// \ingroup qcx-driver
enum class CoulombBuilder : std::uint8_t {
    kDirect = 0, ///< Exact screened quartets (direct, lean included).
    kRiJ = 1, ///< Density-fitted Coulomb half (the ri_j_link family's J).
    kQfmm = 2, ///< Multipole-expanded Coulomb half (the composed QFMM builder).
};

/// \param builder The Coulomb-half provider.
/// \returns Its record word ("direct", "ri_j", "qfmm").
/// \ingroup qcx-driver
std::string_view ToString(CoulombBuilder builder) noexcept;

/// The exchange-half provider axis of a v1 plan.
/// \ingroup qcx-driver
enum class ExchangeBuilder : std::uint8_t {
    kDirect = 0, ///< Exact screened quartets.
    kRiJk = 1, ///< Full-RI exchange half (ri_jk; explicit only, never ranked).
};

/// \param builder The exchange-half provider.
/// \returns Its record word ("direct", "ri_jk").
/// \ingroup qcx-driver
std::string_view ToString(ExchangeBuilder builder) noexcept;

/// The exchange screening axis of a v1 plan.
/// \ingroup qcx-driver
enum class ExchangeScreen : std::uint8_t {
    kQuartet = 0, ///< The Schwarz neighbour-list quartet screen (the default).
    kLink = 1, ///< The LinK candidate walk (not installed in this tree yet).
    kNone = 2, ///< No exchange screen (the exact unscreened contraction).
};

/// \param screen The exchange screen.
/// \returns Its record word ("quartet", "link", "none").
/// \ingroup qcx-driver
std::string_view ToString(ExchangeScreen screen) noexcept;

/// One plan axis: the chosen value, where it came from, and the model's
/// predicted seconds for the whole plan along this axis (absent in the
/// fallback: a fallback plan claims no prediction).
/// \ingroup qcx-driver
template <typename T> struct PlanAxis {
    T value{}; ///< The chosen value.
    PlanSource source = PlanSource::kFallback; ///< Where the value came from.
    std::optional<double> predictedSeconds; ///< Calibrated prediction, or nullopt.
};

/// The resolved plan: the A.4 axes plus the record block's remaining fields.
/// \ingroup qcx-driver
struct AlgorithmPlan {
    PlanAxis<CoulombBuilder> coulomb; ///< Coulomb-half provider.
    PlanAxis<ExchangeBuilder> exchange; ///< Exchange-half provider.
    PlanAxis<ExchangeScreen> exchangeScreen; ///< Exchange screen.
    PlanAxis<qcx::io::StorageTier> integralStore; ///< Where the integral working set lives.
    PlanAxis<qcx::io::StorageTier>
        responseStore; ///< Where the response store lives (v2 cost axis).
    PlanAxis<qcx::io::ExecutionBackend> device; ///< Execution backend.
    PlanAxis<std::size_t> responseBatch; ///< Response batch size (v2 cost axis).
    std::optional<std::string> calibration; ///< Installed calibration id, or nullopt.
    /// The record block's remaining fields (Q-723 section 3.5).
    int version = 1; ///< Plan record version.
    std::optional<double> estimatedSeconds; ///< Total prediction, or nullopt (fallback).
    std::optional<int> nIter; ///< Calibration iteration count, or nullopt.
    std::optional<int> crossoverIterations; ///< Iteration crossover, or nullopt.
    qcx::integrals::PlanCounts counts; ///< The planning pass's counted work.
    std::string log; ///< One human log line.
    /// The wiring resolution the plan decodes to (the existing builder
    /// selection surface; never serialized in the plan block).
    ResolvedBuilderSelection resolved;
    /// The admissible plans (the fallback prices none): axis label and
    /// predicted seconds when a calibration is installed.
    std::vector<std::string> admissiblePlans;
};

/// What the planner is asked. The builder ladder input carries the parsed
/// input, the probed sizes, the tier runnability and the topology; the
/// geometry pointers feed the planning-pass counts; the budgets and the
/// requested properties feed admissibility.
/// \ingroup qcx-driver
struct PlanRequest {
    SelectionResolutionInput resolution; ///< The builder ladder's own input.
    const qcx::molecule::Molecule* molecule = nullptr; ///< Molecule for the counts.
    const qcx::basisset::BasisSet* basisSet = nullptr; ///< Orbital basis for the counts.
    const qcx::basisset::BasisSet* auxBasisSet = nullptr; ///< Auxiliary basis when fitted.
    qcx::integrals::AccuracyPreset accuracy =
        qcx::integrals::AccuracyPreset::kNormal; ///< The run's accuracy preset.
    std::optional<std::uint64_t> memoryBudgetBytes; ///< Memory budget, when capped.
    std::optional<std::uint64_t> diskBudgetBytes; ///< Disk budget, when capped.
    bool gradientRequested = false; ///< The run requests a gradient.
    bool hessianRequested = false; ///< The run requests a Hessian.
    bool responseRequested = false; ///< The run requests a response property.
};

/// The plan's record word for its source: "fallback" when no axis came from
/// the model, "model" when no axis was user- or preset-fixed and at least one
/// was model-chosen, "mixed" when the model filled the rest of a partly fixed
/// plan.
/// \param plan The plan.
/// \returns "model", "mixed" or "fallback".
/// \ingroup qcx-driver
std::string_view PlanSourceWord(const AlgorithmPlan& plan) noexcept;

/// Resolves the run's plan. Deterministic: no timing, no randomness and a
/// fixed candidate order; an explicit choice is never demoted (an inadmissible
/// explicit choice refuses with driver.plan.explicit-inadmissible, naming the
/// alternative); an inadmissible fallback plan is demoted down the size
/// ladder with the reason recorded, so only admissible plans are priced; a
/// memory or disk budget that the counted store bytes exceed refuses with
/// driver.plan.budget-exceeded. The budget check covers the counted
/// integral-store bytes only (the dense 8 n_basis^2 n_aux tensor of a fitted
/// plan), never a peak-resident estimate, and the driver does not yet pass a
/// disk budget; the full counted peak-byte model and the disk budget are the
/// calibrated PR's prerequisites. Without an installed calibration
/// (\p calibration null) the fallback ladder runs: every non-user axis is
/// PlanSource::kFallback, predictedSeconds and estimatedSeconds are nullopt,
/// and the log line says so. A non-null \p calibration is not applied in this
/// version (the calibrated path lands with the measured record); the fallback
/// runs and the log line says the record was not applied.
/// \param request What the planner is asked.
/// \param calibration The installed calibration record, or nullptr.
/// \returns The plan, or an Error (a refusal error from the ladder or from
/// admissibility/budget).
/// \ingroup qcx-driver
qcx::Result<AlgorithmPlan> ResolvePlan(const PlanRequest& request,
                                       const CalibrationRecord* calibration = nullptr);

/// Re-reads the plan's builder axes from a resolved builder selection: the
/// driver may refine the selection after the plan resolution (a mixed
/// half-provider plan replaces the family, a certified-bound demotion lands
/// on the direct machinery member), and the recorded axes must name what
/// runs. The planned counts are NOT recomputed here: they belong to the
/// resolution-time plan (the ladder's pick), and the log line's suffix (a
/// calibration-not-applied note, the no-calibration clause) is preserved.
/// \param plan The plan whose coulomb/exchange/exchangeScreen/integralStore/
/// device values are updated.
/// \param selection The final resolved builder selection.
/// \param input The run input (the store and device explicitness).
/// \ingroup qcx-driver
void SyncPlanAxesWithSelection(AlgorithmPlan& plan,
                               const ResolvedBuilderSelection& selection,
                               const qcx::io::RunInput& input);

} // namespace qcx::driver
