#pragma once

/// \file
/// The response part of the plan: which builders an excited-state calculation
/// uses, where its trial vectors live and how many go into one builder call.
///
/// The builder families are not free. A response is the derivative of its
/// reference energy, so it has to use the approximation of the SCF; the two
/// axes record what follows from the reference and carry the source
/// `reference`. The store and the batch size change the cost and never the
/// states, so they are what is planned.
///
/// Every candidate is counted: the bytes in memory, the bytes on disk, the
/// builder calls and the bytes moved per iteration. Seconds need rates, and a
/// rate comes from a measured calibration record of the same machine and build
/// or it does not come at all. Without one the first candidate that fits the
/// budgets is taken, in a fixed order, and the plan says that it is a fallback.

#include "qcx/driver/algorithm_plan.hpp"
#include "qcx/driver/calibration_record.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/plan_counts.hpp"
#include "qcx/io/run_input.hpp"
#include "qcx/response/excitation_solver.hpp"
#include "qcx/response/paired_response.hpp"
#include "qcx/response/response_builder.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace qcx::driver {

/// \ingroup qcx-driver
/// The machine and build of a run, compared with the ones a calibration was
/// measured on.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct RunFingerprint {
    std::string cpu; ///< CPU description.
    std::string isa; ///< Vector instruction set.
    std::string qcxCommit; ///< The commit qcx was built from.
    std::size_t threads = 0; ///< Threads of the run.
};

/// \ingroup qcx-driver
/// What the response planner is asked.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ResponsePlanRequest {
    std::size_t basisFunctions = 0; ///< Basis functions.
    std::size_t dimension = 0; ///< Dimension of the rotation space.
    response::ExcitationMethod method = response::ExcitationMethod::kTda; ///< TDA or RPA.
    response::SpinCoupling coupling = response::SpinCoupling::kSinglet; ///< The spin channel.
    /// Roots, guard roots, subspace cap and iteration budget of the solver. Its
    /// block size and storage are ignored; they are the result.
    response::ExcitationOptions solver;
    bool exactExchange = true; ///< Whether the operator has an exchange part.
    response::ResponseCoulomb coulomb = response::ResponseCoulomb::kDirect; ///< Of the SCF.
    response::ResponseExchange exchange = response::ResponseExchange::kDirect; ///< Of the SCF.
    std::optional<qcx::io::StorageTier> store; ///< The user's choice: in memory or disk.
    bool diskAvailable = true; ///< Whether there is a directory for files.
    std::optional<std::size_t> batch; ///< The user's choice of trial vectors per call.
    std::optional<std::uint64_t> memoryBudgetBytes; ///< Memory limit.
    std::optional<std::uint64_t> diskBudgetBytes; ///< Limit of the trial-vector files.
    qcx::integrals::PlanCounts counts; ///< The planning pass's counts for one Fock build.
    qcx::integrals::AccuracyPreset accuracy =
        qcx::integrals::AccuracyPreset::kNormal; ///< Selects the rates of a calibration.
    RunFingerprint run; ///< Compared with the calibration's.
};

/// \ingroup qcx-driver
/// One store and batch size with its counted cost.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ResponsePlanCandidate {
    qcx::io::StorageTier store = qcx::io::StorageTier::kInMemory; ///< Place of the vectors.
    std::size_t batch = 0; ///< Trial vectors per operator call.
    /// Trial vectors in memory and the densities and matrices of one builder
    /// call. The work buffers of the integral code have their own cap and are
    /// not in it.
    std::uint64_t memoryBytes = 0;
    std::uint64_t diskBytes = 0; ///< Largest size of the files.
    std::uint64_t builderCalls = 0; ///< Builder calls per iteration.
    std::uint64_t readBytesPerIteration = 0; ///< Bytes read per iteration at a full subspace.
    std::uint64_t writtenBytesPerIteration = 0; ///< Bytes written per iteration.
    bool fits = true; ///< Whether both budgets hold.
    std::optional<double> predictedSeconds; ///< Only with an applied calibration.
};

/// \ingroup qcx-driver
/// The planned response.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ResponsePlan {
    PlanAxis<response::ResponseCoulomb> coulomb; ///< Coulomb family.
    PlanAxis<response::ResponseExchange> exchange; ///< Exchange family.
    PlanAxis<qcx::io::StorageTier> store; ///< Place of the trial vectors.
    PlanAxis<std::size_t> batch; ///< Trial vectors per operator call.
    std::size_t dimension = 0; ///< Dimension of the rotation space.
    std::size_t densitiesPerVector = 0; ///< Densities one trial vector needs.
    std::size_t vectorsPerIteration = 0; ///< Most trial vectors one iteration adds.
    ResponsePlanCandidate chosen; ///< The selected candidate.
    std::vector<ResponsePlanCandidate> candidates; ///< All of them, in the order of preference.
    std::optional<std::string> calibration; ///< The applied record, or empty.
    std::optional<int> nIter; ///< Iterations the prediction assumes; empty without one.
    std::string log; ///< One line for a reader, with the reason of a fallback.
};

/// Plans the store and the batch size of a response.
///
/// The candidates are the two stores with 32, 16, 8, 4, 2 and 1 vectors per
/// call, in memory first; a user's choice reduces them to the matching ones and
/// is never replaced. Without an applicable calibration the first one within the
/// budgets is taken. With one, the fastest predicted one is, and the earlier of
/// two equal ones. A calibration applies when its processor, instruction set,
/// commit and thread count are the run's, it has rates for the preset and an
/// iteration count under the method's name ("tda" or "rpa"), and the families
/// are ones its rates describe: direct or RI-J Coulomb with direct exchange.
/// The log names the first condition that does not hold.
/// \param request What is asked.
/// \param calibration A calibration record, or null.
/// \returns The plan, or an Error: `driver.plan.budget-exceeded` when no
/// candidate fits, with the smallest need; kInvalidArgument for an empty
/// rotation space, a batch of zero or a store that is neither memory nor disk.
/// \ingroup qcx-driver
qcx::Result<ResponsePlan> PlanResponse(const ResponsePlanRequest& request,
                                       const CalibrationRecord* calibration = nullptr);

/// The densities one trial vector sends to the two-electron builder.
/// \param method TDA or RPA.
/// \param coupling The spin channel.
/// \param exactExchange Whether the operator has an exchange part.
/// \returns The count; zero for a triplet or spin-flip channel without exchange.
/// \ingroup qcx-driver
std::size_t DensitiesPerTrialVector(response::ExcitationMethod method,
                                    response::SpinCoupling coupling,
                                    bool exactExchange) noexcept;

} // namespace qcx::driver
