// Geometry optimisation: Procrustics options, surface calls and run record.

#include "internal/geometry_optimization.hpp"

#include "internal/procrustics_symmetry.hpp"
#include "qcx/driver/calculation.hpp"
#include "qcx/driver/calculation_surface.hpp"
#include "qcx/driver/refusals.hpp"
#include "qcx/error.hpp"

#include <algorithm>
#include <cmath>
#include <optional>
#include <procrustics/optimizer.hpp>
#include <string>
#include <utility>
#include <vector>

namespace qcx::driver::internal {
namespace {

// Procrustics sees coordinates centred at the COM so its symmetry operations
// are rotations about the origin; the CalculationSurface underneath receives
// the input-frame coordinates, so the run record and final snapshot are in
// the frame the file wrote.
class CenteredSurface final : public procrustics::Surface {
public:
    CenteredSurface(CalculationSurface& inner, const Eigen::Vector3d& centerOfMass) :
        _inner(inner), _centerOfMass(centerOfMass) {}

    procrustics::Status Evaluate(std::span<const double> coordinates,
                                 procrustics::Request request,
                                 procrustics::SurfacePoint& point,
                                 std::string& message) override {
        std::vector<double> absolute(coordinates.size());

        for (std::size_t i = 0; i < coordinates.size(); ++i)
        {
            absolute[i] = coordinates[i] + _centerOfMass(static_cast<Eigen::Index>(i % 3));
        }

        return _inner.Evaluate(absolute, request, point, message);
    }

private:
    CalculationSurface& _inner;
    Eigen::Vector3d _centerOfMass;
};

procrustics::OptimizerOptions MakeOptimizerOptions(const qcx::io::RunOptimizationInput& input) {
    procrustics::OptimizerOptions out;
    out.target = input.target == "transition_state" ? procrustics::Target::kTransitionState
                                                    : procrustics::Target::kMinimum;
    out.coordinates =
        input.coordinates == "tric"                 ? procrustics::Coordinates::kTric
        : input.coordinates == "redundant_internal" ? procrustics::Coordinates::kRedundantInternal
        : input.coordinates == "cartesian"          ? procrustics::Coordinates::kCartesian
                                                    : procrustics::Coordinates::kCartesianLbfgs;
    out.profile = input.profile == "loose"       ? procrustics::Profile::kLoose
                  : input.profile == "default"   ? procrustics::Profile::kDefault
                  : input.profile == "verytight" ? procrustics::Profile::kVeryTight
                                                 : procrustics::Profile::kTight;
    out.modelHessian = input.modelHessian == "unit" ? procrustics::ModelHessianKind::kUnit
                                                    : procrustics::ModelHessianKind::kLindh;
    out.invariance = procrustics::Invariance::kRigidBody;
    out.maxIterations = static_cast<std::size_t>(input.maxIterations);
    out.trustRadius = input.trustRadius;
    out.minTrustRadius = input.minTrustRadius;
    out.maxTrustRadius = input.maxTrustRadius;
    return out;
}

qcx::Error ProcrusticsFailure(const procrustics::OptimizationResult& result, bool transitionState) {
    const char* rawReason = procrustics::ReasonId(result.reason);
    const std::string reasonId = rawReason == nullptr ? std::string() : std::string(rawReason);
    std::string detail = reasonId.empty() ? std::string("no Procrustics reason id") : reasonId;

    if (!result.message.empty())
    {
        detail += ": " + result.message;
    }

    const std::string message = "geometry optimisation: " + detail;

    switch (result.reason)
    {
    case procrustics::Reason::kStepLimit:
    case procrustics::Reason::kTrustCollapse:
    case procrustics::Reason::kGradientInconsistent:
        return qcx::Refuse(refusal::kGeometryOptimizationNotConverged, message);
    case procrustics::Reason::kSurfaceNotConverged:
    case procrustics::Reason::kSurfaceError:
    case procrustics::Reason::kStartNotConverged:
        return qcx::Refuse(refusal::kGeometryOptimizationSurfaceFailed, message);
    case procrustics::Reason::kSymmetryInconsistent:
        return qcx::Refuse(refusal::kGeometryOptimizationSymmetryInconsistent, message);
    case procrustics::Reason::kConstraintDependent:
    case procrustics::Reason::kConstraintInfeasible:
    case procrustics::Reason::kConstraintDegenerate:
    case procrustics::Reason::kConstraintsUnsupported:
        return qcx::Refuse(refusal::kGeometryOptimizationConstraintsUnsupported, message);
    case procrustics::Reason::kInvalidStart:

        if (transitionState)
        {
            return qcx::Refuse(refusal::kGeometryOptimizationTsStartInvalid, message);
        }

        return qcx::Error{qcx::ErrorCode::kInvalidArgument, message};
    case procrustics::Reason::kInvalidInput:
        return qcx::Error{qcx::ErrorCode::kInvalidArgument, message};
    case procrustics::Reason::kEigenFailure:
        return qcx::Error{qcx::ErrorCode::kInternalError, message};
    case procrustics::Reason::kNone:

        if (result.status == procrustics::Status::kOk)
        {
            return qcx::Error{qcx::ErrorCode::kInternalError,
                              "geometry optimisation: a successful status carried no reason"};
        }

        break;
    case procrustics::Reason::kTransitionStateUnsupported:
    case procrustics::Reason::kNonInvariantInternals:
    case procrustics::Reason::kThermoImaginaryMode:
    case procrustics::Reason::kVpt2NotMinimum:
    case procrustics::Reason::kVpt2DegenerateModes:
    case procrustics::Reason::kRootLost:
        break;
    }

    switch (result.status)
    {
    case procrustics::Status::kOk:
        return qcx::Error{qcx::ErrorCode::kInternalError, message};
    case procrustics::Status::kInvalidArgument:
        return qcx::Error{qcx::ErrorCode::kInvalidArgument, message};
    case procrustics::Status::kNotConverged:
        return qcx::Refuse(refusal::kGeometryOptimizationNotConverged, message);
    case procrustics::Status::kSurfaceFailed:
        return qcx::Refuse(refusal::kGeometryOptimizationSurfaceFailed, message);
    case procrustics::Status::kUnsupported:
        return qcx::Refuse(refusal::kGeometryOptimizationConstraintsUnsupported, message);
    }

    return qcx::Error{qcx::ErrorCode::kInternalError, message};
}

qcx::io::RunOptimization BuildOptimizationRecord(
    const qcx::io::RunOptimizationInput& input,
    const procrustics::OptimizationResult& result,
    const CalculationSurface::Counts& counts,
    const std::vector<double>& finalCoordinates,
    const std::vector<double>& finalGradient,
    const std::optional<qcx::io::RunOptimizationSymmetry>& symmetry) {
    qcx::io::RunOptimization out;
    out.target = input.target;
    out.status = "converged";
    out.reasonId = procrustics::ReasonId(result.reason);
    out.message = result.message;
    out.energyHartree = result.energy;
    out.finalCoordinatesBohr = finalCoordinates;
    out.finalGradientEhPerBohr =
        finalGradient.size() == finalCoordinates.size() ? finalGradient : result.gradient;
    out.symmetry = symmetry;
    out.surfaceCalls = counts.surfaceCalls;
    out.scfRuns = counts.scfRuns;
    out.warmStartScfRuns = counts.warmStartScfRuns;
    out.coldStartScfRuns = counts.coldStartScfRuns;
    out.notes = qcx::io::RunOptimizationNotes{result.notes.backTransformFallbacks,
                                              result.notes.rejectedSteps,
                                              result.notes.skippedUpdates,
                                              result.notes.gradientOnlySteps,
                                              result.notes.hessianRefusals,
                                              result.notes.coordinateRebuilds,
                                              result.notes.symmetryCorrectionsAbove1e6};
    out.trajectory.reserve(result.trajectory.size());

    for (const auto& step : result.trajectory)
    {
        qcx::io::RunOptimizationStep row;
        row.energyHartree = step.energy;
        row.maxForceEhPerBohr = step.maxForce;
        row.rmsForceEhPerBohr = step.rmsForce;
        row.maxStepBohr = step.maxStep;
        row.rmsStepBohr = step.rmsStep;
        row.trustRadius = step.trustRadius;
        row.predictedEnergyChangeHartree = step.predicted;
        row.actualEnergyChangeHartree = step.actual;
        row.rejected = step.rejected;
        row.updateSkipped = step.updateSkipped;
        row.gradientOnly = step.gradientOnly;
        row.negativeEigenvalues = step.negativeEigenvalues;
        row.followedMode = step.followedMode;
        row.fingerprint = step.fingerprint;
        out.trajectory.push_back(row);
    }

    return out;
}

} // namespace

qcx::Result<RunOutcome> RunGeometryOptimization(
    const qcx::io::RunInput& input, const qcx::backend::ExecutionContext* executionContext) {
    if (executionContext != nullptr && executionContext->Size() > 1)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kGeometryOptimizationDistributedUnserved,
                        "geometry optimisation: v1 runs through the serial Calculation surface; "
                        "distributed execution is not served"));
    }

    if (input.optimization.target == "transition_state" &&
        input.optimization.coordinates == "cartesian_lbfgs")
    {
        return std::unexpected(qcx::Refuse(
            refusal::kGeometryOptimizationTsLbfgsUnserved,
            "geometry optimisation: Procrustics v1 routes cartesian_lbfgs through its "
            "minimum-only L-BFGS path; transition states need an RFO/P-RFO coordinate route"));
    }

    qcx::io::RunInput singlePoint = input;
    singlePoint.optimization.run = false;
    singlePoint.properties.totalGradient = true;
    auto calculation = Calculation::Create(singlePoint);

    if (!calculation.has_value())
    {
        return std::unexpected(calculation.error());
    }

    auto surface = CalculationSurface::Create(*calculation);

    if (!surface.has_value())
    {
        return std::unexpected(surface.error());
    }

    auto symmetry = BuildProcrusticsSymmetry(input.molecule);

    if (!symmetry.has_value())
    {
        return std::unexpected(symmetry.error());
    }

    procrustics::OptimizerOptions options = MakeOptimizerOptions(input.optimization);
    options.symmetry = symmetry->operations;
    const bool centered = !symmetry->operations.empty();
    std::vector<double> startCoordinates = surface->StartCoordinates();

    if (centered)
    {
        for (std::size_t a = 0; a + 2 < startCoordinates.size(); a += 3)
        {
            startCoordinates[a] -= symmetry->centerOfMassBohr.x();
            startCoordinates[a + 1] -= symmetry->centerOfMassBohr.y();
            startCoordinates[a + 2] -= symmetry->centerOfMassBohr.z();
        }
    }

    CenteredSurface centeredSurface(*surface, symmetry->centerOfMassBohr);
    procrustics::Surface& optimizerSurface =
        centered ? static_cast<procrustics::Surface&>(centeredSurface)
                 : static_cast<procrustics::Surface&>(*surface);
    procrustics::OptimizationResult result = procrustics::Optimize(
        optimizerSurface, startCoordinates, surface->AtomicNumbers(), options);
    const bool converged =
        result.status == procrustics::Status::kOk && result.reason == procrustics::Reason::kNone;

    if (!converged)
    {
        return std::unexpected(
            ProcrusticsFailure(result, input.optimization.target == "transition_state"));
    }

    std::vector<double> finalCoordinates = result.coordinates;

    if (centered)
    {
        for (std::size_t a = 0; a + 2 < finalCoordinates.size(); a += 3)
        {
            finalCoordinates[a] += symmetry->centerOfMassBohr.x();
            finalCoordinates[a + 1] += symmetry->centerOfMassBohr.y();
            finalCoordinates[a + 2] += symmetry->centerOfMassBohr.z();
        }
    }

    procrustics::SurfacePoint finalPoint;
    std::string message;
    const procrustics::Status finalStatus =
        surface->Evaluate(finalCoordinates,
                          procrustics::Request::kEnergy | procrustics::Request::kGradient,
                          finalPoint,
                          message);

    if (finalStatus != procrustics::Status::kOk || !finalPoint.converged ||
        finalPoint.gradient.size() != result.coordinates.size())
    {
        return std::unexpected(qcx::Refuse(refusal::kGeometryOptimizationSurfaceFailed,
                                           "geometry optimisation: final point evaluation failed" +
                                               (message.empty() ? std::string() : ": " + message)));
    }

    const auto& record = calculation->Record();

    if (!record.has_value())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "geometry optimisation: the final evaluation left no "
                                          "run record"});
    }

    std::optional<qcx::io::RunOptimizationSymmetry> symmetryRecord;

    if (!symmetry->operations.empty())
    {
        qcx::io::RunOptimizationSymmetry block;
        block.detectedPointGroup = symmetry->detectedPointGroup;
        block.computationalPointGroup = symmetry->computationalPointGroup;
        block.detectedElementCount = symmetry->detectedElementCount;
        block.operationsUsed = symmetry->operations.size();
        block.groupOrder = result.symmetryGroupOrder;
        block.operationsClosed = symmetry->operationsClosed && result.symmetryClosed;
        block.projectionApplied = symmetry->projectionApplied;
        block.startProjectionMaxDisplacementBohr = result.symmetryStartDisplacement;
        block.startGradientAsymmetry = result.symmetryStartGradientAsymmetry;
        block.maximumStepCorrectionBohr = result.symmetryMaxStepCorrection;
        symmetryRecord = std::move(block);
    }

    RunOutcome outcome;
    outcome.result = *record;
    outcome.result.optimization = BuildOptimizationRecord(input.optimization,
                                                          result,
                                                          surface->GetCounts(),
                                                          finalCoordinates,
                                                          finalPoint.gradient,
                                                          symmetryRecord);
    outcome.json = qcx::io::SerializeRunResultJson(outcome.result);
    outcome.reportFacts = calculation->ReportFacts();
    return outcome;
}

} // namespace qcx::driver::internal
