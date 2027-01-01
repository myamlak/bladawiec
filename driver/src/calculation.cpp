// Calculation: the run driver's run behind a movable, snapshotting object.
// The contract is on the header; the comments here say why each step is the
// way it is.

#include "qcx/driver/calculation.hpp"

#include "internal/scf_state_capture.hpp"
#include "qcx/driver/refusals.hpp"
#include "qcx/driver/run_driver.hpp"
#include "qcx/io/validate_input.hpp"
#include "qcx/response/response_gradient.hpp"
#include "qcx/response/response_state.hpp"

#include <Eigen/Dense>
#include <cmath>
#include <string>
#include <utility>

namespace qcx::driver {

struct Calculation::State {
    qcx::io::RunInput input;
    std::uint64_t generation = 0;
    std::size_t runCount = 0;
    std::shared_ptr<const CalculationSnapshot> current;
    std::optional<qcx::io::RunResult> record;
};

namespace {

// The projector agreement a snapshot demands of the SCF's own density. The
// polished exit builds D from C, so the two agree to the rounding of one
// product; a fractional occupation or a density from another state differs
// at the size of an occupation, many orders above this.
constexpr double kProjectorTolerance = 1e-10;

Eigen::MatrixXd Projector(const Eigen::MatrixXd& coefficients, std::size_t occupied) {
    const auto columns = coefficients.leftCols(static_cast<Eigen::Index>(occupied));
    return columns * columns.transpose();
}

std::vector<double> RowMajor(const Eigen::MatrixXd& matrix) {
    std::vector<double> out(static_cast<std::size_t>(matrix.size()));
    std::size_t k = 0;

    for (Eigen::Index i = 0; i < matrix.rows(); ++i)
    {
        for (Eigen::Index j = 0; j < matrix.cols(); ++j)
        {
            out[k++] = matrix(i, j);
        }
    }

    return out;
}

qcx::Result<std::shared_ptr<const CalculationSnapshot>> MakeSnapshot(
    const internal::CapturedScfState& captured,
    const qcx::io::RunResult& record,
    const std::vector<std::size_t>& canonicalOrder,
    const qcx::io::RunInput& input,
    std::uint64_t generation,
    const std::optional<Eigen::MatrixXd>& hessianCartesian) {
    auto snapshot = std::make_shared<CalculationSnapshot>();
    snapshot->generation = generation;
    snapshot->method = input.method.method;
    snapshot->origin =
        captured.polished ? OrbitalOrigin::kPolished : OrbitalOrigin::kLoopDiagonalization;
    snapshot->restricted = captured.restricted;
    snapshot->numBasisFunctions = static_cast<std::size_t>(captured.coefficientsAlpha.rows());
    snapshot->numAlpha = captured.numAlpha;
    snapshot->numBeta = captured.numBeta;
    snapshot->coefficientsAlpha = captured.coefficientsAlpha;
    snapshot->coefficientsBeta = captured.coefficientsBeta;
    snapshot->orbitalEnergiesAlpha = captured.orbitalEnergiesAlpha;
    snapshot->orbitalEnergiesBeta = captured.orbitalEnergiesBeta;
    snapshot->totalEnergy = record.totalEnergyHartree;
    snapshot->converged = captured.converged;
    snapshot->iterations = captured.iterations;
    snapshot->fixedPointResidual = captured.fixedPointResidual;
    snapshot->canonicalOrder = canonicalOrder;

    // The densities are the coefficients' projectors, never the SCF's matrices:
    // this is what makes the snapshot unable to pair a density with orbitals of
    // another state. The restricted beta density is the alpha one by value, so
    // the spin sum is 2 C_occ C_occ^T exactly (x + x == 2x in IEEE).
    snapshot->densityAlpha = Projector(captured.coefficientsAlpha, captured.numAlpha);
    snapshot->densityBeta = captured.restricted
                                ? snapshot->densityAlpha
                                : Projector(captured.coefficientsBeta, captured.numBeta);

    const double scaleAlpha = std::max(1.0, snapshot->densityAlpha.norm());
    const double scaleBeta = std::max(1.0, snapshot->densityBeta.norm());
    const double residualAlpha = (snapshot->densityAlpha - captured.densityAlpha).norm();
    const double residualBeta = (snapshot->densityBeta - captured.densityBeta).norm();

    if (residualAlpha > kProjectorTolerance * scaleAlpha ||
        residualBeta > kProjectorTolerance * scaleBeta)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kCalculationDensityNotProjector,
            "calculation: the SCF density differs from the projector of its occupied "
            "orbitals by " +
                std::to_string(std::max(residualAlpha, residualBeta)) +
                " (Frobenius); a snapshot pairs a density only with the orbitals it is built "
                "from"));
    }

    // Input-order coordinates and gradient. Element c of canonicalOrder is the
    // input row of canonical atom c (RunReportFacts), the record's per-atom
    // vectors are canonical, and a consumer indexes by its own rows.
    const auto atoms = static_cast<Eigen::Index>(captured.coordinatesBohr.rows());
    snapshot->coordinatesBohr.resize(atoms, 3);

    for (Eigen::Index c = 0; c < atoms; ++c)
    {
        const auto row = static_cast<Eigen::Index>(canonicalOrder[static_cast<std::size_t>(c)]);
        snapshot->coordinatesBohr.row(row) = captured.coordinatesBohr.row(c);
    }

    if (record.properties.has_value() && record.properties->totalGradient.has_value())
    {
        const auto& canonical = record.properties->totalGradient->gradient;
        Eigen::VectorXd gradient(3 * atoms);

        for (Eigen::Index c = 0; c < atoms; ++c)
        {
            const auto row = static_cast<Eigen::Index>(canonicalOrder[static_cast<std::size_t>(c)]);

            for (Eigen::Index k = 0; k < 3; ++k)
            {
                gradient(3 * row + k) = canonical[static_cast<std::size_t>(3 * c + k)];
            }
        }

        snapshot->gradient = std::move(gradient);
    }

    if (hessianCartesian.has_value())
    {
        const auto dimension = 3 * atoms;

        if (hessianCartesian->rows() != dimension || hessianCartesian->cols() != dimension)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kCalculationHessianNotCaptured,
                "calculation: the captured Hessian is not a full Cartesian 3N by 3N matrix"));
        }

        Eigen::MatrixXd inputOrder(dimension, dimension);

        for (Eigen::Index c = 0; c < atoms; ++c)
        {
            const auto rowC =
                static_cast<Eigen::Index>(canonicalOrder[static_cast<std::size_t>(c)]);

            for (Eigen::Index d = 0; d < atoms; ++d)
            {
                const auto rowD =
                    static_cast<Eigen::Index>(canonicalOrder[static_cast<std::size_t>(d)]);

                for (Eigen::Index a = 0; a < 3; ++a)
                {
                    for (Eigen::Index b = 0; b < 3; ++b)
                    {
                        inputOrder(3 * rowC + a, 3 * rowD + b) =
                            (*hessianCartesian)(3 * c + a, 3 * d + b);
                    }
                }
            }
        }

        snapshot->hessianCartesian = std::move(inputOrder);
    }

    // The identity is the response module's own digest over the canonical
    // coordinates and the spin-summed density, in the row-major layout a
    // response state is built from, so the two compare directly.
    const std::vector<double> coordinates = RowMajor(captured.coordinatesBohr);
    const std::vector<double> density = RowMajor(snapshot->TotalDensity());
    auto identity = qcx::response::MakeResponseReferenceIdentity(coordinates, density);

    if (!identity.has_value())
    {
        return std::unexpected(identity.error());
    }

    snapshot->identity = CalculationIdentity{identity->geometry, identity->density};
    return std::shared_ptr<const CalculationSnapshot>(std::move(snapshot));
}

} // namespace

Calculation::Calculation(std::unique_ptr<State> state) : _state(std::move(state)) {}

Calculation::Calculation(Calculation&&) noexcept = default;
Calculation& Calculation::operator=(Calculation&&) noexcept = default;
Calculation::~Calculation() = default;

qcx::Result<Calculation> Calculation::Create(const qcx::io::RunInput& input) {
    const auto validation = qcx::io::ValidateInput(input);

    if (!validation.IsValid())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, validation.issues.front()});
    }

    auto state = std::make_unique<State>();
    state->input = input;
    return Calculation(std::move(state));
}

qcx::Result<void> Calculation::MoveTo(std::span<const std::array<double, 3>> coordinatesBohr,
                                      GuessPolicy policy) {
    auto& atoms = _state->input.molecule.atoms;

    if (coordinatesBohr.size() != atoms.size())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kCalculationMoveAtomCount,
                        "calculation: MoveTo was given " + std::to_string(coordinatesBohr.size()) +
                            " rows for " + std::to_string(atoms.size()) + " atoms"));
    }

    // Projection needs the cross-overlap between the two bases AND the
    // canonical renumbering at both geometries, which can differ (the molecule
    // orders atoms by position); it is the geometry optimiser's warm start,
    // served there, so it is refused by name until then rather than half-done.
    if (policy == GuessPolicy::kProjectPrevious)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kCalculationGuessProjection,
                        "calculation: GuessPolicy::kProjectPrevious is not served yet; "
                        "use kFresh"));
    }

    for (std::size_t a = 0; a < atoms.size(); ++a)
    {
        atoms[a].x = coordinatesBohr[a][0];
        atoms[a].y = coordinatesBohr[a][1];
        atoms[a].z = coordinatesBohr[a][2];
    }

    // The current snapshot is dropped, not changed: whoever holds it keeps a
    // valid object of the old generation.
    ++_state->generation;
    _state->current.reset();
    _state->record.reset();
    return {};
}

qcx::Result<void> Calculation::Evaluate(bool withGradient, bool withHessian) {
    qcx::io::RunInput input = _state->input;

    if (withGradient)
    {
        input.properties.totalGradient = true;
    }

    if (withHessian)
    {
        input.properties.captureHessianForCalculation = true;
    }

    internal::ScfStateSink sink;
    qcx::Result<RunOutcome> outcome;
    ++_state->runCount;
    {
        internal::ScopedScfStateCapture capture(sink);
        outcome = RunDriverOutcome(input);
    }

    if (!outcome.has_value())
    {
        return std::unexpected(outcome.error());
    }

    if (sink.publishCount != 1)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kCalculationStateNotCaptured,
            "calculation: the run's reference path published its SCF state " +
                std::to_string(sink.publishCount) + " times; a snapshot needs exactly one"));
    }

    auto snapshot = MakeSnapshot(sink.state,
                                 outcome->result,
                                 outcome->reportFacts.canonicalAtomOrder,
                                 _state->input,
                                 _state->generation,
                                 outcome->hessianCartesian);

    if (!snapshot.has_value())
    {
        return std::unexpected(snapshot.error());
    }

    _state->current = std::move(*snapshot);
    _state->record = std::move(outcome->result);
    return {};
}

qcx::Result<double> Calculation::Energy() {
    if (!_state->current)
    {
        auto evaluated = Evaluate(false, false);

        if (!evaluated.has_value())
        {
            return std::unexpected(evaluated.error());
        }
    }

    return _state->current->totalEnergy;
}

qcx::Result<Eigen::VectorXd> Calculation::Gradient() {
    if (!_state->current || !_state->current->gradient.has_value())
    {
        auto evaluated = Evaluate(true, false);

        if (!evaluated.has_value())
        {
            return std::unexpected(evaluated.error());
        }
    }

    return *_state->current->gradient;
}

qcx::Result<Eigen::MatrixXd> Calculation::Hessian() {
    if (!_state->current || !_state->current->hessianCartesian.has_value())
    {
        auto evaluated = Evaluate(false, true);

        if (!evaluated.has_value())
        {
            return std::unexpected(evaluated.error());
        }
    }

    if (!_state->current || !_state->current->hessianCartesian.has_value())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kCalculationHessianNotCaptured,
                        "calculation: the requested analytic Cartesian Hessian was not captured"));
    }

    return *_state->current->hessianCartesian;
}

qcx::Result<std::shared_ptr<const CalculationSnapshot>> Calculation::Snapshot() {
    if (!_state->current)
    {
        auto evaluated = Evaluate(false, false);

        if (!evaluated.has_value())
        {
            return std::unexpected(evaluated.error());
        }
    }

    return _state->current;
}

qcx::Result<void> Calculation::AdmitResponseState(const qcx::response::ResponseState& state) const {
    if (!_state->current)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kCalculationNoReference,
                        "calculation: generation " + std::to_string(_state->generation) +
                            " has no reference yet; evaluate before admitting derived state"));
    }

    const auto& identity = state.Identity();
    const CalculationIdentity theirs{identity.geometry, identity.density};

    if (!(theirs == _state->current->identity))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kCalculationStaleResponseState,
            std::string("calculation: the response state belongs to another reference (") +
                (theirs.geometry != _state->current->identity.geometry ? "geometry" : "density") +
                " digest differs from generation " + std::to_string(_state->generation) + ")"));
    }

    return {};
}

std::uint64_t Calculation::Generation() const noexcept {
    return _state->generation;
}

std::size_t Calculation::RunCount() const noexcept {
    return _state->runCount;
}

std::size_t Calculation::AtomCount() const noexcept {
    return _state->input.molecule.atoms.size();
}

const qcx::io::RunInput& Calculation::Input() const noexcept {
    return _state->input;
}

const std::optional<qcx::io::RunResult>& Calculation::Record() const noexcept {
    return _state->record;
}

} // namespace qcx::driver
