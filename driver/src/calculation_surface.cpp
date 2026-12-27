// CalculationSurface: the lazy dual-interface adapter over a Calculation.

#include "qcx/driver/calculation_surface.hpp"

#include "qcx/driver/refusals.hpp"
#include "qcx/molecule/elements.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <string>
#include <utility>
#include <vector>

namespace qcx::driver {

namespace {

bool Has(qcx::molecule::HarmonicRequest request, qcx::molecule::HarmonicRequest flag) {
    return (static_cast<unsigned>(request) & static_cast<unsigned>(flag)) != 0U;
}

bool Has(procrustics::Request request, procrustics::Request flag) noexcept {
    return procrustics::HasRequest(request, flag);
}

procrustics::Status SurfaceStatus(const qcx::Error& error) noexcept {
    switch (error.code)
    {
    case qcx::ErrorCode::kInvalidArgument:
        return procrustics::Status::kInvalidArgument;
    case qcx::ErrorCode::kConvergenceFailure:
    case qcx::ErrorCode::kIOError:
    case qcx::ErrorCode::kDeviceError:
    case qcx::ErrorCode::kOutOfMemory:
    case qcx::ErrorCode::kInternalError:
        return procrustics::Status::kSurfaceFailed;
    default:
        return procrustics::Status::kUnsupported;
    }
}

std::string SurfaceErrorText(const qcx::Error& error) {
    if (error.id.empty())
    {
        return error.message;
    }

    return std::string(error.id) + ": " + error.message;
}

// The electronic-structure call failed at a well-formed geometry (the
// non-converged gradient reference is reported as kInvalidArgument with no
// named refusal). Procrustics distinguishes a bad request from a failed
// computation, so an unnamed argument error from the driver is a surface
// failure here.
qcx::Error ElectronicFailure(qcx::Error error) {
    if (error.code == qcx::ErrorCode::kInvalidArgument && error.id.empty())
    {
        error.code = qcx::ErrorCode::kConvergenceFailure;
    }

    return error;
}

} // namespace

CalculationSurface::CalculationSurface(Calculation& calculation,
                                       qcx::molecule::MolecularGeometry start,
                                       std::vector<double> startCoordinates,
                                       std::vector<int> atomicNumbers) :
    _calculation(&calculation), _start(std::move(start)),
    _startCoordinates(std::move(startCoordinates)), _lastCoordinates(_startCoordinates),
    _atomicNumbers(std::move(atomicNumbers)), _runCountAtCreate(calculation.RunCount()) {}

qcx::Result<CalculationSurface> CalculationSurface::Create(Calculation& calculation) {
    const auto& atoms = calculation.Input().molecule.atoms;

    if (atoms.empty())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "calculation surface: the molecule has no atoms"});
    }

    qcx::molecule::MolecularGeometry geometry;
    const auto n = static_cast<Eigen::Index>(atoms.size());
    geometry.coordinatesBohr.resize(n, 3);
    geometry.atomicNumbers.reserve(atoms.size());
    geometry.masses.reserve(atoms.size());
    geometry.massesPerDirection.reserve(3 * atoms.size());
    std::vector<double> startCoordinates;
    std::vector<int> atomicNumbers;
    startCoordinates.reserve(3 * atoms.size());
    atomicNumbers.reserve(atoms.size());

    for (std::size_t a = 0; a < atoms.size(); ++a)
    {
        const auto* element = qcx::molecule::FindElement(atoms[a].symbol);

        if (element == nullptr)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "calculation surface: unknown element " + atoms[a].symbol});
        }

        geometry.atomicNumbers.push_back(element->atomicNumber);
        geometry.masses.push_back(element->mostAbundantIsotopeMass);
        atomicNumbers.push_back(element->atomicNumber);
        const std::array<double, 3> xyz{atoms[a].x, atoms[a].y, atoms[a].z};

        for (int d = 0; d < 3; ++d)
        {
            geometry.coordinatesBohr(static_cast<Eigen::Index>(a), d) =
                xyz[static_cast<std::size_t>(d)];
            geometry.massesPerDirection.push_back(element->mostAbundantIsotopeMass);
            startCoordinates.push_back(xyz[static_cast<std::size_t>(d)]);
        }
    }

    // Do not evaluate here: the optimiser's first combined energy+gradient
    // request must be the one and only SCF at the start geometry.
    return CalculationSurface(
        calculation, std::move(geometry), std::move(startCoordinates), std::move(atomicNumbers));
}

qcx::Result<procrustics::SurfacePoint> CalculationSurface::EvaluatePoint(
    std::span<const double> coordinates, bool withGradient) {
    ++_surfaceCalls;
    const std::size_t expected = 3 * _calculation->AtomCount();

    if (coordinates.size() != expected)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "calculation surface: coordinate count does not equal 3N"});
    }

    for (double value : coordinates)
    {
        if (!std::isfinite(value))
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "calculation surface: coordinates must be finite"});
        }
    }

    const bool moved = !std::equal(
        coordinates.begin(), coordinates.end(), _lastCoordinates.begin(), _lastCoordinates.end());

    if (moved)
    {
        std::vector<std::array<double, 3>> rows(_calculation->AtomCount());

        for (std::size_t a = 0; a < rows.size(); ++a)
        {
            for (std::size_t d = 0; d < 3; ++d)
            {
                rows[a][d] = coordinates[3 * a + d];
            }
        }

        auto movedResult = _calculation->MoveTo(rows, GuessPolicy::kFresh);

        if (!movedResult.has_value())
        {
            return std::unexpected(movedResult.error());
        }

        _lastCoordinates.assign(coordinates.begin(), coordinates.end());
    }

    const std::size_t runsBefore = _calculation->RunCount();
    procrustics::SurfacePoint point;

    if (withGradient)
    {
        // Gradient first: this run also populates the energy in the snapshot.
        auto gradient = _calculation->Gradient();

        if (!gradient.has_value())
        {
            return std::unexpected(ElectronicFailure(gradient.error()));
        }

        if (static_cast<std::size_t>(gradient->size()) != expected || !gradient->allFinite())
        {
            return std::unexpected(qcx::Error{
                qcx::ErrorCode::kInternalError,
                "calculation surface: the driver returned a malformed or non-finite gradient"});
        }

        point.gradient.assign(gradient->data(), gradient->data() + gradient->size());
        point.fulfilled = procrustics::Request::kEnergy | procrustics::Request::kGradient;
    } else
    {
        auto energy = _calculation->Energy();

        if (!energy.has_value())
        {
            return std::unexpected(ElectronicFailure(energy.error()));
        }

        point.fulfilled = procrustics::Request::kEnergy;
    }

    auto energy = _calculation->Energy();

    if (!energy.has_value())
    {
        return std::unexpected(ElectronicFailure(energy.error()));
    }

    auto snapshot = _calculation->Snapshot();

    if (!snapshot.has_value())
    {
        return std::unexpected(snapshot.error());
    }

    if (!(*snapshot)->converged)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kConvergenceFailure,
                       "calculation surface: the electronic calculation did not converge"});
    }

    if (!std::isfinite(*energy))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError,
                       "calculation surface: the driver returned a non-finite energy"});
    }

    point.energy = *energy;
    point.converged = true;
    point.fingerprint = (*snapshot)->generation;
    const std::size_t runDelta = _calculation->RunCount() - runsBefore;

    if (runDelta > 1)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError,
                       "calculation surface: one Evaluate caused more than one SCF run"});
    }

    if (runDelta == 1)
    {
        ++_coldStartScfRuns;
    }

    return point;
}

procrustics::Status CalculationSurface::Evaluate(std::span<const double> coordinates,
                                                 procrustics::Request request,
                                                 procrustics::SurfacePoint& point,
                                                 std::string& message) {
    point = procrustics::SurfacePoint{};
    message.clear();

    if (request == procrustics::Request::kNone)
    {
        message = "calculation surface: empty Procrustics request";
        return procrustics::Status::kInvalidArgument;
    }

    if (Has(request, procrustics::Request::kHessian))
    {
        message = "calculation surface: analytic Hessian is not exposed by this adapter; "
                  "Procrustics may finite-difference the gradient";
        return procrustics::Status::kUnsupported;
    }

    auto evaluated = EvaluatePoint(coordinates, Has(request, procrustics::Request::kGradient));

    if (!evaluated.has_value())
    {
        message = SurfaceErrorText(evaluated.error());
        return SurfaceStatus(evaluated.error());
    }

    point = std::move(*evaluated);
    return procrustics::Status::kOk;
}

qcx::Result<qcx::molecule::HarmonicPoint> CalculationSurface::Evaluate(
    const qcx::molecule::MolecularGeometry& geometry, qcx::molecule::HarmonicRequest request) {
    using qcx::molecule::HarmonicRequest;

    if (geometry.atomicNumbers != _start.atomicNumbers ||
        static_cast<std::size_t>(geometry.coordinatesBohr.rows()) != _start.AtomCount() ||
        geometry.coordinatesBohr.cols() != 3)
    {
        return std::unexpected(qcx::Refuse(refusal::kCalculationSurfaceAtomOrder,
                                           "calculation surface: the geometry's atoms are not the "
                                           "calculation's, in its input order"));
    }

    if (Has(request, HarmonicRequest::kHessian))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kCalculationSurfaceHessian,
            "calculation surface: the analytic Hessian is not wired into this surface yet"));
    }

    if (!Has(request, HarmonicRequest::kEnergy) && !Has(request, HarmonicRequest::kGradient))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "calculation surface: the request asks for neither energy nor gradient"});
    }

    std::vector<double> coordinates(3 * _start.AtomCount());

    for (std::size_t a = 0; a < _start.AtomCount(); ++a)
    {
        for (std::size_t d = 0; d < 3; ++d)
        {
            coordinates[3 * a + d] = geometry.coordinatesBohr(static_cast<Eigen::Index>(a),
                                                              static_cast<Eigen::Index>(d));
        }
    }

    auto evaluated = EvaluatePoint(coordinates, Has(request, HarmonicRequest::kGradient));

    if (!evaluated.has_value())
    {
        return std::unexpected(evaluated.error());
    }

    qcx::molecule::HarmonicPoint point;
    point.energy = evaluated->energy;
    point.converged = evaluated->converged;

    if (Has(request, HarmonicRequest::kGradient))
    {
        point.gradient = Eigen::Map<const Eigen::VectorXd>(
            evaluated->gradient.data(), static_cast<Eigen::Index>(evaluated->gradient.size()));
        point.fulfilled = point.fulfilled | HarmonicRequest::kGradient;
    }

    if (Has(request, HarmonicRequest::kEnergy))
    {
        point.fulfilled = point.fulfilled | HarmonicRequest::kEnergy;
    }

    return point;
}

const qcx::molecule::MolecularGeometry& CalculationSurface::EquilibriumGeometry() const {
    return _start;
}

const std::vector<double>& CalculationSurface::StartCoordinates() const noexcept {
    return _startCoordinates;
}

const std::vector<int>& CalculationSurface::AtomicNumbers() const noexcept {
    return _atomicNumbers;
}

CalculationSurface::Counts CalculationSurface::GetCounts() const noexcept {
    return Counts{_surfaceCalls,
                  _calculation->RunCount() - _runCountAtCreate,
                  _coldStartScfRuns,
                  _warmStartScfRuns};
}

} // namespace qcx::driver
