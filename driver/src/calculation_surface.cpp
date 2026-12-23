// CalculationSurface: MoveTo + Energy/Gradient behind HarmonicInterface.

#include "qcx/driver/calculation_surface.hpp"

#include "qcx/driver/refusals.hpp"
#include "qcx/molecule/elements.hpp"

#include <array>
#include <string>
#include <utility>
#include <vector>

namespace qcx::driver {

namespace {

bool Has(qcx::molecule::HarmonicRequest request, qcx::molecule::HarmonicRequest flag) {
    return (static_cast<unsigned>(request) & static_cast<unsigned>(flag)) != 0U;
}

} // namespace

CalculationSurface::CalculationSurface(Calculation& calculation,
                                       qcx::molecule::MolecularGeometry start) :
    _calculation(&calculation), _start(std::move(start)) {}

qcx::Result<CalculationSurface> CalculationSurface::Create(Calculation& calculation) {
    auto snapshot = calculation.Snapshot();

    if (!snapshot.has_value())
    {
        return std::unexpected(snapshot.error());
    }

    // Input order throughout: the elements come from the input's rows and the
    // coordinates from the snapshot, which stores them in input order. The
    // masses are the most-abundant isotopes, which is what a molecule built
    // with isotopicMass = 0 resolves to.
    const auto& atoms = calculation.Input().molecule.atoms;
    qcx::molecule::MolecularGeometry geometry;
    geometry.coordinatesBohr = (*snapshot)->coordinatesBohr;
    geometry.atomicNumbers.reserve(atoms.size());
    geometry.masses.reserve(atoms.size());
    geometry.massesPerDirection.reserve(3 * atoms.size());

    for (const auto& atom : atoms)
    {
        const auto* element = qcx::molecule::FindElement(atom.symbol);

        if (element == nullptr)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "calculation surface: unknown element " + atom.symbol});
        }

        geometry.atomicNumbers.push_back(element->atomicNumber);
        geometry.masses.push_back(element->mostAbundantIsotopeMass);

        for (int d = 0; d < 3; ++d)
        {
            geometry.massesPerDirection.push_back(element->mostAbundantIsotopeMass);
        }
    }

    return CalculationSurface(calculation, std::move(geometry));
}

qcx::Result<qcx::molecule::HarmonicPoint> CalculationSurface::Evaluate(
    const qcx::molecule::MolecularGeometry& geometry, qcx::molecule::HarmonicRequest request) {
    using qcx::molecule::HarmonicRequest;

    if (geometry.atomicNumbers != _start.atomicNumbers ||
        static_cast<std::size_t>(geometry.coordinatesBohr.rows()) != _start.AtomCount() ||
        geometry.coordinatesBohr.cols() != 3)
    {
        return std::unexpected(qcx::Refuse(refusal::kCalculationSurfaceAtomOrder,
                                           "calculation surface: the geometry's atoms are not "
                                           "the calculation's, in its input order"));
    }

    if (Has(request, HarmonicRequest::kHessian))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kCalculationSurfaceHessian,
            "calculation surface: the analytic Hessian is not wired into this surface yet"));
    }

    std::vector<std::array<double, 3>> rows(_start.AtomCount());

    for (std::size_t a = 0; a < rows.size(); ++a)
    {
        for (int d = 0; d < 3; ++d)
        {
            rows[a][static_cast<std::size_t>(d)] =
                geometry.coordinatesBohr(static_cast<Eigen::Index>(a), d);
        }
    }

    auto moved = _calculation->MoveTo(rows);

    if (!moved.has_value())
    {
        return std::unexpected(moved.error());
    }

    qcx::molecule::HarmonicPoint point;
    unsigned fulfilled = static_cast<unsigned>(HarmonicRequest::kEnergy);

    // A gradient request runs the driver once with the gradient on; the energy
    // then comes from that same run's snapshot. Energy first would run a
    // second SCF for the gradient.
    if (Has(request, HarmonicRequest::kGradient))
    {
        auto gradient = _calculation->Gradient();

        if (!gradient.has_value())
        {
            return std::unexpected(gradient.error());
        }

        point.gradient = std::move(*gradient);
        fulfilled |= static_cast<unsigned>(HarmonicRequest::kGradient);
    }

    auto energy = _calculation->Energy();

    if (!energy.has_value())
    {
        return std::unexpected(energy.error());
    }

    point.energy = *energy;

    auto snapshot = _calculation->Snapshot();

    if (!snapshot.has_value())
    {
        return std::unexpected(snapshot.error());
    }

    point.converged = (*snapshot)->converged;
    point.fulfilled = static_cast<HarmonicRequest>(fulfilled);
    return point;
}

const qcx::molecule::MolecularGeometry& CalculationSurface::EquilibriumGeometry() const {
    return _start;
}

} // namespace qcx::driver
