// The potential-surface adapter over a Calculation: the seam the geometry
// optimiser (Phase 6) drives through molecule::HarmonicInterface, so the
// optimiser never names a driver type.

#pragma once

#include "qcx/driver/calculation.hpp"
#include "qcx/error.hpp"
#include "qcx/molecule/harmonic.hpp"

namespace qcx::driver {

/// Adapts a Calculation to molecule::HarmonicInterface.
///
/// Geometries are in the calculation's INPUT atom order (the order of the
/// run input's rows), which is the order a consumer wrote; the canonical
/// renumbering stays inside the calculation. Evaluate is MoveTo followed by
/// Energy and, when asked, Gradient, so its gradient is bitwise the
/// calculation's own.
/// \ingroup qcx-driver
class CalculationSurface final : public qcx::molecule::HarmonicInterface {
public:
    /// \param calculation The calculation to drive; it must outlive the
    /// surface. Its current geometry becomes the surface's equilibrium
    /// geometry, and is evaluated once to learn the atom order.
    /// \returns The surface, or the calculation's first evaluation's error.
    static qcx::Result<CalculationSurface> Create(Calculation& calculation);

    /// \param geometry Coordinates in Bohr, input atom order, the same
    /// elements as the calculation's.
    /// \param request Energy, gradient, Hessian, or any combination.
    /// \returns The point, or `driver.calculation-surface.atom-order`,
    /// `driver.vibration.hessian-not-full-cartesian`, or the calculation's
    /// refusal.
    qcx::Result<qcx::molecule::HarmonicPoint> Evaluate(
        const qcx::molecule::MolecularGeometry& geometry,
        qcx::molecule::HarmonicRequest request) override;

    /// \returns The geometry the surface was created at, input atom order.
    const qcx::molecule::MolecularGeometry& EquilibriumGeometry() const override;

private:
    CalculationSurface(Calculation& calculation, qcx::molecule::MolecularGeometry start);
    Calculation* _calculation;
    qcx::molecule::MolecularGeometry _start;
};

} // namespace qcx::driver
