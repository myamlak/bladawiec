// The potential-surface adapter over a Calculation: the seam the geometry
// optimiser (Phase 6) drives through molecule::HarmonicInterface and the
// Procrustics v1 Surface.

#pragma once

#include "qcx/driver/calculation.hpp"
#include "qcx/error.hpp"
#include "qcx/molecule/harmonic.hpp"

#include <cstddef>
#include <procrustics/optimizer.hpp>
#include <span>
#include <string>
#include <vector>

namespace qcx::driver {

/// One Calculation exposed through both qcx's vibrational interface and the
/// Procrustics v1 geometry-optimisation Surface.
///
/// Geometries are in the calculation's INPUT atom order (the order of the
/// run input's rows), which is the order a consumer wrote; the canonical
/// renumbering stays inside the calculation. Create() is deliberately lazy:
/// it reads the input geometry and starts no SCF. A combined energy+gradient
/// request runs Gradient() first, so the energy then comes from the same
/// generation.
/// \ingroup qcx-driver
class CalculationSurface final : public qcx::molecule::HarmonicInterface,
                                 public procrustics::Surface {
public:
    /// The surface and SCF counters of one optimisation.
    /// \ingroup qcx-driver
    struct Counts {
        std::size_t surfaceCalls = 0; ///< Procrustics/HarmonicInterface evaluations.
        std::size_t scfRuns = 0; ///< Driver runs performed over the surface's life.
        std::size_t coldStartScfRuns = 0; ///< Runs started from the input guess.
        /// Runs seeded by a projected previous density. Projected starts are
        /// not implemented in this slice, so the counter stays zero rather
        /// than relabelling a cold start as warm.
        std::size_t warmStartScfRuns = 0;
    };

    /// \param calculation The calculation to drive; it must outlive the
    /// surface. Its current input geometry becomes the surface's equilibrium
    /// geometry. No SCF is performed here.
    /// \returns The surface, or the calculation's first evaluation's error.
    static qcx::Result<CalculationSurface> Create(Calculation& calculation);

    /// qcx HarmonicInterface entry. A Hessian retains its named refusal;
    /// energy and gradient semantics are unchanged.
    /// \param geometry Coordinates in Bohr, input atom order, the same
    /// elements as the calculation's.
    /// \param request Energy, gradient, or both; a Hessian is refused by name.
    /// \returns The point, or `driver.calculation-surface.atom-order`,
    /// `driver.calculation-surface.hessian`, or the calculation's refusal.
    qcx::Result<qcx::molecule::HarmonicPoint> Evaluate(
        const qcx::molecule::MolecularGeometry& geometry,
        qcx::molecule::HarmonicRequest request) override;

    /// Procrustics v1 Surface entry. A finite-difference wrapper obtains
    /// Hessians by repeated gradient evaluations when this method returns
    /// Status::kUnsupported for Request::kHessian.
    /// \param coordinates Cartesian, Bohr, atom-major, 3N, input atom order.
    /// \param request Which results to produce.
    /// \param point Receives the results.
    /// \param message Receives a human-readable explanation on a non-ok status.
    /// \returns The mapped Procrustics status.
    procrustics::Status Evaluate(std::span<const double> coordinates,
                                 procrustics::Request request,
                                 procrustics::SurfacePoint& point,
                                 std::string& message) override;

    /// \returns The geometry the surface was created at, input atom order.
    const qcx::molecule::MolecularGeometry& EquilibriumGeometry() const override;

    /// \returns The start coordinates, flat 3N in input atom order, Bohr.
    const std::vector<double>& StartCoordinates() const noexcept;
    /// \returns The atomic numbers in input atom order.
    const std::vector<int>& AtomicNumbers() const noexcept;
    /// \returns The surface and SCF counters.
    Counts GetCounts() const noexcept;

private:
    CalculationSurface(Calculation& calculation,
                       qcx::molecule::MolecularGeometry start,
                       std::vector<double> startCoordinates,
                       std::vector<int> atomicNumbers);

    qcx::Result<procrustics::SurfacePoint> EvaluatePoint(std::span<const double> coordinates,
                                                         bool withGradient);

    Calculation* _calculation = nullptr;
    qcx::molecule::MolecularGeometry _start;
    std::vector<double> _startCoordinates;
    std::vector<double> _lastCoordinates;
    std::vector<int> _atomicNumbers;
    std::size_t _surfaceCalls = 0;
    std::size_t _coldStartScfRuns = 0;
    std::size_t _warmStartScfRuns = 0;
    std::size_t _runCountAtCreate = 0;
};

} // namespace qcx::driver
