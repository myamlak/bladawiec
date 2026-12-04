// The run driver's hand-off of its converged SCF state to Calculation.
//
// The run record carries energies and properties, not orbitals: a caller that
// needs the coefficients the energy came from - Calculation's snapshot - has
// to receive them from the run itself. Re-running the SCF outside the driver
// would be a second code path whose numbers could drift from `qcx run`, so
// the driver publishes the state it already holds at the one point each
// reference path produces it, and Calculation runs the driver unchanged.
//
// The sink is a thread-local pointer set for the duration of one
// RunDriverOutcome call by ScopedScfStateCapture. A run with no capture in
// scope (every `qcx run`) pays one null test per SCF. The pointer lives in
// run_driver.cpp, so the shared image holds one copy. Nested SCFs a run makes
// for its properties (Fukui ions, NOCV fragments) go through other runners
// and never publish; the count still guards the one-publish rule, and
// Calculation refuses a run that published anything but exactly once.

#pragma once

#include <Eigen/Dense>
#include <cstddef>

namespace qcx::driver::internal {

/// The reference state one driver run converged, as the SCF returned it.
struct CapturedScfState {
    bool restricted = true; ///< One spatial orbital set (RHF/RKS) or two (UHF/UKS/ROHF/ROKS).
    bool polished = true; ///< The coefficients are F[D_returned]'s eigenvectors (HF paths);
                          ///< false on the seam/KS carve-out (the loop's own diagonalization).
    bool converged = false; ///< The SCF gate's flag.
    int iterations = 0; ///< The SCF iterations spent.
    std::size_t numAlpha = 0; ///< Occupied alpha orbitals.
    std::size_t numBeta = 0; ///< Occupied beta orbitals.
    double totalEnergy = 0.0; ///< Hartree, as the SCF returned it.
    double fixedPointResidual = 0.0; ///< The SCF's ||D_returned - D_seed||, worst spin.
    Eigen::MatrixXd coordinatesBohr; ///< Canonical atom order, atoms x 3.
    Eigen::MatrixXd coefficientsAlpha; ///< n x n.
    Eigen::MatrixXd coefficientsBeta; ///< n x n; equal to alpha on the restricted path.
    Eigen::VectorXd orbitalEnergiesAlpha; ///< n.
    Eigen::VectorXd orbitalEnergiesBeta; ///< n.
    Eigen::MatrixXd densityAlpha; ///< The SCF's own alpha density (half of D on RHF).
    Eigen::MatrixXd densityBeta; ///< The SCF's own beta density.
};

/// Where a run publishes, and how often it did.
struct ScfStateSink {
    CapturedScfState state; ///< The first published state.
    int publishCount = 0; ///< Calls to PublishScfState while this sink was in scope.
};

/// The sink of the run in progress on this thread, or null.
/// \returns The sink, or null when no capture is in scope.
ScfStateSink* CurrentScfStateSink() noexcept;

/// Installs a sink for the lifetime of the object (one run).
class ScopedScfStateCapture {
public:
    /// \param sink The sink the next run on this thread publishes into.
    explicit ScopedScfStateCapture(ScfStateSink& sink) noexcept;
    ~ScopedScfStateCapture();
    ScopedScfStateCapture(const ScopedScfStateCapture&) = delete;
    ScopedScfStateCapture& operator=(const ScopedScfStateCapture&) = delete;
    ScopedScfStateCapture(ScopedScfStateCapture&&) = delete;
    ScopedScfStateCapture& operator=(ScopedScfStateCapture&&) = delete;

private:
    ScfStateSink* _previous;
};

} // namespace qcx::driver::internal
