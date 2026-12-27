#pragma once

// Driver-internal harmonic analysis and thermochemistry helpers. The public
// run surface is io::RunResult; Procrustics types stay inside vibrations.cpp.

#include "qcx/error.hpp"
#include "qcx/io/result_json.hpp"
#include "qcx/io/run_input.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/symmetry/detection.hpp"

#include <Eigen/Core>
#include <cstdint>
#include <optional>

namespace qcx::driver::internal {

/// The rotational symmetry number from the point-group detector's
/// representative symmetry elements: one plus the sum of (order - 1) over the
/// maximal proper rotations, one per detected axis. Linear groups are refused
/// before this helper is called; this returns the order of the proper
/// rotational subgroup for finite groups.
/// \param analysis The detector's result.
/// \returns The symmetry number, or `driver.thermochemistry.symmetry-unresolved`
/// when a proper rotation has an invalid order or the sum leaves the integer
/// range.
qcx::Result<std::uint32_t> RotationalSymmetryNumber(
    const qcx::symmetry::SymmetryAnalysis& analysis);

/// The harmonic and thermochemical blocks computed from the equilibrium
/// Hessian. Each optional is engaged exactly when the corresponding input
/// table requested it.
struct VibrationalResults {
    std::optional<qcx::io::RunFrequencies> frequencies;
    std::optional<qcx::io::RunThermochemistry> thermochemistry;
};

/// Computes harmonic frequencies (and thermochemistry when requested) from
/// the equilibrium Cartesian Hessian.
///
/// The molecule supplies the resolved isotope masses and coordinates in its
/// canonical atom order; \p hessian is in the same atom-major 3N x 3N order,
/// Hartree/Bohr^2. The harmonic analysis uses the Procrustics implementation
/// and the thermochemistry uses its RRHO/quasi-RRHO entry with the run's
/// total energy as the electronic energy.
/// \param molecule The converged molecule.
/// \param hessian Full Cartesian analytic Hessian, 3N x 3N, Hartree/Bohr^2.
/// \param totalEnergyHartree The run's total energy (SCF plus dispersion).
/// \param input The run input; at least one of frequencies or thermochemistry
/// should be present for a non-empty result.
/// \returns The requested blocks, or a named refusal.
qcx::Result<VibrationalResults> ComputeVibrationalResults(const qcx::molecule::Molecule& molecule,
                                                          const Eigen::MatrixXd& hessian,
                                                          double totalEnergyHartree,
                                                          const qcx::io::RunInput& input);

} // namespace qcx::driver::internal
