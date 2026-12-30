#pragma once

// The [excited_states] block: the request turned into the calls of the
// properties module and their results into the record.

#include "qcx/dispersion/dispersion.hpp"
#include "qcx/error.hpp"
#include "qcx/io/result_json.hpp"
#include "qcx/io/run_input.hpp"
#include "qcx/properties/gradient.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"
#include "response_setup.hpp"

#include <optional>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::driver::internal {

/// Refuses a request the run could not answer after its SCF: the functional
/// without the derivatives a gradient reads, and the spin-flip channel with a
/// functional without exact exchange.
/// \param input The input, with an excitedStates block.
/// \returns Success, or the refusal of the properties module.
/// \ingroup qcx-driver
qcx::Result<void> CheckExcitedStatesRequest(const qcx::io::RunInput& input);

/// \param coupling The input's channel.
/// \returns The channel of the response module.
qcx::response::SpinCoupling CouplingOf(qcx::io::ExcitedCoupling coupling) noexcept;

/// The solver settings of a request: roots, with one more behind a gradient's
/// state, and the tolerances.
/// \param request The request.
/// \param coupling The resolved channel.
/// \returns The settings, without block size and storage.
qcx::response::ExcitationOptions ExcitedSolverOptions(const qcx::io::RunExcitedStatesInput& request,
                                                      qcx::io::ExcitedCoupling coupling);

/// Calculates the requested states and, with gradient_root, the gradient of
/// one of them.
/// \param molecule The molecule of the run.
/// \param basis The basis set.
/// \param reference The converged reference.
/// \param input The input, with an excitedStates block.
/// \param xc The functional and grid of the run; empty for Hartree-Fock.
/// \param dispersion The dispersion correction of the run.
/// \param setup The builders and the store of the response.
/// \param totalEnergy The total energy of the run, Hartree.
/// \returns The record block, or the first refusal with the key in front.
/// \ingroup qcx-driver
qcx::Result<qcx::io::RunExcitedStates> BuildExcitedStatesBlock(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basis,
    const qcx::scf::SpinGradientReference& reference,
    const qcx::io::RunInput& input,
    const std::optional<qcx::properties::TotalGradientXcOptions>& xc,
    const std::optional<qcx::dispersion::ResolvedDispersion>& dispersion,
    const ResponseSetup& setup,
    double totalEnergy);

} // namespace qcx::driver::internal
