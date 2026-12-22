#pragma once

/// Shared validation of a converged closed-shell SCF reference.
///
/// Every consumer that reads a ScfGradientReference (the total gradient, the
/// paired response reference and the total Hessian) runs these checks before
/// touching the reference's matrices.

#include "qcx/error.hpp"

#include <string_view>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::scf {
struct ScfGradientReference;
}

namespace qcx::properties::internal {

/// Whether the molecule is a closed shell: even electrons and multiplicity 1.
/// \param molecule The molecule to test.
/// \returns True for a closed-shell molecule.
/// \ingroup qcx-properties
[[nodiscard]] bool IsClosedShellMolecule(const qcx::molecule::Molecule& molecule) noexcept;

/// Validates a closed-shell reference before its matrices are read.
///
/// Checks the shapes of the coefficients, density and orbital energies, the
/// occupied/virtual partition, the electron count against the occupied count
/// and that the density equals 2 C_occ C_occ^T. The caller checks
/// IsClosedShellMolecule first and refuses an open-shell molecule with its own
/// refusal row. Every message starts with `label`.
/// \param molecule The molecule the reference belongs to.
/// \param reference The reference to validate.
/// \param label The caller's message prefix (for example "total hessian").
/// \returns Success, or an invalid-argument error.
/// \ingroup qcx-properties
qcx::Result<void> ValidateClosedShellReference(const qcx::molecule::Molecule& molecule,
                                               const qcx::scf::ScfGradientReference& reference,
                                               std::string_view label);

} // namespace qcx::properties::internal
