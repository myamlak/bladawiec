// Symmetry operation closure for the Procrustics geometry optimiser.

#pragma once

#include "qcx/error.hpp"
#include "qcx/io/run_input.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <procrustics/optimizer.hpp>
#include <string>
#include <vector>

namespace qcx::driver::internal {

/// The closed symmetry operation list and metadata for one optimisation.
/// \ingroup qcx-driver
struct ProcrusticsSymmetryData {
    std::vector<procrustics::SymmetryOperation> operations; ///< Closed group, input atom order.
    Eigen::Vector3d centerOfMassBohr = Eigen::Vector3d::Zero(); ///< Mass-weighted COM, Bohr.
    std::string detectedPointGroup; ///< The full qcx-detected point group symbol.
    std::string computationalPointGroup; ///< The qcx computational point group symbol.
    std::size_t detectedElementCount = 0; ///< Representative elements qcx returned.
    bool operationsClosed = false; ///< Whether the generated list closed.
    bool projectionApplied = false; ///< Whether operations are passed to the optimiser.
};

/// Builds the closed Procrustics operation list from qcx point-group detection.
/// \param molecule The input molecule block; atoms must be in input order.
/// \returns The data, or `driver.geometry-opt.symmetry.inconsistent` for a
/// generator/permutation mismatch.
qcx::Result<ProcrusticsSymmetryData> BuildProcrusticsSymmetry(
    const qcx::io::RunMoleculeInput& molecule);

} // namespace qcx::driver::internal
