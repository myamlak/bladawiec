#pragma once

// A run in a turned orientation: the input turned into the symmetry axes of the
// molecule and the results turned back.
//
// The integral builders and the integration grid use only symmetry operations
// along the coordinate axes. A molecule in another orientation is calculated as
// a turned one, with the coordinates R x, and its record states positions,
// vectors and atoms as for the input.

#include "qcx/io/result_json.hpp"
#include "qcx/io/run_input.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <vector>

namespace qcx::driver::internal {

/// Turns the atoms of an input about the origin.
/// \param input The input.
/// \param rotation The rotation R.
/// \returns The input with each position x replaced by R x.
/// \ingroup qcx-driver
qcx::io::RunInput TurnInput(const qcx::io::RunInput& input, const Eigen::Matrix3d& rotation);

/// States the results of a turned run as for the input.
///
/// Positions, vectors and tensors are turned back. Per-atom results are put into
/// the canonical atom order of the input, which sorts by coordinates and
/// therefore differs from that of the turned molecule.
/// \param result The record; receives the results and the rotation.
/// \param rotation The rotation the run was calculated with.
/// \param sourceAtoms Element c: the atom of the turned molecule that is atom c
/// of the input, both in canonical order.
/// \ingroup qcx-driver
void TurnBack(qcx::io::RunResult& result,
              const Eigen::Matrix3d& rotation,
              const std::vector<std::size_t>& sourceAtoms);

} // namespace qcx::driver::internal
