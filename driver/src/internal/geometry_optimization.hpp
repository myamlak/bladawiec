// The geometry-optimisation route of the run driver: the one owner of the
// Procrustics option translation, surface calls and result conversion.

#pragma once

#include "qcx/driver/run_driver.hpp"

namespace qcx::backend {
class ExecutionContext;
} // namespace qcx::backend

namespace qcx::driver::internal {

/// Runs one geometry optimisation requested by `input.optimization`.
/// \param input The parsed run input; `input.optimization.run` is true.
/// \param executionContext The process execution context, or nullptr.
/// \returns The outcome, or a named driver refusal.
qcx::Result<RunOutcome> RunGeometryOptimization(
    const qcx::io::RunInput& input, const qcx::backend::ExecutionContext* executionContext);

} // namespace qcx::driver::internal
