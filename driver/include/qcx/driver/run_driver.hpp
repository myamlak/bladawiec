// The qcx run driver: turns a parsed RunInput into the
// JSON run result end to end - molecule (Angstrom -> Bohr), basis, the
// one-electron integrals, the Fock builder wired per the method/accuracy
// selection, the SCF seam call (rhf.hpp/uhf.hpp), and the timings.
//
// Module-DAG note: the architecture's final placement of io/driver sits
// after gradients/hessian/properties/optimizer; v1 registers right after
// scf because that is where the dependency actually is today - the driver
// only needs RHF/UHF Fock builds. The final position
// is TBD once the later modules exist.

#pragma once

#include "qcx/error.hpp"
#include "qcx/io/result_json.hpp"
#include "qcx/io/result_report.hpp"
#include "qcx/io/run_input.hpp"

#include <Eigen/Core>
#include <optional>
#include <string>

namespace qcx::backend {
class ExecutionContext; // The distribution's communicator seam (execution_context.hpp).
} // namespace qcx::backend

namespace qcx::driver {

/// \defgroup qcx-driver module
/// The run driver: turns one parsed RunInput into the JSON run
/// result end to end (molecule, basis, integrals, Fock builder,
/// SCF seam, properties, timings).
/// \{

/// The full outcome of one run: the structured record, its JSON document,
/// and the facts the human-readable report needs that neither the input nor
/// the record carries.
/// \ingroup qcx-driver
struct RunOutcome {
    qcx::io::RunResult result; ///< The structured run record.
    std::string json; ///< The JSON document of `result`.
    /// The report's own facts: the molecule-scoped basis-function count and
    /// the atom canonicalization permutation the run resolved, so a caller
    /// that writes the report never re-derives either one.
    qcx::io::RunReportFacts reportFacts;
    /// In-process analytic Cartesian Hessian (canonical atom order, 3N x 3N,
    /// Hartree/Bohr^2) for CalculationSurface and the vibration surface; not
    /// serialized into RunResult.
    std::optional<Eigen::MatrixXd> hessianCartesian;
};

/// Runs one input end to end and returns the full outcome.
///
/// This is the form for a caller that needs more than the JSON text - the
/// command line writes a report beside the input file, and the report's
/// header and atom labels read facts that live outside the record. `RunDriver`
/// below is the JSON-only form of the same run.
/// \param input The parsed run description.
/// \returns The outcome, or the same Errors `RunDriver` documents.
/// \ingroup qcx-driver
qcx::Result<RunOutcome> RunDriverOutcome(const qcx::io::RunInput& input);

/// Runs one input end to end under an explicit execution context.
///
/// The distributed entry the command line drives: \p executionContext is the
/// process context the run's direct-builder Fock builds distribute over
/// (backend/execution_context.hpp). Null, or a context whose Size() is 1,
/// runs the serial path byte for byte - the identity RunDriverOutcome(input)
/// keeps. With more ranks the main SCF loop's direct-builder Fock builds use
/// the builder's distributed entry (each rank contracts its share of the
/// screened quartets and the ranks all-reduce the Fock matrix), every rank
/// runs the same calculation and returns the same energy and gradient, and
/// only rank 0 writes: the report file, the JSON the command line prints,
/// the SCF trace and density-dump files, the checkpoint file and the Molden
/// export are rank 0's alone and the other ranks' per-rank paths stay
/// unopened. The property sub-runs (a NOCV fragment SCF, the gradient
/// assembly) stay replicated on every rank. The storage-backed routes whose
/// store file every rank would write - method.eri_cache_store and the disk RI
/// rung (method.ri_tensor_mode = "disk" or diagnostics.force_disk_ri) - are
/// refused by name (driver.distributed-storage-route).
/// \param input The parsed run description.
/// \param executionContext The run's execution context, or nullptr.
/// \returns The outcome, or the same Errors RunDriverOutcome documents, or
/// driver.distributed-storage-route under distribution.
/// \ingroup qcx-driver
qcx::Result<RunOutcome> RunDriverOutcome(const qcx::io::RunInput& input,
                                         const qcx::backend::ExecutionContext* executionContext);

/// Runs one input end to end and serializes the JSON result.
/// \param input The parsed run description.
/// \returns The result JSON document, or an Error (kInvalidArgument for an
/// unknown element symbol, a missing bundled basis or aux basis, and a
/// method the driver does not classify as a run path;
/// kUnimplemented for the not-yet-wired combinations - UHF with any
/// non-direct builder, ri_jk, the guess/method
/// combinations the schema documents, SAD beyond Z <= 19, and the
/// restricted open-shell ETS-NOCV (ROHF/ROKS); kDeviceError from the GPU
/// builder without a device; kInvalidArgument for an out-of-range
/// nocv_fragments atom index). The
/// parsed input is semantically validated first (qcx::io::ValidateInput);
/// invalid input fails fast with the first issue (kInvalidArgument) before
/// any construction. Which method words run is decided by one exhaustive
/// classification (run_driver.cpp ResolveScfPath), never by a per-site
/// equality test, so a word with no run path cannot fall through to another
/// method's physics.
/// \ingroup qcx-driver
qcx::Result<std::string> RunDriver(const qcx::io::RunInput& input);

/// \}

} // namespace qcx::driver
