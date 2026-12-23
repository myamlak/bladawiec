#pragma once

/// \file
/// The block coupled-perturbed solver: preconditioned block conjugate
/// gradients over the paired response operator seam, with deflation of the
/// converged columns.

#include "qcx/error.hpp"
#include "qcx/response/paired_response.hpp"

#include <cstddef>
#include <span>
#include <vector>

namespace qcx::response {

/// The block solver's settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-response
struct BlockSolveOptions {
    /// Per-column residual norm below which a column has converged; the
    /// two-norm of the residual r tracked and updated by the iteration, not
    /// recomputed from b - A x.
    double residualTolerance = 1e-8;
    /// The most iterations one chunk's columns may take before the solve is
    /// refused.
    std::size_t maxIterations = 64;
    /// The most columns one application serves: the right-hand sides are
    /// solved in consecutive chunks of at most this many columns, so one
    /// application call per iteration serves the chunk's active columns.
    std::size_t batchSize = 16;
};

/// The block solver's answer.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-response
struct BlockSolveResult {
    /// One solution per right-hand side, in right-hand-side order, each
    /// Space().Dimension() entries.
    std::vector<std::vector<double>> solutions;
    /// The iterations each column took, in right-hand-side order.
    std::vector<std::size_t> iterations;
    /// The two-norm of each column's updated residual r of `A x = b`, in
    /// right-hand-side order; at most the tolerance that stopped the solve. A
    /// right-hand side already within the tolerance keeps its initial residual
    /// with zero iterations (zero for an exact zero right-hand side).
    std::vector<double> residuals;
    /// The counted work summed over the chunks.
    PairedApplyStats work;
};

/// Solves `A x = b` for a batch of right-hand sides by preconditioned block
/// conjugate gradients over the paired response operator.
///
/// The operator's `Diagonal` is the preconditioner (`M^-1 = 1 / diag`, with
/// the diagonal clamped by an absolute floor of 1e-4). Each iteration applies
/// `op.ApplyMany(symmetry, ...)` once to the columns still active; a column
/// whose residual norm reaches the tolerance leaves the batch, so later
/// iterations serve fewer columns. The initial guess is zero.
///
/// A search direction with `p^T A p <= 0` stops the solve with
/// `response.reference-unstable`: the operator is not positive definite along
/// the iteration, and a real response problem on a minimum of the energy is.
/// A column whose residual is not reduced tenfold over twenty iterations has
/// its direction reset; two resets are allowed, and a third stagnation, or
/// exceeding `maxIterations`, fails the solve with `response.cphf-stagnated`.
/// \param op The paired response operator.
/// \param symmetry The block combination to solve against.
/// \param rhs The right-hand sides, Space().Dimension() entries each; for the
/// coupled-perturbed solve the caller passes the negated right-hand side
/// `-B`, so the solution is the response to it.
/// \param options The solver settings.
/// \returns The solutions, the per-column iteration counts, the final
/// residuals and the counted work, or an Error: kInvalidArgument for a shape
/// mismatch or non-positive option, a named refusal for an unstable or
/// stagnated solve, or the operator's own error. A right-hand side whose
/// two-norm is already within the tolerance is answered with the zero
/// solution, zero iterations and its initial residual.
/// \ingroup qcx-response
[[nodiscard]] qcx::Result<BlockSolveResult> SolveBlock(const PairedResponseOperator& op,
                                                       ResponseSymmetry symmetry,
                                                       std::span<const std::vector<double>> rhs,
                                                       const BlockSolveOptions& options = {});

} // namespace qcx::response
