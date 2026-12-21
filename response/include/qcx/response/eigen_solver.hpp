#pragma once

/// \file
/// The lowest-eigenpair solver over a paired response operator: a block
/// Davidson iteration with the operator diagonal as preconditioner.
///
/// Stability analyses ask for the lowest eigenvalue of a real orbital Hessian
/// (`(A + B)` or `(A - B)`) that may be negative; the block CPHF solver assumes
/// positive definiteness and refuses such an operator, so this solver builds a
/// subspace from the lowest diagonal guesses, applies the operator to each new
/// correction in one batched call, and converges the lowest Ritz pair.

#include "qcx/error.hpp"
#include "qcx/response/paired_response.hpp"

#include <cstddef>
#include <vector>

namespace qcx::response {

/// Davidson settings for the lowest eigenpairs.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-response
struct DavidsonOptions {
    /// Residual tolerance: `||A v - lambda v|| <= residualTolerance * max(1, |lambda|)`.
    double residualTolerance = 1e-8;
    /// Iteration budget.
    std::size_t maxIterations = 100;
    /// Maximum subspace dimension before a restart keeps the lowest Ritz vectors.
    std::size_t maxSubspace = 64;
    /// Initial unit guesses on the lowest diagonal entries (the degeneracy shell
    /// of the last guess is completed, capped at maxSubspace).
    std::size_t initialGuessCount = 8;
};

/// The converged lowest eigenpairs and the counted operator work.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-response
struct DavidsonResult {
    /// The lowest eigenvalues, ascending, Hartree (the operator's own units).
    std::vector<double> eigenvalues;
    /// The corresponding eigenvectors, each of the rotation-space dimension.
    std::vector<std::vector<double>> eigenvectors;
    /// Residual norms `||A v - lambda v||` at convergence.
    std::vector<double> residuals;
    /// Operator applications counted over the whole solve.
    PairedApplyStats work;
    /// Davidson iterations taken.
    std::size_t iterations = 0;
};

/// Computes the lowest `numRoots` eigenpairs of the symmetric paired operator
/// in the given symmetry combination.
/// \param op The paired response operator.
/// \param symmetry Which block combination defines the matrix: kPlus for
/// `(A + B)`, kMinus for `(A - B)`.
/// \param numRoots Number of lowest eigenpairs; at least one and at most the
/// rotation-space dimension.
/// \param options Tolerances, iteration cap, subspace cap and guess count.
/// \returns The eigenpairs, or an Error: kInvalidArgument for an empty space,
/// zero roots, more roots than the rotation-space dimension or a non-positive
/// option; the operator's own refusal; or `response.davidson-not-converged`
/// when the iteration budget is exhausted.
/// \ingroup qcx-response
qcx::Result<DavidsonResult> SolveLowestEigenpairs(const PairedResponseOperator& op,
                                                  ResponseSymmetry symmetry,
                                                  std::size_t numRoots,
                                                  const DavidsonOptions& options = {});

} // namespace qcx::response
