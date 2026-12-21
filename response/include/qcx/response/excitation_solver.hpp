#pragma once

/// \file
/// The excitation solver: the lowest eigenvalues and eigenvectors of the
/// Tamm-Dancoff operator `A` over a paired response operator, by a block
/// Davidson iteration on the operator's `kTamm` action.
///
/// The Tamm-Dancoff approximation (CIS on a Hartree-Fock reference, TDA on a
/// Kohn-Sham reference) is the symmetric eigenproblem `A X = w X`. The
/// operator's diagonal `F_vv - F_oo` supplies the initial guess energies and
/// the preconditioner; the action is applied once to a batch of trial vectors
/// per iteration. A negative Ritz value in the subspace proves the operator
/// has a negative eigenvalue, which means the reference is not a minimum of
/// the energy: the solve stops with `response.reference-unstable` and points
/// at the stability analysis rather than reporting a negative excitation
/// energy.

#include "qcx/error.hpp"
#include "qcx/response/paired_response.hpp"

#include <cstddef>
#include <cstdint>
#include <vector>

namespace qcx::response {

/// \ingroup qcx-response
/// Which excitation eigenproblem is solved.
enum class ExcitationMethod : std::uint8_t {
    kTda = 0, ///< The Tamm-Dancoff approximation, `A X = w X`.
};

/// \ingroup qcx-response
/// The excitation solver's settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitationOptions {
    /// Number of roots wanted; at least one and at most the rotation-space
    /// dimension.
    std::size_t roots = 5;
    /// Extra roots carried in the subspace at a restart to protect the wanted
    /// ones from root flipping.
    std::size_t guardRoots = 3;
    /// Residual norm `||A x - w x||` at or below which a root meets its
    /// residual criterion, Hartree.
    double residualTolerance = 1e-6;
    /// Change of a root's Ritz value between consecutive iterations at or
    /// below which it meets its energy criterion, Hartree.
    double energyTolerance = 1e-8;
    /// Iteration budget before the solve is refused as not converged.
    std::size_t maxIterations = 100;
    /// Largest subspace dimension before a restart keeps the current best
    /// Ritz vectors.
    std::size_t maxSubspace = 120;
};

/// \ingroup qcx-response
/// One converged excited state.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitedState {
    /// Excitation energy, Hartree.
    double energy = 0.0;
    /// The X amplitudes in the rotation space's layout, Space().Dimension()
    /// entries.
    std::vector<double> x;
    /// The Y amplitudes; empty for the Tamm-Dancoff method.
    std::vector<double> y;
    /// Residual norm `||A x - energy x||` at convergence, Hartree.
    double residual = 0.0;
};

/// \ingroup qcx-response
/// The excitation solve's answer.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitationResult {
    /// The converged states, ascending in energy.
    std::vector<ExcitedState> states;
    /// Davidson iterations taken.
    std::size_t iterations = 0;
    /// Counted operator work summed over the initial guess batch and every
    /// correction batch.
    PairedApplyStats work;
    /// The number of initial guess vectors built from the diagonal,
    /// including the completed degenerate shell.
    std::size_t guesses = 0;
    /// The number of correction vectors dropped by orthogonalisation (norm
    /// below the 1e-10 floor).
    std::size_t droppedVectors = 0;
};

/// \ingroup qcx-response
/// Finds the lowest Tamm-Dancoff excitations of the paired response operator.
///
/// The initial guess is `max(2 * roots, roots + 8)` unit vectors on the
/// lowest entries of the operator's diagonal, completed over every
/// degenerate diagonal shell of the last selected entry (entries within
/// 1e-10 Hartree of it), capped by the rotation-space dimension. The
/// iteration is a block Davidson with `(D - w)^-1` preconditioning (the
/// denominator floored at 1e-4 in magnitude), two-pass modified
/// Gram-Schmidt orthogonalisation (a vector whose norm falls below 1e-10
/// after projection is dropped and counted), and a restart that keeps the
/// lowest `roots + guardRoots` Ritz vectors when the subspace would exceed
/// the effective cap `max(maxSubspace, guesses + roots,
/// 2 * roots + guardRoots)`. A root is converged when its residual norm is
/// at most `residualTolerance` and its Ritz value changed by at most
/// `energyTolerance` from the previous iteration; the first iteration has no
/// previous value, so convergence is recorded from the second iteration on.
///
/// The solve applies `op.ApplyMany(ResponseSymmetry::kTamm, ...)` once to the
/// guess batch and once per iteration to the correction batch.
/// \param op The paired response operator, acting in the excitation space.
/// \param method The excitation method; only the Tamm-Dancoff approximation
/// is served.
/// \param options Roots, guards, tolerances, iteration and subspace caps.
/// \returns The converged states, the iteration count and the counted work,
/// or an Error: kInvalidArgument for an empty space, a zero or oversized
/// root count, a non-positive option or a diagonal of the wrong size; the
/// operator's own error; `response.excitation-not-converged` when the
/// iteration budget is exhausted or the iteration stagnates; and
/// `response.reference-unstable` when a Ritz value in the subspace is
/// negative (the Tamm-Dancoff operator is not positive definite at the
/// reference).
[[nodiscard]] qcx::Result<ExcitationResult> SolveExcitations(
    const PairedResponseOperator& op,
    ExcitationMethod method = ExcitationMethod::kTda,
    const ExcitationOptions& options = {});

} // namespace qcx::response
