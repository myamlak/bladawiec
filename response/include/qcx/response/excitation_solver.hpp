#pragma once

/// \file
/// The excitation solver: the lowest eigenvalues and eigenvectors of the
/// Tamm-Dancoff operator `A` (CIS/TDA) or of the random-phase-approximation
/// pair of equations `(A + B) P = w M`, `(A - B) M = w P` (RPA, with
/// `P = X + Y` and `M = X - Y`), over a paired response operator.
///
/// The Tamm-Dancoff approximation (CIS on a Hartree-Fock reference, TDA on a
/// Kohn-Sham reference) is the symmetric eigenproblem `A X = w X`. The RPA
/// is the paired problem whose solutions carry both `X` and `Y` amplitudes;
/// both use the operator's diagonal `F_vv - F_oo` for the initial guess
/// energies and the preconditioner, and apply the action once to a batch of
/// trial vectors per iteration. A negative Ritz value in the subspace proves
/// the operator has a negative eigenvalue, which means the reference is not a
/// minimum of the energy: the solve stops with `response.reference-unstable`
/// and points at the stability analysis rather than reporting a negative
/// excitation energy.

#include "qcx/error.hpp"
#include "qcx/response/paired_response.hpp"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <vector>

namespace qcx::response {

/// \ingroup qcx-response
/// Which excitation eigenproblem is solved.
enum class ExcitationMethod : std::uint8_t {
    kTda = 0, ///< The Tamm-Dancoff approximation, `A X = w X`.
    kRpa = 1, ///< The random phase approximation, `(A+B)P = w M`, `(A-B)M = w P`.
};

/// \ingroup qcx-response
/// Where the solver keeps its trial vectors and their images.
///
/// With a directory they are files, one per vector, and the solve continues
/// after an interruption: the state of every iteration is kept until the next
/// one is complete. The arithmetic is the same as in memory and in the same
/// order, so with equal `blockVectors` both give the same bits, and so does a
/// solve that was interrupted and resumed.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitationStorage {
    /// The directory of the files; empty keeps the vectors in memory. One solve
    /// at a time may use a directory. The files are removed after a converged
    /// solve and stay after any other end.
    std::filesystem::path directory;
    /// Continue from the checkpoint in the directory when there is one.
    /// Without it, a directory with a checkpoint is refused.
    bool resume = false;
    /// Names everything about the operator that its diagonal may not show, such
    /// as the reference file and the integral settings. A checkpoint is
    /// continued only under an equal key, diagonal and solver settings;
    /// `maxIterations` may differ.
    std::string runKey;
    /// Largest total size of the files in bytes; 0 for no limit.
    std::uint64_t diskLimitBytes = 0;
};

/// \ingroup qcx-response
/// Counted traffic and memory of a solve's trial vectors.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitationStorageWork {
    std::uint64_t vectorsWritten = 0; ///< Vectors written to files.
    std::uint64_t vectorsRead = 0; ///< Vectors read from files.
    std::uint64_t bytesWritten = 0; ///< Bytes of the vectors written.
    std::uint64_t bytesRead = 0; ///< Bytes of the vectors read.
    std::uint64_t peakDiskBytes = 0; ///< Largest size of the files together.
    /// Most bytes of trial, image and work vectors in memory at once. The
    /// diagonal, its order, the returned states and the operator's own memory
    /// are not in it.
    std::uint64_t peakMemoryBytes = 0;
    std::size_t checkpoints = 0; ///< States written to continue from.
};

/// \ingroup qcx-response
/// The excitation solver's settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitationOptions {
    /// Number of roots wanted; at least one and at most the rotation-space
    /// dimension.
    std::size_t roots = 5;
    /// Extra roots carried in the subspace at a restart to protect the wanted
    /// ones from root flipping, and the number of lookahead roots converged
    /// above the boundary shell (at least one is always converged).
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
    /// Absolute energy tolerance, Hartree, that defines a final degenerate
    /// shell on the converged Ritz values. A shell runs from its first root
    /// through every following root whose energy differs from the first by at
    /// most this value (total spread, not transitive adjacent gaps). A
    /// requested root at the boundary of such a shell is returned together
    /// with every degenerate partner.
    double degenerateTolerance = 1e-8;
    /// Whether negative roots are answers. An excitation of the reference's own
    /// spin that lies below it marks an unstable reference, so by default a
    /// negative Ritz value is refused. A spin-flip spectrum contains the
    /// low-spin ground state, which usually lies below the high-spin reference;
    /// its caller sets this. Read by the Tamm-Dancoff method only.
    bool signedRoots = false;
    /// How many vectors are worked on at once: given to the operator in one
    /// call, and combined to Ritz vectors in one pass. 0 takes all. A smaller
    /// number needs less memory and more passes over the trial vectors.
    std::size_t blockVectors = 0;
    ExcitationStorage storage; ///< Where the trial vectors are kept.
};

/// \ingroup qcx-response
/// One converged excited state.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitedState {
    /// Excitation energy, Hartree.
    double energy = 0.0;
    /// The X amplitudes in the rotation space's layout, Space().Dimension()
    /// entries, normalised so that `x^T x = 1` (TDA) or
    /// `x^T x - y^T y = 1` (RPA).
    std::vector<double> x;
    /// The Y amplitudes; empty for the Tamm-Dancoff method, and the
    /// de-excitation amplitudes normalised with X for the RPA method.
    std::vector<double> y;
    /// Residual norm at convergence, Hartree: `||A x - energy x||` for TDA,
    /// and the paired (A + B)/(A - B) residual for RPA.
    double residual = 0.0;
    /// The result-level degenerate group this state belongs to, when it lies
    /// in a group of two or more states.
    std::optional<std::size_t> degenerateGroupId;
    /// True when this state was added beyond the requested root count to
    /// complete a degenerate shell cut by that count.
    bool completedByDegeneracy = false;
};

/// \ingroup qcx-response
/// One final degenerate shell of the returned spectrum.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct DegenerateRootGroup {
    std::size_t firstRoot = 0; ///< Zero-based index of the group's first state.
    std::size_t rootCount = 0; ///< Number of states in the group.
    double minimumEnergy = 0.0; ///< Lowest energy in the group, Hartree.
    double maximumEnergy = 0.0; ///< Highest energy in the group, Hartree.
};

/// \ingroup qcx-response
/// The excitation solve's answer.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitationResult {
    /// The converged states, ascending in energy.
    std::vector<ExcitedState> states;
    /// Davidson iterations taken.
    std::size_t iterations = 0;
    /// Iterations taken from a checkpoint; 0 for a solve from the start.
    std::size_t resumedIterations = 0;
    /// Counted operator work summed over the initial guess batch and every
    /// correction batch, without the work before a checkpoint.
    PairedApplyStats work;
    /// Traffic and memory of the trial vectors, without those before a checkpoint.
    ExcitationStorageWork storage;
    /// The number of initial seed vectors (diagonal unit guesses including
    /// the completed degenerate diagonal shell, plus symmetry-block or
    /// complement probes) and diagonal unit vectors added by the dynamic
    /// subspace expansion.
    std::size_t guesses = 0;
    /// The number of correction vectors dropped by orthogonalisation (zero or
    /// near-dependent direction: below the absolute floor or the relative
    /// floor against its pre-projection norm).
    std::size_t droppedVectors = 0;
    /// Number of roots the caller asked for (`options.roots`).
    std::size_t rootsRequested = 0;
    /// Number of states returned: the requested roots plus any degenerate
    /// partners returned to complete a shell cut by the requested count.
    std::size_t rootsReturned = 0;
    /// `rootsReturned - rootsRequested`: the degenerate partners added.
    std::size_t rootsCompleted = 0;
    /// Every multi-state degenerate shell in the returned spectrum, with the
    /// shell boundaries fixed by total energy spread.
    std::vector<DegenerateRootGroup> degenerateGroups;
    /// True when the returned shell reached the full rotation-space dimension.
    bool reachedRotationSpaceEnd = false;
};

/// \ingroup qcx-response
/// Finds the lowest Tamm-Dancoff or random-phase-approximation excitations of
/// the paired response operator.
///
/// Both methods share the initial guess, the preconditioner, the
/// orthogonalisation, the restart and the convergence criteria. The initial
/// guess is `max(2 * roots, roots + 8, roots + 1)` unit vectors on the lowest
/// entries of the operator's diagonal, completed over every degenerate
/// diagonal shell of the last selected entry (entries within 1e-10 Hartree of
/// it), capped by the rotation-space dimension; the guess and the subspace can
/// grow dynamically up to the rotation-space dimension when the final shell or
/// its lookahead needs more vectors. When the rotation space declares symmetry
/// blocks through `RotationSpace::blockLabels`, deterministic seeds (all
/// uncovered coordinate units for small blocks, otherwise one dense probe) are
/// added for every declared block not fully covered by the diagonal units and
/// each declared block's lowest Ritz root is tracked in the convergence and
/// correction set until converged; without declared blocks, when the unguessed
/// coordinate complement is no larger than the diagonal guess set, every
/// remaining coordinate unit is added so an unlabeled decoupled block cannot
/// hide a lower root. The iteration is a block Davidson with
/// `(D - w)^-1` preconditioning (the denominator floored at 1e-4 in
/// magnitude), two-pass modified Gram-Schmidt orthogonalisation with an
/// absolute 1e-12 floor and a 1e-10 relative near-dependence floor (a vector
/// dominated by the projection is dropped and counted; an unconverged root
/// whose preconditioned correction is dropped falls back to its raw residual),
/// and a restart that keeps the lowest Ritz vectors needed for the candidate
/// shell plus `guardRoots` when the subspace exceeds the effective cap
/// `max(maxSubspace, candidateCount + guardRoots)`.
///
/// The final degenerate shells are defined on the converged Ritz values by
/// total energy spread: a shell runs from its first root through every
/// following root whose energy differs from that first root by at most
/// `degenerateTolerance` Hartree (transitive adjacent gaps do not merge a
/// ladder into one shell). The solver converges every requested/completed root
/// in the boundary shell and `max(1, guardRoots)` lookahead roots above the
/// shell under the same residual and energy-change tolerances; if the boundary
/// root at the requested count belongs to a shell, every partner is returned.
/// A root is converged when its residual norm is at most `residualTolerance`
/// and its
/// Ritz value changed by at most `energyTolerance` from the previous
/// iteration; the first iteration has no previous value, so convergence is
/// recorded from the second iteration on. `rootsRequested`, `rootsReturned`,
/// `rootsCompleted`, the multi-state `degenerateGroups`, per-state
/// `degenerateGroupId`/`completedByDegeneracy` flags and
/// `reachedRotationSpaceEnd` record the result.
///
/// The Tamm-Dancoff solve applies `op.ApplyMany(ResponseSymmetry::kTamm, ...)`
/// once to the guess batch and once per iteration to the correction batch, or
/// once per `blockVectors` of them. A
/// negative Ritz value in the subspace is refused as
/// `response.reference-unstable`.
///
/// The RPA solve keeps two orthonormal trial bases, `P` for `(A + B)` and
/// `M` for `(A - B)`, both seeded from the same diagonal guess vectors. In
/// each iteration the projected matrices `G_+ = P^T (A + B) P`,
/// `G_- = M^T (A - B) M` and `C = P^T M` give the projected problem solved by
/// `D = G_+^(-1/2) C G_-^(-1/2) = U S V^T`, with `w_k = 1 / s_k`,
/// `a = G_+^(-1/2) u_k`, `b = G_-^(-1/2) v_k` and the Ritz vectors
/// `p = P a`, `m = M b`; the residuals are `r_+ = (A + B) p - w m` and
/// `r_- = (A - B) m - w p`, and the returned state is
/// `X = sqrt(w) (p + m) / 2`, `Y = sqrt(w) (p - m) / 2`. A non-positive
/// projected eigenvalue of `G_+` or `G_-` is refused as
/// `response.reference-unstable`, because it is a negative value of
/// `(A + B)` or `(A - B)` in the trial subspace. Each iteration calls
/// `op.ApplyPairMany` once per block with the plus and minus corrections; a
/// correction pair is accepted only when both its P and M directions survive,
/// a rejected pair falls back to the raw paired residuals, and the restart
/// keeps the two bases the same size.
/// \param op The paired response operator, acting in the excitation space.
/// \param method The excitation method: `ExcitationMethod::kTda` or
/// `ExcitationMethod::kRpa`.
/// \param options Roots, guards, tolerances, iteration and subspace caps.
/// \returns The converged states, the iteration count and the counted work,
/// or an Error: kInvalidArgument for an empty space, a zero or oversized
/// root count, a non-positive option, a negative tolerance or a diagonal of
/// the wrong size, or an unavailable method; the operator's own error;
/// `response.excitation-not-converged` when the iteration budget is exhausted
/// or the iteration stagnates; and `response.reference-unstable` when a Ritz
/// value is negative (TDA) or a projected `(A + B)` or `(A - B)` matrix is
/// not positive definite in the subspace (RPA). With files also
/// `response.subspace-write-failed`, `response.subspace-file-corrupt`,
/// `response.subspace-disk-limit`, `response.subspace-directory-occupied` and
/// `response.subspace-checkpoint-foreign`.
[[nodiscard]] qcx::Result<ExcitationResult> SolveExcitations(
    const PairedResponseOperator& op,
    ExcitationMethod method = ExcitationMethod::kTda,
    const ExcitationOptions& options = {});

/// \ingroup qcx-response
/// What the trial vectors of a solve need.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ExcitationStorageEstimate {
    std::uint64_t memoryBytes = 0; ///< Bytes in memory.
    std::uint64_t diskBytes = 0; ///< Bytes in files.
};

/// \ingroup qcx-response
/// Predicts the memory and the disk space of a solve from its settings alone.
/// The numbers are upper bounds unless the solve completes a degenerate shell
/// at the last root or carries roots of additional symmetry blocks; each root
/// added in this way adds up to eight vectors (sixteen for RPA).
/// \param dimension The dimension of the rotation space.
/// \param method The excitation method.
/// \param options The solver's settings.
/// \returns The two sizes.
[[nodiscard]] ExcitationStorageEstimate EstimateExcitationStorage(std::size_t dimension,
                                                                  ExcitationMethod method,
                                                                  const ExcitationOptions& options);

} // namespace qcx::response
