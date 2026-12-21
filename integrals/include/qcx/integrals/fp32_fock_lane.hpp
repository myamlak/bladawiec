#pragma once

/// \file
/// The CPU Fock lane: a direct closed-shell J/K build whose two-electron
/// values, weights, contraction and accumulation run in a chosen precision,
/// with the fp64 reference lane and the certified fp32 lane sharing one loop.
///
/// Conventions match the direct J/K builder: the density is the SPATIAL
/// closed-shell density rho = D / 2 (the spin-summed density over two), and
/// the returned matrix is F = H + 2 J(rho) - K(rho), host-canonical, fp64.
///
/// The fp32 lane takes the two-electron values from the certified fp32 ERI
/// engine (with that lane's per-quartet a-priori error bounds), casts the
/// density weights to binary32, contracts and accumulates the J/K blocks in
/// binary32, and reduces the result to fp64 once at the end, where the core
/// Hamiltonian is added. Its certified bound covers, per Fock element: the
/// integral error of the kept quartets weighted by the summed absolute
/// density contributions of each quartet's symmetry orbit; the screened-out
/// quartets' Schwarz bound; the binary32 weight rounding, product rounding
/// and accumulation rounding (gamma on the summed absolute weighted terms,
/// with at most 2 n^2 accumulations per Fock element); and the final fp64
/// addition of the core Hamiltonian. The fp64 lane runs the same loop with
/// the fp64 ERI engine and binary64 arithmetic; its bound covers the
/// screened-out quartets and the binary64 contraction and accumulation
/// rounding. The density matrix is taken as given input in both lanes.
///
/// The bound is loose when the certified ERI lane's absolute per-quartet
/// bounds are loose; it is a certified bound, not a tight estimate. The
/// certificate of the relaxation error (scf) is the accuracy gate of a
/// reduced-precision SCF run whose iterations use this lane; the lane does
/// not certify the energy. An SCF run whose iterations use this lane with the
/// default energy-convergence leg may therefore report its convergence flag as
/// false, because the binary32 iteration noise can exceed a tight energy
/// tolerance; that is not a defect of the lane, and the relaxation-error
/// certificate is the accuracy gate for such a run.

#include "qcx/backend/tags.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/accuracy.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"

#include <cstddef>
#include <cstdint>

namespace qcx::integrals {

/// Which arithmetic the CPU Fock lane runs in.
/// \ingroup qcx-integrals
enum class FockLanePrecision : std::uint8_t {
    kFp64 = 0, ///< fp64 ERI values, weights, contraction and accumulation (the reference lane).
    kFp32 = 1, ///< Certified fp32 ERI values, fp32 weights, contraction and accumulation, fp64
               ///< reduction at the end.
};

/// The CPU Fock lane's settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct FockLaneOptions {
    /// The accuracy preset whose Schwarz and density thresholds screen the
    /// quartets (read only when screen is true).
    AccuracyPreset accuracy = AccuracyPreset::kNormal;
    /// Whether the quartets are screened at all. False evaluates every
    /// canonical quartet and drops none (the exact lane; the certified bound
    /// then carries no screened-out term).
    bool screen = true;
    /// Whether the density-weighted gate drops quartets in addition to the
    /// Schwarz gate (ignored when screen is false).
    bool useDensityScreening = true;
    /// Per-class batch cap forwarded to the ERI batch engine, bytes.
    std::size_t maxBatchBytes = 512 * 1024 * 1024;
};

/// The CPU Fock lane's result.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct FockLaneResult {
    /// F = H + 2 J(rho) - K(rho) at the given spatial density, fp64, n x n.
    qcx::memory::Tensor<double, 2, qcx::backend::CpuTag> fock;
    /// Certified bound on the largest elementwise distance of the lane's
    /// Fock matrix from the exact fp64 Fock matrix at the given density:
    /// valueErrorBound + roundingBound.
    double certifiedBound = 0.0;
    /// The part from the integral values: the kept quartets' certified
    /// per-quartet bounds (zero for the fp64 lane) and the screened-out
    /// quartets' Schwarz bound.
    double valueErrorBound = 0.0;
    /// The part from the contraction arithmetic: the density-weight rounding
    /// (binary32 lane), the product and accumulation rounding, and the final
    /// addition of the core Hamiltonian.
    double roundingBound = 0.0;
    /// Canonical shell quartets considered, kept and screened out.
    std::size_t quartetsTotal = 0;
    std::size_t quartetsKept = 0;
    std::size_t quartetsDropped = 0;
};

/// Builds a closed-shell Fock matrix through the CPU Fock lane.
///
/// Every canonical shell quartet is screened (when options.screen is true)
/// by the Schwarz product Q_bra Q_ket and, when density screening is on, by
/// the density-weighted product against the preset's thresholds; the kept
/// quartets are evaluated in one batched pass through the chosen ERI engine
/// (fp64 or the certified fp32 lane). Each quartet's packed block is
/// contracted over its symmetry orbit in the lane's arithmetic, in the
/// packed layout of the ERI batch contract; the accumulated J/K matrix is
/// reduced to fp64 and the core Hamiltonian is added.
/// \param molecule The molecule; coordinates in Bohr.
/// \param basisSet The basis set.
/// \param coreHamiltonian H = T + V, host-canonical rank-2 tensor, n x n.
/// \param density The SPATIAL closed-shell density rho = D / 2, host-canonical
/// rank-2 tensor, n x n, symmetric and finite.
/// \param precision The lane's arithmetic.
/// \param options The screening and batch settings.
/// \returns The Fock matrix, its certified bound and the quartet counts, or
/// an Error: kInvalidArgument for a shape mismatch, a non-finite or
/// non-symmetric input, a non-positive batch cap or an unknown precision
/// value; the ERI engines' own errors otherwise (including kUnimplemented in
/// a build without the fp32 pipeline when the fp32 lane is requested).
/// \ingroup qcx-integrals
qcx::Result<FockLaneResult> BuildFockLane(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& coreHamiltonian,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    FockLanePrecision precision,
    const FockLaneOptions& options = {});

} // namespace qcx::integrals
