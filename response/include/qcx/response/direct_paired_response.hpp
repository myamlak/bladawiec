#pragma once

/// \file
/// The direct paired response operator: the batched (A + B) action of a
/// closed-shell singlet reference, answered by one many-density two-electron
/// build per batch and the reference's own Fock blocks.

#include "qcx/error.hpp"
#include "qcx/integrals/accuracy.hpp"
#include "qcx/response/paired_response.hpp"

#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::integrals {
class RiJkFockBuilder;
}

namespace qcx::grid {
class XcKernelMany;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::response {

/// The screening and batching settings the direct paired operator runs under.
/// They are the Fock builder's own settings, not a second accuracy scheme.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct DirectPairedResponseOptions {
    /// The screening and certified-lane preset handed to the Fock builder.
    integrals::AccuracyPreset accuracy = integrals::AccuracyPreset::kNormal;
    /// Whether each build screens its quartets by the density's pair maxima.
    bool useDensityScreening = true;
    /// Whether the kept quartets' elements are re-filtered per target.
    bool usePerElementScreening = true;
    /// The Fock builder's per-class batch cap.
    std::size_t maxBatchBytes = 512 * 1024 * 1024;
    /// The Fock builder's parallel chunk override: 0 = auto, 1 = serial, >= 2
    /// a fixed split.
    std::size_t maxParallelChunks = 0;
    /// The fitted RI-J builder the reference and this action share, or null for
    /// the direct two-electron action. Set, the Coulomb term is the builder's
    /// batched RI-J Coulomb action (2 J_RI(Q)) and the exact-exchange term,
    /// when the reference's fraction is nonzero, is the builder's nested direct
    /// exchange in one batched call; the direct builder is not created. Not
    /// owned: it must outlive the operator, and the builder's basis must be the
    /// basis set Create was given.
    const integrals::RiJkFockBuilder* fittedBuilder = nullptr;
};

/// The direct paired response operator, closed-shell singlet (A + B).
///
/// The action on a trial vector x (flattened occupied-major, `i * v + a`) is
/// the closed-shell singlet (A + B) combination of the orbital-rotation
/// Hessian at the reference the class is created for:
///
///     P = C_occ X C_vir^T,   Q = P + P^T,
///     sigma = C_occ^T [ 2 J(Q) - c_x K(Q) + 1/2 V_xc(Q) ] C_vir
///             + X F_vv^T - F_oo X,
///
/// with one many-density two-electron build per batch of at most 32 trial
/// densities (the builder's request cap), the Fock blocks taken from the
/// reference rather than from orbital energies, and, when a kernel is given,
/// the singlet response potential V_xc(Q) from the batched XC kernel action in
/// one grid walk per batch (the kernel action's 1/2 V is the orbital-Hessian
/// operator's XC term of the same (A + B) convention).
///
/// Only the `(A + B)` combination of the closed-shell singlet coupling is
/// served here; every other combination, a beta reference, a frozen core, an
/// irrep-restricted space without its active-index list and a long-range
/// exchange split are refused by name. An irrep-restricted space is served
/// when `RotationSpace::activeIndices` names its active pairs: the operator
/// then acts on the entries of that list in order.
class DirectPairedResponse final : public PairedResponseOperator {
public:
    /// Builds the operator.
    /// \param molecule The reference molecule, coordinates in Bohr.
    /// \param basisSet The basis the reference was run in.
    /// \param reference The closed-shell reference: its active orbitals and
    /// its full Fock blocks (o x o and v x v), plus the exact-exchange split.
    /// \param space The rotation space; its occupied and virtual counts must
    /// match the reference's blocks.
    /// \param kernel The batched XC kernel action built at the reference's
    /// spin densities, or null for a two-electron-only action. Not owned; it
    /// must outlive the operator, and its AO count must match the basis.
    /// \param options The builder's screening and batch settings.
    /// \returns The operator, or an Error: a named refusal for an unserved
    /// combination, beta reference, frozen core, irrep restriction without an
    /// active-index list or long-range exchange; kInvalidArgument for a shape mismatch, a kernel
    /// of another AO count or a fraction outside [0, 1]; the Fock builder's
    /// own error otherwise.
    static qcx::Result<DirectPairedResponse> Create(
        const qcx::molecule::Molecule& molecule,
        const qcx::basisset::BasisSet& basisSet,
        const ResponseReference& reference,
        const RotationSpace& space,
        const qcx::grid::XcKernelMany* kernel = nullptr,
        const DirectPairedResponseOptions& options = {});

    /// \returns The rotation space the operator acts in.
    [[nodiscard]] const RotationSpace& Space() const noexcept override;

    /// Applies (A + B) to every trial vector in one batch.
    /// \param symmetry Must be ResponseSymmetry::kPlus; every other value is
    /// refused by name.
    /// \param trial The trial vectors, Space().Dimension() entries each.
    /// \param sigma Output, one entry per trial, resized and overwritten.
    /// \returns The counted work, or the operator's named refusal or a shape
    /// error.
    [[nodiscard]] qcx::Result<PairedApplyStats> ApplyMany(
        ResponseSymmetry symmetry,
        std::span<const std::vector<double>> trial,
        std::span<std::vector<double>> sigma) const override;

    /// The diagonal preconditioner `F_vv(a, a) - F_oo(i, i)` in the space's
    /// layout.
    /// \param symmetry Must be ResponseSymmetry::kPlus; every other value is
    /// refused by name.
    /// \returns The diagonal, Space().Dimension() entries, or the refusal.
    [[nodiscard]] qcx::Result<std::vector<double>> Diagonal(
        ResponseSymmetry symmetry) const override;

    /// \returns The exact-exchange fraction the two-electron term scales its
    /// exchange by.
    double ExchangeFraction() const;

    /// \returns The AO count of the basis the operator was built in.
    std::size_t NumBasisFunctions() const;

    /// Moves the operator's builder and blocks; the moved-from object holds no
    /// state.
    DirectPairedResponse(DirectPairedResponse&&) noexcept;
    /// Takes the source's builder and blocks.
    /// \returns The target.
    DirectPairedResponse& operator=(DirectPairedResponse&&) noexcept;
    /// Copying is deleted: the shared builder state and the scratch storage
    /// are the operator's identity.
    DirectPairedResponse(const DirectPairedResponse&) = delete;
    /// Copy assignment is deleted.
    /// \returns The target; never called, the function is deleted.
    DirectPairedResponse& operator=(const DirectPairedResponse&) = delete;
    /// Releases the builder and blocks.
    ~DirectPairedResponse();

private:
    /// The builder, blocks and scratch storage the operator owns.
    struct State;
    /// Takes ownership of the built state; only Create constructs one.
    explicit DirectPairedResponse(std::unique_ptr<State> state);

    mutable std::unique_ptr<State> _state;
};

} // namespace qcx::response
