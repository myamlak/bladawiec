#pragma once

/// \file
/// The direct paired response operator: the batched coupled-perturbed action
/// of a closed-shell or unrestricted reference, answered by one many-density
/// two-electron build per batch and the reference's own Fock blocks. The
/// symmetric plus `(A + B)`, antisymmetric minus `(A - B)` and Tamm-Dancoff
/// `A` combinations are served, for singlet, triplet and unrestricted spin
/// couplings.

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

namespace qcx::grid {
class XcKernelMany;
}

namespace qcx::molecule {
class Molecule;
}

namespace qcx::integrals {
class RiJkFockBuilder;
}

namespace qcx::response {

class ResponseBuilder;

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
    /// The builder of J and K (response_builder.hpp). Null: the direct family
    /// with the settings above. Set, the settings above are not used. The
    /// families must be those of the reference's Fock matrix.
    std::shared_ptr<const ResponseBuilder> builder;
    /// The fitted builder of the reference. A short form for a builder with
    /// RI-J from this object and direct exchange with the settings above. Not
    /// owned; it must outlive the operator. Not together with \c builder.
    const integrals::RiJkFockBuilder* fittedBuilder = nullptr;
};

/// The paired response operator on densities: the batched (A + B), (A - B) and
/// Tamm-Dancoff (A alone) actions of the orbital-rotation Hessian, answered
/// by one many-density two-electron build per batch and the reference's own
/// Fock blocks. The build is direct unless DirectPairedResponseOptions names
/// another family.
///
/// Supported couplings are the closed-shell singlet and triplet couplings
/// (one spatial orbital set, no beta blocks) and the unrestricted coupling
/// (independent alpha and beta rotation blocks). For a trial vector x the
/// action of (A + B) on spin sigma is
///
///     P_sigma = C_occ,sigma X_sigma C_vir,sigma^T,   Q_sigma = P_sigma + P_sigma^T,
///     sigma_sigma = C_occ,sigma^T [ J(Q_alpha + Q_beta) - c_x K(Q_sigma) + V_xc,sigma ]
///     C_vir,sigma
///                   + X_sigma F_vv,sigma^T - F_oo,sigma X_sigma,
///
/// and the action of (A - B) is the same one-electron term with the exchange
/// and XC parts evaluated on the antisymmetric density P_sigma - P_sigma^T
/// (the Coulomb part and the XC kernel vanish there):
///
///     sigma_sigma = C_occ,sigma^T [ -c_x K(P_sigma - P_sigma^T) ] C_vir,sigma
///                   + X_sigma F_vv,sigma^T - F_oo,sigma X_sigma.
///
/// The Tamm-Dancoff combination is the A-only action on the unsymmetrised
/// transition density P: for the closed-shell singlet
///
///     sigma = C_occ^T [ 2 J(P) - c_x K(P) + (1/4) V_xc(Q) ] C_vir
///             + X F_vv^T - F_oo X,
///
/// for the closed-shell triplet the Coulomb term is dropped and the triplet
/// kernel is used,
///
///     sigma = C_occ^T [ -c_x K(P) + (1/4) V_xc(Q) ] C_vir + X F_vv^T - F_oo X,
///
/// and for the unrestricted coupling the Coulomb term acts on the summed
/// transition density and the exchange and kernel per spin:
///
///     sigma_sigma = C_occ,sigma^T [ J(P_alpha + P_beta) - c_x K(P_sigma)
///                                   + (1/2) V_xc,sigma(Q_alpha, Q_beta) ]
///                   C_vir,sigma + X_sigma F_vv,sigma^T - F_oo,sigma X_sigma,
///
/// where V_xc is the batched kernel output for the coupling's spin pattern
/// on the symmetric transition densities Q_sigma. The Tamm-Dancoff action is
/// exactly one half of the sum of the (A + B) and (A - B) actions on the
/// same trial, and it still makes one many-density build per batch with the
/// asymmetric transition density P (one request per trial for a closed-shell
/// coupling, three for the unrestricted coupling).
///
/// The closed-shell singlet and triplet couplings use that single spatial
/// block; the triplet drops the Coulomb term and uses the triplet XC kernel.
/// The unrestricted coupling stacks the alpha block and the beta block in one
/// vector. At most 32 requests go into one many-density build (three requests
/// per trial for an unrestricted (A + B) batch, two for an unrestricted
/// (A - B) batch, one or three for a Tamm-Dancoff batch), and the Fock blocks
/// come from the reference rather than orbital energies. The XC kernel action
/// runs once per batch for (A + B) and for Tamm-Dancoff, and is never called
/// for (A - B).
///
/// The exact-exchange split `c_x K[1/r] + c_lr K[erf(omega r)/r]` is carried
/// whole: a nonzero long-range part builds the weighted erf kernel and passes
/// it to every many-density exchange build (not a second scalar scaling of
/// fullRange). Spin-flip rotations, a frozen core and an irrep-restricted
/// space without its active-index list are refused by name. An irrep-restricted
/// space is served when `RotationSpace::activeIndices` names its active pairs:
/// the operator then acts on the entries of that list in order.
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
    /// coupling (spin-flip), a beta reference on a singlet or triplet space, a
    /// missing or zero-dimension beta block on an unrestricted space (an empty
    /// or fully occupied beta block is `response.empty-beta-block`), a frozen
    /// core or an irrep restriction without an active-index list; kInvalidArgument
    /// for a shape mismatch, a kernel of another AO count, a negative exact-exchange
    /// fraction or fractions summing above one; the Fock builder's own error
    /// otherwise.
    static qcx::Result<DirectPairedResponse> Create(
        const qcx::molecule::Molecule& molecule,
        const qcx::basisset::BasisSet& basisSet,
        const ResponseReference& reference,
        const RotationSpace& space,
        const qcx::grid::XcKernelMany* kernel = nullptr,
        const DirectPairedResponseOptions& options = {});

    /// \returns The rotation space the operator acts in.
    [[nodiscard]] const RotationSpace& Space() const noexcept override;

    /// Applies (A + B), (A - B) or the Tamm-Dancoff action A to every trial
    /// vector in one batch.
    /// \param symmetry ResponseSymmetry::kPlus, kMinus or kTamm. Any other
    /// value is refused by name.
    /// \param trial The trial vectors, Space().Dimension() entries each.
    /// \param sigma Output, one entry per trial, resized and overwritten.
    /// \returns The counted work, or the operator's named refusal or a shape
    /// error.
    [[nodiscard]] qcx::Result<PairedApplyStats> ApplyMany(
        ResponseSymmetry symmetry,
        std::span<const std::vector<double>> trial,
        std::span<std::vector<double>> sigma) const override;

    /// Applies `(A + B)` to the plus trials and `(A - B)` to the minus trials,
    /// combining both request sets into one many-density build when they fit
    /// the 32-request cap. When the two trial batches are identical vectors,
    /// one asymmetric-density request per vector serves both actions (the
    /// symmetric and antisymmetric exchange combinations are read off the same
    /// exchange matrix and its transpose), so the shared batch also fits one
    /// build.
    /// \param plusTrial The trial vectors for ResponseSymmetry::kPlus.
    /// \param plusSigma Output, one entry per plus trial, resized and
    /// overwritten.
    /// \param minusTrial The trial vectors for ResponseSymmetry::kMinus.
    /// \param minusSigma Output, one entry per minus trial, resized and
    /// overwritten.
    /// \returns The counted work, or the operator's named refusal or a shape
    /// error.
    [[nodiscard]] qcx::Result<PairedApplyStats> ApplyPairMany(
        std::span<const std::vector<double>> plusTrial,
        std::span<std::vector<double>> plusSigma,
        std::span<const std::vector<double>> minusTrial,
        std::span<std::vector<double>> minusSigma) const override;

    /// The diagonal preconditioner `F_vv(a, a) - F_oo(i, i)` in the space's
    /// layout (both spin blocks for the unrestricted coupling); the same
    /// diagonal for the three combinations.
    /// \param symmetry ResponseSymmetry::kPlus, kMinus or kTamm; any other
    /// value is refused by name.
    /// \returns The diagonal, Space().Dimension() entries, or the refusal.
    [[nodiscard]] qcx::Result<std::vector<double>> Diagonal(
        ResponseSymmetry symmetry) const override;

    /// \returns The full-range exact-exchange fraction (`reference.exchange.fullRange`);
    /// the long-range part is carried by the kernel, not by this scalar.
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
