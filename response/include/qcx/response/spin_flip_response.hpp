#pragma once

/// \file
/// The spin-flip Tamm-Dancoff operator: alpha-occupied to beta-virtual
/// rotations on a high-spin reference.
///
/// With X the amplitude matrix (active alpha-occupied rows, beta-virtual
/// columns) and P = C_occ,alpha X C_vir,beta^T its AO transition density, the
/// collinear spin-flip operator is
///
///     sigma = X F^beta_vv - F^alpha_oo X - C_occ,alpha^T K[P] C_vir,beta.
///
/// F^alpha_oo and F^beta_vv are the physical spin Fock blocks of the
/// reference, F_s = h + J[D] - c K[D_s] + V_xc,s. A restricted open-shell
/// reference is therefore served without a choice of orbital energies: its
/// blocks are not diagonal and enter whole. K carries the exact exchange of
/// the functional, long-range part included. A Coulomb term is absent because
/// P has no charge density (its two indices carry opposite spins), and a
/// collinear functional has no kernel in this block for the same reason.
///
/// Exact exchange is thus the only coupling between the rotations. A
/// functional without it leaves bare orbital-energy differences, so such a
/// reference is refused by name rather than answered with them.

#include "qcx/error.hpp"
#include "qcx/response/direct_paired_response.hpp"
#include "qcx/response/paired_response.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <memory>
#include <span>
#include <vector>

namespace qcx::response {

/// \ingroup qcx-response
/// The matrix-free spin-flip Tamm-Dancoff operator.
///
/// One application makes one many-density exchange build per batch of at most
/// 32 trials, each trial being one asymmetric density. The Coulomb matrix and
/// the exchange-correlation kernel are never built.
class SpinFlipResponse final : public PairedResponseOperator {
public:
    /// Builds the operator.
    /// \param molecule The reference molecule, coordinates in Bohr.
    /// \param basisSet The basis the reference was run in.
    /// \param reference The reference with both spin blocks. The alpha
    /// occupied orbitals and Fock block, and the beta virtual ones, are read.
    /// \param space A kSpinFlip space. A nonzero frozenCore drops the lowest
    /// alpha occupied orbitals from the rotations.
    /// \param options The exchange builder's settings.
    /// \returns The operator, or an Error: `response.combination-unserved` for
    /// another coupling or a missing beta block,
    /// `response.spin-flip-pure-functional` for a reference without exact
    /// exchange, `response.irrep-blocking` for a restricted space without its
    /// index list, kInvalidArgument for a shape or index mismatch, or the
    /// exchange builder's error.
    [[nodiscard]] static qcx::Result<SpinFlipResponse> Create(
        const qcx::molecule::Molecule& molecule,
        const qcx::basisset::BasisSet& basisSet,
        const ResponseReference& reference,
        const RotationSpace& space,
        const DirectPairedResponseOptions& options = {});

    /// Moves the operator; the moved-from object must not be applied.
    SpinFlipResponse(SpinFlipResponse&&) noexcept;
    /// Moves the operator; the moved-from object must not be applied.
    /// \returns This operator.
    SpinFlipResponse& operator=(SpinFlipResponse&&) noexcept;
    SpinFlipResponse(const SpinFlipResponse&) = delete;
    /// Copying is deleted: the operator owns its builder.
    SpinFlipResponse& operator=(const SpinFlipResponse&) = delete;
    ~SpinFlipResponse() override;

    [[nodiscard]] const RotationSpace& Space() const noexcept override;

    /// Applies the operator.
    /// \param symmetry kTamm. The (A + B) and (A - B) combinations couple the
    /// alpha-to-beta rotations with the beta-to-alpha ones, which this space
    /// does not hold; they are refused by `response.spin-flip-tamm-dancoff-only`.
    /// \param trial The trial vectors.
    /// \param sigma The actions, one per trial.
    /// \returns The counted work or the refusal.
    [[nodiscard]] qcx::Result<PairedApplyStats> ApplyMany(
        ResponseSymmetry symmetry,
        std::span<const std::vector<double>> trial,
        std::span<std::vector<double>> sigma) const override;

    /// \param symmetry kTamm, as for ApplyMany.
    /// \returns F^beta_aa - F^alpha_ii in the space's layout.
    [[nodiscard]] qcx::Result<std::vector<double>> Diagonal(
        ResponseSymmetry symmetry) const override;

private:
    struct State;
    explicit SpinFlipResponse(std::unique_ptr<State> state);
    std::unique_ptr<State> _state;
};

/// \ingroup qcx-response
/// The expectation value of S^2 in a spin-flip Tamm-Dancoff state.
///
/// The value is exact for the state the amplitudes define. S^2 = S_z (S_z + 1)
/// + S_- S_+, and the norm of S_+ applied to the state has four orthogonal
/// parts: back to the reference, single excitations of the alpha electrons,
/// single excitations of the beta electrons, and double excitations. With
/// s = C_alpha^T S C_beta and X normalised,
///
///     <S^2> = M (M + 1) + (sum_ia X_ia s_ia)^2
///             + || X s_{va}^T ||^2 + || s_oo^T X ||^2 + || s_{v o} ||^2,
///
/// where s_ia joins alpha-occupied and beta-virtual orbitals, s_va
/// alpha-virtual and beta-virtual, s_oo the two occupied blocks and s_vo
/// alpha-virtual and beta-occupied, and M is the state's S_z.
/// \param amplitudes X, all alpha occupied orbitals (frozen rows zero) by beta
/// virtual orbitals.
/// \param orbitalOverlap s = C_alpha^T S C_beta, orbitals by orbitals,
/// occupied ones first.
/// \param numAlpha The alpha occupied count of the reference.
/// \param numBeta The beta occupied count of the reference.
/// \returns The expectation value, or kInvalidArgument for a shape mismatch or
/// zero amplitudes.
[[nodiscard]] qcx::Result<double> SpinFlipSpinSquared(const Eigen::MatrixXd& amplitudes,
                                                      const Eigen::MatrixXd& orbitalOverlap,
                                                      std::size_t numAlpha,
                                                      std::size_t numBeta);

} // namespace qcx::response
