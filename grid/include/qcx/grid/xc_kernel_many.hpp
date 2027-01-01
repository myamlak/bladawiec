#pragma once

#include "qcx/error.hpp"
#include "qcx/grid/ao_evaluator.hpp"
#include "qcx/grid/shell_screening.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/grid/xc_kernel_action.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <cstdint>
#include <excgrid/grid.hpp>
#include <excgrid/kernel.hpp>
#include <span>
#include <vector>

namespace qcx::grid {

/// How the alpha and beta density responses of one trial are related.
/// \ingroup qcx-grid
enum class KernelSpinPattern : std::uint8_t {
    kSinglet = 0, ///< delta D_alpha == delta D_beta (closed-shell reference).
    kTriplet = 1, ///< delta D_alpha == -delta D_beta (closed-shell reference).
    kUnrestricted = 2, ///< Independent alpha and beta responses.
};

/// One trial's symmetric AO density responses. Not owned.
///
/// For kSinglet and kTriplet only \c alpha is read, and it is the common trial
/// density: the beta response is +alpha for a singlet and -alpha for a
/// triplet. For kUnrestricted both matrices are read.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-grid
struct KernelTrial {
    const Eigen::MatrixXd* alpha = nullptr; ///< delta D_alpha, n x n, symmetric.
    const Eigen::MatrixXd* beta = nullptr; ///< delta D_beta; null for kSinglet/kTriplet.
};

/// Counted work of one batched kernel application.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-grid
struct KernelManyStats {
    std::size_t trials = 0; ///< Trials in the call.
    std::size_t gridPasses = 0; ///< Walks over the grid blocks (1 is the target).
    std::size_t pointsVisited = 0; ///< Points the walk evaluated.
};

/// The batched, spin-resolved exchange-correlation kernel action.
///
/// The XC part of the orbital Hessian is the second functional derivative of
/// E_xc contracted with the spin-density responses of the trials. Where
/// XcKernelAction acts on one closed-shell singlet MO amplitude vector, this
/// action takes a batch of AO density responses and adds the response
/// potential of every trial in ONE walk of the grid blocks, so the AO
/// evaluation and the reference field are paid once per point for the whole
/// batch.
///
/// For a trial (delta D_alpha, delta D_beta) the symmetric part of each spin
/// matrix enters. At a point the trial's response of the functional's
/// components is, per spin sigma with the other spin written sigma-bar,
///
///     delta rho_sigma  = sum_mn phi_m delta D_sigma_mn phi_n,
///     delta grad rho_sigma = 2 sum_mn phi_m delta D_sigma_mn grad phi_n,
///     delta sigma_aa   = 2 grad rho_a . delta grad rho_a,
///     delta sigma_ab   = grad rho_a . delta grad rho_b + grad rho_b . delta grad rho_a,
///     delta sigma_bb   = 2 grad rho_b . delta grad rho_b,
///     delta tau_sigma  = 1/2 sum_mn grad phi_m . grad phi_n delta D_sigma_mn,
///
/// contracted with the functional's tier-2 packed kernel to give
/// h = Q delta q restricted to the functional's required mask. The response
/// potential of spin sigma is then, with the point's weight w and the tier-1
/// first derivatives e of the reference field,
///
///     V^sigma_mn += w [ h_rho_sigma phi_m phi_n
///         + (2 h_ssss grad rho_sigma + h_sab grad rho_sigma-bar) . grad(phi_m phi_n)
///         + (2 e_ssss delta grad rho_sigma + e_sab delta grad rho_sigma-bar)
///               . grad(phi_m phi_n)
///         + h_tau_sigma 1/2 grad phi_m . grad phi_n ],
///
/// where h_ssss is the contraction on sigma_sigma, h_sab on sigma_ab and
/// e_ssss, e_sab are the functional's first derivatives with respect to those
/// invariants at the reference. The third line is the first-derivative
/// ("curvature") term of the gradient invariants; it vanishes for an LDA and
/// is the term a finite-difference gate fails without.
///
/// Output convention, per trial k:
///   - kUnrestricted: fockAlpha[k] += V^alpha and fockBeta[k] += V^beta.
///   - kSinglet: fockAlpha[k] += V^alpha + V^beta (the spin-adapted potential;
///     V^alpha = V^beta at a closed-shell reference).
///   - kTriplet: fockAlpha[k] += V^alpha - V^beta, the beta channel entering
///     with delta D_beta = -delta D_alpha.
/// The spin-adapted output is the matrix V for which the trial's XC second
/// derivative is 2 C_a^T V C_i for the spatial amplitude x_ai whose spin
/// density response is C_a C_i^T + C_i C_a^T. The shell screening is frozen
/// at the reference densities and at the settings tolerance, as in
/// XcKernelAction.
/// \ingroup qcx-grid
class XcKernelMany {
public:
    /// Creates the action for a grid engine.
    ///
    /// On a grid reduced by symmetry each trial is split into its parts by
    /// representation. A trial with one part costs one reduced walk, one with
    /// parts in every representation about as much as a walk of the full grid.
    /// \param engine The engine whose grid, evaluator, functional and envelopes
    /// the action walks. It must outlive the action and must not be moved.
    /// \param densityAlpha The alpha reference spin density, AOCount() x
    /// AOCount(), in the evaluator's AO order.
    /// \param densityBeta The beta reference spin density, same shape and order.
    /// \param settings The screening settings.
    /// \returns The action, or kInvalidArgument for a shape mismatch,
    /// kUnimplemented for a functional without a second-derivative tier, one
    /// whose tier does not span the components it reads, or one that reads a
    /// component outside the collinear supply (the message names the missing
    /// components).
    /// \ingroup qcx-grid
    static qcx::Result<XcKernelMany> Create(const XcGridEngine& engine,
                                            const Eigen::MatrixXd& densityAlpha,
                                            const Eigen::MatrixXd& densityBeta,
                                            const XcKernelSettings& settings = {});

    /// Creates the action from the pieces a grid engine walks.
    ///
    /// The engine form delegates here. This form exists so a caller can pair
    /// the action with its own grid and functional - a test functional, or a
    /// grid built elsewhere - without constructing an engine.
    /// \param blocks The grid blocks. They must outlive the action.
    /// \param evaluator The AO evaluator the blocks were built for. It must
    /// outlive the action.
    /// \param functional The functional kernel. It must outlive the action.
    /// \param envelopes The screening envelopes, in the evaluator's shell
    /// order. They must outlive the action.
    /// \param densityAlpha The alpha reference spin density, AOCount() x
    /// AOCount().
    /// \param densityBeta The beta reference spin density, same shape.
    /// \param settings The screening settings.
    /// \returns The action, or the same refusals as the engine form.
    /// \ingroup qcx-grid
    static qcx::Result<XcKernelMany> Create(std::span<const excgrid::Block> blocks,
                                            const AoEvaluator& evaluator,
                                            const excgrid::XcFunctional& functional,
                                            std::span<const ShellEnvelope> envelopes,
                                            const Eigen::MatrixXd& densityAlpha,
                                            const Eigen::MatrixXd& densityBeta,
                                            const XcKernelSettings& settings = {});

    /// Move construction.
    XcKernelMany(XcKernelMany&&) = default;
    /// Move assignment.
    /// \returns This action.
    XcKernelMany& operator=(XcKernelMany&&) = default;
    XcKernelMany(const XcKernelMany&) = delete;
    /// Copying is deleted: the action owns its frozen selection.
    XcKernelMany& operator=(const XcKernelMany&) = delete;
    ~XcKernelMany() = default;

    /// Adds the response potential of every trial into the given matrices in
    /// one walk of the grid blocks.
    /// \param pattern How the alpha and beta responses of each trial relate.
    /// \param trials The trials; not owned, must outlive the call.
    /// \param fockAlpha The alpha (or spin-adapted) targets, one AOCount() x
    /// AOCount() matrix per trial, in trial order; the potentials are added
    /// into them.
    /// \param fockBeta The beta targets for kUnrestricted, one per trial;
    /// ignored for kSinglet and kTriplet.
    /// \returns The counted work, or an Error: kInvalidArgument for a size or
    /// shape mismatch or a missing trial matrix, and kInternalError when the
    /// kernel refuses the reference contraction.
    /// \ingroup qcx-grid
    qcx::Result<KernelManyStats> ApplyMany(KernelSpinPattern pattern,
                                           std::span<const KernelTrial> trials,
                                           std::span<Eigen::MatrixXd> fockAlpha,
                                           std::span<Eigen::MatrixXd> fockBeta) const;

    /// \returns The number of AO functions the action's matrices span.
    /// \ingroup qcx-grid
    [[nodiscard]] std::size_t AOCount() const noexcept {
        return _aoCount;
    }

    /// \returns The components the action contracts, in identifier order.
    /// \ingroup qcx-grid
    [[nodiscard]] std::span<const excgrid::Component> ActiveComponents() const noexcept {
        return _active;
    }

private:
    XcKernelMany(std::span<const excgrid::Block> blocks,
                 const AoEvaluator& evaluator,
                 const excgrid::XcFunctional& functional,
                 std::span<const ShellEnvelope> envelopes,
                 Eigen::MatrixXd densityAlpha,
                 Eigen::MatrixXd densityBeta,
                 std::vector<double> shellWeights,
                 std::vector<excgrid::Component> active,
                 std::size_t aoCount,
                 double screeningTolerance,
                 bool needsGradient) noexcept;

    // The walk of the action's own blocks, without a completion by symmetry.
    qcx::Result<KernelManyStats> Walk(KernelSpinPattern pattern,
                                      std::span<const KernelTrial> trials,
                                      std::span<Eigen::MatrixXd> fockAlpha,
                                      std::span<Eigen::MatrixXd> fockBeta) const;

    // The action on a reduced grid: trials split by representation.
    qcx::Result<KernelManyStats> ApplyBySymmetry(KernelSpinPattern pattern,
                                                 std::span<const KernelTrial> trials,
                                                 std::span<Eigen::MatrixXd> fockAlpha,
                                                 std::span<Eigen::MatrixXd> fockBeta) const;

    std::span<const excgrid::Block> _blocks;
    const AoEvaluator* _evaluator;
    const excgrid::XcFunctional* _functional;
    std::span<const ShellEnvelope> _envelopes;
    Eigen::MatrixXd _densityAlpha; ///< Alpha reference spin density.
    Eigen::MatrixXd _densityBeta; ///< Beta reference spin density.
    std::vector<double> _shellWeights; ///< Per shell: max of the two spins' weights.
    std::vector<excgrid::Component> _active; ///< Required mask, identifier order.
    std::size_t _aoCount;
    double _screeningTolerance;
    bool _needsGradient;
    const SymmetryAverage* _average = nullptr; ///< The engine's, for a reduced grid.
    std::vector<std::vector<int>> _representations; ///< Of the group of a reduced grid.
};

} // namespace qcx::grid
