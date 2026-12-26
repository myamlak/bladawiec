#pragma once

#include "qcx/error.hpp"
#include "qcx/grid/xc_kernel_action.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <excgrid/grid_derivatives.hpp>
#include <vector>

namespace qcx::grid {

class XcGridEngine;

/// The derivative of the exchange-correlation potential with respect to the
/// nuclear coordinates, in the occupied-virtual MO block.
///
/// The potential is differentiated at fixed density: the density matrix does
/// not move with the nuclei, so every term comes from an explicit coordinate
/// channel - the quadrature weight, the point position, the AO values and their
/// first derivatives, and through them the density gradient invariants and the
/// kinetic-energy density. This is the right-hand side of the coupled-perturbed
/// response equations, not a force.
///
/// The block is the restricted potential V = (V_alpha + V_beta) / 2 in the
/// basis of the reference MOs, so entry (coordinate q, occupied i, virtual a)
/// is sum_mu nu C_mu a (dV_mu nu / dR_q) C_nu i. The nuclear coordinate
/// ordering is the caller's: q = 3 * atom + axis.
///
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-grid
struct XcKernelDerivativeBlock {
    std::size_t numOccupied = 0; ///< The occupied count o.
    std::size_t numVirtual = 0; ///< The virtual count v.
    std::size_t nuclearCoordinateCount = 0; ///< 3N.
    /// The block, flattened [q * o * v + i * v + a]; dV/dR at fixed density.
    std::vector<double> values;
    /// The occupied-occupied block, flattened [q * o * o + i * o + j]: the
    /// same derivative of the restricted potential between two occupied
    /// orbitals. The Hessian assembly contracts it with the derivative of the
    /// reference density's occupied-occupied metric; a response that only
    /// reads the occupied-virtual block cannot see those rotations.
    std::vector<double> occupiedOccupied;

    /// One entry of the occupied-virtual block.
    /// \param coordinate The nuclear coordinate q = 3 * atom + axis.
    /// \param occupied The occupied orbital index.
    /// \param virtualOrbital The virtual orbital index.
    /// \returns The entry.
    /// \ingroup qcx-grid
    [[nodiscard]] double At(std::size_t coordinate,
                            std::size_t occupied,
                            std::size_t virtualOrbital) const {
        return values[coordinate * numOccupied * numVirtual + occupied * numVirtual +
                      virtualOrbital];
    }

    /// One entry of the occupied-occupied block.
    /// \param coordinate The nuclear coordinate q = 3 * atom + axis.
    /// \param row The first occupied orbital index.
    /// \param column The second occupied orbital index.
    /// \returns The entry.
    /// \ingroup qcx-grid
    [[nodiscard]] double OccupiedOccupiedAt(std::size_t coordinate,
                                            std::size_t row,
                                            std::size_t column) const {
        return occupiedOccupied[coordinate * numOccupied * numOccupied + row * numOccupied +
                                column];
    }
};

/// Evaluates the fixed-density derivative of the XC potential in the
/// occupied-virtual and occupied-occupied MO blocks.
///
/// The walk mirrors the reference-potential assembly: the closed-shell density
/// splits into D/2 per spin, the screening is frozen at that density, the
/// second-derivative tier is contracted point by point, and every coordinate
/// channel is carried explicitly. The kernel's second derivatives give the
/// response of the first derivatives to the components' change along the
/// displacement, and the potential's own AO-motion terms come from the AO
/// gradient and Hessian.
///
/// The provider must be built for the same geometry and grid parameters as the
/// engine (excgrid::CreateGridDerivativeProvider is the only way to obtain
/// one, so the pairing cannot go wrong by accident). The functional must carry
/// a second-derivative tier spanning everything it reads; a functional without
/// one refuses here rather than returning a zero block.
/// \param engine The engine whose grid, evaluator, functional and envelopes
/// the walk uses.
/// \param provider The grid's geometric derivative provider.
/// \param moCoefficients The MO coefficients, AOCount() x (o + v), occupied
/// columns first.
/// \param density The closed-shell spin-summed density, AOCount() x AOCount().
/// \param numOccupied The occupied count o.
/// \param numVirtual The virtual count v.
/// \param settings The screening settings; the grid's own trim settings live in
/// the engine.
/// \returns The block, or kInvalidArgument for a shape mismatch or a provider
/// refusal, and kUnimplemented for a functional without a usable tier.
/// \ingroup qcx-grid
qcx::Result<XcKernelDerivativeBlock> EvaluateXcKernelDerivativeBlock(
    const XcGridEngine& engine,
    const excgrid::GridDerivativeProvider& provider,
    const Eigen::MatrixXd& moCoefficients,
    const Eigen::MatrixXd& density,
    std::size_t numOccupied,
    std::size_t numVirtual,
    const XcKernelSettings& settings = {});

/// The fixed-density derivative of both spin potentials of an unrestricted
/// reference, in each spin's own occupied-virtual and occupied-occupied MO
/// blocks.
///
/// Entry `(q, i, a)` of `alphaValues` is
/// `sum_mu nu C_alpha(mu, a) (d V_alpha,mu nu / dR_q) C_alpha(nu, i)`, and the
/// beta blocks are the same contraction with the beta coefficients and the
/// beta potential. The ordering is the caller's: `q = 3 * atom + axis`.
///
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-grid
struct XcSpinKernelDerivativeBlocks {
    std::size_t numOccupiedAlpha = 0; ///< Alpha occupied count o_a.
    std::size_t numVirtualAlpha = 0; ///< Alpha virtual count v_a.
    std::size_t numOccupiedBeta = 0; ///< Beta occupied count o_b.
    std::size_t numVirtualBeta = 0; ///< Beta virtual count v_b.
    std::size_t nuclearCoordinateCount = 0; ///< 3N.
    /// Alpha occupied-virtual block, flattened [q * o_a * v_a + i * v_a + a].
    std::vector<double> alphaValues;
    /// Alpha occupied-occupied block, flattened [q * o_a * o_a + i * o_a + j].
    std::vector<double> alphaOccupiedOccupied;
    /// Beta occupied-virtual block, flattened [q * o_b * v_b + i * v_b + a].
    std::vector<double> betaValues;
    /// Beta occupied-occupied block, flattened [q * o_b * o_b + i * o_b + j].
    std::vector<double> betaOccupiedOccupied;

    /// One alpha occupied-virtual entry.
    /// \param coordinate The nuclear coordinate q = 3 * atom + axis.
    /// \param occupied The alpha occupied index.
    /// \param virtualOrbital The alpha virtual index.
    /// \returns The entry.
    [[nodiscard]] double AlphaAt(std::size_t coordinate,
                                 std::size_t occupied,
                                 std::size_t virtualOrbital) const {
        return alphaValues[coordinate * numOccupiedAlpha * numVirtualAlpha +
                           occupied * numVirtualAlpha + virtualOrbital];
    }

    /// One alpha occupied-occupied entry.
    /// \param coordinate The nuclear coordinate q = 3 * atom + axis.
    /// \param row The first alpha occupied index.
    /// \param column The second alpha occupied index.
    /// \returns The entry.
    [[nodiscard]] double AlphaOccupiedOccupiedAt(std::size_t coordinate,
                                                 std::size_t row,
                                                 std::size_t column) const {
        return alphaOccupiedOccupied[coordinate * numOccupiedAlpha * numOccupiedAlpha +
                                     row * numOccupiedAlpha + column];
    }

    /// One beta occupied-virtual entry.
    /// \param coordinate The nuclear coordinate q = 3 * atom + axis.
    /// \param occupied The beta occupied index.
    /// \param virtualOrbital The beta virtual index.
    /// \returns The entry.
    [[nodiscard]] double BetaAt(std::size_t coordinate,
                                std::size_t occupied,
                                std::size_t virtualOrbital) const {
        return betaValues[coordinate * numOccupiedBeta * numVirtualBeta +
                          occupied * numVirtualBeta + virtualOrbital];
    }

    /// One beta occupied-occupied entry.
    /// \param coordinate The nuclear coordinate q = 3 * atom + axis.
    /// \param row The first beta occupied index.
    /// \param column The second beta occupied index.
    /// \returns The entry.
    [[nodiscard]] double BetaOccupiedOccupiedAt(std::size_t coordinate,
                                                std::size_t row,
                                                std::size_t column) const {
        return betaOccupiedOccupied[coordinate * numOccupiedBeta * numOccupiedBeta +
                                    row * numOccupiedBeta + column];
    }
};

/// Evaluates the fixed-density derivative of both unrestricted XC potentials
/// in each spin's occupied-virtual and occupied-occupied MO blocks.
///
/// Same walk as EvaluateXcKernelDerivativeBlock, with the alpha and beta
/// reference spin densities and orbital coefficients kept separate: the
/// potential of each spin is differentiated with the functional's
/// spin-resolved first and second derivatives, and the AO-motion channels are
/// evaluated in that spin's MO basis.
/// \param engine The engine whose grid, evaluator, functional and envelopes
/// the walk uses.
/// \param provider The grid's geometric derivative provider.
/// \param moCoefficientsAlpha Alpha MO coefficients, AOCount() x (o_a + v_a),
/// occupied columns first.
/// \param moCoefficientsBeta Beta MO coefficients, AOCount() x (o_b + v_b).
/// \param densityAlpha The alpha spin density, AOCount() x AOCount().
/// \param densityBeta The beta spin density, same shape.
/// \param numOccupiedAlpha The alpha occupied count o_a.
/// \param numVirtualAlpha The alpha virtual count v_a.
/// \param numOccupiedBeta The beta occupied count o_b.
/// \param numVirtualBeta The beta virtual count v_b.
/// \param settings The screening settings; the grid's trim settings live in
/// the engine.
/// \returns The blocks, or kInvalidArgument for a shape mismatch or a
/// provider refusal, and kUnimplemented for a functional without a usable
/// tier.
/// \ingroup qcx-grid
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
qcx::Result<XcSpinKernelDerivativeBlocks> EvaluateXcSpinKernelDerivativeBlock(
    const XcGridEngine& engine,
    const excgrid::GridDerivativeProvider& provider,
    const Eigen::MatrixXd& moCoefficientsAlpha,
    const Eigen::MatrixXd& moCoefficientsBeta,
    const Eigen::MatrixXd& densityAlpha,
    const Eigen::MatrixXd& densityBeta,
    std::size_t numOccupiedAlpha,
    std::size_t numVirtualAlpha,
    std::size_t numOccupiedBeta,
    std::size_t numVirtualBeta,
    const XcKernelSettings& settings = {});

} // namespace qcx::grid
