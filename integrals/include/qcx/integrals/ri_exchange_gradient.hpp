#pragma once

/// \file
/// The nuclear-coordinate gradient of the resolution-of-identity exchange
/// term at fixed density - the companion of the composed full-RI builder's
/// exchange half (ri_full_fock.hpp, `K_RI(rho) = sum_P B^P rho B^P`).
///
/// With the three-index integrals I^P_uv = (uv|P), the auxiliary metric
/// M_PQ = (P|Q) and its floored inverse, the fitted exchange energy is
///
///   E_K = 1/2 sum_PQ (M^-1)_PQ tr(I^P D I^Q D),
///
/// the convention the exact skeleton entry uses (two_electron.hpp,
/// `TwoElectronSkeletonGradient::exchangeEnergy`: E_K = 1/2 sum D D (ul|vs)),
/// so a caller swaps one for the other without a factor. Writing
/// C^P = sum_Q (M^-1)_PQ I^Q, Y^P = D C^P D and W_PQ = tr(C^P D C^Q D),
///
///   dE_K/dR = sum_P sum_uv (uv|P)' Y^P_uv - 1/2 sum_PQ M'_PQ W_PQ.
///
/// The first is the three-index term, the second the metric term: the fit
/// coefficients' own dependence on the geometry. They are reported apart,
/// because dropping the second leaves a gradient that is smooth and wrong.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/accuracy.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <cstddef>

namespace qcx::integrals {

/// One RI exchange gradient assembly's settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct RiExchangeGradientOptions {
    /// The accuracy preset the metric build reads, so the metric is the
    /// energy path's.
    AccuracyPreset accuracy = AccuracyPreset::kNormal;
    /// The relative eigenvalue floor of the metric's inverse - the energy
    /// path's own setting (RiEngineOptions::metricFloorEpsilon). The floor is
    /// held at the base geometry: the derivative of the inverse is
    /// -M^-1 M' M^-1 on the retained eigenspace, which is the exact
    /// derivative when no eigenvalue sits below the floor.
    double metricFloorEpsilon = 1e-10;
    /// The byte cap on the two dense n^2 x nAux arrays the assembly holds
    /// (the three-index tensor and Y). A request above it is refused
    /// (kOutOfMemory) before any integral is evaluated: the
    /// exchange gradient needs a per-auxiliary-function density, which a
    /// Coulomb-style single vector cannot carry.
    std::size_t maxDenseBytes = std::size_t{2} * 1024 * 1024 * 1024;
};

/// What one RI exchange gradient assembly counted.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct RiExchangeGradientCounts {
    std::size_t orbitalPairs = 0; ///< Canonical orbital shell pairs.
    std::size_t auxShells = 0; ///< Auxiliary shells.
    std::size_t tensorTasks = 0; ///< Three-index tasks evaluated (value pass).
    std::size_t tensorDerivativeTasks = 0; ///< Three-index tasks differentiated.
    std::size_t metricDerivativePairs = 0; ///< Two-centre auxiliary pairs differentiated.
    std::size_t denseBytes = 0; ///< Bytes of the two n^2 x nAux arrays held.
};

/// One RI exchange gradient, at fixed density.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct RiExchangeGradient {
    /// dE_K/dR, 3N entries in Hartree/Bohr, atom-major: the sum of the two
    /// terms below, added in that order.
    Eigen::VectorXd gradient;
    /// sum_P sum_uv (uv|P)' Y^P_uv: the three-index term.
    Eigen::VectorXd tensorTerm;
    /// -1/2 sum_PQ M'_PQ W_PQ: the metric term.
    Eigen::VectorXd metricTerm;
    /// The energy the gradient belongs to, Hartree:
    /// 1/2 sum_PQ (M^-1)_PQ tr(I^P D I^Q D).
    double energy = 0.0;
    /// The counted cost of this assembly.
    RiExchangeGradientCounts counts;
};

/// Assembles the nuclear-coordinate gradient of the fitted exchange energy.
///
/// Every task is evaluated (no density screen): this entry differentiates
/// the unscreened fitted functional, which the energy path's density-free
/// Schwarz screen reproduces to its own cutoff. The values and the
/// derivatives are evaluated through the two-electron derivative tier on the
/// phantom-s representation the RI Coulomb gradient uses, so (uv|P) is the
/// quartet (uv|P|s) and (P|Q) is (s|P|s|Q).
///
/// The density matrix is held fixed, so this is the skeleton contribution
/// only [Helgaker2000] [Weigend2002].
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Orbital basis set; every shell must satisfy l <= kMaxEngineL.
/// \param auxBasisSet Auxiliary basis set, same condition: the energy path's own.
/// \param density The density D, nBasis x nBasis, symmetric (the spin-summed
/// closed-shell density for the restricted route, a spin density for an
/// unrestricted one).
/// \param options The assembly settings.
/// \returns The gradient, its two terms, its energy and its counted cost, or
/// an Error: kInvalidArgument for a density of the wrong shape or a
/// degenerate metric, kOutOfMemory for the dense-array cap,
/// kUnimplemented for a shell beyond kMaxEngineL.
/// \ingroup qcx-integrals
qcx::Result<RiExchangeGradient> ComputeRiExchangeGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::basisset::BasisSet& auxBasisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    const RiExchangeGradientOptions& options = {});

} // namespace qcx::integrals
