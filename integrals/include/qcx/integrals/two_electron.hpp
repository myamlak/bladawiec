#pragma once

#include "qcx/backend/tags.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/accuracy.hpp"
#include "qcx/integrals/eri_dense.hpp"
#include "qcx/integrals/screening.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <optional>
#include <span>
#include <vector>

namespace qcx::integrals {

/// \file
/// Two-electron repulsion integrals: the dense s-only reference tensor, and
/// the nuclear-coordinate gradient of the density-contracted Coulomb energy.
///
/// The s-s-s-s primitive integral is the closed-form Gaussian-product
/// expression (Helgaker2000) evaluated through
/// the F0 evaluation of the Boys kernel. The gradient differentiates the
/// density contraction of the general-l packed blocks through the
/// two-electron derivative tier, one shell quartet at a time.

/// Builds the two-electron repulsion tensor (uv|ws) in chemist's notation
/// over all s functions, dense rank-4 with shape {n, n, n, n} (function
/// ordering as in one_electron.hpp).
///
/// Known limitation (documented, not a defect): the tensor is stored dense
/// with no permutational-symmetry compression yet; the 8-fold symmetry is
/// nevertheless exact to rounding, and compression lands with the
/// SymmetryPolicy storage tier.
///
/// Admission gate: the tensor is 8 n^4 B, so the build refuses
/// (kInvalidArgument) when that estimate exceeds \p maxTensorBytes instead
/// of dying on the allocation (the dense tensor is a reference path; the
/// direct screened builder is the scale path).
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Basis set; every shell must be an s shell.
/// \param maxTensorBytes The admission cap for the 8 n^4 tensor
/// (kDenseEriTensorByteCap by default, shared with the general-l dense
/// builder).
/// \returns The repulsion tensor, or an Error (kUnimplemented for a non-s
/// shell, kInvalidArgument when an atom has no basis entry or the admission
/// gate refuses).
/// \ingroup qcx-integrals
qcx::Result<qcx::memory::Tensor<double, 4, qcx::backend::CpuTag>> BuildEriTensor(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::size_t maxTensorBytes = kDenseEriTensorByteCap);

/// What one two-electron ERI gradient assembly counted.
///
/// The columns the walk keeps so its cost stays readable: the canonical pair
/// pairs it offered, the quartets it differentiated, and the ones its
/// derivative-aware screen discarded. A gradient that walked a different task
/// set than the one the accuracy preset asks for differs here first.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct EriGradientCounts {
    std::size_t braPairs = 0; ///< Canonical bra pairs walked.
    std::size_t ketPairs = 0; ///< Canonical ket pairs offered, the pairs' upper triangle.
    std::size_t quartets = 0; ///< Shell quartets differentiated.
    std::size_t screenedQuartets = 0; ///< Quartets the derivative screen discarded.
};

/// One two-electron ERI gradient, at fixed density.
///
/// The density matrix is held fixed: `gradient` is the derivative of
///
///   E = 1/2 sum_uvls D_uv D_ls (uv|ls)
///
/// with respect to the nuclear positions, so the density matrix's own
/// response to the displacement - the SCF's business, not this walk's - is
/// not in it. It is the Coulomb energy's contribution to the total nuclear
/// gradient, the skeleton term [Helgaker2000].
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct EriGradient {
    /// dE/dR, 3N entries in Hartree/Bohr, atom-major: entry 3*i + d is
    /// direction d of atom i, the same ordering the nuclear coordinates use.
    Eigen::VectorXd gradient;
    /// The energy this gradient belongs to, Hartree: the density-contracted
    /// Coulomb energy, accumulated over the same retained quartets the
    /// gradient was assembled from.
    ///
    /// Reported on its own because it is the one number that separates the
    /// two ways a gradient can be wrong: a gradient that differentiates a
    /// different contraction differs from this energy's finite differences,
    /// whereas one that agrees with its own energy's finite differences
    /// while the energy is not the Coulomb contraction differs nowhere else.
    double energy = 0.0;
    /// The counted cost of this assembly.
    EriGradientCounts counts;
};

/// Settings of one two-electron ERI gradient assembly.
/// \ingroup qcx-integrals
struct EriGradientOptions {
    /// The screening preset. Its Schwarz threshold, weighted by the two
    /// canonical pairs' largest density elements, decides which pair pairs
    /// are differentiated; the default is the energy path's own.
    AccuracyPreset accuracy = AccuracyPreset::kNormal;
    /// Walk the whole canonical pair-pair space. Off, no quartet is
    /// discarded and every pair pair is differentiated - the exact
    /// contraction, whose cost the preset exists to cut. Both halves of the
    /// returned energy and gradient come from the same retained set either
    /// way, so the finite difference of the reported energy differentiates
    /// exactly what the gradient assembled.
    bool useDensityScreening = true;
    /// The interaction kernel the single Coulomb-pattern contraction
    /// evaluates. Absent or a pure-Coulomb kernel takes the legacy Coulomb
    /// path bit-for-bit; the served Coulomb-plus-erf family runs the
    /// kernel-aware derivative blocks and the rigorous pair-density norm
    /// screen. This entry remains the generic chemist-pattern energy, not the
    /// range-separated exact-exchange entry.
    std::optional<TwoElectronKernel> kernel;
};

/// Assembles the nuclear-coordinate gradient of the density-contracted
/// Coulomb energy, at fixed density.
///
/// The walk enumerates the canonical shell pairs of the basis set and, for
/// each unordered pair of them, one shell quartet (i, j | k, l). The
/// ordered shell sum the functional carries is recovered from the canonical
/// walk by the pair multiplicities: a pair (i, j) with i != j stands for two
/// ordered pairs, and a pair pair (P, Q) with P != Q for two ordered pairs of
/// pairs - the density matrix is symmetric, so both orientations carry the
/// same block.
///
/// Each quartet's packed block is differentiated through the two-electron
/// derivative tier, and the block is contracted with the density before any
/// accumulation: the walk holds one quartet's value block, its derivative
/// blocks and one weight block at a time, never the four-index tensor.
///
/// The energy is accumulated from the same blocks and the same weights, so
/// `energy` and `gradient` are one functional reached two ways - the
/// property the acceptance test reads when it finite-differences the
/// reported energy.
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= kMaxEngineL
/// (kUnimplemented otherwise).
/// \param density The density matrix, nBasis x nBasis, symmetric, in the
/// basis set's function order.
/// \param options The assembly settings; the accuracy preset is read exactly
/// as the energy path reads it.
/// \returns The gradient, the energy it belongs to and the counted cost, or
/// an Error: kInvalidArgument for a density whose shape does not match the
/// basis set, kUnimplemented for a shell beyond kMaxEngineL or a quartet
/// whose derivative reaches past the derivative tier's Hermite table, and
/// the pair and quartet builders' own errors otherwise.
/// \ingroup qcx-integrals
qcx::Result<EriGradient> ComputeEriGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    const EriGradientOptions& options = {});

/// The derivative Fock-block walk's screening settings.
/// \ingroup qcx-integrals
struct TwoElectronFockDerivativeOptions {
    /// The accuracy preset whose Schwarz threshold the screen reads, exactly
    /// as ComputeEriGradient reads it.
    AccuracyPreset accuracy = AccuracyPreset::kNormal;
    /// Screen the canonical quartets. Off, every quartet is differentiated -
    /// the exact contraction. On, the Coulomb half keeps exactly the
    /// quartets ComputeEriGradient keeps, and the two Fock-block halves keep
    /// their own conservative supersets.
    bool useDensityScreening = true;
    /// A screening structure carried from another geometry: when its vectors
    /// are non-empty the walk lifts it (LiftFockDerivativeWarmStart) instead
    /// of recomputing the bounds, and reads its threshold when that threshold
    /// is positive. Empty computes the bounds at this geometry. A non-empty
    /// warm start is refused when a non-pure exchange kernel is supplied.
    FockDerivativeWarmStart warmStart;
    /// The exchange interaction kernel. J stays pure Coulomb; the exchange
    /// blocks, exchange skeleton and exchange energy evaluate this kernel.
    /// Absent or a pure-Coulomb kernel takes the legacy unit-Coulomb path
    /// bit-for-bit. The coefficients A and B already carry the functional's
    /// exchange split; no further exchange fraction is applied. The structural
    /// exchange weights stay outside the kernel.
    std::optional<TwoElectronKernel> exchangeKernel;
};

/// What one derivative Fock-block walk counted.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct TwoElectronFockDerivativeCounts {
    std::size_t braPairs = 0; ///< Canonical bra pairs walked.
    std::size_t ketPairs = 0; ///< Canonical ket pairs walked.
    std::size_t quartets = 0; ///< Quartets differentiated.
    std::size_t screenedQuartets = 0; ///< Quartets every predicate discarded.
};

/// The two-electron derivative Fock blocks at fixed density.
///
/// The exchange blocks carry the exchange matrix itself, not the Fock
/// matrix's negative contribution: an SCF reader applies its own -c_HF/2
/// factor. Both AO matrices are symmetric; the returned MO blocks are their
/// occupied-virtual contractions.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct TwoElectronFockDerivative {
    /// (C^T J' C) in the occupied-virtual block, J'_uv = sum_ls D_ls
    /// (uv|ls)': row (3 * atom + axis) * numVirtual + a, column i, with a
    /// the virtual orbital numOccupied + a and i the occupied orbital i.
    Eigen::MatrixXd coulombOccupiedVirtual;
    /// (C^T K' C) in the occupied-virtual block, K'_uv = sum_ls D_ls
    /// (ul|vs)'. Same row and column mapping as the Coulomb block.
    Eigen::MatrixXd exchangeOccupiedVirtual;
    /// (C^T J' C) in the occupied-occupied block: row
    /// (3 * atom + axis) * numOccupied + j, column i, with i and j occupied
    /// orbitals. Displacement-major like the occupied-virtual blocks.
    Eigen::MatrixXd coulombOccupiedOccupied;
    /// (C^T K' C) in the occupied-occupied block, same row and column mapping.
    Eigen::MatrixXd exchangeOccupiedOccupied;
    /// The Coulomb skeleton gradient, dE_J/dR for
    /// E_J = 1/2 sum D D (uv|ls), 3N atom-major entries (Hartree/Bohr) - the
    /// quantity ComputeEriGradient returns, accumulated on the same blocks
    /// and weights.
    Eigen::VectorXd coulombSkeleton;
    /// The exchange skeleton gradient, dE_K/dR for
    /// E_K = 1/2 sum D D (ul|vs), 3N atom-major entries.
    Eigen::VectorXd exchangeSkeleton;
    /// The Coulomb energy this walk's skeleton differentiates, Hartree.
    double coulombEnergy = 0.0;
    /// The exchange energy, Hartree, as the positive half-trace
    /// 1/2 sum D K the SCF subtracts.
    double exchangeEnergy = 0.0;
    /// The counted cost of this assembly.
    TwoElectronFockDerivativeCounts counts;
};

/// Assembles the two-electron derivative Fock blocks and skeletons.
///
/// One walk of the canonical shell-pair pairs, each quartet differentiated
/// through the two-electron derivative tier. Three contractions run on every
/// retained block: the Coulomb skeleton (the energy gradient's own weights),
/// the Coulomb derivative Fock block J', and the exchange derivative Fock
/// block K' - the latter two through the direct-exchange kernel's four
/// targets. The J' and K' AO matrices are accumulated per displacement and
/// transformed once, (C^T X' C); the skeletons are accumulated directly.
///
/// The Coulomb half keeps exactly the quartets ComputeEriGradient keeps, and
/// accumulates the same weights in the same order, so its skeleton and
/// energy reproduce that entry's. The J' and K' halves read conservative
/// supersets of that screen, because their weights carry the MO
/// coefficients.
///
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= kMaxEngineL
/// (kUnimplemented otherwise).
/// \param density The density matrix, nBasis x nBasis, symmetric, in the
/// basis set's function order.
/// \param moCoefficients The MO coefficients, row-major, nBasis x nMo with
/// nMo = numOccupied + numVirtual.
/// \param numOccupied The occupied orbital count (the leading columns).
/// \param numVirtual The virtual orbital count (the following columns).
/// \param options The walk's settings.
/// \returns The MO blocks, the skeletons, the energies and the counted cost,
/// or an Error: kInvalidArgument for a density or coefficient shape that does
/// not match the basis set, a carried screening structure of the wrong shape,
/// kUnimplemented for a shell beyond kMaxEngineL or a quartet past the
/// derivative tier's Hermite table, and the builders' own errors otherwise.
/// \ingroup qcx-integrals
qcx::Result<TwoElectronFockDerivative> ComputeTwoElectronFockDerivative(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    std::span<const double> moCoefficients,
    std::size_t numOccupied,
    std::size_t numVirtual,
    const TwoElectronFockDerivativeOptions& options = {});

/// The two-electron skeleton gradient at fixed density: the Coulomb and
/// exchange energies' nuclear derivatives and nothing else.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct TwoElectronSkeletonGradient {
    /// dE_J/dR for E_J = 1/2 sum D D (uv|ls), 3N atom-major entries
    /// (Hartree/Bohr).
    Eigen::VectorXd coulombSkeleton;
    /// dE_K/dR for E_K = 1/2 sum D D (ul|vs), 3N atom-major entries.
    Eigen::VectorXd exchangeSkeleton;
    /// The Coulomb energy the skeleton differentiates, Hartree.
    double coulombEnergy = 0.0;
    /// The exchange energy, Hartree, as the positive half-trace 1/2 sum D K.
    double exchangeEnergy = 0.0;
    /// The counted cost of this assembly.
    TwoElectronFockDerivativeCounts counts;
};

/// Assembles the two-electron skeleton gradient without the derivative Fock
/// blocks.
///
/// The same canonical walk ComputeTwoElectronFockDerivative runs, with the
/// same screen predicates, the same quartet order and the same skeleton
/// arithmetic, so for the same density and orbitals the two skeletons and the
/// two energies are that entry's to the bit. What it does not do is the part
/// only a coupled-perturbed right-hand side reads: it allocates no 3N AO
/// derivative Fock matrices, transforms nothing to the MO basis, and does
/// not differentiate a quartet only the Coulomb block's screen would have
/// kept. A gradient whose orbital term is the energy-weighted density's
/// overlap contraction needs exactly this [Pople1979].
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= kMaxEngineL
/// (kUnimplemented otherwise).
/// \param density The density matrix, nBasis x nBasis, symmetric, in the
/// basis set's function order.
/// \param moCoefficients The MO coefficients, row-major, nBasis x
/// numOrbitals. They are read by the screen alone (the largest coefficient
/// per basis function); pass the columns the Fock-block walk would have been
/// given to keep its retained quartet set.
/// \param numOrbitals The orbital columns in \p moCoefficients.
/// \param options The walk's settings, read exactly as the Fock-block walk
/// reads them.
/// \returns The skeletons, the energies and the counted cost, or the
/// Fock-block walk's errors.
/// \ingroup qcx-integrals
qcx::Result<TwoElectronSkeletonGradient> ComputeTwoElectronSkeletonGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    std::span<const double> moCoefficients,
    std::size_t numOrbitals,
    const TwoElectronFockDerivativeOptions& options = {});

/// Assembles the two-electron skeleton gradient of a spin-resolved density.
///
/// The Coulomb skeleton and energy are ComputeTwoElectronSkeletonGradient's
/// at the spin-summed density `D_alpha + D_beta`. The exchange ones are the
/// sum over the spins of that entry's exchange contraction at each spin
/// density: \c exchangeSkeleton is d/dR of `sum_s 1/2 sum D_s D_s (ul|vs)`
/// and \c exchangeEnergy that sum's value, so an open-shell exchange energy
/// `-c_HF sum_s 1/2 Tr(D_s K[D_s])` is `-c_HF` times them. Both spins'
/// contractions run on the same differentiated quartet, so one derivative
/// pass serves the two spins. The screen reads the spin-summed density, twice
/// each spin density for the exchange predicate, and both channels'
/// orbitals; with equal spin halves of a closed-shell density and one
/// coefficient set in both channels, every predicate, every Coulomb bit and
/// the exchange skeleton and energy at one half of the closed-shell entry's
/// are reproduced, because every rescaling is a power of two.
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= kMaxEngineL
/// (kUnimplemented otherwise).
/// \param densityAlpha The alpha density, nBasis x nBasis, symmetric.
/// \param densityBeta The beta density, nBasis x nBasis, symmetric.
/// \param coefficientsAlpha The alpha MO coefficients, row-major, nBasis x
/// numOrbitals; read by the screen alone.
/// \param coefficientsBeta The beta MO coefficients, the same shape; read
/// by the screen alone.
/// \param numOrbitals The orbital columns in each coefficient span.
/// \param options The walk's settings, read as the closed-shell entry reads
/// them.
/// \returns The skeletons, the energies and the counted cost, or
/// kInvalidArgument for mismatched shapes, or the walk's errors.
/// \ingroup qcx-integrals
qcx::Result<TwoElectronSkeletonGradient> ComputeTwoElectronSpinSkeletonGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& densityAlpha,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& densityBeta,
    std::span<const double> coefficientsAlpha,
    std::span<const double> coefficientsBeta,
    std::size_t numOrbitals,
    const TwoElectronFockDerivativeOptions& options = {});

/// One bilinear term of a two-electron skeleton gradient.
///
/// The pair contributes `coulombWeight * J(L, R)` to the Coulomb sums and
/// `exchangeWeight * K(L, R)` to the exchange sums, where
/// `J(L, R) = 1/2 sum (uv|ls) 1/2 (L_uv R_ls + R_uv L_ls)` and
/// `K(L, R) = 1/2 sum (ul|vs) 1/2 (L_uv R_ls + R_uv L_ls)` - the symmetrised
/// product in every Coulomb and exchange pattern, so `J(D, D)` and `K(D, D)`
/// are ComputeTwoElectronSkeletonGradient's two energies at D. The weights
/// carry the term's share of the energy without the functional's
/// exact-exchange fraction: the two-electron energy is `sum_p
/// coulombWeight_p J_p - c_HF sum_p exchangeWeight_p K_p`. A closed shell is
/// the one pair `(D, D, 1, 1/2)`; a spin-resolved determinant is `(D_t, D_t,
/// 1, 0)`, `(D_alpha, D_alpha, 0, 1)` and `(D_beta, D_beta, 0, 1)`; a
/// correlated gradient adds its separable pairs.
/// \ingroup qcx-integrals
struct TwoElectronDensityPair {
    /// L, nBasis x nBasis, symmetric. Not owned; must outlive the call.
    const Eigen::MatrixXd* left = nullptr;
    /// R, the same shape; null means R = L (a diagonal pair).
    const Eigen::MatrixXd* right = nullptr;
    /// The pair's Coulomb weight.
    double coulombWeight = 0.0;
    /// The pair's exchange weight, without the exact-exchange fraction.
    double exchangeWeight = 0.0;
};

/// Assembles the two-electron skeleton gradient of a list of density pairs.
///
/// One canonical walk serves every pair: each quartet is differentiated
/// once, and its contributions from all pairs are summed in list order
/// before they join the running sums. A diagonal pair (R = L, by pointer or
/// by value) runs the one-density kernels unchanged, so the spin-resolved
/// list reproduces ComputeTwoElectronSpinSkeletonGradient to the bit (that
/// entry is this one), and the closed-shell pair `(D, D, 1, 1/2)` reproduces
/// ComputeTwoElectronSkeletonGradient's Coulomb skeleton and energy to the
/// bit and its exchange ones at exactly one half. The screen reads, per
/// shell pair, `|coulombWeight| max(p[L], p[R])` over the Coulomb pairs for
/// the Coulomb predicate, and the larger of that and `2 |exchangeWeight|
/// max(p[L], p[R])` over the exchange pairs for the exchange predicate, so
/// both existing kinds keep their predicates exactly.
///
/// The non-separable RI term of a correlated gradient is not a density pair:
/// it contracts three-index and metric derivatives, which this four-index
/// walk cannot reach. It is refused by name above this entry
/// (`properties.gradient-ri-two-particle`, Phase 3).
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= kMaxEngineL.
/// \param pairs The pairs, at least one.
/// \param screenCoefficients Orbital coefficients, row-major nBasis x
/// screenColumns, read by the screen alone (the largest per function); pass
/// every channel's columns.
/// \param screenColumns The columns in \p screenCoefficients.
/// \param options The walk's settings.
/// \returns `coulombSkeleton`/`coulombEnergy` = sum_p coulombWeight_p dJ_p and
/// J_p, `exchangeSkeleton`/`exchangeEnergy` = sum_p exchangeWeight_p dK_p and
/// K_p, and the counted cost; or kInvalidArgument for an empty list, a
/// missing or mis-shaped density or a non-finite weight, or the walk's
/// errors.
/// \ingroup qcx-integrals
qcx::Result<TwoElectronSkeletonGradient> ComputeTwoElectronPairSkeletonGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::span<const TwoElectronDensityPair> pairs,
    std::span<const double> screenCoefficients,
    std::size_t screenColumns,
    const TwoElectronFockDerivativeOptions& options = {});

/// What one two-electron second-derivative walk counted.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct TwoElectronHessianCounts {
    std::size_t braPairs = 0; ///< Canonical bra pairs walked.
    std::size_t ketPairs = 0; ///< Canonical ket pairs walked.
    std::size_t quartets = 0; ///< Quartets differentiated.
    std::size_t screenedQuartets = 0; ///< Quartets the screen discarded.
    /// Quartets whose four shells sit on one atom. Their block is invariant
    /// under that atom's translation, so every second derivative vanishes: the
    /// walk contracts their value into the energies and differentiates no
    /// block.
    std::size_t zeroQuartets = 0;
    std::size_t tuples = 0; ///< Second-derivative tuples differentiated.
};

/// The two-electron second-derivative contractions of a density-pair list.
///
/// The pairs are TwoElectronDensityPair's bilinear terms:
/// `coulombHessian` is sum_p coulombWeight_p d2J_p/dR dR and
/// `exchangeHessian` sum_p exchangeWeight_p d2K_p/dR dR, with the symmetrised
/// `1/2 (L x R + R x L)` product in every Coulomb and exchange pattern and the
/// same weights the skeleton gradient of the same list differentiates. Entry
/// (q, r) is the second derivative in the flat nuclear coordinates q and r
/// (3 * atom + axis, atom-major like the gradient); one triangle is
/// accumulated and mirrored, so each matrix is symmetric to the last bit.
///
/// The energies are the same pairs' values: `coulombEnergy` = sum_p
/// coulombWeight_p J_p and `exchangeEnergy` = sum_p exchangeWeight_p K_p,
/// so the Hessians and energies are one functional reached at two orders.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-integrals
struct TwoElectronHessian {
    /// d2E_J/dR dR, (3N) x (3N) Hartree/Bohr^2, atom-major.
    Eigen::MatrixXd coulombHessian;
    /// d2E_K/dR dR, (3N) x (3N) Hartree/Bohr^2, atom-major.
    Eigen::MatrixXd exchangeHessian;
    /// The Coulomb energy the Hessian differentiates, Hartree.
    double coulombEnergy = 0.0;
    /// The exchange energy the Hessian differentiates, Hartree.
    double exchangeEnergy = 0.0;
    /// The counted cost of this assembly.
    TwoElectronHessianCounts counts;
};

/// The two-electron second-derivative walk's settings.
/// \ingroup qcx-integrals
struct TwoElectronHessianOptions {
    /// The accuracy preset whose Schwarz threshold the screen reads, exactly
    /// as the skeleton gradient's options read it.
    AccuracyPreset accuracy = AccuracyPreset::kNormal;
    /// Screen the canonical quartets. Off, every quartet is differentiated -
    /// the exact contraction. On, both halves read the second-derivative
    /// quartet bound (value, derivative and curvature columns) against the
    /// same density-weighted threshold the skeleton gradient's screen reads,
    /// so a quartet the skeleton gradient keeps at second order is kept here.
    bool useDensityScreening = true;
    /// The exchange interaction kernel; J stays pure Coulomb and the exchange
    /// Hessian and exchange energy evaluate this kernel. Absent or a
    /// pure-Coulomb kernel takes the legacy unit-Coulomb path bit-for-bit.
    /// The kernel coefficients carry the functional's exchange split; the
    /// structural exchange weights stay outside the kernel.
    std::optional<TwoElectronKernel> exchangeKernel;
};

/// Assembles the two-electron second derivatives of a density-pair list.
///
/// One walk of the canonical shell-pair pairs, the same walk
/// ComputeTwoElectronPairSkeletonGradient runs one order up: each quartet's
/// block is differentiated through the two-electron derivative tier at order 2
/// with respect to the coordinate pairs of the atoms the quartet carries, and
/// the same Coulomb and exchange weights the skeleton gradient contracts are
/// contracted with each second-derivative block before any accumulation. The
/// weights do not move with the nuclei, so each tuple's contraction is the
/// second derivative of the skeleton's first-order weight contraction. A
/// quartet whose four shells sit on one atom is invariant under that atom's
/// translation: its second-derivative block is exactly zero, so the walk
/// contracts only its value into the energies and counts it in
/// `zeroQuartets`.
///
/// The pair list is bilinear: a diagonal pair runs the one-density kernels
/// unchanged, and an off-diagonal pair contracts the symmetrised
/// `1/2 (L x R + R x L)` product in every Coulomb and exchange pattern, so
/// the cross term between two different perturbations of the density is
/// `1/2 (L . R + R . L)` with the same convention the skeleton gradient
/// carries.
///
/// \param molecule Molecule providing the atom coordinates (Bohr).
/// \param basisSet Basis set; every shell must satisfy l <= kMaxEngineL.
/// \param pairs The pairs, at least one.
/// \param screenCoefficients Orbital coefficients, row-major nBasis x
/// screenColumns, read by the screen alone (the largest per function); pass
/// every channel's columns.
/// \param screenColumns The columns in \p screenCoefficients; at least one.
/// \param options The walk's settings.
/// \returns `coulombHessian`/`coulombEnergy` = sum_p coulombWeight_p
/// d2J_p/dR dR and J_p, `exchangeHessian`/`exchangeEnergy` = sum_p
/// exchangeWeight_p d2K_p/dR dR and K_p, and the counted cost; or
/// kInvalidArgument for an empty list, a missing or mis-shaped density, a
/// non-finite weight, an empty or mis-shaped screen coefficient span, or
/// kUnimplemented for a shell past the derivative tier's Hermite table, and
/// the builders' own errors otherwise.
/// \ingroup qcx-integrals
qcx::Result<TwoElectronHessian> ComputeTwoElectronPairHessian(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::span<const TwoElectronDensityPair> pairs,
    std::span<const double> screenCoefficients,
    std::size_t screenColumns,
    const TwoElectronHessianOptions& options = {});

} // namespace qcx::integrals
