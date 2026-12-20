#pragma once

/// \file
/// The certified mixed-precision evaluation of the closed-shell two-electron
/// energy at a density.
///
/// The two-electron energy of a closed-shell density D is
///
///     E2(D) = 1/2 Tr[D J(D)] - 1/4 Tr[D K(D)]
///           = sum over all AO indices of w_pqrs (pq|rs),
///     w_pqrs = 1/2 D_pq D_rs - 1/4 D_pr D_qs,
///
/// with the direct builder's conventions J(D)_mn = sum_ls (mn|ls) D_ls and
/// K(D)_mn = sum_ml (ml|ns) D_ls. Evaluating the whole sum in the certified
/// fp32 lane leaves a fixed-density error that no deterministic bound
/// tightens: round-to-nearest errors are fixed by the data and may align. The
/// mixed evaluation instead ranks the shell quartets by their certified bound
/// contribution, evaluates the largest-contribution prefix in double
/// precision, and leaves the tail on the certified fp32 lane together with
/// that lane's own a-priori per-quartet error bounds. The tail bound plus the
/// double-precision summation term is a certified bound on the distance
/// between the reported energy and the exact double-precision E2(D).
///
/// The prefix is the smallest one whose remaining tail bound fits the target
/// (the target less the double-precision summation term). If that prefix
/// would exceed the double-precision fraction cap (default 50 per cent), the
/// evaluation is refused by name (`scf.mixed-evaluation-budget`).

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <optional>

namespace qcx::scf {

/// The mixed-evaluation settings.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-scf
struct MixedEnergyOptions {
    /// The target absolute error of the reported two-electron energy,
    /// Hartree. Zero puts every quartet in double precision.
    double target = 1e-6;
    /// The largest fraction of shell quartets the double-precision prefix may
    /// hold; a target that would need more is refused by name.
    double maxFp64Fraction = 0.5;
    /// Per-class batch cap forwarded to the ERI batch engine, bytes.
    std::size_t maxBatchBytes = 512 * 1024 * 1024;
    /// The reduced lane's per-integral relative error bound epsilon, a model
    /// |delta I| <= epsilon |I| (the rounding-exact model of a rounded
    /// engine). When set, the tail is bounded by epsilon times the Schwarz
    /// product Q_bra Q_ket of each quartet (Q_p = sqrt(max |(ab|ab)|) of the
    /// pair's block, computed in double precision) instead of the fp32 lane's
    /// per-quartet certified bounds. Unset (the default) bounds the tail with
    /// the lane's own certified per-quartet absolute error bounds. Must be
    /// positive when set.
    std::optional<double> relativeBound;
};

/// The certified mixed-precision two-electron energy and its bounds.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-scf
struct MixedEnergy {
    /// The reported two-electron energy E2(D), Hartree: the double-precision
    /// prefix plus the fp32 tail.
    double energy = 0.0;
    /// Bound on the tail's distance from its double-precision value: the sum
    /// over the tail quartets of the lane's certified per-quartet error bound
    /// (or, when MixedEnergyOptions::relativeBound is set, epsilon times the
    /// Schwarz product Q_bra Q_ket), each weighted by the summed |w|
    /// contribution of that quartet's symmetry orbit.
    double tailBound = 0.0;
    /// Certified bound on the rounding of the double-precision evaluation:
    /// the orbit-weight construction (gamma_3 on each tuple weight's absolute
    /// product-and-difference terms, plus gamma_8 on the summed absolute tuple
    /// weights per orbit, which does not cancel when the signed weights do),
    /// the products with the integral values and their accumulation
    /// (gamma_N * sum |terms|).
    double summationBound = 0.0;
    /// The fixed-density bound on the reported energy: tailBound +
    /// summationBound. The density matrix is taken as given input; the
    /// rounding of constructing it from occupied orbitals is outside this
    /// bound.
    double errorBound = 0.0;
    /// Whether the tail bound used a relative-error model, and the relative
    /// bound it used (zero when the lane's certified bounds were used).
    bool relativeModel = false;
    double relativeBound = 0.0;
    /// The fraction of shell quartets evaluated in double precision.
    double fp64Fraction = 0.0;
    /// The number of canonical shell quartets on each lane.
    std::size_t fp64Quartets = 0;
    std::size_t tailQuartets = 0;
    /// The target the prefix was chosen for, Hartree.
    double target = 0.0;
};

/// Evaluates the closed-shell two-electron energy of a density by the
/// certified mixed-precision evaluation.
///
/// Every canonical shell quartet is evaluated once through the certified fp32
/// pipeline, which returns the values with an a-priori absolute error bound
/// per quartet. Each quartet's bound contribution is its per-quartet error
/// bound (or, when MixedEnergyOptions::relativeBound is set, epsilon times
/// the Schwarz product Q_bra Q_ket) times the summed |w| of its symmetry
/// orbit (the energy error the quartet's rounding can cause). The quartets
/// are ranked by that contribution; the smallest prefix whose remaining tail
/// contribution plus the double-precision summation term fits
/// `options.target` is recomputed with the fp64 pipeline and replaces the
/// fp32 values. The reported energy is the double-precision prefix plus the
/// fp32 tail, contracted over each quartet's symmetry orbit; `errorBound`
/// bounds its distance from E2(D), covering the weight construction, the
/// products and the summation in double precision as well as the tail bound.
/// The density matrix is taken as given input data; the rounding of building
/// it from occupied orbitals is outside the bound.
/// \param molecule The molecule; coordinates in Bohr.
/// \param basisSet The basis the density is expressed in.
/// \param density The SPIN-SUMMED closed-shell AO density D = 2 C_occ
/// C_occ^T (the FockBuilderFn convention of rhf.hpp; the same matrix as
/// HfResult::density), n x n and symmetric.
/// \param options The target, the double-precision fraction cap, the batch
/// cap and the optional relative-error model.
/// \returns The energy and its bounds, or an Error: kInvalidArgument for a
/// mis-shaped or non-symmetric density, a negative target, a fraction cap
/// outside (0, 1], a non-positive batch cap or a non-positive relative bound;
/// the named refusal `scf.mixed-evaluation-budget` when the prefix the target
/// needs exceeds the fraction cap; the integral engine's own errors otherwise
/// (including kUnimplemented in a build without the fp32 pipeline).
/// \ingroup qcx-scf
qcx::Result<MixedEnergy> EvaluateMixedEnergy(const qcx::molecule::Molecule& molecule,
                                             const qcx::basisset::BasisSet& basisSet,
                                             const Eigen::MatrixXd& density,
                                             const MixedEnergyOptions& options = {});

} // namespace qcx::scf
