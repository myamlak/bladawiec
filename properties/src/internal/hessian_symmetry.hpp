#pragma once

/// The symmetry structure the closed-shell Hessian's irrep-blocked path
/// consumes: the symmetry-adapted linear combinations of the Cartesian
/// displacements, grouped by the computational (Abelian) group's irreps, and
/// the analysis that labels the reference orbitals in the same group.

#include "qcx/error.hpp"
#include "qcx/symmetry/detection.hpp"
#include "qcx/symmetry/point_group.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <vector>

namespace qcx::molecule {
class Molecule;
}

namespace qcx::properties::internal {

/// The Cartesian (not mass-weighted) SALCs of one computational group.
struct HessianSymmetry {
    qcx::symmetry::PointGroup group = qcx::symmetry::PointGroup::kC1;
    /// Number of irreps of the computational group (the character table's
    /// order).
    int order = 1;
    /// 3N x 3N orthogonal matrix: column s is SALC s, a unit vector in the
    /// Cartesian displacement metric, grouped by irrep in character-table row
    /// order.
    Eigen::MatrixXd salcBasis;
    /// The irrep row of each SALC column, size 3N.
    std::vector<int> columnIrrep;
    /// Block boundaries: SALCs of irrep r are columns [blockStart[r],
    /// blockStart[r+1]).
    std::vector<std::size_t> blockStart;
    /// The analysis the orbital labelling stage reads: the computational
    /// (Abelian) group as a finite full-group table, with the realized
    /// generator elements of that group.
    qcx::symmetry::SymmetryAnalysis orbitalAnalysis;
    /// Whether every concrete operation is a signed coordinate permutation of
    /// the lab frame, the condition under which the Lebedev angular grid is
    /// invariant under the group without a symmetry frame.
    bool operationsAxisAligned = false;
};

/// Builds the Cartesian SALCs for the detected computational group.
///
/// The projection is P_Gamma = (1/|G|) sum_g chi_Gamma(g) Gamma_cart(g) on the
/// 3N displacement space, orthonormalised per irrep and checked against the
/// character formula for the irrep's multiplicity.
/// \param molecule The molecule (its atoms and coordinates in Bohr).
/// \param analysis Its detected symmetry.
/// \returns The SALC basis and orbital-labelling analysis, or an Error naming
/// an unrealizable or non-closing operation set.
qcx::Result<HessianSymmetry> BuildHessianSymmetry(const qcx::molecule::Molecule& molecule,
                                                  const qcx::symmetry::SymmetryAnalysis& analysis);

} // namespace qcx::properties::internal
