#pragma once

#include "qcx/error.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <excgrid/geometry.hpp>
#include <excgrid/grid.hpp>
#include <optional>
#include <vector>

/// \file
/// \ingroup qcx-grid
/// The symmetry of a molecule on the integration grid: a sum over one of every
/// set of equivalent points becomes the sum over all of them by an average over
/// the operations of the group.

namespace qcx::grid {

/// The symmetry of a molecule as the grid engine uses it: the operations in
/// space, which reduce the grid, and their action on the basis functions, which
/// completes the potentials. properties::BuildXcSymmetry supplies both.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
/// \ingroup qcx-grid
struct XcSymmetry {
    excgrid::GridSymmetry operations; ///< The group in space; empty means no symmetry.
    /// [g][i]: the image of basis function i under operation g.
    std::vector<std::vector<std::size_t>> permutation;
    /// [g][i]: the sign of that image, +1 or -1.
    std::vector<std::vector<int>> sign;
};

/// The completions of reduced sums, for one molecule and one group.
///
/// With an empty group every function returns its argument unchanged, so a
/// caller needs no branch of its own.
/// \ingroup qcx-grid
class SymmetryAverage {
public:
    /// The average for a molecule without symmetry.
    SymmetryAverage() = default;

    /// Checks a symmetry against a molecule and its basis.
    /// \param symmetry The symmetry; empty for a molecule without.
    /// \param geometry The atoms, in the order of the nuclear coordinates.
    /// \param functionCount The number of basis functions.
    /// \returns The average, or kInvalidArgument when an operation has no action
    /// on the basis functions or moves an atom to a place without an equal atom.
    /// \ingroup qcx-grid
    static qcx::Result<SymmetryAverage> Create(const XcSymmetry& symmetry,
                                               const excgrid::Geometry& geometry,
                                               std::size_t functionCount);

    /// \returns The number of operations; 0 without symmetry.
    /// \ingroup qcx-grid
    [[nodiscard]] std::size_t Order() const noexcept {
        return _symmetry.permutation.size();
    }

    /// Whether every operation maps a symmetric matrix over the basis functions
    /// to itself.
    /// \param matrix The matrix.
    /// \param tolerance The largest difference allowed, relative to the largest
    /// element or to 1 if that is larger.
    /// \returns False as well for a matrix of another size.
    /// \ingroup qcx-grid
    [[nodiscard]] bool IsInvariant(const Eigen::MatrixXd& matrix, double tolerance) const;

    /// Completes a potential matrix over the basis functions.
    /// \param matrix The reduced sum; receives the complete one.
    /// \ingroup qcx-grid
    void Matrix(Eigen::MatrixXd& matrix) const;

    /// Completes a nuclear gradient.
    /// \param gradient The reduced sum, 3N entries atom by atom; receives the
    /// complete one.
    /// \ingroup qcx-grid
    void Gradient(Eigen::VectorXd& gradient) const;

    /// Completes a nuclear Hessian.
    /// \param hessian The reduced sum, 3N x 3N; receives the complete one.
    /// \ingroup qcx-grid
    void Hessian(Eigen::MatrixXd& hessian) const;

    /// Completes matrices over orbitals, one for each nuclear coordinate.
    /// \param derivatives The reduced sums, 3N matrices; receives the complete ones.
    /// \param rowActions The operations in the orbitals of the rows (InOrbitals).
    /// \param columnActions The operations in the orbitals of the columns.
    /// \ingroup qcx-grid
    void OrbitalDerivatives(std::vector<Eigen::MatrixXd>& derivatives,
                            const std::vector<Eigen::MatrixXd>& rowActions,
                            const std::vector<Eigen::MatrixXd>& columnActions) const;

    /// The operations as matrices over a set of orbitals.
    /// \param coefficients The orbitals, one per column.
    /// \returns One matrix per operation, whose column p holds the image of
    /// orbital p; nullopt when an operation leads out of the set.
    /// \ingroup qcx-grid
    [[nodiscard]] std::optional<std::vector<Eigen::MatrixXd>> InOrbitals(
        const Eigen::MatrixXd& coefficients) const;

    /// The one-dimensional representations, one sign per operation.
    ///
    /// A matrix that is not totally symmetric can use a reduced grid after it is
    /// split into parts that every operation only multiplies by +1 or -1. That
    /// covers all matrices when every operation is its own inverse, as in D2h
    /// and its subgroups.
    /// \returns As many representations as operations, the totally symmetric one
    /// first; empty when an operation is not its own inverse.
    /// \ingroup qcx-grid
    [[nodiscard]] std::vector<std::vector<int>> SignRepresentations() const;

    /// The part of a matrix over the basis functions that belongs to a
    /// one-dimensional representation.
    /// \param matrix The matrix; need not be symmetric.
    /// \param characters One of SignRepresentations().
    /// \returns The part.
    /// \ingroup qcx-grid
    [[nodiscard]] Eigen::MatrixXd Project(const Eigen::MatrixXd& matrix,
                                          const std::vector<int>& characters) const;

private:
    XcSymmetry _symmetry;
    std::vector<std::vector<std::size_t>> _atomImage; // [g][a]: the atom at the image of atom a.
};

} // namespace qcx::grid
