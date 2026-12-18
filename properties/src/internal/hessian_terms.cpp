// The fixed-density terms of the closed-shell analytic Hessian.

#include "hessian_terms.hpp"

#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <cstddef>

namespace qcx::properties::internal {

Eigen::MatrixXd NuclearRepulsionHessian(const qcx::molecule::Molecule& molecule) {
    const std::size_t atoms = molecule.AtomCount();
    const Eigen::Index coordinates = static_cast<Eigen::Index>(3 * atoms);
    Eigen::MatrixXd hessian = Eigen::MatrixXd::Zero(coordinates, coordinates);
    const auto& positions = molecule.CoordinatesBohr();

    for (std::size_t atomA = 0; atomA < atoms; ++atomA)
    {
        for (std::size_t atomB = atomA + 1; atomB < atoms; ++atomB)
        {
            const double charge = static_cast<double>(molecule.Atoms()[atomA].atomicNumber) *
                                  static_cast<double>(molecule.Atoms()[atomB].atomicNumber);

            if (charge == 0.0)
            {
                continue;
            }

            Eigen::Vector3d separation;

            for (int axis = 0; axis < 3; ++axis)
            {
                separation(axis) = positions(atomA, static_cast<std::size_t>(axis)) -
                                   positions(atomB, static_cast<std::size_t>(axis));
            }

            const double distance = separation.norm();
            const double inverse = 1.0 / distance;
            const double inverseCubed = inverse * inverse * inverse;
            const double inverseFifth = inverseCubed * inverse * inverse;

            for (int row = 0; row < 3; ++row)
            {
                for (int column = 0; column < 3; ++column)
                {
                    const double value =
                        charge * (3.0 * separation(row) * separation(column) * inverseFifth -
                                  (row == column ? inverseCubed : 0.0));
                    const Eigen::Index aRow = static_cast<Eigen::Index>(3 * atomA) + row;
                    const Eigen::Index aColumn = static_cast<Eigen::Index>(3 * atomA) + column;
                    const Eigen::Index bRow = static_cast<Eigen::Index>(3 * atomB) + row;
                    const Eigen::Index bColumn = static_cast<Eigen::Index>(3 * atomB) + column;
                    hessian(aRow, aColumn) += value;
                    hessian(bRow, bColumn) += value;
                    hessian(aRow, bColumn) -= value;
                    hessian(bRow, aColumn) -= value;
                }
            }
        }
    }

    return hessian;
}

} // namespace qcx::properties::internal
