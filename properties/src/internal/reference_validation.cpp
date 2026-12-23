#include "internal/reference_validation.hpp"

#include "qcx/molecule/molecule.hpp"
#include "qcx/scf/gradient_reference.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cmath>
#include <string>

namespace qcx::properties::internal {

namespace {

qcx::Error Invalid(std::string message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument, std::move(message)};
}

constexpr double kDensityConsistencyTolerance = 1e-8;

} // namespace

bool IsClosedShellMolecule(const qcx::molecule::Molecule& molecule) noexcept {
    return molecule.ElectronCount() % 2 == 0 && molecule.Multiplicity() == 1;
}

qcx::Result<void> ValidateClosedShellReference(const qcx::molecule::Molecule& molecule,
                                               const qcx::scf::ScfGradientReference& reference,
                                               std::string_view label) {
    const std::size_t numBasis = reference.numBasisFunctions;
    const Eigen::Index basis = static_cast<Eigen::Index>(numBasis);
    const std::string prefix(label);

    if (numBasis < 2)
    {
        return std::unexpected(
            Invalid(prefix +
                    ": the reference MO coefficients need at least two basis functions; "
                    "the reference states numBasisFunctions = " +
                    std::to_string(numBasis)));
    }

    if (reference.coefficients.rows() != basis || reference.coefficients.cols() != basis)
    {
        return std::unexpected(
            Invalid(prefix + ": the reference MO coefficients must be numBasis x numBasis = " +
                    std::to_string(numBasis) + " x " + std::to_string(numBasis) +
                    "; the reference carries " + std::to_string(reference.coefficients.rows()) +
                    " x " + std::to_string(reference.coefficients.cols())));
    }

    if (reference.density.rows() != basis || reference.density.cols() != basis)
    {
        return std::unexpected(
            Invalid(prefix + ": the reference density must be numBasis x numBasis = " +
                    std::to_string(numBasis) + " x " + std::to_string(numBasis) +
                    "; the reference carries " + std::to_string(reference.density.rows()) + " x " +
                    std::to_string(reference.density.cols())));
    }

    if (reference.orbitalEnergies.size() != basis)
    {
        return std::unexpected(Invalid(
            prefix +
            ": the reference orbital energies must have numBasis = " + std::to_string(numBasis) +
            " entries; the reference carries " + std::to_string(reference.orbitalEnergies.size())));
    }

    if (reference.numOccupied == 0 || reference.numOccupied + reference.numVirtual != numBasis)
    {
        return std::unexpected(Invalid(
            prefix +
            ": the occupied and virtual counts must partition the orbital count, "
            "with at least one occupied orbital; the reference states " +
            std::to_string(reference.numOccupied) + " occupied and " +
            std::to_string(reference.numVirtual) + " virtual of " + std::to_string(numBasis)));
    }

    const std::size_t electrons = static_cast<std::size_t>(molecule.ElectronCount());

    if (electrons != 2 * reference.numOccupied)
    {
        return std::unexpected(Invalid(prefix + ": the molecule's " + std::to_string(electrons) +
                                       " electrons need " + std::to_string(electrons / 2) +
                                       " occupied spatial orbitals, but the reference states " +
                                       std::to_string(reference.numOccupied) +
                                       "; the reference belongs to another system"));
    }

    double worstDensityResidual = 0.0;

    for (std::size_t mu = 0; mu < numBasis; ++mu)
    {
        for (std::size_t nu = 0; nu < numBasis; ++nu)
        {
            double projected = 0.0;

            for (std::size_t orbital = 0; orbital < reference.numOccupied; ++orbital)
            {
                projected += 2.0 *
                             reference.coefficients(static_cast<Eigen::Index>(mu),
                                                    static_cast<Eigen::Index>(orbital)) *
                             reference.coefficients(static_cast<Eigen::Index>(nu),
                                                    static_cast<Eigen::Index>(orbital));
            }

            worstDensityResidual =
                std::max(worstDensityResidual,
                         std::abs(projected - reference.density(static_cast<Eigen::Index>(mu),
                                                                static_cast<Eigen::Index>(nu))));
        }
    }

    if (worstDensityResidual > kDensityConsistencyTolerance)
    {
        return std::unexpected(Invalid(
            prefix + ": the reference density is not 2 C_occ C_occ^T for " +
            std::to_string(reference.numOccupied) + " occupied orbitals (worst element residual " +
            std::to_string(worstDensityResidual) +
            "); the reference's density and orbitals describe different states"));
    }

    return {};
}

} // namespace qcx::properties::internal
