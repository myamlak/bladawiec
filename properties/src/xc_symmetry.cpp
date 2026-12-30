#include "qcx/properties/xc_symmetry.hpp"

#include "qcx/grid/geometry_translation.hpp"
#include "qcx/grid/xc_symmetry.hpp"
#include "qcx/scf/symmetry_reduction.hpp"

#include <cstddef>
#include <utility>

namespace qcx::properties {

namespace {

// The largest distance, in Bohr, of an atom from the image of an equivalent one;
// the point-group detector's default.
constexpr double kPositionToleranceBohr = 1e-4;

// The Fock builders use the same tolerance for the symmetry of a density.
constexpr double kDensityTolerance = 1e-9;

} // namespace

qcx::Result<qcx::grid::XcSymmetry> BuildXcSymmetry(const qcx::molecule::Molecule& molecule,
                                                   const qcx::basisset::BasisSet& basis) {
    auto reduction = qcx::scf::BuildSymmetryReduction(molecule, basis);

    if (!reduction.has_value())
    {
        if (qcx::scf::IsSymmetryUnavailable(reduction.error()))
        {
            return qcx::grid::XcSymmetry{};
        }

        return std::unexpected(reduction.error());
    }

    qcx::grid::XcSymmetry symmetry;

    if (reduction->groupOrder > 1)
    {
        symmetry.operations.operations = std::move(reduction->operations);
        symmetry.operations.center = reduction->center;
        symmetry.operations.tolerance = kPositionToleranceBohr;
        symmetry.permutation = std::move(reduction->permutation);
        symmetry.sign = std::move(reduction->sign);
    }

    return symmetry;
}

qcx::Result<qcx::grid::XcGridEngine> CreateXcGridEngine(const qcx::molecule::Molecule& molecule,
                                                        const qcx::basisset::BasisSet& basis,
                                                        std::string_view functionalName,
                                                        const qcx::grid::XcGridSettings& settings,
                                                        const Eigen::MatrixXd& densityAlpha,
                                                        const Eigen::MatrixXd& densityBeta,
                                                        const excgrid::ConsumerSupport& support) {
    auto symmetry = BuildXcSymmetry(molecule, basis);

    if (!symmetry.has_value())
    {
        return std::unexpected(symmetry.error());
    }

    if (!symmetry->permutation.empty())
    {
        const auto geometry = qcx::grid::ToExcgridGeometry(molecule);

        if (!geometry.has_value())
        {
            return std::unexpected(geometry.error());
        }

        const auto average = qcx::grid::SymmetryAverage::Create(
            *symmetry, *geometry, symmetry->permutation.front().size());

        if (!average.has_value())
        {
            return std::unexpected(average.error());
        }

        if (!average->IsInvariant(densityAlpha, kDensityTolerance) ||
            !average->IsInvariant(densityBeta, kDensityTolerance))
        {
            symmetry = qcx::grid::XcSymmetry{};
        }
    }

    return qcx::grid::XcGridEngine::Create(
        molecule, basis, functionalName, settings, *symmetry, support);
}

} // namespace qcx::properties
