#pragma once

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/grid/xc_grid_engine.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <string_view>

/// \file
/// \ingroup qcx-properties
/// The symmetry of a molecule for the exchange-correlation grid.

namespace qcx::properties {

/// The symmetry by which the integration grid is reduced: the group of the
/// integral builders (scf::BuildSymmetryReduction), in the grid module's type.
///
/// The builders skip a group that maps every shell pair to itself, because it
/// saves them nothing. The grid does not: the mirror plane of a planar molecule
/// halves its points.
/// \param molecule The molecule.
/// \param basis The orbital basis.
/// \returns The symmetry, empty when the molecule has none that can be used, or
/// an Error of the symmetry analysis.
/// \ingroup qcx-properties
qcx::Result<qcx::grid::XcSymmetry> BuildXcSymmetry(const qcx::molecule::Molecule& molecule,
                                                   const qcx::basisset::BasisSet& basis);

/// Creates the engine that integrates a pair of spin densities with the least
/// work: on the grid reduced by symmetry when the molecule and both densities
/// have one, otherwise on the full grid.
/// \param molecule The molecule the grid is centered on.
/// \param basis The orbital basis.
/// \param functionalName A shipped functional name.
/// \param settings The grid settings.
/// \param densityAlpha The alpha spin density.
/// \param densityBeta The beta spin density.
/// \param support What the consuming run can build; a range-separated
/// functional resolves only when it carries rangeSeparatedExchange = true.
/// \returns The engine, or an Error of BuildXcSymmetry or XcGridEngine::Create.
/// \ingroup qcx-properties
qcx::Result<qcx::grid::XcGridEngine> CreateXcGridEngine(const qcx::molecule::Molecule& molecule,
                                                        const qcx::basisset::BasisSet& basis,
                                                        std::string_view functionalName,
                                                        const qcx::grid::XcGridSettings& settings,
                                                        const Eigen::MatrixXd& densityAlpha,
                                                        const Eigen::MatrixXd& densityBeta,
                                                        const excgrid::ConsumerSupport& support = {});

} // namespace qcx::properties
