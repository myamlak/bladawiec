#pragma once

#include "qcx/error.hpp"
#include "qcx/grid/refusals.hpp"
#include "qcx/grid/xc_grid_engine.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <excgrid/grid_derivatives.hpp>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace qcx::grid::internal {

inline qcx::Result<void> CheckKernelDerivativeProvider(
    const excgrid::GridDerivativeProvider& provider, std::string_view label) {
    if (provider.MaxOrder() < excgrid::DerivativeOrder::kFirst)
    {
        return std::unexpected(
            qcx::Refuse(qcx::grid::refusal::kXcDerivativeProvider,
                        std::string(label) + ": the provider supplies no first-order derivatives"));
    }

    return {};
}

inline qcx::Result<void> CheckKernelDerivativeTier(const excgrid::XcFunctional& functional,
                                                   std::string_view label,
                                                   const std::string& refusal) {
    if (!refusal.empty())
    {
        return std::unexpected(
            qcx::Refuse(qcx::grid::refusal::kXcTierRefused, std::string(label) + ": " + refusal));
    }

    (void)functional;
    return {};
}

// Completes derivatives of a potential from a reduced grid: the
// occupied-virtual and the occupied-occupied block of one set of orbitals, both
// flattened with the nuclear coordinate first and the virtual index last.
inline qcx::Result<void> CompleteOrbitalBlocks(const SymmetryAverage& average,
                                               std::string_view label,
                                               const Eigen::MatrixXd& moCoefficients,
                                               std::size_t numOccupied,
                                               std::size_t numVirtual,
                                               std::vector<double>& occupiedVirtual,
                                               std::vector<double>& occupiedOccupied) {
    const Eigen::Index occupied = static_cast<Eigen::Index>(numOccupied);
    const Eigen::Index virtuals = static_cast<Eigen::Index>(numVirtual);
    const auto occupiedActions = average.InOrbitals(moCoefficients.leftCols(occupied));
    const auto virtualActions = average.InOrbitals(moCoefficients.rightCols(virtuals));

    if (!occupiedActions.has_value() || !virtualActions.has_value())
    {
        return std::unexpected(
            qcx::Refuse(qcx::grid::refusal::kXcReducedGrid,
                        std::string(label) +
                            ": the symmetry by which the grid is reduced mixes the orbitals with "
                            "others; use an engine without symmetry"));
    }

    using RowMajor = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

    const auto complete = [&](std::vector<double>& values,
                              Eigen::Index columns,
                              const std::vector<Eigen::MatrixXd>& columnActions) {
        const std::size_t size = static_cast<std::size_t>(occupied * columns);
        const std::size_t coordinates = values.size() / size;
        std::vector<Eigen::MatrixXd> derivatives;
        derivatives.reserve(coordinates);

        for (std::size_t q = 0; q < coordinates; ++q)
        {
            derivatives.emplace_back(
                Eigen::Map<const RowMajor>(values.data() + q * size, occupied, columns));
        }

        average.OrbitalDerivatives(derivatives, *occupiedActions, columnActions);

        for (std::size_t q = 0; q < coordinates; ++q)
        {
            Eigen::Map<RowMajor>(values.data() + q * size, occupied, columns) = derivatives[q];
        }
    };

    complete(occupiedVirtual, virtuals, *virtualActions);
    complete(occupiedOccupied, occupied, *occupiedActions);
    return {};
}

} // namespace qcx::grid::internal
