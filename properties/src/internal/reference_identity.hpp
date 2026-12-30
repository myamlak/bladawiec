#pragma once

/// The identity of a spin reference: what makes a spectrum solved at one
/// geometry and density refusable at another.

#include "qcx/error.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/response/response_gradient.hpp"
#include "qcx/scf/spin_gradient_reference.hpp"

#include <span>
#include <vector>

namespace qcx::properties::internal {

/// Digests the coordinates and both spin densities.
inline qcx::Result<response::ResponseReferenceIdentity> SpinReferenceIdentity(
    const qcx::molecule::Molecule& molecule, const qcx::scf::SpinGradientReference& reference) {
    std::vector<double> coordinates;
    coordinates.reserve(3 * molecule.AtomCount());

    for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            coordinates.push_back(molecule.CoordinatesBohr()(atom, axis));
        }
    }

    std::vector<double> densities;
    densities.reserve(
        static_cast<std::size_t>(reference.densityAlpha.size() + reference.densityBeta.size()));

    for (const Eigen::MatrixXd* density : {&reference.densityAlpha, &reference.densityBeta})
    {
        densities.insert(densities.end(), density->data(), density->data() + density->size());
    }

    return response::MakeResponseReferenceIdentity(coordinates, densities);
}

} // namespace qcx::properties::internal
