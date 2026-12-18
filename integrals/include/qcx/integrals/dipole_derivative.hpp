#pragma once

/// \file
/// The nuclear-coordinate derivative of the dipole integrals contracted with a
/// fixed AO density: the density-held part of an analytic infrared intensity.

#include "qcx/error.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>
#include <array>
#include <utility>

namespace qcx::basisset {
class BasisSet;
}

namespace qcx::integrals {

/// The nuclear-coordinate derivative of the fixed-density dipole contraction.
///
/// For each dipole axis `b` the returned vector holds, at entry
/// `q = 3 * atom + axis`, the derivative with respect to that nuclear
/// coordinate of
///     sum_{mu,nu} D_{mu,nu} <mu| r_b - origin_b |nu>
/// at fixed AO density matrix `D` in the reference geometry - the density does
/// not move with the nuclei. Together with the nuclear-charge term and the
/// density-response term it gives the derivative of the molecular dipole along
/// a normal mode, and so the infrared intensity.
///
/// Every canonical shell pair is walked once per dipole axis; only the atoms
/// carrying the pair's two shells differentiate (the operator's origin is
/// fixed), so each pair contributes to at most six coordinates.
/// \param molecule The molecule providing the atom coordinates (Bohr).
/// \param basisSet The basis set; every shell must satisfy l <= kMaxEngineL.
/// \param density The AO density matrix, numBasis x numBasis, symmetric, in the
/// basis set's function order.
/// \param origin The reference point the dipole operator is measured from
/// (Bohr); the default is the coordinate origin.
/// \returns Three vectors of length 3 * AtomCount() (axis 0, 1, 2 = x, y, z),
/// or an Error: the shell-pair build's refusal, or kInvalidArgument for a
/// density that is not numBasis x numBasis.
/// \ingroup qcx-integrals
qcx::Result<std::array<Eigen::VectorXd, 3>> ComputeDipoleDerivativeContraction(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    const std::array<double, 3>& origin = {0.0, 0.0, 0.0});

} // namespace qcx::integrals
