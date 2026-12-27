#pragma once

/// Test-only exact product-space RI-J-link builder.
///
/// The public BasisSet API places auxiliary shells on molecular atoms and has
/// no floating product-centre list, so the exact product-space auxiliary basis
/// of the H3 acceptance test is supplied as dense Gram data here. The factory
/// is internal to the test seam and is not exposed through a public header.

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/ri_engine.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"

#include <Eigen/Core>

namespace qcx::integrals::internal {

/// Builds an RiJkFockBuilder over an explicit dense product-space
/// factorization: the contraction matrix B (n^2 x nAux) and metric M
/// (nAux x nAux). The direct-exchange half is created with the same options as
/// the production builder.
qcx::Result<RiJkFockBuilder> CreateExactProductSpaceBuilderForTesting(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& coreHamiltonian,
    const Eigen::MatrixXd& riMatrix,
    const Eigen::MatrixXd& metric,
    const RiEngineOptions& options = {});

} // namespace qcx::integrals::internal
