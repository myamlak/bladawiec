#pragma once

// The baseline-side wrapper around the Fock contraction: the Eigen matrices,
// the ShellPairList and the per-call options, flattened into the pointer-only
// FockContractView. Only baseline units include this header; the tier copy
// units include fock_contract_body.hpp and nothing here.

#include "internal/fock_contract_view.hpp"
#include "qcx/integrals/shell_pairs.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <vector>

namespace qcx::integrals::internal {

static_assert(!Eigen::MatrixXd::IsRowMajor, "the Fock contract view assumes a column-major matrix");

// Everything the kernel needs besides the block/quartet/pair indices, narrowed
// to the kernel's actual reads and writes (fock_build.cpp builds this from the
// contractor). Kept as the baseline aggregate the builders already construct;
// MakeFockContractView flattens it.
struct FockContractContext {
    const ShellPairList& pairList;
    const Eigen::MatrixXd& density;
    Eigen::MatrixXd& fock;
    bool buildExchangeOnly;
    bool buildCoulombOnly;
    double densityThreshold = 0.0;
    const std::vector<double>* pairMaxDensity = nullptr;
    std::size_t* elementDrops = nullptr;
    double blockWeight = 1.0;
};

/// Flattens the context and the quartet into the tier-facing view. Baseline
/// code only: it reads Eigen's pointer/stride and the ShellPairList's vectors.
FockContractView MakeFockContractView(const ShellQuartet& quartet,
                                      std::size_t pairBra,
                                      std::size_t pairKet,
                                      const FockContractContext& context) noexcept;

/// Dispatches one computed quartet block to the carried tier's entry.
/// \param block The quartet's computed ERI block.
/// \param quartet The quartet's canonical-role shells.
/// \param pairBra The canonical bra pair index (into pairList).
/// \param pairKet The canonical ket pair index.
/// \param context The contract context (density, target Fock, mode flags).
/// \param forceScalarContract Force the scalar kernel (the options pin).
void ContractBlock(const double* block,
                   const ShellQuartet& quartet,
                   std::size_t pairBra,
                   std::size_t pairKet,
                   const FockContractContext& context,
                   bool forceScalarContract) noexcept;

} // namespace qcx::integrals::internal
