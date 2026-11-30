#pragma once

// The one revision-dependent piece of the digest driver: how a corpus block
// reaches each compiled copy of the contraction kernel. The corpus, the hash
// and the record do not change between revisions; only this adapter does, and
// it picks its side by what the tree has:
//
//   * origin/main and the pre-refactor branch commit: FockContractContext
//     and the (block, ShellQuartet, pairBra, pairKet, context) entries
//     (integrals/src/internal/fock_contract_kernel.hpp);
//   * after the Q-604 refactor: FockContractView, built per quartet by
//     MakeFockContractView, and the (block, view) noexcept entries.
//
// So one driver source builds unchanged at both commits, which is what a
// cross-revision digest needs.

#include "corpus.hpp"

#include <Eigen/Core>
#include <cstddef>
#include <string_view>
#include <vector>

#if __has_include("internal/fock_contract_view.hpp")
#include "internal/fock_contract_eigen.hpp"
#include "internal/fock_contract_view.hpp"
#else
#include "internal/fock_contract_kernel.hpp"
#endif

namespace qcx::tools::fockdigest {

#if __has_include("internal/fock_contract_view.hpp")
/// The adapter this build took, for the record.
inline constexpr std::string_view kAdapter = "view";
#else
/// The adapter this build took, for the record.
inline constexpr std::string_view kAdapter = "context";
#endif

/// The two compiled copies of the kernel.
enum class Entry { kScalar, kAvx2 };

/// Whether the copy can run on this host and this build's tier.
inline bool EntryAvailable(Entry entry) {
    return entry == Entry::kScalar || qcx::integrals::internal::FockAvx2Available();
}

/// Contracts every quartet of the corpus under one variant, in corpus order,
/// through one entry, into \p fock; the element drops land in \p drops.
inline void ContractCorpus(Entry entry,
                           const qcx::integrals::ShellPairList& list,
                           const std::vector<Quartet>& quartets,
                           const std::vector<std::vector<double>>& blocks,
                           const Variant& variant,
                           const Eigen::MatrixXd& density,
                           const std::vector<double>& pairMax,
                           Eigen::MatrixXd& fock,
                           std::size_t& drops) {
    namespace in = qcx::integrals::internal;
    const bool exchangeOnly = variant.sections == Sections::kExchangeOnly;
    const bool coulombOnly = variant.sections == Sections::kCoulombOnly;
    const std::vector<double>* filter = variant.filter ? &pairMax : nullptr;

#if __has_include("internal/fock_contract_view.hpp")
    const in::FockContractContext context{list,
                                          density,
                                          fock,
                                          exchangeOnly,
                                          coulombOnly,
                                          kDensityThreshold,
                                          filter,
                                          &drops,
                                          variant.blockWeight};

    for (std::size_t q = 0; q < quartets.size(); ++q)
    {
        const in::FockContractView view = in::MakeFockContractView(
            quartets[q].shells, quartets[q].pairBra, quartets[q].pairKet, context);
        entry == Entry::kScalar ? in::AccumulateBlockScalar(blocks[q].data(), view)
                                : in::AccumulateBlockAvx2(blocks[q].data(), view);
    }
#else
    for (std::size_t q = 0; q < quartets.size(); ++q)
    {
        const in::FockContractContext context{list,
                                              density,
                                              fock,
                                              exchangeOnly,
                                              coulombOnly,
                                              kDensityThreshold,
                                              filter,
                                              &drops,
                                              variant.blockWeight};
        entry == Entry::kScalar ? in::AccumulateBlockScalar(blocks[q].data(),
                                                            quartets[q].shells,
                                                            quartets[q].pairBra,
                                                            quartets[q].pairKet,
                                                            context)
                                : in::AccumulateBlockAvx2(blocks[q].data(),
                                                          quartets[q].shells,
                                                          quartets[q].pairBra,
                                                          quartets[q].pairKet,
                                                          context);
    }
#endif
}

} // namespace qcx::tools::fockdigest
