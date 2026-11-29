#pragma once

// The tier-local copies of the packed-block layout and the pair index.
//
// A tier object must not define the public inline helpers externally: both
// tier copies and the baseline units emit them in Debug, and the linker may
// keep the vector one. The public helpers keep their external linkage for
// their other consumers; these copies are constexpr and internal to each copy
// unit. fock_contract_simd.cpp pins them against the public definitions with a
// consteval sweep, and FockContractBodyTest pins the pair index exhaustively.

#include <cstddef>

namespace qcx::integrals::internal {

/// The packed-block offset, mirroring qcx::integrals::EriBlockIndex (bra rows
/// f_j*n_i + f_i, ket columns f_l*n_k + f_k, row-major). The public nJ
/// parameter is kept for a drop-in signature; it is unused, as it is there.
static constexpr std::size_t BodyEriBlockIndex(std::size_t fi,
                                               std::size_t fj,
                                               std::size_t fk,
                                               std::size_t fl,
                                               std::size_t nI,
                                               [[maybe_unused]] std::size_t nJ,
                                               std::size_t nK,
                                               std::size_t nL) noexcept {
    return ((fj * nI + fi) * (nK * nL)) + (fl * nK + fk);
}

/// The canonical pair index of (i, j) in an n-shell list, mirroring
/// qcx::integrals::PairIndexOf's upper-triangle position. The public function
/// takes a ShellPairList and reads its vector of shells; this copy takes the
/// count.
static constexpr std::size_t BodyPairIndex(std::size_t i, std::size_t j, std::size_t n) noexcept {
    const std::size_t lo = (i < j) ? i : j;
    const std::size_t hi = (i < j) ? j : i;
    return lo * (2 * n - lo + 1) / 2 + (hi - lo);
}

} // namespace qcx::integrals::internal
