#pragma once

// The Fock contraction's tier-facing contract: pointers and extents only.
// This header includes <cstddef> and nothing else, so a unit compiled at a
// vector tier that includes it can instantiate no library inline function.
// The Eigen/pair-list wrapper lives in fock_contract_eigen.hpp (baseline
// units only).

#include <cstddef>

namespace qcx::integrals::internal {

/// Everything the kernel reads and writes besides the block itself.
///
/// Built by MakeFockContractView (fock_contract_eigen.hpp, baseline code) from
/// the contractor's Eigen matrices and ShellPairList, once per quartet block.
/// The quartet's shell indices, per-shell offsets and function counts are
/// flattened into the view so the tier body reads only arrays and cannot call
/// ShellFunctionCount, PairIndexOf or any container accessor.
struct FockContractView {
    const double* density = nullptr; ///< Column-major, basisDimension^2.
    std::ptrdiff_t densityStride = 0; ///< Eigen's outerStride(), in elements.
    double* fock = nullptr; ///< Column-major, basisDimension^2.
    std::ptrdiff_t fockStride = 0;
    std::size_t basisDimension = 0; ///< The Debug index asserts' bound.
    std::size_t shellCount = 0; ///< The pair index's n (BodyPairIndex).
    std::size_t a = 0; ///< The quartet's shell indices, canonical roles.
    std::size_t b = 0;
    std::size_t c = 0;
    std::size_t d = 0;
    std::size_t pairBra = 0; ///< The canonical bra pair index.
    std::size_t pairKet = 0; ///< The canonical ket pair index.
    std::size_t offsetA = 0; ///< First global function of shell a.
    std::size_t offsetB = 0;
    std::size_t offsetC = 0;
    std::size_t offsetD = 0;
    std::size_t countA = 0; ///< Function count of shell a.
    std::size_t countB = 0;
    std::size_t countC = 0;
    std::size_t countD = 0;
    const double* pairMaxDensity = nullptr; ///< [pairCount], or null.
    std::size_t pairCount = 0; ///< 0: the per-element filter is off.
    double densityThreshold = 0.0;
    std::size_t* elementDrops = nullptr; ///< Null: no counting.
    bool buildExchangeOnly = false;
    bool buildCoulombOnly = false;
    double blockWeight = 1.0; ///< The strong form's orbit multiplicity.
};

/// True when the CPU reports AVX2 (cpuid + OSXSAVE, cached) and the image
/// carries the vector arm - the gate the dispatch reads.
bool FockAvx2Available() noexcept;

/// The /arch:AVX2 copy of the kernel. Call only when FockAvx2Available()
/// holds; otherwise the codegen the TU compiled with may fault on the host.
void AccumulateBlockAvx2(const double* block, const FockContractView& view) noexcept;

/// The baseline copy of the kernel, compiled without the AVX2 tier so a host
/// whose processor has no AVX2 can run it.
void AccumulateBlockScalar(const double* block, const FockContractView& view) noexcept;

/// Whether the scalar copy's translation unit was compiled without the AVX2
/// tier: the fact a test asserts to prove the fallback body is the portable
/// one rather than the vector body at a different entry.
bool FockScalarCopyIsBaseline() noexcept;

} // namespace qcx::integrals::internal
