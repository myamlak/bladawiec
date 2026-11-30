// The micro-GEMM dispatch of the MD transforms: the runtime tier gate the
// callers read, the tier bodies this build carries, and the public entries
// that select between them.
//
// The AVX2 bodies are integrals/isa_avx2/md_bra_simd_avx2.cpp, compiled at the
// AVX2 tier in a directory of its own. The baseline bodies are the portable
// md_gemm.hpp kernels under the tier names MicroGemmAddBaseline /
// MicroGemmSimdBaseline. Only one tier's bodies are compiled here: a dispatch
// build compiles this unit at the baseline while the image still carries the
// vector unit, so the public entry cannot be written in terms of this unit's
// own flags. QcxIsaCarriesAvx2 is 1 where the build carries the vector arm
// (QCX_ISA=avx2 and a dispatch build) and 0 at QCX_ISA=baseline, where the
// vector unit is not linked.
//
// The runtime gate is unchanged: md_transform.hpp caches HasAvx2Fma() and
// selects between MicroGemmAddSimd / MicroGemmSimd and the portable kernels
// directly, so the SIMD entries below are never entered on a machine without
// AVX2. The tier names are internal to this pair of units; callers keep the
// names in md_bra_simd.hpp.

#include "md_bra_simd.hpp"

#include <cstddef>
#include <qcx/backend/cpu_features.hpp>

// The build states whether the image carries the vector arm: 1 at
// QCX_ISA=avx2 and in a dispatch build, 0 at QCX_ISA=baseline. It is a build
// statement rather than a derivation from this unit's flags, because a
// dispatch build compiles every first-party unit at the baseline while the
// image still carries both tiers. A build that does not state it is refused
// here rather than compiled silently as the baseline.
#if !defined(QcxIsaCarriesAvx2)
#error "QcxIsaCarriesAvx2 is undefined: the build must state the tier this image carries"
#endif

#if !QcxIsaCarriesAvx2
#include "md_gemm.hpp"
#endif

namespace qcx::integrals::internal {

#if QcxIsaCarriesAvx2

// The AVX2 tier's bodies (integrals/isa_avx2/md_bra_simd_avx2.cpp).
void MicroGemmAddAvx2(
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): (m, n, k) micro-gemm order.
    std::size_t m,
    std::size_t n,
    std::size_t k,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): (a, b, c) buffers, same order.
    const double* a,
    const double* b,
    double* c);
void MicroGemmSimdAvx2(
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): (m, n, k) micro-gemm order.
    std::size_t m,
    std::size_t n,
    std::size_t k,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): (a, b, c) buffers, same order.
    const double* a,
    const double* b,
    double* c);

#else

// The baseline tier's bodies: the portable kernels the runtime gate selects on
// a machine without AVX2, under their own tier names so a dispatch image's two
// tiers never share a symbol.
void MicroGemmAddBaseline(
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): (m, n, k) micro-gemm order.
    std::size_t m,
    std::size_t n,
    std::size_t k,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): (a, b, c) buffers, same order.
    const double* a,
    const double* b,
    double* c) {
    MicroGemmAdd<double>(m, n, k, a, b, c);
}

void MicroGemmSimdBaseline(
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): (m, n, k) micro-gemm order.
    std::size_t m,
    std::size_t n,
    std::size_t k,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): (a, b, c) buffers, same order.
    const double* a,
    const double* b,
    double* c) {
    MicroGemm<double>(m, n, k, a, b, c);
}

#endif

bool HasAvx2Fma() noexcept {
    // The carried set is the build's half and CpuHasAvx2Fma() the machine's:
    // at QCX_ISA=baseline no vector unit is linked, so the runtime predicate
    // alone would select an entry that does not exist.
    return QcxIsaCarriesAvx2 != 0 && qcx::backend::CpuHasAvx2Fma();
}

void MicroGemmAddSimd(
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): (m, n, k) micro-gemm order.
    std::size_t m,
    std::size_t n,
    std::size_t k,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): (a, b, c) buffers, same order.
    const double* a,
    const double* b,
    double* c) {
#if QcxIsaCarriesAvx2
    MicroGemmAddAvx2(m, n, k, a, b, c);
#else
    MicroGemmAddBaseline(m, n, k, a, b, c);
#endif
}

void MicroGemmSimd(
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): (m, n, k) micro-gemm order.
    std::size_t m,
    std::size_t n,
    std::size_t k,
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): (a, b, c) buffers, same order.
    const double* a,
    const double* b,
    double* c) {
#if QcxIsaCarriesAvx2
    MicroGemmSimdAvx2(m, n, k, a, b, c);
#else
    MicroGemmSimdBaseline(m, n, k, a, b, c);
#endif
}

} // namespace qcx::integrals::internal
