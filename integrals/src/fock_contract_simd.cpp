// The Fock-contraction dispatch: the runtime gate the callers read, and the
// baseline image's definition of the vector entry it can never reach.
//
// The vector body is integrals/isa_avx2/fock_contract_avx2.cpp, compiled at
// the AVX2 tier in a directory of its own; the baseline body is
// integrals/isa_baseline/fock_contract_scalar.cpp, compiled without the tier
// in every build. A dispatch build compiles this unit at the baseline while
// the image still carries the vector unit, so the gate cannot be written in
// terms of this unit's own flags: QcxIsaCarriesAvx2 is 1 where the build
// carries the vector arm (QCX_ISA=avx2 and a dispatch build) and 0 at
// QCX_ISA=baseline, where the vector unit is not linked.
//
// At QCX_ISA=baseline the vector entry has no unit to come from, so this file
// defines it as the baseline body. The gate above answers false there, so the
// definition is never entered; it keeps the two dispatchers (fock_build.cpp,
// lean_fock_build.cpp) linking without a conditional at their call sites.

#include "internal/fock_contract_kernel.hpp"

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

namespace qcx::integrals::internal {

bool FockAvx2Available() noexcept {
    // The detection lives in qcx/backend/cpu_features.hpp, one predicate per
    // requirement. This TU gates on the AVX2 contract and NOT on FMA, which is
    // what the vector copy needs: MSVC at its default /fp:precise does not
    // contract, so that copy differs from the scalar copy in vector width
    // alone (the fock_build_test dispatch A/B band is bit-exact on MSVC
    // Release for that reason). On GNU the -mfma flag the vector unit is built
    // with does let -ffp-contract=fast fuse, which is why that band is a few
    // ulps there and not zero - read cpu_features.hpp before changing this to
    // the FMA predicate.
    static const bool available = QcxIsaCarriesAvx2 != 0 && qcx::backend::CpuHasAvx2();
    return available;
}

#if !QcxIsaCarriesAvx2
void AccumulateBlockAvx2(const double* block,
                         const ShellQuartet& quartet,
                         std::size_t pairBra,
                         std::size_t pairKet,
                         const FockContractContext& context) {
    // No vector unit in this image: the entry the dispatchers name is the
    // baseline body, which is the same template instantiation. The gate above
    // keeps it out of every call.
    AccumulateBlockScalar(block, quartet, pairBra, pairKet, context);
}
#endif

} // namespace qcx::integrals::internal
