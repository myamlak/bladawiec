// The baseline copy of the Fock-contraction kernel, out of line and out of
// the AVX2 tier: this unit is compiled without /arch:AVX2 or
// -mavx2 -mfma -mf16c, so the body it instantiates is code a processor
// without AVX2 can execute. The dispatcher (internal::ContractBlock) enters it
// when FockAvx2Available() is false or the caller pinned the scalar contract.
//
// The body's helpers are static: this object defines the entry and
// FockScalarCopyIsBaseline, and no library inline function.

#include "internal/fock_contract_body.hpp"

namespace qcx::integrals::internal {

struct AccumulateBlockScalarTag {};

void AccumulateBlockScalar(const double* block, const FockContractView& view) noexcept {
    AccumulateBlockBody<AccumulateBlockScalarTag>(block, view);
}

bool FockScalarCopyIsBaseline() noexcept {
#if defined(__AVX2__)
    return false;
#else
    return true;
#endif
}

} // namespace qcx::integrals::internal
