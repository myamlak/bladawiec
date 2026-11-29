// The AVX2 copy of the Fock-contraction kernel: the one body from
// internal/fock_contract_body.hpp, compiled at the AVX2 tier in a directory of
// its own and entered only after FockAvx2Available(). The baseline copy is
// isa_baseline/fock_contract_scalar.cpp; each dispatcher (fock_build.cpp,
// lean_fock_build.cpp) goes through internal::ContractBlock.
//
// The tier is the directory's, not the program's: in a dispatch build every
// first-party unit is compiled at the baseline while the image still carries
// the vector arm, so a vector body kept in a shared source file would be the
// baseline codegen behind the vector entry's name. The body's helpers are
// static, so this object defines exactly one external function, its entry.
//
// Both copies must deliver bit-identical output: the contraction pin is
// program-wide, and fock_build_test.cpp's dispatch A/B is the measured
// statement of the two copies' agreement.

#include "internal/fock_contract_body.hpp"

#include <qcx/backend/cpu_features.hpp>

#if !QcxIsaAvx2Fma
#error "integrals/isa_avx2/fock_contract_avx2.cpp: this unit must be compiled at the AVX2 tier"
#endif

namespace qcx::integrals::internal {

struct AccumulateBlockAvx2Tag {};

void AccumulateBlockAvx2(const double* block, const FockContractView& view) noexcept {
    AccumulateBlockBody<AccumulateBlockAvx2Tag>(block, view);
}

} // namespace qcx::integrals::internal
