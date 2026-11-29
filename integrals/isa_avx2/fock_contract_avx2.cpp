// The AVX2 copy of the Fock-contraction kernel: the one kernel body from
// internal/fock_contract_kernel.hpp, compiled at the AVX2 tier in a directory
// of its own (isa_avx2/ states the tier, as isa_baseline/ states its absence)
// and entered only after FockAvx2Available() - the build's carried set AND the
// runtime cpuid check - has answered true. The baseline copy is
// isa_baseline/fock_contract_scalar.cpp; each dispatcher
// (FockContractor::AccumulateBlock, LeanDirectFockBuilder) names the two
// entries by tier.
//
// The tier is the directory's, not the program's: in a dispatch build every
// first-party unit is compiled at the baseline while the image still carries
// the vector arm, so a vector body kept in a shared source file would be the
// baseline codegen behind the vector entry's name. Auto-vectorization only -
// no hand-written intrinsics in this first shape.
//
// Both copies must deliver bit-identical output: the contraction pin is
// program-wide, and fock_build_test.cpp's dispatch A/B band is the measured
// statement of the two copies' agreement.

#include "internal/fock_contract_kernel.hpp"

#include <cstddef>
#include <qcx/backend/cpu_features.hpp>

#if !QcxIsaAvx2Fma
#error "integrals/isa_avx2/fock_contract_avx2.cpp: this unit must be compiled at the AVX2 tier"
#endif

namespace qcx::integrals::internal {

void AccumulateBlockAvx2(const double* block,
                         const ShellQuartet& quartet,
                         std::size_t pairBra,
                         std::size_t pairKet,
                         const FockContractContext& context) {
    AccumulateBlockKernel<AccumulateBlockAvx2Tag>(block, quartet, pairBra, pairKet, context);
}

} // namespace qcx::integrals::internal
