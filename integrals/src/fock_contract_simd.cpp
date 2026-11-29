// The Fock-contraction dispatch: the runtime gate, the Eigen/pair-list view
// construction, and the one dispatch the builders call.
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
// defines it as the baseline body. The gate answers false there, so the
// definition is never entered; it keeps the dispatchers linking without a
// conditional at their call sites.
//
// This unit is baseline code (Eigen, ShellPairList) and belongs to no tier
// object. The view it builds is pointers and extents only; the tier body
// includes nothing from here.

#include "internal/fock_contract_eigen.hpp"
#include "internal/fock_contract_index.hpp"
#include "qcx/integrals/eri_block_layout.hpp"

#include <cstddef>
#include <qcx/backend/cpu_features.hpp>

// The build states whether the image carries the vector arm: 1 at
// QCX_ISA=avx2 and in a dispatch build, 0 at QCX_ISA=baseline. It is a build
// statement rather than a derivation from this unit's flags.
#if !defined(QcxIsaCarriesAvx2)
#error "QcxIsaCarriesAvx2 is undefined: the build must state the tier this image carries"
#endif

namespace qcx::integrals::internal {

bool FockAvx2Available() noexcept {
    // The detection lives in qcx/backend/cpu_features.hpp. This TU gates on the
    // AVX2 contract, not on FMA: the vector copy and the scalar copy differ in
    // vector width, and the contraction pin keeps the arithmetic two-rounding
    // on every tier.
    static const bool available = QcxIsaCarriesAvx2 != 0 && qcx::backend::CpuHasAvx2();
    return available;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): (pairBra, pairKet) is the documented pair
// order.
FockContractView MakeFockContractView(const ShellQuartet& quartet,
                                      std::size_t pairBra,
                                      std::size_t pairKet,
                                      const FockContractContext& context) noexcept {
    FockContractView view;
    view.density = context.density.data();
    view.densityStride = context.density.outerStride();
    view.fock = context.fock.data();
    view.fockStride = context.fock.outerStride();
    view.basisDimension = static_cast<std::size_t>(context.fock.rows());
    view.shellCount = context.pairList.shells.size();

    view.a = quartet.i;
    view.b = quartet.j;
    view.c = quartet.k;
    view.d = quartet.l;
    view.pairBra = pairBra;
    view.pairKet = pairKet;

    view.offsetA = context.pairList.shells[view.a].functionOffset;
    view.offsetB = context.pairList.shells[view.b].functionOffset;
    view.offsetC = context.pairList.shells[view.c].functionOffset;
    view.offsetD = context.pairList.shells[view.d].functionOffset;
    view.countA = ShellFunctionCount(context.pairList.shells[view.a]);
    view.countB = ShellFunctionCount(context.pairList.shells[view.b]);
    view.countC = ShellFunctionCount(context.pairList.shells[view.c]);
    view.countD = ShellFunctionCount(context.pairList.shells[view.d]);

    view.pairMaxDensity =
        context.pairMaxDensity != nullptr ? context.pairMaxDensity->data() : nullptr;
    view.pairCount = context.pairMaxDensity != nullptr ? context.pairMaxDensity->size() : 0;
    view.densityThreshold = context.densityThreshold;
    view.elementDrops = context.elementDrops;
    view.buildExchangeOnly = context.buildExchangeOnly;
    view.buildCoulombOnly = context.buildCoulombOnly;
    view.blockWeight = context.blockWeight;
    return view;
}

void ContractBlock(const double* block,
                   const ShellQuartet& quartet,
                   std::size_t pairBra,
                   std::size_t pairKet,
                   const FockContractContext& context,
                   bool forceScalarContract) noexcept {
    const FockContractView view = MakeFockContractView(quartet, pairBra, pairKet, context);

    if (FockAvx2Available() && !forceScalarContract)
    {
        AccumulateBlockAvx2(block, view);
    } else
    {
        AccumulateBlockScalar(block, view);
    }
}

#if !QcxIsaCarriesAvx2
void AccumulateBlockAvx2(const double* block, const FockContractView& view) noexcept {
    // No vector unit in this image: the entry the dispatchers name is the
    // baseline body. The gate above keeps it out of every call.
    AccumulateBlockScalar(block, view);
}
#endif

namespace {

// The tier-local index copies must agree with the public layout at every
// shell size the parser can produce and every in-range function index. A
// compile-time sweep makes a drift a build failure at zero run-time cost.
consteval bool BodyLayoutAgreesWithThePublicLayout() {
    // The shell sizes a contraction of l <= 6 produces (Cartesian 1,3,6,10,
    // 15,21,28 times a contraction count of 1..3 reaches these). The
    // consteval check samples the smallest, a middle and the largest size in
    // each dimension: clang's default constexpr step budget (about one
    // million) does not fit the full product, and a build must not need a
    // raised limit. The exhaustive sweep is the runtime FockContractBodyTest.
    constexpr std::size_t kSizes[] = {1, 3, 28};

    for (const std::size_t nI : kSizes)
    {
        for (const std::size_t nJ : kSizes)
        {
            for (const std::size_t nK : kSizes)
            {
                for (const std::size_t nL : kSizes)
                {
                    const std::size_t fi[] = {0, nI - 1};
                    const std::size_t fj[] = {0, nJ - 1};
                    const std::size_t fk[] = {0, nK - 1};
                    const std::size_t fl[] = {0, nL - 1};

                    for (const std::size_t a : fi)
                    {
                        for (const std::size_t b : fj)
                        {
                            for (const std::size_t c : fk)
                            {
                                for (const std::size_t d : fl)
                                {
                                    if (BodyEriBlockIndex(a, b, c, d, nI, nJ, nK, nL) !=
                                        qcx::integrals::EriBlockIndex(a, b, c, d, nI, nJ, nK, nL))
                                    {
                                        return false;
                                    }
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    return true;
}

static_assert(BodyLayoutAgreesWithThePublicLayout(),
              "fock_contract_index.hpp's BodyEriBlockIndex drifted from EriBlockIndex");

} // namespace

} // namespace qcx::integrals::internal
