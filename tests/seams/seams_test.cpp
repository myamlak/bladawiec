// The seams Phase 2 lays for Phases 3 to 8 (S1 to S15), as one list of
// contracts.
//
// THIS FILE IS THE ONE PLACE A SEAM CHANGES. Every row below pins a signature,
// an enumerator value, a refusal id or its owning phase. A change that moves
// any of them fails here, so it has to edit this file, and that edit is what a
// reviewer sees. A seam whose Phase 2 item has not landed yet is a PENDING row:
// the build fails the moment its header appears, so the item that lands it
// must convert the row into its static_asserts in the same change.
//
// Run-time checks (the S1 lifetime contract, the S13 adapter) live in
// calculation_seam_test.cpp; the S14 export rule is checked by
// tools/check_export_surface.py on the shared build.

#include "qcx/dispersion/refusals.hpp"
#include "qcx/driver/calculation.hpp"
#include "qcx/driver/calculation_surface.hpp"
#include "qcx/driver/refusals.hpp"
#include "qcx/grid/refusals.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/point_charges.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/io/refusals.hpp"
#include "qcx/memory/dense_view.hpp"
#include "qcx/molecule/harmonic.hpp"
#include "qcx/properties/refusals.hpp"
#include "qcx/refusal.hpp"
#include "qcx/response/refusals.hpp"
#include "qcx/response/response_state.hpp"
#include "qcx/scf/gradient_densities.hpp"
#include "qcx/scf/one_body_term.hpp"
#include "qcx/scf/refusals.hpp"
#include "qcx/storage/refusals.hpp"
#include "qcx/tensorstore/refusals.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <gtest/gtest.h>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

namespace {

using qcx::OwningPhase;
using qcx::RefusalInfo;

// ---------------------------------------------------------------------------
// S1  Calculation, immutable snapshots, MoveTo lifetime contract
// ---------------------------------------------------------------------------

using qcx::driver::Calculation;
using qcx::driver::CalculationSnapshot;
using qcx::driver::GuessPolicy;
using qcx::driver::OrbitalOrigin;

static_assert(static_cast<int>(GuessPolicy::kFresh) == 0);
static_assert(static_cast<int>(GuessPolicy::kProjectPrevious) == 1);
static_assert(static_cast<int>(OrbitalOrigin::kPolished) == 0);
static_assert(static_cast<int>(OrbitalOrigin::kLoopDiagonalization) == 1);

static_assert(std::is_same_v<decltype(&Calculation::Create),
                             qcx::Result<Calculation> (*)(const qcx::io::RunInput&)>);
static_assert(std::is_same_v<decltype(&Calculation::MoveTo),
                             qcx::Result<void> (Calculation::*)(
                                 std::span<const std::array<double, 3>>, GuessPolicy)>);
static_assert(
    std::is_same_v<decltype(&Calculation::Energy), qcx::Result<double> (Calculation::*)()>);
static_assert(std::is_same_v<decltype(&Calculation::Gradient),
                             qcx::Result<Eigen::VectorXd> (Calculation::*)()>);
// The snapshot is shared and immutable: a const pointee, never a reference
// into the calculation.
static_assert(
    std::is_same_v<decltype(&Calculation::Snapshot),
                   qcx::Result<std::shared_ptr<const CalculationSnapshot>> (Calculation::*)()>);
static_assert(
    std::is_same_v<decltype(&Calculation::AdmitResponseState),
                   qcx::Result<void> (Calculation::*)(const qcx::response::ResponseState&) const>);
static_assert(!std::is_copy_constructible_v<Calculation>);
static_assert(std::is_nothrow_move_constructible_v<Calculation>);
static_assert(std::is_same_v<decltype(CalculationSnapshot::generation), std::uint64_t>);
static_assert(
    std::is_same_v<decltype(CalculationSnapshot::gradient), std::optional<Eigen::VectorXd>>);

// ---------------------------------------------------------------------------
// S11  Refusal ids carrying an owning phase
// ---------------------------------------------------------------------------

static_assert(static_cast<int>(OwningPhase::kContract) == 0);
static_assert(static_cast<int>(OwningPhase::kPhase2) == 2);
static_assert(static_cast<int>(OwningPhase::kPhase8) == 8);
static_assert(static_cast<int>(OwningPhase::kOutOfScope) == 9);
static_assert(std::is_same_v<decltype(qcx::Error::id), std::string_view>);
static_assert(qcx::IsWellFormedRefusalId("driver.calculation.stale-response-state"));
static_assert(!qcx::IsWellFormedRefusalId("driver"));
static_assert(!qcx::IsWellFormedRefusalId("Driver.x"));
static_assert(!qcx::IsWellFormedRefusalId("driver..x"));
static_assert(!qcx::IsWellFormedRefusalId("driver.x-"));
// The debt/contract pairing: a kUnimplemented row is debt and cannot be a contract.
static_assert(!qcx::IsWellFormedRefusal(RefusalInfo{
    "driver.x", qcx::ErrorCode::kUnimplemented, OwningPhase::kContract, "s"}));
static_assert(!qcx::IsWellFormedRefusal(RefusalInfo{
    "driver.x", qcx::ErrorCode::kInvalidArgument, static_cast<OwningPhase>(1), "s"}));

// Every module that declares refusals contributes its table here. A module
// that adds a refusals.def adds one line, which is the visible edit.
struct ModuleTable {
    std::string_view module;
    std::span<const RefusalInfo> rows;
};

const std::array kModuleTables{
    ModuleTable{"dispersion", qcx::dispersion::refusal::kAll},
    ModuleTable{"grid", qcx::grid::refusal::kAll},
    ModuleTable{"integrals", qcx::integrals::refusal::kAll},
    ModuleTable{"io", qcx::io::refusal::kAll},
    ModuleTable{"properties", qcx::properties::refusal::kAll},
    ModuleTable{"response", qcx::response::refusal::kAll},
    ModuleTable{"scf", qcx::scf::refusal::kAll},
    ModuleTable{"storage", qcx::storage::refusal::kAll},
    ModuleTable{"tensorstore", qcx::tensorstore::refusal::kAll},
    ModuleTable{"driver", qcx::driver::refusal::kAll},
};

// The ids the later phases raise on seams still pending in Phase 2, with the
// phase each must carry when its seam lands and moves the row into the
// module's refusals.def. "Phase N tail" is spelt as Phase N; out of scope is
// kOutOfScope.
struct PlannedRefusal {
    std::string_view id;
    OwningPhase phase;
    std::string_view seam;
};

constexpr std::array kPlannedRefusals{
    PlannedRefusal{"scf.double-hybrid-provider-absent", OwningPhase::kPhase3, "S2"},
    PlannedRefusal{"properties.gradient-ri-two-particle", OwningPhase::kPhase3, "S3"},
    PlannedRefusal{"response.minus-not-served", OwningPhase::kPhase4, "S4"},
    PlannedRefusal{"integrals.jk-antisymmetric-density", OwningPhase::kPhase4, "S5"},
    PlannedRefusal{"properties.rohf-total-hessian", OwningPhase::kPhase4, "the rotation space"},
    PlannedRefusal{"integrals.kernel-kind-unserved", OwningPhase::kPhase5, "S6"},
    PlannedRefusal{"integrals.qfmm-device", OwningPhase::kPhase5, "the device QFMM path"},
    PlannedRefusal{"integrals.scalar-relativity-x2c", OwningPhase::kPhase8, "S9"},
    PlannedRefusal{"integrals.nuclear-model-gaussian", OwningPhase::kPhase8, "S9"},
    PlannedRefusal{"integrals.scalar-relativity-dkh2", OwningPhase::kPhase8, "S9"},
    PlannedRefusal{"scf.two-component", OwningPhase::kPhase8, "S5"},
    PlannedRefusal{"response.reference-unstable", OwningPhase::kContract, "S4"},
    PlannedRefusal{"driver.plugin-loading", OwningPhase::kOutOfScope, "S14"},
};

TEST(RefusalSeamTest, EveryRegisteredRowIsWellFormedAndOwnedByItsModule) {
    std::set<std::string_view> ids;

    for (const auto& table : kModuleTables)
    {
        ASSERT_FALSE(table.rows.empty()) << table.module << " declares an empty table";

        for (const auto& row : table.rows)
        {
            EXPECT_TRUE(qcx::IsWellFormedRefusal(row)) << row.id;
            EXPECT_TRUE(row.id.starts_with(std::string(table.module) + "."))
                << row.id << " is not prefixed by its module " << table.module;
            EXPECT_TRUE(ids.insert(row.id).second) << row.id << " is declared twice";
            EXPECT_NE(qcx::ToString(row.phase), "unknown") << row.id;
        }
    }
}

TEST(RefusalSeamTest, EveryPlannedIdCarriesAPhaseAndAgreesWithTheRegistry) {
    for (const auto& planned : kPlannedRefusals)
    {
        const RefusalInfo asRow{planned.id, qcx::ErrorCode::kUnimplemented, planned.phase, "s"};
        const bool contract = planned.phase == OwningPhase::kContract;
        EXPECT_TRUE(contract || qcx::IsWellFormedRefusal(asRow)) << planned.id;
        EXPECT_TRUE(qcx::IsWellFormedRefusalId(planned.id)) << planned.id;

        // A planned debt is owned by a phase after this one, or ruled out.
        const auto phase = static_cast<int>(planned.phase);
        EXPECT_TRUE(contract || (phase >= 3 && phase <= 9)) << planned.id;

        for (const auto& table : kModuleTables)
        {
            for (const auto& row : table.rows)
            {
                if (row.id == planned.id)
                {
                    EXPECT_EQ(row.phase, planned.phase)
                        << planned.id << " landed with another owning phase than planned";
                }
            }
        }
    }
}

TEST(RefusalSeamTest, TheCalculationRefusalsCarryTheirPinnedPhases) {
    namespace r = qcx::driver::refusal;
    EXPECT_EQ(r::kCalculationStaleResponseState.id, "driver.calculation.stale-response-state");
    EXPECT_EQ(r::kCalculationStaleResponseState.phase, OwningPhase::kContract);
    EXPECT_EQ(r::kCalculationGuessProjection.phase, OwningPhase::kPhase2);
    EXPECT_EQ(r::kCalculationSurfaceHessian.phase, OwningPhase::kPhase2);
    EXPECT_EQ(r::kCalculationDensityNotProjector.code, qcx::ErrorCode::kInvalidArgument);

    const qcx::Error error = qcx::Refuse(r::kCalculationMoveAtomCount, "any prose");
    EXPECT_EQ(error.id, "driver.calculation.move-atom-count");
    EXPECT_EQ(error.code, qcx::ErrorCode::kInvalidArgument);

    // Context keeps the id: a caller that prefixes a message must not drop it.
    const qcx::Error wrapped = qcx::WithContext(error, "geomopt: ");
    EXPECT_EQ(wrapped.id, error.id);
    EXPECT_EQ(wrapped.message, "geomopt: any prose");
}

// ---------------------------------------------------------------------------
// S13  CalculationSurface : HarmonicInterface
// ---------------------------------------------------------------------------

static_assert(std::is_base_of_v<qcx::molecule::HarmonicInterface, qcx::driver::CalculationSurface>);
static_assert(std::is_final_v<qcx::driver::CalculationSurface>);
static_assert(static_cast<int>(qcx::molecule::HarmonicRequest::kGradient) == 2);
static_assert(std::is_same_v<decltype(&qcx::driver::CalculationSurface::Create),
                             qcx::Result<qcx::driver::CalculationSurface> (*)(Calculation&)>);

// ---------------------------------------------------------------------------
// S3  GradientDensities: pair list + RI slot          scf/gradient_densities.hpp
// ---------------------------------------------------------------------------
//
// The planned row named `DensityPair` and `RiTwoParticleTerm`; the landed
// spelling is
// `GradientDensityPair` and `RiTwoParticleDensity` - the row changes with the
// item, which is the point of the pending guard it replaces.

static_assert(std::is_same_v<decltype(qcx::scf::GradientDensities::pairs),
                             std::vector<qcx::scf::GradientDensityPair>>);
static_assert(std::is_same_v<decltype(qcx::scf::GradientDensities::ri),
                             std::optional<qcx::scf::RiTwoParticleDensity>>);

// ---------------------------------------------------------------------------
// S5  BuildJkMany with DensitySymmetry                       integrals/jk_many.hpp
// ---------------------------------------------------------------------------
//
// The general-density lane added kAsymmetric to the planned two
// values; J(P) of an antisymmetric density is zero by symmetry, which the
// builder serves rather than refusing.

static_assert(static_cast<int>(qcx::integrals::DensitySymmetry::kSymmetric) == 0);
static_assert(static_cast<int>(qcx::integrals::DensitySymmetry::kAntisymmetric) == 1);
static_assert(static_cast<int>(qcx::integrals::DensitySymmetry::kAsymmetric) == 2);

// ---------------------------------------------------------------------------
// S6  TwoElectronKernel term list, ladder seed contract     integrals/two_electron_kernel.hpp
// ---------------------------------------------------------------------------

static_assert(static_cast<int>(qcx::integrals::KernelKind::kCoulomb) == 0);
static_assert(static_cast<int>(qcx::integrals::KernelKind::kGaussianR2) == 5);

// ---------------------------------------------------------------------------
// S7  OneBodyTerm hooks                                      scf/one_body_term.hpp
// ---------------------------------------------------------------------------
//
// The planned row read `Matrix(d)` and `Energy(d)`; the landed hooks take a
// context (the molecule, basis and density), so the row pins the landed
// spelling of the same contract.

static_assert(std::is_abstract_v<qcx::scf::OneBodyTerm>);
static_assert(std::is_same_v<decltype(&qcx::scf::OneBodyTerm::Energy),
                             qcx::Result<qcx::scf::OneBodyEnergy> (qcx::scf::OneBodyTerm::*)(
                                 const qcx::scf::OneBodyContext&)>);
static_assert(std::is_same_v<decltype(&qcx::scf::OneBodyTerm::AddFock),
                             qcx::Result<void> (qcx::scf::OneBodyTerm::*)(
                                 const qcx::scf::OneBodyContext&, std::span<double>)>);

// ---------------------------------------------------------------------------
// S8  batched point-charge builder                          integrals/point_charges.hpp
// ---------------------------------------------------------------------------
//
// The planned run-time rows (batched == per-charge loop, boysBatches counted)
// live in the integrals tests. Its "kErfc accepted" landed the other way
// round: kErfcAttenuated is named and refused by
// integrals.point-charge-kernel-erfc (the Ewald real-space kernel is Phase 8).

static_assert(static_cast<int>(qcx::integrals::PointChargeKernel::kCoulomb) == 0);
static_assert(static_cast<int>(qcx::integrals::PointChargeKernel::kErfcAttenuated) == 1);

// ---------------------------------------------------------------------------
// S10 DenseView, "engines take views"                              memory/dense_view.hpp
// ---------------------------------------------------------------------------
//
// The boundary view is a trivial value type: copying one copies a pointer, the
// extents and the strides, never the elements. The device entry points take
// views of this shape; the run-time checks live in the memory tests.

static_assert(std::is_trivially_copyable_v<qcx::memory::DenseView<const double, 2>>);

// ---------------------------------------------------------------------------
// PENDING seams: their Phase 2 items have not landed. Each guard fails the
// build when the item's header appears, naming the row to convert (the
// static_asserts each row becomes are written out in the planned rows, from
// the planned interfaces).
// ---------------------------------------------------------------------------

#if __has_include("qcx/scf/correlation_provider.hpp")
#error "S2 landed (CorrelationProvider): convert its pending row to static_asserts here"
#endif
#if __has_include("qcx/response/paired_operator.hpp")
#error "S4 landed (PairedResponseOperator): convert its pending row to static_asserts here"
#endif
#if __has_include("qcx/integrals/core_hamiltonian.hpp")
#error "S9 landed (CoreHamiltonianProvider): convert its pending row to static_asserts here"
#endif
#if __has_include("qcx/driver/hybrid_recipe.hpp")
#error "S12 landed (hybrid metadata): convert its pending row to static_asserts here"
#endif
#if __has_include("qcx/response/rotation_space.hpp")
#error "S15 landed (RotationSpace): convert its pending row to static_asserts here"
#endif

struct SeamStatus {
    std::string_view seam;
    bool built;
};

constexpr std::array kSeams{
    SeamStatus{"S1", true},
    SeamStatus{"S2", false},
    SeamStatus{"S3", true},
    SeamStatus{"S4", false},
    SeamStatus{"S5", true},
    SeamStatus{"S6", true},
    SeamStatus{"S7", true},
    SeamStatus{"S8", true},
    SeamStatus{"S9", false},
    SeamStatus{"S10", true},
    SeamStatus{"S11", true},
    SeamStatus{"S12", false},
    SeamStatus{"S13", true},
    SeamStatus{"S14", true},
    SeamStatus{"S15", false},
};

TEST(SeamInventoryTest, FifteenSeamsAreListedAndTheBuiltOnesAreTheExpectedTen) {
    ASSERT_EQ(kSeams.size(), 15U);
    const auto built =
        std::count_if(kSeams.begin(), kSeams.end(), [](const SeamStatus& s) { return s.built; });
    // S1, S3, S5, S6, S7, S8, S10, S11, S13 and S14 are built; every other
    // row is pending, and its guard above flips it.
    EXPECT_EQ(built, 10);
}

} // namespace
