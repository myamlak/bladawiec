#pragma once

#include "qcx/basisset/basis_set.hpp"
#include "qcx/driver/fock_planner.hpp"
#include "qcx/driver/response_plan.hpp"
#include "qcx/error.hpp"
#include "qcx/integrals/plan_counts.hpp"
#include "qcx/integrals/snk_exchange.hpp"
#include "qcx/io/result_json.hpp"
#include "qcx/io/run_input.hpp"
#include "qcx/properties/response_route.hpp"
#include "qcx/response/response_builder.hpp"

#include <cstddef>
#include <optional>

namespace qcx::molecule {
class Molecule;
}

namespace qcx::driver::internal {

/// Everything the excited states of a run are built with. It is resolved
/// before the SCF, so an impossible request fails before the work is done.
struct ResponseSetup {
    ResponsePlan plan; ///< The planned store and batch, with the families.
    response::ResponseBuilderOptions builder; ///< Settings without the pointers.
    std::optional<basisset::BasisSet> coulombAuxiliary; ///< Of RI-J.
    std::optional<basisset::BasisSet> exchangeAuxiliary; ///< Of RI-K.
    std::optional<integrals::SnkGrid> snkGrid; ///< Of sn-K.
    properties::ResponseRouteOptions route; ///< Batch and files; no builder.

    /// The route with the builder options pointing into this object.
    /// \returns The options; valid while the object lives.
    [[nodiscard]] properties::ResponseRouteOptions Route() const;
};

/// The families the response needs to be the derivative of the run's Fock
/// build. A device build counts as its host family's exact integrals.
struct ResponseFamilies {
    response::ResponseCoulomb coulomb = response::ResponseCoulomb::kDirect; ///< Coulomb.
    response::ResponseExchange exchange = response::ResponseExchange::kDirect; ///< Exchange.
};

/// Reads the families off the run's final builder choice.
/// \param kind The wired builder.
/// \param fockPlan The half plan, or null when one family builds both halves.
/// \param screen The exchange screen of the run.
/// \returns The two families.
[[nodiscard]] ResponseFamilies FamiliesOf(qcx::io::BuilderKind kind,
                                          const FockBuildPlan* fockPlan,
                                          qcx::integrals::ExchangeScreen screen);

/// Fills the plan request from the run: sizes, solver settings, budgets and
/// the user's choices.
/// \param input The run input with an excited-state block.
/// \param molecule The molecule.
/// \param basisFunctions The number of basis functions.
/// \param families The two families.
/// \param exactExchange Whether the functional has exact exchange.
/// \param counts The counts of the SCF's plan.
/// \returns The request.
[[nodiscard]] ResponsePlanRequest MakeResponsePlanRequest(const qcx::io::RunInput& input,
                                                          const qcx::molecule::Molecule& molecule,
                                                          std::size_t basisFunctions,
                                                          const ResponseFamilies& families,
                                                          bool exactExchange,
                                                          const qcx::integrals::PlanCounts& counts);

/// The record of a plan.
/// \param plan The plan.
/// \returns The block `plan.response`.
[[nodiscard]] qcx::io::RunPlanResponse RecordResponsePlan(const ResponsePlan& plan);

} // namespace qcx::driver::internal
