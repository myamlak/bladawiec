#pragma once

/// \file
/// How the excited-state entries build and store their response.

#include "qcx/response/excitation_solver.hpp"
#include "qcx/response/response_builder.hpp"

#include <cstddef>
#include <optional>

namespace qcx::properties {

/// \ingroup qcx-properties
/// The builder families, the batch size and the place of the trial vectors.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ResponseRouteOptions {
    /// The builder families and their inputs; empty is the exact direct
    /// builder. The families must be the ones of the SCF: the reference Fock is
    /// built again with them, and a reference of another approximation fails
    /// the stationarity gate. The accuracy, the screens and the batch cap are
    /// taken from the entry's own two-electron settings.
    std::optional<response::ResponseBuilderOptions> builder;
    /// Trial vectors per operator call; 0 leaves the solver's default.
    std::size_t blockVectors = 0;
    /// Files for the trial vectors; no directory keeps them in memory.
    response::ExcitationStorage storage;
};

/// \ingroup qcx-properties
/// What a solve's builders and trial vectors cost.
/// Public aggregate: the fields are the API (aggregate-struct exemption).
struct ResponseRouteRecord {
    /// The Coulomb family of the response and of the rebuilt reference Fock.
    response::ResponseCoulomb coulomb = response::ResponseCoulomb::kDirect;
    /// The exchange family of both.
    response::ResponseExchange exchange = response::ResponseExchange::kDirect;
    /// The builders' work, with the reference Fock's one call.
    response::ResponseBuilderWork builderWork;
    /// Memory and file traffic of the trial vectors.
    response::ExcitationStorageWork storage;
    /// Iterations taken over from a checkpoint.
    std::size_t resumedIterations = 0;
};

} // namespace qcx::properties
