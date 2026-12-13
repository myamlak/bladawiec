#pragma once

/// \file
/// The tensorstore module's group and its named refusals.
///
/// \defgroup qcx-tensorstore Tensorstore module
/// Blocked dense tensors for correlation methods: where block (i, a, P) lives
/// (host, raw scratch files, or an HDF5 file), how many bytes it costs, and
/// how it is read, written, cached and evicted. It knows no chemistry. It may
/// include core, backend, memory and linalg, and nothing to their right.

#include "qcx/refusal.hpp"

#include <array>

namespace qcx::tensorstore::refusal {

/// \cond QcxRefusalExpansion
#define QcxRefusal(name, id, code, phase, summary)                                                 \
    inline constexpr qcx::RefusalInfo k##name{                                                     \
        id, qcx::ErrorCode::code, qcx::OwningPhase::phase, summary};                               \
    static_assert(qcx::IsWellFormedRefusal(k##name), "refusal row k" #name " is malformed");
#include "qcx/tensorstore/refusals.def"
#undef QcxRefusal

#define QcxRefusal(name, id, code, phase, summary) k##name,
inline constexpr std::array kAll{
#include "qcx/tensorstore/refusals.def"
};
#undef QcxRefusal
/// \endcond

} // namespace qcx::tensorstore::refusal
