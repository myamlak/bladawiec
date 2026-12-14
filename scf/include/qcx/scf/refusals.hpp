#pragma once

/// \file
/// The scf module's named refusals as constants (refusals.def), and the
/// module's table of them for the seams target.

#include "qcx/refusal.hpp"

#include <array>

namespace qcx::scf::refusal {

/// \cond QcxRefusalExpansion
#define QcxRefusal(name, id, code, phase, summary)                                                 \
    inline constexpr qcx::RefusalInfo k##name{                                                     \
        id, qcx::ErrorCode::code, qcx::OwningPhase::phase, summary};                               \
    static_assert(qcx::IsWellFormedRefusal(k##name), "refusal row k" #name " is malformed");
#include "qcx/scf/refusals.def"
#undef QcxRefusal

#define QcxRefusal(name, id, code, phase, summary) k##name,
inline constexpr std::array kAll{
#include "qcx/scf/refusals.def"
};
#undef QcxRefusal
/// \endcond

} // namespace qcx::scf::refusal
