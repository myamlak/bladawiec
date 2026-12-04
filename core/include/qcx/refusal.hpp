#pragma once

/// \file
/// Named refusals: a stable id, the error code, the phase that owns the debt
/// and a one-line summary, declared once per module in that module's
/// `refusals.def` and expanded into constants by that module's `refusals.hpp`.
///
/// A module's header expands its table:
///
///     namespace qcx::properties::refusal {
///     #define QcxRefusal(name, id, code, phase, summary)                    \
///         inline constexpr qcx::RefusalInfo k##name{                        \
///             id, qcx::ErrorCode::code, qcx::OwningPhase::phase, summary};  \
///         static_assert(qcx::IsWellFormedRefusal(k##name));
///     #include "qcx/properties/refusals.def"
///     #undef QcxRefusal
///     }
///
/// and a site refuses by name:
///
///     return std::unexpected(qcx::Refuse(refusal::kGradientOpenShell, "total gradient: ..."));
///
/// The static_assert in the expansion is what makes a row without a valid
/// owning phase a compile error in the module that declares it; the seams
/// target (tests/seams) checks the whole catalogue again at run time.
/// tools/gen_refusals.py reads every `refusals.def`, checks the rows and
/// writes docs/refusals.md.

#include "qcx/error.hpp"

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>

namespace qcx {

/// Who owns a named refusal: the phase whose work lifts it, or the reason no
/// phase will.
///
/// Every debt names a phase (owner ruling R5). A refusal that is the correct
/// behaviour rather than a missing feature - an invalid input, a failed gate,
/// a stale state - is a contract and is never lifted. A refusal of something
/// the owner ruled out of the programme is out of scope. The enumerator
/// values are the phase numbers so that a table can be ordered by them; they
/// are pinned by the seams target.
/// \ingroup qcx-core
enum class OwningPhase : std::uint8_t {
    kContract = 0, ///< Correct behaviour, never lifted (invalid input, failed gate, stale state).
    kPhase2 = 2, ///< Lifted by Phase 2 work (the programme's current phase).
    kPhase3 = 3, ///< Lifted in Phase 3 (correlation I, the minimal Python binding).
    kPhase4 = 4, ///< Lifted in Phase 4 (response theory).
    kPhase5 = 5, ///< Lifted in Phase 5 (multireference, F12, GPU QFMM).
    kPhase6 = 6, ///< Lifted in Phase 6 (geometry optimisation; runs before Phase 5, R6).
    kPhase7 = 7, ///< Lifted in Phase 7 (hardening and ecosystem).
    kPhase8 = 8, ///< Lifted in Phase 8 (environment and relativity).
    kOutOfScope = 9, ///< Ruled out of the programme; a separate owner decision would reopen it.
};

/// One named refusal, as its module's `refusals.def` declares it.
/// Public aggregate: the fields are the API.
/// \ingroup qcx-core
struct RefusalInfo {
    std::string_view id; ///< "module.slug", unique across the tree, stable across releases.
    ErrorCode code; ///< The code every site of this refusal returns.
    OwningPhase phase; ///< The phase that owns the debt, or kContract / kOutOfScope.
    std::string_view summary; ///< One line: what is refused and why.
};

/// Returns the spelling of an owning phase used by docs/refusals.md.
/// \param phase The phase.
/// \returns "contract", "Phase 2".."Phase 8" or "out of scope"; "unknown"
/// for a value outside the enumeration.
/// \ingroup qcx-core
constexpr std::string_view ToString(OwningPhase phase) noexcept {
    switch (phase)
    {
    case OwningPhase::kContract:
        return "contract";
    case OwningPhase::kPhase2:
        return "Phase 2";
    case OwningPhase::kPhase3:
        return "Phase 3";
    case OwningPhase::kPhase4:
        return "Phase 4";
    case OwningPhase::kPhase5:
        return "Phase 5";
    case OwningPhase::kPhase6:
        return "Phase 6";
    case OwningPhase::kPhase7:
        return "Phase 7";
    case OwningPhase::kPhase8:
        return "Phase 8";
    case OwningPhase::kOutOfScope:
        return "out of scope";
    }

    return "unknown";
}

/// Whether a refusal id is spelt `module.slug[.slug...]`: lower-case ASCII
/// letters and digits, segments joined by single dots, words inside a segment
/// joined by single hyphens, at least two segments.
/// \param id The id to check.
/// \returns True when the spelling is valid.
/// \ingroup qcx-core
constexpr bool IsWellFormedRefusalId(std::string_view id) noexcept {
    if (id.empty())
    {
        return false;
    }

    std::size_t segments = 1;
    char previous = '.';

    for (const char c : id)
    {
        const bool word = (c >= 'a' && c <= 'z') || (c >= '0' && c <= '9');

        if (c == '.' || c == '-')
        {
            if (previous == '.' || previous == '-')
            {
                return false;
            }

            segments += c == '.' ? 1U : 0U;
        } else if (!word)
        { return false; }

        previous = c;
    }

    return previous != '.' && previous != '-' && segments >= 2;
}

/// Whether a refusal row is complete: a valid id, an owning phase inside the
/// enumeration, a non-empty one-line summary, and the R5 pairing rules - a
/// kUnimplemented refusal is debt and must name a phase or be out of scope,
/// and a contract is never kUnimplemented.
/// \param refusal The row.
/// \returns True when the row is well formed.
/// \ingroup qcx-core
constexpr bool IsWellFormedRefusal(const RefusalInfo& refusal) noexcept {
    const auto phase = static_cast<std::uint8_t>(refusal.phase);
    const bool phaseKnown = phase == 0 || (phase >= 2 && phase <= 9);

    if (!IsWellFormedRefusalId(refusal.id) || !phaseKnown || refusal.summary.empty())
    {
        return false;
    }

    if (refusal.summary.find('\n') != std::string_view::npos)
    {
        return false;
    }

    const bool unimplemented = refusal.code == ErrorCode::kUnimplemented;
    return !(unimplemented && refusal.phase == OwningPhase::kContract);
}

/// Builds the Error a named refusal returns.
/// \param refusal The refusal, from a module's expanded table.
/// \param message The site's prose (it may echo values; it is not matched).
/// \returns The error carrying the refusal's code and id.
/// \ingroup qcx-core
inline Error Refuse(const RefusalInfo& refusal, std::string message) {
    return Error{refusal.code, std::move(message), refusal.id};
}

} // namespace qcx
