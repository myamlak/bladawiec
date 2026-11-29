#pragma once

// The image's instruction-set identity: the tiers the binary carries and the
// one it selects on this host. A run's record states both (`build` block), so
// a document says whether the vector lane was used and what alternatives the
// image held - the property that makes the cross-tier claim checkable from the
// run's own record (Q-593 §4.1; the E1 definition of done).

#include <span>
#include <string_view>

namespace qcx::backend {

/// The ISA tiers this image carries, in selection order (baseline first). A
/// dispatch image carries both; a compile-time image carries its own tier.
/// \returns The carried tiers.
std::span<const std::string_view> CarriedIsaTiers() noexcept;

/// The tier this image selects on this host: "avx2" or "baseline". A dispatch
/// image asks the CPU through the same predicate the contraction and the Boys
/// tier read (AVX2 + OSXSAVE); a compile-time image is its own tier by
/// construction.
/// \returns The selected tier.
std::string_view SelectedIsaTier() noexcept;

} // namespace qcx::backend
