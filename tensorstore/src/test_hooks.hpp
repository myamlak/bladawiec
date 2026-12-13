// Test-only failure injection for the block-file write path (the disk-full
// simulation in tests/scratch_directory_test.cpp). Not public API. Like
// storage's hook, the flag lives in the library and is reached through
// functions: a header-inline variable would be one copy per image in the
// composed shared build, so a test would arm its own copy.

#pragma once

#include <cstdint>

namespace qcx::tensorstore::internal {

/// Disarmed value of the write-fault budget.
inline constexpr std::uint64_t kNoWriteFault = ~std::uint64_t{0};

/// Arms the fault: after \p bytes more bytes reach block files, the next write
/// fails part-way, as a full volume does (the bytes before the limit land in
/// the .tmp file, the rest do not). kNoWriteFault disarms.
/// \param bytes The bytes still writable.
void SetWriteFaultAfterBytes(std::uint64_t bytes) noexcept;

/// The remaining fault budget (kNoWriteFault when disarmed).
/// \returns The bytes still writable.
std::uint64_t WriteFaultBudget() noexcept;

} // namespace qcx::tensorstore::internal
