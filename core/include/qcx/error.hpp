#pragma once
#include <cstdint>
#include <expected>
#include <string>
#include <string_view>

namespace qcx {

/// \defgroup qcx-core Core module
/// Fundamental types, error handling, and logging shared by every module in
/// the qcx dependency DAG.
/// \{

/// Error categories returned by qcx operations.
enum class ErrorCode : std::uint8_t {
    kInvalidArgument, ///< An argument does not satisfy the operation's contract.
    kConvergenceFailure, ///< An iterative procedure failed to converge within its budget.
    kIOError, ///< File or device I/O failed.
    kUnimplemented, ///< The requested feature is not implemented (yet).
    kDeviceError, ///< A device (GPU or accelerator) operation failed.
    kOutOfMemory, ///< An allocation failed (host or device memory exhausted).
    kInternalError, ///< An unexpected internal failure (e.g. a third-party library threw).
};

/// An error: a category plus a human-readable message, and the stable id of
/// the named refusal it is, when it is one.
///
/// The id is what a test or a consumer matches; the message is prose and may
/// be reworded in any release. An error that is not a named refusal (an I/O
/// failure, a third-party exception) carries an empty id. The id views a
/// string literal from a module's `refusals.def`, so it never dangles.
struct Error {
    ErrorCode code; ///< Category of the error.
    std::string message; ///< Human-readable description (English, no trailing newline).
    std::string_view id{}; ///< Stable refusal id ("module.slug"), empty when not a refusal.
};

/// Result of a fallible operation - either a value of type \p T or an Error.
///
/// Implemented as std::expected, so the happy path carries no overhead and
/// the error path needs no exceptions.
template <typename T> using Result = std::expected<T, Error>;

/// Returns \p error with context around its message, keeping its code and id.
///
/// A caller that adds where an error happened ("properties.total_gradient: ")
/// or how to lift it (a reinstatement clause) must not drop the refusal id
/// the callee set; building a fresh Error from `code` and `message` would.
/// tools/check_refusal_ids.py fails such a re-wrap.
/// \param error The callee's error.
/// \param prefix Text placed before the message.
/// \param suffix Text placed after the message.
/// \returns The error with the message `prefix + message + suffix`.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters) -- prefix and suffix are positional.
inline Error WithContext(Error error, std::string_view prefix, std::string_view suffix = {}) {
    error.message.insert(0, prefix);
    error.message.append(suffix);
    return error;
}

/// Returns the human-readable name of an ErrorCode.
///
/// Used by logging and diagnostics. A code outside the known range (never
/// produced by qcx itself) yields "UnknownError".
/// \param code Error code to name.
/// \returns The code's name ("UnknownError" outside the known range).
std::string_view ToString(ErrorCode code);

/// \}
} // namespace qcx
