#pragma once

/// \file
/// The driver's distribution seam (internal): the process execution context
/// one run distributes its direct-builder Fock builds over, the window in
/// which the Fock seams read it, and the writer-rank rule for the run's
/// output files.
///
/// The run installs its context for its whole duration (ScopedRunDistribution);
/// the Fock seams read it only inside the main SCF loop's window
/// (ScopedFockDistribution), so a run's property sub-runs stay replicated on
/// every rank and only the SCF Fock builds distribute. A serial run (a null
/// context, or one whose Size() is 1) installs nullptr and reads no
/// distribution state at all, so its code path stays byte-identical.

#include "qcx/backend/execution_context.hpp"
#include "qcx/error.hpp"

#include <string>
#include <string_view>
#include <utility>

namespace qcx::driver::internal {

namespace detail {

/// The active run's multi-rank context on this thread, or nullptr for a
/// serial run (or outside a run).
inline thread_local const qcx::backend::ExecutionContext* gRunContext = nullptr;

/// True while a Fock-distribution window is open on this thread.
inline thread_local bool gFockDistribution = false;

} // namespace detail

/// The execution context the direct-builder seams distribute over on this
/// thread: the run's context while a Fock-distribution window is open on a
/// multi-rank run, nullptr otherwise (the serial builder path).
/// \returns The context, or nullptr.
inline const qcx::backend::ExecutionContext* ActiveFockContext() noexcept {
    return detail::gFockDistribution ? detail::gRunContext : nullptr;
}

/// True when the calling rank is the active run's writer rank: true in a
/// serial run and on rank 0 of a distributed run, false on every other rank
/// of a distributed run, which writes nothing.
/// \returns True on the writer rank.
inline bool ActiveRunIsWriter() noexcept {
    return detail::gRunContext == nullptr || detail::gRunContext->Rank() == 0;
}

/// Installs the run's execution context on this thread for the scope's
/// lifetime (restores the previous one at exit).
///
/// A null context, or one whose Size() is 1, installs nullptr: a serial run
/// and a one-rank launch read no distribution state and stay byte-identical.
class ScopedRunDistribution {
public:
    /// \param context The run's execution context, or nullptr for a serial run.
    explicit ScopedRunDistribution(const qcx::backend::ExecutionContext* context) noexcept :
        _previous(detail::gRunContext) {
        detail::gRunContext = (context != nullptr && context->Size() > 1) ? context : nullptr;
    }

    /// Restores the previous run's context.
    ~ScopedRunDistribution() {
        detail::gRunContext = _previous;
    }

    ScopedRunDistribution(const ScopedRunDistribution&) = delete;
    ScopedRunDistribution& operator=(const ScopedRunDistribution&) = delete;
    ScopedRunDistribution(ScopedRunDistribution&&) = delete;
    ScopedRunDistribution& operator=(ScopedRunDistribution&&) = delete;

private:
    const qcx::backend::ExecutionContext* _previous;
};

/// Opens the Fock-distribution window on this thread for the scope's
/// lifetime: the direct-builder seams resolve ActiveFockContext() to the
/// installed run context only inside it.
class ScopedFockDistribution {
public:
    /// Opens the window, remembering the previous one.
    ScopedFockDistribution() noexcept : _previous(detail::gFockDistribution) {
        detail::gFockDistribution = true;
    }

    /// Restores the previous window state.
    ~ScopedFockDistribution() {
        detail::gFockDistribution = _previous;
    }

    ScopedFockDistribution(const ScopedFockDistribution&) = delete;
    ScopedFockDistribution& operator=(const ScopedFockDistribution&) = delete;
    ScopedFockDistribution(ScopedFockDistribution&&) = delete;
    ScopedFockDistribution& operator=(ScopedFockDistribution&&) = delete;

private:
    bool _previous;
};

/// The path this rank opens for a run-written trace or dump file: the
/// requested path on the writer rank, and empty on every other rank of a
/// distributed run (those ranks write nothing).
/// \param path The input's path.
/// \returns The path to open, possibly empty.
inline std::string WriterPath(std::string_view path) {
    return ActiveRunIsWriter() ? std::string(path) : std::string();
}

/// Shares a writer-only step's outcome across a distributed run: every rank
/// passes its own outcome (success on the non-writer ranks); one integer
/// all-reduce reports whether the writer failed. When it did, the writer
/// returns its own error and the other ranks name the writer's failure.
/// A serial run returns \p local unchanged and makes no collective call.
/// \param local This rank's outcome (the writer's real one, success on the
/// non-writer ranks).
/// \returns Nothing when the step succeeded on the writer rank, or an Error.
inline qcx::Result<void> ShareWriterOutcome(qcx::Result<void> local) {
    const qcx::backend::ExecutionContext* context = detail::gRunContext;

    if (context == nullptr)
    {
        return local;
    }

    const auto failures = context->AllReduceSum(local.has_value() ? 0 : 1);

    if (!failures.has_value())
    {
        return std::unexpected(failures.error());
    }

    if (*failures != 0)
    {
        if (!local.has_value())
        {
            return local;
        }

        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError,
                       "distributed run: the writer rank's output step failed; the call aborted on "
                       "every rank"});
    }

    return local;
}

} // namespace qcx::driver::internal
