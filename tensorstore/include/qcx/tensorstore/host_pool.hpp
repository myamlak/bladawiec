#pragma once

#include "qcx/error.hpp"
#include "qcx/memory/workspace_budget.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>

namespace qcx::tensorstore {

/// The host bytes every store of a calculation draws from.
///
/// WHY A POOL IN FRONT OF THE BUDGET. WorkspaceBudget is monotone: Release()
/// never returns capacity, because the heap does not decommit. A store that
/// charged the budget per block would leak capacity on every eviction and run
/// out after a few batches. The pool reserves its capacity from the budget
/// ONCE, at Create, and then counts up and down inside it: Charge on an
/// allocation, Credit on a release. Current() and Peak() are the module's
/// memory record; the kTensorBlock instrument tag is the independent check of
/// the same bytes.
///
/// Thread-safe. Shared by pointer; not copyable or movable once in use, so
/// Create hands out a unique_ptr.
/// \ingroup qcx-tensorstore
class HostPool {
public:
    /// Reserves \p capacityBytes from \p budget.
    /// \param budget The calculation's budget; charged once, permanently.
    /// \param capacityBytes The pool size; non-zero.
    /// \returns The pool, or tensorstore.budget-refused.
    static qcx::Result<std::unique_ptr<HostPool>> Create(qcx::memory::WorkspaceBudget& budget,
                                                         std::size_t capacityBytes);

    /// A pool with no budget behind it (tests and tools).
    /// \param capacityBytes The pool size; non-zero.
    /// \returns The pool.
    static std::unique_ptr<HostPool> Unbudgeted(std::size_t capacityBytes);

    /// Charges \p bytes if they fit.
    /// \param bytes The bytes.
    /// \returns true when charged; false (nothing changed) when they do not fit.
    bool Charge(std::size_t bytes) noexcept;

    /// Returns \p bytes charged earlier.
    /// \param bytes The bytes.
    /// \pre bytes <= Current().
    void Credit(std::size_t bytes) noexcept;

    /// The capacity.
    /// \returns The bytes reserved from the budget.
    std::size_t Capacity() const noexcept;

    /// The bytes charged now.
    /// \returns The current charge.
    std::size_t Current() const noexcept;

    /// The largest charge so far.
    /// \returns The high-water mark.
    std::size_t Peak() const noexcept;

    /// Capacity() - Current().
    /// \returns The bytes still available.
    std::size_t Available() const noexcept;

    HostPool(const HostPool&) = delete;
    /// Not copyable: shared by pointer.
    HostPool& operator=(const HostPool&) = delete;

private:
    explicit HostPool(std::size_t capacityBytes) noexcept : _capacity(capacityBytes) {}

    std::size_t _capacity;
    std::atomic<std::size_t> _current{0};
    std::atomic<std::size_t> _peak{0};
};

} // namespace qcx::tensorstore
