#include "qcx/tensorstore/host_pool.hpp"

#include "qcx/tensorstore/refusals.hpp"

#include <string>

namespace qcx::tensorstore {

qcx::Result<std::unique_ptr<HostPool>> HostPool::Create(qcx::memory::WorkspaceBudget& budget,
                                                        std::size_t capacityBytes) {
    if (capacityBytes == 0 || !budget.Reserve(capacityBytes))
    {
        return std::unexpected(Refuse(refusal::kBudgetRefused,
                                      std::to_string(capacityBytes) + " bytes asked, " +
                                          std::to_string(budget.Remaining()) + " remaining"));
    }

    return std::unique_ptr<HostPool>(new HostPool(capacityBytes));
}

std::unique_ptr<HostPool> HostPool::Unbudgeted(std::size_t capacityBytes) {
    return std::unique_ptr<HostPool>(new HostPool(capacityBytes));
}

bool HostPool::Charge(std::size_t bytes) noexcept {
    std::size_t current = _current.load(std::memory_order_relaxed);

    for (;;)
    {
        if (bytes > _capacity - current)
        {
            return false;
        }

        if (_current.compare_exchange_weak(current, current + bytes, std::memory_order_relaxed))
        {
            break;
        }
    }

    const std::size_t now = current + bytes;
    std::size_t peak = _peak.load(std::memory_order_relaxed);

    while (now > peak && !_peak.compare_exchange_weak(peak, now, std::memory_order_relaxed))
    {
    }

    return true;
}

void HostPool::Credit(std::size_t bytes) noexcept {
    _current.fetch_sub(bytes, std::memory_order_relaxed);
}

std::size_t HostPool::Capacity() const noexcept {
    return _capacity;
}

std::size_t HostPool::Current() const noexcept {
    return _current.load(std::memory_order_relaxed);
}

std::size_t HostPool::Peak() const noexcept {
    return _peak.load(std::memory_order_relaxed);
}

std::size_t HostPool::Available() const noexcept {
    return _capacity - Current();
}

} // namespace qcx::tensorstore
