#pragma once

/// \file
/// The device-resident SCF host-device transfer accounting: the per-phase
/// epochs over qcx::memory::TransferCounter and the steady-state
/// per-iteration gate.

#include "qcx/memory/transfer_counter.hpp"

#include <cstddef>
#include <cstdint>

namespace qcx::scf {

/// The steady-state per-iteration host-device transfer bar (bytes).
///
/// Every device SCF iteration from the second onward must stay at or below
/// this total; bytes a third-party library copies internally (the foreign
/// bucket) are included in the gated total.
/// \ingroup qcx-scf
inline constexpr std::uint64_t kDeviceTransferPerIterationLimitBytes = 4096;

/// The transfer budget of one device-resident SCF run.
///
/// The driver brackets each phase with its Begin/End pair, and each bracket
/// is one qcx::memory::TransferCounter epoch. Setup (the one-time uploads
/// before iteration 1) and the first iteration's traffic - which carries
/// the static uploads in a device SCF - together form the setup figure.
/// Iterations from the second onward are the steady state: the largest
/// total among them is the gated per-iteration figure, and the gate passes
/// only when that figure does not exceed kDeviceTransferPerIterationLimitBytes.
/// Post-SCF and gradient traffic are recorded separately and are not gated
/// by the per-iteration bar.
/// \ingroup qcx-scf
class DeviceTransferBudget {
public:
    DeviceTransferBudget() = default;

    /// Opens the setup epoch (the one-time uploads before iteration 1).
    void BeginSetup() noexcept {
        _openPhase = Phase::kSetup;
        qcx::memory::TransferCounter::BeginEpoch();
    }

    /// Closes the setup epoch and adds its traffic to the setup figure.
    void EndSetup() noexcept {
        if (_openPhase != Phase::kSetup)
        {
            return;
        }

        _setupBytes += CloseOpenEpoch().Total();
    }

    /// Opens the epoch of the next SCF iteration (iterations count from 1).
    void BeginIteration() noexcept {
        ++_iterationCount;
        _openPhase = Phase::kIteration;
        qcx::memory::TransferCounter::BeginEpoch();
    }

    /// Closes the current iteration's epoch and files its traffic: the first
    /// iteration joins the setup figure, later iterations feed the
    /// steady-state maximum and the foreign share.
    void EndIteration() noexcept {
        if (_openPhase != Phase::kIteration)
        {
            return;
        }

        const qcx::memory::TransferEpochTotals totals = CloseOpenEpoch();

        if (_iterationCount <= 1)
        {
            _setupBytes += totals.Total();
            return;
        }

        if (totals.Total() > _iterationMaxBytes)
        {
            _iterationMaxBytes = totals.Total();
        }

        if (totals.foreignBytes > _foreignMaxBytes)
        {
            _foreignMaxBytes = totals.foreignBytes;
        }
    }

    /// Opens the post-SCF epoch (the one-time downloads after convergence).
    void BeginPostScf() noexcept {
        _openPhase = Phase::kPostScf;
        qcx::memory::TransferCounter::BeginEpoch();
    }

    /// Closes the post-SCF epoch and adds its traffic to the post-SCF figure.
    void EndPostScf() noexcept {
        if (_openPhase != Phase::kPostScf)
        {
            return;
        }

        _postScfBytes += CloseOpenEpoch().Total();
    }

    /// Opens the gradient epoch.
    void BeginGradient() noexcept {
        _openPhase = Phase::kGradient;
        qcx::memory::TransferCounter::BeginEpoch();
    }

    /// Closes the gradient epoch and adds its traffic to the gradient figure.
    void EndGradient() noexcept {
        if (_openPhase != Phase::kGradient)
        {
            return;
        }

        _gradientBytes += CloseOpenEpoch().Total();
    }

    /// The setup figure: the setup epoch plus iteration 1's traffic.
    /// \returns Bytes moved across the bus during setup.
    std::uint64_t SetupBytes() const noexcept {
        return _setupBytes;
    }

    /// The largest steady-state (iteration 2 onward) transfer total.
    /// \returns Bytes moved in the heaviest steady-state iteration.
    std::uint64_t PerIterationMaxBytes() const noexcept {
        return _iterationMaxBytes;
    }

    /// The foreign (third-party internal copy) share of the heaviest
    /// foreign-carrying steady-state iteration; already included in
    /// PerIterationMaxBytes().
    /// \returns Bytes of foreign traffic in the worst steady-state iteration.
    std::uint64_t ForeignBytes() const noexcept {
        return _foreignMaxBytes;
    }

    /// The post-SCF phase traffic (recorded, not gated per iteration).
    /// \returns Bytes moved across the bus after convergence.
    std::uint64_t PostScfBytes() const noexcept {
        return _postScfBytes;
    }

    /// The gradient phase traffic (recorded, not gated per iteration).
    /// \returns Bytes moved across the bus during the gradient phase.
    std::uint64_t GradientBytes() const noexcept {
        return _gradientBytes;
    }

    /// The number of iterations begun (BeginIteration calls).
    /// \returns The iteration count.
    std::size_t IterationCount() const noexcept {
        return _iterationCount;
    }

    /// The per-iteration gate: the steady-state maximum is within the bar.
    /// \returns true when PerIterationMaxBytes() <= kDeviceTransferPerIterationLimitBytes.
    bool PerIterationGatePasses() const noexcept {
        return _iterationMaxBytes <= kDeviceTransferPerIterationLimitBytes;
    }

private:
    enum class Phase : std::uint8_t {
        kClosed,
        kSetup,
        kIteration,
        kPostScf,
        kGradient,
    };

    qcx::memory::TransferEpochTotals CloseOpenEpoch() noexcept {
        _openPhase = Phase::kClosed;
        return qcx::memory::TransferCounter::EndEpoch();
    }

    Phase _openPhase = Phase::kClosed;
    std::uint64_t _setupBytes = 0;
    std::uint64_t _iterationMaxBytes = 0;
    std::uint64_t _foreignMaxBytes = 0;
    std::uint64_t _postScfBytes = 0;
    std::uint64_t _gradientBytes = 0;
    std::size_t _iterationCount = 0;
};

} // namespace qcx::scf
