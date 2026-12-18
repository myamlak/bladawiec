#pragma once

/// \file
/// The CUDA lane of the AO evaluator: AO values and their first derivatives
/// at a batch of grid points, evaluated on the device into device memory.
///
/// The Gaussian convention is the host AoEvaluator's exactly: radial
/// normalization per primitive, solid harmonics in the Schlegel convention
/// for spherical shells, Cartesian monomials for Cartesian shells, general
/// contractions as consecutive function blocks, the same AO ordering and
/// ShellRanges. The device path never falls back to the host evaluator under
/// a device name: Create answers kDeviceError when no CUDA device is
/// available, and every evaluation runs on the device into caller-owned
/// device buffers.
///
/// Requires a CUDA device at Create (kDeviceError otherwise - the
/// self-skipping device-test convention). This header is CUDA-runtime-free:
/// streams pass as void* and the device state lives behind a pimpl. The
/// evaluator is movable, not copyable.
/// \ingroup qcx-grid

#include "qcx/basisset/basis_set.hpp"
#include "qcx/error.hpp"
#include "qcx/grid/ao_evaluator.hpp"
#include "qcx/molecule/molecule.hpp"

#include <cstddef>
#include <memory>
#include <span>

namespace qcx::grid {

/// Evaluates the contracted Gaussian AOs and their first derivatives at a
/// batch of grid points on the CUDA device.
///
/// The device evaluator carries the flattened shell and solid-harmonic
/// tables uploaded once at Create; per call it launches one kernel over the
/// batch and reads and writes device memory only. It holds no host copy of
/// the points or the outputs.
/// \ingroup qcx-grid
class AoEvaluatorCuda {
public:
    /// Creates the evaluator from the molecule and basis set.
    /// \param molecule The molecule whose atoms carry the shells.
    /// \param basis The basis set; must contain every element of the
    /// molecule.
    /// \returns The evaluator, or an Error: kInvalidArgument for a missing
    /// element entry, kUnimplemented for an unsupported angular momentum
    /// (above the engine's max l), kDeviceError when no CUDA device is
    /// available or a device upload fails.
    /// \ingroup qcx-grid
    static qcx::Result<AoEvaluatorCuda> Create(const qcx::molecule::Molecule& molecule,
                                               const qcx::basisset::BasisSet& basis);

    /// Move construction.
    /// \param other Source evaluator; left empty afterwards.
    AoEvaluatorCuda(AoEvaluatorCuda&& other) noexcept;
    /// Move assignment.
    /// \param other Source evaluator; left empty afterwards.
    /// \returns This evaluator.
    AoEvaluatorCuda& operator=(AoEvaluatorCuda&& other) noexcept;
    /// Copying is deleted: the evaluator owns its device tables.
    AoEvaluatorCuda(const AoEvaluatorCuda&) = delete;
    /// Copying is deleted: the evaluator owns its device tables.
    AoEvaluatorCuda& operator=(const AoEvaluatorCuda&) = delete;
    ~AoEvaluatorCuda();

    /// The total number of AO basis functions.
    /// \returns The AO basis-function count.
    [[nodiscard]] std::size_t AOCount() const noexcept;

    /// The AO slot ranges of every shell, in evaluator order.
    ///
    /// The same ranges the host AoEvaluator reports for the same molecule
    /// and basis: index i is the shell a selection names by i and the range
    /// spans every contraction row of that shell.
    /// \returns The ranges; a view into the evaluator's state, valid for its
    /// lifetime.
    [[nodiscard]] std::span<const ShellRange> ShellRanges() const noexcept;

    /// Evaluates every AO and its first derivatives at \p pointCount points
    /// held in device memory, writing the results to device memory.
    ///
    /// The points are three coordinates (x, y, z) in Bohr per point. The
    /// output layout is point-major and matches EvaluateGradients batching:
    /// the value of AO mu at point i is values[i * AOCount() + mu]; the
    /// gradient of AO mu at point i is the contiguous triple
    /// gradients[(i * AOCount() + mu) * 3 + {x, y, z}].
    /// \param devicePointsBohr Device memory holding pointCount points, three
    /// doubles each in Bohr.
    /// \param pointCount Number of points; zero is a no-op.
    /// \param deviceValues Device memory for pointCount * AOCount() doubles.
    /// \param deviceGradients Device memory for pointCount * AOCount() * 3
    /// doubles.
    /// \param stream Optional CUDA stream (nullptr = the default stream).
    /// \returns Nothing, or kInvalidArgument for a null buffer with a
    /// non-empty batch, kDeviceError for a launch failure. The kernel runs
    /// asynchronously on \p stream; a device-side fault surfaces on the
    /// stream's next synchronisation.
    /// \pre The evaluator was created successfully; the buffers hold at
    /// least the stated number of elements on the current device.
    /// \ingroup qcx-grid
    qcx::Result<void> EvaluateGradientsDevice(const double* devicePointsBohr,
                                              std::size_t pointCount,
                                              double* deviceValues,
                                              double* deviceGradients,
                                              void* stream = nullptr) const;

    /// Evaluates every AO and its first derivatives in single precision and
    /// returns a certified absolute error bound for every component.
    ///
    /// Same input layout and stream semantics as EvaluateGradientsDevice, over
    /// the same double-precision points. The values and gradients are float
    /// buffers of the same element counts; \p deviceValueBounds
    /// (pointCount * AOCount() doubles) and \p deviceGradientBounds
    /// (pointCount * AOCount() * 3 doubles) receive, per component, an
    /// a-priori upper bound on |float result - exact value at the
    /// double-precision point|. The bound follows binary32 round-to-nearest
    /// arithmetic (unit roundoff 2^-24), a conservative expf error allowance
    /// and the summed per-term magnitudes, with a factor-2 margin; it is
    /// never a measured or guessed constant.
    /// \param devicePointsBohr Device memory holding pointCount points, three
    /// doubles each in Bohr.
    /// \param pointCount Number of points; zero is a no-op.
    /// \param deviceValues Device memory for pointCount * AOCount() floats.
    /// \param deviceGradients Device memory for pointCount * AOCount() * 3
    /// floats.
    /// \param deviceValueBounds Device memory for pointCount * AOCount()
    /// doubles.
    /// \param deviceGradientBounds Device memory for pointCount * AOCount() *
    /// 3 doubles.
    /// \param stream Optional CUDA stream (nullptr = the default stream).
    /// \returns Nothing, or kInvalidArgument for a null buffer with a
    /// non-empty batch, kDeviceError for a launch failure.
    /// \pre The evaluator was created successfully; the buffers hold at
    /// least the stated number of elements on the current device.
    /// \ingroup qcx-grid
    qcx::Result<void> EvaluateGradientsDeviceF32(const double* devicePointsBohr,
                                                 std::size_t pointCount,
                                                 float* deviceValues,
                                                 float* deviceGradients,
                                                 double* deviceValueBounds,
                                                 double* deviceGradientBounds,
                                                 void* stream = nullptr) const;

private:
    struct State;

    explicit AoEvaluatorCuda(std::unique_ptr<State> state) noexcept;

    std::unique_ptr<State> _state;
};

} // namespace qcx::grid
