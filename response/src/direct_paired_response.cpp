#include "qcx/response/direct_paired_response.hpp"

#include "qcx/grid/xc_kernel_many.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/ri_engine.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/response/refusals.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

namespace qcx::response {

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

/// The most requests one BuildJkMany call takes: the builder's request cap.
inline constexpr std::size_t kMaxRequestsPerBuild = 32;

// A CPU tensor's values as a dense matrix, row-major.
Eigen::MatrixXd MatrixOf(const CpuTensor2& tensor, std::size_t size) {
    Eigen::MatrixXd matrix =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(size), static_cast<Eigen::Index>(size));

    for (std::size_t row = 0; row < size; ++row)
    {
        for (std::size_t column = 0; column < size; ++column)
        {
            matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                tensor(row, column);
        }
    }

    return matrix;
}

} // namespace

struct DirectPairedResponse::State {
    RotationSpace space;
    std::size_t numBasis = 0;
    double exchangeFraction = 1.0;
    Eigen::MatrixXd occupied; ///< C_occ, n x o.
    Eigen::MatrixXd virtuals; ///< C_vir, n x v.
    Eigen::MatrixXd fockOcc; ///< F_oo, o x o.
    Eigen::MatrixXd fockVir; ///< F_vv, v x v.
    std::optional<integrals::DirectJkFockBuilder> builder;
    const integrals::RiJkFockBuilder* fittedBuilder = nullptr; ///< Optional shared RI-J builder.
    const qcx::grid::XcKernelMany* kernel = nullptr; ///< Optional XC kernel action.
};

qcx::Result<DirectPairedResponse> DirectPairedResponse::Create(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const ResponseReference& reference,
    const RotationSpace& space,
    const qcx::grid::XcKernelMany* kernel,
    const DirectPairedResponseOptions& options) {
    if (space.coupling != SpinCoupling::kSinglet)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kCombinationUnserved,
            "direct paired response: only the closed-shell singlet coupling is served"));
    }

    if (space.frozenCore != 0)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kFrozenCoreInCphf,
            "direct paired response: a frozen core is not a stationary constraint of the SCF "
            "energy, and the coupled-perturbed solve rotates every occupied orbital"));
    }

    if (space.irrep.has_value() && space.activeIndices.empty())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kIrrepBlocking,
                        "direct paired response: an irrep-restricted space needs its static "
                        "active-pair list"));
    }

    const std::size_t fullDimension = space.FullDimension();

    for (const std::size_t index : space.activeIndices)
    {
        if (index >= fullDimension)
        {
            return std::unexpected(qcx::Error{
                qcx::ErrorCode::kInvalidArgument,
                "direct paired response: an active-pair index lies outside the full rotation "
                "space"});
        }
    }

    if (reference.beta.has_value())
    {
        return std::unexpected(qcx::Refuse(
            refusal::kCombinationUnserved,
            "direct paired response: the singlet coupling expects a closed-shell reference "
            "without beta blocks"));
    }

    if (reference.exchange.longRange != 0.0)
    {
        return std::unexpected(qcx::Refuse(refusal::kRangeSeparatedExchangeUnserved,
                                           "direct paired response: the long-range exchange "
                                           "kernel is not built"));
    }

    const double exchangeFraction = reference.exchange.fullRange;

    if (!(exchangeFraction >= 0.0 && exchangeFraction <= 1.0))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "direct paired response: the exact-exchange fraction must be in [0, 1]"});
    }

    const Eigen::Index numBasis = reference.alpha.occupied.rows();
    const Eigen::Index occupiedCount = static_cast<Eigen::Index>(space.occupiedAlpha);
    const Eigen::Index virtualCount = static_cast<Eigen::Index>(space.virtualAlpha);

    if (numBasis <= 0 || occupiedCount <= 0 || virtualCount <= 0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: the basis and both orbital "
                                          "blocks must be non-empty"});
    }

    if (reference.alpha.occupied.cols() != occupiedCount ||
        reference.alpha.virtuals.rows() != numBasis ||
        reference.alpha.virtuals.cols() != virtualCount ||
        reference.alpha.fockOcc.rows() != occupiedCount ||
        reference.alpha.fockOcc.cols() != occupiedCount ||
        reference.alpha.fockVir.rows() != virtualCount ||
        reference.alpha.fockVir.cols() != virtualCount)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "direct paired response: the reference blocks do not match the rotation space's "
            "occupied and virtual counts"});
    }

    if (occupiedCount + virtualCount > numBasis)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: the orbitals exceed the "
                                          "basis function count"});
    }

    if (kernel != nullptr && kernel->AOCount() != static_cast<std::size_t>(numBasis))
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: the XC kernel's AO count does "
                                          "not match the basis"});
    }

    // The builders carry a zero core: the action contracts the two-electron
    // part alone, and the Fock blocks enter through the reference.
    auto zeroCore = CpuTensor2::Create(
        {static_cast<std::size_t>(numBasis), static_cast<std::size_t>(numBasis)});

    if (!zeroCore.has_value())
    {
        return std::unexpected(zeroCore.error());
    }

    for (std::size_t row = 0; row < static_cast<std::size_t>(numBasis); ++row)
    {
        for (std::size_t column = 0; column < static_cast<std::size_t>(numBasis); ++column)
        {
            (*zeroCore)(row, column) = 0.0;
        }
    }

    zeroCore->MarkHostDirty();

    auto state = std::make_unique<State>();
    state->space = space;
    state->numBasis = static_cast<std::size_t>(numBasis);
    state->exchangeFraction = exchangeFraction;
    state->occupied = reference.alpha.occupied;
    state->virtuals = reference.alpha.virtuals;
    state->fockOcc = reference.alpha.fockOcc;
    state->fockVir = reference.alpha.fockVir;
    state->fittedBuilder = options.fittedBuilder;
    state->kernel = kernel;

    if (options.fittedBuilder == nullptr)
    {
        integrals::FockBuildOptions buildOptions;
        buildOptions.accuracy = options.accuracy;
        buildOptions.useDensityScreening = options.useDensityScreening;
        buildOptions.usePerElementScreening = options.usePerElementScreening;
        // The action must not change its arithmetic between applications: the
        // certified fp32 lane's routing depends on the trial density, so it is
        // pinned off rather than left to the target's default.
        buildOptions.useCertifiedMixedPrecision = false;
        buildOptions.maxBatchBytes = options.maxBatchBytes;
        buildOptions.maxParallelChunks = options.maxParallelChunks;

        auto builder =
            integrals::DirectJkFockBuilder::Create(molecule, basisSet, *zeroCore, buildOptions);

        if (!builder.has_value())
        {
            return std::unexpected(builder.error());
        }

        state->builder.emplace(std::move(*builder));
    }

    return DirectPairedResponse(std::move(state));
}

DirectPairedResponse::DirectPairedResponse(std::unique_ptr<State> state) :
    _state(std::move(state)) {}

DirectPairedResponse::DirectPairedResponse(DirectPairedResponse&&) noexcept = default;

DirectPairedResponse& DirectPairedResponse::operator=(DirectPairedResponse&&) noexcept = default;

DirectPairedResponse::~DirectPairedResponse() = default;

const RotationSpace& DirectPairedResponse::Space() const noexcept {
    return _state->space;
}

double DirectPairedResponse::ExchangeFraction() const {
    return _state->exchangeFraction;
}

std::size_t DirectPairedResponse::NumBasisFunctions() const {
    return _state->numBasis;
}

qcx::Result<PairedApplyStats> DirectPairedResponse::ApplyMany(
    ResponseSymmetry symmetry,
    std::span<const std::vector<double>> trial,
    std::span<std::vector<double>> sigma) const {
    if (_state == nullptr)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: the operator was moved from"});
    }

    if (symmetry != ResponseSymmetry::kPlus)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kCombinationUnserved,
                        "direct paired response: only the (A + B) combination is served"));
    }

    if (sigma.size() != trial.size())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: one output per trial is "
                                          "required"});
    }

    const std::size_t dimension = _state->space.Dimension();
    const std::size_t numBasis = _state->numBasis;
    const auto numOccupied = static_cast<Eigen::Index>(_state->space.occupiedAlpha);
    const auto numVirtual = static_cast<Eigen::Index>(_state->space.virtualAlpha);
    const double exchangeFraction = _state->exchangeFraction;
    const bool wantExchange = exchangeFraction > 0.0;

    PairedApplyStats stats;

    for (std::size_t index = 0; index < trial.size(); ++index)
    {
        if (trial[index].size() != dimension)
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "direct paired response: trial " +
                                                  std::to_string(index) +
                                                  " does not hold the space dimension"});
        }
    }

    // One density per trial: Q = P + P^T with P = C_occ X C_vir^T.
    std::vector<Eigen::MatrixXd> symmetricDensities;
    symmetricDensities.reserve(trial.size());

    for (const std::vector<double>& vector : trial)
    {
        Eigen::MatrixXd amplitudes = Eigen::MatrixXd::Zero(numOccupied, numVirtual);

        if (_state->space.activeIndices.empty())
        {
            const Eigen::Map<
                const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                full(vector.data(), numOccupied, numVirtual);
            amplitudes = full;
        } else
        {
            for (std::size_t entry = 0; entry < _state->space.activeIndices.size(); ++entry)
            {
                const std::size_t index = _state->space.activeIndices[entry];
                amplitudes(static_cast<Eigen::Index>(index / _state->space.virtualAlpha),
                           static_cast<Eigen::Index>(index % _state->space.virtualAlpha)) =
                    vector[entry];
            }
        }

        const Eigen::MatrixXd product =
            _state->occupied * amplitudes * _state->virtuals.transpose();
        symmetricDensities.push_back(product + product.transpose());
    }

    // The XC response potential of every trial, when a kernel was given: one
    // grid walk serves the whole batch.
    std::vector<Eigen::MatrixXd> xcPotential;

    if (_state->kernel != nullptr)
    {
        std::vector<grid::KernelTrial> kernelTrials;
        kernelTrials.reserve(symmetricDensities.size());

        for (const Eigen::MatrixXd& density : symmetricDensities)
        {
            kernelTrials.push_back(grid::KernelTrial{&density, nullptr});
        }

        xcPotential.assign(symmetricDensities.size(),
                           Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(numBasis),
                                                 static_cast<Eigen::Index>(numBasis)));
        std::vector<Eigen::MatrixXd> noBeta;
        auto appliedKernel = _state->kernel->ApplyMany(
            grid::KernelSpinPattern::kSinglet, kernelTrials, xcPotential, noBeta);

        if (!appliedKernel.has_value())
        {
            return std::unexpected(appliedKernel.error());
        }

        ++stats.kernelCalls;
        stats.gridPasses += appliedKernel->gridPasses;
    }

    if (_state->fittedBuilder != nullptr)
    {
        std::vector<CpuTensor2> tensors;
        tensors.reserve(symmetricDensities.size());

        for (const Eigen::MatrixXd& density : symmetricDensities)
        {
            auto tensor = CpuTensor2::Create({numBasis, numBasis});

            if (!tensor.has_value())
            {
                return std::unexpected(tensor.error());
            }

            for (std::size_t row = 0; row < numBasis; ++row)
            {
                for (std::size_t column = 0; column < numBasis; ++column)
                {
                    (*tensor)(row, column) =
                        density(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column));
                }
            }

            tensor->MarkHostDirty();
            tensors.push_back(std::move(*tensor));
        }

        auto coulombMatrices = _state->fittedBuilder->BuildCoulombMany(tensors);

        if (!coulombMatrices.has_value())
        {
            return std::unexpected(coulombMatrices.error());
        }

        if (coulombMatrices->size() != tensors.size())
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "direct paired response: the fitted builder returned the wrong Coulomb "
                           "matrix count"});
        }

        ++stats.builderCalls;
        stats.densities += tensors.size();

        std::vector<Eigen::MatrixXd> exchangeMatrices;

        if (wantExchange)
        {
            exchangeMatrices.assign(tensors.size(),
                                    Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(numBasis),
                                                          static_cast<Eigen::Index>(numBasis)));

            for (std::size_t start = 0; start < tensors.size(); start += kMaxRequestsPerBuild)
            {
                const std::size_t count = std::min(kMaxRequestsPerBuild, tensors.size() - start);
                std::vector<integrals::JkRequest> requests;
                requests.reserve(count);

                for (std::size_t offset = 0; offset < count; ++offset)
                {
                    requests.push_back(integrals::JkRequest{&tensors[start + offset],
                                                            integrals::DensitySymmetry::kSymmetric,
                                                            false,
                                                            true});
                }

                auto built = _state->fittedBuilder->BuildExchangeMany(requests);

                if (!built.has_value())
                {
                    return std::unexpected(built.error());
                }

                ++stats.builderCalls;
                stats.quartetPasses += built->stats.quartetPasses;
                stats.jk.densities += built->stats.densities;
                stats.jk.parts += built->stats.parts;
                stats.jk.candidateQuartets += built->stats.candidateQuartets;
                stats.jk.partQuartets.insert(stats.jk.partQuartets.end(),
                                             built->stats.partQuartets.begin(),
                                             built->stats.partQuartets.end());
                stats.jk.unionQuartets += built->stats.unionQuartets;
                stats.jk.quartetPasses += built->stats.quartetPasses;
                stats.jk.quartetsEvaluated += built->stats.quartetsEvaluated;
                stats.jk.batches += built->stats.batches;
                stats.jk.blockVisits += built->stats.blockVisits;
                stats.jk.certifiedLaneDemoted =
                    stats.jk.certifiedLaneDemoted || built->stats.certifiedLaneDemoted;

                for (std::size_t offset = 0; offset < count; ++offset)
                {
                    const integrals::JkMatrices& matrices = built->matrices[offset];

                    if (!matrices.exchange.has_value())
                    {
                        return std::unexpected(
                            qcx::Error{qcx::ErrorCode::kInternalError,
                                       "direct paired response: the fitted builder returned no "
                                       "exchange matrix"});
                    }

                    exchangeMatrices[start + offset] = MatrixOf(*matrices.exchange, numBasis);
                }
            }
        }

        for (std::size_t index = 0; index < tensors.size(); ++index)
        {
            // BuildCoulombMany returns 2 J_RI(Q), the same factor-of-two
            // potential the direct path's 2 * J(Q) carries.
            Eigen::MatrixXd potential = MatrixOf((*coulombMatrices)[index], numBasis);

            if (wantExchange)
            {
                potential -= exchangeFraction * exchangeMatrices[index];
            }

            if (_state->kernel != nullptr)
            {
                potential += 0.5 * xcPotential[index];
            }

            Eigen::MatrixXd amplitudes = Eigen::MatrixXd::Zero(numOccupied, numVirtual);

            if (_state->space.activeIndices.empty())
            {
                const Eigen::Map<
                    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                    full(trial[index].data(), numOccupied, numVirtual);
                amplitudes = full;
            } else
            {
                for (std::size_t entry = 0; entry < _state->space.activeIndices.size(); ++entry)
                {
                    const std::size_t position = _state->space.activeIndices[entry];
                    amplitudes(static_cast<Eigen::Index>(position / _state->space.virtualAlpha),
                               static_cast<Eigen::Index>(position % _state->space.virtualAlpha)) =
                        trial[index][entry];
                }
            }

            const Eigen::MatrixXd action =
                _state->occupied.transpose() * potential * _state->virtuals +
                amplitudes * _state->fockVir.transpose() - _state->fockOcc * amplitudes;

            if (_state->space.activeIndices.empty())
            {
                sigma[index].assign(static_cast<std::size_t>(action.size()), 0.0);

                for (Eigen::Index row = 0; row < numOccupied; ++row)
                {
                    for (Eigen::Index column = 0; column < numVirtual; ++column)
                    {
                        sigma[index][static_cast<std::size_t>(row * numVirtual + column)] =
                            action(row, column);
                    }
                }
            } else
            {
                sigma[index].assign(_state->space.activeIndices.size(), 0.0);

                for (std::size_t entry = 0; entry < _state->space.activeIndices.size(); ++entry)
                {
                    const std::size_t position = _state->space.activeIndices[entry];
                    sigma[index][entry] =
                        action(static_cast<Eigen::Index>(position / _state->space.virtualAlpha),
                               static_cast<Eigen::Index>(position % _state->space.virtualAlpha));
                }
            }
        }

        return stats;
    }

    for (std::size_t start = 0; start < trial.size(); start += kMaxRequestsPerBuild)
    {
        const std::size_t count = std::min(kMaxRequestsPerBuild, trial.size() - start);
        std::vector<CpuTensor2> densities;
        densities.reserve(count);
        std::vector<integrals::JkRequest> requests;
        requests.reserve(count);

        for (std::size_t offset = 0; offset < count; ++offset)
        {
            const Eigen::MatrixXd& density = symmetricDensities[start + offset];
            auto tensor = CpuTensor2::Create({numBasis, numBasis});

            if (!tensor.has_value())
            {
                return std::unexpected(tensor.error());
            }

            for (std::size_t row = 0; row < numBasis; ++row)
            {
                for (std::size_t column = 0; column < numBasis; ++column)
                {
                    (*tensor)(row, column) =
                        density(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column));
                }
            }

            tensor->MarkHostDirty();
            densities.push_back(std::move(*tensor));
        }

        for (std::size_t offset = 0; offset < count; ++offset)
        {
            requests.push_back(integrals::JkRequest{
                &densities[offset], integrals::DensitySymmetry::kSymmetric, true, wantExchange});
        }

        auto built = _state->builder->BuildJkMany(requests);

        if (!built.has_value())
        {
            return std::unexpected(built.error());
        }

        ++stats.builderCalls;
        stats.densities += count;
        stats.quartetPasses += built->stats.quartetPasses;

        // Accumulate the two-electron build's counters over the chunks.
        stats.jk.densities += built->stats.densities;
        stats.jk.parts += built->stats.parts;
        stats.jk.candidateQuartets += built->stats.candidateQuartets;
        stats.jk.partQuartets.insert(stats.jk.partQuartets.end(),
                                     built->stats.partQuartets.begin(),
                                     built->stats.partQuartets.end());
        stats.jk.unionQuartets += built->stats.unionQuartets;
        stats.jk.quartetPasses += built->stats.quartetPasses;
        stats.jk.quartetsEvaluated += built->stats.quartetsEvaluated;
        stats.jk.batches += built->stats.batches;
        stats.jk.blockVisits += built->stats.blockVisits;
        stats.jk.certifiedLaneDemoted =
            stats.jk.certifiedLaneDemoted || built->stats.certifiedLaneDemoted;

        for (std::size_t offset = 0; offset < count; ++offset)
        {
            const std::size_t index = start + offset;
            const integrals::JkMatrices& matrices = built->matrices[offset];

            if (!matrices.coulomb.has_value())
            {
                return std::unexpected(
                    qcx::Error{qcx::ErrorCode::kInternalError,
                               "direct paired response: the builder returned no Coulomb matrix"});
            }

            const Eigen::MatrixXd coulomb = MatrixOf(*matrices.coulomb, numBasis);
            Eigen::MatrixXd potential = 2.0 * coulomb;

            if (wantExchange)
            {
                if (!matrices.exchange.has_value())
                {
                    return std::unexpected(qcx::Error{
                        qcx::ErrorCode::kInternalError,
                        "direct paired response: the builder returned no exchange matrix"});
                }

                potential -= exchangeFraction * MatrixOf(*matrices.exchange, numBasis);
            }

            if (_state->kernel != nullptr)
            {
                potential += 0.5 * xcPotential[index];
            }

            Eigen::MatrixXd amplitudes = Eigen::MatrixXd::Zero(numOccupied, numVirtual);

            if (_state->space.activeIndices.empty())
            {
                const Eigen::Map<
                    const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>
                    full(trial[index].data(), numOccupied, numVirtual);
                amplitudes = full;
            } else
            {
                for (std::size_t entry = 0; entry < _state->space.activeIndices.size(); ++entry)
                {
                    const std::size_t position = _state->space.activeIndices[entry];
                    amplitudes(static_cast<Eigen::Index>(position / _state->space.virtualAlpha),
                               static_cast<Eigen::Index>(position % _state->space.virtualAlpha)) =
                        trial[index][entry];
                }
            }

            const Eigen::MatrixXd action =
                _state->occupied.transpose() * potential * _state->virtuals +
                amplitudes * _state->fockVir.transpose() - _state->fockOcc * amplitudes;

            if (_state->space.activeIndices.empty())
            {
                sigma[index].assign(static_cast<std::size_t>(action.size()), 0.0);

                for (Eigen::Index row = 0; row < numOccupied; ++row)
                {
                    for (Eigen::Index column = 0; column < numVirtual; ++column)
                    {
                        sigma[index][static_cast<std::size_t>(row * numVirtual + column)] =
                            action(row, column);
                    }
                }
            } else
            {
                sigma[index].assign(_state->space.activeIndices.size(), 0.0);

                for (std::size_t entry = 0; entry < _state->space.activeIndices.size(); ++entry)
                {
                    const std::size_t position = _state->space.activeIndices[entry];
                    sigma[index][entry] =
                        action(static_cast<Eigen::Index>(position / _state->space.virtualAlpha),
                               static_cast<Eigen::Index>(position % _state->space.virtualAlpha));
                }
            }
        }
    }

    return stats;
}

qcx::Result<std::vector<double>> DirectPairedResponse::Diagonal(ResponseSymmetry symmetry) const {
    if (_state == nullptr)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: the operator was moved from"});
    }

    if (symmetry != ResponseSymmetry::kPlus)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kCombinationUnserved,
                        "direct paired response: only the (A + B) combination is served"));
    }

    const std::size_t dimension = _state->space.Dimension();
    std::vector<double> diagonal(dimension, 0.0);

    if (_state->space.activeIndices.empty())
    {
        for (std::size_t occupied = 0; occupied < _state->space.occupiedAlpha; ++occupied)
        {
            for (std::size_t virt = 0; virt < _state->space.virtualAlpha; ++virt)
            {
                diagonal[occupied * _state->space.virtualAlpha + virt] =
                    _state->fockVir(static_cast<Eigen::Index>(virt),
                                    static_cast<Eigen::Index>(virt)) -
                    _state->fockOcc(static_cast<Eigen::Index>(occupied),
                                    static_cast<Eigen::Index>(occupied));
            }
        }

        return diagonal;
    }

    for (std::size_t entry = 0; entry < _state->space.activeIndices.size(); ++entry)
    {
        const std::size_t position = _state->space.activeIndices[entry];
        const std::size_t occupied = position / _state->space.virtualAlpha;
        const std::size_t virt = position % _state->space.virtualAlpha;
        diagonal[entry] =
            _state->fockVir(static_cast<Eigen::Index>(virt), static_cast<Eigen::Index>(virt)) -
            _state->fockOcc(static_cast<Eigen::Index>(occupied),
                            static_cast<Eigen::Index>(occupied));
    }

    return diagonal;
}

} // namespace qcx::response
