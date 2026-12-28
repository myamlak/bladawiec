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

qcx::Result<CpuTensor2> TensorOf(const Eigen::MatrixXd& matrix) {
    const std::size_t rows = static_cast<std::size_t>(matrix.rows());
    const std::size_t columns = static_cast<std::size_t>(matrix.cols());
    auto tensor = CpuTensor2::Create({rows, columns});

    if (!tensor.has_value())
    {
        return std::unexpected(tensor.error());
    }

    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            (*tensor)(row, column) =
                matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column));
        }
    }

    tensor->MarkHostDirty();
    return std::move(*tensor);
}

bool BlocksMatch(const SpinBlocks& blocks,
                 // NOLINTNEXTLINE(bugprone-easily-swappable-parameters): fixed slot order.
                 std::size_t numBasis,
                 std::size_t occupied,
                 std::size_t virtuals) {
    const auto basis = static_cast<Eigen::Index>(numBasis);
    const auto occ = static_cast<Eigen::Index>(occupied);
    const auto vir = static_cast<Eigen::Index>(virtuals);
    return blocks.occupied.cols() == occ && blocks.occupied.rows() == basis &&
           blocks.virtuals.rows() == basis && blocks.virtuals.cols() == vir &&
           blocks.fockOcc.rows() == occ && blocks.fockOcc.cols() == occ &&
           blocks.fockVir.rows() == vir && blocks.fockVir.cols() == vir;
}

} // namespace

struct DirectPairedResponse::State {
    RotationSpace space;
    std::size_t numBasis = 0;
    double exchangeFraction = 1.0;
    SpinBlocks alpha; ///< Alpha (or the closed-shell spatial) blocks.
    std::optional<SpinBlocks> beta; ///< Beta blocks; present only for kUnrestricted.
    std::optional<integrals::DirectJkFockBuilder> builder;
    const integrals::RiJkFockBuilder* fittedBuilder = nullptr; ///< Optional shared RI-J builder.
    const qcx::grid::XcKernelMany* kernel = nullptr; ///< Optional XC kernel action.
    bool unrestricted = false;
};

qcx::Result<DirectPairedResponse> DirectPairedResponse::Create(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const ResponseReference& reference,
    const RotationSpace& space,
    const qcx::grid::XcKernelMany* kernel,
    const DirectPairedResponseOptions& options) {
    if (space.coupling == SpinCoupling::kSpinFlip)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kCombinationUnserved,
            "direct paired response: spin-flip rotations are not served by this operator"));
    }

    const bool unrestricted = space.coupling == SpinCoupling::kUnrestricted;

    if (!unrestricted && reference.beta.has_value())
    {
        return std::unexpected(qcx::Refuse(
            refusal::kCombinationUnserved,
            "direct paired response: the singlet and triplet couplings expect a closed-shell "
            "reference without beta blocks"));
    }

    if (unrestricted && !reference.beta.has_value())
    {
        return std::unexpected(qcx::Refuse(
            refusal::kCombinationUnserved,
            "direct paired response: the unrestricted coupling needs the reference's beta "
            "blocks"));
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
    const auto basis = static_cast<std::size_t>(numBasis);
    const std::size_t occupiedAlpha = space.occupiedAlpha;
    const std::size_t virtualAlpha = space.virtualAlpha;

    if (numBasis <= 0 || occupiedAlpha == 0 || virtualAlpha == 0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: the basis and both orbital "
                                          "blocks must be non-empty"});
    }

    if (!BlocksMatch(reference.alpha, basis, occupiedAlpha, virtualAlpha))
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "direct paired response: the alpha reference blocks do not match the rotation "
            "space's occupied and virtual counts"});
    }

    if (occupiedAlpha + virtualAlpha > basis)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: the alpha orbitals exceed "
                                          "the basis function count"});
    }

    if (unrestricted)
    {
        const SpinBlocks& beta = *reference.beta;

        if (beta.occupied.rows() != numBasis)
        {
            return std::unexpected(qcx::Error{
                qcx::ErrorCode::kInvalidArgument,
                "direct paired response: the beta reference blocks do not match the alpha "
                "basis count"});
        }

        if (space.occupiedBeta == 0 || space.virtualBeta == 0)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kEmptyBetaBlock,
                "direct paired response: the unrestricted coupling needs non-empty beta occupied "
                "and virtual blocks; an empty or fully occupied beta block is not served"));
        }

        if (!BlocksMatch(beta, basis, space.occupiedBeta, space.virtualBeta))
        {
            return std::unexpected(qcx::Error{
                qcx::ErrorCode::kInvalidArgument,
                "direct paired response: the beta reference blocks do not match the rotation "
                "space's beta occupied and virtual counts"});
        }

        if (space.occupiedBeta + space.virtualBeta > basis)
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "direct paired response: the beta orbitals exceed "
                                              "the basis function count"});
        }
    }

    if (kernel != nullptr && kernel->AOCount() != basis)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: the XC kernel's AO count does "
                                          "not match the basis"});
    }

    // The builders carry a zero core: the action contracts the two-electron
    // part alone, and the Fock blocks enter through the reference.
    auto zeroCore = CpuTensor2::Create({basis, basis});

    if (!zeroCore.has_value())
    {
        return std::unexpected(zeroCore.error());
    }

    for (std::size_t row = 0; row < basis; ++row)
    {
        for (std::size_t column = 0; column < basis; ++column)
        {
            (*zeroCore)(row, column) = 0.0;
        }
    }

    zeroCore->MarkHostDirty();

    auto state = std::make_unique<State>();
    state->space = space;
    state->numBasis = basis;
    state->exchangeFraction = exchangeFraction;
    state->alpha = reference.alpha;
    state->beta = reference.beta;
    state->fittedBuilder = options.fittedBuilder;
    state->kernel = kernel;
    state->unrestricted = unrestricted;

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

namespace {

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
Eigen::MatrixXd ExtractAmplitudes(const RotationSpace& space,
                                  const std::vector<double>& vector,
                                  std::size_t occupied,
                                  std::size_t virtuals,
                                  std::size_t fullOffset) {
    Eigen::MatrixXd amplitudes = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(occupied),
                                                       static_cast<Eigen::Index>(virtuals));

    if (space.activeIndices.empty())
    {
        for (std::size_t i = 0; i < occupied; ++i)
        {
            for (std::size_t a = 0; a < virtuals; ++a)
            {
                amplitudes(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(a)) =
                    vector[fullOffset + i * virtuals + a];
            }
        }

        return amplitudes;
    }

    const std::size_t end = fullOffset + occupied * virtuals;

    for (std::size_t entry = 0; entry < space.activeIndices.size(); ++entry)
    {
        const std::size_t position = space.activeIndices[entry];

        if (position < fullOffset || position >= end)
        {
            continue;
        }

        const std::size_t local = position - fullOffset;
        amplitudes(static_cast<Eigen::Index>(local / virtuals),
                   static_cast<Eigen::Index>(local % virtuals)) = vector[entry];
    }

    return amplitudes;
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
void WriteAction(const RotationSpace& space,
                 std::vector<double>& sigma,
                 const Eigen::MatrixXd& action,
                 std::size_t occupied,
                 std::size_t virtuals,
                 std::size_t fullOffset) {
    if (space.activeIndices.empty())
    {
        sigma.assign(static_cast<std::size_t>(action.size()), 0.0);

        for (std::size_t i = 0; i < occupied; ++i)
        {
            for (std::size_t a = 0; a < virtuals; ++a)
            {
                sigma[fullOffset + i * virtuals + a] =
                    action(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(a));
            }
        }

        return;
    }

    sigma.assign(space.activeIndices.size(), 0.0);
    const std::size_t end = fullOffset + occupied * virtuals;

    for (std::size_t entry = 0; entry < space.activeIndices.size(); ++entry)
    {
        const std::size_t position = space.activeIndices[entry];

        if (position < fullOffset || position >= end)
        {
            continue;
        }

        const std::size_t local = position - fullOffset;
        sigma[entry] = action(static_cast<Eigen::Index>(local / virtuals),
                              static_cast<Eigen::Index>(local % virtuals));
    }
}

} // namespace

qcx::Result<PairedApplyStats> DirectPairedResponse::ApplyMany(
    ResponseSymmetry symmetry,
    std::span<const std::vector<double>> trial,
    std::span<std::vector<double>> sigma) const {
    if (_state == nullptr)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: the operator was moved from"});
    }

    if (symmetry == ResponseSymmetry::kTamm)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kCombinationUnserved,
                        "direct paired response: the Tamm-Dancoff combination is not served"));
    }

    if (sigma.size() != trial.size())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: one output per trial is "
                                          "required"});
    }

    const RotationSpace& space = _state->space;
    const std::size_t dimension = space.Dimension();
    const std::size_t numBasis = _state->numBasis;
    const double exchangeFraction = _state->exchangeFraction;
    const bool wantExchange = exchangeFraction > 0.0;
    const bool plus = symmetry == ResponseSymmetry::kPlus;
    const bool unrestricted = _state->unrestricted;
    const bool singlet = space.coupling == SpinCoupling::kSinglet;
    const bool triplet = space.coupling == SpinCoupling::kTriplet;
    const std::size_t fullAlpha = space.occupiedAlpha * space.virtualAlpha;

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

    if (trial.empty())
    {
        return stats;
    }

    struct TrialData {
        Eigen::MatrixXd xAlpha;
        Eigen::MatrixXd xBeta;
        Eigen::MatrixXd densityAlpha;
        Eigen::MatrixXd densityBeta;
        Eigen::MatrixXd sumDensity;
    };

    std::vector<TrialData> data(trial.size());

    for (std::size_t index = 0; index < trial.size(); ++index)
    {
        TrialData& entry = data[index];
        entry.xAlpha =
            ExtractAmplitudes(space, trial[index], space.occupiedAlpha, space.virtualAlpha, 0);

        if (unrestricted)
        {
            entry.xBeta = ExtractAmplitudes(
                space, trial[index], space.occupiedBeta, space.virtualBeta, fullAlpha);
        }

        const Eigen::MatrixXd productAlpha =
            _state->alpha.occupied * entry.xAlpha * _state->alpha.virtuals.transpose();

        if (plus)
        {
            entry.densityAlpha = productAlpha + productAlpha.transpose();
        } else
        {
            entry.densityAlpha = productAlpha - productAlpha.transpose();
        }

        if (unrestricted)
        {
            const Eigen::MatrixXd productBeta =
                _state->beta->occupied * entry.xBeta * _state->beta->virtuals.transpose();

            if (plus)
            {
                entry.densityBeta = productBeta + productBeta.transpose();
                entry.sumDensity = entry.densityAlpha + entry.densityBeta;
            } else
            {
                entry.densityBeta = productBeta - productBeta.transpose();
            }
        }
    }

    std::vector<Eigen::MatrixXd> kernelAlpha;
    std::vector<Eigen::MatrixXd> kernelBeta;

    if (plus && _state->kernel != nullptr)
    {
        const grid::KernelSpinPattern pattern =
            unrestricted
                ? grid::KernelSpinPattern::kUnrestricted
                : (singlet ? grid::KernelSpinPattern::kSinglet : grid::KernelSpinPattern::kTriplet);
        std::vector<grid::KernelTrial> kernelTrials;
        kernelTrials.reserve(data.size());

        for (const TrialData& entry : data)
        {
            kernelTrials.push_back(grid::KernelTrial{&entry.densityAlpha,
                                                     unrestricted ? &entry.densityBeta : nullptr});
        }

        kernelAlpha.assign(data.size(),
                           Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(numBasis),
                                                 static_cast<Eigen::Index>(numBasis)));
        kernelBeta.assign(unrestricted ? data.size() : 0,
                          Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(numBasis),
                                                static_cast<Eigen::Index>(numBasis)));
        std::vector<Eigen::MatrixXd> noBeta;
        auto appliedKernel = _state->kernel->ApplyMany(
            pattern, kernelTrials, kernelAlpha, unrestricted ? kernelBeta : noBeta);

        if (!appliedKernel.has_value())
        {
            return std::unexpected(appliedKernel.error());
        }

        ++stats.kernelCalls;
        stats.gridPasses += appliedKernel->gridPasses;
    }

    std::size_t requestsPerTrial = 0;

    if (plus)
    {
        if (singlet)
        {
            requestsPerTrial = 1;
        } else if (triplet)
        {
            requestsPerTrial = wantExchange ? 1 : 0;
        } else if (unrestricted)
        { requestsPerTrial = wantExchange ? 3 : 1; }
    } else
    {
        if (unrestricted)
        {
            requestsPerTrial = wantExchange ? 2 : 0;
        } else
        {
            requestsPerTrial = wantExchange ? 1 : 0;
        }
    }

    const std::size_t trialsPerBuild =
        requestsPerTrial == 0 ? data.size()
                              : std::max(std::size_t{1}, kMaxRequestsPerBuild / requestsPerTrial);

    for (std::size_t start = 0; start < data.size(); start += trialsPerBuild)
    {
        const std::size_t count = std::min(trialsPerBuild, data.size() - start);
        std::vector<Eigen::MatrixXd> potentialsAlpha(
            count,
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(numBasis),
                                  static_cast<Eigen::Index>(numBasis)));
        std::vector<Eigen::MatrixXd> potentialsBeta(
            unrestricted ? count : 0,
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(numBasis),
                                  static_cast<Eigen::Index>(numBasis)));

        if (_state->fittedBuilder != nullptr)
        {
            // The fitted RI-J-link route: BuildCoulombMany returns 2 J_RI(Q)
            // and BuildExchangeMany the nested direct exchange K(Q), so the
            // direct route's potentials are assembled from those two calls.
            const auto fittedCoulomb = [&](const std::vector<Eigen::MatrixXd>& densities)
                -> qcx::Result<std::vector<Eigen::MatrixXd>> {
                std::vector<CpuTensor2> tensors;
                tensors.reserve(densities.size());

                for (const Eigen::MatrixXd& density : densities)
                {
                    auto tensor = TensorOf(density);

                    if (!tensor.has_value())
                    {
                        return std::unexpected(tensor.error());
                    }

                    tensors.push_back(std::move(*tensor));
                }

                auto built = _state->fittedBuilder->BuildCoulombMany(tensors);

                if (!built.has_value())
                {
                    return std::unexpected(built.error());
                }

                if (built->size() != tensors.size())
                {
                    return std::unexpected(qcx::Error{
                        qcx::ErrorCode::kInternalError,
                        "direct paired response: the fitted builder returned the wrong Coulomb "
                        "matrix count"});
                }

                ++stats.builderCalls;
                stats.densities += tensors.size();

                std::vector<Eigen::MatrixXd> matrices;
                matrices.reserve(tensors.size());

                for (const CpuTensor2& matrix : *built)
                {
                    matrices.push_back(MatrixOf(matrix, numBasis));
                }

                return matrices;
            };
            const auto fittedExchange = [&](const std::vector<Eigen::MatrixXd>& densities,
                                            integrals::DensitySymmetry densitySymmetry)
                -> qcx::Result<std::vector<Eigen::MatrixXd>> {
                std::vector<CpuTensor2> tensors;
                tensors.reserve(densities.size());

                for (const Eigen::MatrixXd& density : densities)
                {
                    auto tensor = TensorOf(density);

                    if (!tensor.has_value())
                    {
                        return std::unexpected(tensor.error());
                    }

                    tensors.push_back(std::move(*tensor));
                }

                std::vector<integrals::JkRequest> requests;
                requests.reserve(tensors.size());

                for (const CpuTensor2& tensor : tensors)
                {
                    requests.push_back(integrals::JkRequest{&tensor, densitySymmetry, false, true});
                }

                auto built = _state->fittedBuilder->BuildExchangeMany(requests);

                if (!built.has_value())
                {
                    return std::unexpected(built.error());
                }

                if (built->matrices.size() != requests.size())
                {
                    return std::unexpected(qcx::Error{
                        qcx::ErrorCode::kInternalError,
                        "direct paired response: the fitted builder returned the wrong exchange "
                        "matrix count"});
                }

                ++stats.builderCalls;
                stats.densities += requests.size();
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

                std::vector<Eigen::MatrixXd> matrices;
                matrices.reserve(requests.size());

                for (const integrals::JkMatrices& entry : built->matrices)
                {
                    if (!entry.exchange.has_value())
                    {
                        return std::unexpected(qcx::Error{
                            qcx::ErrorCode::kInternalError,
                            "direct paired response: the fitted builder returned no exchange "
                            "matrix"});
                    }

                    matrices.push_back(MatrixOf(*entry.exchange, numBasis));
                }

                return matrices;
            };
            const auto densitiesFrom = [&](const auto& select) {
                std::vector<Eigen::MatrixXd> densities;
                densities.reserve(count);

                for (std::size_t local = 0; local < count; ++local)
                {
                    densities.push_back(select(data[start + local]));
                }

                return densities;
            };

            if (plus && singlet)
            {
                const std::vector<Eigen::MatrixXd> densities =
                    densitiesFrom([](const TrialData& entry) { return entry.densityAlpha; });
                auto coulomb = fittedCoulomb(densities);

                if (!coulomb.has_value())
                {
                    return std::unexpected(coulomb.error());
                }

                std::vector<Eigen::MatrixXd> exchange;

                if (wantExchange)
                {
                    auto built = fittedExchange(densities, integrals::DensitySymmetry::kSymmetric);

                    if (!built.has_value())
                    {
                        return std::unexpected(built.error());
                    }

                    exchange = std::move(*built);
                }

                for (std::size_t local = 0; local < count; ++local)
                {
                    Eigen::MatrixXd potential = (*coulomb)[local];

                    if (wantExchange)
                    {
                        potential -= exchangeFraction * exchange[local];
                    }

                    if (_state->kernel != nullptr)
                    {
                        potential += 0.5 * kernelAlpha[start + local];
                    }

                    potentialsAlpha[local] = std::move(potential);
                }
            } else if (plus && triplet)
            {
                std::vector<Eigen::MatrixXd> exchange;

                if (wantExchange)
                {
                    const std::vector<Eigen::MatrixXd> densities =
                        densitiesFrom([](const TrialData& entry) { return entry.densityAlpha; });
                    auto built = fittedExchange(densities, integrals::DensitySymmetry::kSymmetric);

                    if (!built.has_value())
                    {
                        return std::unexpected(built.error());
                    }

                    exchange = std::move(*built);
                }

                for (std::size_t local = 0; local < count; ++local)
                {
                    if (wantExchange)
                    {
                        potentialsAlpha[local] = -exchangeFraction * exchange[local];
                    }

                    if (_state->kernel != nullptr)
                    {
                        potentialsAlpha[local] += 0.5 * kernelAlpha[start + local];
                    }
                }
            } else if (plus && unrestricted)
            {
                // The RI-J builder returns 2 J_RI(rho) and its unrestricted
                // Fock convention takes the spin-summed density halved; the
                // unrestricted (A + B) potential carries J(Q_alpha + Q_beta)
                // once, so the halved sum is the argument here.
                const std::vector<Eigen::MatrixXd> packed =
                    densitiesFrom([](const TrialData& entry) { return 0.5 * entry.sumDensity; });
                auto coulomb = fittedCoulomb(packed);

                if (!coulomb.has_value())
                {
                    return std::unexpected(coulomb.error());
                }

                std::vector<Eigen::MatrixXd> exchangeAlpha;
                std::vector<Eigen::MatrixXd> exchangeBeta;

                if (wantExchange)
                {
                    const std::vector<Eigen::MatrixXd> alphaDensities =
                        densitiesFrom([](const TrialData& entry) { return entry.densityAlpha; });
                    const std::vector<Eigen::MatrixXd> betaDensities =
                        densitiesFrom([](const TrialData& entry) { return entry.densityBeta; });
                    auto builtAlpha =
                        fittedExchange(alphaDensities, integrals::DensitySymmetry::kSymmetric);
                    auto builtBeta =
                        fittedExchange(betaDensities, integrals::DensitySymmetry::kSymmetric);

                    if (!builtAlpha.has_value())
                    {
                        return std::unexpected(builtAlpha.error());
                    }

                    if (!builtBeta.has_value())
                    {
                        return std::unexpected(builtBeta.error());
                    }

                    exchangeAlpha = std::move(*builtAlpha);
                    exchangeBeta = std::move(*builtBeta);
                }

                for (std::size_t local = 0; local < count; ++local)
                {
                    potentialsAlpha[local] = (*coulomb)[local];
                    potentialsBeta[local] = (*coulomb)[local];

                    if (wantExchange)
                    {
                        potentialsAlpha[local] -= exchangeFraction * exchangeAlpha[local];
                        potentialsBeta[local] -= exchangeFraction * exchangeBeta[local];
                    }

                    if (_state->kernel != nullptr)
                    {
                        potentialsAlpha[local] += kernelAlpha[start + local];
                        potentialsBeta[local] += kernelBeta[start + local];
                    }
                }
            } else if (!plus && !unrestricted)
            {
                if (wantExchange)
                {
                    const std::vector<Eigen::MatrixXd> densities =
                        densitiesFrom([](const TrialData& entry) { return entry.densityAlpha; });
                    auto built =
                        fittedExchange(densities, integrals::DensitySymmetry::kAntisymmetric);

                    if (!built.has_value())
                    {
                        return std::unexpected(built.error());
                    }

                    for (std::size_t local = 0; local < count; ++local)
                    {
                        potentialsAlpha[local] = -exchangeFraction * (*built)[local];
                    }
                }
            } else if (!plus && unrestricted)
            {
                if (wantExchange)
                {
                    const std::vector<Eigen::MatrixXd> alphaDensities =
                        densitiesFrom([](const TrialData& entry) { return entry.densityAlpha; });
                    const std::vector<Eigen::MatrixXd> betaDensities =
                        densitiesFrom([](const TrialData& entry) { return entry.densityBeta; });
                    auto builtAlpha =
                        fittedExchange(alphaDensities, integrals::DensitySymmetry::kAntisymmetric);
                    auto builtBeta =
                        fittedExchange(betaDensities, integrals::DensitySymmetry::kAntisymmetric);

                    if (!builtAlpha.has_value())
                    {
                        return std::unexpected(builtAlpha.error());
                    }

                    if (!builtBeta.has_value())
                    {
                        return std::unexpected(builtBeta.error());
                    }

                    for (std::size_t local = 0; local < count; ++local)
                    {
                        potentialsAlpha[local] = -exchangeFraction * (*builtAlpha)[local];
                        potentialsBeta[local] = -exchangeFraction * (*builtBeta)[local];
                    }
                }
            }
        } else if (requestsPerTrial > 0)
        {
            std::vector<CpuTensor2> tensors;
            std::vector<integrals::JkRequest> requests;

            if (plus && singlet)
            {
                tensors.reserve(count);

                for (std::size_t local = 0; local < count; ++local)
                {
                    auto tensor = TensorOf(data[start + local].densityAlpha);

                    if (!tensor.has_value())
                    {
                        return std::unexpected(tensor.error());
                    }

                    tensors.push_back(std::move(*tensor));
                }

                for (std::size_t local = 0; local < count; ++local)
                {
                    requests.push_back(integrals::JkRequest{&tensors[local],
                                                            integrals::DensitySymmetry::kSymmetric,
                                                            true,
                                                            wantExchange});
                }
            } else if (plus && triplet)
            {
                tensors.reserve(count);

                for (std::size_t local = 0; local < count; ++local)
                {
                    auto tensor = TensorOf(data[start + local].densityAlpha);

                    if (!tensor.has_value())
                    {
                        return std::unexpected(tensor.error());
                    }

                    tensors.push_back(std::move(*tensor));
                }

                for (std::size_t local = 0; local < count; ++local)
                {
                    requests.push_back(integrals::JkRequest{
                        &tensors[local], integrals::DensitySymmetry::kSymmetric, false, true});
                }
            } else if (plus && unrestricted)
            {
                tensors.reserve(wantExchange ? 3 * count : count);

                for (std::size_t local = 0; local < count; ++local)
                {
                    auto sum = TensorOf(data[start + local].sumDensity);

                    if (!sum.has_value())
                    {
                        return std::unexpected(sum.error());
                    }

                    tensors.push_back(std::move(*sum));
                }

                if (wantExchange)
                {
                    const std::size_t alphaBase = tensors.size();

                    for (std::size_t local = 0; local < count; ++local)
                    {
                        auto tensor = TensorOf(data[start + local].densityAlpha);

                        if (!tensor.has_value())
                        {
                            return std::unexpected(tensor.error());
                        }

                        tensors.push_back(std::move(*tensor));
                    }

                    for (std::size_t local = 0; local < count; ++local)
                    {
                        auto tensor = TensorOf(data[start + local].densityBeta);

                        if (!tensor.has_value())
                        {
                            return std::unexpected(tensor.error());
                        }

                        tensors.push_back(std::move(*tensor));
                    }

                    for (std::size_t local = 0; local < count; ++local)
                    {
                        requests.push_back(integrals::JkRequest{
                            &tensors[local], integrals::DensitySymmetry::kSymmetric, true, false});
                        requests.push_back(
                            integrals::JkRequest{&tensors[alphaBase + local],
                                                 integrals::DensitySymmetry::kSymmetric,
                                                 false,
                                                 true});
                        requests.push_back(
                            integrals::JkRequest{&tensors[alphaBase + count + local],
                                                 integrals::DensitySymmetry::kSymmetric,
                                                 false,
                                                 true});
                    }
                } else
                {
                    for (std::size_t local = 0; local < count; ++local)
                    {
                        requests.push_back(integrals::JkRequest{
                            &tensors[local], integrals::DensitySymmetry::kSymmetric, true, false});
                    }
                }
            } else if (!plus && !unrestricted)
            {
                tensors.reserve(count);

                for (std::size_t local = 0; local < count; ++local)
                {
                    auto tensor = TensorOf(data[start + local].densityAlpha);

                    if (!tensor.has_value())
                    {
                        return std::unexpected(tensor.error());
                    }

                    tensors.push_back(std::move(*tensor));
                }

                for (std::size_t local = 0; local < count; ++local)
                {
                    requests.push_back(integrals::JkRequest{
                        &tensors[local], integrals::DensitySymmetry::kAntisymmetric, false, true});
                }
            } else if (!plus && unrestricted)
            {
                tensors.reserve(2 * count);

                for (std::size_t local = 0; local < count; ++local)
                {
                    auto tensor = TensorOf(data[start + local].densityAlpha);

                    if (!tensor.has_value())
                    {
                        return std::unexpected(tensor.error());
                    }

                    tensors.push_back(std::move(*tensor));
                }

                for (std::size_t local = 0; local < count; ++local)
                {
                    auto tensor = TensorOf(data[start + local].densityBeta);

                    if (!tensor.has_value())
                    {
                        return std::unexpected(tensor.error());
                    }

                    tensors.push_back(std::move(*tensor));
                }

                for (std::size_t local = 0; local < count; ++local)
                {
                    requests.push_back(integrals::JkRequest{
                        &tensors[local], integrals::DensitySymmetry::kAntisymmetric, false, true});
                    requests.push_back(
                        integrals::JkRequest{&tensors[count + local],
                                             integrals::DensitySymmetry::kAntisymmetric,
                                             false,
                                             true});
                }
            }

            auto built = _state->builder->BuildJkMany(requests);

            if (!built.has_value())
            {
                return std::unexpected(built.error());
            }

            ++stats.builderCalls;
            stats.densities += requests.size();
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

            if (plus && singlet)
            {
                for (std::size_t local = 0; local < count; ++local)
                {
                    const integrals::JkMatrices& matrices = built->matrices[local];

                    if (!matrices.coulomb.has_value())
                    {
                        return std::unexpected(qcx::Error{
                            qcx::ErrorCode::kInternalError,
                            "direct paired response: the builder returned no Coulomb matrix"});
                    }

                    potentialsAlpha[local] = 2.0 * MatrixOf(*matrices.coulomb, numBasis);

                    if (wantExchange)
                    {
                        if (!matrices.exchange.has_value())
                        {
                            return std::unexpected(qcx::Error{
                                qcx::ErrorCode::kInternalError,
                                "direct paired response: the builder returned no exchange "
                                "matrix"});
                        }

                        potentialsAlpha[local] -=
                            exchangeFraction * MatrixOf(*matrices.exchange, numBasis);
                    }

                    if (_state->kernel != nullptr)
                    {
                        potentialsAlpha[local] += 0.5 * kernelAlpha[start + local];
                    }
                }
            } else if (plus && triplet)
            {
                for (std::size_t local = 0; local < count; ++local)
                {
                    const integrals::JkMatrices& matrices = built->matrices[local];

                    if (!matrices.exchange.has_value())
                    {
                        return std::unexpected(qcx::Error{
                            qcx::ErrorCode::kInternalError,
                            "direct paired response: the builder returned no exchange matrix"});
                    }

                    potentialsAlpha[local] =
                        -exchangeFraction * MatrixOf(*matrices.exchange, numBasis);

                    if (_state->kernel != nullptr)
                    {
                        potentialsAlpha[local] += 0.5 * kernelAlpha[start + local];
                    }
                }
            } else if (plus && unrestricted)
            {
                for (std::size_t local = 0; local < count; ++local)
                {
                    if (wantExchange)
                    {
                        const std::size_t base = 3 * local;
                        const auto& jMatrices = built->matrices[base];

                        if (!jMatrices.coulomb.has_value() ||
                            !built->matrices[base + 1].exchange.has_value() ||
                            !built->matrices[base + 2].exchange.has_value())
                        {
                            return std::unexpected(qcx::Error{
                                qcx::ErrorCode::kInternalError,
                                "direct paired response: the builder returned incomplete "
                                "unrestricted matrices"});
                        }

                        const Eigen::MatrixXd coulomb = MatrixOf(*jMatrices.coulomb, numBasis);
                        potentialsAlpha[local] =
                            coulomb - exchangeFraction *
                                          MatrixOf(*built->matrices[base + 1].exchange, numBasis);
                        potentialsBeta[local] =
                            coulomb - exchangeFraction *
                                          MatrixOf(*built->matrices[base + 2].exchange, numBasis);
                    } else
                    {
                        const integrals::JkMatrices& jMatrices = built->matrices[local];

                        if (!jMatrices.coulomb.has_value())
                        {
                            return std::unexpected(qcx::Error{
                                qcx::ErrorCode::kInternalError,
                                "direct paired response: the builder returned no Coulomb "
                                "matrix"});
                        }

                        const Eigen::MatrixXd coulomb = MatrixOf(*jMatrices.coulomb, numBasis);
                        potentialsAlpha[local] = coulomb;
                        potentialsBeta[local] = coulomb;
                    }

                    if (_state->kernel != nullptr)
                    {
                        potentialsAlpha[local] += kernelAlpha[start + local];
                        potentialsBeta[local] += kernelBeta[start + local];
                    }
                }
            } else if (!plus && !unrestricted)
            {
                for (std::size_t local = 0; local < count; ++local)
                {
                    if (!built->matrices[local].exchange.has_value())
                    {
                        return std::unexpected(qcx::Error{
                            qcx::ErrorCode::kInternalError,
                            "direct paired response: the builder returned no exchange matrix"});
                    }

                    potentialsAlpha[local] =
                        -exchangeFraction * MatrixOf(*built->matrices[local].exchange, numBasis);
                }
            } else if (!plus && unrestricted)
            {
                for (std::size_t local = 0; local < count; ++local)
                {
                    if (!built->matrices[2 * local].exchange.has_value() ||
                        !built->matrices[2 * local + 1].exchange.has_value())
                    {
                        return std::unexpected(
                            qcx::Error{qcx::ErrorCode::kInternalError,
                                       "direct paired response: the builder returned incomplete "
                                       "unrestricted exchange matrices"});
                    }

                    potentialsAlpha[local] =
                        -exchangeFraction *
                        MatrixOf(*built->matrices[2 * local].exchange, numBasis);
                    potentialsBeta[local] =
                        -exchangeFraction *
                        MatrixOf(*built->matrices[2 * local + 1].exchange, numBasis);
                }
            }

        } else
        {
            for (std::size_t local = 0; local < count; ++local)
            {
                if (plus && triplet && _state->kernel != nullptr)
                {
                    potentialsAlpha[local] = 0.5 * kernelAlpha[start + local];
                }

                if (plus && unrestricted && _state->kernel != nullptr)
                {
                    potentialsAlpha[local] = kernelAlpha[start + local];
                    potentialsBeta[local] = kernelBeta[start + local];
                }
            }
        }

        for (std::size_t local = 0; local < count; ++local)
        {
            const std::size_t index = start + local;

            if (!unrestricted)
            {
                const Eigen::MatrixXd action =
                    _state->alpha.occupied.transpose() * potentialsAlpha[local] *
                        _state->alpha.virtuals +
                    data[index].xAlpha * _state->alpha.fockVir.transpose() -
                    _state->alpha.fockOcc * data[index].xAlpha;

                WriteAction(
                    space, sigma[index], action, space.occupiedAlpha, space.virtualAlpha, 0);
            } else
            {
                const Eigen::MatrixXd actionAlpha =
                    _state->alpha.occupied.transpose() * potentialsAlpha[local] *
                        _state->alpha.virtuals +
                    data[index].xAlpha * _state->alpha.fockVir.transpose() -
                    _state->alpha.fockOcc * data[index].xAlpha;
                const Eigen::MatrixXd actionBeta =
                    _state->beta->occupied.transpose() * potentialsBeta[local] *
                        _state->beta->virtuals +
                    data[index].xBeta * _state->beta->fockVir.transpose() -
                    _state->beta->fockOcc * data[index].xBeta;

                if (space.activeIndices.empty())
                {
                    sigma[index].assign(dimension, 0.0);

                    for (std::size_t i = 0; i < space.occupiedAlpha; ++i)
                    {
                        for (std::size_t a = 0; a < space.virtualAlpha; ++a)
                        {
                            sigma[index][i * space.virtualAlpha + a] = actionAlpha(
                                static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(a));
                        }
                    }

                    for (std::size_t i = 0; i < space.occupiedBeta; ++i)
                    {
                        for (std::size_t a = 0; a < space.virtualBeta; ++a)
                        {
                            sigma[index][fullAlpha + i * space.virtualBeta + a] = actionBeta(
                                static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(a));
                        }
                    }
                } else
                {
                    sigma[index].assign(space.activeIndices.size(), 0.0);

                    for (std::size_t entry = 0; entry < space.activeIndices.size(); ++entry)
                    {
                        const std::size_t position = space.activeIndices[entry];

                        if (position < fullAlpha)
                        {
                            sigma[index][entry] = actionAlpha(
                                static_cast<Eigen::Index>(position / space.virtualAlpha),
                                static_cast<Eigen::Index>(position % space.virtualAlpha));
                        } else
                        {
                            const std::size_t betaPosition = position - fullAlpha;
                            sigma[index][entry] = actionBeta(
                                static_cast<Eigen::Index>(betaPosition / space.virtualBeta),
                                static_cast<Eigen::Index>(betaPosition % space.virtualBeta));
                        }
                    }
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

    if (symmetry == ResponseSymmetry::kTamm)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kCombinationUnserved,
                        "direct paired response: the Tamm-Dancoff combination is not served"));
    }

    const RotationSpace& space = _state->space;
    const std::size_t dimension = space.Dimension();
    std::vector<double> diagonal(dimension, 0.0);
    const bool unrestricted = _state->unrestricted;
    const std::size_t fullAlpha = space.occupiedAlpha * space.virtualAlpha;

    const auto fill = [&](std::size_t occupied,
                          std::size_t virtuals,
                          const SpinBlocks& blocks,
                          std::size_t fullOffset) {
        if (space.activeIndices.empty())
        {
            for (std::size_t i = 0; i < occupied; ++i)
            {
                for (std::size_t a = 0; a < virtuals; ++a)
                {
                    diagonal[fullOffset + i * virtuals + a] =
                        blocks.fockVir(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(a)) -
                        blocks.fockOcc(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i));
                }
            }

            return;
        }

        const std::size_t end = fullOffset + occupied * virtuals;

        for (std::size_t entry = 0; entry < space.activeIndices.size(); ++entry)
        {
            const std::size_t position = space.activeIndices[entry];

            if (position < fullOffset || position >= end)
            {
                continue;
            }

            const std::size_t local = position - fullOffset;
            const std::size_t i = local / virtuals;
            const std::size_t a = local % virtuals;
            diagonal[entry] =
                blocks.fockVir(static_cast<Eigen::Index>(a), static_cast<Eigen::Index>(a)) -
                blocks.fockOcc(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(i));
        }
    };

    fill(space.occupiedAlpha, space.virtualAlpha, _state->alpha, 0);

    if (unrestricted)
    {
        fill(space.occupiedBeta, space.virtualBeta, *_state->beta, fullAlpha);
    }

    return diagonal;
}

} // namespace qcx::response
