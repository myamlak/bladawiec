#include "qcx/response/direct_paired_response.hpp"

#include "qcx/grid/xc_kernel_many.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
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
    double exchangeFraction = 1.0; ///< The full-range exact-exchange fraction.
    double exchangeScale = 1.0; ///< Scalar multiplier for K: one when the kernel is weighted.
    std::optional<integrals::TwoElectronKernel> exchangeKernel;
    SpinBlocks alpha; ///< Alpha (or the closed-shell spatial) blocks.
    std::optional<SpinBlocks> beta; ///< Beta blocks; present only for kUnrestricted.
    std::optional<integrals::DirectJkFockBuilder> builder;
    const qcx::grid::XcKernelMany* kernel = nullptr; ///< Optional XC kernel action.
    bool unrestricted = false;

    [[nodiscard]] const integrals::TwoElectronKernel* ExchangeKernel() const noexcept {
        return exchangeKernel.has_value() ? &*exchangeKernel : nullptr;
    }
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

    const double exchangeFraction = reference.exchange.fullRange;
    const double longRangeFraction = reference.exchange.longRange;

    if (!(exchangeFraction >= 0.0 && longRangeFraction >= 0.0 &&
          exchangeFraction + longRangeFraction <= 1.0))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "direct paired response: the exact-exchange fractions must be non-negative "
                       "and sum to at most one"});
    }

    std::optional<integrals::TwoElectronKernel> exchangeKernel;

    if (longRangeFraction != 0.0)
    {
        std::vector<integrals::KernelTerm> terms;

        if (exchangeFraction != 0.0)
        {
            terms.push_back(
                integrals::KernelTerm{integrals::KernelKind::kCoulomb, exchangeFraction, 0.0});
        }

        terms.push_back(integrals::KernelTerm{
            integrals::KernelKind::kErf, longRangeFraction, reference.exchange.omega});
        auto created = integrals::TwoElectronKernel::Create(std::move(terms));

        if (!created.has_value())
        {
            return std::unexpected(qcx::WithContext(
                created.error(), "direct paired response: exact-exchange kernel: "));
        }

        exchangeKernel.emplace(std::move(*created));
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

    auto state = std::make_unique<State>();
    state->space = space;
    state->numBasis = basis;
    state->exchangeFraction = exchangeFraction;
    state->exchangeScale = exchangeKernel.has_value() ? 1.0 : exchangeFraction;
    state->exchangeKernel = std::move(exchangeKernel);
    state->alpha = reference.alpha;
    state->beta = reference.beta;
    state->builder.emplace(std::move(*builder));
    state->kernel = kernel;
    state->unrestricted = unrestricted;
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

    if (symmetry != ResponseSymmetry::kPlus && symmetry != ResponseSymmetry::kMinus &&
        symmetry != ResponseSymmetry::kTamm)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: unknown response symmetry"});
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
    const double exchangeFraction = _state->exchangeScale;
    const bool wantExchange = exchangeFraction > 0.0;
    const bool tamm = symmetry == ResponseSymmetry::kTamm;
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
        Eigen::MatrixXd requestAlpha;
        Eigen::MatrixXd requestBeta;
        Eigen::MatrixXd sumRequest;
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

        if (tamm)
        {
            // The symmetric density is the XC kernel's trial input; the
            // unsymmetrised transition density is what J and K act on.
            entry.densityAlpha = productAlpha + productAlpha.transpose();
            entry.requestAlpha = productAlpha;
        } else if (plus)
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

            if (tamm)
            {
                entry.densityBeta = productBeta + productBeta.transpose();
                entry.requestBeta = productBeta;
                entry.sumRequest = productAlpha + productBeta;
            } else if (plus)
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

    if ((plus || tamm) && _state->kernel != nullptr)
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

    if (tamm)
    {
        if (singlet)
        {
            requestsPerTrial = 1;
        } else if (triplet)
        {
            requestsPerTrial = wantExchange ? 1 : 0;
        } else if (unrestricted)
        { requestsPerTrial = wantExchange ? 3 : 1; }
    } else if (plus)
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

        if (requestsPerTrial > 0)
        {
            std::vector<CpuTensor2> tensors;
            std::vector<integrals::JkRequest> requests;

            if (tamm && singlet)
            {
                tensors.reserve(count);

                for (std::size_t local = 0; local < count; ++local)
                {
                    auto tensor = TensorOf(data[start + local].requestAlpha);

                    if (!tensor.has_value())
                    {
                        return std::unexpected(tensor.error());
                    }

                    tensors.push_back(std::move(*tensor));
                }

                for (std::size_t local = 0; local < count; ++local)
                {
                    requests.push_back(integrals::JkRequest{&tensors[local],
                                                            integrals::DensitySymmetry::kAsymmetric,
                                                            true,
                                                            wantExchange});
                }
            } else if (tamm && triplet)
            {
                tensors.reserve(count);

                for (std::size_t local = 0; local < count; ++local)
                {
                    auto tensor = TensorOf(data[start + local].requestAlpha);

                    if (!tensor.has_value())
                    {
                        return std::unexpected(tensor.error());
                    }

                    tensors.push_back(std::move(*tensor));
                }

                for (std::size_t local = 0; local < count; ++local)
                {
                    requests.push_back(integrals::JkRequest{
                        &tensors[local], integrals::DensitySymmetry::kAsymmetric, false, true});
                }
            } else if (tamm && unrestricted)
            {
                tensors.reserve(wantExchange ? 3 * count : count);

                for (std::size_t local = 0; local < count; ++local)
                {
                    auto sum = TensorOf(data[start + local].sumRequest);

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
                        auto tensor = TensorOf(data[start + local].requestAlpha);

                        if (!tensor.has_value())
                        {
                            return std::unexpected(tensor.error());
                        }

                        tensors.push_back(std::move(*tensor));
                    }

                    for (std::size_t local = 0; local < count; ++local)
                    {
                        auto tensor = TensorOf(data[start + local].requestBeta);

                        if (!tensor.has_value())
                        {
                            return std::unexpected(tensor.error());
                        }

                        tensors.push_back(std::move(*tensor));
                    }

                    for (std::size_t local = 0; local < count; ++local)
                    {
                        requests.push_back(integrals::JkRequest{
                            &tensors[local], integrals::DensitySymmetry::kAsymmetric, true, false});
                        requests.push_back(
                            integrals::JkRequest{&tensors[alphaBase + local],
                                                 integrals::DensitySymmetry::kAsymmetric,
                                                 false,
                                                 true});
                        requests.push_back(
                            integrals::JkRequest{&tensors[alphaBase + count + local],
                                                 integrals::DensitySymmetry::kAsymmetric,
                                                 false,
                                                 true});
                    }
                } else
                {
                    for (std::size_t local = 0; local < count; ++local)
                    {
                        requests.push_back(integrals::JkRequest{
                            &tensors[local], integrals::DensitySymmetry::kAsymmetric, true, false});
                    }
                }
            } else if (plus && singlet)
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

            auto built = _state->builder->BuildJkMany(requests, _state->ExchangeKernel());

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
            stats.jk.exchangeKernelFingerprint = built->stats.exchangeKernelFingerprint;
            stats.jk.coulombPairBoundCount += built->stats.coulombPairBoundCount;
            stats.jk.exchangePairBoundCount += built->stats.exchangePairBoundCount;
            stats.jk.significantPairCount += built->stats.significantPairCount;
            stats.jk.primitiveProductSum += built->stats.primitiveProductSum;
            stats.jk.certifiedLaneDemoted =
                stats.jk.certifiedLaneDemoted || built->stats.certifiedLaneDemoted;

            if (tamm && singlet)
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
                        potentialsAlpha[local] += 0.25 * kernelAlpha[start + local];
                    }
                }
            } else if (tamm && triplet)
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
                        potentialsAlpha[local] += 0.25 * kernelAlpha[start + local];
                    }
                }
            } else if (tamm && unrestricted)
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
                        potentialsAlpha[local] += 0.5 * kernelAlpha[start + local];
                        potentialsBeta[local] += 0.5 * kernelBeta[start + local];
                    }
                }
            } else if (plus && singlet)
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
                if (tamm && triplet && _state->kernel != nullptr)
                {
                    potentialsAlpha[local] = 0.25 * kernelAlpha[start + local];
                }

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

qcx::Result<PairedApplyStats> DirectPairedResponse::ApplyPairMany(
    std::span<const std::vector<double>> plusTrial,
    std::span<std::vector<double>> plusSigma,
    std::span<const std::vector<double>> minusTrial,
    std::span<std::vector<double>> minusSigma) const {
    if (_state == nullptr)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: the operator was moved from"});
    }

    if (plusSigma.size() != plusTrial.size() || minusSigma.size() != minusTrial.size())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: one output per trial is "
                                          "required"});
    }

    const RotationSpace& space = _state->space;
    const std::size_t dimension = space.Dimension();
    const std::size_t numBasis = _state->numBasis;
    const double exchangeFraction = _state->exchangeScale;
    const bool wantExchange = exchangeFraction > 0.0;
    const bool unrestricted = _state->unrestricted;
    const bool singlet = space.coupling == SpinCoupling::kSinglet;
    const bool triplet = space.coupling == SpinCoupling::kTriplet;
    const std::size_t fullAlpha = space.occupiedAlpha * space.virtualAlpha;

    for (const std::vector<double>& trial : plusTrial)
    {
        if (trial.size() != dimension)
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "direct paired response: a plus trial does not hold "
                                              "the space dimension"});
        }
    }

    for (const std::vector<double>& trial : minusTrial)
    {
        if (trial.size() != dimension)
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "direct paired response: a minus trial does not "
                                              "hold the space dimension"});
        }
    }

    PairedApplyStats stats;

    if (plusTrial.empty() && minusTrial.empty())
    {
        return stats;
    }

    struct TrialDensity {
        Eigen::MatrixXd xAlpha;
        Eigen::MatrixXd xBeta;
        Eigen::MatrixXd densityAlpha;
        Eigen::MatrixXd densityBeta;
        Eigen::MatrixXd sumDensity;
        Eigen::MatrixXd requestAlpha;
        Eigen::MatrixXd requestBeta;
        Eigen::MatrixXd sumRequest;
        Eigen::MatrixXd potentialAlpha;
        Eigen::MatrixXd potentialBeta;
        Eigen::MatrixXd minusPotentialAlpha;
        Eigen::MatrixXd minusPotentialBeta;
    };

    const auto zeroMatrix = [numBasis]() {
        return Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(numBasis),
                                     static_cast<Eigen::Index>(numBasis));
    };

    const auto assembleSigma = [&](const Eigen::MatrixXd& xAlpha,
                                   const Eigen::MatrixXd& xBeta,
                                   const Eigen::MatrixXd& potentialAlpha,
                                   const Eigen::MatrixXd& potentialBeta,
                                   std::vector<double>& sigma) {
        if (!unrestricted)
        {
            const Eigen::MatrixXd action =
                _state->alpha.occupied.transpose() * potentialAlpha * _state->alpha.virtuals +
                xAlpha * _state->alpha.fockVir.transpose() - _state->alpha.fockOcc * xAlpha;
            WriteAction(space, sigma, action, space.occupiedAlpha, space.virtualAlpha, 0);
            return;
        }

        const Eigen::MatrixXd actionAlpha =
            _state->alpha.occupied.transpose() * potentialAlpha * _state->alpha.virtuals +
            xAlpha * _state->alpha.fockVir.transpose() - _state->alpha.fockOcc * xAlpha;
        const Eigen::MatrixXd actionBeta =
            _state->beta->occupied.transpose() * potentialBeta * _state->beta->virtuals +
            xBeta * _state->beta->fockVir.transpose() - _state->beta->fockOcc * xBeta;

        if (space.activeIndices.empty())
        {
            sigma.assign(dimension, 0.0);

            for (std::size_t i = 0; i < space.occupiedAlpha; ++i)
            {
                for (std::size_t a = 0; a < space.virtualAlpha; ++a)
                {
                    sigma[i * space.virtualAlpha + a] =
                        actionAlpha(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(a));
                }
            }

            for (std::size_t i = 0; i < space.occupiedBeta; ++i)
            {
                for (std::size_t a = 0; a < space.virtualBeta; ++a)
                {
                    sigma[fullAlpha + i * space.virtualBeta + a] =
                        actionBeta(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(a));
                }
            }

            return;
        }

        sigma.assign(space.activeIndices.size(), 0.0);

        for (std::size_t entry = 0; entry < space.activeIndices.size(); ++entry)
        {
            const std::size_t position = space.activeIndices[entry];

            if (position < fullAlpha)
            {
                sigma[entry] =
                    actionAlpha(static_cast<Eigen::Index>(position / space.virtualAlpha),
                                static_cast<Eigen::Index>(position % space.virtualAlpha));
            } else
            {
                const std::size_t betaPosition = position - fullAlpha;
                sigma[entry] =
                    actionBeta(static_cast<Eigen::Index>(betaPosition / space.virtualBeta),
                               static_cast<Eigen::Index>(betaPosition % space.virtualBeta));
            }
        }
    };

    const auto accumulateBuilt = [&stats](const auto& built, std::size_t requestCount) {
        ++stats.builderCalls;
        stats.densities += requestCount;
        stats.quartetPasses += built.stats.quartetPasses;
        stats.jk.densities += built.stats.densities;
        stats.jk.parts += built.stats.parts;
        stats.jk.candidateQuartets += built.stats.candidateQuartets;
        stats.jk.partQuartets.insert(stats.jk.partQuartets.end(),
                                     built.stats.partQuartets.begin(),
                                     built.stats.partQuartets.end());
        stats.jk.unionQuartets += built.stats.unionQuartets;
        stats.jk.quartetPasses += built.stats.quartetPasses;
        stats.jk.quartetsEvaluated += built.stats.quartetsEvaluated;
        stats.jk.batches += built.stats.batches;
        stats.jk.blockVisits += built.stats.blockVisits;
        stats.jk.exchangeKernelFingerprint = built.stats.exchangeKernelFingerprint;
        stats.jk.coulombPairBoundCount += built.stats.coulombPairBoundCount;
        stats.jk.exchangePairBoundCount += built.stats.exchangePairBoundCount;
        stats.jk.significantPairCount += built.stats.significantPairCount;
        stats.jk.primitiveProductSum += built.stats.primitiveProductSum;
        stats.jk.certifiedLaneDemoted =
            stats.jk.certifiedLaneDemoted || built.stats.certifiedLaneDemoted;
    };

    const auto requireCoulomb =
        [&](const integrals::JkMatrices& matrices) -> qcx::Result<Eigen::MatrixXd> {
        if (!matrices.coulomb.has_value())
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "direct paired response: the builder returned no Coulomb matrix"});
        }

        return MatrixOf(*matrices.coulomb, numBasis);
    };

    const auto requireExchange =
        [&](const integrals::JkMatrices& matrices) -> qcx::Result<Eigen::MatrixXd> {
        if (!matrices.exchange.has_value())
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInternalError,
                           "direct paired response: the builder returned no exchange matrix"});
        }

        return MatrixOf(*matrices.exchange, numBasis);
    };

    bool shared = !plusTrial.empty() && plusTrial.size() == minusTrial.size();

    if (shared)
    {
        for (std::size_t index = 0; index < plusTrial.size(); ++index)
        {
            if (plusTrial[index] != minusTrial[index])
            {
                shared = false;
                break;
            }
        }
    }

    if (shared)
    {
        // One asymmetric request per shared trial gives J(P) and K(P); the
        // symmetric and antisymmetric combinations are K(P) +/- K(P)^T.
        const std::size_t count = plusTrial.size();
        std::vector<TrialDensity> data(count);

        for (std::size_t index = 0; index < count; ++index)
        {
            TrialDensity& entry = data[index];
            entry.xAlpha = ExtractAmplitudes(
                space, plusTrial[index], space.occupiedAlpha, space.virtualAlpha, 0);

            if (unrestricted)
            {
                entry.xBeta = ExtractAmplitudes(
                    space, plusTrial[index], space.occupiedBeta, space.virtualBeta, fullAlpha);
            }

            const Eigen::MatrixXd productAlpha =
                _state->alpha.occupied * entry.xAlpha * _state->alpha.virtuals.transpose();
            entry.densityAlpha = productAlpha + productAlpha.transpose();
            entry.requestAlpha = productAlpha;
            entry.potentialAlpha = zeroMatrix();
            entry.potentialBeta = zeroMatrix();
            entry.minusPotentialAlpha = zeroMatrix();
            entry.minusPotentialBeta = zeroMatrix();

            if (unrestricted)
            {
                const Eigen::MatrixXd productBeta =
                    _state->beta->occupied * entry.xBeta * _state->beta->virtuals.transpose();
                entry.densityBeta = productBeta + productBeta.transpose();
                entry.requestBeta = productBeta;
                entry.sumRequest = productAlpha + productBeta;
            }
        }

        std::vector<Eigen::MatrixXd> kernelAlpha;
        std::vector<Eigen::MatrixXd> kernelBeta;

        if (_state->kernel != nullptr)
        {
            const grid::KernelSpinPattern pattern =
                unrestricted ? grid::KernelSpinPattern::kUnrestricted
                             : (singlet ? grid::KernelSpinPattern::kSinglet
                                        : grid::KernelSpinPattern::kTriplet);
            std::vector<grid::KernelTrial> kernelTrials;
            kernelTrials.reserve(count);

            for (const TrialDensity& entry : data)
            {
                kernelTrials.push_back(grid::KernelTrial{
                    &entry.densityAlpha, unrestricted ? &entry.densityBeta : nullptr});
            }

            kernelAlpha.assign(count, zeroMatrix());
            kernelBeta.assign(unrestricted ? count : 0, zeroMatrix());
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

        if (singlet)
        {
            requestsPerTrial = 1;
        } else if (triplet)
        {
            requestsPerTrial = wantExchange ? 1 : 0;
        } else if (unrestricted)
        { requestsPerTrial = wantExchange ? 3 : 1; }

        const std::size_t trialsPerBuild =
            requestsPerTrial == 0
                ? count
                : std::max(std::size_t{1}, kMaxRequestsPerBuild / requestsPerTrial);

        for (std::size_t start = 0; start < count; start += trialsPerBuild)
        {
            const std::size_t chunk = std::min(trialsPerBuild, count - start);

            if (requestsPerTrial > 0)
            {
                std::vector<CpuTensor2> tensors;
                tensors.reserve(requestsPerTrial * chunk);
                std::vector<integrals::JkRequest> requests;
                requests.reserve(requestsPerTrial * chunk);

                for (std::size_t local = 0; local < chunk; ++local)
                {
                    TrialDensity& entry = data[start + local];

                    if (singlet || triplet)
                    {
                        auto tensor = TensorOf(entry.requestAlpha);

                        if (!tensor.has_value())
                        {
                            return std::unexpected(tensor.error());
                        }

                        tensors.push_back(std::move(*tensor));
                        requests.push_back(
                            integrals::JkRequest{&tensors.back(),
                                                 integrals::DensitySymmetry::kAsymmetric,
                                                 singlet,
                                                 wantExchange});
                    } else
                    {
                        auto sum = TensorOf(entry.sumRequest);

                        if (!sum.has_value())
                        {
                            return std::unexpected(sum.error());
                        }

                        tensors.push_back(std::move(*sum));
                        requests.push_back(integrals::JkRequest{
                            &tensors.back(), integrals::DensitySymmetry::kAsymmetric, true, false});

                        if (wantExchange)
                        {
                            auto alpha = TensorOf(entry.requestAlpha);

                            if (!alpha.has_value())
                            {
                                return std::unexpected(alpha.error());
                            }

                            tensors.push_back(std::move(*alpha));
                            requests.push_back(
                                integrals::JkRequest{&tensors.back(),
                                                     integrals::DensitySymmetry::kAsymmetric,
                                                     false,
                                                     true});
                            auto beta = TensorOf(entry.requestBeta);

                            if (!beta.has_value())
                            {
                                return std::unexpected(beta.error());
                            }

                            tensors.push_back(std::move(*beta));
                            requests.push_back(
                                integrals::JkRequest{&tensors.back(),
                                                     integrals::DensitySymmetry::kAsymmetric,
                                                     false,
                                                     true});
                        }
                    }
                }

                auto built = _state->builder->BuildJkMany(requests, _state->ExchangeKernel());

                if (!built.has_value())
                {
                    return std::unexpected(built.error());
                }

                accumulateBuilt(*built, requests.size());

                for (std::size_t local = 0; local < chunk; ++local)
                {
                    TrialDensity& entry = data[start + local];
                    const std::size_t base = local * requestsPerTrial;

                    if (singlet)
                    {
                        auto coulomb = requireCoulomb(built->matrices[base]);

                        if (!coulomb.has_value())
                        {
                            return std::unexpected(coulomb.error());
                        }

                        entry.potentialAlpha = 4.0 * *coulomb;

                        if (wantExchange)
                        {
                            auto exchange = requireExchange(built->matrices[base]);

                            if (!exchange.has_value())
                            {
                                return std::unexpected(exchange.error());
                            }

                            entry.potentialAlpha -=
                                exchangeFraction * (*exchange + exchange->transpose());
                            entry.minusPotentialAlpha =
                                -exchangeFraction * (*exchange - exchange->transpose());
                        }

                        if (_state->kernel != nullptr)
                        {
                            entry.potentialAlpha += 0.5 * kernelAlpha[start + local];
                        }
                    } else if (triplet)
                    {
                        auto exchange = requireExchange(built->matrices[base]);

                        if (!exchange.has_value())
                        {
                            return std::unexpected(exchange.error());
                        }

                        entry.potentialAlpha =
                            -exchangeFraction * (*exchange + exchange->transpose());
                        entry.minusPotentialAlpha =
                            -exchangeFraction * (*exchange - exchange->transpose());

                        if (_state->kernel != nullptr)
                        {
                            entry.potentialAlpha += 0.5 * kernelAlpha[start + local];
                        }
                    } else
                    {
                        auto coulomb = requireCoulomb(built->matrices[base]);

                        if (!coulomb.has_value())
                        {
                            return std::unexpected(coulomb.error());
                        }

                        entry.potentialAlpha = 2.0 * *coulomb;
                        entry.potentialBeta = 2.0 * *coulomb;

                        if (wantExchange)
                        {
                            auto exchangeAlpha = requireExchange(built->matrices[base + 1]);

                            if (!exchangeAlpha.has_value())
                            {
                                return std::unexpected(exchangeAlpha.error());
                            }

                            auto exchangeBeta = requireExchange(built->matrices[base + 2]);

                            if (!exchangeBeta.has_value())
                            {
                                return std::unexpected(exchangeBeta.error());
                            }

                            entry.potentialAlpha -=
                                exchangeFraction * (*exchangeAlpha + exchangeAlpha->transpose());
                            entry.potentialBeta -=
                                exchangeFraction * (*exchangeBeta + exchangeBeta->transpose());
                            entry.minusPotentialAlpha =
                                -exchangeFraction * (*exchangeAlpha - exchangeAlpha->transpose());
                            entry.minusPotentialBeta =
                                -exchangeFraction * (*exchangeBeta - exchangeBeta->transpose());
                        }

                        if (_state->kernel != nullptr)
                        {
                            entry.potentialAlpha += kernelAlpha[start + local];
                            entry.potentialBeta += kernelBeta[start + local];
                        }
                    }
                }
            } else
            {
                for (std::size_t local = 0; local < chunk; ++local)
                {
                    if (_state->kernel != nullptr)
                    {
                        data[start + local].potentialAlpha = 0.5 * kernelAlpha[start + local];
                    }
                }
            }
        }

        for (std::size_t index = 0; index < count; ++index)
        {
            assembleSigma(data[index].xAlpha,
                          data[index].xBeta,
                          data[index].potentialAlpha,
                          data[index].potentialBeta,
                          plusSigma[index]);
            assembleSigma(data[index].xAlpha,
                          data[index].xBeta,
                          data[index].minusPotentialAlpha,
                          data[index].minusPotentialBeta,
                          minusSigma[index]);
        }

        return stats;
    }

    struct Entry {
        ResponseSymmetry symmetry;
        std::size_t outputIndex;
        TrialDensity data;
    };

    std::vector<Entry> entries;
    entries.reserve(plusTrial.size() + minusTrial.size());

    for (std::size_t index = 0; index < plusTrial.size(); ++index)
    {
        Entry entry;
        entry.symmetry = ResponseSymmetry::kPlus;
        entry.outputIndex = index;
        entry.data.xAlpha =
            ExtractAmplitudes(space, plusTrial[index], space.occupiedAlpha, space.virtualAlpha, 0);

        if (unrestricted)
        {
            entry.data.xBeta = ExtractAmplitudes(
                space, plusTrial[index], space.occupiedBeta, space.virtualBeta, fullAlpha);
        }

        const Eigen::MatrixXd productAlpha =
            _state->alpha.occupied * entry.data.xAlpha * _state->alpha.virtuals.transpose();
        entry.data.densityAlpha = productAlpha + productAlpha.transpose();
        entry.data.potentialAlpha = zeroMatrix();

        if (unrestricted)
        {
            const Eigen::MatrixXd productBeta =
                _state->beta->occupied * entry.data.xBeta * _state->beta->virtuals.transpose();
            entry.data.densityBeta = productBeta + productBeta.transpose();
            entry.data.sumDensity = entry.data.densityAlpha + entry.data.densityBeta;
            entry.data.potentialBeta = zeroMatrix();
        }

        entries.push_back(std::move(entry));
    }

    for (std::size_t index = 0; index < minusTrial.size(); ++index)
    {
        Entry entry;
        entry.symmetry = ResponseSymmetry::kMinus;
        entry.outputIndex = index;
        entry.data.xAlpha =
            ExtractAmplitudes(space, minusTrial[index], space.occupiedAlpha, space.virtualAlpha, 0);

        if (unrestricted)
        {
            entry.data.xBeta = ExtractAmplitudes(
                space, minusTrial[index], space.occupiedBeta, space.virtualBeta, fullAlpha);
        }

        const Eigen::MatrixXd productAlpha =
            _state->alpha.occupied * entry.data.xAlpha * _state->alpha.virtuals.transpose();
        entry.data.densityAlpha = productAlpha - productAlpha.transpose();
        entry.data.potentialAlpha = zeroMatrix();

        if (unrestricted)
        {
            const Eigen::MatrixXd productBeta =
                _state->beta->occupied * entry.data.xBeta * _state->beta->virtuals.transpose();
            entry.data.densityBeta = productBeta - productBeta.transpose();
            entry.data.potentialBeta = zeroMatrix();
        }

        entries.push_back(std::move(entry));
    }

    std::vector<Eigen::MatrixXd> kernelAlpha(entries.size());
    std::vector<Eigen::MatrixXd> kernelBeta(entries.size());

    if (_state->kernel != nullptr)
    {
        std::vector<std::size_t> kernelEntries;
        std::vector<grid::KernelTrial> kernelTrials;
        const grid::KernelSpinPattern pattern =
            unrestricted
                ? grid::KernelSpinPattern::kUnrestricted
                : (singlet ? grid::KernelSpinPattern::kSinglet : grid::KernelSpinPattern::kTriplet);

        for (std::size_t entryIndex = 0; entryIndex < entries.size(); ++entryIndex)
        {
            if (entries[entryIndex].symmetry == ResponseSymmetry::kPlus)
            {
                kernelEntries.push_back(entryIndex);
                kernelTrials.push_back(grid::KernelTrial{
                    &entries[entryIndex].data.densityAlpha,
                    unrestricted ? &entries[entryIndex].data.densityBeta : nullptr});
            }
        }

        if (!kernelTrials.empty())
        {
            std::vector<Eigen::MatrixXd> appliedAlpha(kernelTrials.size(), zeroMatrix());
            std::vector<Eigen::MatrixXd> appliedBeta(unrestricted ? kernelTrials.size() : 0,
                                                     zeroMatrix());
            std::vector<Eigen::MatrixXd> noBeta;
            auto appliedKernel = _state->kernel->ApplyMany(
                pattern, kernelTrials, appliedAlpha, unrestricted ? appliedBeta : noBeta);

            if (!appliedKernel.has_value())
            {
                return std::unexpected(appliedKernel.error());
            }

            ++stats.kernelCalls;
            stats.gridPasses += appliedKernel->gridPasses;

            for (std::size_t slot = 0; slot < kernelEntries.size(); ++slot)
            {
                const std::size_t entryIndex = kernelEntries[slot];
                kernelAlpha[entryIndex] = std::move(appliedAlpha[slot]);

                if (unrestricted)
                {
                    kernelBeta[entryIndex] = std::move(appliedBeta[slot]);
                }
            }
        }
    }

    const auto requestsFor = [&](ResponseSymmetry symmetry) -> std::size_t {
        if (symmetry == ResponseSymmetry::kPlus)
        {
            if (singlet)
            {
                return 1;
            }

            if (triplet)
            {
                return wantExchange ? 1 : 0;
            }

            if (unrestricted)
            {
                return wantExchange ? 3 : 1;
            }

            return 0;
        }

        if (unrestricted)
        {
            return wantExchange ? 2 : 0;
        }

        return wantExchange ? 1 : 0;
    };

    struct RequestSpec {
        std::size_t tensorIndex;
        integrals::DensitySymmetry symmetry;
        bool coulomb;
        bool exchange;
    };

    std::size_t cursor = 0;

    while (cursor < entries.size())
    {
        std::vector<std::size_t> chunkEntries;
        std::size_t totalRequests = 0;

        while (cursor < entries.size())
        {
            const std::size_t requests = requestsFor(entries[cursor].symmetry);

            if (requests == 0)
            {
                ++cursor;
                continue;
            }

            if (!chunkEntries.empty() && totalRequests + requests > kMaxRequestsPerBuild)
            {
                break;
            }

            chunkEntries.push_back(cursor);
            totalRequests += requests;
            ++cursor;
        }

        if (chunkEntries.empty())
        {
            break;
        }

        std::vector<CpuTensor2> tensors;
        tensors.reserve(totalRequests);
        std::vector<RequestSpec> specs;
        specs.reserve(totalRequests);
        std::vector<std::size_t> requestStarts(chunkEntries.size(), 0);

        for (std::size_t slot = 0; slot < chunkEntries.size(); ++slot)
        {
            Entry& entry = entries[chunkEntries[slot]];
            const auto appendTensor = [&](const Eigen::MatrixXd& matrix) -> qcx::Result<void> {
                auto tensor = TensorOf(matrix);

                if (!tensor.has_value())
                {
                    return std::unexpected(tensor.error());
                }

                tensors.push_back(std::move(*tensor));
                return {};
            };
            requestStarts[slot] = specs.size();

            if (entry.symmetry == ResponseSymmetry::kPlus && singlet)
            {
                auto appended = appendTensor(entry.data.densityAlpha);

                if (!appended.has_value())
                {
                    return std::unexpected(appended.error());
                }

                specs.push_back(RequestSpec{tensors.size() - 1,
                                            integrals::DensitySymmetry::kSymmetric,
                                            true,
                                            wantExchange});
            } else if (entry.symmetry == ResponseSymmetry::kPlus && triplet)
            {
                auto appended = appendTensor(entry.data.densityAlpha);

                if (!appended.has_value())
                {
                    return std::unexpected(appended.error());
                }

                specs.push_back(RequestSpec{
                    tensors.size() - 1, integrals::DensitySymmetry::kSymmetric, false, true});
            } else if (entry.symmetry == ResponseSymmetry::kPlus && unrestricted)
            {
                auto appended = appendTensor(entry.data.sumDensity);

                if (!appended.has_value())
                {
                    return std::unexpected(appended.error());
                }

                specs.push_back(RequestSpec{
                    tensors.size() - 1, integrals::DensitySymmetry::kSymmetric, true, false});

                if (wantExchange)
                {
                    auto alpha = appendTensor(entry.data.densityAlpha);

                    if (!alpha.has_value())
                    {
                        return std::unexpected(alpha.error());
                    }

                    auto beta = appendTensor(entry.data.densityBeta);

                    if (!beta.has_value())
                    {
                        return std::unexpected(beta.error());
                    }

                    specs.push_back(RequestSpec{
                        tensors.size() - 2, integrals::DensitySymmetry::kSymmetric, false, true});
                    specs.push_back(RequestSpec{
                        tensors.size() - 1, integrals::DensitySymmetry::kSymmetric, false, true});
                }
            } else if (entry.symmetry == ResponseSymmetry::kMinus && !unrestricted)
            {
                auto appended = appendTensor(entry.data.densityAlpha);

                if (!appended.has_value())
                {
                    return std::unexpected(appended.error());
                }

                specs.push_back(RequestSpec{
                    tensors.size() - 1, integrals::DensitySymmetry::kAntisymmetric, false, true});
            } else
            {
                auto alpha = appendTensor(entry.data.densityAlpha);

                if (!alpha.has_value())
                {
                    return std::unexpected(alpha.error());
                }

                auto beta = appendTensor(entry.data.densityBeta);

                if (!beta.has_value())
                {
                    return std::unexpected(beta.error());
                }

                specs.push_back(RequestSpec{
                    tensors.size() - 2, integrals::DensitySymmetry::kAntisymmetric, false, true});
                specs.push_back(RequestSpec{
                    tensors.size() - 1, integrals::DensitySymmetry::kAntisymmetric, false, true});
            }
        }

        std::vector<integrals::JkRequest> requests;
        requests.reserve(specs.size());

        for (const RequestSpec& spec : specs)
        {
            requests.push_back(integrals::JkRequest{
                &tensors[spec.tensorIndex], spec.symmetry, spec.coulomb, spec.exchange});
        }

        auto built = _state->builder->BuildJkMany(requests, _state->ExchangeKernel());

        if (!built.has_value())
        {
            return std::unexpected(built.error());
        }

        accumulateBuilt(*built, requests.size());

        for (std::size_t slot = 0; slot < chunkEntries.size(); ++slot)
        {
            Entry& entry = entries[chunkEntries[slot]];
            const std::size_t base = requestStarts[slot];

            if (entry.symmetry == ResponseSymmetry::kPlus && singlet)
            {
                auto coulomb = requireCoulomb(built->matrices[base]);

                if (!coulomb.has_value())
                {
                    return std::unexpected(coulomb.error());
                }

                entry.data.potentialAlpha = 2.0 * *coulomb;

                if (wantExchange)
                {
                    auto exchange = requireExchange(built->matrices[base]);

                    if (!exchange.has_value())
                    {
                        return std::unexpected(exchange.error());
                    }

                    entry.data.potentialAlpha -= exchangeFraction * *exchange;
                }

                if (_state->kernel != nullptr)
                {
                    entry.data.potentialAlpha += 0.5 * kernelAlpha[chunkEntries[slot]];
                }
            } else if (entry.symmetry == ResponseSymmetry::kPlus && triplet)
            {
                auto exchange = requireExchange(built->matrices[base]);

                if (!exchange.has_value())
                {
                    return std::unexpected(exchange.error());
                }

                entry.data.potentialAlpha = -exchangeFraction * *exchange;

                if (_state->kernel != nullptr)
                {
                    entry.data.potentialAlpha += 0.5 * kernelAlpha[chunkEntries[slot]];
                }
            } else if (entry.symmetry == ResponseSymmetry::kPlus && unrestricted)
            {
                auto coulomb = requireCoulomb(built->matrices[base]);

                if (!coulomb.has_value())
                {
                    return std::unexpected(coulomb.error());
                }

                entry.data.potentialAlpha = *coulomb;
                entry.data.potentialBeta = *coulomb;

                if (wantExchange)
                {
                    auto exchangeAlpha = requireExchange(built->matrices[base + 1]);

                    if (!exchangeAlpha.has_value())
                    {
                        return std::unexpected(exchangeAlpha.error());
                    }

                    auto exchangeBeta = requireExchange(built->matrices[base + 2]);

                    if (!exchangeBeta.has_value())
                    {
                        return std::unexpected(exchangeBeta.error());
                    }

                    entry.data.potentialAlpha -= exchangeFraction * *exchangeAlpha;
                    entry.data.potentialBeta -= exchangeFraction * *exchangeBeta;
                }

                if (_state->kernel != nullptr)
                {
                    entry.data.potentialAlpha += kernelAlpha[chunkEntries[slot]];
                    entry.data.potentialBeta += kernelBeta[chunkEntries[slot]];
                }
            } else if (entry.symmetry == ResponseSymmetry::kMinus && !unrestricted)
            {
                auto exchange = requireExchange(built->matrices[base]);

                if (!exchange.has_value())
                {
                    return std::unexpected(exchange.error());
                }

                entry.data.potentialAlpha = -exchangeFraction * *exchange;
            } else if (entry.symmetry == ResponseSymmetry::kMinus && unrestricted)
            {
                auto exchangeAlpha = requireExchange(built->matrices[base]);

                if (!exchangeAlpha.has_value())
                {
                    return std::unexpected(exchangeAlpha.error());
                }

                auto exchangeBeta = requireExchange(built->matrices[base + 1]);

                if (!exchangeBeta.has_value())
                {
                    return std::unexpected(exchangeBeta.error());
                }

                entry.data.potentialAlpha = -exchangeFraction * *exchangeAlpha;
                entry.data.potentialBeta = -exchangeFraction * *exchangeBeta;
            }
        }
    }

    for (std::size_t entryIndex = 0; entryIndex < entries.size(); ++entryIndex)
    {
        Entry& entry = entries[entryIndex];

        if (entry.symmetry == ResponseSymmetry::kPlus && _state->kernel != nullptr &&
            requestsFor(ResponseSymmetry::kPlus) == 0)
        {
            if (triplet)
            {
                entry.data.potentialAlpha = 0.5 * kernelAlpha[entryIndex];
            }
        }

        if (entry.symmetry == ResponseSymmetry::kPlus)
        {
            assembleSigma(entry.data.xAlpha,
                          entry.data.xBeta,
                          entry.data.potentialAlpha,
                          entry.data.potentialBeta,
                          plusSigma[entry.outputIndex]);
        } else
        {
            assembleSigma(entry.data.xAlpha,
                          entry.data.xBeta,
                          entry.data.potentialAlpha,
                          entry.data.potentialBeta,
                          minusSigma[entry.outputIndex]);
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

    if (symmetry != ResponseSymmetry::kPlus && symmetry != ResponseSymmetry::kMinus &&
        symmetry != ResponseSymmetry::kTamm)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "direct paired response: unknown response symmetry"});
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
