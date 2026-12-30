#include "qcx/response/spin_flip_response.hpp"

#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/two_electron_kernel.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/response/refusals.hpp"

#include <algorithm>
#include <optional>
#include <string>
#include <utility>

namespace qcx::response {
namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

// The many-density builder's request limit.
constexpr std::size_t kMaxRequests = 32;

qcx::Error Invalid(std::string message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument,
                      "spin-flip response: " + std::move(message)};
}

Eigen::Index Signed(std::size_t value) {
    return static_cast<Eigen::Index>(value);
}

qcx::Result<CpuTensor2> TensorOf(const Eigen::MatrixXd& matrix) {
    const auto rows = static_cast<std::size_t>(matrix.rows());
    const auto columns = static_cast<std::size_t>(matrix.cols());
    auto tensor = CpuTensor2::Create({rows, columns});

    if (!tensor.has_value())
    {
        return std::unexpected(tensor.error());
    }

    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            (*tensor)(row, column) = matrix(Signed(row), Signed(column));
        }
    }

    tensor->MarkHostDirty();
    return std::move(*tensor);
}

Eigen::MatrixXd MatrixOf(const CpuTensor2& tensor) {
    const std::size_t rows = tensor.Shape()[0];
    const std::size_t columns = tensor.Shape()[1];
    Eigen::MatrixXd matrix(Signed(rows), Signed(columns));

    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            matrix(Signed(row), Signed(column)) = tensor(row, column);
        }
    }

    return matrix;
}

qcx::Result<void> CheckSymmetry(ResponseSymmetry symmetry) {
    if (symmetry != ResponseSymmetry::kTamm)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kSpinFlipTammDancoffOnly,
            "spin-flip response: only the Tamm-Dancoff combination is served; the random phase "
            "combinations need the beta-to-alpha rotations as well"));
    }

    return {};
}

} // namespace

struct SpinFlipResponse::State {
    RotationSpace space;
    std::size_t numBasis = 0;
    std::size_t numOccupied = 0; ///< Active alpha occupied orbitals.
    std::size_t numVirtual = 0; ///< Beta virtual orbitals.
    Eigen::MatrixXd occupied; ///< Active alpha occupied orbitals, n x o.
    Eigen::MatrixXd virtuals; ///< Beta virtual orbitals, n x v.
    Eigen::MatrixXd fockOcc; ///< F^alpha over the active occupied orbitals.
    Eigen::MatrixXd fockVir; ///< F^beta over the virtual orbitals.
    double exchangeScale = 1.0; ///< One when the kernel carries the fractions.
    std::optional<integrals::TwoElectronKernel> exchangeKernel;
    std::optional<integrals::DirectJkFockBuilder> builder;

    // Position of entry k of a trial vector in the full layout.
    [[nodiscard]] std::size_t Position(std::size_t entry) const {
        return space.activeIndices.empty() ? entry : space.activeIndices[entry];
    }
};

SpinFlipResponse::SpinFlipResponse(std::unique_ptr<State> state) : _state(std::move(state)) {}

SpinFlipResponse::SpinFlipResponse(SpinFlipResponse&&) noexcept = default;

SpinFlipResponse& SpinFlipResponse::operator=(SpinFlipResponse&&) noexcept = default;

SpinFlipResponse::~SpinFlipResponse() = default;

qcx::Result<SpinFlipResponse> SpinFlipResponse::Create(const qcx::molecule::Molecule& molecule,
                                                       const qcx::basisset::BasisSet& basisSet,
                                                       const ResponseReference& reference,
                                                       const RotationSpace& space,
                                                       const DirectPairedResponseOptions& options) {
    if (space.coupling != SpinCoupling::kSpinFlip || !reference.beta.has_value())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kCombinationUnserved,
                        "spin-flip response: the operator needs the spin-flip coupling and a "
                        "reference with alpha and beta blocks"));
    }

    if (space.irrep.has_value() && space.activeIndices.empty())
    {
        return std::unexpected(
            qcx::Refuse(refusal::kIrrepBlocking,
                        "spin-flip response: an irrep-restricted space needs its active-pair "
                        "list"));
    }

    const double fullRange = reference.exchange.fullRange;
    const double longRange = reference.exchange.longRange;

    if (!(fullRange >= 0.0 && longRange >= 0.0 && fullRange + longRange <= 1.0))
    {
        return std::unexpected(Invalid("the exact-exchange fractions must be non-negative and sum "
                                       "to at most one"));
    }

    if (fullRange == 0.0 && longRange == 0.0)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kSpinFlipPureFunctional,
            "spin-flip response: a functional without exact exchange leaves the collinear "
            "spin-flip rotations uncoupled, so the roots would be bare orbital-energy "
            "differences; use a hybrid functional or Hartree-Fock"));
    }

    const SpinBlocks& alpha = reference.alpha;
    const SpinBlocks& beta = *reference.beta;
    const std::size_t basis = static_cast<std::size_t>(alpha.occupied.rows());
    const Eigen::Index occupied = Signed(space.occupiedAlpha);
    const Eigen::Index virtuals = Signed(space.virtualBeta);

    if (basis == 0 || space.occupiedAlpha == 0 || space.virtualBeta == 0 ||
        space.frozenCore >= space.occupiedAlpha)
    {
        return std::unexpected(Invalid("the active alpha occupied and the beta virtual blocks "
                                       "must be non-empty"));
    }

    if (alpha.occupied.cols() != occupied || alpha.fockOcc.rows() != occupied ||
        alpha.fockOcc.cols() != occupied || beta.virtuals.rows() != Signed(basis) ||
        beta.virtuals.cols() != virtuals || beta.fockVir.rows() != virtuals ||
        beta.fockVir.cols() != virtuals)
    {
        return std::unexpected(Invalid("the reference blocks do not match the rotation space"));
    }

    const std::size_t fullDimension = space.FullDimension();

    for (const std::size_t index : space.activeIndices)
    {
        if (index >= fullDimension)
        {
            return std::unexpected(Invalid("an active-pair index lies outside the full space"));
        }
    }

    auto state = std::make_unique<State>();
    state->space = space;
    state->numBasis = basis;
    state->numOccupied = space.occupiedAlpha - space.frozenCore;
    state->numVirtual = space.virtualBeta;
    state->occupied = alpha.occupied.rightCols(Signed(state->numOccupied));
    state->virtuals = beta.virtuals;
    state->fockOcc =
        alpha.fockOcc.bottomRightCorner(Signed(state->numOccupied), Signed(state->numOccupied));
    state->fockVir = beta.fockVir;
    state->exchangeScale = fullRange;

    if (longRange != 0.0)
    {
        std::vector<integrals::KernelTerm> terms;

        if (fullRange != 0.0)
        {
            terms.push_back(integrals::KernelTerm{integrals::KernelKind::kCoulomb, fullRange, 0.0});
        }

        terms.push_back(integrals::KernelTerm{
            integrals::KernelKind::kErf, longRange, reference.exchange.omega});
        auto kernel = integrals::TwoElectronKernel::Create(std::move(terms));

        if (!kernel.has_value())
        {
            return std::unexpected(
                qcx::WithContext(kernel.error(), "spin-flip response: exact-exchange kernel: "));
        }

        state->exchangeKernel.emplace(std::move(*kernel));
        state->exchangeScale = 1.0;
    }

    auto zeroCore = TensorOf(Eigen::MatrixXd::Zero(Signed(basis), Signed(basis)));

    if (!zeroCore.has_value())
    {
        return std::unexpected(zeroCore.error());
    }

    integrals::FockBuildOptions buildOptions;
    buildOptions.accuracy = options.accuracy;
    buildOptions.useDensityScreening = options.useDensityScreening;
    buildOptions.usePerElementScreening = options.usePerElementScreening;
    // The fp32 lane routes quartets by the trial density, which would change
    // the operator from one application to the next.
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
    return SpinFlipResponse(std::move(state));
}

const RotationSpace& SpinFlipResponse::Space() const noexcept {
    return _state->space;
}

qcx::Result<PairedApplyStats> SpinFlipResponse::ApplyMany(
    ResponseSymmetry symmetry,
    std::span<const std::vector<double>> trial,
    std::span<std::vector<double>> sigma) const {
    if (_state == nullptr)
    {
        return std::unexpected(Invalid("the operator was moved from"));
    }

    auto served = CheckSymmetry(symmetry);

    if (!served.has_value())
    {
        return std::unexpected(served.error());
    }

    if (sigma.size() != trial.size())
    {
        return std::unexpected(Invalid("one output per trial is required"));
    }

    const std::size_t dimension = _state->space.Dimension();

    for (const std::vector<double>& vector : trial)
    {
        if (vector.size() != dimension)
        {
            return std::unexpected(Invalid("a trial does not hold the space dimension"));
        }
    }

    PairedApplyStats stats;
    const std::size_t virtuals = _state->numVirtual;

    for (std::size_t begin = 0; begin < trial.size(); begin += kMaxRequests)
    {
        const std::size_t count = std::min(kMaxRequests, trial.size() - begin);
        std::vector<Eigen::MatrixXd> amplitudes;
        std::vector<CpuTensor2> densities;
        std::vector<integrals::JkRequest> requests;
        amplitudes.reserve(count);
        densities.reserve(count);
        requests.reserve(count);

        for (std::size_t column = 0; column < count; ++column)
        {
            Eigen::MatrixXd x =
                Eigen::MatrixXd::Zero(Signed(_state->numOccupied), Signed(virtuals));

            for (std::size_t entry = 0; entry < dimension; ++entry)
            {
                const std::size_t position = _state->Position(entry);
                x(Signed(position / virtuals), Signed(position % virtuals)) =
                    trial[begin + column][entry];
            }

            auto density = TensorOf(_state->occupied * x * _state->virtuals.transpose());

            if (!density.has_value())
            {
                return std::unexpected(density.error());
            }

            amplitudes.push_back(std::move(x));
            densities.push_back(std::move(*density));
        }

        for (const CpuTensor2& density : densities)
        {
            requests.push_back(integrals::JkRequest{
                &density, integrals::DensitySymmetry::kAsymmetric, false, true});
        }

        auto built = _state->builder->BuildJkMany(
            requests, _state->exchangeKernel.has_value() ? &*_state->exchangeKernel : nullptr);

        if (!built.has_value())
        {
            return std::unexpected(built.error());
        }

        ++stats.builderCalls;
        stats.densities += count;
        stats.quartetPasses += built->stats.quartetPasses;
        stats.jk.densities += built->stats.densities;
        stats.jk.parts += built->stats.parts;
        stats.jk.candidateQuartets += built->stats.candidateQuartets;
        stats.jk.unionQuartets += built->stats.unionQuartets;
        stats.jk.quartetPasses += built->stats.quartetPasses;
        stats.jk.quartetsEvaluated += built->stats.quartetsEvaluated;
        stats.jk.batches += built->stats.batches;
        stats.jk.blockVisits += built->stats.blockVisits;

        for (std::size_t column = 0; column < count; ++column)
        {
            if (!built->matrices[column].exchange.has_value())
            {
                return std::unexpected(Invalid("the builder returned no exchange matrix"));
            }

            const Eigen::MatrixXd& x = amplitudes[column];
            const Eigen::MatrixXd action =
                x * _state->fockVir - _state->fockOcc * x -
                _state->exchangeScale *
                    (_state->occupied.transpose() * MatrixOf(*built->matrices[column].exchange) *
                     _state->virtuals);
            std::vector<double>& out = sigma[begin + column];
            out.assign(dimension, 0.0);

            for (std::size_t entry = 0; entry < dimension; ++entry)
            {
                const std::size_t position = _state->Position(entry);
                out[entry] = action(Signed(position / virtuals), Signed(position % virtuals));
            }
        }
    }

    return stats;
}

qcx::Result<std::vector<double>> SpinFlipResponse::Diagonal(ResponseSymmetry symmetry) const {
    if (_state == nullptr)
    {
        return std::unexpected(Invalid("the operator was moved from"));
    }

    auto served = CheckSymmetry(symmetry);

    if (!served.has_value())
    {
        return std::unexpected(served.error());
    }

    std::vector<double> diagonal(_state->space.Dimension());

    for (std::size_t entry = 0; entry < diagonal.size(); ++entry)
    {
        const std::size_t position = _state->Position(entry);
        const Eigen::Index i = Signed(position / _state->numVirtual);
        const Eigen::Index a = Signed(position % _state->numVirtual);
        diagonal[entry] = _state->fockVir(a, a) - _state->fockOcc(i, i);
    }

    return diagonal;
}

qcx::Result<double> SpinFlipSpinSquared(const Eigen::MatrixXd& amplitudes,
                                        const Eigen::MatrixXd& orbitalOverlap,
                                        std::size_t numAlpha,
                                        std::size_t numBeta) {
    const Eigen::Index orbitals = orbitalOverlap.rows();
    const Eigen::Index alpha = Signed(numAlpha);
    const Eigen::Index beta = Signed(numBeta);

    if (orbitalOverlap.cols() != orbitals || alpha == 0 || alpha > orbitals || beta >= orbitals ||
        amplitudes.rows() != alpha || amplitudes.cols() != orbitals - beta)
    {
        return std::unexpected(Invalid("the amplitudes and the orbital overlap do not describe "
                                       "one orbital set"));
    }

    const double norm = amplitudes.squaredNorm();

    if (!(norm > 0.0))
    {
        return std::unexpected(Invalid("the amplitudes are zero"));
    }

    const Eigen::Index alphaVirtual = orbitals - alpha;
    const Eigen::Index betaVirtual = orbitals - beta;
    const auto occVir = orbitalOverlap.topRightCorner(alpha, betaVirtual);
    const auto virVir = orbitalOverlap.bottomRightCorner(alphaVirtual, betaVirtual);
    const auto occOcc = orbitalOverlap.topLeftCorner(alpha, beta);
    const auto virOcc = orbitalOverlap.bottomLeftCorner(alphaVirtual, beta);
    const double toReference = amplitudes.cwiseProduct(occVir).sum();
    const double alphaSingles = (amplitudes * virVir.transpose()).squaredNorm();
    const double betaSingles = (occOcc.transpose() * amplitudes).squaredNorm();
    const double projection =
        0.5 * (static_cast<double>(numAlpha) - static_cast<double>(numBeta)) - 1.0;
    return projection * (projection + 1.0) +
           (toReference * toReference + alphaSingles + betaSingles) / norm + virOcc.squaredNorm();
}

} // namespace qcx::response
