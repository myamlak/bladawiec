#include "qcx/response/response_builder.hpp"

#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/fock_build.hpp"
#include "qcx/integrals/ri_full_fock.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/response/refusals.hpp"

#include <Eigen/Dense>
#include <Eigen/QR>
#include <algorithm>
#include <chrono>
#include <string>
#include <utility>
#include <vector>

namespace qcx::response {

namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;
using Clock = std::chrono::steady_clock;

/// Three-index doubles that one RI-K block may hold.
constexpr std::size_t kExchangeBlockDoubles = std::size_t{1} << 25;

Eigen::Index Signed(std::size_t value) {
    return static_cast<Eigen::Index>(value);
}

double SecondsSince(Clock::time_point start) {
    return std::chrono::duration<double>(Clock::now() - start).count();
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
    Eigen::MatrixXd matrix(Signed(tensor.Shape()[0]), Signed(tensor.Shape()[1]));

    for (std::size_t row = 0; row < tensor.Shape()[0]; ++row)
    {
        for (std::size_t column = 0; column < tensor.Shape()[1]; ++column)
        {
            matrix(Signed(row), Signed(column)) = tensor(row, column);
        }
    }

    return matrix;
}

/// The density in the form P = left * right^T with as few columns as its rank
/// allows. A transition density has the rank of the occupied space, which
/// makes RI-K cheaper by that ratio.
struct DensityFactors {
    Eigen::MatrixXd left;
    Eigen::MatrixXd right;
};

DensityFactors FactorDensity(const Eigen::MatrixXd& density) {
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> decomposition(density);
    // The pivots fall in size, so a pivot below this ratio stands for a rest
    // of the density at the level of its own rounding.
    decomposition.setThreshold(1e-15);
    const Eigen::Index rank = decomposition.rank();
    DensityFactors factors;

    if (rank == 0)
    {
        return factors;
    }

    factors.left = decomposition.householderQ() * Eigen::MatrixXd::Identity(density.rows(), rank);
    // P = Q (Q^T P): the projection repairs the rounding of the triangular factor.
    factors.right = density.transpose() * factors.left;
    return factors;
}

class ComposedResponseBuilder final : public ResponseBuilder {
public:
    ComposedResponseBuilder(const qcx::molecule::Molecule& molecule,
                            const qcx::basisset::BasisSet& basisSet,
                            const ResponseBuilderOptions& options,
                            std::size_t numBasis) :
        _molecule(&molecule), _basisSet(&basisSet), _coulomb(options.coulomb),
        _exchange(options.exchange), _sharedRiJ(options.sharedRiJ), _snk(options.snk),
        _numBasis(numBasis) {}

    qcx::Result<void> Prepare(const ResponseBuilderOptions& options) {
        auto zeroCore = TensorOf(Eigen::MatrixXd::Zero(Signed(_numBasis), Signed(_numBasis)));

        if (!zeroCore.has_value())
        {
            return std::unexpected(zeroCore.error());
        }

        if (_exchange == ResponseExchange::kRiK)
        {
            if (options.exchangeAuxiliary == nullptr)
            {
                return std::unexpected(qcx::Refuse(
                    refusal::kBuilderAuxiliaryAbsent,
                    "RI-K response: ResponseBuilderOptions::exchangeAuxiliary is null"));
            }

            integrals::RiEngineOptions fitted = FittedOptions(options);
            auto created = integrals::RiFullFockBuilder::Create(
                *_molecule, *_basisSet, *options.exchangeAuxiliary, *zeroCore, fitted);

            if (!created.has_value())
            {
                return std::unexpected(qcx::WithContext(created.error(), "RI-K response: "));
            }

            _riFull.emplace(std::move(*created));
        }

        if (_coulomb == ResponseCoulomb::kRiJ && _sharedRiJ == nullptr)
        {
            const qcx::basisset::BasisSet* auxiliary = options.coulombAuxiliary;
            _coulombFromFull = _riFull.has_value() &&
                               (auxiliary == nullptr || auxiliary == options.exchangeAuxiliary);

            if (!_coulombFromFull)
            {
                if (auxiliary == nullptr)
                {
                    return std::unexpected(qcx::Refuse(
                        refusal::kBuilderAuxiliaryAbsent,
                        "RI-J response: ResponseBuilderOptions::coulombAuxiliary is null and no "
                        "fitted builder is shared"));
                }

                auto created = integrals::RiJkFockBuilder::Create(
                    *_molecule, *_basisSet, *auxiliary, *zeroCore, FittedOptions(options));

                if (!created.has_value())
                {
                    return std::unexpected(qcx::WithContext(created.error(), "RI-J response: "));
                }

                _ownRiJ.emplace(std::move(*created));
            }
        }

        if (_coulomb == ResponseCoulomb::kQfmm)
        {
            integrals::QfmmOptions qfmm = options.qfmm;
            qfmm.accuracy = options.accuracy;
            qfmm.useDensityScreening = options.useDensityScreening;
            // The fp32 lane routes quartets by the trial density, which would
            // change the operator from one application to the next.
            qfmm.useCertifiedMixedPrecision = false;
            qfmm.maxParallelChunks = options.maxParallelChunks;
            auto created = integrals::QfmmJBuilder::Create(*_molecule, *_basisSet, *zeroCore, qfmm);

            if (!created.has_value())
            {
                return std::unexpected(qcx::WithContext(created.error(), "QFMM response: "));
            }

            _qfmm.emplace(std::move(*created));
        }

        if (_exchange == ResponseExchange::kSnK)
        {
            if (options.snkGrid == nullptr)
            {
                return std::unexpected(
                    qcx::Refuse(refusal::kBuilderSnkGridAbsent,
                                "sn-K response: ResponseBuilderOptions::snkGrid is null"));
            }

            _snkGrid = *options.snkGrid;
        }

        const bool directCoulomb = _coulomb == ResponseCoulomb::kDirect;
        const bool directExchange = _exchange == ResponseExchange::kDirect;
        const bool linkExchange = _exchange == ResponseExchange::kLink;

        if (directCoulomb || directExchange)
        {
            auto created = MakeDirect(options, *zeroCore, integrals::ExchangeScreen::kQuartet);

            if (!created.has_value())
            {
                return std::unexpected(created.error());
            }

            _direct.emplace(std::move(*created));
        }

        if (linkExchange)
        {
            auto created = MakeDirect(options, *zeroCore, integrals::ExchangeScreen::kLink);

            if (!created.has_value())
            {
                return std::unexpected(qcx::WithContext(created.error(), "LinK response: "));
            }

            _link.emplace(std::move(*created));
        }

        return {};
    }

    qcx::Result<integrals::JkManyResult> Build(
        std::span<const integrals::JkRequest> requests,
        const integrals::TwoElectronKernel* exchangeKernel) const override {
        const bool otherKernel = exchangeKernel != nullptr && !exchangeKernel->IsPureCoulomb();
        std::size_t coulombCount = 0;
        std::size_t exchangeCount = 0;

        for (const integrals::JkRequest& request : requests)
        {
            if (request.density == nullptr || request.density->Shape()[0] != _numBasis ||
                request.density->Shape()[1] != _numBasis)
            {
                return std::unexpected(
                    qcx::Error{qcx::ErrorCode::kInvalidArgument,
                               "response builder: a density is absent or has the wrong shape"});
            }

            coulombCount += request.coulomb ? 1 : 0;
            exchangeCount += request.exchange ? 1 : 0;
        }

        if (otherKernel && exchangeCount != 0 && _exchange != ResponseExchange::kDirect)
        {
            return std::unexpected(qcx::Refuse(
                refusal::kBuilderKernelUnserved,
                std::string("exchange by ") + std::string(ToString(_exchange)) +
                    " has no long-range integrals; use the direct family for a range-separated "
                    "functional"));
        }

        ++_work.calls;
        _work.coulombDensities += coulombCount;
        _work.exchangeDensities += exchangeCount;

        if (_coulomb == ResponseCoulomb::kDirect && _exchange == ResponseExchange::kDirect)
        {
            // One pass serves both halves.
            const auto start = Clock::now();
            auto built = _direct->BuildJkMany(requests, exchangeKernel);
            _work.exchangeSeconds += SecondsSince(start);

            if (built.has_value())
            {
                _work.quartets += built->stats.quartetsEvaluated;
            }

            return built;
        }

        integrals::JkManyResult result;
        result.matrices.resize(requests.size());
        result.stats.densities = requests.size();

        if (coulombCount != 0)
        {
            const auto start = Clock::now();
            auto done = BuildCoulomb(requests, result);
            _work.coulombSeconds += SecondsSince(start);

            if (!done.has_value())
            {
                return std::unexpected(done.error());
            }
        }

        if (exchangeCount != 0)
        {
            const auto start = Clock::now();
            auto done = BuildExchange(requests, exchangeKernel, result);
            _work.exchangeSeconds += SecondsSince(start);

            if (!done.has_value())
            {
                return std::unexpected(done.error());
            }
        }

        return result;
    }

    ResponseCoulomb Coulomb() const noexcept override {
        return _coulomb;
    }

    ResponseExchange Exchange() const noexcept override {
        return _exchange;
    }

    std::size_t NumBasisFunctions() const noexcept override {
        return _numBasis;
    }

    ResponseBuilderWork Work() const noexcept override {
        return _work;
    }

private:
    static integrals::RiEngineOptions FittedOptions(const ResponseBuilderOptions& options) {
        integrals::RiEngineOptions fitted;
        fitted.accuracy = options.accuracy;
        fitted.maxBatchBytes = options.maxBatchBytes;
        fitted.metricFloorEpsilon = options.metricFloorEpsilon;
        fitted.workspaceBudget = options.workspaceBudget;
        return fitted;
    }

    qcx::Result<integrals::DirectJkFockBuilder> MakeDirect(const ResponseBuilderOptions& options,
                                                           const CpuTensor2& zeroCore,
                                                           integrals::ExchangeScreen screen) const {
        integrals::FockBuildOptions direct;
        direct.accuracy = options.accuracy;
        direct.useDensityScreening = options.useDensityScreening;
        direct.usePerElementScreening = options.usePerElementScreening;
        // As for the multipole part: one operator for all trial densities.
        direct.useCertifiedMixedPrecision = false;
        direct.maxBatchBytes = options.maxBatchBytes;
        direct.maxParallelChunks = options.maxParallelChunks;
        direct.exchangeScreen = screen;
        direct.buildExchangeOnly = screen == integrals::ExchangeScreen::kLink;
        return integrals::DirectJkFockBuilder::Create(*_molecule, *_basisSet, zeroCore, direct);
    }

    /// Adds the counters of a four-index pass.
    void Count(const integrals::JkManyStats& pass, integrals::JkManyStats& total) const {
        total.parts += pass.parts;
        total.coulombParts += pass.coulombParts;
        total.exchangeParts += pass.exchangeParts;
        total.linkParts += pass.linkParts;
        total.candidateQuartets += pass.candidateQuartets;
        total.partQuartets.insert(
            total.partQuartets.end(), pass.partQuartets.begin(), pass.partQuartets.end());
        total.partWalkVisits.insert(
            total.partWalkVisits.end(), pass.partWalkVisits.begin(), pass.partWalkVisits.end());
        total.partWalkEmitted.insert(
            total.partWalkEmitted.end(), pass.partWalkEmitted.begin(), pass.partWalkEmitted.end());
        total.unionQuartets += pass.unionQuartets;
        total.quartetPasses += pass.quartetPasses;
        total.quartetsEvaluated += pass.quartetsEvaluated;
        total.batches += pass.batches;
        total.blockVisits += pass.blockVisits;
        total.exchangeKernelFingerprint = pass.exchangeKernelFingerprint;
        total.coulombPairBoundCount += pass.coulombPairBoundCount;
        total.exchangePairBoundCount += pass.exchangePairBoundCount;
        total.significantPairCount += pass.significantPairCount;
        total.primitiveProductSum += pass.primitiveProductSum;
        total.certifiedLaneDemoted = total.certifiedLaneDemoted || pass.certifiedLaneDemoted;
        _work.quartets += pass.quartetsEvaluated;
    }

    /// Runs one half through a four-index builder.
    qcx::Result<void> BuildHalf(const integrals::DirectJkFockBuilder& builder,
                                std::span<const integrals::JkRequest> requests,
                                bool coulomb,
                                const integrals::TwoElectronKernel* exchangeKernel,
                                integrals::JkManyResult& result) const {
        std::vector<integrals::JkRequest> half;
        std::vector<std::size_t> owners;

        for (std::size_t index = 0; index < requests.size(); ++index)
        {
            if (coulomb ? requests[index].coulomb : requests[index].exchange)
            {
                half.push_back(integrals::JkRequest{
                    requests[index].density, requests[index].symmetry, coulomb, !coulomb});
                owners.push_back(index);
            }
        }

        auto built = builder.BuildJkMany(half, exchangeKernel);

        if (!built.has_value())
        {
            return std::unexpected(built.error());
        }

        for (std::size_t position = 0; position < owners.size(); ++position)
        {
            integrals::JkMatrices& target = result.matrices[owners[position]];

            if (coulomb)
            {
                target.coulomb = std::move(built->matrices[position].coulomb);
            } else
            {
                target.exchange = std::move(built->matrices[position].exchange);
            }
        }

        Count(built->stats, result.stats);
        return {};
    }

    qcx::Result<void> BuildCoulomb(std::span<const integrals::JkRequest> requests,
                                   integrals::JkManyResult& result) const {
        if (_coulomb == ResponseCoulomb::kDirect)
        {
            return BuildHalf(*_direct, requests, true, nullptr, result);
        }

        // Both approximate families read the symmetric part of the density. The
        // antisymmetric part has no Coulomb matrix.
        std::vector<CpuTensor2> densities;
        std::vector<std::size_t> owners;

        for (std::size_t index = 0; index < requests.size(); ++index)
        {
            if (!requests[index].coulomb)
            {
                continue;
            }

            if (requests[index].symmetry == integrals::DensitySymmetry::kAntisymmetric)
            {
                auto zero = TensorOf(Eigen::MatrixXd::Zero(Signed(_numBasis), Signed(_numBasis)));

                if (!zero.has_value())
                {
                    return std::unexpected(zero.error());
                }

                result.matrices[index].coulomb = std::move(*zero);
                continue;
            }

            const Eigen::MatrixXd density = MatrixOf(*requests[index].density);
            // Both builders return 2 J, so half of the symmetric part gives J.
            auto tensor = TensorOf(0.25 * (density + density.transpose()));

            if (!tensor.has_value())
            {
                return std::unexpected(tensor.error());
            }

            densities.push_back(std::move(*tensor));
            owners.push_back(index);
        }

        if (densities.empty())
        {
            return {};
        }

        if (_coulomb == ResponseCoulomb::kQfmm)
        {
            for (std::size_t position = 0; position < owners.size(); ++position)
            {
                auto built = _qfmm->BuildFock(densities[position]);

                if (!built.has_value())
                {
                    return std::unexpected(built.error());
                }

                result.matrices[owners[position]].coulomb = std::move(*built);
            }

            return {};
        }

        if (_coulombFromFull)
        {
            const Eigen::MatrixXd& tensor = _riFull->MetricTransformedTensor();
            Eigen::MatrixXd packed(tensor.rows(), Signed(owners.size()));

            for (std::size_t position = 0; position < owners.size(); ++position)
            {
                const Eigen::MatrixXd density = MatrixOf(densities[position]);
                packed.col(Signed(position)) =
                    Eigen::Map<const Eigen::VectorXd>(density.data(), density.size());
            }

            const Eigen::MatrixXd fitted = tensor.transpose() * packed;
            const Eigen::MatrixXd coulomb = 2.0 * (tensor * fitted);

            for (std::size_t position = 0; position < owners.size(); ++position)
            {
                const Eigen::MatrixXd raw = Eigen::Map<const Eigen::MatrixXd>(
                    coulomb.col(Signed(position)).data(), Signed(_numBasis), Signed(_numBasis));
                auto built = TensorOf(0.5 * (raw + raw.transpose()));

                if (!built.has_value())
                {
                    return std::unexpected(built.error());
                }

                result.matrices[owners[position]].coulomb = std::move(*built);
            }

            _work.fittedElements += 2 * static_cast<std::size_t>(tensor.size()) * owners.size();
            return {};
        }

        const integrals::RiJkFockBuilder& fitted = _sharedRiJ != nullptr ? *_sharedRiJ : *_ownRiJ;
        auto built = fitted.BuildCoulombMany(densities);

        if (!built.has_value())
        {
            return std::unexpected(built.error());
        }

        for (std::size_t position = 0; position < owners.size(); ++position)
        {
            result.matrices[owners[position]].coulomb = std::move((*built)[position]);
        }

        _work.fittedElements +=
            2 * static_cast<std::size_t>(fitted.RiMatrix().size()) * owners.size();
        return {};
    }

    qcx::Result<void> BuildExchange(std::span<const integrals::JkRequest> requests,
                                    const integrals::TwoElectronKernel* exchangeKernel,
                                    integrals::JkManyResult& result) const {
        if (_exchange == ResponseExchange::kDirect)
        {
            return BuildHalf(*_direct, requests, false, exchangeKernel, result);
        }

        if (_exchange == ResponseExchange::kLink)
        {
            return BuildHalf(*_link, requests, false, nullptr, result);
        }

        for (std::size_t index = 0; index < requests.size(); ++index)
        {
            if (!requests[index].exchange)
            {
                continue;
            }

            if (_exchange == ResponseExchange::kSnK)
            {
                integrals::SnkExchangeStats stats;
                auto built = integrals::BuildSnkExchangeKHatMatrix(
                    *_molecule, *_basisSet, *requests[index].density, *_snkGrid, _snk, &stats);

                if (!built.has_value())
                {
                    return std::unexpected(built.error());
                }

                _work.gridPotentialBlocks += stats.potentialBlocks;
                result.matrices[index].exchange = std::move(*built);
                continue;
            }

            Eigen::MatrixXd exchange = FittedExchange(MatrixOf(*requests[index].density));

            // The contraction is exact in the symmetry of the density up to
            // rounding; the callers rely on it exactly.
            if (requests[index].symmetry == integrals::DensitySymmetry::kSymmetric)
            {
                exchange = (0.5 * (exchange + exchange.transpose())).eval();
            } else if (requests[index].symmetry == integrals::DensitySymmetry::kAntisymmetric)
            { exchange = (0.5 * (exchange - exchange.transpose())).eval(); }

            auto built = TensorOf(exchange);

            if (!built.has_value())
            {
                return std::unexpected(built.error());
            }

            result.matrices[index].exchange = std::move(*built);
        }

        return {};
    }

    /// K = sum_Q (B_Q left) (B_Q right)^T with B_Q symmetric in its two
    /// functions, over blocks of auxiliary functions.
    Eigen::MatrixXd FittedExchange(const Eigen::MatrixXd& density) const {
        const Eigen::Index n = Signed(_numBasis);
        Eigen::MatrixXd exchange = Eigen::MatrixXd::Zero(n, n);
        const DensityFactors factors = FactorDensity(density);
        const Eigen::Index rank = factors.left.cols();

        if (rank == 0)
        {
            return exchange;
        }

        const Eigen::MatrixXd& tensor = _riFull->MetricTransformedTensor();
        const Eigen::Index numAuxiliary = tensor.cols();
        const Eigen::Index blockSize = std::clamp<Eigen::Index>(
            static_cast<Eigen::Index>(kExchangeBlockDoubles) / (2 * n * rank), 1, numAuxiliary);
        Eigen::MatrixXd left(n, rank * blockSize);
        Eigen::MatrixXd right(n, rank * blockSize);

        for (Eigen::Index start = 0; start < numAuxiliary; start += blockSize)
        {
            const Eigen::Index count = std::min(blockSize, numAuxiliary - start);

            for (Eigen::Index offset = 0; offset < count; ++offset)
            {
                const Eigen::Map<const Eigen::MatrixXd> slice(
                    tensor.col(start + offset).data(), n, n);
                left.middleCols(offset * rank, rank).noalias() = slice * factors.left;
                right.middleCols(offset * rank, rank).noalias() = slice * factors.right;
            }

            exchange.noalias() +=
                left.leftCols(count * rank) * right.leftCols(count * rank).transpose();
        }

        _work.fittedElements += 2 * static_cast<std::size_t>(tensor.size());
        _work.factorColumns += static_cast<std::size_t>(rank);
        return exchange;
    }

    const qcx::molecule::Molecule* _molecule = nullptr;
    const qcx::basisset::BasisSet* _basisSet = nullptr;
    ResponseCoulomb _coulomb = ResponseCoulomb::kDirect;
    ResponseExchange _exchange = ResponseExchange::kDirect;
    const integrals::RiJkFockBuilder* _sharedRiJ = nullptr;
    integrals::SnkOptions _snk;
    std::size_t _numBasis = 0;
    bool _coulombFromFull = false;
    std::optional<integrals::DirectJkFockBuilder> _direct;
    std::optional<integrals::DirectJkFockBuilder> _link;
    std::optional<integrals::RiJkFockBuilder> _ownRiJ;
    std::optional<integrals::RiFullFockBuilder> _riFull;
    std::optional<integrals::QfmmJBuilder> _qfmm;
    std::optional<integrals::SnkGrid> _snkGrid;
    mutable ResponseBuilderWork _work;
};

} // namespace

std::string_view ToString(ResponseCoulomb family) noexcept {
    switch (family)
    {
    case ResponseCoulomb::kDirect:
        return "direct";
    case ResponseCoulomb::kRiJ:
        return "ri_j";
    case ResponseCoulomb::kQfmm:
        return "qfmm";
    }

    return "unknown";
}

std::string_view ToString(ResponseExchange family) noexcept {
    switch (family)
    {
    case ResponseExchange::kDirect:
        return "direct";
    case ResponseExchange::kLink:
        return "link";
    case ResponseExchange::kRiK:
        return "ri_k";
    case ResponseExchange::kSnK:
        return "sn_k";
    }

    return "unknown";
}

qcx::Result<std::shared_ptr<const ResponseBuilder>> CreateResponseBuilder(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const ResponseBuilderOptions& options) {
    std::size_t numBasis = 0;

    for (const qcx::molecule::Atom& atom : molecule.Atoms())
    {
        const qcx::basisset::ElementBasis* element = basisSet.Find(atom.atomicNumber);

        if (element == nullptr)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "response builder: the basis set has no shells for element " +
                               std::to_string(atom.atomicNumber)});
        }

        for (const qcx::basisset::Shell& shell : element->shells)
        {
            const auto l = static_cast<std::size_t>(shell.angularMomentum);
            const std::size_t components = shell.isSpherical ? 2 * l + 1 : (l + 1) * (l + 2) / 2;
            numBasis += components * shell.coefficients.size();
        }
    }

    auto builder = std::make_shared<ComposedResponseBuilder>(molecule, basisSet, options, numBasis);
    auto prepared = builder->Prepare(options);

    if (!prepared.has_value())
    {
        return std::unexpected(prepared.error());
    }

    return std::shared_ptr<const ResponseBuilder>(std::move(builder));
}

} // namespace qcx::response
