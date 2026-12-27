// SpinFockResponse: the one place a pair of spin-density directions becomes a
// pair of spin Fock responses (Coulomb on the total density, exact exchange
// per spin, and the spin-resolved XC kernel).

#include "spin_fock_response.hpp"

#include "qcx/grid/xc_kernel_many.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"
#include "qcx/properties/refusals.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>
#include <vector>

namespace qcx::properties::internal {
namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

// The most requests one BuildJkMany call takes: the builder's request cap.
inline constexpr std::size_t kMaxRequestsPerBuild = 32;

qcx::Result<CpuTensor2> MatrixTensor(const Eigen::MatrixXd& matrix) {
    auto tensor = CpuTensor2::Create(
        {static_cast<std::size_t>(matrix.rows()), static_cast<std::size_t>(matrix.cols())});

    if (!tensor.has_value())
    {
        return std::unexpected(tensor.error());
    }

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index column = 0; column < matrix.cols(); ++column)
        {
            (*tensor)(static_cast<std::size_t>(row), static_cast<std::size_t>(column)) =
                matrix(row, column);
        }
    }

    tensor->MarkHostDirty();
    return std::move(*tensor);
}

Eigen::MatrixXd MatrixOf(const CpuTensor2& tensor) {
    const std::size_t rows = tensor.Shape()[0];
    const std::size_t columns = tensor.Shape()[1];
    Eigen::MatrixXd matrix =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(columns));

    for (std::size_t row = 0; row < rows; ++row)
    {
        for (std::size_t column = 0; column < columns; ++column)
        {
            matrix(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(column)) =
                tensor(row, column);
        }
    }

    return matrix;
}

} // namespace

qcx::Result<SpinFockResponse> SpinFockResponse::Create(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::size_t numBasis,
    const qcx::response::ExactExchangeSplit& exchange,
    const qcx::grid::XcKernelMany* kernel,
    const qcx::integrals::FockBuildOptions& buildOptions) {
    if (!(exchange.fullRange >= 0.0 && exchange.fullRange <= 1.0))
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "spin Fock response: the exact-exchange fraction must "
                                          "be in [0, 1]"});
    }

    SpinFockResponse response;
    response._exchange = exchange;
    response._kernel = kernel;

    if (exchange.longRange != 0.0)
    {
        std::vector<qcx::integrals::KernelTerm> terms;

        if (exchange.fullRange != 0.0)
        {
            terms.push_back(qcx::integrals::KernelTerm{
                qcx::integrals::KernelKind::kCoulomb, exchange.fullRange, 0.0});
        }

        terms.push_back(qcx::integrals::KernelTerm{
            qcx::integrals::KernelKind::kErf, exchange.longRange, exchange.omega});
        auto created = qcx::integrals::TwoElectronKernel::Create(std::move(terms));

        if (!created.has_value())
        {
            return std::unexpected(
                qcx::WithContext(created.error(), "spin Fock response exact exchange: "));
        }

        response._exchangeKernel = std::move(*created);
    }

    const Eigen::Index basis = static_cast<Eigen::Index>(numBasis);

    auto zeroCore = MatrixTensor(Eigen::MatrixXd::Zero(basis, basis));

    if (!zeroCore.has_value())
    {
        return std::unexpected(zeroCore.error());
    }

    auto builder =
        qcx::integrals::DirectJkFockBuilder::Create(molecule, basisSet, *zeroCore, buildOptions);

    if (!builder.has_value())
    {
        return std::unexpected(builder.error());
    }

    response._builder = std::make_unique<qcx::integrals::DirectJkFockBuilder>(std::move(*builder));
    return response;
}

qcx::Result<std::pair<std::vector<Eigen::MatrixXd>, std::vector<Eigen::MatrixXd>>>
SpinFockResponse::Apply(std::size_t basis,
                        const std::vector<Eigen::MatrixXd>& alphaDirections,
                        const std::vector<Eigen::MatrixXd>& betaDirections) const {
    if (alphaDirections.size() != betaDirections.size())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "spin Fock response: one beta direction per alpha "
                                          "direction is required"});
    }

    const Eigen::Index dimension = static_cast<Eigen::Index>(basis);
    std::vector<Eigen::MatrixXd> resultAlpha(alphaDirections.size(),
                                             Eigen::MatrixXd::Zero(dimension, dimension));
    std::vector<Eigen::MatrixXd> resultBeta(alphaDirections.size(),
                                            Eigen::MatrixXd::Zero(dimension, dimension));

    if (alphaDirections.empty())
    {
        return std::make_pair(std::move(resultAlpha), std::move(resultBeta));
    }

    const bool weightedExchange = _exchangeKernel.has_value();
    const bool wantExchange = weightedExchange || _exchange.fullRange > 0.0;
    const std::size_t requestsPerTrial = wantExchange ? 3 : 1;
    const std::size_t trialsPerBuild =
        std::max<std::size_t>(1, kMaxRequestsPerBuild / requestsPerTrial);

    for (std::size_t start = 0; start < alphaDirections.size(); start += trialsPerBuild)
    {
        const std::size_t count = std::min(trialsPerBuild, alphaDirections.size() - start);
        std::vector<CpuTensor2> tensors;
        std::vector<qcx::integrals::JkRequest> requests;
        tensors.reserve(wantExchange ? 3 * count : count);

        for (std::size_t local = 0; local < count; ++local)
        {
            auto tensor =
                MatrixTensor(alphaDirections[start + local] + betaDirections[start + local]);

            if (!tensor.has_value())
            {
                return std::unexpected(tensor.error());
            }

            tensors.push_back(std::move(*tensor));
        }

        if (wantExchange)
        {
            const std::size_t alphaBase = tensors.size();

            for (std::size_t local = 0; local < count; ++local)
            {
                auto tensor = MatrixTensor(alphaDirections[start + local]);

                if (!tensor.has_value())
                {
                    return std::unexpected(tensor.error());
                }

                tensors.push_back(std::move(*tensor));
            }

            for (std::size_t local = 0; local < count; ++local)
            {
                auto tensor = MatrixTensor(betaDirections[start + local]);

                if (!tensor.has_value())
                {
                    return std::unexpected(tensor.error());
                }

                tensors.push_back(std::move(*tensor));
            }

            for (std::size_t local = 0; local < count; ++local)
            {
                requests.push_back(qcx::integrals::JkRequest{
                    &tensors[local], qcx::integrals::DensitySymmetry::kSymmetric, true, false});
                requests.push_back(
                    qcx::integrals::JkRequest{&tensors[alphaBase + local],
                                              qcx::integrals::DensitySymmetry::kSymmetric,
                                              false,
                                              true});
                requests.push_back(
                    qcx::integrals::JkRequest{&tensors[alphaBase + count + local],
                                              qcx::integrals::DensitySymmetry::kSymmetric,
                                              false,
                                              true});
            }
        } else
        {
            for (std::size_t local = 0; local < count; ++local)
            {
                requests.push_back(qcx::integrals::JkRequest{
                    &tensors[local], qcx::integrals::DensitySymmetry::kSymmetric, true, false});
            }
        }

        auto built =
            _builder->BuildJkMany(requests, weightedExchange ? &*_exchangeKernel : nullptr);

        if (!built.has_value())
        {
            return std::unexpected(built.error());
        }

        for (std::size_t local = 0; local < count; ++local)
        {
            if (wantExchange)
            {
                const std::size_t base = 3 * local;

                if (!built->matrices[base].coulomb.has_value() ||
                    !built->matrices[base + 1].exchange.has_value() ||
                    !built->matrices[base + 2].exchange.has_value())
                {
                    return std::unexpected(
                        qcx::Error{qcx::ErrorCode::kInternalError,
                                   "spin Fock response: the builder returned incomplete matrices"});
                }

                const Eigen::MatrixXd coulomb = MatrixOf(*built->matrices[base].coulomb);
                const double exchangeScale = weightedExchange ? 1.0 : _exchange.fullRange;
                resultAlpha[start + local] =
                    coulomb - exchangeScale * MatrixOf(*built->matrices[base + 1].exchange);
                resultBeta[start + local] =
                    coulomb - exchangeScale * MatrixOf(*built->matrices[base + 2].exchange);
            } else
            {
                if (!built->matrices[local].coulomb.has_value())
                {
                    return std::unexpected(
                        qcx::Error{qcx::ErrorCode::kInternalError,
                                   "spin Fock response: the builder returned no Coulomb matrix"});
                }

                const Eigen::MatrixXd coulomb = MatrixOf(*built->matrices[local].coulomb);
                resultAlpha[start + local] = coulomb;
                resultBeta[start + local] = coulomb;
            }
        }
    }

    if (_kernel != nullptr)
    {
        std::vector<qcx::grid::KernelTrial> trials(alphaDirections.size());

        for (std::size_t k = 0; k < alphaDirections.size(); ++k)
        {
            trials[k] = qcx::grid::KernelTrial{&alphaDirections[k], &betaDirections[k]};
        }

        std::vector<Eigen::MatrixXd> kernelAlpha(alphaDirections.size(),
                                                 Eigen::MatrixXd::Zero(dimension, dimension));
        std::vector<Eigen::MatrixXd> kernelBeta(alphaDirections.size(),
                                                Eigen::MatrixXd::Zero(dimension, dimension));
        auto applied = _kernel->ApplyMany(
            qcx::grid::KernelSpinPattern::kUnrestricted, trials, kernelAlpha, kernelBeta);

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }

        for (std::size_t k = 0; k < alphaDirections.size(); ++k)
        {
            resultAlpha[k] += kernelAlpha[k];
            resultBeta[k] += kernelBeta[k];
        }
    }

    return std::make_pair(std::move(resultAlpha), std::move(resultBeta));
}

} // namespace qcx::properties::internal
