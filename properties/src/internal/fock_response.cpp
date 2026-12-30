// FockResponse: the one place a spin-summed AO density direction becomes a
// Fock response (Coulomb, exact exchange and the restricted XC kernel).

#include "fock_response.hpp"

#include "qcx/grid/xc_kernel_many.hpp"
#include "qcx/integrals/jk_many.hpp"
#include "qcx/integrals/ri_engine.hpp"
#include "qcx/memory/tensor.hpp"
#include "qcx/molecule/molecule.hpp"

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

// The parameter order follows the public factory declaration.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
qcx::Result<FockResponse> FockResponse::Create(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::size_t numBasis,
    double exchangeFraction,
    const qcx::grid::XcKernelMany* kernel,
    const qcx::integrals::FockBuildOptions& buildOptions,
    const qcx::integrals::RiJkFockBuilder* fittedBuilder) {
    // NOLINTEND(bugprone-easily-swappable-parameters)
    FockResponse response;
    response._exchangeFraction = exchangeFraction;
    response._kernel = kernel;
    response._fittedBuilder = fittedBuilder;

    if (fittedBuilder != nullptr)
    {
        return response;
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

qcx::Result<std::vector<Eigen::MatrixXd>> FockResponse::Apply(
    std::size_t basis, const std::vector<Eigen::MatrixXd>& directions) const {
    std::vector<Eigen::MatrixXd> result(
        directions.size(),
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(basis), static_cast<Eigen::Index>(basis)));

    if (_fittedBuilder != nullptr)
    {
        std::vector<CpuTensor2> halfTensors;
        halfTensors.reserve(directions.size());

        for (const Eigen::MatrixXd& direction : directions)
        {
            auto tensor = MatrixTensor(0.5 * direction);

            if (!tensor.has_value())
            {
                return std::unexpected(tensor.error());
            }

            halfTensors.push_back(std::move(*tensor));
        }

        if (!halfTensors.empty())
        {
            // BuildCoulombMany takes the density as the Fock builder's
            // contraction does and returns 2 J_RI(input); the half direction
            // gives J_RI(D), the Coulomb response the direct path's J(D) is.
            auto coulomb = _fittedBuilder->BuildCoulombMany(halfTensors);

            if (!coulomb.has_value())
            {
                return std::unexpected(coulomb.error());
            }

            if (coulomb->size() != directions.size())
            {
                return std::unexpected(
                    qcx::Error{qcx::ErrorCode::kInternalError,
                               "fock response: the fitted builder returned the wrong Coulomb "
                               "matrix count"});
            }

            for (std::size_t k = 0; k < directions.size(); ++k)
            {
                result[k] = MatrixOf((*coulomb)[k]);
            }
        }

        if (_exchangeFraction != 0.0)
        {
            for (std::size_t start = 0; start < directions.size(); start += kMaxRequestsPerBuild)
            {
                const std::size_t count = std::min(kMaxRequestsPerBuild, directions.size() - start);
                std::vector<CpuTensor2> tensors;
                std::vector<qcx::integrals::JkRequest> requests;
                tensors.reserve(count);
                requests.reserve(count);

                for (std::size_t k = 0; k < count; ++k)
                {
                    auto tensor = MatrixTensor(directions[start + k]);

                    if (!tensor.has_value())
                    {
                        return std::unexpected(tensor.error());
                    }

                    tensors.push_back(std::move(*tensor));
                }

                for (std::size_t k = 0; k < count; ++k)
                {
                    requests.push_back(qcx::integrals::JkRequest{
                        &tensors[k], qcx::integrals::DensitySymmetry::kSymmetric, false, true});
                }

                auto built = _fittedBuilder->BuildExchangeMany(requests);

                if (!built.has_value())
                {
                    return std::unexpected(built.error());
                }

                for (std::size_t k = 0; k < count; ++k)
                {
                    if (!built->matrices[k].exchange.has_value())
                    {
                        return std::unexpected(
                            qcx::Error{qcx::ErrorCode::kInternalError,
                                       "fock response: the fitted builder returned no exchange "
                                       "matrix"});
                    }

                    result[start + k] -=
                        0.5 * _exchangeFraction * MatrixOf(*built->matrices[k].exchange);
                }
            }
        }
    } else
    {
        for (std::size_t start = 0; start < directions.size(); start += kMaxRequestsPerBuild)
        {
            const std::size_t count = std::min(kMaxRequestsPerBuild, directions.size() - start);
            std::vector<CpuTensor2> tensors;
            std::vector<qcx::integrals::JkRequest> requests;
            tensors.reserve(count);
            requests.reserve(count);

            for (std::size_t k = 0; k < count; ++k)
            {
                auto tensor = MatrixTensor(directions[start + k]);

                if (!tensor.has_value())
                {
                    return std::unexpected(tensor.error());
                }

                tensors.push_back(std::move(*tensor));
            }

            for (std::size_t k = 0; k < count; ++k)
            {
                requests.push_back(
                    qcx::integrals::JkRequest{&tensors[k],
                                              qcx::integrals::DensitySymmetry::kSymmetric,
                                              true,
                                              _exchangeFraction != 0.0});
            }

            auto built = _builder->BuildJkMany(requests);

            if (!built.has_value())
            {
                return std::unexpected(built.error());
            }

            for (std::size_t k = 0; k < count; ++k)
            {
                Eigen::MatrixXd response = MatrixOf(*built->matrices[k].coulomb);

                if (_exchangeFraction != 0.0)
                {
                    response -= 0.5 * _exchangeFraction * MatrixOf(*built->matrices[k].exchange);
                }

                result[start + k] = std::move(response);
            }
        }
    }

    if (_kernel != nullptr)
    {
        std::vector<Eigen::MatrixXd> trialsData(directions.size());
        std::vector<qcx::grid::KernelTrial> trials(directions.size());

        for (std::size_t k = 0; k < directions.size(); ++k)
        {
            trialsData[k] = 0.5 * directions[k];
            trials[k] = qcx::grid::KernelTrial{&trialsData[k], nullptr};
        }

        std::vector<Eigen::MatrixXd> kernelOutput(
            directions.size(),
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(basis),
                                  static_cast<Eigen::Index>(basis)));
        std::vector<Eigen::MatrixXd> noBeta;
        auto applied = _kernel->ApplyMany(
            qcx::grid::KernelSpinPattern::kSinglet, trials, kernelOutput, noBeta);

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }

        for (std::size_t k = 0; k < directions.size(); ++k)
        {
            result[k] += 0.5 * kernelOutput[k];
        }
    }

    return result;
}

} // namespace qcx::properties::internal
