// The RI exchange gradient at fixed density (ri_exchange_gradient.hpp).
//
// E_K = 1/2 sum_PQ (M^-1)_PQ tr(I^P D I^Q D). With C = I M^-1 (column P is
// the fitted coefficient matrix C^P), Y^P = D C^P D and W = C^T Y,
//
//   dE_K = sum_P tr(I^P' Y^P) - 1/2 sum_PQ M'_PQ W_PQ.
//
// The values and the derivatives come from the two-electron derivative tier on
// the phantom-s representation (internal/ri_derivative.hpp), the one the RI
// Coulomb gradient uses, so the two RI terms of one gradient are evaluated by
// one kernel. [Weigend2002] [Helgaker2000]

#include "qcx/integrals/ri_exchange_gradient.hpp"

#include "internal/md_batch.hpp"
#include "internal/md_eri_derivative.hpp"
#include "internal/ri_derivative.hpp"
#include "qcx/integrals/eri_block_layout.hpp"
#include "qcx/integrals/limits.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/ri_engine.hpp"
#include "qcx/integrals/shell_pairs.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <cstddef>
#include <initializer_list>
#include <span>
#include <string>
#include <vector>

namespace qcx::integrals {

namespace {

using qcx::integrals::internal::MdEriDerivativeQuartet;
using qcx::integrals::internal::MdEriDerivativeScratch;
using qcx::integrals::internal::MdShellInput;

/// The basis set's shell pairs, checked against the engine's cap.
/// \param molecule The molecule.
/// \param basisSet The basis set.
/// \returns The pair list, or an Error.
qcx::Result<ShellPairList> CheckedPairs(const qcx::molecule::Molecule& molecule,
                                        const qcx::basisset::BasisSet& basisSet) {
    auto pairList = BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    for (const ShellInfo& shell : pairList->shells)
    {
        if (!SupportsL(shell.angularMomentum))
        {
            return std::unexpected(
                qcx::Refuse(refusal::kShellAngularMomentumCap,
                            "shell angular momentum exceeds kMaxEngineL of this build"));
        }
    }

    return pairList;
}

/// The distinct atoms of a set, three axes each, ascending.
/// \param atoms The atoms (repeats allowed).
/// \returns The flat coordinates.
std::vector<std::size_t> CoordinatesOf(std::initializer_list<std::size_t> atoms) {
    std::vector<std::size_t> distinct(atoms);
    std::sort(distinct.begin(), distinct.end());
    distinct.erase(std::unique(distinct.begin(), distinct.end()), distinct.end());
    std::vector<std::size_t> coordinates;
    coordinates.reserve(3 * distinct.size());

    for (const std::size_t atom : distinct)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            coordinates.push_back(3 * atom + axis);
        }
    }

    return coordinates;
}

} // namespace

qcx::Result<RiExchangeGradient> ComputeRiExchangeGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::basisset::BasisSet& auxBasisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    const RiExchangeGradientOptions& options) {
    auto pairList = CheckedPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    auto auxPairList = CheckedPairs(molecule, auxBasisSet);

    if (!auxPairList.has_value())
    {
        return std::unexpected(auxPairList.error());
    }

    const std::size_t n = pairList->functionCount;
    const std::size_t nAux = auxPairList->functionCount;
    const std::size_t nAtoms = molecule.AtomCount();

    if (density.Shape()[0] != n || density.Shape()[1] != n)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the density matrix is not nBasis x nBasis for this basis set"});
    }

    RiExchangeGradient result;
    result.gradient = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * nAtoms));
    result.tensorTerm = result.gradient;
    result.metricTerm = result.gradient;
    result.counts.orbitalPairs = pairList->pairs.size();
    result.counts.auxShells = auxPairList->shells.size();

    if (n == 0 || nAux == 0)
    {
        return result;
    }

    const std::size_t denseBytes = 2 * n * n * nAux * sizeof(double);

    if (denseBytes > options.maxDenseBytes)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kOutOfMemory,
                       "the RI exchange gradient needs " + std::to_string(denseBytes) +
                           " bytes for its two n^2 x nAux arrays, above the cap of " +
                           std::to_string(options.maxDenseBytes)});
    }

    result.counts.denseBytes = denseBytes;

    auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    auto auxShells = internal::FlattenShells(molecule, auxBasisSet, *auxPairList);

    if (!auxShells.has_value())
    {
        return std::unexpected(auxShells.error());
    }

    std::vector<MdShellInput> phantoms;
    phantoms.reserve(auxShells->size());

    for (const MdShellInput& shell : *auxShells)
    {
        phantoms.push_back(internal::PhantomShell({shell.cx, shell.cy, shell.cz}));
    }

    // The energy path's metric and its floored inverse, as one operator.
    RiEngineOptions engineOptions;
    engineOptions.accuracy = options.accuracy;
    engineOptions.metricFloorEpsilon = options.metricFloorEpsilon;
    auto metric = BuildBlockedAuxMetric(molecule, auxBasisSet, engineOptions);

    if (!metric.has_value())
    {
        return std::unexpected(metric.error());
    }

    internal::FlooredMetricInverse inverse;
    auto factored = inverse.Init(*metric, options.metricFloorEpsilon);

    if (!factored.has_value())
    {
        return std::unexpected(factored.error());
    }

    const Eigen::MatrixXd metricInverse = inverse.eigenvectors *
                                          inverse.inverseEigenvalues.asDiagonal() *
                                          inverse.eigenvectors.transpose();

    Eigen::MatrixXd densityMatrix(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (std::size_t u = 0; u < n; ++u)
    {
        for (std::size_t v = 0; v < n; ++v)
        {
            densityMatrix(static_cast<Eigen::Index>(u), static_cast<Eigen::Index>(v)) =
                density(u, v);
        }
    }

    // I: rows u*n + v, columns P, both orientations of every canonical pair.
    const auto rows = static_cast<Eigen::Index>(n * n);
    Eigen::MatrixXd tensor = Eigen::MatrixXd::Zero(rows, static_cast<Eigen::Index>(nAux));
    MdEriDerivativeScratch scratch;
    std::vector<double> block;

    for (const ShellPairIndex& pair : pairList->pairs)
    {
        const ShellInfo& braInfo = pairList->shells[pair.i];
        const ShellInfo& ketInfo = pairList->shells[pair.j];
        const std::size_t nI = ShellFunctionCount(braInfo);
        const std::size_t nJ = ShellFunctionCount(ketInfo);

        for (std::size_t auxShell = 0; auxShell < auxShells->size(); ++auxShell)
        {
            const ShellInfo& auxInfo = auxPairList->shells[auxShell];
            const std::size_t nK = ShellFunctionCount(auxInfo);
            MdEriDerivativeQuartet quartet =
                internal::TaskQuartet(*shells, pair, *auxShells, phantoms, auxShell);
            quartet.atoms = {
                braInfo.atomIndex, ketInfo.atomIndex, auxInfo.atomIndex, auxInfo.atomIndex};
            block.assign(nI * nJ * nK, 0.0);
            internal::BuildEriQuartetValue(quartet, 1, block, scratch);
            ++result.counts.tensorTasks;

            for (std::size_t fa = 0; fa < nI; ++fa)
            {
                for (std::size_t fb = 0; fb < nJ; ++fb)
                {
                    const std::size_t u = braInfo.functionOffset + fa;
                    const std::size_t v = ketInfo.functionOffset + fb;

                    for (std::size_t fp = 0; fp < nK; ++fp)
                    {
                        const double value = block[EriBlockIndex(fa, fb, fp, 0, nI, nJ, nK, 1)];
                        const auto column = static_cast<Eigen::Index>(auxInfo.functionOffset + fp);
                        tensor(static_cast<Eigen::Index>(u * n + v), column) = value;
                        tensor(static_cast<Eigen::Index>(v * n + u), column) = value;
                    }
                }
            }
        }
    }

    // C = I M^-1, then Y^P = D C^P D per auxiliary function.
    const Eigen::MatrixXd coefficients = tensor * metricInverse;
    Eigen::MatrixXd weighted(rows, static_cast<Eigen::Index>(nAux));
    const auto side = static_cast<Eigen::Index>(n);

    for (Eigen::Index p = 0; p < static_cast<Eigen::Index>(nAux); ++p)
    {
        const Eigen::Map<const Eigen::MatrixXd> fitted(coefficients.col(p).data(), side, side);
        Eigen::Map<Eigen::MatrixXd> target(weighted.col(p).data(), side, side);
        target.noalias() = densityMatrix * fitted * densityMatrix;
    }

    result.energy = 0.5 * tensor.cwiseProduct(weighted).sum();
    const Eigen::MatrixXd pairWeights = coefficients.transpose() * weighted;

    // The three-index term: every canonical task whose shells do not all sit
    // on one atom (a one-centre task is translation-invariant: its derivative
    // is exactly zero).
    for (const ShellPairIndex& pair : pairList->pairs)
    {
        const ShellInfo& braInfo = pairList->shells[pair.i];
        const ShellInfo& ketInfo = pairList->shells[pair.j];
        const std::size_t nI = ShellFunctionCount(braInfo);
        const std::size_t nJ = ShellFunctionCount(ketInfo);
        const double pairFactor = static_cast<double>(internal::PairMultiplicity(pair));

        for (std::size_t auxShell = 0; auxShell < auxShells->size(); ++auxShell)
        {
            const ShellInfo& auxInfo = auxPairList->shells[auxShell];

            if (braInfo.atomIndex == ketInfo.atomIndex && ketInfo.atomIndex == auxInfo.atomIndex)
            {
                continue;
            }

            const std::size_t nK = ShellFunctionCount(auxInfo);
            MdEriDerivativeQuartet quartet =
                internal::TaskQuartet(*shells, pair, *auxShells, phantoms, auxShell);
            quartet.atoms = {
                braInfo.atomIndex, ketInfo.atomIndex, auxInfo.atomIndex, auxInfo.atomIndex};
            const std::vector<std::size_t> coordinates =
                CoordinatesOf({braInfo.atomIndex, ketInfo.atomIndex, auxInfo.atomIndex});
            const std::size_t elements = nI * nJ * nK;
            block.assign(coordinates.size() * elements, 0.0);
            auto differentiated = internal::BuildEriQuartetDerivative(
                quartet, 1, coordinates, block, scratch, nAtoms);

            if (!differentiated.has_value())
            {
                return std::unexpected(differentiated.error());
            }

            ++result.counts.tensorDerivativeTasks;

            for (std::size_t t = 0; t < coordinates.size(); ++t)
            {
                const double* tuple = block.data() + t * elements;
                double sum = 0.0;

                for (std::size_t fa = 0; fa < nI; ++fa)
                {
                    for (std::size_t fb = 0; fb < nJ; ++fb)
                    {
                        const std::size_t row =
                            (braInfo.functionOffset + fa) * n + ketInfo.functionOffset + fb;

                        for (std::size_t fp = 0; fp < nK; ++fp)
                        {
                            sum += tuple[EriBlockIndex(fa, fb, fp, 0, nI, nJ, nK, 1)] *
                                   weighted(static_cast<Eigen::Index>(row),
                                            static_cast<Eigen::Index>(auxInfo.functionOffset + fp));
                        }
                    }
                }

                result.tensorTerm(static_cast<Eigen::Index>(coordinates[t])) += pairFactor * sum;
            }
        }
    }

    // The metric term: every two-centre auxiliary pair, both orientations of
    // an off-diagonal one.
    for (const ShellPairIndex& pair : auxPairList->pairs)
    {
        const ShellInfo& braInfo = auxPairList->shells[pair.i];
        const ShellInfo& ketInfo = auxPairList->shells[pair.j];

        if (braInfo.atomIndex == ketInfo.atomIndex)
        {
            continue;
        }

        const std::size_t nI = ShellFunctionCount(braInfo);
        const std::size_t nJ = ShellFunctionCount(ketInfo);
        MdEriDerivativeQuartet quartet;
        quartet.shells = {
            &phantoms[pair.i], &(*auxShells)[pair.i], &phantoms[pair.j], &(*auxShells)[pair.j]};
        quartet.atoms = {
            braInfo.atomIndex, braInfo.atomIndex, ketInfo.atomIndex, ketInfo.atomIndex};
        const std::vector<std::size_t> coordinates =
            CoordinatesOf({braInfo.atomIndex, ketInfo.atomIndex});
        const std::size_t elements = nI * nJ;
        block.assign(coordinates.size() * elements, 0.0);
        auto differentiated =
            internal::BuildEriQuartetDerivative(quartet, 1, coordinates, block, scratch, nAtoms);

        if (!differentiated.has_value())
        {
            return std::unexpected(differentiated.error());
        }

        ++result.counts.metricDerivativePairs;
        const double pairFactor = pair.i == pair.j ? 1.0 : 2.0;

        for (std::size_t t = 0; t < coordinates.size(); ++t)
        {
            const double* tuple = block.data() + t * elements;
            double sum = 0.0;

            for (std::size_t fp = 0; fp < nI; ++fp)
            {
                for (std::size_t fq = 0; fq < nJ; ++fq)
                {
                    sum += tuple[EriBlockIndex(0, fp, 0, fq, 1, nI, 1, nJ)] *
                           pairWeights(static_cast<Eigen::Index>(braInfo.functionOffset + fp),
                                       static_cast<Eigen::Index>(ketInfo.functionOffset + fq));
                }
            }

            result.metricTerm(static_cast<Eigen::Index>(coordinates[t])) -= 0.5 * pairFactor * sum;
        }
    }

    result.gradient = result.tensorTerm;
    result.gradient += result.metricTerm;
    return result;
}

} // namespace qcx::integrals
