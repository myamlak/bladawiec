// Semi-numerical exchange (sn-K / COSX) on a fixed quadrature point set.
// The equations are derived from the energy
// quadratic form): with X_gm = chi_m(r_g), S_num = X^T W X, the symmetric
// overlap fit is Y = X Q_s, Q_s = (I + S_num^{-1} S)/2; F = Y D,
// G_g = A(g) F_g and K_sn(D) = Y^T W G. The potential A(g) is the
// nuclear-attraction operator with a unit point charge at r_g, whose block
// carries the nuclear-attraction sign -A_ns, so the contraction negates it.
#include "qcx/integrals/snk_exchange.hpp"

#include "internal/footprint.hpp"
#include "internal/md_batch.hpp"
#include "internal/md_defs.hpp"
#include "internal/md_derivative.hpp"
#include "internal/md_one_electron.hpp"
#include "qcx/grid/ao_evaluator.hpp"
#include "qcx/grid/shell_screening.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/shell_pairs.hpp"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <numbers>
#include <string>
#include <utility>
#include <vector>

namespace qcx::integrals {
namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

constexpr std::size_t kPairPrepChunkBytes = internal::kPairChunkBytes;

std::size_t NextPairChunk(const qcx::molecule::Molecule& molecule,
                          const qcx::basisset::BasisSet& basisSet,
                          const ShellPairList& pairList,
                          std::size_t start,
                          std::vector<std::size_t>& chunkPairs) {
    chunkPairs.clear();
    std::size_t chunkPayloadBytes = 0;
    std::size_t end = start;

    while (end < pairList.pairs.size())
    {
        const std::size_t payload =
            internal::ChunkPairPayloadBytes(molecule, basisSet, pairList, end);

        if (end > start && chunkPayloadBytes + payload > kPairPrepChunkBytes)
        {
            break;
        }

        chunkPayloadBytes += payload;
        chunkPairs.push_back(end);
        ++end;
    }

    return end;
}

qcx::Result<Eigen::MatrixXd> TensorToDense(const CpuTensor2& tensor, std::size_t n) {
    if (tensor.Shape()[0] != n || tensor.Shape()[1] != n)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "density must be n x n with n the AO count"});
    }

    Eigen::MatrixXd matrix(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            matrix(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) = tensor(i, j);
        }
    }

    return matrix;
}

// The symmetric overlap fit: Q_s = (I + Q)/2 with Q = S_num^{-1} S. The
// smallest eigenvalue of S^{-1/2} S_num S^{-1/2} is the fit metric; a grid
// too coarse for the first-order fit drives it below the floor.
qcx::Result<Eigen::MatrixXd> SymmetricOverlapFit(const Eigen::MatrixXd& overlaps,
                                                 const Eigen::MatrixXd& x,
                                                 const Eigen::VectorXd& weights,
                                                 SnkExchangeStats* statsOut,
                                                 double* maxAbsDeviationOut) {
    const Eigen::Index n = overlaps.rows();
    const Eigen::MatrixXd weighted = x.transpose() * weights.asDiagonal() * x;
    const Eigen::MatrixXd sNum = 0.5 * (weighted + weighted.transpose());

    // The fit metric first: a grid whose numerical overlap is too far from
    // the analytic one is refused before the fit can amplify its error, and
    // before LLT can merely report a non-positive matrix without saying why.
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> overlapSolver(overlaps);

    if (overlapSolver.info() != Eigen::Success)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "sn-K symmetric overlap fit: the analytic overlap eigendecomposition failed"});
    }

    const Eigen::VectorXd eigenvalues = overlapSolver.eigenvalues();
    const Eigen::MatrixXd vectors = overlapSolver.eigenvectors();
    Eigen::MatrixXd inverseSqrt = Eigen::MatrixXd::Zero(n, n);

    for (Eigen::Index a = 0; a < n; ++a)
    {
        if (eigenvalues(a) > 0.0)
        {
            inverseSqrt += vectors.col(a) * vectors.col(a).transpose() / std::sqrt(eigenvalues(a));
        }
    }

    const Eigen::MatrixXd metric = inverseSqrt * sNum * inverseSqrt;
    const Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd> metricSolver(metric);

    if (metricSolver.info() != Eigen::Success)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "sn-K symmetric overlap fit: the fit-metric eigendecomposition failed"});
    }

    const double minEigenvalue = metricSolver.eigenvalues().minCoeff();

    if (statsOut != nullptr)
    {
        statsOut->fitMetricMinEigenvalue = minEigenvalue;
    }

    if (!(minEigenvalue >= kSnkFitMetricFloor))
    {
        return std::unexpected(qcx::Refuse(
            refusal::kSnkGridTooCoarse,
            "sn-K overlap-fit metric: the smallest eigenvalue is " + std::to_string(minEigenvalue) +
                ", below the floor " + std::to_string(kSnkFitMetricFloor) +
                "; the grid is too coarse for the first-order fit. Choose a finer snk.level or "
                "switch the fit off"));
    }

    const Eigen::LLT<Eigen::MatrixXd> factor(sNum);

    if (factor.info() != Eigen::Success)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "sn-K symmetric overlap fit: the numerical overlap matrix is not positive definite "
            "on this grid"});
    }

    const Eigen::MatrixXd q = factor.solve(overlaps);
    const Eigen::MatrixXd qs = 0.5 * (Eigen::MatrixXd::Identity(n, n) + q);

    *maxAbsDeviationOut = (qs - Eigen::MatrixXd::Identity(n, n)).cwiseAbs().maxCoeff();
    return qs;
}

// A conservative L1 bound on the unit-sphere magnitude of any real solid
// harmonic of order l in the evaluator's Schlegel normalization.  The
// tabulated Racah rows are scaled by sqrt(4 pi / (2l + 1)) exactly as the
// grid module's evaluator rows are.
double SolidHarmonicUnitBound(int angularMomentum) {
    if (angularMomentum == 0)
    {
        return 1.0;
    }

    int cartesianCount = (angularMomentum + 1) * (angularMomentum + 2) / 2;
    double largestRow = 0.0;

    for (int m = 0; m < 2 * angularMomentum + 1; ++m)
    {
        double rowSum = 0.0;

        for (int c = 0; c < cartesianCount; ++c)
        {
            rowSum += std::abs(internal::kSolidHarmonicG[angularMomentum][m][c]);
        }

        largestRow = std::max(largestRow, rowSum);
    }

    return std::sqrt(4.0 * std::numbers::pi / static_cast<double>(2 * angularMomentum + 1)) *
           largestRow;
}

// The grid module's radial normalization for one spherical primitive.
double EvaluatorRadialNormalization(int angularMomentum, double exponent) {
    if (angularMomentum == 0)
    {
        return std::pow(2.0 * exponent / std::numbers::pi, 0.75);
    }

    double doubleFactorial = 1.0;

    for (int k = 3; k <= 2 * angularMomentum - 1; k += 2)
    {
        doubleFactorial *= static_cast<double>(k);
    }

    return std::pow(2.0, angularMomentum + 1.25) *
           std::pow(exponent, 0.5 * angularMomentum + 0.75) /
           std::sqrt(2.0 * std::pow(std::numbers::pi, 1.5) * doubleFactorial);
}

// An upper bound on the value any function of one basis shell can take at
// any point, times the envelope decay beyond its radial maximum.  The shell
// list order matches BuildShellEnvelopes and the evaluator's shell ranges.
qcx::Result<std::vector<double>> ShellAmplitudeBounds(const qcx::molecule::Molecule& molecule,
                                                      const qcx::basisset::BasisSet& basisSet) {
    std::vector<double> bounds;

    for (std::size_t atomIndex = 0; atomIndex < molecule.AtomCount(); ++atomIndex)
    {
        const qcx::molecule::Atom& atom = molecule.Atoms()[atomIndex];
        const qcx::basisset::ElementBasis* element = basisSet.Find(atom.atomicNumber);

        if (element == nullptr)
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "sn-K screening: no basis entry for " + atom.symbol});
        }

        for (const qcx::basisset::Shell& shell : element->shells)
        {
            double minExponent = shell.exponents.empty() ? 0.0 : shell.exponents[0];

            for (const double exponent : shell.exponents)
            {
                minExponent = std::min(minExponent, exponent);
            }

            if (!(minExponent > 0.0))
            {
                return std::unexpected(
                    qcx::Error{qcx::ErrorCode::kInvalidArgument,
                               "sn-K screening: shell has no positive exponent"});
            }

            const int l = shell.angularMomentum;
            const double radialMax =
                l == 0 ? 1.0
                       : std::pow(std::sqrt(static_cast<double>(l) / (2.0 * minExponent)), l) *
                             std::exp(-0.5 * static_cast<double>(l));
            const double harmonicBound = shell.isSpherical ? SolidHarmonicUnitBound(l) : 1.0;
            double largestContraction = 0.0;

            for (const std::vector<double>& coefficients : shell.coefficients)
            {
                double sum = 0.0;

                for (std::size_t p = 0; p < shell.exponents.size(); ++p)
                {
                    const double normalization =
                        shell.isSpherical
                            ? EvaluatorRadialNormalization(l, shell.exponents[p])
                            : std::pow(2.0 * shell.exponents[p] / std::numbers::pi, 0.75);
                    sum += std::abs(coefficients[p]) * normalization;
                }

                largestContraction = std::max(largestContraction, sum);
            }

            bounds.push_back(harmonicBound * largestContraction * radialMax);
        }
    }

    return bounds;
}

} // namespace

qcx::Result<SnkExchangeStats> CountSnkPotentialBlocks(const qcx::molecule::Molecule& molecule,
                                                      const qcx::basisset::BasisSet& basisSet,
                                                      const CpuTensor2& density,
                                                      const SnkGrid& grid,
                                                      const SnkOptions& options) {
    if (grid.points.size() != grid.weights.size())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "sn-K grid: points and weights must have equal size"});
    }

    if (!grid.pointAtoms.empty() && grid.pointAtoms.size() != grid.points.size())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "sn-K grid: pointAtoms must be empty or one atom index per point"});
    }

    if (!(options.trimWeight >= 0.0) || !std::isfinite(options.trimWeight) ||
        !(options.aoThreshold >= 0.0) || !std::isfinite(options.aoThreshold) ||
        !(options.densityThreshold >= 0.0) || !std::isfinite(options.densityThreshold))
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "sn-K options: trimWeight and the screening thresholds must be finite and >= 0"});
    }

    auto pairList = BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    const std::size_t nShells = pairList->shells.size();
    auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    const std::size_t n = pairList->functionCount;

    if (density.Shape()[0] != n || density.Shape()[1] != n)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "density must be n x n with n the AO count"});
    }

    auto evaluator = qcx::grid::AoEvaluator::Create(molecule, basisSet);

    if (!evaluator.has_value())
    {
        return std::unexpected(evaluator.error());
    }

    auto envelopes = qcx::grid::BuildShellEnvelopes(molecule, basisSet, evaluator->ShellRanges());

    if (!envelopes.has_value())
    {
        return std::unexpected(envelopes.error());
    }

    auto amplitudeBounds = ShellAmplitudeBounds(molecule, basisSet);

    if (!amplitudeBounds.has_value())
    {
        return std::unexpected(amplitudeBounds.error());
    }

    if (envelopes->size() != nShells || amplitudeBounds->size() != nShells)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "sn-K screening: shell metadata does not match the shell-pair list"});
    }

    std::vector<std::size_t> shellOfFunction(n, 0);
    std::vector<std::size_t> shellOffset(nShells, 0);
    std::vector<std::size_t> shellFunctions(nShells, 0);

    for (std::size_t s = 0; s < nShells; ++s)
    {
        shellOffset[s] = pairList->shells[s].functionOffset;
        shellFunctions[s] = ShellFunctionCount(pairList->shells[s]);

        for (std::size_t f = 0; f < shellFunctions[s]; ++f)
        {
            shellOfFunction[shellOffset[s] + f] = s;
        }
    }

    // The overlap-pair list: shell pairs whose analytic overlap has an
    // element above the pair threshold; deg[s] counts s's overlapping shells
    // including itself (the ordered (n, s) work of one active shell s).
    auto overlapTensor = BuildOverlapMatrix(molecule, basisSet);

    if (!overlapTensor.has_value())
    {
        return std::unexpected(overlapTensor.error());
    }

    constexpr double kPairOverlapThreshold = 1e-10;
    std::vector<unsigned char> overlapPair(nShells * nShells, 0);

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            if (std::abs((*overlapTensor)(i, j)) > kPairOverlapThreshold)
            {
                const std::size_t si = shellOfFunction[i];
                const std::size_t sj = shellOfFunction[j];
                overlapPair[si * nShells + sj] = 1;
                overlapPair[sj * nShells + si] = 1;
            }
        }
    }

    std::vector<std::size_t> overlapDegree(nShells, 0);
    std::size_t totalDegree = 0;

    for (std::size_t s = 0; s < nShells; ++s)
    {
        for (std::size_t t = 0; t < nShells; ++t)
        {
            overlapDegree[s] += overlapPair[s * nShells + t];
        }

        totalDegree += overlapDegree[s];
    }

    Eigen::MatrixXd pShellMax = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nShells),
                                                      static_cast<Eigen::Index>(nShells));

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            const double value = std::abs(density(i, j));
            const std::size_t si = shellOfFunction[i];
            const std::size_t sj = shellOfFunction[j];
            pShellMax(static_cast<Eigen::Index>(si), static_cast<Eigen::Index>(sj)) = std::max(
                pShellMax(static_cast<Eigen::Index>(si), static_cast<Eigen::Index>(sj)), value);
        }
    }

    struct DensityNeighbor {
        std::size_t shell = 0;
        double value = 0.0;
    };

    std::vector<std::vector<DensityNeighbor>> densityNeighbors(nShells);

    if (options.densityThreshold > 0.0)
    {
        for (std::size_t l = 0; l < nShells; ++l)
        {
            auto& row = densityNeighbors[l];
            row.reserve(nShells);

            for (std::size_t s = 0; s < nShells; ++s)
            {
                const double value =
                    pShellMax(static_cast<Eigen::Index>(l), static_cast<Eigen::Index>(s));

                if (value > 0.0 && value * (*amplitudeBounds)[l] > options.densityThreshold)
                {
                    row.push_back(DensityNeighbor{s, value});
                }
            }

            std::sort(
                row.begin(), row.end(), [](const DensityNeighbor& a, const DensityNeighbor& b) {
                    return a.value > b.value;
                });
        }
    }

    std::vector<double> cutoffSquared(nShells, -1.0);

    if (options.aoThreshold > 0.0)
    {
        for (std::size_t s = 0; s < nShells; ++s)
        {
            if (!((*amplitudeBounds)[s] > options.aoThreshold))
            {
                continue;
            }

            const double radius = (*envelopes)[s].extentRadius +
                                  std::sqrt(std::log((*amplitudeBounds)[s] / options.aoThreshold) /
                                            (*envelopes)[s].minExponent);
            cutoffSquared[s] = radius * radius;
        }
    }

    SnkExchangeStats stats;
    stats.gridPoints = grid.points.size();
    std::vector<std::array<double, 3>> keptPoints;
    std::vector<std::size_t> keptIndices;
    keptPoints.reserve(grid.points.size());
    keptIndices.reserve(grid.points.size());

    for (std::size_t p = 0; p < grid.points.size(); ++p)
    {
        const double weight = grid.weights[p];

        if (!std::isfinite(weight) || std::abs(weight) < options.trimWeight)
        {
            continue;
        }

        if (!std::isfinite(grid.points[p][0]) || !std::isfinite(grid.points[p][1]) ||
            !std::isfinite(grid.points[p][2]))
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "sn-K grid: point coordinates must be finite"});
        }

        keptPoints.push_back(grid.points[p]);
        keptIndices.push_back(p);
    }

    stats.keptPoints = keptPoints.size();

    std::vector<double> values(n, 0.0);
    std::vector<std::size_t> selected;
    std::vector<std::size_t> activeShells;
    std::vector<double> activeValues;
    std::vector<double> fBound(nShells, 0.0);
    std::vector<std::size_t> touched;
    selected.reserve(nShells);
    activeShells.reserve(nShells);
    activeValues.reserve(nShells);
    touched.reserve(nShells);

    for (std::size_t k = 0; k < keptPoints.size(); ++k)
    {
        const std::array<double, 3>& point = keptPoints[k];
        selected.clear();

        if (options.aoThreshold > 0.0)
        {
            for (std::size_t s = 0; s < nShells; ++s)
            {
                if (cutoffSquared[s] < 0.0)
                {
                    continue;
                }

                const double dx = point[0] - (*envelopes)[s].center[0];
                const double dy = point[1] - (*envelopes)[s].center[1];
                const double dz = point[2] - (*envelopes)[s].center[2];

                if (dx * dx + dy * dy + dz * dz <= cutoffSquared[s])
                {
                    selected.push_back(s);
                }
            }
        } else
        {
            for (std::size_t s = 0; s < nShells; ++s)
            {
                selected.push_back(s);
            }
        }

        if (selected.empty())
        {
            continue;
        }

        evaluator->EvaluateSelected(point, selected, values);
        activeShells.clear();
        activeValues.clear();

        for (const std::size_t s : selected)
        {
            double maximum = 0.0;

            for (std::size_t f = 0; f < shellFunctions[s]; ++f)
            {
                maximum = std::max(maximum, std::abs(values[shellOffset[s] + f]));
            }

            if (options.aoThreshold > 0.0 && maximum <= options.aoThreshold)
            {
                maximum = 0.0;
            }

            if (maximum > 0.0)
            {
                activeShells.push_back(s);
                activeValues.push_back(maximum);
            }
        }

        if (activeShells.empty())
        {
            continue;
        }

        ++stats.livePoints;
        std::size_t contribution = 0;

        if (options.densityThreshold > 0.0)
        {
            touched.clear();

            for (std::size_t index = 0; index < activeShells.size(); ++index)
            {
                const std::size_t l = activeShells[index];
                const double xValue = activeValues[index];

                for (const DensityNeighbor& neighbor : densityNeighbors[l])
                {
                    const double product = xValue * neighbor.value;

                    if (product <= options.densityThreshold)
                    {
                        break;
                    }

                    if (fBound[neighbor.shell] == 0.0)
                    {
                        touched.push_back(neighbor.shell);
                    }

                    fBound[neighbor.shell] = std::max(fBound[neighbor.shell], product);
                }
            }

            for (const std::size_t s : touched)
            {
                contribution += overlapDegree[s];
                fBound[s] = 0.0;
            }
        } else
        {
            contribution = totalDegree;
        }

        stats.potentialBlocks += contribution;
        stats.skippedPotentialBlocks += totalDegree - contribution;
    }

    return stats;
}

qcx::Result<CpuTensor2> BuildSnkExchangeMatrix(const qcx::molecule::Molecule& molecule,
                                               const qcx::basisset::BasisSet& basisSet,
                                               const CpuTensor2& density,
                                               const SnkGrid& grid,
                                               const SnkOptions& options,
                                               SnkExchangeStats* statsOut) {
    if (grid.points.size() != grid.weights.size())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "sn-K grid: points and weights must have equal size"});
    }

    if (!grid.pointAtoms.empty() && grid.pointAtoms.size() != grid.points.size())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "sn-K grid: pointAtoms must be empty or one atom index per point"});
    }

    if (!(options.trimWeight >= 0.0) || !std::isfinite(options.trimWeight) ||
        !(options.aoThreshold >= 0.0) || !std::isfinite(options.aoThreshold) ||
        !(options.densityThreshold >= 0.0) || !std::isfinite(options.densityThreshold))
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "sn-K options: trimWeight and the screening thresholds must be finite and >= 0"});
    }

    auto pairList = BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    const std::size_t n = pairList->functionCount;
    auto dense = TensorToDense(density, n);

    if (!dense.has_value())
    {
        return std::unexpected(dense.error());
    }

    auto evaluator = qcx::grid::AoEvaluator::Create(molecule, basisSet);

    if (!evaluator.has_value())
    {
        return std::unexpected(evaluator.error());
    }

    std::vector<std::array<double, 3>> points;
    std::vector<double> weights;
    points.reserve(grid.points.size());
    weights.reserve(grid.weights.size());

    for (std::size_t p = 0; p < grid.points.size(); ++p)
    {
        const double weight = grid.weights[p];

        if (!std::isfinite(weight) || std::abs(weight) < options.trimWeight)
        {
            continue;
        }

        if (!std::isfinite(grid.points[p][0]) || !std::isfinite(grid.points[p][1]) ||
            !std::isfinite(grid.points[p][2]))
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "sn-K grid: point coordinates must be finite"});
        }

        points.push_back(grid.points[p]);
        weights.push_back(weight);
    }

    SnkExchangeStats stats;
    stats.gridPoints = grid.points.size();
    stats.keptPoints = points.size();

    const std::size_t nShells = pairList->shells.size();
    std::vector<std::size_t> shellOfFunction(n, 0);
    std::vector<std::size_t> shellOffset(nShells, 0);
    std::vector<std::size_t> shellFunctions(nShells, 0);

    for (std::size_t s = 0; s < nShells; ++s)
    {
        shellOffset[s] = pairList->shells[s].functionOffset;
        shellFunctions[s] = ShellFunctionCount(pairList->shells[s]);

        for (std::size_t f = 0; f < shellFunctions[s]; ++f)
        {
            shellOfFunction[shellOffset[s] + f] = s;
        }
    }

    Eigen::MatrixXd pShellMax = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nShells),
                                                      static_cast<Eigen::Index>(nShells));

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            const double value =
                std::abs((*dense)(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)));
            const std::size_t si = shellOfFunction[i];
            const std::size_t sj = shellOfFunction[j];
            pShellMax(static_cast<Eigen::Index>(si), static_cast<Eigen::Index>(sj)) = std::max(
                pShellMax(static_cast<Eigen::Index>(si), static_cast<Eigen::Index>(sj)), value);
        }
    }

    const Eigen::Index en = static_cast<Eigen::Index>(n);
    Eigen::MatrixXd x(static_cast<Eigen::Index>(points.size()), en);
    std::vector<double> row(n);

    for (std::size_t p = 0; p < points.size(); ++p)
    {
        evaluator->Evaluate(points[p], row);

        for (std::size_t m = 0; m < n; ++m)
        {
            x(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(m)) = row[m];
        }
    }

    Eigen::MatrixXd y = x;

    if (options.overlapFit == SnkOverlapFit::kSymmetric)
    {
        auto overlapTensor = BuildOverlapMatrix(molecule, basisSet);

        if (!overlapTensor.has_value())
        {
            return std::unexpected(overlapTensor.error());
        }

        auto converted = TensorToDense(*overlapTensor, n);

        if (!converted.has_value())
        {
            return std::unexpected(converted.error());
        }

        Eigen::VectorXd weightVector(static_cast<Eigen::Index>(points.size()));

        for (std::size_t p = 0; p < points.size(); ++p)
        {
            weightVector(static_cast<Eigen::Index>(p)) = weights[p];
        }

        double maxAbsDeviation = 0.0;
        auto fit = SymmetricOverlapFit(*converted, x, weightVector, &stats, &maxAbsDeviation);

        if (!fit.has_value())
        {
            return std::unexpected(fit.error());
        }

        stats.fitMaxAbsDeviation = maxAbsDeviation;
        y = x * *fit;
    }

    std::vector<double> yShellMax(points.size() * nShells, 0.0);

    for (std::size_t p = 0; p < points.size(); ++p)
    {
        for (std::size_t s = 0; s < nShells; ++s)
        {
            double maximum = 0.0;

            for (std::size_t f = 0; f < shellFunctions[s]; ++f)
            {
                maximum = std::max(maximum,
                                   std::abs(y(static_cast<Eigen::Index>(p),
                                              static_cast<Eigen::Index>(shellOffset[s] + f))));
            }

            if (options.aoThreshold > 0.0 && maximum <= options.aoThreshold)
            {
                maximum = 0.0;
            }

            yShellMax[p * nShells + s] = maximum;
        }
    }

    std::vector<unsigned char> activeShell(points.size() * nShells, 1);

    for (std::size_t p = 0; p < points.size(); ++p)
    {
        for (std::size_t s = 0; s < nShells; ++s)
        {
            if (options.densityThreshold > 0.0)
            {
                double bound = 0.0;

                for (std::size_t l = 0; l < nShells; ++l)
                {
                    bound += static_cast<double>(shellFunctions[l]) * yShellMax[p * nShells + l] *
                             pShellMax(static_cast<Eigen::Index>(l), static_cast<Eigen::Index>(s));
                }

                activeShell[p * nShells + s] = bound > options.densityThreshold ? 1 : 0;
            }
        }
    }

    const Eigen::MatrixXd f = y * *dense;
    Eigen::MatrixXd k = Eigen::MatrixXd::Zero(en, en);
    std::vector<internal::MdPairData> store(pairList->pairs.size());
    internal::FillPairGeometry(store, *shells, *pairList);
    std::vector<std::size_t> chunkPairs;
    const std::size_t nPairs = pairList->pairs.size();

    for (std::size_t start = 0; start < nPairs;)
    {
        const std::size_t end = NextPairChunk(molecule, basisSet, *pairList, start, chunkPairs);
        internal::BuildChunkPairData(store, *shells, *pairList, chunkPairs);
        std::size_t maxPairFuncs = 0;

        for (const std::size_t pairIdx : chunkPairs)
        {
            maxPairFuncs = std::max(maxPairFuncs, store[pairIdx].nFuncs);
        }

        std::vector<double> block(maxPairFuncs);

        std::vector<double> pointContribution(en, 0.0);

        for (std::size_t p = 0; p < points.size(); ++p)
        {
            std::fill(pointContribution.begin(), pointContribution.end(), 0.0);

            for (const std::size_t pairIdx : chunkPairs)
            {
                const ShellPairIndex& pairIndex = pairList->pairs[pairIdx];
                const internal::MdPairData& pair = store[pairIdx];
                const std::size_t oI = pairList->shells[pairIndex.i].functionOffset;
                const std::size_t oJ = pairList->shells[pairIndex.j].functionOffset;
                const bool diagonal = pairIndex.i == pairIndex.j;
                const bool activeI = activeShell[p * nShells + pairIndex.i] != 0;
                const bool activeJ = activeShell[p * nShells + pairIndex.j] != 0;
                const bool needGI = activeJ;
                const bool needGJ = activeI;

                if (diagonal)
                {
                    if (!activeI)
                    {
                        ++stats.skippedPotentialBlocks;
                        continue;
                    }

                    ++stats.potentialBlocks;
                    internal::BuildNuclearPairPoint(
                        pair, points[p][0], points[p][1], points[p][2], block.data());

                    for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                    {
                        double sum = 0.0;

                        for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                        {
                            sum += block[fa * pair.nFuncsB + fb] * f(p, oJ + fb);
                        }

                        pointContribution[oI + fa] -= sum;
                    }

                    continue;
                }

                if (!needGI && !needGJ)
                {
                    ++stats.skippedPotentialBlocks;
                    continue;
                }

                ++stats.potentialBlocks;
                internal::BuildNuclearPairPoint(
                    pair, points[p][0], points[p][1], points[p][2], block.data());

                if (needGI)
                {
                    for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                    {
                        double sum = 0.0;

                        for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                        {
                            sum += block[fa * pair.nFuncsB + fb] * f(p, oJ + fb);
                        }

                        pointContribution[oI + fa] -= sum;
                    }
                }

                if (needGJ)
                {
                    for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                    {
                        double sum = 0.0;

                        for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                        {
                            sum += block[fa * pair.nFuncsB + fb] * f(p, oI + fa);
                        }

                        pointContribution[oJ + fb] -= sum;
                    }
                }
            }

            Eigen::Map<const Eigen::VectorXd> contributionMap(pointContribution.data(), en);
            k.noalias() += weights[p] * (y.row(static_cast<Eigen::Index>(p)).transpose() *
                                         contributionMap.transpose());
        }

        internal::ReleaseChunkPairData(store, chunkPairs);
        start = end;
    }

    auto matrix = CpuTensor2::Create({n, n});

    if (!matrix.has_value())
    {
        return std::unexpected(matrix.error());
    }

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            (*matrix)(i, j) = k(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
        }
    }

    matrix->MarkHostDirty();

    if (statsOut != nullptr)
    {
        *statsOut = stats;
    }

    return std::move(*matrix);
}

namespace {

qcx::Result<SnkExchangeGradient> ComputeSnkExchangeGradientImpl(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const CpuTensor2& density,
    const SnkGrid& grid,
    const SnkOptions& options,
    const SnkGridMotion* motion) {
    if (grid.points.size() != grid.weights.size())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "sn-K grid: points and weights must have equal size"});
    }

    if (!grid.pointAtoms.empty() && grid.pointAtoms.size() != grid.points.size())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "sn-K grid: pointAtoms must be empty or one atom index per point"});
    }

    if (!(options.trimWeight >= 0.0) || !std::isfinite(options.trimWeight) ||
        !(options.aoThreshold >= 0.0) || !std::isfinite(options.aoThreshold) ||
        !(options.densityThreshold >= 0.0) || !std::isfinite(options.densityThreshold))
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "sn-K options: trimWeight and the screening thresholds must be finite and >= 0"});
    }

    if (options.aoThreshold > 0.0 || options.densityThreshold > 0.0)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kSnkGradientScreenUnserved,
            "the fixed-grid sn-K gradient does not compose with the AO or density screens yet; "
            "set both screening thresholds to zero"));
    }

    auto pairList = BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    const std::size_t n = pairList->functionCount;
    auto dense = TensorToDense(density, n);

    if (!dense.has_value())
    {
        return std::unexpected(dense.error());
    }

    auto evaluator = qcx::grid::AoEvaluator::Create(molecule, basisSet);

    if (!evaluator.has_value())
    {
        return std::unexpected(evaluator.error());
    }

    std::vector<std::array<double, 3>> points;
    std::vector<double> weights;
    std::vector<std::size_t> sourcePoint;
    points.reserve(grid.points.size());
    weights.reserve(grid.weights.size());
    sourcePoint.reserve(grid.points.size());

    for (std::size_t p = 0; p < grid.points.size(); ++p)
    {
        const double weight = grid.weights[p];

        if (!std::isfinite(weight) || std::abs(weight) < options.trimWeight)
        {
            continue;
        }

        if (!std::isfinite(grid.points[p][0]) || !std::isfinite(grid.points[p][1]) ||
            !std::isfinite(grid.points[p][2]))
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "sn-K grid: point coordinates must be finite"});
        }

        points.push_back(grid.points[p]);
        weights.push_back(weight);
        sourcePoint.push_back(p);
    }

    const std::size_t nAtoms = molecule.AtomCount();
    const std::size_t nuclearCoordinates = 3 * nAtoms;
    const std::size_t nPoints = points.size();

    if (motion != nullptr &&
        (motion->nuclearCoordinateCount != nuclearCoordinates ||
         motion->pointDerivative.size() != grid.points.size() * 3 * nuclearCoordinates ||
         motion->weightDerivative.size() != grid.points.size() * nuclearCoordinates))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "sn-K grid motion: expected shape {grid points, 3, 3N} for positions and "
                       "{grid points, 3N} for weights at the grid's point order"});
    }

    const std::size_t nShells = pairList->shells.size();
    std::vector<std::size_t> atomOfFunction(n, 0);

    for (std::size_t s = 0; s < nShells; ++s)
    {
        const std::size_t offset = pairList->shells[s].functionOffset;
        const std::size_t count = ShellFunctionCount(pairList->shells[s]);

        for (std::size_t f = 0; f < count; ++f)
        {
            atomOfFunction[offset + f] = pairList->shells[s].atomIndex;
        }
    }

    const Eigen::Index en = static_cast<Eigen::Index>(n);
    Eigen::MatrixXd x(static_cast<Eigen::Index>(nPoints), en);
    std::vector<double> xGrad(nPoints * 3 * n, 0.0);
    std::vector<double> row(n);
    std::vector<double> gradRow(3 * n);

    for (std::size_t p = 0; p < nPoints; ++p)
    {
        evaluator->EvaluateGradients(points[p], row, gradRow);

        for (std::size_t m = 0; m < n; ++m)
        {
            x(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(m)) = row[m];

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                xGrad[(p * n + m) * 3 + axis] = gradRow[3 * m + axis];
            }
        }
    }

    SnkExchangeStats stats;
    stats.gridPoints = grid.points.size();
    stats.keptPoints = nPoints;
    stats.potentialBlocks = nPoints * pairList->pairs.size();

    Eigen::VectorXd weightVector(static_cast<Eigen::Index>(nPoints));
    Eigen::MatrixXd sn = Eigen::MatrixXd::Zero(en, en);

    for (std::size_t p = 0; p < nPoints; ++p)
    {
        weightVector(static_cast<Eigen::Index>(p)) = weights[p];
    }

    if (stats.potentialBlocks > 0)
    {
        const Eigen::MatrixXd snRaw = x.transpose() * weightVector.asDiagonal() * x;
        sn = 0.5 * (snRaw + Eigen::MatrixXd(snRaw.transpose()));
    }

    Eigen::MatrixXd qs = Eigen::MatrixXd::Identity(en, en);
    const bool fitted = options.overlapFit == SnkOverlapFit::kSymmetric;
    Eigen::MatrixXd overlap;
    Eigen::MatrixXd q = Eigen::MatrixXd::Identity(en, en);

    if (fitted)
    {
        auto overlapTensor = BuildOverlapMatrix(molecule, basisSet);

        if (!overlapTensor.has_value())
        {
            return std::unexpected(overlapTensor.error());
        }

        auto converted = TensorToDense(*overlapTensor, n);

        if (!converted.has_value())
        {
            return std::unexpected(converted.error());
        }

        overlap = std::move(*converted);
        double maxAbsDeviation = 0.0;
        auto fit = SymmetricOverlapFit(overlap, x, weightVector, &stats, &maxAbsDeviation);

        if (!fit.has_value())
        {
            return std::unexpected(fit.error());
        }

        stats.fitMaxAbsDeviation = maxAbsDeviation;
        qs = std::move(*fit);
        q = 2.0 * qs - Eigen::MatrixXd::Identity(en, en);
    }

    const Eigen::MatrixXd y = x * qs;
    const Eigen::MatrixXd f = y * *dense;

    // The overlap matrix's nuclear derivatives, one full matrix per (atom,
    // axis): the collocation-fit response needs them directly.
    std::vector<Eigen::MatrixXd> overlapDerivative(nAtoms * 3, Eigen::MatrixXd::Zero(en, en));
    std::vector<internal::MdPairData> store(pairList->pairs.size());
    internal::FillPairGeometry(store, *shells, *pairList);
    std::vector<std::size_t> chunkPairs;
    internal::MdDerivativeScratch overlapScratch;
    const std::size_t nPairs = pairList->pairs.size();

    for (std::size_t start = 0; start < nPairs;)
    {
        const std::size_t end = NextPairChunk(molecule, basisSet, *pairList, start, chunkPairs);
        internal::BuildChunkPairData(store, *shells, *pairList, chunkPairs);

        for (const std::size_t pairIdx : chunkPairs)
        {
            const ShellPairIndex& pairIndex = pairList->pairs[pairIdx];
            const internal::MdPairData& pair = store[pairIdx];
            const std::size_t oI = pairList->shells[pairIndex.i].functionOffset;
            const std::size_t oJ = pairList->shells[pairIndex.j].functionOffset;
            const std::size_t braAtom = pairList->shells[pairIndex.i].atomIndex;
            const std::size_t ketAtom = pairList->shells[pairIndex.j].atomIndex;
            const bool diagonal = pairIndex.i == pairIndex.j;
            std::vector<std::size_t> coordinates;

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                coordinates.push_back(3 * braAtom + axis);
            }

            if (ketAtom != braAtom)
            {
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    coordinates.push_back(3 * ketAtom + axis);
                }
            }

            std::vector<double> blocks(coordinates.size() * pair.nFuncs, 0.0);
            auto derivative = internal::BuildOverlapPairDerivative(
                pair, braAtom, ketAtom, 1, coordinates, blocks, overlapScratch);

            if (!derivative.has_value())
            {
                return std::unexpected(derivative.error());
            }

            for (std::size_t t = 0; t < coordinates.size(); ++t)
            {
                const std::size_t atom = coordinates[t] / 3;
                const std::size_t axis = coordinates[t] % 3;
                Eigen::MatrixXd& target = overlapDerivative[atom * 3 + axis];
                const double* block = blocks.data() + t * pair.nFuncs;

                for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                {
                    for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                    {
                        const double value = block[fa * pair.nFuncsB + fb];

                        if (diagonal)
                        {
                            target(static_cast<Eigen::Index>(oI + fa),
                                   static_cast<Eigen::Index>(oJ + fb)) += value;
                        } else
                        {
                            target(static_cast<Eigen::Index>(oI + fa),
                                   static_cast<Eigen::Index>(oJ + fb)) += value;
                            target(static_cast<Eigen::Index>(oJ + fb),
                                   static_cast<Eigen::Index>(oI + fa)) += value;
                        }
                    }
                }
            }
        }

        internal::ReleaseChunkPairData(store, chunkPairs);
        start = end;
    }

    Eigen::MatrixXd g = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nPoints), en);
    Eigen::VectorXd gradient = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * nAtoms));
    std::vector<Eigen::Vector3d> atomCenters;
    atomCenters.reserve(nAtoms + 1);

    for (std::size_t atom = 0; atom < nAtoms; ++atom)
    {
        atomCenters.emplace_back(molecule.CoordinatesBohr()(atom, 0),
                                 molecule.CoordinatesBohr()(atom, 1),
                                 molecule.CoordinatesBohr()(atom, 2));
    }

    atomCenters.emplace_back(0.0, 0.0, 0.0);
    std::vector<double> sourceCharges(nAtoms + 1, 0.0);
    sourceCharges[nAtoms] = 1.0;
    std::vector<double> pointExplicitA(nPoints * 3, 0.0);
    internal::MdDerivativeScratch derivativeScratch;

    for (std::size_t start = 0; start < nPairs;)
    {
        const std::size_t end = NextPairChunk(molecule, basisSet, *pairList, start, chunkPairs);
        internal::BuildChunkPairData(store, *shells, *pairList, chunkPairs);
        std::size_t maxPairFuncs = 0;

        for (const std::size_t pairIdx : chunkPairs)
        {
            maxPairFuncs = std::max(maxPairFuncs, store[pairIdx].nFuncs);
        }

        std::vector<double> block(maxPairFuncs);

        for (std::size_t p = 0; p < nPoints; ++p)
        {
            std::vector<Eigen::Vector3d> center{
                Eigen::Vector3d(points[p][0], points[p][1], points[p][2])};
            atomCenters[nAtoms] = center[0];
            Eigen::VectorXd gPoint = Eigen::VectorXd::Zero(en);

            for (const std::size_t pairIdx : chunkPairs)
            {
                const ShellPairIndex& pairIndex = pairList->pairs[pairIdx];
                const internal::MdPairData& pair = store[pairIdx];
                const std::size_t oI = pairList->shells[pairIndex.i].functionOffset;
                const std::size_t oJ = pairList->shells[pairIndex.j].functionOffset;
                const std::size_t braAtom = pairList->shells[pairIndex.i].atomIndex;
                const std::size_t ketAtom = pairList->shells[pairIndex.j].atomIndex;
                const bool diagonal = pairIndex.i == pairIndex.j;
                internal::BuildNuclearPair(pair, {1.0}, center, block.data());

                if (diagonal)
                {
                    for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                    {
                        double sum = 0.0;

                        for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                        {
                            sum += block[fa * pair.nFuncsB + fb] * f(p, oJ + fb);
                        }

                        gPoint(oI + fa) -= sum;
                    }
                } else
                {
                    for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                    {
                        double sum = 0.0;

                        for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                        {
                            sum += block[fa * pair.nFuncsB + fb] * f(p, oJ + fb);
                        }

                        gPoint(oI + fa) -= sum;
                    }

                    for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                    {
                        double sum = 0.0;

                        for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                        {
                            sum += block[fa * pair.nFuncsB + fb] * f(p, oI + fa);
                        }

                        gPoint(oJ + fb) -= sum;
                    }
                }

                std::vector<std::size_t> coordinates;

                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    coordinates.push_back(3 * braAtom + axis);
                }

                if (ketAtom != braAtom)
                {
                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        coordinates.push_back(3 * ketAtom + axis);
                    }
                }

                if (motion != nullptr)
                {
                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        coordinates.push_back(3 * nAtoms + axis);
                    }
                }

                std::vector<double> derivativeBlocks(coordinates.size() * pair.nFuncs, 0.0);
                auto derivative = internal::BuildNuclearPairDerivative(pair,
                                                                       braAtom,
                                                                       ketAtom,
                                                                       sourceCharges,
                                                                       atomCenters,
                                                                       1,
                                                                       coordinates,
                                                                       derivativeBlocks,
                                                                       derivativeScratch);

                if (!derivative.has_value())
                {
                    return std::unexpected(derivative.error());
                }

                for (std::size_t t = 0; t < coordinates.size(); ++t)
                {
                    const std::size_t atom = coordinates[t] / 3;
                    const std::size_t axis = coordinates[t] % 3;
                    const double* dblock = derivativeBlocks.data() + t * pair.nFuncs;
                    double contraction = 0.0;

                    for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                    {
                        for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                        {
                            contraction +=
                                f(p, oI + fa) * f(p, oJ + fb) * dblock[fa * pair.nFuncsB + fb];
                        }
                    }

                    if (!diagonal)
                    {
                        contraction *= 2.0;
                    }

                    if (atom < nAtoms)
                    {
                        gradient(static_cast<Eigen::Index>(3 * atom + axis)) +=
                            0.25 * weights[p] * contraction;
                    } else
                    {
                        pointExplicitA[p * 3 + axis] += 0.25 * weights[p] * contraction;
                    }
                }
            }

            g.row(static_cast<Eigen::Index>(p)) = gPoint.transpose();
        }

        internal::ReleaseChunkPairData(store, chunkPairs);
        start = end;
    }

    Eigen::MatrixXd h(static_cast<Eigen::Index>(nPoints), en);

    for (std::size_t p = 0; p < nPoints; ++p)
    {
        h.row(static_cast<Eigen::Index>(p)) =
            weights[p] * (g.row(static_cast<Eigen::Index>(p)) * dense->transpose());
    }

    std::vector<double> pointEnergyGradient(nPoints * 3, 0.0);
    std::vector<double> weightEnergyGradient(nPoints, 0.0);

    if (motion != nullptr)
    {
        pointEnergyGradient = pointExplicitA;
        const Eigen::MatrixXd nmat = x.transpose() * h;
        Eigen::MatrixXd snInverse = Eigen::MatrixXd::Zero(en, en);

        if (fitted && nPoints > 0)
        {
            const Eigen::LLT<Eigen::MatrixXd> snFactor(sn);

            if (snFactor.info() != Eigen::Success)
            {
                return std::unexpected(qcx::Error{
                    qcx::ErrorCode::kInvalidArgument,
                    "sn-K grid motion: the numerical overlap matrix is not positive definite"});
            }

            snInverse = snFactor.solve(Eigen::MatrixXd::Identity(en, en));
        }

        for (std::size_t p = 0; p < nPoints; ++p)
        {
            const Eigen::RowVectorXd xRow = x.row(static_cast<Eigen::Index>(p));
            const Eigen::RowVectorXd hRow = h.row(static_cast<Eigen::Index>(p));

            for (std::size_t c = 0; c < 3; ++c)
            {
                Eigen::RowVectorXd aoGradientRow(en);

                for (std::size_t m = 0; m < n; ++m)
                {
                    aoGradientRow(static_cast<Eigen::Index>(m)) = xGrad[(p * n + m) * 3 + c];
                }

                const Eigen::RowVectorXd dXQ = aoGradientRow * qs;
                double contribution = -0.5 * dXQ.cwiseProduct(hRow).sum();

                if (fitted)
                {
                    const Eigen::MatrixXd dSn = weights[p] * (aoGradientRow.transpose() * xRow +
                                                              xRow.transpose() * aoGradientRow);
                    const Eigen::MatrixXd dQs = -0.5 * snInverse * (dSn * q);
                    contribution += -0.5 * dQs.cwiseProduct(nmat).sum();
                }

                pointEnergyGradient[p * 3 + c] += contribution;
            }

            double weightContribution = -0.25 * (f.row(static_cast<Eigen::Index>(p)).array() *
                                                 g.row(static_cast<Eigen::Index>(p)).array())
                                                    .sum();

            if (fitted)
            {
                const Eigen::MatrixXd dSnWeight = xRow.transpose() * xRow;
                const Eigen::MatrixXd dQsWeight = -0.5 * snInverse * (dSnWeight * q);
                weightContribution += -0.5 * dQsWeight.cwiseProduct(nmat).sum();
            }

            weightEnergyGradient[p] = weightContribution;
        }
    }

    for (std::size_t atom = 0; atom < nAtoms; ++atom)
    {
        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            Eigen::MatrixXd dx = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(nPoints), en);

            for (std::size_t p = 0; p < nPoints; ++p)
            {
                for (std::size_t m = 0; m < n; ++m)
                {
                    if (atomOfFunction[m] == atom)
                    {
                        dx(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(m)) =
                            -xGrad[(p * n + m) * 3 + axis];
                    }
                }
            }

            Eigen::MatrixXd dQs = Eigen::MatrixXd::Zero(en, en);

            if (fitted)
            {
                const Eigen::MatrixXd dSnLeft = dx.transpose() * weightVector.asDiagonal() * x;
                const Eigen::MatrixXd dSn = dSnLeft + Eigen::MatrixXd(dSnLeft.transpose());
                const Eigen::LLT<Eigen::MatrixXd> factor(sn);
                dQs = 0.5 * factor.solve(overlapDerivative[atom * 3 + axis] - dSn * q);
            }

            const Eigen::MatrixXd dY = dx * qs + x * dQs;
            const double termY = -0.5 * dY.cwiseProduct(h).sum();
            gradient(static_cast<Eigen::Index>(3 * atom + axis)) += termY;
        }
    }

    if (motion != nullptr)
    {
        for (std::size_t coordinate = 0; coordinate < nuclearCoordinates; ++coordinate)
        {
            double contribution = 0.0;

            for (std::size_t p = 0; p < nPoints; ++p)
            {
                const std::size_t source = sourcePoint[p];

                for (std::size_t c = 0; c < 3; ++c)
                {
                    contribution +=
                        pointEnergyGradient[p * 3 + c] *
                        motion->pointDerivative[(source * 3 + c) * nuclearCoordinates + coordinate];
                }

                contribution += weightEnergyGradient[p] *
                                motion->weightDerivative[source * nuclearCoordinates + coordinate];
            }

            gradient(static_cast<Eigen::Index>(coordinate)) += contribution;
        }
    }

    double exchangeEnergy = 0.0;

    for (std::size_t p = 0; p < nPoints; ++p)
    {
        exchangeEnergy -= 0.25 * weights[p] *
                          (f.row(static_cast<Eigen::Index>(p)).array() *
                           g.row(static_cast<Eigen::Index>(p)).array())
                              .sum();
    }

    SnkExchangeGradient result;
    result.gradient = std::move(gradient);
    result.exchangeEnergy = exchangeEnergy;
    result.stats = stats;
    return result;
}

} // namespace

qcx::Result<CpuTensor2> BuildSnkExchangeKHatMatrix(const qcx::molecule::Molecule& molecule,
                                                   const qcx::basisset::BasisSet& basisSet,
                                                   const CpuTensor2& density,
                                                   const SnkGrid& grid,
                                                   const SnkOptions& options,
                                                   SnkExchangeStats* statsOut) {
    const std::size_t n = density.Shape()[0];

    if (density.Shape()[1] != n)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "density must be n x n with n the AO count"});
    }

    auto transposed = CpuTensor2::Create({n, n});

    if (!transposed.has_value())
    {
        return std::unexpected(transposed.error());
    }

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            (*transposed)(i, j) = density(j, i);
        }
    }

    transposed->MarkHostDirty();

    SnkExchangeStats directStats;
    SnkExchangeStats transposedStats;
    auto direct = BuildSnkExchangeMatrix(molecule, basisSet, density, grid, options, &directStats);

    if (!direct.has_value())
    {
        return std::unexpected(direct.error());
    }

    auto flipped =
        BuildSnkExchangeMatrix(molecule, basisSet, *transposed, grid, options, &transposedStats);

    if (!flipped.has_value())
    {
        return std::unexpected(flipped.error());
    }

    auto result = CpuTensor2::Create({n, n});

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            (*result)(i, j) = 0.5 * ((*direct)(i, j) + (*flipped)(j, i));
        }
    }

    result->MarkHostDirty();

    if (statsOut != nullptr)
    {
        *statsOut = directStats;
        statsOut->potentialBlocks += transposedStats.potentialBlocks;
        statsOut->skippedPotentialBlocks += transposedStats.skippedPotentialBlocks;
    }

    return std::move(*result);
}

qcx::Result<SnkExchangeGradient> ComputeSnkExchangeGradient(const qcx::molecule::Molecule& molecule,
                                                            const qcx::basisset::BasisSet& basisSet,
                                                            const CpuTensor2& density,
                                                            const SnkGrid& grid,
                                                            const SnkOptions& options) {
    return ComputeSnkExchangeGradientImpl(molecule, basisSet, density, grid, options, nullptr);
}

qcx::Result<SnkExchangeGradient> ComputeSnkExchangeGradient(const qcx::molecule::Molecule& molecule,
                                                            const qcx::basisset::BasisSet& basisSet,
                                                            const CpuTensor2& density,
                                                            const SnkGrid& grid,
                                                            const SnkOptions& options,
                                                            const SnkGridMotion& motion) {
    return ComputeSnkExchangeGradientImpl(molecule, basisSet, density, grid, options, &motion);
}

} // namespace qcx::integrals
