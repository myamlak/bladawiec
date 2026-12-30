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
#include "internal/snk_context.hpp"
#include "internal/snk_kernel_probe.hpp"
#include "qcx/backend/cpu_backend.hpp"
#include "qcx/grid/ao_evaluator.hpp"
#include "qcx/grid/shell_screening.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/shell_pairs.hpp"

#include <Eigen/Dense>
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstddef>
#include <cstring>
#include <mutex>
#include <numbers>
#include <optional>
#include <span>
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

// ---------------------------------------------------------------------------
// Batched screening and potential-kernel support (Q-745).

using SnkRowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

constexpr int kSnkKernelPoints = 128;
constexpr int kSnkKernelMaxL = 8;
constexpr std::size_t kSnkKernelMaxPairFunctions = 169;

constexpr int SnkProtoHermiteCount(int total) {
    return (total + 1) * (total + 2) * (total + 3) / 6;
}

// The Hermite ordering of the batched kernel: total degree ascending, then
// tx descending, ty descending: (tx, ty, tz) with tz = n - tx - ty.
std::vector<std::array<int, 3>> SnkProtoHermiteOrder(int total) {
    std::vector<std::array<int, 3>> order;

    for (int n = 0; n <= total; ++n)
    {
        for (int tx = n; tx >= 0; --tx)
        {
            for (int ty = n - tx; ty >= 0; --ty)
            {
                order.push_back({tx, ty, n - tx - ty});
            }
        }
    }

    return order;
}

int SnkProtoHermiteIndex(int tx, int ty, int tz) {
    const int n = tx + ty + tz;
    const int prefix = SnkProtoHermiteCount(n - 1);
    const int a = n - tx;
    return prefix + a * (a + 1) / 2 + tz;
}

struct SnkShellData {
    int angularMomentum = 0;
    bool isSpherical = true;
    std::size_t rows = 0;
    std::size_t functions = 0;
    std::size_t offset = 0;
    std::size_t atomIndex = 0;
    std::array<double, 3> center{};
    double minExponent = 0.0;
    double extentRadius = 0.0;
    double harmonicBound = 1.0;
    double amplitudeBound = 0.0;
    double cutoffSq = -1.0;
};

// The L1 bound of one Racah solid-harmonic row on the unit sphere, the
// angular convention of the MD pair transforms.
double SnkRacahHarmonicBound(int angularMomentum) {
    if (angularMomentum == 0)
    {
        return 1.0;
    }

    const int cartesianCount = (angularMomentum + 1) * (angularMomentum + 2) / 2;
    double largest = 0.0;

    for (int m = 0; m < 2 * angularMomentum + 1; ++m)
    {
        double sum = 0.0;

        for (int c = 0; c < cartesianCount; ++c)
        {
            sum += std::abs(internal::kSolidHarmonicG[angularMomentum][m][c]);
        }

        largest = std::max(largest, sum);
    }

    return largest;
}

// The Gaussian-envelope replacement of Q-745 section 3.1:
// r^l exp(-z r^2) <= c_l(z) exp(-z' r^2), z' = z/2 for l > 0 and z' = z,
// c_l = 1 for l = 0.
double SnkEnvelopeFactor(int angularMomentum, double exponent) {
    if (angularMomentum == 0)
    {
        return 1.0;
    }

    return std::pow(static_cast<double>(angularMomentum) / (std::exp(1.0) * exponent),
                    0.5 * static_cast<double>(angularMomentum));
}

double SnkEnvelopeExponent(int angularMomentum, double exponent) {
    return angularMomentum == 0 ? exponent : 0.5 * exponent;
}

qcx::Result<std::vector<SnkShellData>> BuildSnkShellData(
    const std::vector<internal::MdShellInput>& shells, std::span<const ShellInfo> shellInfo) {
    std::vector<SnkShellData> data;
    data.reserve(shells.size());

    for (std::size_t s = 0; s < shells.size(); ++s)
    {
        const internal::MdShellContractions& contractions = shells[s].contractions;
        const int l = contractions.angularMomentum;
        const std::size_t nAng = contractions.isSpherical
                                     ? static_cast<std::size_t>(2 * l + 1)
                                     : static_cast<std::size_t>((l + 1) * (l + 2) / 2);
        double minExponent = contractions.exponents.empty() ? 0.0 : contractions.exponents[0];

        for (const double exponent : contractions.exponents)
        {
            minExponent = std::min(minExponent, exponent);
        }

        if (!(minExponent > 0.0))
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "sn-K shell has no positive exponent"});
        }

        SnkShellData entry;
        entry.angularMomentum = l;
        entry.isSpherical = contractions.isSpherical;
        entry.rows = contractions.rows;
        entry.functions = contractions.rows * nAng;
        entry.offset = shellInfo[s].functionOffset;
        entry.atomIndex = shellInfo[s].atomIndex;
        entry.center = {shells[s].cx, shells[s].cy, shells[s].cz};
        entry.minExponent = minExponent;
        entry.extentRadius = l == 0 ? 0.0 : std::sqrt(static_cast<double>(l) / (2.0 * minExponent));
        entry.harmonicBound = contractions.isSpherical ? SnkRacahHarmonicBound(l) : 1.0;
        const double radialMax =
            l == 0 ? 1.0
                   : std::pow(entry.extentRadius, l) * std::exp(-0.5 * static_cast<double>(l));
        double maxRow = 0.0;

        for (const std::vector<double>& row : contractions.normalized)
        {
            double sum = 0.0;

            for (const double value : row)
            {
                sum += std::abs(value);
            }

            maxRow = std::max(maxRow, sum);
        }

        entry.amplitudeBound = entry.harmonicBound * maxRow * radialMax;
        data.push_back(entry);
    }

    return data;
}

struct SnkPairNeighbor {
    std::size_t partner = 0;
    std::size_t pairSlot = 0;
};

struct SnkPairBoundTerm {
    double prefactor = 0.0;
    double exponent = 0.0;
    std::array<double, 3> center{};
};

struct SnkPairPotentialEnvelope {
    std::vector<SnkPairBoundTerm> terms;
};

void SnkRecordMargin(std::optional<double>& margin, double value) noexcept {
    if (!(value >= 0.0))
    {
        return;
    }

    if (!margin.has_value() || value < *margin)
    {
        margin = value;
    }
}

void SnkCombineMargin(std::optional<double>& target, const std::optional<double>& source) noexcept {
    if (source.has_value())
    {
        SnkRecordMargin(target, *source);
    }
}

struct SnkExcludedPair {
    ShellPairIndex pair{};
    double bound = 0.0;
};

struct SnkFilteredPairList {
    std::vector<ShellPairIndex> pairs;
    std::vector<double> bound;
    std::vector<SnkPairPotentialEnvelope> envelopes;
    std::vector<std::vector<SnkPairNeighbor>> neighbors;
    std::vector<SnkExcludedPair> excluded;
    std::size_t orderedDegreeSum = 0;
    std::size_t candidatePairs = 0;
    std::size_t excludedPairs = 0;
    std::optional<double> minPairMargin;
};

SnkFilteredPairList BuildSnkFilteredPairList(const std::vector<internal::MdShellInput>& shells,
                                             const std::vector<SnkShellData>& meta,
                                             const ShellPairList& fullPairList,
                                             double pairThreshold) {
    SnkFilteredPairList filtered;
    filtered.neighbors.resize(meta.size());
    filtered.candidatePairs = fullPairList.pairs.size();
    const std::size_t shellCount = meta.size();
    std::vector<std::vector<double>> primitiveAmplitude(shellCount);
    std::vector<std::vector<double>> primitiveExponent(shellCount);

    for (std::size_t s = 0; s < shellCount; ++s)
    {
        const internal::MdShellContractions& contractions = shells[s].contractions;
        primitiveAmplitude[s].resize(contractions.exponents.size());
        primitiveExponent[s].resize(contractions.exponents.size());

        for (std::size_t p = 0; p < contractions.exponents.size(); ++p)
        {
            double rowSum = 0.0;

            for (const std::vector<double>& row : contractions.normalized)
            {
                rowSum += std::abs(row[p]);
            }

            primitiveAmplitude[s][p] =
                meta[s].harmonicBound * rowSum *
                SnkEnvelopeFactor(contractions.angularMomentum, contractions.exponents[p]);
            primitiveExponent[s][p] =
                SnkEnvelopeExponent(contractions.angularMomentum, contractions.exponents[p]);
        }
    }

    for (const ShellPairIndex& pair : fullPairList.pairs)
    {
        const SnkShellData& metaA = meta[pair.i];
        const SnkShellData& metaB = meta[pair.j];
        const double dx = metaA.center[0] - metaB.center[0];
        const double dy = metaA.center[1] - metaB.center[1];
        const double dz = metaA.center[2] - metaB.center[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        std::vector<SnkPairBoundTerm> terms;
        double bound = 0.0;

        for (std::size_t pA = 0; pA < primitiveExponent[pair.i].size(); ++pA)
        {
            const double ampA = primitiveAmplitude[pair.i][pA];

            if (ampA == 0.0)
            {
                continue;
            }

            const double zA = primitiveExponent[pair.i][pA];

            for (std::size_t pB = 0; pB < primitiveExponent[pair.j].size(); ++pB)
            {
                const double ampB = primitiveAmplitude[pair.j][pB];

                if (ampB == 0.0)
                {
                    continue;
                }

                const double zB = primitiveExponent[pair.j][pB];
                const double p = zA + zB;
                const double mu = zA * zB / p;
                const double prefactor = ampA * ampB * std::exp(-mu * r2);

                if (!(prefactor > 0.0))
                {
                    continue;
                }

                SnkPairBoundTerm term;
                term.prefactor = prefactor;
                term.exponent = p;
                term.center = {(zA * metaA.center[0] + zB * metaB.center[0]) / p,
                               (zA * metaA.center[1] + zB * metaB.center[1]) / p,
                               (zA * metaA.center[2] + zB * metaB.center[2]) / p};
                bound += prefactor * (2.0 * std::numbers::pi / p);
                terms.push_back(term);
            }
        }

        if (pairThreshold > 0.0)
        {
            SnkRecordMargin(filtered.minPairMargin, std::abs(bound - pairThreshold));
        }

        if (!(bound > pairThreshold))
        {
            ++filtered.excludedPairs;
            filtered.excluded.push_back(SnkExcludedPair{pair, bound});
            continue;
        }

        const std::size_t slot = filtered.pairs.size();
        filtered.pairs.push_back(pair);
        filtered.bound.push_back(bound);
        filtered.envelopes.push_back(SnkPairPotentialEnvelope{std::move(terms)});
        filtered.neighbors[pair.i].push_back({pair.j, slot});

        if (pair.j != pair.i)
        {
            filtered.neighbors[pair.j].push_back({pair.i, slot});
        }
    }

    std::size_t degreeSum = 0;

    for (const ShellPairIndex& pair : filtered.pairs)
    {
        degreeSum += pair.i == pair.j ? 1 : 2;
    }

    filtered.orderedDegreeSum = degreeSum;
    return filtered;
}

struct SnkBatch {
    std::vector<std::size_t> indices;
    std::array<double, 3> center{};
    double radius = 0.0;
};

SnkBatch MakeSnkBatch(const std::vector<std::size_t>& indices,
                      const std::vector<std::array<double, 3>>& points) {
    SnkBatch batch;
    batch.indices = indices;
    std::array<double, 3> low{points[indices[0]]};
    std::array<double, 3> high{points[indices[0]]};

    for (const std::size_t index : indices)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            low[axis] = std::min(low[axis], points[index][axis]);
            high[axis] = std::max(high[axis], points[index][axis]);
        }
    }

    double radiusSq = 0.0;

    for (int axis = 0; axis < 3; ++axis)
    {
        batch.center[axis] = 0.5 * (low[axis] + high[axis]);
        const double half = 0.5 * (high[axis] - low[axis]);
        radiusSq += half * half;
    }

    batch.radius = std::sqrt(radiusSq);
    return batch;
}

void SplitSnkBatchRecursive(std::vector<std::size_t> indices,
                            std::size_t maxPoints,
                            const std::vector<std::array<double, 3>>& points,
                            std::vector<SnkBatch>& output) {
    if (indices.size() <= maxPoints)
    {
        output.push_back(MakeSnkBatch(indices, points));
        return;
    }

    std::array<double, 3> low{points[indices[0]]};
    std::array<double, 3> high{points[indices[0]]};

    for (const std::size_t index : indices)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            low[axis] = std::min(low[axis], points[index][axis]);
            high[axis] = std::max(high[axis], points[index][axis]);
        }
    }

    int axis = 0;

    for (int candidate = 1; candidate < 3; ++candidate)
    {
        if (high[candidate] - low[candidate] > high[axis] - low[axis])
        {
            axis = candidate;
        }
    }

    std::sort(indices.begin(), indices.end(), [&](std::size_t a, std::size_t b) {
        if (points[a][axis] != points[b][axis])
        {
            return points[a][axis] < points[b][axis];
        }

        return a < b;
    });
    const std::size_t blocks = (indices.size() + maxPoints - 1) / maxPoints;
    std::size_t split = (blocks / 2) * maxPoints;

    if (split == 0 || split >= indices.size())
    {
        split = indices.size() / 2;
    }

    std::vector<std::size_t> left(indices.begin(),
                                  indices.begin() + static_cast<std::ptrdiff_t>(split));
    std::vector<std::size_t> right(indices.begin() + static_cast<std::ptrdiff_t>(split),
                                   indices.end());
    SplitSnkBatchRecursive(std::move(left), maxPoints, points, output);
    SplitSnkBatchRecursive(std::move(right), maxPoints, points, output);
}

std::vector<SnkBatch> BuildSnkBatches(const std::vector<std::array<double, 3>>& points,
                                      std::size_t maxPoints) {
    std::vector<std::size_t> indices(points.size());

    for (std::size_t i = 0; i < indices.size(); ++i)
    {
        indices[i] = i;
    }

    std::vector<SnkBatch> batches;
    SplitSnkBatchRecursive(std::move(indices), maxPoints, points, batches);
    return batches;
}

struct SnkShellRowBlock {
    std::size_t shell = 0;
    std::size_t rowStart = 0;
    std::size_t functions = 0;
};

struct SnkBatchX {
    std::size_t pointCount = 0;
    std::vector<std::size_t> pointIndices;
    std::vector<double> weights;
    SnkRowMatrix x;
    std::vector<std::size_t> aoGlobal;
    std::vector<SnkShellRowBlock> blocks;
    std::vector<double> shellMax;
    std::size_t aoSkippedShellPoints = 0;
    std::optional<double> minAoMargin;
    /// Per kept-function, per-point AO screen survival flags (row-major by
    /// function); empty only when there are no live points.
    std::vector<unsigned char> active;
};

qcx::Result<SnkBatchX> EvaluateSnkBatchX(const qcx::grid::AoEvaluator& evaluator,
                                         const std::vector<SnkShellData>& meta,
                                         const std::vector<std::array<double, 3>>& points,
                                         const std::vector<double>& weights,
                                         const SnkBatch& batch,
                                         double aoThreshold,
                                         std::size_t nAo,
                                         std::vector<double>& globalRow) {
    SnkBatchX output;
    std::vector<std::size_t> candidateShells;

    for (std::size_t s = 0; s < meta.size(); ++s)
    {
        if (aoThreshold <= 0.0)
        {
            candidateShells.push_back(s);
            continue;
        }

        if (meta[s].cutoffSq < 0.0)
        {
            output.aoSkippedShellPoints += batch.indices.size();
            SnkRecordMargin(output.minAoMargin, aoThreshold - meta[s].amplitudeBound);
            continue;
        }

        const double dx = meta[s].center[0] - batch.center[0];
        const double dy = meta[s].center[1] - batch.center[1];
        const double dz = meta[s].center[2] - batch.center[2];
        const double distance = std::sqrt(dx * dx + dy * dy + dz * dz);
        const double cutoff = std::sqrt(meta[s].cutoffSq);

        if (distance <= cutoff + batch.radius + 1e-12)
        {
            candidateShells.push_back(s);
        } else
        {
            output.aoSkippedShellPoints += batch.indices.size();
            SnkRecordMargin(output.minAoMargin, distance - (cutoff + batch.radius + 1e-12));
        }
    }

    if (candidateShells.empty())
    {
        return output;
    }

    std::size_t candidateFunctions = 0;

    for (const std::size_t s : candidateShells)
    {
        candidateFunctions += meta[s].functions;
    }

    const std::size_t batchPoints = batch.indices.size();
    SnkRowMatrix xAll(static_cast<Eigen::Index>(candidateFunctions),
                      static_cast<Eigen::Index>(batchPoints));
    std::vector<std::size_t> liveBatchPositions;
    liveBatchPositions.reserve(batchPoints);
    std::vector<double> rowMax(candidateShells.size(), 0.0);
    std::vector<double> pointShellMax(candidateShells.size(), 0.0);
    std::vector<unsigned char> shellSurvives(candidateShells.size() * batchPoints, 0);

    if (globalRow.size() < nAo)
    {
        globalRow.assign(nAo, 0.0);
    }

    for (std::size_t b = 0; b < batchPoints; ++b)
    {
        evaluator.EvaluateSelected(points[batch.indices[b]], candidateShells, globalRow);
        std::size_t localRow = 0;
        bool live = aoThreshold <= 0.0;

        for (std::size_t c = 0; c < candidateShells.size(); ++c)
        {
            const std::size_t s = candidateShells[c];
            const std::size_t offset = meta[s].offset;
            const std::size_t count = meta[s].functions;
            double maximum = 0.0;

            for (std::size_t f = 0; f < count; ++f)
            {
                maximum = std::max(maximum, std::abs(globalRow[offset + f]));
            }

            const bool survives = aoThreshold <= 0.0 || maximum > aoThreshold;
            pointShellMax[c] = survives ? maximum : 0.0;
            shellSurvives[c * batchPoints + b] = survives ? 1 : 0;

            if (aoThreshold > 0.0)
            {
                SnkRecordMargin(output.minAoMargin, std::abs(maximum - aoThreshold));

                if (!survives)
                {
                    ++output.aoSkippedShellPoints;
                }
            }

            if (survives)
            {
                live = true;
            }

            for (std::size_t f = 0; f < count; ++f)
            {
                xAll(static_cast<Eigen::Index>(localRow + f), static_cast<Eigen::Index>(b)) =
                    survives ? globalRow[offset + f] : 0.0;
            }

            localRow += count;
        }

        if (live)
        {
            liveBatchPositions.push_back(b);

            for (std::size_t c = 0; c < candidateShells.size(); ++c)
            {
                rowMax[c] = std::max(rowMax[c], pointShellMax[c]);
            }
        }
    }

    if (liveBatchPositions.empty())
    {
        return output;
    }

    output.pointCount = liveBatchPositions.size();
    output.pointIndices.reserve(output.pointCount);
    output.weights.reserve(output.pointCount);

    for (const std::size_t b : liveBatchPositions)
    {
        output.pointIndices.push_back(batch.indices[b]);
        output.weights.push_back(weights[batch.indices[b]]);
    }

    std::size_t keptFunctions = 0;

    for (std::size_t c = 0; c < candidateShells.size(); ++c)
    {
        if (rowMax[c] > 0.0)
        {
            keptFunctions += meta[candidateShells[c]].functions;
        }
    }

    output.x = SnkRowMatrix(static_cast<Eigen::Index>(keptFunctions),
                            static_cast<Eigen::Index>(output.pointCount));
    output.active.assign(keptFunctions * output.pointCount, 0);
    output.aoGlobal.reserve(keptFunctions);
    std::size_t sourceRow = 0;
    std::size_t outputRow = 0;

    for (std::size_t c = 0; c < candidateShells.size(); ++c)
    {
        const std::size_t s = candidateShells[c];
        const std::size_t count = meta[s].functions;

        if (!(rowMax[c] > 0.0))
        {
            sourceRow += count;
            continue;
        }

        output.blocks.push_back({s, outputRow, count});
        output.shellMax.push_back(rowMax[c]);

        for (std::size_t f = 0; f < count; ++f)
        {
            output.aoGlobal.push_back(meta[s].offset + f);
        }

        for (std::size_t f = 0; f < count; ++f)
        {
            for (std::size_t live = 0; live < output.pointCount; ++live)
            {
                const std::size_t b = liveBatchPositions[live];
                output.x(static_cast<Eigen::Index>(outputRow + f),
                         static_cast<Eigen::Index>(live)) =
                    xAll(static_cast<Eigen::Index>(sourceRow + f), static_cast<Eigen::Index>(b));
                output.active[(outputRow + f) * output.pointCount + live] =
                    (aoThreshold <= 0.0 || shellSurvives[c * batchPoints + b] != 0) ? 1 : 0;
            }
        }

        sourceRow += count;
        outputRow += count;
    }

    if (outputRow != keptFunctions || static_cast<std::size_t>(output.x.rows()) != keptFunctions)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInternalError, "sn-K batch X row count mismatch"});
    }

    return output;
}

qcx::Result<Eigen::MatrixXd> SnkOverlapFitFromSNum(const Eigen::MatrixXd& overlaps,
                                                   const Eigen::MatrixXd& sNum,
                                                   SnkExchangeStats* statsOut,
                                                   double* maxAbsDeviationOut) {
    const Eigen::Index n = overlaps.rows();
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

std::vector<double> BuildSnkShellDensityBound(const Eigen::MatrixXd& pPrime,
                                              const std::vector<SnkShellData>& meta,
                                              std::size_t n) {
    const std::size_t nShells = meta.size();
    std::vector<std::size_t> shellOfFunction(n, 0);

    for (std::size_t s = 0; s < nShells; ++s)
    {
        for (std::size_t f = 0; f < meta[s].functions; ++f)
        {
            shellOfFunction[meta[s].offset + f] = s;
        }
    }

    std::vector<double> shellBound(nShells * nShells, 0.0);
    std::vector<double> columnSum(nShells, 0.0);

    for (std::size_t col = 0; col < n; ++col)
    {
        std::fill(columnSum.begin(), columnSum.end(), 0.0);

        for (std::size_t row = 0; row < n; ++row)
        {
            columnSum[shellOfFunction[row]] +=
                std::abs(pPrime(static_cast<Eigen::Index>(row), static_cast<Eigen::Index>(col)));
        }

        const std::size_t s = shellOfFunction[col];

        for (std::size_t l = 0; l < nShells; ++l)
        {
            shellBound[l * nShells + s] = std::max(shellBound[l * nShells + s], columnSum[l]);
        }
    }

    return shellBound;
}

struct SnkDensityPanel {
    Eigen::MatrixXd pPrime;
    std::vector<double> shellBound;
};

struct SnkPanelBatchData {
    std::vector<unsigned char> active;
    std::vector<int> fRowStart;
    std::vector<int> gRowStart;
    std::vector<std::size_t> activeShells;
    std::vector<std::size_t> gAoGlobal;
    std::vector<double> fShellMax;
    /// Per-shell upper bound on |F| for this batch: the computed maximum for
    /// shells whose F block was built, or the density-bound value otherwise.
    std::vector<double> fShellUpper;
    SnkRowMatrix f;
    SnkRowMatrix g;
    std::size_t densitySkippedShells = 0;
    std::optional<double> minDensityMargin;
};

void BuildSnkPanelBatch(const SnkDensityPanel& panel,
                        const SnkBatchX& batchX,
                        const std::vector<SnkShellData>& meta,
                        double densityThreshold,
                        bool needF,
                        bool retainAllF,
                        SnkPanelBatchData& out) {
    const std::size_t nShells = meta.size();
    out.active.assign(nShells, 0);
    out.fRowStart.assign(nShells, -1);
    out.gRowStart.assign(nShells, -1);
    out.fShellMax.assign(nShells, 0.0);
    out.fShellUpper.assign(nShells, 0.0);
    out.activeShells.clear();
    out.f = SnkRowMatrix();
    out.g = SnkRowMatrix();
    out.densitySkippedShells = 0;
    out.minDensityMargin.reset();

    if (densityThreshold <= 0.0 && !needF)
    {
        for (std::size_t s = 0; s < nShells; ++s)
        {
            out.active[s] = 1;
            out.activeShells.push_back(s);
        }

        return;
    }

    std::vector<double> fBound(nShells, 0.0);
    const std::size_t selectedCount = batchX.blocks.size();
    std::vector<std::size_t> selectedShells;

    if (densityThreshold > 0.0)
    {
        for (std::size_t b = 0; b < selectedCount; ++b)
        {
            const double value = batchX.shellMax[b];

            if (!(value > 0.0))
            {
                continue;
            }

            const std::size_t l = batchX.blocks[b].shell;
            const double* row = panel.shellBound.data() + l * nShells;

            for (std::size_t s = 0; s < nShells; ++s)
            {
                fBound[s] += value * row[s];
            }
        }

        for (std::size_t s = 0; s < nShells; ++s)
        {
            out.fShellUpper[s] = fBound[s];
            SnkRecordMargin(out.minDensityMargin, std::abs(fBound[s] - densityThreshold));

            if (fBound[s] > densityThreshold)
            {
                selectedShells.push_back(s);
            } else if (!retainAllF)
            { ++out.densitySkippedShells; }
        }

        if (retainAllF)
        {
            selectedShells.clear();
            selectedShells.reserve(nShells);

            for (std::size_t s = 0; s < nShells; ++s)
            {
                selectedShells.push_back(s);
            }
        }
    } else
    {
        selectedShells.reserve(nShells);

        for (std::size_t s = 0; s < nShells; ++s)
        {
            selectedShells.push_back(s);
        }
    }

    if (selectedShells.empty())
    {
        return;
    }

    std::size_t columnCount = 0;
    std::vector<std::size_t> columnGlobal;

    for (const std::size_t s : selectedShells)
    {
        out.fRowStart[s] = static_cast<int>(columnCount);
        columnCount += meta[s].functions;

        for (std::size_t f = 0; f < meta[s].functions; ++f)
        {
            columnGlobal.push_back(meta[s].offset + f);
        }
    }

    const std::size_t rowCount = batchX.aoGlobal.size();
    const std::size_t pointCount = batchX.pointCount;
    SnkRowMatrix pSub(static_cast<Eigen::Index>(columnCount), static_cast<Eigen::Index>(rowCount));

    for (std::size_t r = 0; r < columnCount; ++r)
    {
        const std::size_t sGlobal = columnGlobal[r];

        for (std::size_t c = 0; c < rowCount; ++c)
        {
            const std::size_t lGlobal = batchX.aoGlobal[c];
            pSub(static_cast<Eigen::Index>(r), static_cast<Eigen::Index>(c)) = panel.pPrime(
                static_cast<Eigen::Index>(lGlobal), static_cast<Eigen::Index>(sGlobal));
        }
    }

    out.f.noalias() = pSub * batchX.x;

    for (std::size_t index = 0; index < selectedShells.size(); ++index)
    {
        const std::size_t s = selectedShells[index];
        const std::size_t count = meta[s].functions;
        double maximum = 0.0;

        for (std::size_t f = 0; f < count; ++f)
        {
            const double* row =
                out.f.data() +
                static_cast<std::size_t>(out.fRowStart[s] + static_cast<int>(f)) * pointCount;

            for (std::size_t g = 0; g < pointCount; ++g)
            {
                maximum = std::max(maximum, std::abs(row[g]));
            }
        }

        out.fShellMax[s] = maximum;
        out.fShellUpper[s] = maximum;

        if (densityThreshold > 0.0)
        {
            SnkRecordMargin(out.minDensityMargin, std::abs(maximum - densityThreshold));

            if (!(maximum > densityThreshold))
            {
                ++out.densitySkippedShells;
            }
        }

        if (densityThreshold > 0.0 && !(maximum > densityThreshold))
        {
            out.fShellUpper[s] = fBound[s];
        }

        if (densityThreshold <= 0.0 || maximum > densityThreshold)
        {
            out.active[s] = 1;
            out.activeShells.push_back(s);
        }
    }
}

struct SnkBatchPlan {
    bool allPairs = false;
    std::vector<std::size_t> pairSlots;
    std::size_t contractionsPerPoint = 0;
};

void BuildSnkBatchPlan(const SnkFilteredPairList& filtered,
                       const std::vector<SnkPanelBatchData>& panels,
                       double densityThreshold,
                       bool needPairList,
                       std::vector<unsigned int>& pairStamp,
                       unsigned int& stamp,
                       SnkBatchPlan& plan) {
    plan.allPairs = false;
    plan.pairSlots.clear();
    plan.contractionsPerPoint = 0;

    if (densityThreshold <= 0.0)
    {
        plan.allPairs = true;
        plan.contractionsPerPoint = panels.size() * filtered.orderedDegreeSum;

        if (needPairList)
        {
            plan.pairSlots.resize(filtered.pairs.size());

            for (std::size_t slot = 0; slot < filtered.pairs.size(); ++slot)
            {
                plan.pairSlots[slot] = slot;
            }
        }

        return;
    }

    ++stamp;

    if (stamp == 0)
    {
        std::fill(pairStamp.begin(), pairStamp.end(), 0);
        stamp = 1;
    }

    for (const SnkPanelBatchData& panel : panels)
    {
        for (const std::size_t shell : panel.activeShells)
        {
            for (const SnkPairNeighbor& neighbor : filtered.neighbors[shell])
            {
                if (pairStamp[neighbor.pairSlot] != stamp)
                {
                    pairStamp[neighbor.pairSlot] = stamp;
                    plan.pairSlots.push_back(neighbor.pairSlot);
                }
            }
        }
    }

    std::sort(plan.pairSlots.begin(), plan.pairSlots.end());

    for (const std::size_t slot : plan.pairSlots)
    {
        const ShellPairIndex& pair = filtered.pairs[slot];

        for (const SnkPanelBatchData& panel : panels)
        {
            const bool activeI = panel.active[pair.i] != 0;
            const bool activeJ = panel.active[pair.j] != 0;

            if (pair.i == pair.j)
            {
                if (activeI)
                {
                    ++plan.contractionsPerPoint;
                }
            } else
            {
                plan.contractionsPerPoint += static_cast<std::size_t>(activeI ? 1 : 0) +
                                             static_cast<std::size_t>(activeJ ? 1 : 0);
            }
        }
    }
}

constexpr int kSnkBoysLM = 12;
constexpr int kSnkBoysNT = 8;
constexpr int kSnkBoysNX = 640;
constexpr double kSnkBoysDX = 0.125;
constexpr double kSnkBoysXM = kSnkBoysNX * kSnkBoysDX - 1.0;

struct SnkBoysTable {
    alignas(64) double values[kSnkBoysLM + kSnkBoysNT + 1][kSnkBoysNX + 1]{};

    SnkBoysTable() {
        constexpr int kM = kSnkBoysLM + kSnkBoysNT;

        for (int i = 0; i <= kSnkBoysNX; ++i)
        {
            const double x = static_cast<double>(i) * kSnkBoysDX;
            double t = 1.0 / static_cast<double>(2 * kM + 1);
            double sum = t;

            for (int k = 1; k < 400; ++k)
            {
                t *= 2.0 * x / static_cast<double>(2 * kM + 2 * k + 1);
                sum += t;

                if (t < 1e-17 * sum)
                {
                    break;
                }
            }

            double f = std::exp(-x) * sum;
            values[kM][i] = f;

            for (int m = kM; m > 0; --m)
            {
                f = (2.0 * x * f + std::exp(-x)) / static_cast<double>(2 * m - 1);
                values[m - 1][i] = f;
            }
        }
    }
};

const SnkBoysTable& SnkGetBoysTable() {
    static const SnkBoysTable table;
    return table;
}

struct SnkKernelPrim {
    double p = 0.0;
    double exponentA = 0.0;
    double exponentB = 0.0;
    std::array<double, 3> center{};
    std::array<double, 3> shiftA{};
    std::array<double, 3> shiftB{};
    std::vector<double> transform;
    /// Bra-centre and ket-centre derivative transforms (axes x, y, z each),
    /// each in the one-tier-extended Hermite order; empty unless requested.
    std::array<std::vector<double>, 6> derivativeTransform;
};

struct SnkKernelPair {
    bool fastSupported = false;
    std::size_t shellA = 0;
    std::size_t shellB = 0;
    int la = 0;
    int lb = 0;
    int lTotal = 0;
    int nHerm = 0;
    int nHermExt = 0;
    std::size_t nAngA = 0;
    std::size_t nAngB = 0;
    std::size_t nFuncsA = 0;
    std::size_t nFuncsB = 0;
    std::vector<SnkKernelPrim> prims;
    /// For each transform Hermite slot h, the indices of h + e_x, h + e_y
    /// and h + e_z in the one-tier-extended Hermite order.
    std::vector<std::array<int, 3>> hermiteShift;
};

void AccumulateSnkTransform(const internal::MdShellContractions& shellA,
                            const internal::MdShellContractions& shellB,
                            std::size_t primA,
                            std::size_t primB,
                            const SnkKernelPair& pair,
                            double prefactor,
                            const std::vector<double>& folded,
                            const std::vector<std::array<int, 3>>& order,
                            int foldedHermiteCount,
                            std::vector<double>& transform) {
    const int nAngA = static_cast<int>(pair.nAngA);
    const int nAngB = static_cast<int>(pair.nAngB);
    const std::size_t nHermTarget = order.size();

    for (std::size_t rowA = 0; rowA < shellA.rows; ++rowA)
    {
        const double coeffA = shellA.normalized[rowA][primA];

        if (coeffA == 0.0)
        {
            continue;
        }

        for (std::size_t rowB = 0; rowB < shellB.rows; ++rowB)
        {
            const double coeffB = shellB.normalized[rowB][primB];

            if (coeffB == 0.0)
            {
                continue;
            }

            const double weight = prefactor * coeffA * coeffB;

            for (int fa = 0; fa < nAngA; ++fa)
            {
                const std::size_t fA = rowA * pair.nAngA + static_cast<std::size_t>(fa);

                for (int fb = 0; fb < nAngB; ++fb)
                {
                    const std::size_t fB = rowB * pair.nAngB + static_cast<std::size_t>(fb);
                    const std::size_t functionPair = fA * pair.nFuncsB + fB;
                    const double* source =
                        folded.data() +
                        (static_cast<std::size_t>(fa) * pair.nAngB + static_cast<std::size_t>(fb)) *
                            static_cast<std::size_t>(foldedHermiteCount);
                    double* target = transform.data() + functionPair * nHermTarget;

                    for (std::size_t h = 0; h < nHermTarget; ++h)
                    {
                        const std::array<int, 3>& t = order[h];
                        const int qcxIndex = internal::Hermite3DIndex(t[0], t[1], t[2]);
                        target[h] += weight * source[static_cast<std::size_t>(qcxIndex)];
                    }
                }
            }
        }
    }
}

std::vector<SnkKernelPair> BuildSnkKernelPairs(const std::vector<internal::MdShellInput>& shells,
                                               const std::vector<SnkShellData>& meta,
                                               const SnkFilteredPairList& filtered,
                                               bool needDerivatives) {
    std::vector<SnkKernelPair> kernelPairs;
    kernelPairs.reserve(filtered.pairs.size());

    for (std::size_t slot = 0; slot < filtered.pairs.size(); ++slot)
    {
        const ShellPairIndex& pairIndex = filtered.pairs[slot];
        const internal::MdShellContractions& shellA = shells[pairIndex.i].contractions;
        const internal::MdShellContractions& shellB = shells[pairIndex.j].contractions;
        const int la = shellA.angularMomentum;
        const int lb = shellB.angularMomentum;
        const int lTotal = la + lb;
        SnkKernelPair pair;
        pair.shellA = pairIndex.i;
        pair.shellB = pairIndex.j;
        pair.la = la;
        pair.lb = lb;
        pair.lTotal = lTotal;
        pair.nAngA = shellA.isSpherical ? static_cast<std::size_t>(2 * la + 1)
                                        : static_cast<std::size_t>((la + 1) * (la + 2) / 2);
        pair.nAngB = shellB.isSpherical ? static_cast<std::size_t>(2 * lb + 1)
                                        : static_cast<std::size_t>((lb + 1) * (lb + 2) / 2);
        pair.nFuncsA = meta[pairIndex.i].functions;
        pair.nFuncsB = meta[pairIndex.j].functions;

        if (lTotal > kSnkKernelMaxL || pair.nFuncsA * pair.nFuncsB > kSnkKernelMaxPairFunctions)
        {
            kernelPairs.push_back(std::move(pair));
            continue;
        }

        pair.fastSupported = true;
        const auto order = SnkProtoHermiteOrder(lTotal);
        const auto orderExt = SnkProtoHermiteOrder(lTotal + 1);
        pair.nHerm = static_cast<int>(order.size());
        pair.nHermExt = static_cast<int>(orderExt.size());
        const int nHerm = pair.nHerm;
        const int nHermExt = pair.nHermExt;
        pair.hermiteShift.resize(order.size());

        for (std::size_t h = 0; h < order.size(); ++h)
        {
            const std::array<int, 3>& t = order[h];
            pair.hermiteShift[h] = {SnkProtoHermiteIndex(t[0] + 1, t[1], t[2]),
                                    SnkProtoHermiteIndex(t[0], t[1] + 1, t[2]),
                                    SnkProtoHermiteIndex(t[0], t[1], t[2] + 1)};
        }

        const std::array<double, 3> centerA = meta[pairIndex.i].center;
        const std::array<double, 3> centerB = meta[pairIndex.j].center;
        const double dx = centerA[0] - centerB[0];
        const double dy = centerA[1] - centerB[1];
        const double dz = centerA[2] - centerB[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        const int foldedExtHermiteCount = internal::Hermite3DCount(lTotal + 1);
        std::vector<double> folded;

        for (std::size_t primA = 0; primA < shellA.exponents.size(); ++primA)
        {
            const double a = shellA.exponents[primA];

            for (std::size_t primB = 0; primB < shellB.exponents.size(); ++primB)
            {
                const double b = shellB.exponents[primB];
                const double p = a + b;
                const std::array<double, 3> productCenter = {(a * centerA[0] + b * centerB[0]) / p,
                                                             (a * centerA[1] + b * centerB[1]) / p,
                                                             (a * centerA[2] + b * centerB[2]) / p};
                const std::array<double, 3> shiftA = {productCenter[0] - centerA[0],
                                                      productCenter[1] - centerA[1],
                                                      productCenter[2] - centerA[2]};
                const std::array<double, 3> shiftB = {productCenter[0] - centerB[0],
                                                      productCenter[1] - centerB[1],
                                                      productCenter[2] - centerB[2]};
                const auto tables = internal::BuildPerAxisTables(la, lb, shiftA, shiftB, p);
                internal::FoldPairETable(
                    la, lb, 0, tables, shellA.isSpherical, shellB.isSpherical, folded);
                const double prefactor = (2.0 * std::numbers::pi / p) * std::exp(-(a * b / p) * r2);
                SnkKernelPrim prim;
                prim.p = p;
                prim.exponentA = a;
                prim.exponentB = b;
                prim.center = productCenter;
                prim.shiftA = shiftA;
                prim.shiftB = shiftB;
                prim.transform.assign(pair.nFuncsA * pair.nFuncsB * static_cast<std::size_t>(nHerm),
                                      0.0);
                AccumulateSnkTransform(shellA,
                                       shellB,
                                       primA,
                                       primB,
                                       pair,
                                       prefactor,
                                       folded,
                                       order,
                                       internal::Hermite3DCount(lTotal),
                                       prim.transform);

                if (needDerivatives)
                {
                    std::array<internal::PerAxisETable, 3> derivativeTables;
                    std::vector<double> operatorScratch;
                    std::vector<double> foldedDerivative;
                    const int tMax = lTotal + 1;

                    for (int axis = 0; axis < 3; ++axis)
                    {
                        const int extentA = la + 1;
                        const int extentB = lb;

                        for (int d = 0; d < 3; ++d)
                        {
                            derivativeTables[static_cast<std::size_t>(d)].Reset(extentA, extentB);
                            internal::FillPerAxisTable(
                                extentA,
                                extentB,
                                shiftA,
                                shiftB,
                                p,
                                d,
                                derivativeTables[static_cast<std::size_t>(d)]);
                        }

                        internal::ApplyDerivativeOperator(
                            derivativeTables[static_cast<std::size_t>(axis)],
                            true,
                            a,
                            la,
                            lb,
                            extentB,
                            tMax,
                            operatorScratch);
                        internal::FoldPairETable(la,
                                                 lb,
                                                 1,
                                                 derivativeTables,
                                                 shellA.isSpherical,
                                                 shellB.isSpherical,
                                                 foldedDerivative);
                        prim.derivativeTransform[static_cast<std::size_t>(axis)].assign(
                            pair.nFuncsA * pair.nFuncsB * static_cast<std::size_t>(nHermExt), 0.0);
                        AccumulateSnkTransform(
                            shellA,
                            shellB,
                            primA,
                            primB,
                            pair,
                            prefactor,
                            foldedDerivative,
                            orderExt,
                            foldedExtHermiteCount,
                            prim.derivativeTransform[static_cast<std::size_t>(axis)]);
                    }

                    for (int axis = 0; axis < 3; ++axis)
                    {
                        const int extentA = la;
                        const int extentB = lb + 1;

                        for (int d = 0; d < 3; ++d)
                        {
                            derivativeTables[static_cast<std::size_t>(d)].Reset(extentA, extentB);
                            internal::FillPerAxisTable(
                                extentA,
                                extentB,
                                shiftA,
                                shiftB,
                                p,
                                d,
                                derivativeTables[static_cast<std::size_t>(d)]);
                        }

                        internal::ApplyDerivativeOperator(
                            derivativeTables[static_cast<std::size_t>(axis)],
                            false,
                            b,
                            la,
                            lb,
                            extentB,
                            tMax,
                            operatorScratch);
                        internal::FoldPairETable(la,
                                                 lb,
                                                 1,
                                                 derivativeTables,
                                                 shellA.isSpherical,
                                                 shellB.isSpherical,
                                                 foldedDerivative);
                        prim.derivativeTransform[static_cast<std::size_t>(3 + axis)].assign(
                            pair.nFuncsA * pair.nFuncsB * static_cast<std::size_t>(nHermExt), 0.0);
                        AccumulateSnkTransform(
                            shellA,
                            shellB,
                            primA,
                            primB,
                            pair,
                            prefactor,
                            foldedDerivative,
                            orderExt,
                            foldedExtHermiteCount,
                            prim.derivativeTransform[static_cast<std::size_t>(3 + axis)]);
                    }
                }

                pair.prims.push_back(std::move(prim));
            }
        }

        kernelPairs.push_back(std::move(pair));
    }

    return kernelPairs;
}

template <int L>
void SnkHermiteBatch(const SnkKernelPrim& prim,
                     const double* xs,
                     const double* ys,
                     const double* zs,
                     int np,
                     double (*R)[kSnkKernelPoints]) {
    constexpr int kNHerm = SnkProtoHermiteCount(L);
    const SnkBoysTable& table = SnkGetBoysTable();
    alignas(64) double xbuf[kSnkKernelPoints];
    alignas(64) double ybuf[kSnkKernelPoints];
    alignas(64) double zbuf[kSnkKernelPoints];
    alignas(64) double tbuf[kSnkKernelPoints];
    alignas(64) double exbuf[kSnkKernelPoints];
    alignas(64) double boys[L + 1][kSnkKernelPoints];
    const double p = prim.p;
    const double m2 = -2.0 * p;

    for (int g = 0; g < np; ++g)
    {
        xbuf[g] = prim.center[0] - xs[g];
        ybuf[g] = prim.center[1] - ys[g];
        zbuf[g] = prim.center[2] - zs[g];
        const double t = p * (xbuf[g] * xbuf[g] + ybuf[g] * ybuf[g] + zbuf[g] * zbuf[g]);
        tbuf[g] = t;
        exbuf[g] = std::exp(-t);
    }

    const double* rows[kSnkBoysNT];

    for (int k = 0; k < kSnkBoysNT; ++k)
    {
        rows[k] = table.values[L + k];
    }

    for (int g = 0; g < np; ++g)
    {
        const double clamped = tbuf[g] < kSnkBoysXM ? tbuf[g] : kSnkBoysXM;
        const int i = static_cast<int>(clamped * (1.0 / kSnkBoysDX) + 0.5);
        const double d = static_cast<double>(i) * kSnkBoysDX - clamped;
        double s = rows[7][i];
        s = rows[6][i] + s * d * (1.0 / 7.0);
        s = rows[5][i] + s * d * (1.0 / 6.0);
        s = rows[4][i] + s * d * 0.2;
        s = rows[3][i] + s * d * 0.25;
        s = rows[2][i] + s * d * (1.0 / 3.0);
        s = rows[1][i] + s * d * 0.5;
        s = rows[0][i] + s * d;
        boys[L][g] = s;
    }

    for (int m = L; m > 0; --m)
    {
        for (int g = 0; g < np; ++g)
        {
            boys[m - 1][g] =
                (2.0 * tbuf[g] * boys[m][g] + exbuf[g]) / static_cast<double>(2 * m - 1);
        }
    }

    bool far = false;

    for (int g = 0; g < np; ++g)
    {
        far = far || tbuf[g] >= kSnkBoysXM;
    }

    if (far)
    {
        for (int g = 0; g < np; ++g)
        {
            if (tbuf[g] >= kSnkBoysXM)
            {
                double f = 0.5 * std::sqrt(std::numbers::pi / tbuf[g]);

                for (int m = 0; m <= L; ++m)
                {
                    boys[m][g] = f;
                    f *= static_cast<double>(2 * m + 1) / (2.0 * tbuf[g]);
                }
            }
        }
    }

    double factor = 1.0;

    for (int m = 0; m <= L; ++m)
    {
        for (int g = 0; g < np; ++g)
        {
            boys[m][g] *= factor;
        }

        factor *= m2;
    }

    if constexpr (L == 0)
    {
        std::memcpy(R[0], boys[0], sizeof(double) * static_cast<std::size_t>(np));
        return;
    } else
    {
        alignas(64) static thread_local double W[2][kNHerm][kSnkKernelPoints];
        const std::vector<std::array<int, 3>> order = SnkProtoHermiteOrder(L);
        int current = 0;
        std::memcpy(W[0][0], boys[L], sizeof(double) * static_cast<std::size_t>(np));

        for (int m = L - 1; m >= 0; --m)
        {
            auto* source = W[current];
            auto* target = m != 0 ? W[current ^ 1] : R;
            std::memcpy(target[0], boys[m], sizeof(double) * static_cast<std::size_t>(np));
            const int H = SnkProtoHermiteCount(L - m);

            for (int h = 1; h < H; ++h)
            {
                const auto k = order[static_cast<std::size_t>(h)];
                const double* coordinatePointer = nullptr;
                const double* a = nullptr;
                const double* b = nullptr;
                double coefficient = 0.0;

                if (k[0] != 0)
                {
                    coordinatePointer = xbuf;
                    a = source[SnkProtoHermiteIndex(k[0] - 1, k[1], k[2])];

                    if (k[0] > 1)
                    {
                        b = source[SnkProtoHermiteIndex(k[0] - 2, k[1], k[2])];
                        coefficient = static_cast<double>(k[0] - 1);
                    }
                } else if (k[1] != 0)
                {
                    coordinatePointer = ybuf;
                    a = source[SnkProtoHermiteIndex(k[0], k[1] - 1, k[2])];

                    if (k[1] > 1)
                    {
                        b = source[SnkProtoHermiteIndex(k[0], k[1] - 2, k[2])];
                        coefficient = static_cast<double>(k[1] - 1);
                    }
                } else
                {
                    coordinatePointer = zbuf;
                    a = source[SnkProtoHermiteIndex(k[0], k[1], k[2] - 1)];

                    if (k[2] > 1)
                    {
                        b = source[SnkProtoHermiteIndex(k[0], k[1], k[2] - 2)];
                        coefficient = static_cast<double>(k[2] - 1);
                    }
                }

                double* row = target[h];

                if (b != nullptr)
                {
                    for (int g = 0; g < np; ++g)
                    {
                        row[g] = coordinatePointer[g] * a[g] + coefficient * b[g];
                    }
                } else
                {
                    for (int g = 0; g < np; ++g)
                    {
                        row[g] = coordinatePointer[g] * a[g];
                    }
                }
            }

            current ^= 1;
        }
    }
}

template <int L>
void SnkEvaluatePotentialFixed(const SnkKernelPair& pair,
                               const double* xs,
                               const double* ys,
                               const double* zs,
                               int np,
                               double* V) {
    constexpr int kNHerm = SnkProtoHermiteCount(L);
    alignas(64) static thread_local double R[kNHerm][kSnkKernelPoints];
    const std::size_t functionCount = pair.nFuncsA * pair.nFuncsB;
    std::fill(V, V + functionCount * static_cast<std::size_t>(np), 0.0);

    for (const SnkKernelPrim& prim : pair.prims)
    {
        SnkHermiteBatch<L>(prim, xs, ys, zs, np, R);

        for (std::size_t f = 0; f < functionCount; ++f)
        {
            double* v = V + f * static_cast<std::size_t>(np);
            const double* e = prim.transform.data() + f * static_cast<std::size_t>(kNHerm);

            for (int h = 0; h + 3 < kNHerm; h += 4)
            {
                const double a = e[h];
                const double b = e[h + 1];
                const double c = e[h + 2];
                const double d = e[h + 3];

                if (a == 0.0 && b == 0.0 && c == 0.0 && d == 0.0)
                {
                    continue;
                }

                const double* rh0 = R[h];
                const double* rh1 = R[h + 1];
                const double* rh2 = R[h + 2];
                const double* rh3 = R[h + 3];

                for (int g = 0; g < np; ++g)
                {
                    v[g] += a * rh0[g] + b * rh1[g] + c * rh2[g] + d * rh3[g];
                }
            }

            for (int h = kNHerm - (kNHerm % 4); h < kNHerm; ++h)
            {
                const double a = e[h];

                if (a == 0.0)
                {
                    continue;
                }

                const double* rh = R[h];

                for (int g = 0; g < np; ++g)
                {
                    v[g] += a * rh[g];
                }
            }
        }
    }
}

bool SnkEvaluatePotential(const SnkKernelPair& pair,
                          const double* xs,
                          const double* ys,
                          const double* zs,
                          int np,
                          double* V) {
    switch (pair.lTotal)
    {
    case 0:
        SnkEvaluatePotentialFixed<0>(pair, xs, ys, zs, np, V);
        return true;
    case 1:
        SnkEvaluatePotentialFixed<1>(pair, xs, ys, zs, np, V);
        return true;
    case 2:
        SnkEvaluatePotentialFixed<2>(pair, xs, ys, zs, np, V);
        return true;
    case 3:
        SnkEvaluatePotentialFixed<3>(pair, xs, ys, zs, np, V);
        return true;
    case 4:
        SnkEvaluatePotentialFixed<4>(pair, xs, ys, zs, np, V);
        return true;
    case 5:
        SnkEvaluatePotentialFixed<5>(pair, xs, ys, zs, np, V);
        return true;
    case 6:
        SnkEvaluatePotentialFixed<6>(pair, xs, ys, zs, np, V);
        return true;
    case 7:
        SnkEvaluatePotentialFixed<7>(pair, xs, ys, zs, np, V);
        return true;
    case 8:
        SnkEvaluatePotentialFixed<8>(pair, xs, ys, zs, np, V);
        return true;
    default:
        return false;
    }
}

// Evaluates the positive pair-potential block V(fa, fb; g) and its
// derivatives with respect to the bra centre A, the ket centre B and the
// point source g. The value and point derivative reuse the plain transform;
// the bra and ket derivatives contract their prebuilt one-tier-extended
// derivative transforms against the same extended Hermite table R, where
// dR_h/du_a = R_{h + e_a} with u = P - g gives dV/dg_a = -sum T_h R_{h+e_a}.
// dA/dB/dG are laid out axis-major as 3 * functionCount * np.
template <int L>
void SnkEvaluatePotentialDerivativesFixed(const SnkKernelPair& pair,
                                          const double* xs,
                                          const double* ys,
                                          const double* zs,
                                          int np,
                                          double* V,
                                          double* dA,
                                          double* dB,
                                          double* dG) {
    constexpr int kNHerm = SnkProtoHermiteCount(L);
    constexpr int kNHermExt = SnkProtoHermiteCount(L + 1);
    alignas(64) static thread_local double R[kNHermExt][kSnkKernelPoints];
    const std::size_t functionCount = pair.nFuncsA * pair.nFuncsB;
    const std::size_t stride = static_cast<std::size_t>(np);
    std::fill(V, V + functionCount * stride, 0.0);
    std::fill(dA, dA + 3 * functionCount * stride, 0.0);
    std::fill(dB, dB + 3 * functionCount * stride, 0.0);
    std::fill(dG, dG + 3 * functionCount * stride, 0.0);

    for (const SnkKernelPrim& prim : pair.prims)
    {
        SnkHermiteBatch<L + 1>(prim, xs, ys, zs, np, R);

        for (std::size_t f = 0; f < functionCount; ++f)
        {
            const double* e = prim.transform.data() + f * static_cast<std::size_t>(kNHerm);
            double* vRow = V + f * stride;

            for (int h = 0; h < kNHerm; ++h)
            {
                const double c = e[h];

                if (c == 0.0)
                {
                    continue;
                }

                const double* rh = R[h];

                for (int g = 0; g < np; ++g)
                {
                    vRow[g] += c * rh[g];
                }
            }

            for (int axis = 0; axis < 3; ++axis)
            {
                double* dGRow = dG + (static_cast<std::size_t>(axis) * functionCount + f) * stride;

                for (int h = 0; h < kNHerm; ++h)
                {
                    const double c = e[h];

                    if (c == 0.0)
                    {
                        continue;
                    }

                    const double* rh = R[pair.hermiteShift[static_cast<std::size_t>(h)][axis]];

                    for (int g = 0; g < np; ++g)
                    {
                        dGRow[g] -= c * rh[g];
                    }
                }
            }

            for (int axis = 0; axis < 3; ++axis)
            {
                const std::vector<double>& braTransform =
                    prim.derivativeTransform[static_cast<std::size_t>(axis)];
                double* dARow = dA + (static_cast<std::size_t>(axis) * functionCount + f) * stride;

                if (!braTransform.empty())
                {
                    const double* de =
                        braTransform.data() + f * static_cast<std::size_t>(kNHermExt);

                    for (int h = 0; h < kNHermExt; ++h)
                    {
                        const double c = de[h];

                        if (c == 0.0)
                        {
                            continue;
                        }

                        const double* rh = R[h];

                        for (int g = 0; g < np; ++g)
                        {
                            dARow[g] += c * rh[g];
                        }
                    }
                }

                const std::vector<double>& ketTransform =
                    prim.derivativeTransform[static_cast<std::size_t>(3 + axis)];
                double* dBRow = dB + (static_cast<std::size_t>(axis) * functionCount + f) * stride;

                if (!ketTransform.empty())
                {
                    const double* de =
                        ketTransform.data() + f * static_cast<std::size_t>(kNHermExt);

                    for (int h = 0; h < kNHermExt; ++h)
                    {
                        const double c = de[h];

                        if (c == 0.0)
                        {
                            continue;
                        }

                        const double* rh = R[h];

                        for (int g = 0; g < np; ++g)
                        {
                            dBRow[g] += c * rh[g];
                        }
                    }
                }
            }
        }
    }
}

bool SnkEvaluatePotentialDerivatives(const SnkKernelPair& pair,
                                     const double* xs,
                                     const double* ys,
                                     const double* zs,
                                     int np,
                                     double* V,
                                     double* dA,
                                     double* dB,
                                     double* dG) {
    switch (pair.lTotal)
    {
    case 0:
        SnkEvaluatePotentialDerivativesFixed<0>(pair, xs, ys, zs, np, V, dA, dB, dG);
        return true;
    case 1:
        SnkEvaluatePotentialDerivativesFixed<1>(pair, xs, ys, zs, np, V, dA, dB, dG);
        return true;
    case 2:
        SnkEvaluatePotentialDerivativesFixed<2>(pair, xs, ys, zs, np, V, dA, dB, dG);
        return true;
    case 3:
        SnkEvaluatePotentialDerivativesFixed<3>(pair, xs, ys, zs, np, V, dA, dB, dG);
        return true;
    case 4:
        SnkEvaluatePotentialDerivativesFixed<4>(pair, xs, ys, zs, np, V, dA, dB, dG);
        return true;
    case 5:
        SnkEvaluatePotentialDerivativesFixed<5>(pair, xs, ys, zs, np, V, dA, dB, dG);
        return true;
    case 6:
        SnkEvaluatePotentialDerivativesFixed<6>(pair, xs, ys, zs, np, V, dA, dB, dG);
        return true;
    case 7:
        SnkEvaluatePotentialDerivativesFixed<7>(pair, xs, ys, zs, np, V, dA, dB, dG);
        return true;
    case 8:
        SnkEvaluatePotentialDerivativesFixed<8>(pair, xs, ys, zs, np, V, dA, dB, dG);
        return true;
    default:
        return false;
    }
}

void SnkContractKernelPair(const SnkKernelPair& pair,
                           std::vector<SnkPanelBatchData>& panels,
                           const double* V,
                           int np) {
    const std::size_t nA = pair.nFuncsA;
    const std::size_t nB = pair.nFuncsB;
    const std::size_t stride = static_cast<std::size_t>(np);

    for (SnkPanelBatchData& panel : panels)
    {
        const bool activeA = panel.active[pair.shellA] != 0;
        const bool activeB = panel.active[pair.shellB] != 0;

        if (!activeA && !activeB)
        {
            continue;
        }

        if (pair.shellA == pair.shellB)
        {
            if (!activeA || panel.fRowStart[pair.shellA] < 0 || panel.gRowStart[pair.shellA] < 0)
            {
                continue;
            }

            const double* fBlock =
                panel.f.data() + static_cast<std::size_t>(panel.fRowStart[pair.shellA]) * stride;
            double* gBlock =
                panel.g.data() + static_cast<std::size_t>(panel.gRowStart[pair.shellA]) * stride;

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                double* gRow = gBlock + fa * stride;

                for (std::size_t fb = 0; fb < nB; ++fb)
                {
                    const double* v = V + (fa * nB + fb) * stride;
                    const double* fRow = fBlock + fb * stride;

                    for (int g = 0; g < np; ++g)
                    {
                        gRow[g] += v[g] * fRow[g];
                    }
                }
            }

            continue;
        }

        if (activeB && panel.fRowStart[pair.shellB] >= 0 && panel.gRowStart[pair.shellA] >= 0)
        {
            const double* fBlock =
                panel.f.data() + static_cast<std::size_t>(panel.fRowStart[pair.shellB]) * stride;
            double* gBlock =
                panel.g.data() + static_cast<std::size_t>(panel.gRowStart[pair.shellA]) * stride;

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                double* gRow = gBlock + fa * stride;

                for (std::size_t fb = 0; fb < nB; ++fb)
                {
                    const double* v = V + (fa * nB + fb) * stride;
                    const double* fRow = fBlock + fb * stride;

                    for (int g = 0; g < np; ++g)
                    {
                        gRow[g] += v[g] * fRow[g];
                    }
                }
            }
        }

        if (activeA && panel.fRowStart[pair.shellA] >= 0 && panel.gRowStart[pair.shellB] >= 0)
        {
            const double* fBlock =
                panel.f.data() + static_cast<std::size_t>(panel.fRowStart[pair.shellA]) * stride;
            double* gBlock =
                panel.g.data() + static_cast<std::size_t>(panel.gRowStart[pair.shellB]) * stride;

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                const double* fRow = fBlock + fa * stride;

                for (std::size_t fb = 0; fb < nB; ++fb)
                {
                    const double* v = V + (fa * nB + fb) * stride;
                    double* gRow = gBlock + fb * stride;

                    for (int g = 0; g < np; ++g)
                    {
                        gRow[g] += v[g] * fRow[g];
                    }
                }
            }
        }
    }
}

// Contracts the positive potential block against the full F rows into the
// active-destination rows of G_full = V F (the M * G_full term of the
// density-screen derivative), over the retained pair slots only.
void SnkContractKernelPairFullG(const SnkKernelPair& pair,
                                const std::vector<SnkShellData>& meta,
                                const std::vector<SnkPanelBatchData>& panels,
                                const double* V,
                                int np,
                                std::vector<SnkRowMatrix>& gFullActive) {
    const std::size_t nA = pair.nFuncsA;
    const std::size_t nB = pair.nFuncsB;
    const std::size_t stride = static_cast<std::size_t>(np);

    for (std::size_t p = 0; p < panels.size(); ++p)
    {
        const SnkPanelBatchData& panel = panels[p];
        const bool activeA = panel.active[pair.shellA] != 0;
        const bool activeB = panel.active[pair.shellB] != 0;

        if (pair.shellA == pair.shellB)
        {
            if (!activeA || panel.fRowStart[pair.shellA] < 0)
            {
                continue;
            }

            const double* fBlock =
                panel.f.data() + static_cast<std::size_t>(panel.fRowStart[pair.shellA]) * stride;
            double* gBlock = gFullActive[p].data() + meta[pair.shellA].offset * stride;

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                double* gRow = gBlock + fa * stride;

                for (std::size_t fb = 0; fb < nB; ++fb)
                {
                    const double* v = V + (fa * nB + fb) * stride;
                    const double* fRow = fBlock + fb * stride;

                    for (int g = 0; g < np; ++g)
                    {
                        gRow[g] += v[g] * fRow[g];
                    }
                }
            }

            continue;
        }

        if (activeA && panel.fRowStart[pair.shellB] >= 0)
        {
            const double* fBlock =
                panel.f.data() + static_cast<std::size_t>(panel.fRowStart[pair.shellB]) * stride;
            double* gBlock = gFullActive[p].data() + meta[pair.shellA].offset * stride;

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                double* gRow = gBlock + fa * stride;

                for (std::size_t fb = 0; fb < nB; ++fb)
                {
                    const double* v = V + (fa * nB + fb) * stride;
                    const double* fRow = fBlock + fb * stride;

                    for (int g = 0; g < np; ++g)
                    {
                        gRow[g] += v[g] * fRow[g];
                    }
                }
            }
        }

        if (activeB && panel.fRowStart[pair.shellA] >= 0)
        {
            const double* fBlock =
                panel.f.data() + static_cast<std::size_t>(panel.fRowStart[pair.shellA]) * stride;
            double* gBlock = gFullActive[p].data() + meta[pair.shellB].offset * stride;

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                const double* fRow = fBlock + fa * stride;

                for (std::size_t fb = 0; fb < nB; ++fb)
                {
                    const double* v = V + (fa * nB + fb) * stride;
                    double* gRow = gBlock + fb * stride;

                    for (int g = 0; g < np; ++g)
                    {
                        gRow[g] += v[g] * fRow[g];
                    }
                }
            }
        }
    }
}

// Contracts the positive potential derivative blocks into batch-local direct
// gradient accumulators: atomGradients stores the direct potential derivative
// contribution to the atom coordinates (per density panel), pointGradients
// the point-source contribution indexed by kept point and Cartesian axis, and
// weightAdjoints the direct weight derivative -1/4 sum F V F per kept point.
// The sign mirrors the dense pointwise-builders path: BuildNuclearPair carries
// -V, so its derivative contracts with the opposite sign to dV here.
void SnkContractKernelPairDerivatives(const SnkKernelPair& pair,
                                      std::size_t braAtom,
                                      std::size_t ketAtom,
                                      const SnkBatchX& batchX,
                                      std::vector<SnkPanelBatchData>& panels,
                                      const double* V,
                                      const double* dA,
                                      const double* dB,
                                      const double* dG,
                                      std::vector<Eigen::VectorXd>& atomGradients,
                                      std::vector<std::vector<double>>& pointGradients,
                                      std::vector<std::vector<double>>& weightAdjoints) {
    const std::size_t nA = pair.nFuncsA;
    const std::size_t nB = pair.nFuncsB;
    const std::size_t functionCount = nA * nB;
    const std::size_t np = batchX.pointCount;
    const std::size_t stride = np;

    for (std::size_t panelIndex = 0; panelIndex < panels.size(); ++panelIndex)
    {
        SnkPanelBatchData& panel = panels[panelIndex];
        const int rowA = panel.fRowStart[pair.shellA];
        const int rowB = panel.fRowStart[pair.shellB];

        if (rowA < 0 || rowB < 0)
        {
            continue;
        }

        const bool activeA = panel.active[pair.shellA] != 0;
        const bool activeB = panel.active[pair.shellB] != 0;
        double multiplicity = 0.0;

        if (pair.shellA == pair.shellB)
        {
            if (activeA)
            {
                multiplicity = 1.0;
            }
        } else
        {
            if (activeA)
            {
                multiplicity += 1.0;
            }

            if (activeB)
            {
                multiplicity += 1.0;
            }
        }

        if (multiplicity == 0.0)
        {
            continue;
        }

        const double* fA = panel.f.data() + static_cast<std::size_t>(rowA) * np;
        const double* fB = panel.f.data() + static_cast<std::size_t>(rowB) * np;
        Eigen::VectorXd& atomGradient = atomGradients[panelIndex];
        std::vector<double>& pointGradient = pointGradients[panelIndex];
        std::vector<double>& weightAdjoint = weightAdjoints[panelIndex];

        for (std::size_t g = 0; g < np; ++g)
        {
            double cV = 0.0;
            std::array<double, 3> cDA{};
            std::array<double, 3> cDB{};
            std::array<double, 3> cDG{};

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                const double faValue = fA[fa * stride + g];

                for (std::size_t fb = 0; fb < nB; ++fb)
                {
                    const double product = faValue * fB[fb * stride + g];
                    const std::size_t f = fa * nB + fb;
                    cV += product * V[f * stride + g];

                    for (std::size_t axis = 0; axis < 3; ++axis)
                    {
                        const std::size_t base = (axis * functionCount + f) * stride + g;
                        cDA[axis] += product * dA[base];
                        cDB[axis] += product * dB[base];
                        cDG[axis] += product * dG[base];
                    }
                }
            }

            const std::size_t keptPoint = batchX.pointIndices[g];
            weightAdjoint[keptPoint] += -0.25 * multiplicity * cV;
            const double scaled = -0.25 * multiplicity * batchX.weights[g];

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                pointGradient[keptPoint * 3 + axis] += scaled * cDG[axis];
                atomGradient(static_cast<Eigen::Index>(3 * braAtom + axis)) += scaled * cDA[axis];
                atomGradient(static_cast<Eigen::Index>(3 * ketAtom + axis)) += scaled * cDB[axis];
            }
        }
    }
}

double SnkPairBatchPotentialBound(const SnkPairPotentialEnvelope& envelope, const SnkBatch& batch) {
    double total = 0.0;

    for (const SnkPairBoundTerm& term : envelope.terms)
    {
        const double dx = term.center[0] - batch.center[0];
        const double dy = term.center[1] - batch.center[1];
        const double dz = term.center[2] - batch.center[2];
        const double distance = std::sqrt(dx * dx + dy * dy + dz * dz) - batch.radius;
        const double p = term.exponent;
        const double centerBound = 2.0 * std::numbers::pi / p;

        if (distance <= 0.0)
        {
            total += term.prefactor * centerBound;
        } else
        {
            const double farBound = std::pow(std::numbers::pi / p, 1.5) / distance;
            total += term.prefactor * std::min(centerBound, farBound);
        }
    }

    return total;
}

void ApplySnkKScreen(const SnkFilteredPairList& filtered,
                     const std::vector<SnkPanelBatchData>& panels,
                     const SnkBatchX& batchX,
                     const SnkBatch& batch,
                     double kThreshold,
                     SnkBatchPlan& plan,
                     const std::vector<SnkShellData>& meta,
                     std::size_t& kSkippedPairSlots,
                     std::optional<double>& minKMargin,
                     double& omittedEnergyBound) {
    if (kThreshold <= 0.0 || plan.pairSlots.empty())
    {
        return;
    }

    double weightTimesX = 0.0;
    double sumAbsWeights = 0.0;
    const std::size_t rowCount = static_cast<std::size_t>(batchX.x.rows());
    const std::size_t pointCount = batchX.pointCount;

    for (std::size_t g = 0; g < pointCount; ++g)
    {
        double maxX = 0.0;

        for (std::size_t row = 0; row < rowCount; ++row)
        {
            maxX = std::max(maxX, std::abs(batchX.x.data()[row * pointCount + g]));
        }

        weightTimesX = std::max(weightTimesX, std::abs(batchX.weights[g]) * maxX);
        sumAbsWeights += std::abs(batchX.weights[g]);
    }

    if (!(weightTimesX > 0.0))
    {
        kSkippedPairSlots += plan.pairSlots.size();
        SnkRecordMargin(minKMargin, kThreshold);
        plan.pairSlots.clear();
        plan.contractionsPerPoint = 0;
        plan.allPairs = false;
        return;
    }

    std::vector<std::size_t> keptPairs;
    keptPairs.reserve(plan.pairSlots.size());

    for (const std::size_t slot : plan.pairSlots)
    {
        const ShellPairIndex& pair = filtered.pairs[slot];
        const double potentialBound = SnkPairBatchPotentialBound(filtered.envelopes[slot], batch);
        double maxContributionBound = 0.0;

        if (potentialBound > 0.0)
        {
            for (const SnkPanelBatchData& panel : panels)
            {
                const bool activeI = panel.active[pair.i] != 0;
                const bool activeJ = panel.active[pair.j] != 0;

                if (!activeI && !activeJ)
                {
                    continue;
                }

                const double maxFI = activeI ? panel.fShellMax[pair.i] : 0.0;
                const double maxFJ = activeJ ? panel.fShellMax[pair.j] : 0.0;
                const double maxF = std::max(maxFI, maxFJ);
                const double contributionBound = weightTimesX * potentialBound * maxF;
                SnkRecordMargin(minKMargin, std::abs(contributionBound - kThreshold));
                maxContributionBound = std::max(maxContributionBound, contributionBound);
            }
        } else
        {
            SnkRecordMargin(minKMargin, kThreshold);
        }

        if (maxContributionBound > kThreshold)
        {
            keptPairs.push_back(slot);
        } else
        {
            ++kSkippedPairSlots;

            if (potentialBound > 0.0)
            {
                const double factor = pair.i == pair.j ? 0.25 : 0.5;
                const double functionCount = static_cast<double>(meta[pair.i].functions) *
                                             static_cast<double>(meta[pair.j].functions);

                for (const SnkPanelBatchData& panel : panels)
                {
                    omittedEnergyBound += factor * sumAbsWeights * functionCount *
                                          panel.fShellUpper[pair.i] * panel.fShellUpper[pair.j] *
                                          potentialBound;
                }
            }
        }
    }

    plan.pairSlots = std::move(keptPairs);
    plan.allPairs = false;
    plan.contractionsPerPoint = 0;

    for (const std::size_t slot : plan.pairSlots)
    {
        const ShellPairIndex& pair = filtered.pairs[slot];

        for (const SnkPanelBatchData& panel : panels)
        {
            const bool activeI = panel.active[pair.i] != 0;
            const bool activeJ = panel.active[pair.j] != 0;

            if (pair.i == pair.j)
            {
                if (activeI)
                {
                    ++plan.contractionsPerPoint;
                }
            } else
            {
                plan.contractionsPerPoint += static_cast<std::size_t>(activeI ? 1 : 0) +
                                             static_cast<std::size_t>(activeJ ? 1 : 0);
            }
        }
    }
}

struct SnkCoreGradientOutput {
    /// One entry per density panel, 3N direct potential basis-centre gradient
    /// accumulators (already signed as gradient contributions).
    std::vector<Eigen::VectorXd> atomPotentialGradient;
    /// One entry per density panel, keptPoints * 3 direct point-source
    /// gradient accumulators (already signed as gradient contributions).
    std::vector<std::vector<double>> pointPotentialGradient;
    /// One entry per density panel, keptPoints direct weight adjoints
    /// -1/4 sum F V F (the potential part, before the fit/analytic response).
    std::vector<std::vector<double>> weightAdjoint;
    /// One entry per density panel, 3N direct AO basis-centre gradient
    /// accumulators from B Q_s^T contracted with the AO spatial gradients.
    std::vector<Eigen::VectorXd> aoAtomGradient;
    /// One entry per density panel, keptPoints * 3 direct AO point-motion
    /// gradient accumulators from B Q_s^T contracted with the AO gradients.
    std::vector<std::vector<double>> aoPointGradient;
    /// Raw X^T W (M * G_full) per density panel when the density screen is
    /// active, where G_full = V F over the retained pairs and M is the active
    /// destination-shell mask; empty when the density screen is off.
    std::vector<SnkRowMatrix> rawTFull;
    /// Per kept point and shell, whether the AO screen kept that shell at the
    /// point; empty when the AO screen is off.
    std::vector<unsigned char> keptAoShellActive;
};

struct SnkCoreOutput {
    std::vector<Eigen::MatrixXd> matrices;
    /// Raw pre-fit T = X^T W G per density panel when the kernel ran.
    std::vector<SnkRowMatrix> rawT;
    /// The symmetric overlap fit state when the symmetric fit ran.
    bool fitSymmetric = false;
    Eigen::MatrixXd qs;
    Eigen::MatrixXd sNum;
    /// Grid source indices of the points kept after the weight trim, in the
    /// kept-point order used by the gradient outputs.
    std::vector<std::size_t> keptSourceIndices;
    SnkExchangeStats stats;
};

qcx::Result<SnkCoreOutput> RunSnkCore(const qcx::molecule::Molecule& molecule,
                                      const qcx::basisset::BasisSet& basisSet,
                                      std::span<const Eigen::MatrixXd> densities,
                                      const SnkGrid& grid,
                                      const SnkOptions& options,
                                      bool needKernel,
                                      SnkCoreGradientOutput* gradientOut = nullptr) {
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
        !(options.densityThreshold >= 0.0) || !std::isfinite(options.densityThreshold) ||
        !(options.pairThreshold >= 0.0) || !std::isfinite(options.pairThreshold) ||
        !(options.kThreshold >= 0.0) || !std::isfinite(options.kThreshold) ||
        options.pointBatch == 0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "sn-K options: thresholds must be finite and >= 0, and pointBatch > 0"});
    }

    if (gradientOut != nullptr && !needKernel)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "sn-K core: gradient adjoints require the potential kernel"});
    }

    auto fullPairList = BuildShellPairs(molecule, basisSet);

    if (!fullPairList.has_value())
    {
        return std::unexpected(fullPairList.error());
    }

    auto shells = internal::FlattenShells(molecule, basisSet, *fullPairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    const std::size_t n = fullPairList->functionCount;

    for (const Eigen::MatrixXd& density : densities)
    {
        if (static_cast<std::size_t>(density.rows()) != n ||
            static_cast<std::size_t>(density.cols()) != n)
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                              "density must be n x n with n the AO count"});
        }
    }

    auto metaResult = BuildSnkShellData(*shells, fullPairList->shells);

    if (!metaResult.has_value())
    {
        return std::unexpected(metaResult.error());
    }

    std::vector<SnkShellData>& meta = *metaResult;

    for (SnkShellData& shell : meta)
    {
        if (options.aoThreshold > 0.0)
        {
            if (!(shell.amplitudeBound > options.aoThreshold))
            {
                shell.cutoffSq = -1.0;
            } else
            {
                const double radius =
                    shell.extentRadius +
                    std::sqrt(std::log(shell.amplitudeBound / options.aoThreshold) /
                              shell.minExponent);
                shell.cutoffSq = radius * radius;
            }
        } else
        {
            shell.cutoffSq = -1.0;
        }
    }

    auto filtered = BuildSnkFilteredPairList(*shells, meta, *fullPairList, options.pairThreshold);
    auto evaluator = qcx::grid::AoEvaluator::Create(molecule, basisSet);

    if (!evaluator.has_value())
    {
        return std::unexpected(evaluator.error());
    }

    SnkCoreOutput output;
    SnkExchangeStats& stats = output.stats;
    stats.gridPoints = grid.points.size();
    stats.candidatePairs = filtered.candidatePairs;
    stats.pairListExcludedPairs = filtered.excludedPairs;
    stats.minPairListMargin = filtered.minPairMargin;
    std::vector<std::array<double, 3>> keptPoints;
    std::vector<double> keptWeights;
    keptPoints.reserve(grid.points.size());
    keptWeights.reserve(grid.points.size());
    output.keptSourceIndices.reserve(grid.points.size());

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
        keptWeights.push_back(weight);
        output.keptSourceIndices.push_back(p);
    }

    stats.keptPoints = keptPoints.size();
    stats.trimmedPoints = stats.gridPoints - stats.keptPoints;

    if (gradientOut != nullptr)
    {
        const std::size_t coordinateCount = 3 * molecule.AtomCount();
        gradientOut->atomPotentialGradient.assign(
            densities.size(), Eigen::VectorXd::Zero(static_cast<Eigen::Index>(coordinateCount)));
        gradientOut->pointPotentialGradient.assign(densities.size(),
                                                   std::vector<double>(keptPoints.size() * 3, 0.0));
        gradientOut->weightAdjoint.assign(densities.size(),
                                          std::vector<double>(keptPoints.size(), 0.0));
        gradientOut->aoAtomGradient.assign(
            densities.size(), Eigen::VectorXd::Zero(static_cast<Eigen::Index>(coordinateCount)));
        gradientOut->aoPointGradient.assign(densities.size(),
                                            std::vector<double>(keptPoints.size() * 3, 0.0));

        if (options.densityThreshold > 0.0)
        {
            gradientOut->rawTFull.assign(
                densities.size(),
                SnkRowMatrix::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
        }

        if (options.aoThreshold > 0.0)
        {
            gradientOut->keptAoShellActive.assign(keptPoints.size() * meta.size(), 0);
        }
    }

    const std::vector<SnkBatch> batches = BuildSnkBatches(keptPoints, options.pointBatch);
    std::vector<double> globalRow(n, 0.0);
    const bool fitSymmetric = options.overlapFit == SnkOverlapFit::kSymmetric;
    const bool needFit = fitSymmetric && (needKernel || options.densityThreshold > 0.0);
    output.fitSymmetric = needFit;
    Eigen::MatrixXd qs;
    Eigen::MatrixXd sNum;

    if (needFit)
    {
        sNum = Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

        for (const SnkBatch& batch : batches)
        {
            auto batchX = EvaluateSnkBatchX(*evaluator,
                                            meta,
                                            keptPoints,
                                            keptWeights,
                                            batch,
                                            options.aoThreshold,
                                            n,
                                            globalRow);

            if (!batchX.has_value())
            {
                return std::unexpected(batchX.error());
            }

            if (batchX->pointCount == 0)
            {
                continue;
            }

            const SnkRowMatrix& x = batchX->x;
            const std::size_t pointCount = batchX->pointCount;
            const std::size_t blockCount = batchX->blocks.size();

            for (std::size_t bi = 0; bi < blockCount; ++bi)
            {
                const SnkShellRowBlock& blockI = batchX->blocks[bi];
                const std::size_t offsetI = meta[blockI.shell].offset;

                for (std::size_t bj = bi; bj < blockCount; ++bj)
                {
                    const SnkShellRowBlock& blockJ = batchX->blocks[bj];
                    const std::size_t offsetJ = meta[blockJ.shell].offset;

                    for (std::size_t a = 0; a < blockI.functions; ++a)
                    {
                        const double* rowA = x.data() + (blockI.rowStart + a) * pointCount;
                        const std::size_t bStart = bi == bj ? a : 0;

                        for (std::size_t b = bStart; b < blockJ.functions; ++b)
                        {
                            const double* rowB = x.data() + (blockJ.rowStart + b) * pointCount;
                            double sum = 0.0;

                            for (std::size_t g = 0; g < pointCount; ++g)
                            {
                                sum += batchX->weights[g] * rowA[g] * rowB[g];
                            }

                            sNum(static_cast<Eigen::Index>(offsetI + a),
                                 static_cast<Eigen::Index>(offsetJ + b)) += sum;

                            if (bi != bj || a != b)
                            {
                                sNum(static_cast<Eigen::Index>(offsetJ + b),
                                     static_cast<Eigen::Index>(offsetI + a)) += sum;
                            }
                        }
                    }
                }
            }
        }

        auto overlapTensor = BuildOverlapMatrix(molecule, basisSet);

        if (!overlapTensor.has_value())
        {
            return std::unexpected(overlapTensor.error());
        }

        auto overlapDense = TensorToDense(*overlapTensor, n);

        if (!overlapDense.has_value())
        {
            return std::unexpected(overlapDense.error());
        }

        double maxAbsDeviation = 0.0;
        auto fit = SnkOverlapFitFromSNum(*overlapDense, sNum, &stats, &maxAbsDeviation);

        if (!fit.has_value())
        {
            return std::unexpected(fit.error());
        }

        stats.fitMaxAbsDeviation = maxAbsDeviation;
        qs = std::move(*fit);
        output.qs = qs;
        output.sNum = sNum;
    }

    std::vector<SnkDensityPanel> panels;
    panels.reserve(densities.size());

    for (const Eigen::MatrixXd& density : densities)
    {
        SnkDensityPanel panel;

        if (needFit)
        {
            panel.pPrime = qs * density;
        } else
        {
            panel.pPrime = density;
        }

        if (options.densityThreshold > 0.0)
        {
            panel.shellBound = BuildSnkShellDensityBound(panel.pPrime, meta, n);
        }

        panels.push_back(std::move(panel));
    }

    std::vector<SnkKernelPair> kernelPairs;
    std::vector<SnkRowMatrix> tPanels;

    if (needKernel)
    {
        kernelPairs = BuildSnkKernelPairs(*shells, meta, filtered, gradientOut != nullptr);

        for (const SnkKernelPair& pair : kernelPairs)
        {
            if (!pair.fastSupported)
            {
                return std::unexpected(qcx::Refuse(
                    refusal::kSnkKernelClassUnserved,
                    "sn-K kernel: shell-pair angular momentum or contraction size exceeds "
                    "the batched kernel support"));
            }
        }

        tPanels.assign(
            densities.size(),
            SnkRowMatrix::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
    }

    const std::size_t batchCount = batches.size();
    const std::size_t chunkCount = batchCount == 0 ? 0 : std::min<std::size_t>(64, batchCount);
    std::mutex addMutex;
    std::condition_variable addCv;
    std::size_t nextAdd = 0;
    std::mutex errorMutex;
    std::optional<qcx::Error> firstError;
    const bool needPairList = needKernel || options.kThreshold > 0.0;
    const bool needF = needKernel || options.kThreshold > 0.0;
    const bool retainAllF = gradientOut != nullptr && options.densityThreshold > 0.0;

    if (needF && (options.pairThreshold > 0.0 || options.kThreshold > 0.0))
    {
        stats.omittedPotentialEnergyBound = 0.0;
    }

    std::vector<std::size_t> allShells(meta.size());

    for (std::size_t s = 0; s < meta.size(); ++s)
    {
        allShells[s] = s;
    }

    std::vector<std::size_t> atomOfFunction(n, 0);

    for (std::size_t s = 0; s < meta.size(); ++s)
    {
        for (std::size_t f = 0; f < meta[s].functions; ++f)
        {
            atomOfFunction[meta[s].offset + f] = meta[s].atomIndex;
        }
    }

    qcx::backend::Backend<qcx::backend::CpuTag> backend;

    backend.ParallelForDynamic(chunkCount, [&](std::size_t chunkIndex) {
        SnkExchangeStats localStats;
        std::vector<unsigned int> pairStamp(filtered.pairs.size(), 0);
        unsigned int stamp = 0;
        std::vector<double> chunkRow(n, 0.0);
        std::vector<double> xs(kSnkKernelPoints, 0.0);
        std::vector<double> ys(kSnkKernelPoints, 0.0);
        std::vector<double> zs(kSnkKernelPoints, 0.0);
        std::vector<double> vBuffer(kSnkKernelMaxPairFunctions * kSnkKernelPoints, 0.0);
        std::vector<double> dABuffer(3 * kSnkKernelMaxPairFunctions * kSnkKernelPoints, 0.0);
        std::vector<double> dBBuffer(3 * kSnkKernelMaxPairFunctions * kSnkKernelPoints, 0.0);
        std::vector<double> dGBuffer(3 * kSnkKernelMaxPairFunctions * kSnkKernelPoints, 0.0);
        std::vector<SnkRowMatrix> localT;
        std::vector<SnkRowMatrix> localTFull;
        std::vector<Eigen::VectorXd> localAtomGradient;
        std::vector<Eigen::VectorXd> localAoAtomGradient;
        std::vector<double> aoValueBuffer(n, 0.0);
        std::vector<double> aoGradBuffer(3 * n, 0.0);
        std::vector<double> weightedG(n, 0.0);
        std::vector<double> weightedGFull(n, 0.0);
        Eigen::VectorXd adjVector(static_cast<Eigen::Index>(n));
        double localOmittedEnergyBound = 0.0;

        if (needKernel)
        {
            localT.assign(
                densities.size(),
                SnkRowMatrix::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
        }

        if (retainAllF)
        {
            localTFull.assign(
                densities.size(),
                SnkRowMatrix::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
        }

        if (gradientOut != nullptr)
        {
            localAtomGradient.assign(
                densities.size(),
                Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * molecule.AtomCount())));
            localAoAtomGradient.assign(
                densities.size(),
                Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * molecule.AtomCount())));
        }

        const std::size_t begin = chunkIndex * batchCount / chunkCount;
        const std::size_t end = (chunkIndex + 1) * batchCount / chunkCount;

        for (std::size_t batchIndex = begin; batchIndex < end; ++batchIndex)
        {
            const SnkBatch& batch = batches[batchIndex];
            auto batchX = EvaluateSnkBatchX(
                *evaluator, meta, keptPoints, keptWeights, batch, options.aoThreshold, n, chunkRow);

            if (!batchX.has_value())
            {
                std::lock_guard<std::mutex> guard(errorMutex);

                if (!firstError.has_value())
                {
                    firstError = batchX.error();
                }

                break;
            }

            localStats.aoSkippedShellPoints += batchX->aoSkippedShellPoints;
            SnkCombineMargin(localStats.minAoScreenMargin, batchX->minAoMargin);

            if (batchX->pointCount == 0)
            {
                continue;
            }

            const std::size_t np = batchX->pointCount;
            ++localStats.pointBatches;
            localStats.livePoints += np;
            std::vector<SnkPanelBatchData> panelData(panels.size());

            for (std::size_t p = 0; p < panels.size(); ++p)
            {
                BuildSnkPanelBatch(panels[p],
                                   *batchX,
                                   meta,
                                   options.densityThreshold,
                                   needF,
                                   retainAllF,
                                   panelData[p]);
                localStats.densitySkippedShells += panelData[p].densitySkippedShells;
                SnkCombineMargin(localStats.minDensityScreenMargin, panelData[p].minDensityMargin);
            }

            std::vector<unsigned char> activeGlobal;
            std::vector<SnkRowMatrix> gFullActive;
            std::vector<SnkRowMatrix> weightedFull;

            if (gradientOut != nullptr && options.aoThreshold > 0.0)
            {
                activeGlobal.assign(n * np, 0);

                for (const SnkShellRowBlock& block : batchX->blocks)
                {
                    for (std::size_t f = 0; f < block.functions; ++f)
                    {
                        const std::size_t globalAo = meta[block.shell].offset + f;
                        const std::size_t row = block.rowStart + f;

                        for (std::size_t g = 0; g < np; ++g)
                        {
                            activeGlobal[globalAo * np + g] = batchX->active[row * np + g];
                        }
                    }
                }

                const std::size_t shellCount = meta.size();

                for (std::size_t s = 0; s < shellCount; ++s)
                {
                    if (meta[s].functions == 0)
                    {
                        continue;
                    }

                    const std::size_t firstGlobal = meta[s].offset;

                    for (std::size_t g = 0; g < np; ++g)
                    {
                        const std::size_t keptPoint = batchX->pointIndices[g];
                        gradientOut->keptAoShellActive[keptPoint * shellCount + s] =
                            activeGlobal[firstGlobal * np + g];
                    }
                }
            }

            if (retainAllF)
            {
                gFullActive.assign(panels.size(), SnkRowMatrix::Zero(n, np));
                weightedFull.assign(panels.size(), SnkRowMatrix::Zero(n, np));
            }

            SnkBatchPlan plan;
            BuildSnkBatchPlan(filtered,
                              panelData,
                              options.densityThreshold,
                              needPairList,
                              pairStamp,
                              stamp,
                              plan);

            if (needF && options.pairThreshold > 0.0 && !filtered.excluded.empty())
            {
                double sumAbsWeights = 0.0;

                for (std::size_t g = 0; g < np; ++g)
                {
                    sumAbsWeights += std::abs(batchX->weights[g]);
                }

                for (const SnkPanelBatchData& panel : panelData)
                {
                    for (const SnkExcludedPair& excluded : filtered.excluded)
                    {
                        const ShellPairIndex& pair = excluded.pair;
                        const double factor = pair.i == pair.j ? 0.25 : 0.5;
                        const double functionCount = static_cast<double>(meta[pair.i].functions) *
                                                     static_cast<double>(meta[pair.j].functions);
                        localOmittedEnergyBound += factor * sumAbsWeights * functionCount *
                                                   panel.fShellUpper[pair.i] *
                                                   panel.fShellUpper[pair.j] * excluded.bound;
                    }
                }
            }

            ApplySnkKScreen(filtered,
                            panelData,
                            *batchX,
                            batch,
                            options.kThreshold,
                            plan,
                            meta,
                            localStats.kSkippedPairSlots,
                            localStats.minKScreenMargin,
                            localOmittedEnergyBound);
            const std::size_t selectedCount =
                plan.allPairs ? filtered.pairs.size() : plan.pairSlots.size();
            localStats.potentialBlocks += np * selectedCount;
            localStats.skippedPotentialBlocks += np * (filtered.pairs.size() - selectedCount);
            localStats.densityContractions += np * plan.contractionsPerPoint;

            std::size_t workspaceBytes =
                (xs.size() + ys.size() + zs.size() + vBuffer.size() + dABuffer.size() +
                 dBBuffer.size() + dGBuffer.size() + chunkRow.size() + aoValueBuffer.size() +
                 aoGradBuffer.size() + weightedG.size() +
                 static_cast<std::size_t>(adjVector.size())) *
                    sizeof(double) +
                pairStamp.size() * sizeof(unsigned int) +
                static_cast<std::size_t>(batchX->x.size()) * sizeof(double) +
                batchX->active.size() + plan.pairSlots.size() * sizeof(std::size_t);

            if (needKernel)
            {
                workspaceBytes += densities.size() * n * n * sizeof(double);
            }

            if (gradientOut != nullptr)
            {
                workspaceBytes += densities.size() * 6 * molecule.AtomCount() * sizeof(double);
            }

            for (const SnkPanelBatchData& data : panelData)
            {
                workspaceBytes += (static_cast<std::size_t>(data.f.size()) +
                                   static_cast<std::size_t>(data.g.size())) *
                                      sizeof(double) +
                                  data.active.size() +
                                  data.activeShells.size() * sizeof(std::size_t) +
                                  data.gAoGlobal.size() * sizeof(std::size_t);
            }

            localStats.peakWorkspaceBytes = std::max(localStats.peakWorkspaceBytes, workspaceBytes);

            if (!needKernel)
            {
                continue;
            }

            const std::size_t nShells = meta.size();

            for (std::size_t p = 0; p < panels.size(); ++p)
            {
                SnkPanelBatchData& data = panelData[p];
                std::vector<unsigned char> needed(nShells, 0);

                for (const std::size_t slot : plan.pairSlots)
                {
                    const ShellPairIndex& pair = filtered.pairs[slot];
                    const bool activeA = data.active[pair.i] != 0;
                    const bool activeB = data.active[pair.j] != 0;

                    if (pair.i == pair.j)
                    {
                        if (activeA)
                        {
                            needed[pair.i] = 1;
                        }
                    } else
                    {
                        if (activeB)
                        {
                            needed[pair.i] = 1;
                        }

                        if (activeA)
                        {
                            needed[pair.j] = 1;
                        }
                    }
                }

                std::size_t gRows = 0;
                data.gAoGlobal.clear();

                for (std::size_t s = 0; s < nShells; ++s)
                {
                    if (needed[s] == 0)
                    {
                        continue;
                    }

                    data.gRowStart[s] = static_cast<int>(gRows);
                    gRows += meta[s].functions;

                    for (std::size_t f = 0; f < meta[s].functions; ++f)
                    {
                        data.gAoGlobal.push_back(meta[s].offset + f);
                    }
                }

                data.g = SnkRowMatrix::Zero(static_cast<Eigen::Index>(gRows),
                                            static_cast<Eigen::Index>(np));
            }

            for (std::size_t g = 0; g < np; ++g)
            {
                const std::array<double, 3>& point = keptPoints[batchX->pointIndices[g]];
                xs[g] = point[0];
                ys[g] = point[1];
                zs[g] = point[2];
            }

            bool kernelFailed = false;

            for (const std::size_t slot : plan.pairSlots)
            {
                const SnkKernelPair& pair = kernelPairs[slot];
                bool evaluated = false;

                if (gradientOut != nullptr)
                {
                    evaluated = SnkEvaluatePotentialDerivatives(pair,
                                                                xs.data(),
                                                                ys.data(),
                                                                zs.data(),
                                                                static_cast<int>(np),
                                                                vBuffer.data(),
                                                                dABuffer.data(),
                                                                dBBuffer.data(),
                                                                dGBuffer.data());
                } else
                {
                    evaluated = SnkEvaluatePotential(pair,
                                                     xs.data(),
                                                     ys.data(),
                                                     zs.data(),
                                                     static_cast<int>(np),
                                                     vBuffer.data());
                }

                if (!evaluated)
                {
                    std::lock_guard<std::mutex> guard(errorMutex);

                    if (!firstError.has_value())
                    {
                        firstError = qcx::Refuse(refusal::kSnkKernelClassUnserved,
                                                 "sn-K kernel: angular momentum class unsupported");
                    }

                    kernelFailed = true;
                    break;
                }

                SnkContractKernelPair(pair, panelData, vBuffer.data(), static_cast<int>(np));

                if (retainAllF)
                {
                    SnkContractKernelPairFullG(
                        pair, meta, panelData, vBuffer.data(), static_cast<int>(np), gFullActive);
                }

                if (gradientOut != nullptr)
                {
                    localStats.potentialDerivativeBlocks += np;
                    localStats.potentialDerivativeComponents +=
                        9 * pair.nFuncsA * pair.nFuncsB * np;
                    SnkContractKernelPairDerivatives(pair,
                                                     meta[pair.shellA].atomIndex,
                                                     meta[pair.shellB].atomIndex,
                                                     *batchX,
                                                     panelData,
                                                     vBuffer.data(),
                                                     dABuffer.data(),
                                                     dBBuffer.data(),
                                                     dGBuffer.data(),
                                                     localAtomGradient,
                                                     gradientOut->pointPotentialGradient,
                                                     gradientOut->weightAdjoint);
                }
            }

            if (kernelFailed)
            {
                break;
            }

            for (std::size_t p = 0; p < panels.size(); ++p)
            {
                SnkPanelBatchData& data = panelData[p];

                if (data.g.rows() == 0)
                {
                    continue;
                }

                const std::size_t gRows = static_cast<std::size_t>(data.g.rows());

                for (std::size_t row = 0; row < gRows; ++row)
                {
                    double* gRow = data.g.data() + row * np;

                    for (std::size_t g = 0; g < np; ++g)
                    {
                        gRow[g] *= batchX->weights[g];
                    }
                }

                SnkRowMatrix tSub = batchX->x * data.g.transpose();
                const std::size_t mRows = batchX->aoGlobal.size();

                for (std::size_t i = 0; i < mRows; ++i)
                {
                    const std::size_t rowGlobal = batchX->aoGlobal[i];

                    for (std::size_t j = 0; j < gRows; ++j)
                    {
                        const std::size_t colGlobal = data.gAoGlobal[j];
                        localT[p](static_cast<Eigen::Index>(rowGlobal),
                                  static_cast<Eigen::Index>(colGlobal)) +=
                            tSub(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j));
                    }
                }
            }

            if (retainAllF)
            {
                for (std::size_t p = 0; p < panels.size(); ++p)
                {
                    SnkRowMatrix& weighted = weightedFull[p];

                    for (std::size_t m = 0; m < n; ++m)
                    {
                        for (std::size_t g = 0; g < np; ++g)
                        {
                            weighted(static_cast<Eigen::Index>(m), static_cast<Eigen::Index>(g)) =
                                gFullActive[p](static_cast<Eigen::Index>(m),
                                               static_cast<Eigen::Index>(g)) *
                                batchX->weights[g];
                        }
                    }

                    SnkRowMatrix tSubFull = batchX->x * weighted.transpose();
                    const std::size_t mRows = batchX->aoGlobal.size();

                    for (std::size_t i = 0; i < mRows; ++i)
                    {
                        const std::size_t rowGlobal = batchX->aoGlobal[i];

                        for (std::size_t col = 0; col < n; ++col)
                        {
                            localTFull[p](static_cast<Eigen::Index>(rowGlobal),
                                          static_cast<Eigen::Index>(col)) +=
                                tSubFull(static_cast<Eigen::Index>(i),
                                         static_cast<Eigen::Index>(col));
                        }
                    }
                }
            }

            if (gradientOut != nullptr)
            {
                for (std::size_t g = 0; g < np; ++g)
                {
                    const std::size_t keptPoint = batchX->pointIndices[g];
                    evaluator->EvaluateGradientsSelected(
                        keptPoints[keptPoint], allShells, aoValueBuffer, aoGradBuffer);

                    for (std::size_t p = 0; p < panels.size(); ++p)
                    {
                        const SnkPanelBatchData& data = panelData[p];
                        const std::size_t gRows = static_cast<std::size_t>(data.g.rows());

                        if (gRows == 0)
                        {
                            continue;
                        }

                        std::fill(weightedG.begin(), weightedG.end(), 0.0);

                        for (std::size_t row = 0; row < gRows; ++row)
                        {
                            weightedG[data.gAoGlobal[row]] = data.g.data()[row * np + g];
                        }

                        if (retainAllF)
                        {
                            for (std::size_t m = 0; m < n; ++m)
                            {
                                weightedG[m] += weightedFull[p](static_cast<Eigen::Index>(m),
                                                                static_cast<Eigen::Index>(g));
                            }
                        }

                        Eigen::Map<const Eigen::VectorXd> weightedGMap(
                            weightedG.data(), static_cast<Eigen::Index>(n));

                        if (retainAllF)
                        {
                            adjVector.noalias() = -0.25 * (panels[p].pPrime * weightedGMap);
                        } else
                        {
                            adjVector.noalias() = -0.5 * (panels[p].pPrime * weightedGMap);
                        }

                        for (std::size_t m = 0; m < n; ++m)
                        {
                            if (!activeGlobal.empty() && activeGlobal[m * np + g] == 0)
                            {
                                continue;
                            }

                            const double bx = adjVector(static_cast<Eigen::Index>(m));

                            if (bx == 0.0)
                            {
                                continue;
                            }

                            const std::size_t atom = atomOfFunction[m];

                            for (std::size_t axis = 0; axis < 3; ++axis)
                            {
                                const double gx = aoGradBuffer[3 * m + axis];
                                gradientOut->aoPointGradient[p][keptPoint * 3 + axis] += bx * gx;
                                localAoAtomGradient[p](
                                    static_cast<Eigen::Index>(3 * atom + axis)) -= bx * gx;
                            }
                        }
                    }
                }
            }
        }

        {
            std::unique_lock<std::mutex> lock(addMutex);
            addCv.wait(lock, [&] { return nextAdd == chunkIndex; });

            if (needKernel)
            {
                for (std::size_t p = 0; p < densities.size(); ++p)
                {
                    tPanels[p] += localT[p];
                }
            }

            if (gradientOut != nullptr)
            {
                for (std::size_t p = 0; p < densities.size(); ++p)
                {
                    gradientOut->atomPotentialGradient[p] += localAtomGradient[p];
                    gradientOut->aoAtomGradient[p] += localAoAtomGradient[p];

                    if (retainAllF)
                    {
                        gradientOut->rawTFull[p] += localTFull[p];
                    }
                }
            }

            stats.pointBatches += localStats.pointBatches;
            stats.livePoints += localStats.livePoints;
            stats.potentialBlocks += localStats.potentialBlocks;
            stats.skippedPotentialBlocks += localStats.skippedPotentialBlocks;
            stats.densityContractions += localStats.densityContractions;
            stats.aoSkippedShellPoints += localStats.aoSkippedShellPoints;
            stats.densitySkippedShells += localStats.densitySkippedShells;
            stats.kSkippedPairSlots += localStats.kSkippedPairSlots;
            stats.potentialDerivativeBlocks += localStats.potentialDerivativeBlocks;
            stats.potentialDerivativeComponents += localStats.potentialDerivativeComponents;
            stats.peakWorkspaceBytes =
                std::max(stats.peakWorkspaceBytes, localStats.peakWorkspaceBytes);

            if (stats.omittedPotentialEnergyBound.has_value())
            {
                *stats.omittedPotentialEnergyBound += localOmittedEnergyBound;
            }

            SnkCombineMargin(stats.minAoScreenMargin, localStats.minAoScreenMargin);
            SnkCombineMargin(stats.minDensityScreenMargin, localStats.minDensityScreenMargin);
            SnkCombineMargin(stats.minKScreenMargin, localStats.minKScreenMargin);
            ++nextAdd;
            addCv.notify_all();
        }
    });

    if (firstError.has_value())
    {
        return std::unexpected(*firstError);
    }

    if (!needKernel)
    {
        return output;
    }

    output.matrices.reserve(densities.size());

    for (std::size_t p = 0; p < densities.size(); ++p)
    {
        if (fitSymmetric)
        {
            output.matrices.push_back(qs.transpose() * Eigen::MatrixXd(tPanels[p]));
        } else
        {
            output.matrices.emplace_back(tPanels[p]);
        }
    }

    output.rawT = std::move(tPanels);
    return output;
}

} // namespace

qcx::Result<SnkExchangeStats> CountSnkPotentialBlocks(const qcx::molecule::Molecule& molecule,
                                                      const qcx::basisset::BasisSet& basisSet,
                                                      const CpuTensor2& density,
                                                      const SnkGrid& grid,
                                                      const SnkOptions& options) {
    const auto shape = density.Shape();

    if (shape[0] != shape[1])
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "density must be square"});
    }

    auto dense = TensorToDense(density, shape[0]);

    if (!dense.has_value())
    {
        return std::unexpected(dense.error());
    }

    std::array<Eigen::MatrixXd, 1> matrices{std::move(*dense)};
    const std::span<const Eigen::MatrixXd> densities(matrices.data(), matrices.size());
    auto core = RunSnkCore(molecule, basisSet, densities, grid, options, false);

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    return core->stats;
}

qcx::Result<CpuTensor2> BuildSnkExchangeMatrix(const qcx::molecule::Molecule& molecule,
                                               const qcx::basisset::BasisSet& basisSet,
                                               const CpuTensor2& density,
                                               const SnkGrid& grid,
                                               const SnkOptions& options,
                                               SnkExchangeStats* statsOut) {
    const auto shape = density.Shape();

    if (shape[0] != shape[1])
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "density must be square"});
    }

    auto dense = TensorToDense(density, shape[0]);

    if (!dense.has_value())
    {
        return std::unexpected(dense.error());
    }

    std::array<Eigen::MatrixXd, 1> matrices{std::move(*dense)};
    const std::span<const Eigen::MatrixXd> densities(matrices.data(), matrices.size());
    auto core = RunSnkCore(molecule, basisSet, densities, grid, options, true);

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    const Eigen::MatrixXd& k = core->matrices[0];
    const std::size_t n = matrices[0].rows();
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
        *statsOut = core->stats;
    }

    return std::move(*matrix);
}

namespace {

excgrid::DerivativePart SnkGradientDerivativeParts() noexcept {
    return static_cast<excgrid::DerivativePart>(
        static_cast<std::uint8_t>(excgrid::DerivativePart::kCoordinates) |
        static_cast<std::uint8_t>(excgrid::DerivativePart::kWeights));
}

qcx::Result<SnkExchangeGradient> ComputeSnkExchangeGradientImpl(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const CpuTensor2& density,
    const SnkGrid& grid,
    const SnkOptions& options,
    const SnkGridMotion* motion,
    const SnkGridContext* context) {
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
        !(options.densityThreshold >= 0.0) || !std::isfinite(options.densityThreshold) ||
        !(options.pairThreshold >= 0.0) || !std::isfinite(options.pairThreshold) ||
        !(options.kThreshold >= 0.0) || !std::isfinite(options.kThreshold))
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "sn-K options: trimWeight and the screening thresholds must be finite and >= 0"});
    }

    if (options.pointBatch == 0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "sn-K options: pointBatch must be positive"});
    }

    auto pairList = BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    const std::size_t n = pairList->functionCount;
    auto dense = TensorToDense(density, n);

    if (!dense.has_value())
    {
        return std::unexpected(dense.error());
    }

    if (n > 0)
    {
        const Eigen::MatrixXd asymmetry = *dense - dense->transpose();
        const double scale = std::max(1.0, dense->cwiseAbs().maxCoeff());

        if (!(asymmetry.cwiseAbs().maxCoeff() <= 1e-12 * scale))
        {
            return std::unexpected(qcx::Error{
                qcx::ErrorCode::kInvalidArgument,
                "sn-K gradient: the nuclear gradient requires a symmetric density; use K_hat "
                "for asymmetric response densities"});
        }
    }

    const std::size_t nAtoms = molecule.AtomCount();
    const std::size_t nuclearCoordinates = 3 * nAtoms;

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

    if (context != nullptr)
    {
        if (motion != nullptr)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "sn-K grid motion: pass either a motion array or a grid context"});
        }

        if (context->NuclearCoordinateCount() != nuclearCoordinates ||
            context->PointCount() != grid.points.size())
        {
            return std::unexpected(qcx::Error{
                qcx::ErrorCode::kInvalidArgument,
                "sn-K grid context: its point count or nuclear-coordinate count does not match "
                "the supplied grid"});
        }

        if (!grid.points.empty() && context->Provider() == nullptr)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "sn-K grid context: the retained grid has no derivative provider"});
        }

        std::size_t finiteOffset = 0;

        for (const excgrid::Block& block : context->Blocks())
        {
            if (block.points.size() != block.pointCount ||
                block.weights.size() != block.pointCount ||
                block.atomIndex.size() != block.pointCount)
            {
                return std::unexpected(qcx::Error{
                    qcx::ErrorCode::kInternalError,
                    "sn-K grid context: a block's points, weights and owning atoms do not match "
                    "its point count"});
            }

            if (finiteOffset + block.pointCount > grid.points.size())
            {
                return std::unexpected(
                    qcx::Error{qcx::ErrorCode::kInvalidArgument,
                               "sn-K grid context: its blocks do not match the supplied grid"});
            }

            for (std::size_t point = 0; point < block.pointCount; ++point)
            {
                const std::size_t gridPoint = finiteOffset + point;

                if (block.points[point] != grid.points[gridPoint] ||
                    block.weights[point] != grid.weights[gridPoint])
                {
                    return std::unexpected(
                        qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                   "sn-K grid context: its blocks do not match the supplied grid"});
                }
            }

            finiteOffset += block.pointCount;
        }

        if (finiteOffset != grid.points.size())
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "sn-K grid context: its blocks do not match the supplied grid"});
        }
    }

    std::array<Eigen::MatrixXd, 1> densityMatrices{*dense};
    SnkCoreGradientOutput coreGradient;
    auto core = RunSnkCore(molecule,
                           basisSet,
                           std::span<const Eigen::MatrixXd>(densityMatrices.data(), 1),
                           grid,
                           options,
                           true,
                           &coreGradient);

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    SnkExchangeGradient result;
    result.exchangeEnergy = -0.25 * dense->cwiseProduct(core->matrices[0]).sum();
    result.stats = core->stats;
    result.gradient = coreGradient.atomPotentialGradient[0] + coreGradient.aoAtomGradient[0];
    Eigen::VectorXd& gradient = result.gradient;

    Eigen::MatrixXd barS =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
    Eigen::MatrixXd barSnum =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    if (core->fitSymmetric)
    {
        const Eigen::MatrixXd q =
            2.0 * core->qs -
            Eigen::MatrixXd::Identity(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));
        const Eigen::MatrixXd rawT = core->rawT[0];
        Eigen::MatrixXd rawTFull = rawT;

        if (options.densityThreshold > 0.0 && !coreGradient.rawTFull.empty())
        {
            rawTFull = coreGradient.rawTFull[0];
        }

        const Eigen::MatrixXd barQs = -0.25 * (rawT + rawTFull) * dense->transpose();
        const Eigen::LLT<Eigen::MatrixXd> factor(core->sNum);

        if (factor.info() != Eigen::Success)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "sn-K gradient: the numerical overlap matrix is not positive definite"});
        }

        const Eigen::MatrixXd tFit = factor.solve(barQs);
        barS = 0.5 * (0.5 * (tFit + tFit.transpose()));
        const Eigen::MatrixXd tq = tFit * q.transpose();
        barSnum = -0.5 * (0.5 * (tq + tq.transpose()));
    }

    if (core->fitSymmetric)
    {
        auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

        if (!shells.has_value())
        {
            return std::unexpected(shells.error());
        }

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

                ++result.stats.overlapDerivativePairBlocks;
                result.stats.overlapDerivativeCenterBlocks += coordinates.size();

                for (std::size_t t = 0; t < coordinates.size(); ++t)
                {
                    const double* block = blocks.data() + t * pair.nFuncs;
                    double contraction = 0.0;

                    for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                    {
                        for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                        {
                            const double value = block[fa * pair.nFuncsB + fb];

                            if (diagonal)
                            {
                                contraction += barS(static_cast<Eigen::Index>(oI + fa),
                                                    static_cast<Eigen::Index>(oJ + fb)) *
                                               value;
                            } else
                            {
                                contraction += barS(static_cast<Eigen::Index>(oI + fa),
                                                    static_cast<Eigen::Index>(oJ + fb)) *
                                                   value +
                                               barS(static_cast<Eigen::Index>(oJ + fb),
                                                    static_cast<Eigen::Index>(oI + fa)) *
                                                   value;
                            }
                        }
                    }

                    gradient(static_cast<Eigen::Index>(coordinates[t])) += contraction;
                }
            }

            internal::ReleaseChunkPairData(store, chunkPairs);
            start = end;
        }
    }

    const std::size_t keptCount = core->keptSourceIndices.size();
    std::vector<double> pointFitGradient(keptCount * 3, 0.0);
    std::vector<double> weightFitGradient(keptCount, 0.0);
    std::size_t gradientWorkspaceBytes = keptCount * 4 * sizeof(double);

    if (core->fitSymmetric)
    {
        result.stats.fitAdjointAoRows += keptCount * n;
        std::vector<std::size_t> atomOfFunction(n, 0);
        std::vector<std::size_t> shellOfFunction(n, 0);

        for (std::size_t s = 0; s < pairList->shells.size(); ++s)
        {
            const ShellInfo& shell = pairList->shells[s];
            const std::size_t count = ShellFunctionCount(shell);

            for (std::size_t f = 0; f < count; ++f)
            {
                atomOfFunction[shell.functionOffset + f] = shell.atomIndex;
                shellOfFunction[shell.functionOffset + f] = s;
            }
        }

        auto evaluator = qcx::grid::AoEvaluator::Create(molecule, basisSet);

        if (!evaluator.has_value())
        {
            return std::unexpected(evaluator.error());
        }

        const std::size_t shellCount = pairList->shells.size();
        std::vector<double> row(n, 0.0);
        std::vector<double> gradRow(3 * n, 0.0);

        for (std::size_t kept = 0; kept < keptCount; ++kept)
        {
            const std::size_t source = core->keptSourceIndices[kept];
            evaluator->EvaluateGradients(grid.points[source], row, gradRow);

            const unsigned char* activeShells =
                coreGradient.keptAoShellActive.empty()
                    ? nullptr
                    : coreGradient.keptAoShellActive.data() + kept * shellCount;
            Eigen::RowVectorXd xRow(n);

            if (activeShells != nullptr)
            {
                for (std::size_t m = 0; m < n; ++m)
                {
                    xRow(static_cast<Eigen::Index>(m)) =
                        activeShells[shellOfFunction[m]] != 0 ? row[m] : 0.0;
                }
            } else
            {
                xRow =
                    Eigen::Map<const Eigen::RowVectorXd>(row.data(), static_cast<Eigen::Index>(n));
            }

            const Eigen::RowVectorXd xBarSnum = xRow * barSnum;
            const double weight = grid.weights[source];
            const Eigen::RowVectorXd barXfit = (2.0 * weight) * xBarSnum;
            weightFitGradient[kept] = xRow.dot(xBarSnum.transpose());

            for (std::size_t m = 0; m < n; ++m)
            {
                if (activeShells != nullptr && activeShells[shellOfFunction[m]] == 0)
                {
                    continue;
                }

                const double bx = barXfit(static_cast<Eigen::Index>(m));

                if (bx == 0.0)
                {
                    continue;
                }

                const std::size_t atom = atomOfFunction[m];

                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    const double gx = gradRow[3 * m + axis];
                    gradient(static_cast<Eigen::Index>(3 * atom + axis)) -= bx * gx;
                    pointFitGradient[kept * 3 + axis] += bx * gx;
                }
            }
        }
    }

    if (context != nullptr)
    {
        std::vector<std::size_t> keptIndex(grid.points.size(), keptCount);
        gradientWorkspaceBytes += keptIndex.size() * sizeof(std::size_t);

        for (std::size_t kept = 0; kept < keptCount; ++kept)
        {
            keptIndex[core->keptSourceIndices[kept]] = kept;
        }

        excgrid::DerivativeRequest request;
        request.parts = SnkGradientDerivativeParts();
        request.order = excgrid::DerivativeOrder::kFirst;
        request.nuclearCoordinateCount = nuclearCoordinates;
        std::vector<double> positionFirst;
        std::vector<double> weightFirst;
        std::size_t contextBufferBytes = 0;
        std::size_t offset = 0;

        for (const excgrid::Block& block : context->Blocks())
        {
            if (block.pointCount == 0)
            {
                continue;
            }

            const excgrid::BlockDerivativeSizes sizes = excgrid::SizeOf(request, block.pointCount);

            if (sizes.positionFirst != block.pointCount * 3 * nuclearCoordinates ||
                sizes.weightFirst != block.pointCount * nuclearCoordinates)
            {
                return std::unexpected(qcx::Error{
                    qcx::ErrorCode::kInternalError,
                    "sn-K grid context: the grid derivative provider returned an unexpected buffer "
                    "size"});
            }

            positionFirst.resize(sizes.positionFirst);
            weightFirst.resize(sizes.weightFirst);
            contextBufferBytes = std::max(
                contextBufferBytes, (sizes.positionFirst + sizes.weightFirst) * sizeof(double));

            excgrid::BlockDerivatives derivatives;
            derivatives.positionFirst =
                std::span<double>(positionFirst.data(), sizes.positionFirst);
            derivatives.weightFirst = std::span<double>(weightFirst.data(), sizes.weightFirst);
            derivatives.atomIndex = block.atomIndex;

            const excgrid::DerivativeStatus status =
                context->Provider()->Evaluate(block, request, derivatives);

            if (status != excgrid::DerivativeStatus::kOk)
            {
                return std::unexpected(qcx::Error{
                    qcx::ErrorCode::kInvalidArgument,
                    "sn-K grid context: the grid derivative provider refused a block (status " +
                        std::to_string(static_cast<int>(status)) + ")"});
            }

            std::size_t keptInBlock = 0;

            for (std::size_t point = 0; point < block.pointCount; ++point)
            {
                const std::size_t source = offset + point;
                const std::size_t kept = keptIndex[source];

                if (kept == keptCount)
                {
                    continue;
                }

                ++keptInBlock;
                std::array<double, 3> pointGradient{};

                for (std::size_t c = 0; c < 3; ++c)
                {
                    pointGradient[c] = coreGradient.pointPotentialGradient[0][kept * 3 + c] +
                                       coreGradient.aoPointGradient[0][kept * 3 + c] +
                                       pointFitGradient[kept * 3 + c];
                }

                const double weightGradient =
                    coreGradient.weightAdjoint[0][kept] + weightFitGradient[kept];

                for (std::size_t coordinate = 0; coordinate < nuclearCoordinates; ++coordinate)
                {
                    double contribution =
                        weightGradient * weightFirst[point * nuclearCoordinates + coordinate];

                    for (std::size_t c = 0; c < 3; ++c)
                    {
                        contribution +=
                            pointGradient[c] *
                            positionFirst[(point * 3 + c) * nuclearCoordinates + coordinate];
                    }

                    gradient(static_cast<Eigen::Index>(coordinate)) += contribution;
                }
            }

            result.stats.gridPointMotionEntries += keptInBlock * 3 * nuclearCoordinates;
            result.stats.gridWeightDerivativeEntries += keptInBlock * nuclearCoordinates;
            offset += block.pointCount;
        }

        gradientWorkspaceBytes += contextBufferBytes;
    } else if (motion != nullptr)
    {
        result.stats.gridPointMotionEntries += keptCount * 3 * nuclearCoordinates;
        result.stats.gridWeightDerivativeEntries += keptCount * nuclearCoordinates;

        for (std::size_t coordinate = 0; coordinate < nuclearCoordinates; ++coordinate)
        {
            double contribution = 0.0;

            for (std::size_t kept = 0; kept < keptCount; ++kept)
            {
                const std::size_t source = core->keptSourceIndices[kept];
                const double weightGradient =
                    coreGradient.weightAdjoint[0][kept] + weightFitGradient[kept];

                for (std::size_t c = 0; c < 3; ++c)
                {
                    const double pointGradient =
                        coreGradient.pointPotentialGradient[0][kept * 3 + c] +
                        coreGradient.aoPointGradient[0][kept * 3 + c] +
                        pointFitGradient[kept * 3 + c];
                    contribution +=
                        pointGradient *
                        motion->pointDerivative[(source * 3 + c) * nuclearCoordinates + coordinate];
                }

                contribution += weightGradient *
                                motion->weightDerivative[source * nuclearCoordinates + coordinate];
            }

            gradient(static_cast<Eigen::Index>(coordinate)) += contribution;
        }
    }

    result.stats.peakWorkspaceBytes =
        std::max(result.stats.peakWorkspaceBytes, gradientWorkspaceBytes);
    return result;
}
} // namespace

qcx::Result<CpuTensor2> BuildSnkExchangeKHatMatrix(const qcx::molecule::Molecule& molecule,
                                                   const qcx::basisset::BasisSet& basisSet,
                                                   const CpuTensor2& density,
                                                   const SnkGrid& grid,
                                                   const SnkOptions& options,
                                                   SnkExchangeStats* statsOut) {
    const auto shape = density.Shape();

    if (shape[0] != shape[1])
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "density must be square"});
    }

    auto dense = TensorToDense(density, shape[0]);

    if (!dense.has_value())
    {
        return std::unexpected(dense.error());
    }

    std::array<Eigen::MatrixXd, 2> matrices{*dense, dense->transpose()};
    const std::span<const Eigen::MatrixXd> densities(matrices.data(), matrices.size());
    auto core = RunSnkCore(molecule, basisSet, densities, grid, options, true);

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    const std::size_t n = static_cast<std::size_t>(shape[0]);
    auto result = CpuTensor2::Create({n, n});

    if (!result.has_value())
    {
        return std::unexpected(result.error());
    }

    const Eigen::MatrixXd& direct = core->matrices[0];
    const Eigen::MatrixXd& flipped = core->matrices[1];

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            (*result)(i, j) =
                0.5 * (direct(static_cast<Eigen::Index>(i), static_cast<Eigen::Index>(j)) +
                       flipped(static_cast<Eigen::Index>(j), static_cast<Eigen::Index>(i)));
        }
    }

    result->MarkHostDirty();

    if (statsOut != nullptr)
    {
        *statsOut = core->stats;
    }

    return std::move(*result);
}

qcx::Result<SnkExchangeGradient> ComputeSnkExchangeGradient(const qcx::molecule::Molecule& molecule,
                                                            const qcx::basisset::BasisSet& basisSet,
                                                            const CpuTensor2& density,
                                                            const SnkGrid& grid,
                                                            const SnkOptions& options) {
    return ComputeSnkExchangeGradientImpl(
        molecule, basisSet, density, grid, options, nullptr, nullptr);
}

qcx::Result<SnkExchangeGradient> ComputeSnkExchangeGradient(const qcx::molecule::Molecule& molecule,
                                                            const qcx::basisset::BasisSet& basisSet,
                                                            const CpuTensor2& density,
                                                            const SnkGrid& grid,
                                                            const SnkOptions& options,
                                                            const SnkGridMotion& motion) {
    return ComputeSnkExchangeGradientImpl(
        molecule, basisSet, density, grid, options, &motion, nullptr);
}

qcx::Result<SnkExchangeGradient> ComputeSnkExchangeGradient(const qcx::molecule::Molecule& molecule,
                                                            const qcx::basisset::BasisSet& basisSet,
                                                            const CpuTensor2& density,
                                                            const SnkGrid& grid,
                                                            const SnkOptions& options,
                                                            const SnkGridContext& context) {
    return ComputeSnkExchangeGradientImpl(
        molecule, basisSet, density, grid, options, nullptr, &context);
}

namespace internal {

qcx::Result<SnkKernelDerivativeProbe> ProbeSnkKernelDerivatives(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::size_t shellI,
    std::size_t shellJ,
    const std::vector<std::array<double, 3>>& points) {
    if (points.size() > static_cast<std::size_t>(kSnkKernelPoints))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "sn-K kernel derivative probe supports at most 128 points"});
    }

    if (shellI > shellJ)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "sn-K kernel derivative probe expects a canonical shell pair (shellI <= shellJ)"});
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

    auto metaResult = BuildSnkShellData(*shells, pairList->shells);

    if (!metaResult.has_value())
    {
        return std::unexpected(metaResult.error());
    }

    const std::vector<SnkShellData>& meta = *metaResult;
    SnkFilteredPairList filtered = BuildSnkFilteredPairList(*shells, meta, *pairList, -1.0);
    std::size_t slot = filtered.pairs.size();

    for (std::size_t index = 0; index < filtered.pairs.size(); ++index)
    {
        if (filtered.pairs[index].i == shellI && filtered.pairs[index].j == shellJ)
        {
            slot = index;
            break;
        }
    }

    if (slot == filtered.pairs.size())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "sn-K kernel derivative probe: shell pair not found"});
    }

    const std::vector<SnkKernelPair> kernelPairs =
        BuildSnkKernelPairs(*shells, meta, filtered, true);

    if (slot >= kernelPairs.size() || !kernelPairs[slot].fastSupported)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kSnkKernelClassUnserved,
            "sn-K kernel derivative probe: pair class is not supported by the batch kernel"));
    }

    const SnkKernelPair& pair = kernelPairs[slot];
    const std::size_t np = points.size();
    const std::size_t functionCount = pair.nFuncsA * pair.nFuncsB;
    std::vector<double> xs(np, 0.0);
    std::vector<double> ys(np, 0.0);
    std::vector<double> zs(np, 0.0);

    for (std::size_t g = 0; g < np; ++g)
    {
        xs[g] = points[g][0];
        ys[g] = points[g][1];
        zs[g] = points[g][2];
    }

    SnkKernelDerivativeProbe probe;
    probe.nFuncsA = pair.nFuncsA;
    probe.nFuncsB = pair.nFuncsB;
    probe.pointCount = np;
    probe.value.assign(functionCount * np, 0.0);
    probe.braDerivative.assign(3 * functionCount * np, 0.0);
    probe.ketDerivative.assign(3 * functionCount * np, 0.0);
    probe.pointDerivative.assign(3 * functionCount * np, 0.0);

    if (!SnkEvaluatePotentialDerivatives(pair,
                                         xs.data(),
                                         ys.data(),
                                         zs.data(),
                                         static_cast<int>(np),
                                         probe.value.data(),
                                         probe.braDerivative.data(),
                                         probe.ketDerivative.data(),
                                         probe.pointDerivative.data()))
    {
        return std::unexpected(
            qcx::Refuse(refusal::kSnkKernelClassUnserved,
                        "sn-K kernel derivative probe: angular momentum class unsupported"));
    }

    return probe;
}

qcx::Result<SnkCoreGradientProbe> ProbeSnkCoreGradientAdjoints(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const SnkGrid& grid,
    const SnkOptions& options,
    const Eigen::MatrixXd& density) {
    std::array<Eigen::MatrixXd, 1> densities{density};
    SnkCoreGradientOutput gradientOutput;
    auto core = RunSnkCore(molecule,
                           basisSet,
                           std::span<const Eigen::MatrixXd>(densities.data(), densities.size()),
                           grid,
                           options,
                           true,
                           &gradientOutput);

    if (!core.has_value())
    {
        return std::unexpected(core.error());
    }

    SnkCoreGradientProbe probe;
    probe.rawT = Eigen::MatrixXd(core->rawT[0]);
    probe.atomPotentialGradient = std::move(gradientOutput.atomPotentialGradient[0]);
    probe.pointPotentialGradient = std::move(gradientOutput.pointPotentialGradient[0]);
    probe.weightAdjoint = std::move(gradientOutput.weightAdjoint[0]);
    return probe;
}

} // namespace internal

} // namespace qcx::integrals
