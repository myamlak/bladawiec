#include "qcx/integrals/fp32_fock_lane.hpp"

#include "qcx/integrals/eri_batch.hpp"
#include "qcx/integrals/eri_block_layout.hpp"
#include "qcx/integrals/shell_pairs.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

namespace qcx::integrals {

namespace {

// The eight-folding group of a real two-electron integral as position
// permutations of the tuple (a, b, c, d).
constexpr std::array<std::array<std::size_t, 4>, 8> kOrbitPermutations{{
    {0, 1, 2, 3},
    {1, 0, 2, 3},
    {0, 1, 3, 2},
    {1, 0, 3, 2},
    {2, 3, 0, 1},
    {2, 3, 1, 0},
    {3, 2, 0, 1},
    {3, 2, 1, 0},
}};

// gamma_k in a precision with unit roundoff u; an accumulation beyond the
// range where k u < 1 has no finite gamma bound and yields infinity.
double GammaFor(std::size_t terms, double unitRoundoff) noexcept {
    const double scaled = static_cast<double>(terms) * unitRoundoff;

    if (scaled >= 1.0)
    {
        return std::numeric_limits<double>::infinity();
    }

    return scaled / (1.0 - scaled);
}

double GammaSingle(std::size_t terms) noexcept {
    return GammaFor(terms, 5.9604644775390625e-8); // 2^-24, binary32 unit roundoff.
}

double GammaDouble(std::size_t terms) noexcept {
    return GammaFor(terms, 1.1102230246251565e-16); // 2^-53, binary64 unit roundoff.
}

std::size_t BlockSizeOf(const ShellPairList& pairList, const ShellQuartet& quartet) {
    return ShellFunctionCount(pairList.shells[quartet.i]) *
           ShellFunctionCount(pairList.shells[quartet.j]) *
           ShellFunctionCount(pairList.shells[quartet.k]) *
           ShellFunctionCount(pairList.shells[quartet.l]);
}

std::size_t PairOf(std::size_t a, std::size_t b, const ShellPairList& pairList) {
    if (a > b)
    {
        std::swap(a, b);
    }

    return PairIndexOf(a, b, pairList);
}

// Contracts the packed blocks of the computed quartets into the two-electron
// part of the Fock matrix, in the accumulator's arithmetic. For every AO
// tuple (a, b, c, d) of the full tensor the integral value V contributes
// 2 V rho_cd to F_ab and -V rho_bd to F_ac; each canonical block is walked
// over its symmetry orbits once so every AO tuple is visited exactly once.
template <typename ValueT, typename AccumT, typename ErrorFn>
void ContractQuartets(const ShellPairList& pairList,
                      std::size_t n,
                      const std::vector<double>& density,
                      const std::vector<ShellQuartet>& computed,
                      const std::vector<std::size_t>& valueOffsets,
                      const std::vector<ValueT>& values,
                      ErrorFn errorBoundOf,
                      std::vector<AccumT>& accum,
                      double& valueErrorSum,
                      double& termAbsSum) {
    for (std::size_t q = 0; q < computed.size(); ++q)
    {
        const ShellQuartet& quartet = computed[q];
        const std::size_t nI = ShellFunctionCount(pairList.shells[quartet.i]);
        const std::size_t nJ = ShellFunctionCount(pairList.shells[quartet.j]);
        const std::size_t nK = ShellFunctionCount(pairList.shells[quartet.k]);
        const std::size_t nL = ShellFunctionCount(pairList.shells[quartet.l]);
        const std::size_t offsets[4] = {pairList.shells[quartet.i].functionOffset,
                                        pairList.shells[quartet.j].functionOffset,
                                        pairList.shells[quartet.k].functionOffset,
                                        pairList.shells[quartet.l].functionOffset};
        const std::size_t counts[4] = {nI, nJ, nK, nL};
        const std::size_t blockSize = nI * nJ * nK * nL;
        const double errorBound = errorBoundOf(q);
        std::vector<std::uint8_t> visited(blockSize, 0);

        for (std::size_t fi = 0; fi < nI; ++fi)
        {
            for (std::size_t fj = 0; fj < nJ; ++fj)
            {
                for (std::size_t fk = 0; fk < nK; ++fk)
                {
                    for (std::size_t fl = 0; fl < nL; ++fl)
                    {
                        const std::size_t blockOffset =
                            EriBlockIndex(fi, fj, fk, fl, nI, nJ, nK, nL);

                        if (visited[blockOffset] != 0)
                        {
                            continue;
                        }

                        const std::array<std::size_t, 4> base{
                            offsets[0] + fi, offsets[1] + fj, offsets[2] + fk, offsets[3] + fl};
                        const ValueT value = values[valueOffsets[q] + blockOffset];
                        const double valueMagnitude = std::abs(static_cast<double>(value));
                        std::array<std::array<std::size_t, 4>, 8> distinct{};
                        std::size_t distinctCount = 0;

                        for (const std::array<std::size_t, 4>& permutation : kOrbitPermutations)
                        {
                            std::array<std::size_t, 4> tuple{};

                            for (std::size_t slot = 0; slot < 4; ++slot)
                            {
                                tuple[slot] = base[permutation[slot]];
                            }

                            bool duplicate = false;

                            for (std::size_t seen = 0; seen < distinctCount; ++seen)
                            {
                                if (distinct[seen] == tuple)
                                {
                                    duplicate = true;
                                    break;
                                }
                            }

                            if (!duplicate)
                            {
                                distinct[distinctCount] = tuple;
                                ++distinctCount;
                                const double rhoCd = density[tuple[2] * n + tuple[3]];
                                const double rhoBd = density[tuple[1] * n + tuple[3]];
                                const double weightMagnitude =
                                    2.0 * std::abs(rhoCd) + std::abs(rhoBd);
                                valueErrorSum += errorBound * weightMagnitude;
                                termAbsSum += (valueMagnitude + errorBound) * weightMagnitude;
                                const std::size_t coulombIndex = tuple[0] * n + tuple[1];
                                const std::size_t exchangeIndex = tuple[0] * n + tuple[2];

                                if constexpr (std::is_same_v<AccumT, float>)
                                {
                                    const float floatValue = static_cast<float>(value);
                                    accum[coulombIndex] +=
                                        floatValue * (2.0f * static_cast<float>(rhoCd));
                                    accum[exchangeIndex] +=
                                        floatValue * (-static_cast<float>(rhoBd));
                                } else
                                {
                                    const double doubleValue = static_cast<double>(value);
                                    accum[coulombIndex] += doubleValue * (2.0 * rhoCd);
                                    accum[exchangeIndex] -= doubleValue * rhoBd;
                                }
                            }

                            // Mark the block element this image falls on when
                            // its shells are the canonical quartet's shells.
                            bool inBlock = true;

                            for (std::size_t slot = 0; slot < 4; ++slot)
                            {
                                if (tuple[slot] < offsets[slot] ||
                                    tuple[slot] >= offsets[slot] + counts[slot])
                                {
                                    inBlock = false;
                                    break;
                                }
                            }

                            if (inBlock)
                            {
                                visited[EriBlockIndex(tuple[0] - offsets[0],
                                                      tuple[1] - offsets[1],
                                                      tuple[2] - offsets[2],
                                                      tuple[3] - offsets[3],
                                                      nI,
                                                      nJ,
                                                      nK,
                                                      nL)] = 1;
                            }
                        }
                    }
                }
            }
        }
    }
}

} // namespace

qcx::Result<FockLaneResult> BuildFockLane(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& coreHamiltonian,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    FockLanePrecision precision,
    const FockLaneOptions& options) {
    if (precision != FockLanePrecision::kFp64 && precision != FockLanePrecision::kFp32)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "fock lane: unknown precision value"});
    }

    if (options.maxBatchBytes == 0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "fock lane: maxBatchBytes must be positive"});
    }

    auto pairList = BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    const std::size_t n = pairList->functionCount;

    if (coreHamiltonian.Shape()[0] != n || coreHamiltonian.Shape()[1] != n ||
        density.Shape()[0] != n || density.Shape()[1] != n)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "fock lane: the core Hamiltonian and density must be n x n with n = " +
                           std::to_string(n)});
    }

    std::vector<double> core(n * n);
    std::vector<double> densityValues(n * n);
    double maximumCore = 0.0;
    double maximumDensity = 0.0;

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            core[i * n + j] = coreHamiltonian(i, j);
            densityValues[i * n + j] = density(i, j);

            if (!std::isfinite(core[i * n + j]) || !std::isfinite(densityValues[i * n + j]))
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "fock lane: the core Hamiltonian and density "
                                                  "must be finite"});
            }

            maximumCore = std::max(maximumCore, std::abs(core[i * n + j]));
            maximumDensity = std::max(maximumDensity, std::abs(densityValues[i * n + j]));
        }
    }

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = i + 1; j < n; ++j)
        {
            if (std::abs(densityValues[i * n + j] - densityValues[j * n + i]) >
                1e-10 * std::max(1.0, maximumDensity))
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                                  "fock lane: the density must be symmetric"});
            }
        }
    }

    qcx::integrals::EriBatchOptions batchOptions;
    batchOptions.maxBatchBytes = options.maxBatchBytes;
    const std::size_t pairCount = pairList->pairs.size();
    std::vector<double> schwarz(pairCount, 0.0);
    std::vector<double> pairDensityMax(pairCount, 0.0);

    if (options.screen)
    {
        std::vector<ShellQuartet> diagonal;
        diagonal.reserve(pairCount);

        for (const ShellPairIndex& pair : pairList->pairs)
        {
            diagonal.push_back(ShellQuartet{pair.i, pair.j, pair.i, pair.j});
        }

        auto diagonalBatch = ComputeEriBatch(molecule, basisSet, diagonal, batchOptions);

        if (!diagonalBatch.has_value())
        {
            return std::unexpected(qcx::WithContext(diagonalBatch.error(), "fock lane: "));
        }

        std::size_t diagonalOffset = 0;

        for (const ShellQuartet& computed : diagonalBatch->computed)
        {
            const std::size_t block = BlockSizeOf(*pairList, computed);
            double maximum = 0.0;

            for (std::size_t element = 0; element < block; ++element)
            {
                maximum =
                    std::max(maximum, std::abs(diagonalBatch->values[diagonalOffset + element]));
            }

            diagonalOffset += block;
            const std::size_t pairIndex = PairIndexOf(computed.i, computed.j, *pairList);
            schwarz[pairIndex] = std::max(schwarz[pairIndex], std::sqrt(maximum));
        }

        if (diagonalOffset != diagonalBatch->values.size())
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                              "fock lane: the diagonal pair batch's packed value "
                                              "count does not match its quartets"});
        }

        if (options.useDensityScreening)
        {
            for (std::size_t pair = 0; pair < pairCount; ++pair)
            {
                const std::size_t i = pairList->pairs[pair].i;
                const std::size_t j = pairList->pairs[pair].j;
                const std::size_t oI = pairList->shells[i].functionOffset;
                const std::size_t oJ = pairList->shells[j].functionOffset;
                const std::size_t nI = ShellFunctionCount(pairList->shells[i]);
                const std::size_t nJ = ShellFunctionCount(pairList->shells[j]);
                double maximum = 0.0;

                for (std::size_t a = 0; a < nI; ++a)
                {
                    for (std::size_t b = 0; b < nJ; ++b)
                    {
                        maximum =
                            std::max(maximum, std::abs(densityValues[(oI + a) * n + (oJ + b)]));
                    }
                }

                pairDensityMax[pair] = maximum;
            }
        }
    }

    std::vector<ShellQuartet> kept;
    std::size_t totalQuartets = 0;
    std::size_t droppedQuartets = 0;
    double droppedBound = 0.0;

    for (std::size_t bra = 0; bra < pairCount; ++bra)
    {
        for (std::size_t ket = 0; ket <= bra; ++ket)
        {
            ++totalQuartets;
            const ShellQuartet quartet{pairList->pairs[bra].i,
                                       pairList->pairs[bra].j,
                                       pairList->pairs[ket].i,
                                       pairList->pairs[ket].j};

            if (options.screen)
            {
                const double product = schwarz[bra] * schwarz[ket];
                bool keep = product >= SchwarzThreshold(options.accuracy);

                if (keep && options.useDensityScreening)
                {
                    const double densityMax =
                        std::max({pairDensityMax[bra],
                                  pairDensityMax[ket],
                                  pairDensityMax[PairOf(quartet.i, quartet.k, *pairList)],
                                  pairDensityMax[PairOf(quartet.j, quartet.l, *pairList)],
                                  pairDensityMax[PairOf(quartet.i, quartet.l, *pairList)],
                                  pairDensityMax[PairOf(quartet.j, quartet.k, *pairList)]});
                    keep = densityMax * product >= DensityThreshold(options.accuracy);
                }

                if (!keep)
                {
                    ++droppedQuartets;
                    droppedBound += 24.0 * maximumDensity * product *
                                    static_cast<double>(BlockSizeOf(*pairList, quartet));
                    continue;
                }
            }

            kept.push_back(quartet);
        }
    }

    std::vector<double> reduced(n * n, 0.0);
    double valueErrorSum = droppedBound;
    double termAbsSum = 0.0;

    if (!kept.empty())
    {
        if (precision == FockLanePrecision::kFp32)
        {
            auto batch = ComputeEriBatchCertified(molecule, basisSet, kept, batchOptions);

            if (!batch.has_value())
            {
                return std::unexpected(qcx::WithContext(batch.error(), "fock lane: "));
            }

            std::vector<std::size_t> offsets(batch->computed.size() + 1, 0);

            for (std::size_t q = 0; q < batch->computed.size(); ++q)
            {
                offsets[q + 1] = offsets[q] + BlockSizeOf(*pairList, batch->computed[q]);
            }

            if (offsets.back() != batch->values.size())
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                                  "fock lane: the certified batch's packed value "
                                                  "count does not match its quartets"});
            }

            std::vector<float> accum(n * n, 0.0f);
            ContractQuartets<float, float>(
                *pairList,
                n,
                densityValues,
                batch->computed,
                offsets,
                batch->values,
                [&](std::size_t q) { return batch->errorBounds[q]; },
                accum,
                valueErrorSum,
                termAbsSum);

            for (std::size_t element = 0; element < n * n; ++element)
            {
                reduced[element] = static_cast<double>(accum[element]);
            }
        } else
        {
            auto batch = ComputeEriBatch(molecule, basisSet, kept, batchOptions);

            if (!batch.has_value())
            {
                return std::unexpected(qcx::WithContext(batch.error(), "fock lane: "));
            }

            std::vector<std::size_t> offsets(batch->computed.size() + 1, 0);

            for (std::size_t q = 0; q < batch->computed.size(); ++q)
            {
                offsets[q + 1] = offsets[q] + BlockSizeOf(*pairList, batch->computed[q]);
            }

            if (offsets.back() != batch->values.size())
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                                  "fock lane: the fp64 batch's packed value count "
                                                  "does not match its quartets"});
            }

            std::vector<double> accum(n * n, 0.0);
            ContractQuartets<double, double>(
                *pairList,
                n,
                densityValues,
                batch->computed,
                offsets,
                batch->values,
                [](std::size_t) { return 0.0; },
                accum,
                valueErrorSum,
                termAbsSum);
            reduced = std::move(accum);
        }
    }

    auto fock = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({n, n});

    if (!fock.has_value())
    {
        return std::unexpected(fock.error());
    }

    double maximumReduced = 0.0;

    for (std::size_t i = 0; i < n; ++i)
    {
        for (std::size_t j = 0; j < n; ++j)
        {
            const std::size_t element = i * n + j;
            (*fock)(i, j) = core[element] + reduced[element];
            maximumReduced = std::max(maximumReduced, std::abs(reduced[element]));
        }
    }

    fock->MarkHostDirty();

    const std::size_t termsPerElement = 2 * n * n + 3;
    const double arithmeticBound =
        (precision == FockLanePrecision::kFp32 ? GammaSingle(termsPerElement)
                                               : GammaDouble(termsPerElement)) *
        termAbsSum;
    const double finalAdditionBound = GammaDouble(2) * (maximumCore + maximumReduced);

    FockLaneResult result{std::move(*fock),
                          valueErrorSum + arithmeticBound + finalAdditionBound,
                          valueErrorSum,
                          arithmeticBound + finalAdditionBound,
                          totalQuartets,
                          kept.size(),
                          droppedQuartets};
    return result;
}

} // namespace qcx::integrals
