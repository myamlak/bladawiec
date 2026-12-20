#include "qcx/scf/mixed_energy.hpp"

#include "internal/bunch_kaufman.hpp"
#include "qcx/integrals/eri_batch.hpp"
#include "qcx/integrals/eri_block_layout.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/scf/refusals.hpp"

#include <Eigen/Dense>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace qcx::scf {

namespace {

// The eight-folding group of a real two-electron integral as position
// permutations of the tuple (p, q, r, s).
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

using QuartetKey = std::tuple<std::size_t, std::size_t, std::size_t, std::size_t>;

QuartetKey KeyOf(const qcx::integrals::ShellQuartet& quartet) {
    return {quartet.i, quartet.j, quartet.k, quartet.l};
}

// The energy weight of one AO index tuple: w_pqrs = 1/2 D_pq D_rs - 1/4 D_pr
// D_qs.
double WeightOf(const Eigen::MatrixXd& density, const std::array<std::size_t, 4>& tuple) {
    const auto p = static_cast<Eigen::Index>(tuple[0]);
    const auto q = static_cast<Eigen::Index>(tuple[1]);
    const auto r = static_cast<Eigen::Index>(tuple[2]);
    const auto s = static_cast<Eigen::Index>(tuple[3]);
    return 0.5 * density(p, q) * density(r, s) - 0.25 * density(p, r) * density(q, s);
}

// One canonical shell quartet's orbit decomposition: for each unvisited block
// representative, the sum of w over the distinct AO tuples of its symmetry
// orbit, and the orbit's summed |w|.
struct QuartetOrbit {
    /// One orbit representative: its packed block offset, the signed sum of
    /// its orbit's tuple weights, the orbit's summed |tuple weight|, and the
    /// orbit's summed absolute product-and-difference terms
    /// (|0.5 D_pq D_rs| + |0.25 D_pr D_qs|), which bound the rounding of the
    /// weight construction.
    struct Representative {
        std::size_t offset = 0;
        double weight = 0.0;
        double absoluteWeight = 0.0;
        double productAbsoluteSum = 0.0;
    };

    /// One entry per orbit representative in the canonical block.
    std::vector<Representative> representatives;
    /// The summed |w| over every AO tuple of the quartet's symmetry class.
    double absoluteWeightSum = 0.0;
};

QuartetOrbit BuildQuartetOrbit(const qcx::integrals::ShellPairList& pairList,
                               const qcx::integrals::ShellQuartet& quartet,
                               const Eigen::MatrixXd& density) {
    const qcx::integrals::ShellInfo& shellI = pairList.shells[quartet.i];
    const qcx::integrals::ShellInfo& shellJ = pairList.shells[quartet.j];
    const qcx::integrals::ShellInfo& shellK = pairList.shells[quartet.k];
    const qcx::integrals::ShellInfo& shellL = pairList.shells[quartet.l];
    const std::size_t nI = qcx::integrals::ShellFunctionCount(shellI);
    const std::size_t nJ = qcx::integrals::ShellFunctionCount(shellJ);
    const std::size_t nK = qcx::integrals::ShellFunctionCount(shellK);
    const std::size_t nL = qcx::integrals::ShellFunctionCount(shellL);
    const std::size_t offsets[4] = {
        shellI.functionOffset, shellJ.functionOffset, shellK.functionOffset, shellL.functionOffset};
    const std::size_t counts[4] = {nI, nJ, nK, nL};
    const std::size_t blockSize = nI * nJ * nK * nL;
    std::vector<std::uint8_t> visited(blockSize, 0);
    QuartetOrbit orbit;

    for (std::size_t fi = 0; fi < nI; ++fi)
    {
        for (std::size_t fj = 0; fj < nJ; ++fj)
        {
            for (std::size_t fk = 0; fk < nK; ++fk)
            {
                for (std::size_t fl = 0; fl < nL; ++fl)
                {
                    const std::size_t offset =
                        qcx::integrals::EriBlockIndex(fi, fj, fk, fl, nI, nJ, nK, nL);

                    if (visited[offset] != 0)
                    {
                        continue;
                    }

                    const std::array<std::size_t, 4> base{
                        offsets[0] + fi, offsets[1] + fj, offsets[2] + fk, offsets[3] + fl};
                    std::array<std::array<std::size_t, 4>, 8> distinct{};
                    std::size_t distinctCount = 0;
                    double signedWeight = 0.0;
                    double absoluteWeight = 0.0;
                    double productAbsoluteSum = 0.0;

                    for (const auto& permutation : kOrbitPermutations)
                    {
                        std::array<std::size_t, 4> tuple{};
                        bool duplicate = false;

                        for (std::size_t slot = 0; slot < 4; ++slot)
                        {
                            tuple[slot] = base[permutation[slot]];
                        }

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
                            const double weight = WeightOf(density, tuple);
                            const auto p = static_cast<Eigen::Index>(tuple[0]);
                            const auto q = static_cast<Eigen::Index>(tuple[1]);
                            const auto r = static_cast<Eigen::Index>(tuple[2]);
                            const auto s = static_cast<Eigen::Index>(tuple[3]);
                            signedWeight += weight;
                            absoluteWeight += std::abs(weight);
                            productAbsoluteSum += 0.5 * std::abs(density(p, q) * density(r, s)) +
                                                  0.25 * std::abs(density(p, r) * density(q, s));
                        }

                        // Mark the block element this image falls on when its
                        // shells are the canonical quartet's shells.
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
                            visited[qcx::integrals::EriBlockIndex(tuple[0] - offsets[0],
                                                                  tuple[1] - offsets[1],
                                                                  tuple[2] - offsets[2],
                                                                  tuple[3] - offsets[3],
                                                                  nI,
                                                                  nJ,
                                                                  nK,
                                                                  nL)] = 1;
                        }
                    }

                    orbit.representatives.push_back(QuartetOrbit::Representative{
                        offset, signedWeight, absoluteWeight, productAbsoluteSum});
                    orbit.absoluteWeightSum += absoluteWeight;
                }
            }
        }
    }

    return orbit;
}

std::size_t BlockSizeOf(const qcx::integrals::ShellPairList& pairList,
                        const qcx::integrals::ShellQuartet& quartet) {
    return qcx::integrals::ShellFunctionCount(pairList.shells[quartet.i]) *
           qcx::integrals::ShellFunctionCount(pairList.shells[quartet.j]) *
           qcx::integrals::ShellFunctionCount(pairList.shells[quartet.k]) *
           qcx::integrals::ShellFunctionCount(pairList.shells[quartet.l]);
}

} // namespace

qcx::Result<MixedEnergy> EvaluateMixedEnergy(const qcx::molecule::Molecule& molecule,
                                             const qcx::basisset::BasisSet& basisSet,
                                             const Eigen::MatrixXd& density,
                                             const MixedEnergyOptions& options) {
    if (options.target < 0.0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "mixed energy: the target must be non-negative"});
    }

    if (!(options.maxFp64Fraction > 0.0 && options.maxFp64Fraction <= 1.0))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "mixed energy: the double-precision fraction cap must lie in (0, 1]"});
    }

    if (options.maxBatchBytes == 0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "mixed energy: maxBatchBytes must be positive"});
    }

    if (options.relativeBound.has_value() &&
        !(std::isfinite(*options.relativeBound) && *options.relativeBound > 0.0))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "mixed energy: the relative error bound must be positive and finite"});
    }

    if (density.rows() < 1 || density.rows() != density.cols())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "mixed energy: the density must be square and non-empty"});
    }

    if (!density.allFinite())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "mixed energy: the density must be finite"});
    }

    if ((density - density.transpose()).norm() > 1e-10 * std::max(1.0, density.norm()))
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "mixed energy: the density must be symmetric"});
    }

    auto pairList = qcx::integrals::BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    if (pairList->functionCount != static_cast<std::size_t>(density.rows()))
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "mixed energy: the density is " + std::to_string(density.rows()) + " x " +
                           std::to_string(density.cols()) + " but the basis has " +
                           std::to_string(pairList->functionCount) + " functions"});
    }

    // Every canonical shell quartet (pair order is the canonical 8-fold
    // order: i <= j, k <= l, pair(i,j) >= pair(k,l)).
    std::vector<qcx::integrals::ShellQuartet> quartets;
    const std::size_t pairCount = pairList->pairs.size();

    for (std::size_t bra = 0; bra < pairCount; ++bra)
    {
        for (std::size_t ket = 0; ket <= bra; ++ket)
        {
            quartets.push_back(qcx::integrals::ShellQuartet{pairList->pairs[bra].i,
                                                            pairList->pairs[bra].j,
                                                            pairList->pairs[ket].i,
                                                            pairList->pairs[ket].j});
        }
    }

    qcx::integrals::EriBatchOptions batchOptions;
    batchOptions.maxBatchBytes = options.maxBatchBytes;
    auto certified =
        qcx::integrals::ComputeEriBatchCertified(molecule, basisSet, quartets, batchOptions);

    if (!certified.has_value())
    {
        return std::unexpected(qcx::WithContext(certified.error(), "mixed energy: "));
    }

    const std::size_t quartetCount = certified->computed.size();

    if (quartetCount == 0)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "mixed energy: the basis returned no shell quartets"});
    }

    std::vector<QuartetOrbit> orbits;
    orbits.reserve(quartetCount);
    std::vector<std::size_t> valueOffsets(quartetCount + 1, 0);

    for (std::size_t index = 0; index < quartetCount; ++index)
    {
        orbits.push_back(BuildQuartetOrbit(*pairList, certified->computed[index], density));
        valueOffsets[index + 1] =
            valueOffsets[index] + BlockSizeOf(*pairList, certified->computed[index]);
    }

    if (valueOffsets.back() != certified->values.size())
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                          "mixed energy: the certified batch's packed value count "
                                          "does not match its quartets"});
    }

    // The Schwarz product Q_bra Q_ket of every quartet when the relative-error
    // model is engaged: Q_pair = sqrt(max |(ab|ab)|) of the pair's diagonal
    // block, computed in double precision.
    std::vector<double> schwarzProducts;

    if (options.relativeBound.has_value())
    {
        std::vector<qcx::integrals::ShellQuartet> diagonal;
        diagonal.reserve(pairCount);

        for (const qcx::integrals::ShellPairIndex& pair : pairList->pairs)
        {
            diagonal.push_back(qcx::integrals::ShellQuartet{pair.i, pair.j, pair.i, pair.j});
        }

        auto diagonalBatch =
            qcx::integrals::ComputeEriBatch(molecule, basisSet, diagonal, batchOptions);

        if (!diagonalBatch.has_value())
        {
            return std::unexpected(qcx::WithContext(diagonalBatch.error(), "mixed energy: "));
        }

        std::vector<double> schwarz(pairCount, 0.0);
        std::size_t diagonalOffset = 0;

        for (const qcx::integrals::ShellQuartet& computed : diagonalBatch->computed)
        {
            const std::size_t block = BlockSizeOf(*pairList, computed);
            double maximum = 0.0;

            for (std::size_t element = 0; element < block; ++element)
            {
                maximum =
                    std::max(maximum, std::abs(diagonalBatch->values[diagonalOffset + element]));
            }

            diagonalOffset += block;
            const std::size_t pairIndex =
                qcx::integrals::PairIndexOf(computed.i, computed.j, *pairList);
            schwarz[pairIndex] = std::max(schwarz[pairIndex], std::sqrt(maximum));
        }

        if (diagonalOffset != diagonalBatch->values.size())
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                              "mixed energy: the diagonal pair batch's packed "
                                              "value count does not match its quartets"});
        }

        schwarzProducts.resize(quartetCount);

        for (std::size_t index = 0; index < quartetCount; ++index)
        {
            const qcx::integrals::ShellQuartet& quartet = certified->computed[index];
            const std::size_t braPair =
                qcx::integrals::PairIndexOf(quartet.i, quartet.j, *pairList);
            const std::size_t ketPair =
                qcx::integrals::PairIndexOf(quartet.k, quartet.l, *pairList);
            schwarzProducts[index] = schwarz[braPair] * schwarz[ketPair];
        }
    }

    std::vector<double> contributionBounds(quartetCount, 0.0);
    double termSum = 0.0;
    double weightErrorSum = 0.0;
    std::size_t representativeCount = 0;

    for (std::size_t index = 0; index < quartetCount; ++index)
    {
        const double bound = options.relativeBound.has_value()
                                 ? (*options.relativeBound) * schwarzProducts[index] *
                                       orbits[index].absoluteWeightSum
                                 : certified->errorBounds[index] * orbits[index].absoluteWeightSum;
        contributionBounds[index] = bound;
        double absoluteValueWeight = 0.0;

        for (const QuartetOrbit::Representative& representative : orbits[index].representatives)
        {
            const double value =
                static_cast<double>(certified->values[valueOffsets[index] + representative.offset]);
            const double valueMagnitude = std::abs(value) + certified->errorBounds[index];
            absoluteValueWeight += valueMagnitude * std::abs(representative.weight);
            // The orbit weight is built from its tuples' products (two
            // multiplications and a subtraction per tuple, gamma_3 on the
            // absolute product terms) and the orbit's sum of at most eight
            // tuple weights (gamma_8 on the summed absolute weights). The
            // rounding does not cancel when the signed weights do.
            weightErrorSum += (internal::GammaRounding(3) * representative.productAbsoluteSum +
                               internal::GammaRounding(8) * representative.absoluteWeight) *
                              valueMagnitude;
            ++representativeCount;
        }

        termSum += absoluteValueWeight;
    }

    const double accumulationBound = internal::GammaRounding(representativeCount + 1) * termSum;
    const double summationBound = accumulationBound + weightErrorSum;
    const double tailAllowance = options.target - summationBound;

    // Rank the quartets by their contribution bound, descending, and take the
    // smallest prefix whose remaining tail bound fits the allowance.
    std::vector<std::size_t> order(quartetCount);
    std::vector<std::size_t> position(quartetCount, 0);

    for (std::size_t index = 0; index < quartetCount; ++index)
    {
        order[index] = index;
    }

    std::stable_sort(order.begin(), order.end(), [&](std::size_t left, std::size_t right) {
        return contributionBounds[left] > contributionBounds[right];
    });

    for (std::size_t rank = 0; rank < quartetCount; ++rank)
    {
        position[order[rank]] = rank;
    }

    std::vector<double> suffixTail(quartetCount + 1, 0.0);

    for (std::size_t rank = quartetCount; rank-- > 0;)
    {
        suffixTail[rank] = suffixTail[rank + 1] + contributionBounds[order[rank]];
    }

    std::size_t prefixCount = quartetCount;

    if (tailAllowance > 0.0)
    {
        for (std::size_t prefix = 0; prefix <= quartetCount; ++prefix)
        {
            if (suffixTail[prefix] <= tailAllowance)
            {
                prefixCount = prefix;
                break;
            }
        }
    }

    const double fp64Fraction =
        static_cast<double>(prefixCount) / static_cast<double>(quartetCount);

    if (fp64Fraction > options.maxFp64Fraction)
    {
        return std::unexpected(
            qcx::Refuse(refusal::kMixedEvaluationBudget,
                        "mixed energy: the target " + std::to_string(options.target) +
                            " Eh needs a double-precision prefix of " +
                            std::to_string(prefixCount) + " of " + std::to_string(quartetCount) +
                            " quartets (fraction " + std::to_string(fp64Fraction) +
                            "), above the cap " + std::to_string(options.maxFp64Fraction)));
    }

    // The fp64 prefix: recompute the selected quartets through the fp64
    // pipeline and contract them.
    double twoElectronEnergy = 0.0;
    double tailBoundUsed = 0.0;

    if (prefixCount > 0)
    {
        std::vector<qcx::integrals::ShellQuartet> prefixQuartets;
        prefixQuartets.reserve(prefixCount);

        for (std::size_t rank = 0; rank < prefixCount; ++rank)
        {
            prefixQuartets.push_back(certified->computed[order[rank]]);
        }

        auto fp64Batch =
            qcx::integrals::ComputeEriBatch(molecule, basisSet, prefixQuartets, batchOptions);

        if (!fp64Batch.has_value())
        {
            return std::unexpected(qcx::WithContext(fp64Batch.error(), "mixed energy: "));
        }

        std::vector<std::size_t> fp64Offsets(fp64Batch->computed.size() + 1, 0);

        for (std::size_t index = 0; index < fp64Batch->computed.size(); ++index)
        {
            fp64Offsets[index + 1] =
                fp64Offsets[index] + BlockSizeOf(*pairList, fp64Batch->computed[index]);
        }

        if (fp64Offsets.back() != fp64Batch->values.size())
        {
            return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                              "mixed energy: the fp64 batch's packed value count "
                                              "does not match its quartets"});
        }

        std::map<QuartetKey, std::size_t> certifiedIndex;

        for (std::size_t index = 0; index < quartetCount; ++index)
        {
            certifiedIndex[KeyOf(certified->computed[index])] = index;
        }

        for (std::size_t index = 0; index < fp64Batch->computed.size(); ++index)
        {
            const auto found = certifiedIndex.find(KeyOf(fp64Batch->computed[index]));

            if (found == certifiedIndex.end())
            {
                return std::unexpected(qcx::Error{qcx::ErrorCode::kInternalError,
                                                  "mixed energy: the fp64 batch returned a "
                                                  "quartet outside the requested prefix"});
            }

            const QuartetOrbit& orbit = orbits[found->second];
            double contribution = 0.0;

            for (const QuartetOrbit::Representative& representative : orbit.representatives)
            {
                contribution += fp64Batch->values[fp64Offsets[index] + representative.offset] *
                                representative.weight;
            }

            twoElectronEnergy += contribution;
        }
    }

    // The fp32 tail: contract the certified values of the quartets outside the
    // prefix.
    for (std::size_t index = 0; index < quartetCount; ++index)
    {
        if (position[index] < prefixCount)
        {
            continue;
        }

        tailBoundUsed += contributionBounds[index];
        const QuartetOrbit& orbit = orbits[index];
        double contribution = 0.0;

        for (const QuartetOrbit::Representative& representative : orbit.representatives)
        {
            contribution += static_cast<double>(
                                certified->values[valueOffsets[index] + representative.offset]) *
                            representative.weight;
        }

        twoElectronEnergy += contribution;
    }

    MixedEnergy result;
    result.energy = twoElectronEnergy;
    result.tailBound = tailBoundUsed;
    result.summationBound = summationBound;
    result.errorBound = tailBoundUsed + summationBound;
    result.relativeModel = options.relativeBound.has_value();
    result.relativeBound = options.relativeBound.value_or(0.0);
    result.fp64Fraction = fp64Fraction;
    result.fp64Quartets = prefixCount;
    result.tailQuartets = quartetCount - prefixCount;
    result.target = options.target;
    return result;
}

} // namespace qcx::scf
