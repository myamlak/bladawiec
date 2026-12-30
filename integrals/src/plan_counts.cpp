// The planner's deterministic counting pass (plan_counts.hpp): pure integer
// counting over the shell pair lists, the Schwarz neighbour list and the QFMM
// octree and interaction lists. No timing, no density, no thread schedule.

#include "qcx/integrals/plan_counts.hpp"

#include "internal/fock_screen.hpp"
#include "internal/md_batch.hpp"
#include "internal/qfmm_geometry.hpp"
#include "internal/qfmm_tree.hpp"
#include "qcx/integrals/screening.hpp"
#include "qcx/integrals/shell_pairs.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace qcx::integrals {
namespace {

// The Hermite count H(L) = (L+1)(L+2)(L+3)/6 of the pair total angular
// momentum L, the work-unit factor of plan_counts.hpp.
std::uint64_t HermiteCount(std::uint64_t totalL) noexcept {
    return (totalL + 1) * (totalL + 2) * (totalL + 3) / 6;
}

std::size_t WorkBucket(std::size_t totalL) noexcept {
    return std::min(totalL, kPlanWorkBuckets - 1);
}

// The per-shell primitive count and angular momentum of a flattened shell
// list: K_x and l_x of the work unit.
struct ShellWorkData {
    std::vector<std::size_t> primitives;
    std::vector<std::size_t> angularMomentum;
};

ShellWorkData BuildShellWorkData(const ShellPairList& pairList,
                                 const std::vector<internal::MdShellInput>& shells) {
    ShellWorkData data;
    data.primitives.resize(shells.size());
    data.angularMomentum.resize(shells.size());

    for (std::size_t shell = 0; shell < shells.size(); ++shell)
    {
        data.primitives[shell] = shells[shell].contractions.exponents.size();
        data.angularMomentum[shell] =
            static_cast<std::size_t>(pairList.shells[shell].angularMomentum);
    }

    return data;
}

// Adds one canonical pair-pair's work unit to the histogram and the visit
// counter: the quartet (bra | ket) with bra = (a, b), ket = (c, d).
void AccumulateQuartet(const ShellPairList& pairList,
                       const ShellWorkData& work,
                       std::size_t bra,
                       std::size_t ket,
                       PlanCounts& counts) {
    const ShellPairIndex& braPair = pairList.pairs[bra];
    const ShellPairIndex& ketPair = pairList.pairs[ket];
    const std::size_t a = braPair.i;
    const std::size_t b = braPair.j;
    const std::size_t c = ketPair.i;
    const std::size_t d = ketPair.j;
    const std::uint64_t weight = static_cast<std::uint64_t>(work.primitives[a]) *
                                 static_cast<std::uint64_t>(work.primitives[b]) *
                                 static_cast<std::uint64_t>(work.primitives[c]) *
                                 static_cast<std::uint64_t>(work.primitives[d]) *
                                 HermiteCount(work.angularMomentum[a] + work.angularMomentum[b]) *
                                 HermiteCount(work.angularMomentum[c] + work.angularMomentum[d]);
    const std::size_t bucket = WorkBucket(work.angularMomentum[a] + work.angularMomentum[b] +
                                          work.angularMomentum[c] + work.angularMomentum[d]);
    counts.wQ[bucket] += weight;
    ++counts.visits;
}

} // namespace

qcx::Result<PlanCounts> CountDirectWork(const qcx::molecule::Molecule& molecule,
                                        const qcx::basisset::BasisSet& basisSet,
                                        AccuracyPreset accuracy) {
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

    auto schwarz = ComputeSchwarzBounds(molecule, basisSet);

    if (!schwarz.has_value())
    {
        return std::unexpected(schwarz.error());
    }

    const ShellWorkData work = BuildShellWorkData(*pairList, *shells);
    std::vector<std::size_t> rowOffsets;
    std::vector<std::size_t> indices;
    internal::BuildNeighborList(*pairList, *schwarz, accuracy, rowOffsets, indices);

    PlanCounts counts;
    counts.pairs = pairList->pairs.size();

    for (std::size_t bra = 0; bra < pairList->pairs.size(); ++bra)
    {
        for (std::size_t position = rowOffsets[bra]; position < rowOffsets[bra + 1]; ++position)
        {
            AccumulateQuartet(*pairList, work, bra, indices[position], counts);
        }
    }

    return counts;
}

qcx::Result<PlanCounts> CountRiWork(const qcx::molecule::Molecule& molecule,
                                    const qcx::basisset::BasisSet& orbitalBasis,
                                    const qcx::basisset::BasisSet& auxBasis,
                                    AccuracyPreset accuracy,
                                    bool storeIntegralTensor) {
    auto orbitalPairs = BuildShellPairs(molecule, orbitalBasis);

    if (!orbitalPairs.has_value())
    {
        return std::unexpected(orbitalPairs.error());
    }

    auto orbitalShells = internal::FlattenShells(molecule, orbitalBasis, *orbitalPairs);

    if (!orbitalShells.has_value())
    {
        return std::unexpected(orbitalShells.error());
    }

    auto auxPairs = BuildShellPairs(molecule, auxBasis);

    if (!auxPairs.has_value())
    {
        return std::unexpected(auxPairs.error());
    }

    auto auxShells = internal::FlattenShells(molecule, auxBasis, *auxPairs);

    if (!auxShells.has_value())
    {
        return std::unexpected(auxShells.error());
    }

    auto orbitalSchwarz = ComputeSchwarzBounds(molecule, orbitalBasis);

    if (!orbitalSchwarz.has_value())
    {
        return std::unexpected(orbitalSchwarz.error());
    }

    auto auxSchwarz = ComputeSchwarzBounds(molecule, auxBasis);

    if (!auxSchwarz.has_value())
    {
        return std::unexpected(auxSchwarz.error());
    }

    const ShellWorkData orbitalWork = BuildShellWorkData(*orbitalPairs, *orbitalShells);
    const ShellWorkData auxWork = BuildShellWorkData(*auxPairs, *auxShells);
    const std::size_t nAuxShells = auxPairs->shells.size();
    const double threshold = SchwarzThreshold(accuracy) * internal::kNeighborListSlack;

    // The auxiliary self-bound Q_PP of every auxiliary shell.
    std::vector<double> auxSelfBound(nAuxShells, 0.0);

    for (std::size_t aux = 0; aux < nAuxShells; ++aux)
    {
        auxSelfBound[aux] = (*auxSchwarz)[PairIndexOf(aux, aux, *auxPairs)];
    }

    PlanCounts counts;
    counts.pairs = orbitalPairs->pairs.size();

    for (std::size_t pair = 0; pair < orbitalPairs->pairs.size(); ++pair)
    {
        const double orbitalBound = (*orbitalSchwarz)[pair];

        if (orbitalBound <= 0.0)
        {
            continue;
        }

        const ShellPairIndex& braPair = orbitalPairs->pairs[pair];
        const std::size_t a = braPair.i;
        const std::size_t b = braPair.j;
        const std::uint64_t pairPrimitives = static_cast<std::uint64_t>(orbitalWork.primitives[a]) *
                                             static_cast<std::uint64_t>(orbitalWork.primitives[b]);
        const std::uint64_t pairHermite =
            HermiteCount(orbitalWork.angularMomentum[a] + orbitalWork.angularMomentum[b]);

        for (std::size_t aux = 0; aux < nAuxShells; ++aux)
        {
            if (orbitalBound * auxSelfBound[aux] < threshold)
            {
                continue;
            }

            const std::uint64_t weight = pairPrimitives *
                                         static_cast<std::uint64_t>(auxWork.primitives[aux]) *
                                         pairHermite * HermiteCount(auxWork.angularMomentum[aux]);
            const std::size_t bucket =
                WorkBucket(orbitalWork.angularMomentum[a] + orbitalWork.angularMomentum[b] +
                           auxWork.angularMomentum[aux]);
            counts.w3c[bucket] += weight;
            ++counts.visits;
        }
    }

    if (storeIntegralTensor)
    {
        const std::uint64_t nOrbital = orbitalPairs->functionCount;
        const std::uint64_t nAux = auxPairs->functionCount;
        counts.storeBytes = 8ULL * nOrbital * nOrbital * nAux;
    }

    return counts;
}

qcx::Result<PlanCounts> CountQfmmWork(const qcx::molecule::Molecule& molecule,
                                      const qcx::basisset::BasisSet& basisSet,
                                      AccuracyPreset accuracy) {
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

    auto schwarz = ComputeSchwarzBounds(molecule, basisSet);

    if (!schwarz.has_value())
    {
        return std::unexpected(schwarz.error());
    }

    auto pairStore = internal::BuildPairData(molecule, basisSet, *pairList);

    if (!pairStore.has_value())
    {
        return std::unexpected(pairStore.error());
    }

    // The QFMM Create defaults: the product-ball geometry model, leaf size 8,
    // the preset's own separation angle and multipole order.
    const std::vector<internal::QfmmPairGeometry> geometries = internal::ComputePairGeometries(
        *pairStore, QfmmExtentForPreset(accuracy), internal::QfmmExtentModel::kProductBall);
    auto tree = internal::BuildQfmmTree(geometries);
    // The octree call's result is checked after the pair-list checks above;
    // the error path keeps the QFMM counts total.
    if (!tree.has_value())
    {
        return std::unexpected(tree.error());
    }

    const double theta = ThetaForPreset(accuracy);
    std::vector<std::pair<std::size_t, std::size_t>> farFieldPairs;
    std::vector<std::pair<std::size_t, std::size_t>> nearFieldLeafPairs;
    internal::BuildInteractionLists(*tree, theta, farFieldPairs, nearFieldLeafPairs);

    const ShellWorkData work = BuildShellWorkData(*pairList, *shells);
    const std::size_t nPairs = pairList->pairs.size();
    const double threshold = SchwarzThreshold(accuracy) * internal::kNeighborListSlack;

    // The per-leaf pair lists (ascending pair index), as the leaf-driven
    // neighbour list builds them.
    std::vector<std::vector<std::size_t>> leafPairs(tree->nodes.size());

    for (std::size_t pair = 0; pair < nPairs; ++pair)
    {
        leafPairs[tree->leafOfPair[pair]].push_back(pair);
    }

    PlanCounts counts;
    counts.pairs = nPairs;
    counts.farPairs = farFieldPairs.size();
    const std::uint64_t orderPlusOne = static_cast<std::uint64_t>(LMultForPreset(accuracy)) + 1ULL;
    counts.m2l = static_cast<std::uint64_t>(farFieldPairs.size()) * orderPlusOne * orderPlusOne *
                 orderPlusOne * orderPlusOne;

    for (const auto& [leafA, leafB] : nearFieldLeafPairs)
    {
        const std::vector<std::size_t>& pairsA = leafPairs[leafA];
        const std::vector<std::size_t>& pairsB = leafPairs[leafB];

        if (leafA == leafB)
        {
            for (std::size_t i = 0; i < pairsA.size(); ++i)
            {
                for (std::size_t j = 0; j <= i; ++j)
                {
                    const std::size_t bra = pairsA[i];
                    const std::size_t ket = pairsA[j];

                    if ((*schwarz)[bra] * (*schwarz)[ket] >= threshold)
                    {
                        AccumulateQuartet(*pairList, work, bra, ket, counts);
                    }
                }
            }
        } else
        {
            for (const std::size_t p : pairsA)
            {
                for (const std::size_t q : pairsB)
                {
                    const std::size_t bra = std::max(p, q);
                    const std::size_t ket = std::min(p, q);

                    if ((*schwarz)[bra] * (*schwarz)[ket] >= threshold)
                    {
                        AccumulateQuartet(*pairList, work, bra, ket, counts);
                    }
                }
            }
        }
    }

    return counts;
}

} // namespace qcx::integrals
