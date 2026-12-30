#pragma once

/// \file
/// The LinK exchange screen: a candidate generator over the exchange-only
/// density gate. The gate keeps a quartet (ab|ce) when the four exchange
/// terms of the density blocks (a,c), (b,e), (a,e) and (b,c) reach the
/// threshold. The walk enumerates the candidates through three
/// threshold-sorted shell lists (La, Sb, Mc) at a quarter of the threshold,
/// emits each canonical quartet once by a fixed first-qualifying-block rule,
/// and re-applies the unchanged QuartetDensityGate, so the kept quartet set
/// is the direct screen's exchange-only set exactly while the O(nPairs^2)
/// neighbour list is replaced by O(nShells * partners) lists.

#include "fock_screen.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <vector>

namespace qcx::integrals::internal {

/// The relative guard on the list-membership and break comparisons against
/// the walk threshold. The list key products (Q_ab Pmax_b Qglob and
/// |P|_be Qmax_e Qglob) mathematically dominate the quartet term
/// Q_ab |P|_be Q_ec, but the two are different floating-point
/// associations, so a term exactly at the threshold could round above it
/// while its list key rounds below by an ulp; the guard keeps such an entry
/// in the list and past the break (the emitted term is still tested by the
/// exact shared expression, so the guard changes only work, never the set).
inline constexpr double kLinkThresholdGuard = 1.0 - 1e-12;

/// The density-independent lists of the LinK walk: the symmetric Schwarz
/// matrix, each shell's largest Schwarz partner, the global maximum, and
/// the Mc lists sorted by Q_ec (density-free, built once per pair list and
/// reused across calls).
struct LinkStaticLists {
    std::size_t shellCount = 0; ///< Number of shells.
    std::vector<double> schwarzSym; ///< shells x shells, Q_xy symmetric (0 for an absent pair).
    std::vector<double> qMax; ///< Per shell: max_c Q_ec.
    double qGlobal = 0.0; ///< Largest Q_xy.
    std::vector<std::vector<std::uint32_t>> mc; ///< Mc[e]: c with Q_ec > 0, descending Q_ec.
    std::size_t staticEntries = 0; ///< Total Mc entries.
};

/// The density-dependent lists and tables of one call's LinK walk.
struct LinkLists {
    const LinkStaticLists* base = nullptr; ///< The static lists (must outlive this object).
    std::vector<double> densitySym; ///< shells x shells, |P|_xy symmetric block maxima.
    std::vector<double> pMax; ///< Per shell: max_e |P|_be.
    std::vector<std::vector<std::uint32_t>> la; ///< La[a]: b with Q_ab Pmax_b Qglob >= tau/4.
    std::vector<std::vector<std::uint32_t>> sb; ///< Sb[b]: e with |P|_be Qmax_e Qglob >= tau/4.
    double densityThreshold = 0.0; ///< tau.
    double walkThreshold = 0.0; ///< tau / 4.
    std::size_t listEntries = 0; ///< La + Sb + Mc entries.
};

/// The walk's counted work.
struct LinkWalkCounters {
    std::size_t visits = 0; ///< Loop iterations, each loop's terminating test included.
    std::size_t emitted = 0; ///< Ordered tuples clearing all three breaks, before the dedupe.
};

/// Builds the density-independent lists (Mc, the symmetric Schwarz matrix,
/// the per-shell and global Schwarz maxima).
/// \param pairList The shell and canonical pair list.
/// \param schwarz The per-canonical-pair Schwarz bounds (pair-index order).
/// \returns The static lists.
inline LinkStaticLists BuildLinkStaticLists(const ShellPairList& pairList,
                                            const std::vector<double>& schwarz) {
    LinkStaticLists lists;
    lists.shellCount = pairList.shells.size();
    const std::size_t nShells = lists.shellCount;
    lists.schwarzSym.assign(nShells * nShells, 0.0);

    for (std::size_t p = 0; p < pairList.pairs.size(); ++p)
    {
        const std::size_t i = pairList.pairs[p].i;
        const std::size_t j = pairList.pairs[p].j;
        const double value = p < schwarz.size() ? schwarz[p] : 0.0;
        lists.schwarzSym[i * nShells + j] = value;
        lists.schwarzSym[j * nShells + i] = value;
    }

    lists.qMax.assign(nShells, 0.0);
    lists.mc.assign(nShells, {});

    for (std::size_t x = 0; x < nShells; ++x)
    {
        double maximum = 0.0;

        for (std::size_t y = 0; y < nShells; ++y)
        {
            const double q = lists.schwarzSym[x * nShells + y];
            maximum = std::max(maximum, q);

            if (q > 0.0)
            {
                lists.mc[x].push_back(static_cast<std::uint32_t>(y));
            }
        }

        lists.qMax[x] = maximum;
        lists.qGlobal = std::max(lists.qGlobal, maximum);
        std::stable_sort(
            lists.mc[x].begin(), lists.mc[x].end(), [&](std::uint32_t left, std::uint32_t right) {
                return lists.schwarzSym[x * nShells + left] > lists.schwarzSym[x * nShells + right];
            });
        lists.staticEntries += lists.mc[x].size();
    }

    return lists;
}

/// Builds the per-call density lists La and Sb and the symmetric |P| table
/// from the canonical pair maxima (for a non-symmetric density these are
/// the block maxima of max(|P|, |P^T|), which are already symmetric).
/// \param pairList The shell and canonical pair list.
/// \param base The static lists built for the same pair list.
/// \param pairMaxDensity The canonical pair maxima (pair-index order).
/// \param densityThreshold The density threshold tau (the walk uses tau/4).
/// \returns The per-call lists.
inline LinkLists BuildLinkLists(const ShellPairList& pairList,
                                const LinkStaticLists& base,
                                const std::vector<double>& pairMaxDensity,
                                double densityThreshold) {
    LinkLists lists;
    lists.base = &base;
    lists.densityThreshold = densityThreshold;
    lists.walkThreshold = 0.25 * densityThreshold;
    const std::size_t nShells = base.shellCount;
    lists.densitySym.assign(nShells * nShells, 0.0);

    for (std::size_t p = 0; p < pairList.pairs.size() && p < pairMaxDensity.size(); ++p)
    {
        const std::size_t i = pairList.pairs[p].i;
        const std::size_t j = pairList.pairs[p].j;
        lists.densitySym[i * nShells + j] = pairMaxDensity[p];
        lists.densitySym[j * nShells + i] = pairMaxDensity[p];
    }

    lists.pMax.assign(nShells, 0.0);

    for (std::size_t b = 0; b < nShells; ++b)
    {
        double maximum = 0.0;

        for (std::size_t e = 0; e < nShells; ++e)
        {
            maximum = std::max(maximum, lists.densitySym[b * nShells + e]);
        }

        lists.pMax[b] = maximum;
    }

    lists.la.assign(nShells, {});
    lists.sb.assign(nShells, {});
    const double cutoff = lists.walkThreshold;
    const double guardedCutoff = cutoff * kLinkThresholdGuard;
    const double qGlobal = base.qGlobal;

    for (std::size_t a = 0; a < nShells; ++a)
    {
        for (std::size_t b = 0; b < nShells; ++b)
        {
            const double key = base.schwarzSym[a * nShells + b] * lists.pMax[b];

            if (key * qGlobal >= guardedCutoff)
            {
                lists.la[a].push_back(static_cast<std::uint32_t>(b));
            }
        }

        std::stable_sort(
            lists.la[a].begin(), lists.la[a].end(), [&](std::uint32_t left, std::uint32_t right) {
                return base.schwarzSym[a * nShells + left] * lists.pMax[left] >
                       base.schwarzSym[a * nShells + right] * lists.pMax[right];
            });
        lists.listEntries += lists.la[a].size();
    }

    for (std::size_t b = 0; b < nShells; ++b)
    {
        for (std::size_t e = 0; e < nShells; ++e)
        {
            const double key = lists.densitySym[b * nShells + e] * base.qMax[e];

            if (key * qGlobal >= guardedCutoff)
            {
                lists.sb[b].push_back(static_cast<std::uint32_t>(e));
            }
        }

        std::stable_sort(
            lists.sb[b].begin(), lists.sb[b].end(), [&](std::uint32_t left, std::uint32_t right) {
                return lists.densitySym[b * nShells + left] * base.qMax[left] >
                       lists.densitySym[b * nShells + right] * base.qMax[right];
            });
        lists.listEntries += lists.sb[b].size();
    }

    lists.listEntries += base.staticEntries;
    return lists;
}

/// The fixed first-qualifying density block of a canonical quartet: the
/// first block in the order (p1.i,p2.i), (p1.i,p2.j), (p1.j,p2.i),
/// (p1.j,p2.j) whose exchange term Q_p1 |P|_block Q_p2 reaches the walk
/// threshold.
/// \param lists The per-call lists.
/// \param p1 The canonical bra pair index.
/// \param p2 The canonical ket pair index.
/// \param pairList The pair list p1 and p2 index.
/// \returns The qualifying block's ordered shell pair, or {max, max} when no
/// block reaches the threshold.
inline std::pair<std::size_t, std::size_t> FirstQualifyingBlock(const LinkLists& lists,
                                                                std::size_t p1,
                                                                std::size_t p2,
                                                                const ShellPairList& pairList) {
    const std::size_t nShells = lists.base->shellCount;
    const ShellPairIndex& bra = pairList.pairs[p1];
    const ShellPairIndex& ket = pairList.pairs[p2];
    const double q1 = lists.base->schwarzSym[bra.i * nShells + bra.j];
    const double q2 = lists.base->schwarzSym[ket.i * nShells + ket.j];
    const std::pair<std::size_t, std::size_t> blocks[4] = {
        {bra.i, ket.i}, {bra.i, ket.j}, {bra.j, ket.i}, {bra.j, ket.j}};

    for (const auto& block : blocks)
    {
        if (q1 * lists.densitySym[block.first * nShells + block.second] * q2 >= lists.walkThreshold)
        {
            return block;
        }
    }

    return {static_cast<std::size_t>(-1), static_cast<std::size_t>(-1)};
}

/// Walks the LinK candidate generator over the bra shells [aBegin, aEnd) and
/// calls \p emit for every canonical quartet candidate (bra pair index >=
/// ket pair index) that clears the walk, each emitted once; the caller
/// re-applies the unchanged QuartetDensityGate.
/// \param pairList The pair list.
/// \param lists The per-call lists.
/// \param aBegin First bra shell row.
/// \param aEnd One past the last bra shell row.
/// \param emit Callable with signature void(std::size_t bra, std::size_t ket).
/// \param counters Optional counted work, accumulated into.
template <typename Emit>
void WalkLinkCandidatesRange(const ShellPairList& pairList,
                             const LinkLists& lists,
                             std::size_t aBegin,
                             std::size_t aEnd,
                             Emit&& emit,
                             LinkWalkCounters* counters = nullptr) {
    const LinkStaticLists& base = *lists.base;
    const std::size_t nShells = base.shellCount;
    const double cutoff = lists.walkThreshold;
    const double guardedCutoff = cutoff * kLinkThresholdGuard;
    std::vector<std::size_t> pairOf(nShells * nShells, 0);

    for (std::size_t p = 0; p < pairList.pairs.size(); ++p)
    {
        pairOf[pairList.pairs[p].i * nShells + pairList.pairs[p].j] = p;
        pairOf[pairList.pairs[p].j * nShells + pairList.pairs[p].i] = p;
    }

    for (std::size_t a = aBegin; a < aEnd; ++a)
    {
        for (const std::uint32_t bIndex : lists.la[a])
        {
            const std::size_t b = bIndex;

            if (counters != nullptr)
            {
                ++counters->visits;
            }

            const double keyLa = base.schwarzSym[a * nShells + b] * lists.pMax[b];

            if (keyLa * base.qGlobal < guardedCutoff)
            {
                break;
            }

            for (const std::uint32_t eIndex : lists.sb[b])
            {
                const std::size_t e = eIndex;

                if (counters != nullptr)
                {
                    ++counters->visits;
                }

                const double keySb = lists.densitySym[b * nShells + e] * base.qMax[e];

                if (keySb * base.schwarzSym[a * nShells + b] < guardedCutoff)
                {
                    break;
                }

                const double w =
                    base.schwarzSym[a * nShells + b] * lists.densitySym[b * nShells + e];

                for (const std::uint32_t cIndex : base.mc[e])
                {
                    const std::size_t c = cIndex;

                    if (counters != nullptr)
                    {
                        ++counters->visits;
                    }

                    if (w * base.schwarzSym[e * nShells + c] < cutoff)
                    {
                        break;
                    }

                    if (counters != nullptr)
                    {
                        ++counters->emitted;
                    }

                    const std::size_t p1 = pairOf[a * nShells + b];
                    const std::size_t p2 = pairOf[c * nShells + e];

                    if (p1 < p2)
                    {
                        continue;
                    }

                    const std::pair<std::size_t, std::size_t> first =
                        FirstQualifyingBlock(lists, p1, p2, pairList);

                    if (first.first != b || first.second != e)
                    {
                        continue;
                    }

                    emit(p1, p2);
                }
            }
        }
    }
}

/// Walks the LinK candidate generator over all bra shells.
/// \param pairList The pair list.
/// \param lists The per-call lists.
/// \param emit Callable with signature void(std::size_t bra, std::size_t ket).
/// \param counters Optional counted work, accumulated into.
template <typename Emit>
void WalkLinkCandidates(const ShellPairList& pairList,
                        const LinkLists& lists,
                        Emit&& emit,
                        LinkWalkCounters* counters = nullptr) {
    WalkLinkCandidatesRange(pairList, lists, 0, lists.base->shellCount, emit, counters);
}

/// Walks the LinK candidate generator and emits the canonical quartets the
/// unchanged exchange-only QuartetDensityGate keeps, honouring an engaged
/// pair-pair restriction. This is the kept-set producer of the many-density
/// build (one walk per exchange part).
/// \param pairList The pair list.
/// \param lists The per-call lists (its density table is the screenOn
/// weight table the gate reads).
/// \param densityThreshold The density threshold tau.
/// \param restriction The pair-pair restriction (Empty = unrestricted).
/// \param emit Callable with signature void(std::size_t bra, std::size_t ket).
/// \param counters Optional counted work, accumulated into.
template <typename Emit>
void WalkLinkKeptQuartets(const ShellPairList& pairList,
                          const LinkLists& lists,
                          double densityThreshold,
                          const PairPairRestriction& restriction,
                          Emit&& emit,
                          LinkWalkCounters* counters = nullptr) {
    const LinkStaticLists& base = *lists.base;
    const std::size_t nShells = base.shellCount;
    auto gate = [&](std::size_t bra, std::size_t ket) {
        if (!restriction.Empty() && !restriction.Contains(bra, ket))
        {
            return;
        }

        const ShellPairIndex& braPair = pairList.pairs[bra];
        const ShellPairIndex& ketPair = pairList.pairs[ket];
        const std::size_t a = braPair.i;
        const std::size_t b = braPair.j;
        const std::size_t c = ketPair.i;
        const std::size_t d = ketPair.j;
        const std::array<double, 6> bounds = {lists.densitySym[a * nShells + b],
                                              lists.densitySym[c * nShells + d],
                                              lists.densitySym[a * nShells + c],
                                              lists.densitySym[b * nShells + d],
                                              lists.densitySym[a * nShells + d],
                                              lists.densitySym[b * nShells + c]};
        const std::array<double, 6> q = {base.schwarzSym[a * nShells + b],
                                         base.schwarzSym[c * nShells + d],
                                         base.schwarzSym[a * nShells + c],
                                         base.schwarzSym[b * nShells + d],
                                         base.schwarzSym[a * nShells + d],
                                         base.schwarzSym[b * nShells + c]};

        if (QuartetDensityGate(bounds, q, true, false, densityThreshold))
        {
            emit(bra, ket);
        }
    };
    WalkLinkCandidates(pairList, lists, gate, counters);
}

/// One chunk's screening output plus the walk's counted work.
struct LinkScreenPartial {
    ScreeningPartial tasks; ///< The chunk's fp64/fp32 task lists.
    LinkWalkCounters counters; ///< The chunk's walk counters.
};

/// The ParallelReduce combine of the LinK screen: concatenates the task
/// lists and sums the counters.
/// \param a First partial.
/// \param b Second partial.
/// \returns The combined partial.
inline LinkScreenPartial ConcatenateLinkScreenPartials(const LinkScreenPartial& a,
                                                       const LinkScreenPartial& b) {
    LinkScreenPartial combined;
    combined.tasks = ConcatenateScreeningPartials(a.tasks, b.tasks);
    combined.counters.visits = a.counters.visits + b.counters.visits;
    combined.counters.emitted = a.counters.emitted + b.counters.emitted;
    return combined;
}

/// The LinK screening pass: a drop-in sibling of ScreenAll for
/// exchange-only builds. Walks the candidate generator over the bra shells
/// (parallel over shell rows), applies the unchanged exchange-only
/// QuartetDensityGate with the same density threshold, and routes through
/// the shared RouteKeptQuartet. The density gate always runs here: the walk
/// is the density screen. The caller guarantees the context options are
/// exchange-only and that \p lists were built from the same pair list and
/// the screenOn density weight table (\p density is read only when
/// context.pairMaxDensity is absent).
/// \param context The screening context.
/// \param density The AO density matrix (block-scan fallback only).
/// \param lists The per-call LinK lists.
/// \param densityThreshold The density threshold tau.
/// \param mixedThreshold The certified fp32 routing threshold.
/// \param certifiedLane Whether the certified fp32 lane is engaged.
/// \param fp64Quartets Receives the fp64 tasks.
/// \param fp32Quartets Receives the fp32 tasks.
/// \param fp32DensityWeights Parallel to fp32Quartets.
/// \returns The walk's counted work.
inline LinkWalkCounters ScreenAllLink(const ScreeningContext& context,
                                      const Eigen::MatrixXd& density,
                                      const LinkLists& lists,
                                      double densityThreshold,
                                      double mixedThreshold,
                                      bool certifiedLane,
                                      std::vector<MdQuartetTask>& fp64Quartets,
                                      std::vector<MdQuartetTask>& fp32Quartets,
                                      std::vector<double>& fp32DensityWeights) {
    auto screen = [&](std::size_t bra, std::size_t ket, ScreeningPartial& out) {
        if (!context.options.restrictToPairPairs.Empty() &&
            !context.options.restrictToPairPairs.Contains(bra, ket))
        {
            return;
        }

        const QuartetDensityWeights weights =
            ComputeQuartetDensityWeights(bra, ket, context, density);

        if (!QuartetDensityGate(
                {weights.dAb, weights.dCd, weights.dAc, weights.dBd, weights.dAd, weights.dBc},
                QuartetSchwarzBounds(bra, ket, context),
                true,
                false,
                densityThreshold))
        {
            return;
        }

        RouteKeptQuartet(bra,
                         ket,
                         context,
                         weights.dMax,
                         mixedThreshold,
                         certifiedLane,
                         out.fp64Quartets,
                         out.fp32Quartets,
                         out.fp32DensityWeights);
    };

    const std::size_t nShells = context.pairList.shells.size();
    const std::size_t numChunks = ChunkCountFor(nShells, context.options);
    LinkScreenPartial result;

    if (numChunks <= 1)
    {
        WalkLinkCandidates(
            context.pairList,
            lists,
            [&](std::size_t bra, std::size_t ket) { screen(bra, ket, result.tasks); },
            &result.counters);
    } else
    {
        std::vector<std::size_t> chunkStarts(numChunks + 1);

        for (std::size_t c = 0; c <= numChunks; ++c)
        {
            chunkStarts[c] = (nShells * c) / numChunks;
        }

        const LinkScreenPartial zero{};
        result = qcx::backend::ParallelReduce<LinkScreenPartial>(
            numChunks,
            zero,
            [&](const LinkScreenPartial& partial, std::size_t chunkIndex) -> LinkScreenPartial {
                LinkScreenPartial local = partial;
                WalkLinkCandidatesRange(
                    context.pairList,
                    lists,
                    chunkStarts[chunkIndex],
                    chunkStarts[chunkIndex + 1],
                    [&](std::size_t bra, std::size_t ket) { screen(bra, ket, local.tasks); },
                    &local.counters);
                return local;
            },
            ConcatenateLinkScreenPartials);
    }

    fp64Quartets = std::move(result.tasks.fp64Quartets);
    fp32Quartets = std::move(result.tasks.fp32Quartets);
    fp32DensityWeights = std::move(result.tasks.fp32DensityWeights);
    return result.counters;
}

} // namespace qcx::integrals::internal
