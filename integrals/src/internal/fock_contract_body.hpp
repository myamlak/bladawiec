#pragma once

// The ONE Fock-contraction body, included only by the two copy units
// (isa_avx2/fock_contract_avx2.cpp, isa_baseline/fock_contract_scalar.cpp).
// Every function here has internal linkage, so each copy unit owns its own
// definitions at its own flags and no name is shared between tiers. The
// arithmetic is the kernel's, line for line: the view changes only how an
// address is formed.

#if !defined(QcxFockContractCopyUnit)
#error "fock_contract_body.hpp is included only by the two Fock contraction copy units"
#endif

#include "internal/fock_contract_index.hpp"
#include "internal/fock_contract_view.hpp"

#include <cassert>
#include <cmath> // ::fabs only: no std:: overload is odr-used

namespace qcx::integrals::internal {

// The per-target threshold of the per-element re-filter (Häser & Ahlrichs
// 1989; Almlöf, Fægri & Korsell 1982). Its only definition: it moves here from
// the kernel header unchanged, with std::max written as the ternary the
// standard specifies for it.
static double PerElementDensityThreshold(double maxDensity,
                                         double densityThreshold,
                                         double factor) noexcept {
    const double denominator = (maxDensity < 1e-20) ? 1e-20 : maxDensity;
    return densityThreshold / (factor * denominator);
}

static double DensityAt(const FockContractView& view, std::size_t row, std::size_t col) noexcept {
    assert(row < view.basisDimension && col < view.basisDimension);
    return view.density[static_cast<std::ptrdiff_t>(col) * view.densityStride +
                        static_cast<std::ptrdiff_t>(row)];
}

static double& FockAt(const FockContractView& view, std::size_t row, std::size_t col) noexcept {
    assert(row < view.basisDimension && col < view.basisDimension);
    return view.fock[static_cast<std::ptrdiff_t>(col) * view.fockStride +
                     static_cast<std::ptrdiff_t>(row)];
}

template <typename Tag>
static void AccumulateBlockBody(const double* block, const FockContractView& view) noexcept {
    const std::size_t a = view.a;
    const std::size_t b = view.b;
    const std::size_t c = view.c;
    const std::size_t dIndex = view.d;
    const std::size_t oA = view.offsetA;
    const std::size_t oB = view.offsetB;
    const std::size_t oC = view.offsetC;
    const std::size_t oD = view.offsetD;
    const std::size_t nA = view.countA;
    const std::size_t nB = view.countB;
    const std::size_t nC = view.countC;
    const std::size_t nD = view.countD;
    const bool diagonal = view.pairBra == view.pairKet;

    // The per-element re-filter. When the pair-max vector is present, the
    // six per-target density maxima are O(1) canonical-pair lookups (the
    // same six values the screening gate read - cross pairs canonicalized
    // before PairIndexOf), each section computes its per-target threshold
    // tau_T once per quartet, and elements with |g| < tau_T are skipped.
    // The comparison is strict, so an element exactly at its threshold is
    // kept: keeping is the conservative side, since a kept element can
    // only add work and never error. A zero block max skips the whole
    // target section - its contributions are exactly zero, and the
    // division is excluded explicitly. The per-quartet drop count lands in
    // view.elementDrops so that "the filter is engaged" stays
    // measurable.
    const bool filterActive = view.pairMaxDensity != nullptr && view.pairCount != 0;
    double dAb = 0.0;
    double dCd = 0.0;
    double dAc = 0.0;
    double dBd = 0.0;
    double dAd = 0.0;
    double dBc = 0.0;

    if (filterActive)
    {
        const double* pairMax = view.pairMaxDensity;
        dAb = pairMax[view.pairBra];
        dCd = pairMax[view.pairKet];
        dAc = pairMax[BodyPairIndex(a, c, view.shellCount)];
        dBd = pairMax[BodyPairIndex(b, dIndex, view.shellCount)];
        dAd = pairMax[BodyPairIndex(a, dIndex, view.shellCount)];
        dBc = pairMax[BodyPairIndex(b, c, view.shellCount)];
    }

    std::size_t dropped = 0;

    // J: the bra side, and the ket side unless the quartet is its own
    // ket (the diagonal blocks). Skipped in the RiJkFockBuilder mode
    // (buildExchangeOnly) - RI provides J there. The density reads sum
    // BOTH orientations of an unordered pair block (the canonical list
    // represents (x,y) and (y,x) by one quartet).
    if (!view.buildExchangeOnly)
    {
        // J bra: target block (a,b), density block (c,d). A J element
        // reaches one Fock target element through two doublings - the read
        // sums both orientations of the symmetric density block, and the
        // accumulated sum carries the closed-shell factor 2 - so the
        // factor-2 threshold bounds a dropped element's contribution by
        // 2*tau (the K sections below pass 1.0 for a bound of tau).
        if (!filterActive || dCd != 0.0)
        {
            const double jBraThreshold =
                filterActive ? PerElementDensityThreshold(dCd, view.densityThreshold, 2.0) : 0.0;

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                for (std::size_t fb = 0; fb < nB; ++fb)
                {
                    double j = 0.0;

                    for (std::size_t fc = 0; fc < nC; ++fc)
                    {
                        for (std::size_t fd = 0; fd < nD; ++fd)
                        {
                            const double g =
                                block[BodyEriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)];

                            if (filterActive && ::fabs(g) < jBraThreshold)
                            {
                                ++dropped;
                                continue;
                            }

                            const double densityElement =
                                (c == dIndex) ? DensityAt(view, oC + fc, oD + fd)
                                              : DensityAt(view, oC + fc, oD + fd) +
                                                    DensityAt(view, oD + fd, oC + fc);
                            j += g * densityElement;
                        }
                    }

                    // The orbit weight (strong form) multiplies the
                    // accumulated contribution, never the block: the filter
                    // above must decide on the raw integral.
                    const double contribution = view.blockWeight * (2.0 * j);
                    FockAt(view, oA + fa, oB + fb) += contribution;

                    if (a != b)
                    {
                        FockAt(view, oB + fb, oA + fa) += contribution;
                    }
                }
            }
        }

        if (!diagonal)
        {
            // J ket: target block (c,d), density block (a,b).
            if (!filterActive || dAb != 0.0)
            {
                const double jKetThreshold =
                    filterActive ? PerElementDensityThreshold(dAb, view.densityThreshold, 2.0)
                                 : 0.0;

                for (std::size_t fc = 0; fc < nC; ++fc)
                {
                    for (std::size_t fd = 0; fd < nD; ++fd)
                    {
                        double j = 0.0;

                        for (std::size_t fa = 0; fa < nA; ++fa)
                        {
                            for (std::size_t fb = 0; fb < nB; ++fb)
                            {
                                const double g =
                                    block[BodyEriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)];

                                if (filterActive && ::fabs(g) < jKetThreshold)
                                {
                                    ++dropped;
                                    continue;
                                }

                                const double densityElement =
                                    (a == b) ? DensityAt(view, oA + fa, oB + fb)
                                             : DensityAt(view, oA + fa, oB + fb) +
                                                   DensityAt(view, oB + fb, oA + fa);
                                j += g * densityElement;
                            }
                        }

                        const double contribution = view.blockWeight * (2.0 * j);
                        FockAt(view, oC + fc, oD + fd) += contribution;

                        if (c != dIndex)
                        {
                            FockAt(view, oD + fd, oC + fc) += contribution;
                        }
                    }
                }
            }
        }
    }

    // K: the four exchange targets of the quartet. The exchange part of
    // the Fock matrix is K_mu_nu = sum_{lambda,sigma} D_lambda_sigma
    // (mu lambda | nu sigma), so every ordered assignment
    // (mu, lambda, nu, sigma) of the quartet's four shells contributes
    // once. The eightfold permutation symmetry of a real two-electron
    // integral - invariance under the bra swap mu <-> lambda, the ket
    // swap nu <-> sigma, and the pair exchange
    // (mu lambda) <-> (nu sigma) - partitions those assignments by which
    // pairing of the four shells forms the bra pair. This block holds the
    // integrals of exactly one such class, the one whose bra pair is
    // {a, b}; inside it mu is either a or b and nu is either c or d, four
    // combinations - hence four targets. Each reads the stored block
    // through one of the three invariances:
    //   K1  target (a,c) with density block (b,d): the stored assignment;
    //   K2  target (a,d) with density block (b,c): the ket swap;
    //   K3  target (b,c) with density block (a,d): the bra swap;
    //   K4  target (b,d) with density block (a,c): both swaps.
    // The other two classes need integrals that no block of this quartet
    // holds - they live in the quartets whose bra pair is {a, c} or
    // {a, d}, which the canonical list carries in their own right - so
    // each class is covered exactly once across the build. Every target
    // writes its transpose as well: the pair of writes stands for the two
    // ordered (lambda, sigma) orientations of the density block, whose
    // reads are equal because D is symmetric.
    //
    // Those four targets emit the orbit's eight ordered assignments. An
    // involution that fixes the shell tuple - the bra swap when a == b,
    // the ket swap when c == d, the pair exchange when (a, b) == (c, d) -
    // makes two of the assignments one and the same accumulation, which
    // doubles the count, so the accumulated value is divided by the
    // product of the fixing involutions, returning every assignment to a
    // single count.
    //
    // Skipped entirely in the UHF J-only mode (buildCoulombOnly) - the
    // caller assembles the exchange part from a separate builder.
    if (!view.buildCoulombOnly)
    {
        // The product of the involutions that fix the shell tuple (above).
        const double kMultiplicity = ((a == b) ? 2.0 : 1.0) * ((c == dIndex) ? 2.0 : 1.0) *
                                     ((a == c && b == dIndex) ? 2.0 : 1.0);

        // K1: target (a,c), density block (b,d) - single orientation and
        // undoubled, so the strict per-element bound tau/max|D_bd|.
        if (!filterActive || dBd != 0.0)
        {
            const double k1Threshold =
                filterActive ? PerElementDensityThreshold(dBd, view.densityThreshold, 1.0) : 0.0;

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                for (std::size_t fc = 0; fc < nC; ++fc)
                {
                    double k = 0.0;

                    for (std::size_t fb = 0; fb < nB; ++fb)
                    {
                        for (std::size_t fd = 0; fd < nD; ++fd)
                        {
                            const double g =
                                block[BodyEriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)];

                            if (filterActive && ::fabs(g) < k1Threshold)
                            {
                                ++dropped;
                                continue;
                            }

                            k += g * DensityAt(view, oB + fb, oD + fd);
                        }
                    }

                    // The orbit weight (strong form) multiplies the
                    // accumulated exchange contribution, never the block.
                    const double kScaled = view.blockWeight * (k / kMultiplicity);
                    FockAt(view, oA + fa, oC + fc) -= kScaled;
                    FockAt(view, oC + fc, oA + fa) -= kScaled;
                }
            }
        }

        // K2: target (a,d), density block (b,c).
        if (!filterActive || dBc != 0.0)
        {
            const double k2Threshold =
                filterActive ? PerElementDensityThreshold(dBc, view.densityThreshold, 1.0) : 0.0;

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                for (std::size_t fd = 0; fd < nD; ++fd)
                {
                    double k = 0.0;

                    for (std::size_t fb = 0; fb < nB; ++fb)
                    {
                        for (std::size_t fc = 0; fc < nC; ++fc)
                        {
                            const double g =
                                block[BodyEriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)];

                            if (filterActive && ::fabs(g) < k2Threshold)
                            {
                                ++dropped;
                                continue;
                            }

                            k += g * DensityAt(view, oB + fb, oC + fc);
                        }
                    }

                    // The orbit weight (strong form) multiplies the
                    // accumulated exchange contribution, never the block.
                    const double kScaled = view.blockWeight * (k / kMultiplicity);
                    FockAt(view, oA + fa, oD + fd) -= kScaled;
                    FockAt(view, oD + fd, oA + fa) -= kScaled;
                }
            }
        }

        // K3: target (b,c), density block (a,d).
        if (!filterActive || dAd != 0.0)
        {
            const double k3Threshold =
                filterActive ? PerElementDensityThreshold(dAd, view.densityThreshold, 1.0) : 0.0;

            for (std::size_t fb = 0; fb < nB; ++fb)
            {
                for (std::size_t fc = 0; fc < nC; ++fc)
                {
                    double k = 0.0;

                    for (std::size_t fa = 0; fa < nA; ++fa)
                    {
                        for (std::size_t fd = 0; fd < nD; ++fd)
                        {
                            const double g =
                                block[BodyEriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)];

                            if (filterActive && ::fabs(g) < k3Threshold)
                            {
                                ++dropped;
                                continue;
                            }

                            k += g * DensityAt(view, oA + fa, oD + fd);
                        }
                    }

                    // The orbit weight (strong form) multiplies the
                    // accumulated exchange contribution, never the block.
                    const double kScaled = view.blockWeight * (k / kMultiplicity);
                    FockAt(view, oB + fb, oC + fc) -= kScaled;
                    FockAt(view, oC + fc, oB + fb) -= kScaled;
                }
            }
        }

        // K4: target (b,d), density block (a,c).
        if (!filterActive || dAc != 0.0)
        {
            const double k4Threshold =
                filterActive ? PerElementDensityThreshold(dAc, view.densityThreshold, 1.0) : 0.0;

            for (std::size_t fb = 0; fb < nB; ++fb)
            {
                for (std::size_t fd = 0; fd < nD; ++fd)
                {
                    double k = 0.0;

                    for (std::size_t fa = 0; fa < nA; ++fa)
                    {
                        for (std::size_t fc = 0; fc < nC; ++fc)
                        {
                            const double g =
                                block[BodyEriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)];

                            if (filterActive && ::fabs(g) < k4Threshold)
                            {
                                ++dropped;
                                continue;
                            }

                            k += g * DensityAt(view, oA + fa, oC + fc);
                        }
                    }

                    // The orbit weight (strong form) multiplies the
                    // accumulated exchange contribution, never the block.
                    const double kScaled = view.blockWeight * (k / kMultiplicity);
                    FockAt(view, oB + fb, oD + fd) -= kScaled;
                    FockAt(view, oD + fd, oB + fb) -= kScaled;
                }
            }
        }
    }

    if (dropped != 0 && view.elementDrops != nullptr)
    {
        *view.elementDrops += dropped;
    }
}

} // namespace qcx::integrals::internal
