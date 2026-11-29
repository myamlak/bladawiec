#pragma once

/// \file
/// The seeded corpus of the cross-revision Fock-contraction digest (Q-604
/// §I.3 T6). Nothing here calls the integral engine: the blocks, the density
/// and the per-pair density maxima are synthetic and seeded, so the digest
/// moves only when the contraction kernel moves, never when an integral, a
/// screening rule or a basis file does. The corpus's own digest is recorded
/// beside the kernel digest, so a changed corpus is told apart from a changed
/// kernel.
///
/// Coverage (the T6 row's list):
///   * six shells: s, p, d, f spherical (l = 0..3), a Cartesian d (6
///     functions) and a two-row contracted p (6 functions), so every
///     shell-class combination up to l = 3 and a general contraction occur;
///   * every canonical quartet over them (a <= b, c <= d, pair(a,b) >=
///     pair(c,d)): 231 quartets, including a == b, c == d and the diagonal
///     (a,b) == (c,d);
///   * 18 variants per quartet: filter off / on x blockWeight 1, 3, 0.5 x
///     J+K, Coulomb-only, exchange-only;
///   * one zeroed density block (s, f), so a zero-max section skips its
///     loop, and planted exactly-at-threshold elements (block[0], block[2])
///     beside their next-below neighbours (block[1], block[3]) for the J-bra
///     (factor 2) and the first K section (factor 1);
///   * tau = 2^-10, an exactly representable threshold.
/// Byte order: the hash reads the doubles' in-memory bytes; every target the
/// tree builds for (x86-64, arm64) is little-endian.

#include "qcx/integrals/shell_pairs.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

namespace qcx::tools::fockdigest {

/// The corpus seed; changing it changes the corpus digest, by design.
inline constexpr std::uint64_t kCorpusSeed = 0x51C0'2026'1129'0006ull;

/// The per-element density threshold every filtered variant uses (2^-10).
inline constexpr double kDensityThreshold = 0x1p-10;

/// The block weights the strong form passes (1 is the plain path's).
inline constexpr std::array<double, 3> kBlockWeights{1.0, 3.0, 0.5};

/// Which sections a variant builds.
enum class Sections { kCoulombAndExchange, kCoulombOnly, kExchangeOnly };

/// One variant: every quartet of the corpus is contracted under it into one
/// Fock matrix, in a fixed serial order.
struct Variant {
    bool filter; ///< The per-element density filter is on.
    double blockWeight; ///< The strong form's orbit weight.
    Sections sections; ///< J+K, J only or K only.
};

/// splitmix64 [Steele2014]: a fixed, portable stream (no <random>
/// distribution, whose output is implementation-defined).
inline std::uint64_t SplitMix(std::uint64_t& state) {
    std::uint64_t z = (state += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

/// A double in [-1, 1) built from 53 random bits (exact, no rounding).
inline double Uniform(std::uint64_t& state) {
    return static_cast<double>(SplitMix(state) >> 11) * 0x1p-52 - 1.0;
}

/// The six-shell list: s, p, d, f spherical, Cartesian d, contracted p.
inline qcx::integrals::ShellPairList MakeShells() {
    qcx::integrals::ShellPairList list;

    struct Spec {
        int l;
        bool spherical;
        std::size_t rows;
    };

    const std::array<Spec, 6> specs{Spec{0, true, 1},
                                    Spec{1, true, 1},
                                    Spec{2, true, 1},
                                    Spec{3, true, 1},
                                    Spec{2, false, 1},
                                    Spec{1, true, 2}};
    std::size_t offset = 0;

    for (std::size_t s = 0; s < specs.size(); ++s)
    {
        qcx::integrals::ShellInfo shell{
            specs[s].l, specs[s].spherical, specs[s].rows, offset, s, 0};
        list.shells.push_back(shell);
        offset += qcx::integrals::ShellFunctionCount(shell);
    }

    for (std::size_t i = 0; i < specs.size(); ++i)
    {
        for (std::size_t j = i; j < specs.size(); ++j)
        {
            list.pairs.push_back({i, j});
        }
    }

    list.functionCount = offset;
    return list;
}

/// A seeded symmetric density with the (s, f) block zeroed.
inline Eigen::MatrixXd MakeDensity(const qcx::integrals::ShellPairList& list) {
    const auto n = static_cast<Eigen::Index>(list.functionCount);
    Eigen::MatrixXd density = Eigen::MatrixXd::Zero(n, n);
    std::uint64_t state = kCorpusSeed;

    for (Eigen::Index c = 0; c < n; ++c)
    {
        for (Eigen::Index r = 0; r <= c; ++r)
        {
            const double value = Uniform(state);
            density(r, c) = value;
            density(c, r) = value;
        }
    }

    const auto& s = list.shells[0];
    const auto& f = list.shells[3];

    for (std::size_t i = 0; i < qcx::integrals::ShellFunctionCount(s); ++i)
    {
        for (std::size_t j = 0; j < qcx::integrals::ShellFunctionCount(f); ++j)
        {
            const auto r = static_cast<Eigen::Index>(s.functionOffset + i);
            const auto c = static_cast<Eigen::Index>(f.functionOffset + j);
            density(r, c) = 0.0;
            density(c, r) = 0.0;
        }
    }

    return density;
}

/// max |D| over each canonical pair's block (BuildShellPairMaxDensity's
/// definition), in pair-index order.
inline std::vector<double> MakePairMax(const qcx::integrals::ShellPairList& list,
                                       const Eigen::MatrixXd& density) {
    std::vector<double> pairMax;

    for (const auto& pair : list.pairs)
    {
        const auto& a = list.shells[pair.i];
        const auto& b = list.shells[pair.j];
        double largest = 0.0;

        for (std::size_t i = 0; i < qcx::integrals::ShellFunctionCount(a); ++i)
        {
            for (std::size_t j = 0; j < qcx::integrals::ShellFunctionCount(b); ++j)
            {
                largest =
                    std::max(largest,
                             std::abs(density(static_cast<Eigen::Index>(a.functionOffset + i),
                                              static_cast<Eigen::Index>(b.functionOffset + j))));
            }
        }

        pairMax.push_back(largest);
    }

    return pairMax;
}

/// One canonical quartet with its two pair indices.
struct Quartet {
    qcx::integrals::ShellQuartet shells;
    std::size_t pairBra;
    std::size_t pairKet;
};

/// Every canonical quartet: a <= b, c <= d, pair(a,b) >= pair(c,d).
inline std::vector<Quartet> MakeQuartets(const qcx::integrals::ShellPairList& list) {
    std::vector<Quartet> quartets;

    for (std::size_t bra = 0; bra < list.pairs.size(); ++bra)
    {
        for (std::size_t ket = 0; ket <= bra; ++ket)
        {
            const auto& p = list.pairs[bra];
            const auto& q = list.pairs[ket];
            quartets.push_back({{p.i, p.j, q.i, q.j}, bra, ket});
        }
    }

    return quartets;
}

/// The kernel's per-element threshold, restated so the planted elements
/// land exactly on it (the same IEEE expression gives the same double).
inline double ThresholdOf(double maxDensity, double factor) {
    return kDensityThreshold / (factor * std::max(maxDensity, 1e-20));
}

/// The seeded block of one quartet, with the planted threshold elements.
inline std::vector<double> MakeBlock(const qcx::integrals::ShellPairList& list,
                                     const std::vector<double>& pairMax,
                                     const Quartet& quartet,
                                     std::size_t quartetIndex) {
    const auto count = [&list](std::size_t s) {
        return qcx::integrals::ShellFunctionCount(list.shells[s]);
    };
    const std::size_t size = count(quartet.shells.i) * count(quartet.shells.j) *
                             count(quartet.shells.k) * count(quartet.shells.l);
    std::vector<double> block(size);
    std::uint64_t state = kCorpusSeed ^ (0xB10Cull * (quartetIndex + 1));

    for (double& g : block)
    {
        // magnitudes spread over 2^-20 .. 1, so the filter drops a real share
        g = Uniform(state) * std::ldexp(1.0, -static_cast<int>(SplitMix(state) % 21));
    }

    const auto canonical = [&list](std::size_t i, std::size_t j) {
        return qcx::integrals::PairIndexOf(std::min(i, j), std::max(i, j), list);
    };
    const double jBra = ThresholdOf(pairMax[quartet.pairKet], 2.0);
    const double kOne = ThresholdOf(pairMax[canonical(quartet.shells.j, quartet.shells.l)], 1.0);
    const std::array<double, 4> planted{
        jBra, std::nextafter(jBra, 0.0), -kOne, -std::nextafter(kOne, 0.0)};

    for (std::size_t e = 0; e < planted.size() && e < block.size(); ++e)
    {
        block[e] = planted[e];
    }

    return block;
}

/// The 18 variants in their fixed order.
inline std::vector<Variant> MakeVariants() {
    std::vector<Variant> variants;

    for (const bool filter : {false, true})
    {
        for (const double weight : kBlockWeights)
        {
            for (const Sections sections :
                 {Sections::kCoulombAndExchange, Sections::kCoulombOnly, Sections::kExchangeOnly})
            {
                variants.push_back({filter, weight, sections});
            }
        }
    }

    return variants;
}

/// A short name for the record.
inline std::string NameOf(const Variant& v) {
    const char* sections = v.sections == Sections::kCoulombAndExchange ? "jk"
                           : v.sections == Sections::kCoulombOnly      ? "j"
                                                                       : "k";
    const char* weight = v.blockWeight == 1.0 ? "w1" : v.blockWeight == 3.0 ? "w3" : "w0.5";
    return std::string(v.filter ? "filter-" : "nofilter-") + weight + "-" + sections;
}

} // namespace qcx::tools::fockdigest
