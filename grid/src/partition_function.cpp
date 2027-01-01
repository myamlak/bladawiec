#include "qcx/grid/partition_function.hpp"

#include <cmath>
#include <limits>

namespace qcx::grid {

namespace {

constexpr double kSwitchWindow = 0.64; // SSF: |mu| <= a window.

// SSF switching function: s(mu) in [0, 1], s(mu) = 0 for mu >= a,
// s(mu) = 1 for mu <= -a, polynomial in between (z is the odd
// degree-7 polynomial z(t) = t(35 - t^2(35 - t^2(21 - 5 t^2)))/16).
double Switch(double mu) {
    if (mu >= kSwitchWindow)
    {
        return 0.0;
    }

    if (mu <= -kSwitchWindow)
    {
        return 1.0;
    }

    const double t = mu / kSwitchWindow;
    const double t2 = t * t;
    const double z = t * (35.0 - t2 * (35.0 - t2 * (21.0 - 5.0 * t2))) / 16.0;
    return 0.5 * (1.0 - z);
}

} // namespace

std::vector<double> BeckeRawWeights(const std::array<double, 3>& pointBohr,
                                    const qcx::molecule::Molecule& molecule) {
    std::size_t ignored = 0;
    return BeckeRawWeights(pointBohr, molecule, ignored);
}

std::vector<double> BeckeRawWeights(const std::array<double, 3>& pointBohr,
                                    const qcx::molecule::Molecule& molecule,
                                    std::size_t& switchCount) {
    const std::vector<qcx::molecule::Atom>& atoms = molecule.Atoms();
    const auto& coordinates = molecule.CoordinatesBohr();
    const std::size_t atomCount = atoms.size();

    std::vector<double> distance(atomCount);

    for (std::size_t a = 0; a < atomCount; ++a)
    {
        const double dx = pointBohr[0] - coordinates(a, 0);
        const double dy = pointBohr[1] - coordinates(a, 1);
        const double dz = pointBohr[2] - coordinates(a, 2);
        distance[a] = std::sqrt(dx * dx + dy * dy + dz * dz);
    }

    // Near-nucleus shortcut: within 0.5 (1 - a) of the nearest atom every
    // switch sits on the mu <= -a plateau, so the raw weight is 1 (the
    // standard Becke shortcut): R_ab <= r_a + r_b, so (r_b - r_a) / R_ab is
    // at least (1 - 0.18) / (1 + 0.18) = 0.69. The condition compares
    // distance[a] against the nearest OTHER distance, so it can only fire
    // for the globally nearest atom - one O(N) argmin + second-min pass
    // replaces the per-atom O(N^2) scan.
    std::size_t nearestAtom = 0;

    for (std::size_t b = 1; b < atomCount; ++b)
    {
        if (distance[b] < distance[nearestAtom])
        {
            nearestAtom = b;
        }
    }

    double secondNearest = std::numeric_limits<double>::infinity();

    for (std::size_t b = 0; b < atomCount; ++b)
    {
        if (b != nearestAtom && distance[b] < secondNearest)
        {
            secondNearest = distance[b];
        }
    }

    if (distance[nearestAtom] <= 0.5 * (1.0 - kSwitchWindow) * secondNearest)
    {
        std::vector<double> raw(atomCount, 0.0);
        raw[nearestAtom] = 1.0;
        return raw;
    }

    std::vector<double> raw(atomCount, 1.0);

    // The distance between two nuclei. Two atoms at one position have no cell
    // boundary; Molecule refuses such a geometry.
    const auto separation = [&coordinates](std::size_t a, std::size_t b) {
        const double dx = coordinates(a, 0) - coordinates(b, 0);
        const double dy = coordinates(a, 1) - coordinates(b, 1);
        const double dz = coordinates(a, 2) - coordinates(b, 2);
        return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    // Exact distance cutoff.  raw[a] is the product over b != a of
    // s((r_a - r_b)/R_ab), and the SSF switch is EXACTLY 0 on the mu >= a
    // plateau and EXACTLY 1 on the mu <= -a plateau (a = 0.64, the
    // partition's own decay scale).  So:
    //  * once (r_a - r_n)/R_an >= a for the NEAREST atom n, the factor
    //    (a, n) is exactly 0 and raw[a] = 0 exactly - the weight vanishes
    //    analytically, and the whole a-loop is skipped;
    //  * inside the loop, factors on the mu <= -a plateau are exactly 1
    //    (raw[a] * 1 == raw[a], so the multiply is skipped), and a factor
    //    on the mu >= a plateau zeroes the product (0 * x == 0, so the
    //    remaining factors are skipped too).
    // Each skipped factor is bit-identical to its unskipped evaluation
    // (the conditions reuse the exact mu expression the switch would see),
    // so the cutoff changes nothing numerically.

    for (std::size_t a = 0; a < atomCount; ++a)
    {
        if (a != nearestAtom &&
            (distance[a] - distance[nearestAtom]) / separation(a, nearestAtom) >= kSwitchWindow)
        {
            raw[a] = 0.0;
            continue;
        }

        for (std::size_t b = 0; b < atomCount; ++b)
        {
            if (b == a)
            {
                continue;
            }

            const double mu = (distance[a] - distance[b]) / separation(a, b);

            if (mu <= -kSwitchWindow)
            {
                continue; // s(mu) == 1 exactly: raw[a] * 1 == raw[a].
            }

            if (mu >= kSwitchWindow)
            {
                raw[a] = 0.0; // s(mu) == 0 exactly: the product stays 0.
                break;
            }

            ++switchCount;
            raw[a] *= Switch(mu);
        }
    }

    return raw;
}

std::vector<double> BeckePartitionWeights(const std::array<double, 3>& pointBohr,
                                          const qcx::molecule::Molecule& molecule) {
    std::vector<double> raw = BeckeRawWeights(pointBohr, molecule);
    double sum = 0.0;

    for (const double w : raw)
    {
        sum += w;
    }

    if (sum <= 0.0)
    {
        // Degenerate fallback (never expected with the SSF plateau):
        // share the point equally.
        for (double& w : raw)
        {
            w = 1.0 / static_cast<double>(raw.size());
        }

        return raw;
    }

    for (double& w : raw)
    {
        w /= sum;
    }

    return raw;
}

} // namespace qcx::grid
