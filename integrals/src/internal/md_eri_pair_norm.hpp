#pragma once

// The Coulomb norms of differentiated shell-pair densities: the per-pair
// envelopes (V, D, H) the rigorous range-separated derivative screen builds
// on. The derivative density is formed by applying the summed derivative
// operator of a coordinate directly to the pair's per-axis E tables, and the
// norm is contracted with the same Coulomb MD primitive machinery as the
// value pipeline.

#include "md_eri_derivative.hpp"
#include "qcx/integrals/eri_block_layout.hpp"
#include "qcx/integrals/limits.hpp"
#include "qcx/integrals/screening.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <utility>
#include <vector>

namespace qcx::integrals::internal {

/// One nuclear-coordinate axis that moves a shell of the pair.
struct PairDensityCoordinate {
    std::size_t atom = 0; ///< The moved atom.
    int axis = 0; ///< 0 = x, 1 = y, 2 = z.
};

using qcx::integrals::PairDensityNormBounds;

/// Applies the summed derivative operator of one coordinate to one axis
/// table of one side of the pair density. Every shell of the pair sitting on
/// the coordinate's atom contributes its raised (2 alpha) and lowered
/// (-i_x) coefficient operations, read from the input table into output.
/// \param side 0 for the bra-density copy, 1 for the ket-density copy.
/// \param pairAtoms The atom indices of the pair's two shells.
/// \param coordinate The coordinate moving the shells.
/// \param primitive The primitive quadruple being contracted.
/// \param input The current axis table.
/// \param output The derivative axis table, re-fitted to input's extent.
inline void ApplyPairDensityCoordinate(int side,
                                       const std::array<std::size_t, 2>& pairAtoms,
                                       const PairDensityCoordinate& coordinate,
                                       const MdEriPrimitive& primitive,
                                       const PerAxisETable& input,
                                       PerAxisETable& output) {
    const int braExtent = input.BraExtent();
    const int ketExtent = input.Lb();
    const int tMax = input.TMax();
    output.Reset(braExtent, ketExtent);

    for (int i = 0; i <= braExtent; ++i)
    {
        for (int j = 0; j <= ketExtent; ++j)
        {
            for (int t = 0; t <= tMax; ++t)
            {
                double value = 0.0;

                for (int sub = 0; sub < 2; ++sub)
                {
                    if (pairAtoms[static_cast<std::size_t>(sub)] != coordinate.atom)
                    {
                        continue;
                    }

                    const int shell = side * 2 + sub;
                    const double self = primitive.exponents[static_cast<std::size_t>(shell)];

                    if (sub == 0)
                    {
                        if (i + 1 <= braExtent)
                        {
                            value += 2.0 * self * input.At(i + 1, j, t);
                        }

                        if (i >= 1)
                        {
                            value -= static_cast<double>(i) * input.At(i - 1, j, t);
                        }
                    } else
                    {
                        if (j + 1 <= ketExtent)
                        {
                            value += 2.0 * self * input.At(i, j + 1, t);
                        }

                        if (j >= 1)
                        {
                            value -= static_cast<double>(j) * input.At(i, j - 1, t);
                        }
                    }
                }

                output.At(i, j, t) = value;
            }
        }
    }
}

/// Applies one coordinate's derivative to one side's working axis tables,
/// leaving the axes the coordinate does not touch at their input values.
/// \param side 0 for bra, 1 for ket.
/// \param pairAtoms The atom indices of the pair's two shells.
/// \param coordinate The derivative coordinate.
/// \param primitive The primitive quadruple being contracted.
/// \param work The side's axis tables, rewritten.
/// \param copy Scratch receiving the pre-update values.
inline void ApplyPairDensityCoordinateToSide(int side,
                                             const std::array<std::size_t, 2>& pairAtoms,
                                             const PairDensityCoordinate& coordinate,
                                             const MdEriPrimitive& primitive,
                                             std::array<PerAxisETable, 3>& work,
                                             std::array<PerAxisETable, 3>& copy) {
    const std::size_t axis = static_cast<std::size_t>(coordinate.axis);
    ApplyPairDensityCoordinate(side, pairAtoms, coordinate, primitive, work[axis], copy[axis]);
    std::swap(work[axis], copy[axis]);
}

/// The largest diagonal element of a packed pair-density block: the element
/// `(fa, fb | fa, fb)` for every function pair of the pair.
/// \param block The packed block.
/// \param nI The function count of shell i.
/// \param nJ The function count of shell j.
/// \returns The largest diagonal element.
inline double LargestPairDensityDiagonal(const std::vector<double>& block,
                                         std::size_t nI,
                                         std::size_t nJ) {
    double largest = 0.0;

    for (std::size_t fa = 0; fa < nI; ++fa)
    {
        for (std::size_t fb = 0; fb < nJ; ++fb)
        {
            largest = std::max(largest, block[EriBlockIndex(fa, fb, fa, fb, nI, nJ, nI, nJ)]);
        }
    }

    return largest;
}

/// Accumulates one pair-density derivative norm block:
/// `(f_{p,X...} | C | f_{p,X...})` for the bra and ket coordinate slots.
/// \param quartet The quartet shells (i, j, i, j).
/// \param pairAtoms The atom indices of the pair's two shells.
/// \param order The derivative order per side (0, 1 or 2).
/// \param braCoordinates The bra derivative coordinates, `order` entries.
/// \param ketCoordinates The ket derivative coordinates, `order` entries.
/// \param block The packed block, zeroed first.
/// \param scratch The call's scratch.
inline void AccumulatePairDensityNormBlock(
    const MdEriDerivativeQuartet& quartet,
    const std::array<std::size_t, 2>& pairAtoms,
    int order,
    const std::array<PairDensityCoordinate, 2>& braCoordinates,
    const std::array<PairDensityCoordinate, 2>& ketCoordinates,
    std::vector<double>& block,
    MdEriDerivativeScratch& scratch) {
    const MdShellContractions& contractionA = quartet.shells[0]->contractions;
    const MdShellContractions& contractionB = quartet.shells[1]->contractions;
    const MdShellContractions& contractionC = quartet.shells[2]->contractions;
    const MdShellContractions& contractionD = quartet.shells[3]->contractions;
    const int la = contractionA.angularMomentum;
    const int lb = contractionB.angularMomentum;
    const int lc = contractionC.angularMomentum;
    const int ld = contractionD.angularMomentum;
    const int lMax = la + lb + lc + ld + 2 * order;

    block.assign(EriQuartetBlockElements(quartet), 0.0);

    for (std::size_t primA = 0; primA < contractionA.exponents.size(); ++primA)
    {
        for (std::size_t primB = 0; primB < contractionB.exponents.size(); ++primB)
        {
            for (std::size_t primC = 0; primC < contractionC.exponents.size(); ++primC)
            {
                for (std::size_t primD = 0; primD < contractionD.exponents.size(); ++primD)
                {
                    MdEriPrimitive primitive;
                    primitive.indices = {primA, primB, primC, primD};
                    primitive.exponents = {contractionA.exponents[primA],
                                           contractionB.exponents[primB],
                                           contractionC.exponents[primC],
                                           contractionD.exponents[primD]};
                    primitive.centers = {
                        std::array<double, 3>{
                            quartet.shells[0]->cx, quartet.shells[0]->cy, quartet.shells[0]->cz},
                        std::array<double, 3>{
                            quartet.shells[1]->cx, quartet.shells[1]->cy, quartet.shells[1]->cz},
                        std::array<double, 3>{
                            quartet.shells[2]->cx, quartet.shells[2]->cy, quartet.shells[2]->cz},
                        std::array<double, 3>{
                            quartet.shells[3]->cx, quartet.shells[3]->cy, quartet.shells[3]->cz}};

                    const double kernel =
                        BuildEriPrimitive(quartet, primitive, order, lMax, scratch, nullptr);
                    CopyEriPairTables(scratch.bra, scratch.braWork);
                    CopyEriPairTables(scratch.ket, scratch.ketWork);

                    for (int slot = 0; slot < order; ++slot)
                    {
                        ApplyPairDensityCoordinateToSide(
                            0,
                            pairAtoms,
                            braCoordinates[static_cast<std::size_t>(slot)],
                            primitive,
                            scratch.braWork,
                            scratch.braCopy);
                        ApplyPairDensityCoordinateToSide(
                            1,
                            pairAtoms,
                            ketCoordinates[static_cast<std::size_t>(slot)],
                            primitive,
                            scratch.ketWork,
                            scratch.ketCopy);
                    }

                    AccumulateEriTerm(quartet, primitive, scratch, order, kernel, block);
                }
            }
        }
    }
}

/// Evaluates the pair-density Coulomb-norm envelopes of one shell pair up to
/// the requested derivative order.
/// \param quartet The quartet shells (i, j, i, j) with their atom indices.
/// \param maxOrder 0 for value only, 1 for value and first, 2 for all three.
/// \param scratch The call's scratch.
/// \returns The envelopes, with an unavailable column at infinity.
inline qcx::Result<PairDensityNormBounds> EvaluatePairDensityNormBounds(
    const MdEriDerivativeQuartet& quartet, int maxOrder, MdEriDerivativeScratch& scratch) {
    constexpr double kInfinity = std::numeric_limits<double>::infinity();
    const MdShellContractions& contractionA = quartet.shells[0]->contractions;
    const MdShellContractions& contractionB = quartet.shells[1]->contractions;
    const int pairAngular = contractionA.angularMomentum + contractionB.angularMomentum;
    const std::size_t nI = EriShellFunctions(*quartet.shells[0]);
    const std::size_t nJ = EriShellFunctions(*quartet.shells[1]);
    const std::array<std::size_t, 2> pairAtoms = {quartet.atoms[0], quartet.atoms[1]};

    PairDensityNormBounds bounds;
    bounds.firstNorm = kInfinity;
    bounds.secondNorm = kInfinity;

    if (2 * pairAngular > 2 * kMaxShellL)
    {
        bounds.valueNorm = kInfinity;
        return bounds;
    }

    std::vector<double> block;
    const std::array<PairDensityCoordinate, 2> none{};
    AccumulatePairDensityNormBlock(quartet, pairAtoms, 0, none, none, block, scratch);
    bounds.valueNorm = std::sqrt(std::max(0.0, LargestPairDensityDiagonal(block, nI, nJ)));

    if (maxOrder < 1)
    {
        return bounds;
    }

    std::array<PairDensityCoordinate, 6> coordinates{};
    std::size_t coordinateCount = 0;

    for (int axis = 0; axis < 3; ++axis)
    {
        coordinates[coordinateCount++] = PairDensityCoordinate{pairAtoms[0], axis};
    }

    if (pairAtoms[1] != pairAtoms[0])
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            coordinates[coordinateCount++] = PairDensityCoordinate{pairAtoms[1], axis};
        }
    }

    if (2 * pairAngular + 2 > 2 * kMaxShellL)
    {
        bounds.firstNorm = kInfinity;
    } else
    {
        double largest = 0.0;

        for (std::size_t choice = 0; choice < coordinateCount; ++choice)
        {
            const std::array<PairDensityCoordinate, 2> coordinate{coordinates[choice], {}};
            AccumulatePairDensityNormBlock(
                quartet, pairAtoms, 1, coordinate, coordinate, block, scratch);
            largest = std::max(largest, LargestPairDensityDiagonal(block, nI, nJ));
        }

        bounds.firstNorm = std::sqrt(std::max(0.0, largest));
    }

    if (maxOrder < 2)
    {
        return bounds;
    }

    if (2 * pairAngular + 4 > 2 * kMaxShellL)
    {
        bounds.secondNorm = kInfinity;
        return bounds;
    }

    double largest = 0.0;

    for (std::size_t first = 0; first < coordinateCount; ++first)
    {
        for (std::size_t second = first; second < coordinateCount; ++second)
        {
            const std::array<PairDensityCoordinate, 2> coordinate{coordinates[first],
                                                                  coordinates[second]};
            AccumulatePairDensityNormBlock(
                quartet, pairAtoms, 2, coordinate, coordinate, block, scratch);
            largest = std::max(largest, LargestPairDensityDiagonal(block, nI, nJ));
        }
    }

    bounds.secondNorm = std::sqrt(std::max(0.0, largest));
    return bounds;
}

} // namespace qcx::integrals::internal
