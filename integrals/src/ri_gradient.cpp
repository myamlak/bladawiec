// The RI Coulomb derivative tier, the derivative Fock blocks and the
// two-electron derivative Fock-block entry (ri_gradient.hpp,
// one_electron.hpp, two_electron.hpp).
//
// RI Coulomb: the fitting coefficients are a function of the geometry, so
// the derivative of (mu nu|P) * c_P is not the derivative of (mu nu|P)
// alone. Written as E_J = 1/2 d^T M^-1 d with d_P = sum_uv D_uv (uv|P) and M
// the auxiliary metric, the derivatives follow from d^(U) and M^(U): for a
// tuple T,
//
//   d^(U)_P = sum_uv D_uv d(uv|P)^(U),
//   w^(U) = M^-1 (d^(U) - sum_{nonempty V subset U} M^(V) w^(U \ V)),
//   E^(T) = 1/2 sum_{U subset T} d^(U) . w^(T \ U),
//
// with w^(empty) = w = M^-1 d. Order 1 uses the closed form
// d^(a) . w - 1/2 w^T M^(a) w, which is the same expression; order 2 walks
// the recursion.
//
// Both d and M are evaluated through the landed two-electron derivative
// tier on the quartet representation the energy path already uses: the
// auxiliary shell is paired with a phantom s function of exponent 0, so
// (uv|P) is the quartet (uv|P|s) and (P|Q) is (s|P|s|Q). The phantom's own
// operators are the zero-exponent ones, so the constant contributes no
// derivative of its own. The auxiliary index is contracted one task at a
// time: no nBasis^2 x nAux tensor is formed.
//
// One retained set serves the energy and every derivative - the union of
// the energy path's density-free predicate and the derivative-aware one -
// and the metric is differentiated whole, so the reported derivatives belong
// to the reported energy. The two energies and the skeletons of the
// two-electron entry are accumulated from the same value and derivative
// blocks with the energy path's own weights.
//
// [Helgaker2000] [McMurchie1978]

#include "qcx/integrals/ri_gradient.hpp"

#include "internal/fock_screen.hpp"
#include "internal/md_batch.hpp"
#include "internal/md_derivative.hpp"
#include "internal/md_eri_derivative.hpp"
#include "internal/ri_derivative.hpp"
#include "internal/shells_flat.hpp"
#include "qcx/integrals/accuracy.hpp"
#include "qcx/integrals/eri_batch.hpp"
#include "qcx/integrals/limits.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/ri_engine.hpp"
#include "qcx/integrals/screening.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/integrals/two_electron.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <span>
#include <string>
#include <utility>
#include <vector>

namespace qcx::integrals {

namespace {

using qcx::integrals::internal::MdEriDerivativeQuartet;
using qcx::integrals::internal::MdEriDerivativeScratch;
using qcx::integrals::internal::MdPairData;
using qcx::integrals::internal::MdShellInput;
using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

/// A row-major MO coefficient view over the caller's span.
using MoMatrix =
    Eigen::Map<const Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>>;

/// The basis set's shells, checked against the engine's angular-momentum cap.
/// \param molecule The molecule.
/// \param basisSet The basis set.
/// \returns The shell pair list, or an Error.
qcx::Result<ShellPairList> CheckedShellPairs(const qcx::molecule::Molecule& molecule,
                                             const qcx::basisset::BasisSet& basisSet) {
    auto pairList = BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    for (const ShellInfo& shell : pairList->shells)
    {
        if (!SupportsL(shell.angularMomentum))
        {
            return std::unexpected(
                qcx::Refuse(refusal::kShellAngularMomentumCap,
                            "shell angular momentum exceeds kMaxEngineL of this build"));
        }
    }

    return pairList;
}

/// The dot product of two equal-length blocks.
/// \param left The first block.
/// \param right The second block.
/// \returns sum_i left[i] * right[i].
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): left, right.
double DotProduct(std::span<const double> left, std::span<const double> right) noexcept {
    double sum = 0.0;

    for (std::size_t index = 0; index < left.size(); ++index)
    {
        sum += left[index] * right[index];
    }

    return sum;
}

/// The population count of a sub-tuple mask.
/// \param mask The mask.
/// \returns The number of set bits.
int PopCount(unsigned mask) noexcept {
    int count = 0;

    for (; mask != 0; mask &= mask - 1)
    {
        ++count;
    }

    return count;
}

/// Gathers a target tuple's coordinates at the positions one sub-tuple mask
/// names, in ascending position order.
/// \param coordinates The tuple's coordinates in order.
/// \param mask The sub-tuple mask.
/// \param subTuple Out: the sub-tuple's coordinates.
/// \returns The sub-tuple's size (the mask's population count).
std::size_t GatherSubTuple(std::span<const std::size_t> coordinates,
                           unsigned mask,
                           std::span<std::size_t> subTuple) noexcept {
    std::size_t count = 0;
    std::size_t position = 0;

    for (unsigned bits = mask; bits != 0; bits >>= 1, ++position)
    {
        if ((bits & 1U) != 0U)
        {
            subTuple[count] = coordinates[position];
            ++count;
        }
    }

    return count;
}

/// The energy path's density-free task predicate: Q_uv * Q_P against the
/// threshold. A pair with no bound keeps the task.
/// \param bra The orbital pair's bound.
/// \param ket The auxiliary shell's diagonal pair bound.
/// \param threshold The preset threshold with the slack.
/// \returns True when the task passes.
bool EnergyPredicate(const TwoElectronPairBound& bra,
                     const TwoElectronPairBound& ket,
                     double threshold) noexcept {
    if (!bra.hasBound() || !ket.hasBound())
    {
        return true;
    }

    return bra.value * ket.value >= threshold;
}

/// The next pair-data chunk of the one-electron derivative walk: the pairs
/// from `start` up to the first pair whose payload would push the chunk's
/// materialized pair data past `capBytes`. A pair heavier than the cap is its
/// own chunk, so zero walks one pair at a time.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): start, capBytes.
std::size_t NextPairChunk(const qcx::molecule::Molecule& molecule,
                          const qcx::basisset::BasisSet& basisSet,
                          const ShellPairList& pairList,
                          std::size_t start,
                          std::size_t capBytes,
                          std::vector<std::size_t>& chunkPairs) {
    chunkPairs.clear();
    std::size_t chunkPayloadBytes = 0;
    std::size_t end = start;

    while (end < pairList.pairs.size())
    {
        const std::size_t payload =
            internal::ChunkPairPayloadBytes(molecule, basisSet, pairList, end);

        if (end > start && chunkPayloadBytes + payload > capBytes)
        {
            break;
        }

        chunkPayloadBytes += payload;
        chunkPairs.push_back(end);
        ++end;
    }

    return end;
}

/// The nuclear charges the attraction builder sums, one per atom.
std::vector<double> NuclearCharges(const qcx::molecule::Molecule& molecule) {
    std::vector<double> charges;
    charges.reserve(molecule.AtomCount());

    for (const qcx::molecule::Atom& atom : molecule.Atoms())
    {
        charges.push_back(static_cast<double>(atom.atomicNumber));
    }

    return charges;
}

/// Adds one pair's derivative blocks into the 3N AO derivative buffer: one
/// (nFuncsA x nFuncsB) block per requested coordinate. A diagonal shell pair
/// covers the full square; an off-diagonal pair covers one rectangle of a
/// symmetric matrix, so its transpose is added too.
/// \param pair The pair's contracted data.
/// \param offsetA Shell i's first function.
/// \param offsetB Shell j's first function.
/// \param coordinates The requested coordinates, one tuple each.
/// \param blocks The packed blocks, tuple-major.
/// \param target The 3N AO derivative matrices.
// NOLINTNEXTLINE(bugprone-easily-swappable-parameters): offsetA, offsetB.
void ScatterPairBlocks(const MdPairData& pair,
                       std::size_t offsetA,
                       std::size_t offsetB,
                       std::span<const std::size_t> coordinates,
                       const std::vector<double>& blocks,
                       std::vector<Eigen::MatrixXd>& target) {
    const bool diagonal = offsetA == offsetB;

    for (std::size_t tuple = 0; tuple < coordinates.size(); ++tuple)
    {
        Eigen::MatrixXd& matrix = target[coordinates[tuple]];
        const double* block = blocks.data() + tuple * pair.nFuncs;

        for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
        {
            for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
            {
                const double value = block[fa * pair.nFuncsB + fb];
                matrix(static_cast<Eigen::Index>(offsetA + fa),
                       static_cast<Eigen::Index>(offsetB + fb)) += value;

                if (!diagonal)
                {
                    matrix(static_cast<Eigen::Index>(offsetB + fb),
                           static_cast<Eigen::Index>(offsetA + fa)) += value;
                }
            }
        }
    }
}

/// The four-target exchange contraction's energy value: sum over the
/// kernel's targets of D_target * (k / kMultiplicity), which is the walk's
/// accumulation of 1/2 Tr(D K).
/// \param block The packed quartet block.
/// \param shape The four shells' function counts.
/// \param outer The density read at the target pairing (the left of the
/// pair).
/// \param inner The density the block contracts with (the right).
/// \param offsets The four shells' first functions.
/// \param kMultiplicity The quartet's fixing-involution product.
/// \returns The exchange energy the block contributes.
// The shape, the offsets and the densities, in contraction order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
double ExchangeEnergyBlock(std::span<const double> block,
                           const std::array<std::size_t, 4>& shape,
                           const Eigen::MatrixXd& outer,
                           const Eigen::MatrixXd& inner,
                           const std::array<std::size_t, 4>& offsets,
                           double kMultiplicity) {
    const std::size_t nA = shape[0];
    const std::size_t nB = shape[1];
    const std::size_t nC = shape[2];
    const std::size_t nD = shape[3];
    const std::size_t oA = offsets[0];
    const std::size_t oB = offsets[1];
    const std::size_t oC = offsets[2];
    const std::size_t oD = offsets[3];
    double total = 0.0;

    // K1: target (a,c), density block (b,d).
    for (std::size_t fa = 0; fa < nA; ++fa)
    {
        for (std::size_t fc = 0; fc < nC; ++fc)
        {
            double k = 0.0;

            for (std::size_t fb = 0; fb < nB; ++fb)
            {
                for (std::size_t fd = 0; fd < nD; ++fd)
                {
                    k += block[EriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)] *
                         inner(static_cast<Eigen::Index>(oB + fb),
                               static_cast<Eigen::Index>(oD + fd));
                }
            }

            total += outer(static_cast<Eigen::Index>(oA + fa), static_cast<Eigen::Index>(oC + fc)) *
                     (k / kMultiplicity);
        }
    }

    // K2: target (a,d), density block (b,c).
    for (std::size_t fa = 0; fa < nA; ++fa)
    {
        for (std::size_t fd = 0; fd < nD; ++fd)
        {
            double k = 0.0;

            for (std::size_t fb = 0; fb < nB; ++fb)
            {
                for (std::size_t fc = 0; fc < nC; ++fc)
                {
                    k += block[EriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)] *
                         inner(static_cast<Eigen::Index>(oB + fb),
                               static_cast<Eigen::Index>(oC + fc));
                }
            }

            total += outer(static_cast<Eigen::Index>(oA + fa), static_cast<Eigen::Index>(oD + fd)) *
                     (k / kMultiplicity);
        }
    }

    // K3: target (b,c), density block (a,d).
    for (std::size_t fb = 0; fb < nB; ++fb)
    {
        for (std::size_t fc = 0; fc < nC; ++fc)
        {
            double k = 0.0;

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                for (std::size_t fd = 0; fd < nD; ++fd)
                {
                    k += block[EriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)] *
                         inner(static_cast<Eigen::Index>(oA + fa),
                               static_cast<Eigen::Index>(oD + fd));
                }
            }

            total += outer(static_cast<Eigen::Index>(oB + fb), static_cast<Eigen::Index>(oC + fc)) *
                     (k / kMultiplicity);
        }
    }

    // K4: target (b,d), density block (a,c).
    for (std::size_t fb = 0; fb < nB; ++fb)
    {
        for (std::size_t fd = 0; fd < nD; ++fd)
        {
            double k = 0.0;

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                for (std::size_t fc = 0; fc < nC; ++fc)
                {
                    k += block[EriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)] *
                         inner(static_cast<Eigen::Index>(oA + fa),
                               static_cast<Eigen::Index>(oC + fc));
                }
            }

            total += outer(static_cast<Eigen::Index>(oB + fb), static_cast<Eigen::Index>(oD + fd)) *
                     (k / kMultiplicity);
        }
    }

    return total;
}

// NOLINTEND(bugprone-easily-swappable-parameters)

/// The four-target exchange contraction's derivative: the kernel's K'
/// accumulation into one coordinate's AO matrix, and the skeleton value
/// 1/2 Tr(D K') the same targets produce.
/// \param block The packed derivative block.
/// \param shape The four shells' function counts.
/// \param outer The density read at the target pairing (the left of the
/// pair).
/// \param inner The density the block contracts with (the right).
/// \param offsets The four shells' first functions.
/// \param kMultiplicity The quartet's fixing-involution product.
/// \param target In-out: the coordinate's AO K' matrix, or null on the
/// skeleton-only walk. The skeleton value is the same arithmetic either way;
/// only the matrix writes are skipped.
/// \returns The skeleton entry the block contributes.
// The shape, the offsets and the densities, in contraction order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
double AccumulateExchangeDerivative(std::span<const double> block,
                                    const std::array<std::size_t, 4>& shape,
                                    const Eigen::MatrixXd& outer,
                                    const Eigen::MatrixXd& inner,
                                    const std::array<std::size_t, 4>& offsets,
                                    double kMultiplicity,
                                    Eigen::MatrixXd* target) {
    const std::size_t nA = shape[0];
    const std::size_t nB = shape[1];
    const std::size_t nC = shape[2];
    const std::size_t nD = shape[3];
    const std::size_t oA = offsets[0];
    const std::size_t oB = offsets[1];
    const std::size_t oC = offsets[2];
    const std::size_t oD = offsets[3];
    double skeleton = 0.0;

    // K1: target (a,c), density block (b,d). The transpose write is the
    // kernel's own: the pair of writes stands for the two ordered density
    // orientations, and it is emitted even when the two elements coincide.
    for (std::size_t fa = 0; fa < nA; ++fa)
    {
        for (std::size_t fc = 0; fc < nC; ++fc)
        {
            double k = 0.0;

            for (std::size_t fb = 0; fb < nB; ++fb)
            {
                for (std::size_t fd = 0; fd < nD; ++fd)
                {
                    k += block[EriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)] *
                         inner(static_cast<Eigen::Index>(oB + fb),
                               static_cast<Eigen::Index>(oD + fd));
                }
            }

            const double kScaled = k / kMultiplicity;

            if (target != nullptr)
            {
                (*target)(static_cast<Eigen::Index>(oA + fa), static_cast<Eigen::Index>(oC + fc)) +=
                    kScaled;
                (*target)(static_cast<Eigen::Index>(oC + fc), static_cast<Eigen::Index>(oA + fa)) +=
                    kScaled;
            }

            skeleton +=
                outer(static_cast<Eigen::Index>(oA + fa), static_cast<Eigen::Index>(oC + fc)) *
                kScaled;
        }
    }

    // K2: target (a,d), density block (b,c).
    for (std::size_t fa = 0; fa < nA; ++fa)
    {
        for (std::size_t fd = 0; fd < nD; ++fd)
        {
            double k = 0.0;

            for (std::size_t fb = 0; fb < nB; ++fb)
            {
                for (std::size_t fc = 0; fc < nC; ++fc)
                {
                    k += block[EriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)] *
                         inner(static_cast<Eigen::Index>(oB + fb),
                               static_cast<Eigen::Index>(oC + fc));
                }
            }

            const double kScaled = k / kMultiplicity;

            if (target != nullptr)
            {
                (*target)(static_cast<Eigen::Index>(oA + fa), static_cast<Eigen::Index>(oD + fd)) +=
                    kScaled;
                (*target)(static_cast<Eigen::Index>(oD + fd), static_cast<Eigen::Index>(oA + fa)) +=
                    kScaled;
            }

            skeleton +=
                outer(static_cast<Eigen::Index>(oA + fa), static_cast<Eigen::Index>(oD + fd)) *
                kScaled;
        }
    }

    // K3: target (b,c), density block (a,d).
    for (std::size_t fb = 0; fb < nB; ++fb)
    {
        for (std::size_t fc = 0; fc < nC; ++fc)
        {
            double k = 0.0;

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                for (std::size_t fd = 0; fd < nD; ++fd)
                {
                    k += block[EriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)] *
                         inner(static_cast<Eigen::Index>(oA + fa),
                               static_cast<Eigen::Index>(oD + fd));
                }
            }

            const double kScaled = k / kMultiplicity;

            if (target != nullptr)
            {
                (*target)(static_cast<Eigen::Index>(oB + fb), static_cast<Eigen::Index>(oC + fc)) +=
                    kScaled;
                (*target)(static_cast<Eigen::Index>(oC + fc), static_cast<Eigen::Index>(oB + fb)) +=
                    kScaled;
            }

            skeleton +=
                outer(static_cast<Eigen::Index>(oB + fb), static_cast<Eigen::Index>(oC + fc)) *
                kScaled;
        }
    }

    // K4: target (b,d), density block (a,c).
    for (std::size_t fb = 0; fb < nB; ++fb)
    {
        for (std::size_t fd = 0; fd < nD; ++fd)
        {
            double k = 0.0;

            for (std::size_t fa = 0; fa < nA; ++fa)
            {
                for (std::size_t fc = 0; fc < nC; ++fc)
                {
                    k += block[EriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)] *
                         inner(static_cast<Eigen::Index>(oA + fa),
                               static_cast<Eigen::Index>(oC + fc));
                }
            }

            const double kScaled = k / kMultiplicity;

            if (target != nullptr)
            {
                (*target)(static_cast<Eigen::Index>(oB + fb), static_cast<Eigen::Index>(oD + fd)) +=
                    kScaled;
                (*target)(static_cast<Eigen::Index>(oD + fd), static_cast<Eigen::Index>(oB + fb)) +=
                    kScaled;
            }

            skeleton +=
                outer(static_cast<Eigen::Index>(oB + fb), static_cast<Eigen::Index>(oD + fd)) *
                kScaled;
        }
    }

    return skeleton;
}

// NOLINTEND(bugprone-easily-swappable-parameters)

/// The ordered multiplicities a canonical shell pair stands for: how many
/// target orientations each side of the quartet contributes.
struct PairMultiplicities {
    double bra = 1.0; ///< The bra pair's ordered multiplicity.
    double ket = 1.0; ///< The ket pair's ordered multiplicity.
};

/// The Coulomb derivative Fock block's accumulation into one coordinate's AO
/// matrix: J'_uv = sum_ls D_ls (uv|ls)'. The canonical pair pair stands for
/// the ordered target orientations - target (a, b) with density (c, d), and
/// target (c, d) with density (a, b) - through the pair multiplicities; a
/// same-pair quartet carries only the first, because the second is its own
/// transpose.
/// \param block The packed derivative block.
/// \param shape The four shells' function counts.
/// \param density The density matrix.
/// \param offsets The four shells' first functions.
/// \param multiplicities The bra and ket pairs' ordered multiplicities.
/// \param samePair True when the bra and ket canonical pairs coincide.
/// \param target In-out: the coordinate's AO J' matrix.
void AccumulateCoulombDerivativeBlock(std::span<const double> block,
                                      const std::array<std::size_t, 4>& shape,
                                      const Eigen::MatrixXd& density,
                                      const std::array<std::size_t, 4>& offsets,
                                      PairMultiplicities multiplicities,
                                      bool samePair,
                                      Eigen::MatrixXd& target) {
    const std::size_t nA = shape[0];
    const std::size_t nB = shape[1];
    const std::size_t nC = shape[2];
    const std::size_t nD = shape[3];
    const std::size_t oA = offsets[0];
    const std::size_t oB = offsets[1];
    const std::size_t oC = offsets[2];
    const std::size_t oD = offsets[3];
    const bool braDiagonal = oA == oB;
    const bool ketDiagonal = oC == oD;

    for (std::size_t fa = 0; fa < nA; ++fa)
    {
        for (std::size_t fb = 0; fb < nB; ++fb)
        {
            const double densityA =
                density(static_cast<Eigen::Index>(oA + fa), static_cast<Eigen::Index>(oB + fb));

            for (std::size_t fc = 0; fc < nC; ++fc)
            {
                for (std::size_t fd = 0; fd < nD; ++fd)
                {
                    const double value = block[EriBlockIndex(fa, fb, fc, fd, nA, nB, nC, nD)];
                    const double densityB = density(static_cast<Eigen::Index>(oC + fc),
                                                    static_cast<Eigen::Index>(oD + fd));
                    const double weightA = multiplicities.ket * densityB;
                    target(static_cast<Eigen::Index>(oA + fa),
                           static_cast<Eigen::Index>(oB + fb)) += weightA * value;

                    if (!braDiagonal)
                    {
                        target(static_cast<Eigen::Index>(oB + fb),
                               static_cast<Eigen::Index>(oA + fa)) += weightA * value;
                    }

                    if (!samePair)
                    {
                        const double weightB = multiplicities.bra * densityA;
                        target(static_cast<Eigen::Index>(oC + fc),
                               static_cast<Eigen::Index>(oD + fd)) += weightB * value;

                        if (!ketDiagonal)
                        {
                            target(static_cast<Eigen::Index>(oD + fd),
                                   static_cast<Eigen::Index>(oC + fc)) += weightB * value;
                        }
                    }
                }
            }
        }
    }
}

/// The mutable state of one RI derivative assembly's walks: the shells, the
/// density, the retained set, the factored inverse and the coefficients.
struct RiDerivativeWalk {
    const ShellPairList* pairList = nullptr; ///< The orbital shell pairs.
    const std::vector<MdShellInput>* shells = nullptr; ///< The flat orbital shells.
    const ShellPairList* auxPairList = nullptr; ///< The auxiliary shell pairs.
    const std::vector<MdShellInput>* auxShells = nullptr; ///< The flat auxiliary shells.
    const std::vector<MdShellInput>* phantoms = nullptr; ///< One per auxiliary shell.
    const Eigen::MatrixXd* densityMatrix = nullptr; ///< The density.
    const internal::RiTaskScreen* screen = nullptr; ///< The retained task set.
    const internal::FlooredMetricInverse* inverse = nullptr; ///< The metric's inverse.
    const Eigen::VectorXd* auxiliaryDensity = nullptr; ///< d over the retained set.
    const Eigen::VectorXd* coefficients = nullptr; ///< w = M^-1 d.
    std::size_t nAtoms = 0; ///< The geometry's atom count.
    MdEriDerivativeScratch* scratch = nullptr; ///< The tier's scratch.
    std::vector<Eigen::VectorXd> singletonDensity; ///< d^(a) per coordinate, cached.
    /// Test control: omit the M^(xy) w term from w^(xy) only (the planted
    /// metric-second-derivative mutant); false on every production path.
    bool omitMetricSecondDerivative = false;

    /// One target tuple's derivative, by the sub-tuple recursion.
    /// \param target The target's `order` coordinates, in request order.
    /// \returns The target's derivative value.
    qcx::Result<double> AssembleTuple(std::span<const std::size_t> target) {
        const std::size_t order = target.size();
        const unsigned full = (1U << static_cast<unsigned>(order)) - 1U;
        const std::size_t vectorSize = static_cast<std::size_t>(auxiliaryDensity->size());
        std::vector<Eigen::VectorXd> densitySub(full + 1U);
        std::vector<Eigen::VectorXd> coefficientSub(full + 1U);
        std::array<std::size_t, 2> subTuple{};
        densitySub[0] = *auxiliaryDensity;
        coefficientSub[0] = *coefficients;

        for (unsigned mask = 1; mask <= full; ++mask)
        {
            if (PopCount(mask) == 1)
            {
                std::size_t position = 0;

                while ((mask & (1U << position)) == 0U)
                {
                    ++position;
                }

                const std::size_t coordinate = target[position];

                if (singletonDensity[coordinate].size() == 0)
                {
                    Eigen::VectorXd accumulated =
                        Eigen::VectorXd::Zero(static_cast<Eigen::Index>(vectorSize));
                    auto walked = internal::AccumulateAuxiliaryDensityDerivative(
                        *shells,
                        *pairList,
                        *auxShells,
                        *auxPairList,
                        *phantoms,
                        *densityMatrix,
                        *screen,
                        std::span<const std::size_t>(&coordinate, 1),
                        accumulated,
                        *scratch,
                        nAtoms);

                    if (!walked.has_value())
                    {
                        return std::unexpected(walked.error());
                    }

                    singletonDensity[coordinate] = std::move(accumulated);
                }

                densitySub[mask] = singletonDensity[coordinate];
                continue;
            }

            const std::size_t size = GatherSubTuple(target, mask, subTuple);
            Eigen::VectorXd accumulated =
                Eigen::VectorXd::Zero(static_cast<Eigen::Index>(vectorSize));
            auto walked = internal::AccumulateAuxiliaryDensityDerivative(
                *shells,
                *pairList,
                *auxShells,
                *auxPairList,
                *phantoms,
                *densityMatrix,
                *screen,
                std::span<const std::size_t>(subTuple.data(), size),
                accumulated,
                *scratch,
                nAtoms);

            if (!walked.has_value())
            {
                return std::unexpected(walked.error());
            }

            densitySub[mask] = std::move(accumulated);
        }

        for (int size = 1; size <= static_cast<int>(order); ++size)
        {
            for (unsigned mask = 1; mask <= full; ++mask)
            {
                if (PopCount(mask) != size)
                {
                    continue;
                }

                Eigen::VectorXd rightHandSide = densitySub[mask];

                for (unsigned sub = mask; sub != 0U; sub = (sub - 1U) & mask)
                {
                    if (omitMetricSecondDerivative && order == 2 && sub == mask &&
                        PopCount(mask) == 2)
                    {
                        continue;
                    }

                    const std::size_t subSize = GatherSubTuple(target, sub, subTuple);
                    Eigen::VectorXd applied =
                        Eigen::VectorXd::Zero(static_cast<Eigen::Index>(vectorSize));
                    auto appliedMetric = internal::ApplyMetricDerivative(
                        *auxShells,
                        *auxPairList,
                        *phantoms,
                        std::span<const std::size_t>(subTuple.data(), subSize),
                        coefficientSub[mask ^ sub],
                        applied,
                        *scratch,
                        nAtoms);

                    if (!appliedMetric.has_value())
                    {
                        return std::unexpected(appliedMetric.error());
                    }

                    rightHandSide -= applied;
                }

                coefficientSub[mask] = inverse->Apply(rightHandSide);
            }
        }

        double value = 0.0;

        for (unsigned sub = 0; sub <= full; ++sub)
        {
            value += densitySub[sub].dot(coefficientSub[full ^ sub]);
        }

        return 0.5 * value;
    }
};

} // namespace

qcx::Result<RiCoulombDerivative> ComputeRiCoulombDerivativeWithControl(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::basisset::BasisSet& auxBasisSet,
    const CpuTensor2& density,
    std::span<const std::size_t> coordinates,
    const RiCoulombDerivativeOptions& options,
    bool omitMetricSecondDerivative) {
    if (options.order < 1 || options.order > internal::kMaxMdDerivativeOrder)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "the RI Coulomb derivative order " +
                                              std::to_string(options.order) + " is outside 1.." +
                                              std::to_string(internal::kMaxMdDerivativeOrder)});
    }

    if (options.maxBatchBytes == 0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the RI Coulomb derivative batch byte cap must be positive"});
    }

    const std::size_t order = static_cast<std::size_t>(options.order);

    if (coordinates.size() % order != 0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the " + std::to_string(coordinates.size()) +
                           " RI Coulomb derivative coordinates do not divide into tuples of "
                           "order " +
                           std::to_string(options.order)});
    }

    auto pairList = CheckedShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    auto auxPairList = CheckedShellPairs(molecule, auxBasisSet);

    if (!auxPairList.has_value())
    {
        return std::unexpected(auxPairList.error());
    }

    const std::size_t n = pairList->functionCount;
    const std::size_t nAux = auxPairList->functionCount;

    if (density.Shape()[0] != n || density.Shape()[1] != n)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the density matrix is not nBasis x nBasis for this basis set"});
    }

    const std::size_t nAtoms = molecule.AtomCount();

    for (const std::size_t coordinate : coordinates)
    {
        if (coordinate >= 3 * nAtoms)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "the RI Coulomb derivative coordinate " + std::to_string(coordinate) +
                               " names atom " + std::to_string(coordinate / 3) + ", outside the " +
                               std::to_string(nAtoms) + " of the geometry"});
        }
    }

    auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    auto auxShells = internal::FlattenShells(molecule, auxBasisSet, *auxPairList);

    if (!auxShells.has_value())
    {
        return std::unexpected(auxShells.error());
    }

    const std::size_t tuples = coordinates.size() / order;
    RiCoulombDerivative result;
    result.values = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(tuples));
    result.counts.orbitalPairs = pairList->pairs.size();
    result.counts.auxShells = auxShells->size();
    result.counts.tensorTasksOffered = pairList->pairs.size() * auxShells->size();
    result.counts.metricQuartets = auxPairList->pairs.size();
    result.counts.order = options.order;
    result.counts.tuples = tuples;

    if (n == 0 || nAux == 0)
    {
        return result;
    }

    // The energy path's metric, through the blocked build that writes the
    // symmetric copy directly into the returned matrix.
    RiEngineOptions engineOptions;
    engineOptions.accuracy = options.accuracy;
    engineOptions.maxBatchBytes = options.maxBatchBytes;
    engineOptions.metricFloorEpsilon = options.metricFloorEpsilon;
    auto metric = BuildBlockedAuxMetric(molecule, auxBasisSet, engineOptions);

    if (!metric.has_value())
    {
        return std::unexpected(metric.error());
    }

    internal::FlooredMetricInverse inverse;
    auto factored = inverse.Init(*metric, options.metricFloorEpsilon);

    if (!factored.has_value())
    {
        return std::unexpected(factored.error());
    }

    result.metricGate = inverse.MetricGate();
    Eigen::MatrixXd densityMatrix(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (std::size_t u = 0; u < n; ++u)
    {
        for (std::size_t v = 0; v < n; ++v)
        {
            densityMatrix(static_cast<Eigen::Index>(u), static_cast<Eigen::Index>(v)) =
                density(u, v);
        }
    }

    // The phantom each auxiliary shell is paired with, one per auxiliary
    // shell, at that shell's own centre.
    std::vector<MdShellInput> phantoms;
    phantoms.reserve(auxShells->size());

    for (const MdShellInput& shell : *auxShells)
    {
        phantoms.push_back(internal::PhantomShell({shell.cx, shell.cy, shell.cz}));
    }

    internal::RiTaskScreen screen;
    screen.pairList = &*pairList;
    Eigen::VectorXd coefficients;

    if (options.useDensityScreening)
    {
        auto pairBounds = ComputeTwoElectronPairBounds(molecule, basisSet);

        if (!pairBounds.has_value())
        {
            return std::unexpected(pairBounds.error());
        }

        auto auxPairBounds = ComputeTwoElectronPairBounds(molecule, auxBasisSet);

        if (!auxPairBounds.has_value())
        {
            return std::unexpected(auxPairBounds.error());
        }

        screen.active = true;
        screen.threshold =
            SchwarzThreshold(options.accuracy) / (1.0 + internal::kNeighborListSlack);
        screen.pairBounds = std::move(*pairBounds);
        screen.pairDensity = internal::BuildShellPairMaxDensity(densityMatrix, *pairList);
        screen.auxDiagonalBounds.resize(auxShells->size());

        for (std::size_t auxShell = 0; auxShell < auxShells->size(); ++auxShell)
        {
            screen.auxDiagonalBounds[auxShell] =
                (*auxPairBounds)[PairIndexOf(auxShell, auxShell, *auxPairList)];
        }

        // The energy path's own retained set first: it is density-free, so
        // its d is what the coefficients the derivative predicate reads are
        // solved from.
        Eigen::VectorXd energyDensity = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(nAux));
        MdEriDerivativeScratch scratch;
        std::vector<double> value;

        for (std::size_t pairIndex = 0; pairIndex < pairList->pairs.size(); ++pairIndex)
        {
            const ShellPairIndex& pair = pairList->pairs[pairIndex];
            const ShellInfo& braInfo = pairList->shells[pair.i];
            const ShellInfo& ketInfo = pairList->shells[pair.j];
            const std::size_t nI = ShellFunctionCount(braInfo);
            const std::size_t nJ = ShellFunctionCount(ketInfo);
            const double pairFactor = static_cast<double>(internal::PairMultiplicity(pair));

            for (std::size_t auxShell = 0; auxShell < auxShells->size(); ++auxShell)
            {
                const ShellInfo& auxInfo = auxPairList->shells[auxShell];

                if (!EnergyPredicate(screen.pairBounds[pairIndex],
                                     screen.auxDiagonalBounds[auxShell],
                                     screen.threshold))
                {
                    continue;
                }

                MdEriDerivativeQuartet quartet =
                    internal::TaskQuartet(*shells, pair, *auxShells, phantoms, auxShell);
                quartet.atoms = {
                    braInfo.atomIndex, ketInfo.atomIndex, auxInfo.atomIndex, auxInfo.atomIndex};
                const std::size_t nK = ShellFunctionCount(auxInfo);
                value.assign(nI * nJ * nK, 0.0);
                internal::BuildEriQuartetValue(quartet, 1, value, scratch);
                internal::AccumulateTaskDensity(
                    value,
                    nI,
                    nJ,
                    nK,
                    pairFactor,
                    densityMatrix,
                    braInfo.functionOffset,
                    ketInfo.functionOffset,
                    auxInfo.functionOffset,
                    std::span<double>(energyDensity.data(),
                                      static_cast<std::size_t>(energyDensity.size())));
            }
        }

        const Eigen::VectorXd initialCoefficients = inverse.Apply(energyDensity);
        screen.auxWeightMax.resize(auxShells->size());

        for (std::size_t auxShell = 0; auxShell < auxShells->size(); ++auxShell)
        {
            const ShellInfo& auxInfo = auxPairList->shells[auxShell];
            screen.auxWeightMax[auxShell] = internal::AuxiliaryWeightMax(
                initialCoefficients, auxInfo.functionOffset, ShellFunctionCount(auxInfo));
        }
    }

    // The retained set's own d, the one the reported energy and coefficients
    // are defined by.
    Eigen::VectorXd auxiliaryDensity = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(nAux));
    MdEriDerivativeScratch scratch;
    std::vector<double> value;

    for (std::size_t pairIndex = 0; pairIndex < pairList->pairs.size(); ++pairIndex)
    {
        const ShellPairIndex& pair = pairList->pairs[pairIndex];
        const ShellInfo& braInfo = pairList->shells[pair.i];
        const ShellInfo& ketInfo = pairList->shells[pair.j];
        const std::size_t nI = ShellFunctionCount(braInfo);
        const std::size_t nJ = ShellFunctionCount(ketInfo);
        const double pairFactor = static_cast<double>(internal::PairMultiplicity(pair));

        for (std::size_t auxShell = 0; auxShell < auxShells->size(); ++auxShell)
        {
            if (!screen.Retains(pairIndex, auxShell, pairFactor))
            {
                continue;
            }

            const ShellInfo& auxInfo = auxPairList->shells[auxShell];
            MdEriDerivativeQuartet quartet =
                internal::TaskQuartet(*shells, pair, *auxShells, phantoms, auxShell);
            quartet.atoms = {
                braInfo.atomIndex, ketInfo.atomIndex, auxInfo.atomIndex, auxInfo.atomIndex};
            const std::size_t nK = ShellFunctionCount(auxInfo);
            value.assign(nI * nJ * nK, 0.0);
            internal::BuildEriQuartetValue(quartet, 1, value, scratch);
            internal::AccumulateTaskDensity(
                value,
                nI,
                nJ,
                nK,
                pairFactor,
                densityMatrix,
                braInfo.functionOffset,
                ketInfo.functionOffset,
                auxInfo.functionOffset,
                std::span<double>(auxiliaryDensity.data(),
                                  static_cast<std::size_t>(auxiliaryDensity.size())));
            ++result.counts.tensorQuartets;
        }
    }

    coefficients = inverse.Apply(auxiliaryDensity);
    result.energy = 0.5 * auxiliaryDensity.dot(coefficients);
    result.screeningGate = screen.ScreeningGate(pairList->pairs.size() * auxShells->size(),
                                                result.counts.tensorQuartets);

    if (tuples == 0)
    {
        return result;
    }

    if (order == 1)
    {
        // The closed form: E^(a) = d^(a) . w - 1/2 w^T M^(a) w.
        std::vector<std::size_t> targetCoordinates(coordinates.begin(), coordinates.end());
        std::sort(targetCoordinates.begin(), targetCoordinates.end());
        targetCoordinates.erase(std::unique(targetCoordinates.begin(), targetCoordinates.end()),
                                targetCoordinates.end());
        Eigen::VectorXd gradient = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * nAtoms));
        std::vector<std::size_t> active;
        std::vector<double> weights;
        std::vector<double> derivatives;

        for (std::size_t pairIndex = 0; pairIndex < pairList->pairs.size(); ++pairIndex)
        {
            const ShellPairIndex& pair = pairList->pairs[pairIndex];
            const ShellInfo& braInfo = pairList->shells[pair.i];
            const ShellInfo& ketInfo = pairList->shells[pair.j];
            const std::size_t nI = ShellFunctionCount(braInfo);
            const std::size_t nJ = ShellFunctionCount(ketInfo);
            const double pairFactor = static_cast<double>(internal::PairMultiplicity(pair));

            for (std::size_t auxShell = 0; auxShell < auxShells->size(); ++auxShell)
            {
                if (!screen.Retains(pairIndex, auxShell, pairFactor))
                {
                    continue;
                }

                const ShellInfo& auxInfo = auxPairList->shells[auxShell];
                active.clear();

                for (const std::size_t coordinate : targetCoordinates)
                {
                    const std::size_t atom = coordinate / 3;

                    if (atom == braInfo.atomIndex || atom == ketInfo.atomIndex ||
                        atom == auxInfo.atomIndex)
                    {
                        active.push_back(coordinate);
                    }
                }

                if (active.empty())
                {
                    continue;
                }

                MdEriDerivativeQuartet quartet =
                    internal::TaskQuartet(*shells, pair, *auxShells, phantoms, auxShell);
                quartet.atoms = {
                    braInfo.atomIndex, ketInfo.atomIndex, auxInfo.atomIndex, auxInfo.atomIndex};
                const std::size_t nK = ShellFunctionCount(auxInfo);
                const std::size_t elements = nI * nJ * nK;
                weights.assign(elements, 0.0);

                for (std::size_t fa = 0; fa < nI; ++fa)
                {
                    for (std::size_t fb = 0; fb < nJ; ++fb)
                    {
                        const double densityElement =
                            densityMatrix(static_cast<Eigen::Index>(braInfo.functionOffset + fa),
                                          static_cast<Eigen::Index>(ketInfo.functionOffset + fb));

                        for (std::size_t fp = 0; fp < nK; ++fp)
                        {
                            const double wP = coefficients(
                                static_cast<Eigen::Index>(auxInfo.functionOffset + fp));
                            weights[EriBlockIndex(fa, fb, fp, 0, nI, nJ, nK, 1)] =
                                pairFactor * densityElement * wP;
                        }
                    }
                }

                std::size_t first = 0;

                while (first < active.size())
                {
                    const std::size_t perBatch = std::max<std::size_t>(
                        1, options.maxBatchBytes / (elements * sizeof(double)));
                    const std::size_t count = std::min(perBatch, active.size() - first);
                    const std::span<const std::size_t> chunk(active.data() + first, count);
                    derivatives.assign(count * elements, 0.0);
                    auto differentiated = internal::BuildEriQuartetDerivative(
                        quartet, 1, chunk, derivatives, scratch, nAtoms);

                    if (!differentiated.has_value())
                    {
                        return std::unexpected(differentiated.error());
                    }

                    for (std::size_t tuple = 0; tuple < count; ++tuple)
                    {
                        const std::span<const double> block(derivatives.data() + tuple * elements,
                                                            elements);
                        gradient(static_cast<Eigen::Index>(chunk[tuple])) +=
                            DotProduct(weights, block);
                    }

                    first += count;
                }
            }
        }

        // The metric term: -1/2 sum_PQ w_P w_Q d(M_PQ)/dR, differentiated
        // whole and integrated with both orientations of each off-diagonal
        // auxiliary pair.
        std::vector<std::size_t> ownCoordinates;

        for (const ShellPairIndex& pair : auxPairList->pairs)
        {
            const ShellInfo& braInfo = auxPairList->shells[pair.i];
            const ShellInfo& ketInfo = auxPairList->shells[pair.j];
            const std::size_t nI = ShellFunctionCount(braInfo);
            const std::size_t nJ = ShellFunctionCount(ketInfo);
            const double pairFactor = static_cast<double>(internal::PairMultiplicity(pair));
            internal::QuartetCoordinates(
                {braInfo.atomIndex, braInfo.atomIndex, ketInfo.atomIndex, ketInfo.atomIndex},
                ownCoordinates);
            MdEriDerivativeQuartet quartet;
            quartet.shells = {&phantoms[pair.i],
                              auxShells->data() + pair.i,
                              &phantoms[pair.j],
                              auxShells->data() + pair.j};
            quartet.atoms = {
                braInfo.atomIndex, braInfo.atomIndex, ketInfo.atomIndex, ketInfo.atomIndex};
            const std::size_t elements = nI * nJ;
            weights.assign(elements, 0.0);

            for (std::size_t fp = 0; fp < nI; ++fp)
            {
                const double wP =
                    coefficients(static_cast<Eigen::Index>(braInfo.functionOffset + fp));

                for (std::size_t fq = 0; fq < nJ; ++fq)
                {
                    const double wQ =
                        coefficients(static_cast<Eigen::Index>(ketInfo.functionOffset + fq));
                    weights[EriBlockIndex(0, fp, 0, fq, 1, nI, 1, nJ)] =
                        -0.5 * pairFactor * wP * wQ;
                }
            }

            derivatives.assign(ownCoordinates.size() * elements, 0.0);
            auto differentiated = internal::BuildEriQuartetDerivative(
                quartet, 1, ownCoordinates, derivatives, scratch, nAtoms);

            if (!differentiated.has_value())
            {
                return std::unexpected(differentiated.error());
            }

            for (std::size_t tuple = 0; tuple < ownCoordinates.size(); ++tuple)
            {
                const std::span<const double> block(derivatives.data() + tuple * elements,
                                                    elements);
                gradient(static_cast<Eigen::Index>(ownCoordinates[tuple])) +=
                    DotProduct(weights, block);
            }
        }

        for (std::size_t tuple = 0; tuple < tuples; ++tuple)
        {
            result.values(static_cast<Eigen::Index>(tuple)) =
                gradient(static_cast<Eigen::Index>(coordinates[tuple]));
        }

        return result;
    }

    // Order 2: the sub-tuple recursion, one target at a time.
    RiDerivativeWalk walk;
    walk.pairList = &*pairList;
    walk.shells = &*shells;
    walk.auxPairList = &*auxPairList;
    walk.auxShells = &*auxShells;
    walk.phantoms = &phantoms;
    walk.densityMatrix = &densityMatrix;
    walk.screen = &screen;
    walk.inverse = &inverse;
    walk.auxiliaryDensity = &auxiliaryDensity;
    walk.coefficients = &coefficients;
    walk.nAtoms = nAtoms;
    walk.scratch = &scratch;
    walk.singletonDensity.resize(3 * nAtoms);
    walk.omitMetricSecondDerivative = omitMetricSecondDerivative;

    for (std::size_t tuple = 0; tuple < tuples; ++tuple)
    {
        const std::span<const std::size_t> target(coordinates.data() + tuple * order, order);
        auto assembled = walk.AssembleTuple(target);

        if (!assembled.has_value())
        {
            return std::unexpected(assembled.error());
        }

        result.values(static_cast<Eigen::Index>(tuple)) = *assembled;
    }

    return result;
}

qcx::Result<RiCoulombDerivative> ComputeRiCoulombDerivative(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::basisset::BasisSet& auxBasisSet,
    const CpuTensor2& density,
    std::span<const std::size_t> coordinates,
    const RiCoulombDerivativeOptions& options) {
    return ComputeRiCoulombDerivativeWithControl(
        molecule, basisSet, auxBasisSet, density, coordinates, options, false);
}

qcx::Result<RiCoulombDerivative> ComputeRiCoulombDerivativeOmittingMetricSecondDerivativeForTesting(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::basisset::BasisSet& auxBasisSet,
    const CpuTensor2& density,
    std::span<const std::size_t> coordinates,
    const RiCoulombDerivativeOptions& options) {
    return ComputeRiCoulombDerivativeWithControl(
        molecule, basisSet, auxBasisSet, density, coordinates, options, true);
}

qcx::Result<RiCoulombDerivative> ComputeRiCoulombDerivative(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::basisset::BasisSet& auxBasisSet,
    const CpuTensor2& density,
    const RiCoulombDerivativeOptions& options) {
    std::vector<std::size_t> coordinates;

    if (options.order == 1)
    {
        coordinates.resize(3 * molecule.AtomCount());

        for (std::size_t flat = 0; flat < coordinates.size(); ++flat)
        {
            coordinates[flat] = flat;
        }
    } else if (options.order == 2)
    {
        const std::size_t count = 3 * molecule.AtomCount();
        coordinates.assign(2 * count * count, 0);

        for (std::size_t first = 0; first < count; ++first)
        {
            for (std::size_t second = 0; second < count; ++second)
            {
                coordinates[2 * (first * count + second)] = first;
                coordinates[2 * (first * count + second) + 1] = second;
            }
        }
    }

    return ComputeRiCoulombDerivative(molecule,
                                      basisSet,
                                      auxBasisSet,
                                      density,
                                      std::span<const std::size_t>(coordinates),
                                      options);
}

qcx::Result<RiCoulombGradient> ComputeRiCoulombGradient(const qcx::molecule::Molecule& molecule,
                                                        const qcx::basisset::BasisSet& basisSet,
                                                        const qcx::basisset::BasisSet& auxBasisSet,
                                                        const CpuTensor2& density,
                                                        const RiEngineOptions& options) {
    RiCoulombDerivativeOptions derivativeOptions;
    derivativeOptions.order = 1;
    derivativeOptions.useDensityScreening = true;
    derivativeOptions.accuracy = options.accuracy;
    derivativeOptions.metricFloorEpsilon = options.metricFloorEpsilon;
    derivativeOptions.maxBatchBytes = options.maxBatchBytes;
    auto derivative =
        ComputeRiCoulombDerivative(molecule, basisSet, auxBasisSet, density, derivativeOptions);

    if (!derivative.has_value())
    {
        return std::unexpected(derivative.error());
    }

    RiCoulombGradient result;
    result.gradient = std::move(derivative->values);
    result.energy = derivative->energy;
    result.counts.orbitalPairs = derivative->counts.orbitalPairs;
    result.counts.auxShells = derivative->counts.auxShells;
    result.counts.tensorQuartets = derivative->counts.tensorQuartets;
    result.counts.metricQuartets = derivative->counts.metricQuartets;
    return result;
}

qcx::Result<RiCoulombFockDerivative> ComputeRiCoulombFockDerivative(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const qcx::basisset::BasisSet& auxBasisSet,
    const CpuTensor2& density,
    std::span<const double> moCoefficients,
    std::size_t numOccupied,
    std::size_t numVirtual,
    const RiCoulombFockDerivativeOptions& options) {
    if (options.maxBatchBytes == 0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the RI Coulomb derivative batch byte cap must be positive"});
    }

    auto pairList = CheckedShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    auto auxPairList = CheckedShellPairs(molecule, auxBasisSet);

    if (!auxPairList.has_value())
    {
        return std::unexpected(auxPairList.error());
    }

    const std::size_t n = pairList->functionCount;
    const std::size_t nAux = auxPairList->functionCount;
    const std::size_t nMo = numOccupied + numVirtual;

    if (density.Shape()[0] != n || density.Shape()[1] != n)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the density matrix is not nBasis x nBasis for this basis set"});
    }

    if (nMo > n)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "the " + std::to_string(numOccupied) + " occupied and " + std::to_string(numVirtual) +
                " virtual orbitals exceed the " + std::to_string(n) + " basis functions"});
    }

    if (moCoefficients.size() != n * nMo)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "the MO coefficient span holds " +
                                              std::to_string(moCoefficients.size()) +
                                              " values, not the " + std::to_string(n * nMo) +
                                              " of nBasis x (numOccupied + "
                                              "numVirtual)"});
    }

    const std::size_t nAtoms = molecule.AtomCount();
    const std::size_t coordinateCount = 3 * nAtoms;
    RiCoulombFockDerivative result;
    result.occupiedVirtual =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(coordinateCount * numVirtual),
                              static_cast<Eigen::Index>(numOccupied));
    result.occupiedOccupied =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(coordinateCount * numOccupied),
                              static_cast<Eigen::Index>(numOccupied));
    result.counts.orbitalPairs = pairList->pairs.size();
    result.counts.auxShells = nAux == 0 ? 0 : auxPairList->shells.size();
    result.counts.metricQuartets = auxPairList->pairs.size();
    result.counts.coordinates = coordinateCount;

    if (n == 0 || nAux == 0 || pairList->pairs.empty() || nMo == 0)
    {
        return result;
    }

    auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    auto auxShells = internal::FlattenShells(molecule, auxBasisSet, *auxPairList);

    if (!auxShells.has_value())
    {
        return std::unexpected(auxShells.error());
    }

    RiEngineOptions engineOptions;
    engineOptions.accuracy = options.accuracy;
    engineOptions.maxBatchBytes = options.maxBatchBytes;
    engineOptions.metricFloorEpsilon = options.metricFloorEpsilon;
    auto metric = BuildBlockedAuxMetric(molecule, auxBasisSet, engineOptions);

    if (!metric.has_value())
    {
        return std::unexpected(metric.error());
    }

    internal::FlooredMetricInverse inverse;
    auto factored = inverse.Init(*metric, options.metricFloorEpsilon);

    if (!factored.has_value())
    {
        return std::unexpected(factored.error());
    }

    result.metricGate = inverse.MetricGate();
    Eigen::MatrixXd densityMatrix(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (std::size_t u = 0; u < n; ++u)
    {
        for (std::size_t v = 0; v < n; ++v)
        {
            densityMatrix(static_cast<Eigen::Index>(u), static_cast<Eigen::Index>(v)) =
                density(u, v);
        }
    }

    const MoMatrix coefficients(
        moCoefficients.data(), static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(nMo));

    std::vector<MdShellInput> phantoms;
    phantoms.reserve(auxShells->size());

    for (const MdShellInput& shell : *auxShells)
    {
        phantoms.push_back(internal::PhantomShell({shell.cx, shell.cy, shell.cz}));
    }

    internal::RiTaskScreen screen;
    screen.pairList = &*pairList;

    if (options.useDensityScreening)
    {
        auto pairBounds = ComputeTwoElectronPairBounds(molecule, basisSet);

        if (!pairBounds.has_value())
        {
            return std::unexpected(pairBounds.error());
        }

        auto auxPairBounds = ComputeTwoElectronPairBounds(molecule, auxBasisSet);

        if (!auxPairBounds.has_value())
        {
            return std::unexpected(auxPairBounds.error());
        }

        screen.active = true;
        screen.threshold =
            SchwarzThreshold(options.accuracy) / (1.0 + internal::kNeighborListSlack);
        screen.pairBounds = std::move(*pairBounds);
        screen.pairDensity = internal::BuildShellPairMaxDensity(densityMatrix, *pairList);
        screen.auxDiagonalBounds.resize(auxShells->size());

        for (std::size_t auxShell = 0; auxShell < auxShells->size(); ++auxShell)
        {
            screen.auxDiagonalBounds[auxShell] =
                (*auxPairBounds)[PairIndexOf(auxShell, auxShell, *auxPairList)];
        }

        Eigen::VectorXd energyDensity = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(nAux));
        MdEriDerivativeScratch scratch;
        std::vector<double> value;

        for (std::size_t pairIndex = 0; pairIndex < pairList->pairs.size(); ++pairIndex)
        {
            const ShellPairIndex& pair = pairList->pairs[pairIndex];
            const ShellInfo& braInfo = pairList->shells[pair.i];
            const ShellInfo& ketInfo = pairList->shells[pair.j];
            const std::size_t nI = ShellFunctionCount(braInfo);
            const std::size_t nJ = ShellFunctionCount(ketInfo);
            const double pairFactor = static_cast<double>(internal::PairMultiplicity(pair));

            for (std::size_t auxShell = 0; auxShell < auxShells->size(); ++auxShell)
            {
                const ShellInfo& auxInfo = auxPairList->shells[auxShell];

                if (!EnergyPredicate(screen.pairBounds[pairIndex],
                                     screen.auxDiagonalBounds[auxShell],
                                     screen.threshold))
                {
                    continue;
                }

                MdEriDerivativeQuartet quartet =
                    internal::TaskQuartet(*shells, pair, *auxShells, phantoms, auxShell);
                quartet.atoms = {
                    braInfo.atomIndex, ketInfo.atomIndex, auxInfo.atomIndex, auxInfo.atomIndex};
                const std::size_t nK = ShellFunctionCount(auxInfo);
                value.assign(nI * nJ * nK, 0.0);
                internal::BuildEriQuartetValue(quartet, 1, value, scratch);
                internal::AccumulateTaskDensity(
                    value,
                    nI,
                    nJ,
                    nK,
                    pairFactor,
                    densityMatrix,
                    braInfo.functionOffset,
                    ketInfo.functionOffset,
                    auxInfo.functionOffset,
                    std::span<double>(energyDensity.data(),
                                      static_cast<std::size_t>(energyDensity.size())));
            }
        }

        const Eigen::VectorXd initialCoefficients = inverse.Apply(energyDensity);
        screen.auxWeightMax.resize(auxShells->size());

        for (std::size_t auxShell = 0; auxShell < auxShells->size(); ++auxShell)
        {
            const ShellInfo& auxInfo = auxPairList->shells[auxShell];
            screen.auxWeightMax[auxShell] = internal::AuxiliaryWeightMax(
                initialCoefficients, auxInfo.functionOffset, ShellFunctionCount(auxInfo));
        }
    }

    Eigen::VectorXd auxiliaryDensity = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(nAux));
    MdEriDerivativeScratch scratch;
    std::vector<double> value;

    for (std::size_t pairIndex = 0; pairIndex < pairList->pairs.size(); ++pairIndex)
    {
        const ShellPairIndex& pair = pairList->pairs[pairIndex];
        const ShellInfo& braInfo = pairList->shells[pair.i];
        const ShellInfo& ketInfo = pairList->shells[pair.j];
        const std::size_t nI = ShellFunctionCount(braInfo);
        const std::size_t nJ = ShellFunctionCount(ketInfo);
        const double pairFactor = static_cast<double>(internal::PairMultiplicity(pair));

        for (std::size_t auxShell = 0; auxShell < auxShells->size(); ++auxShell)
        {
            if (!screen.Retains(pairIndex, auxShell, pairFactor))
            {
                continue;
            }

            const ShellInfo& auxInfo = auxPairList->shells[auxShell];
            MdEriDerivativeQuartet quartet =
                internal::TaskQuartet(*shells, pair, *auxShells, phantoms, auxShell);
            quartet.atoms = {
                braInfo.atomIndex, ketInfo.atomIndex, auxInfo.atomIndex, auxInfo.atomIndex};
            const std::size_t nK = ShellFunctionCount(auxInfo);
            value.assign(nI * nJ * nK, 0.0);
            internal::BuildEriQuartetValue(quartet, 1, value, scratch);
            internal::AccumulateTaskDensity(
                value,
                nI,
                nJ,
                nK,
                pairFactor,
                densityMatrix,
                braInfo.functionOffset,
                ketInfo.functionOffset,
                auxInfo.functionOffset,
                std::span<double>(auxiliaryDensity.data(),
                                  static_cast<std::size_t>(auxiliaryDensity.size())));
            ++result.counts.tensorQuartets;
        }
    }

    const Eigen::VectorXd coefficientsW = inverse.Apply(auxiliaryDensity);
    result.energy = 0.5 * auxiliaryDensity.dot(coefficientsW);
    result.screeningGate = screen.ScreeningGate(pairList->pairs.size() * auxShells->size(),
                                                result.counts.tensorQuartets);

    std::vector<Eigen::MatrixXd> fockAO(
        coordinateCount,
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));

    if (coordinateCount == 0)
    {
        return result;
    }

    std::vector<Eigen::VectorXd> coefficientDerivatives(coordinateCount);

    for (std::size_t coordinate = 0; coordinate < coordinateCount; ++coordinate)
    {
        const std::size_t single = coordinate;
        Eigen::VectorXd densityDerivative = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(nAux));
        auto walked =
            internal::AccumulateAuxiliaryDensityDerivative(*shells,
                                                           *pairList,
                                                           *auxShells,
                                                           *auxPairList,
                                                           phantoms,
                                                           densityMatrix,
                                                           screen,
                                                           std::span<const std::size_t>(&single, 1),
                                                           densityDerivative,
                                                           scratch,
                                                           nAtoms);

        if (!walked.has_value())
        {
            return std::unexpected(walked.error());
        }

        Eigen::VectorXd metricTerm = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(nAux));
        auto applied = internal::ApplyMetricDerivative(*auxShells,
                                                       *auxPairList,
                                                       phantoms,
                                                       std::span<const std::size_t>(&single, 1),
                                                       coefficientsW,
                                                       metricTerm,
                                                       scratch,
                                                       nAtoms);

        if (!applied.has_value())
        {
            return std::unexpected(applied.error());
        }

        coefficientDerivatives[coordinate] = inverse.Apply(densityDerivative - metricTerm);
    }

    std::vector<std::size_t> active;
    std::vector<double> derivativeBlock;

    for (std::size_t pairIndex = 0; pairIndex < pairList->pairs.size(); ++pairIndex)
    {
        const ShellPairIndex& pair = pairList->pairs[pairIndex];
        const ShellInfo& braInfo = pairList->shells[pair.i];
        const ShellInfo& ketInfo = pairList->shells[pair.j];
        const std::size_t nI = ShellFunctionCount(braInfo);
        const std::size_t nJ = ShellFunctionCount(ketInfo);
        const double pairFactor = static_cast<double>(internal::PairMultiplicity(pair));

        for (std::size_t auxShell = 0; auxShell < auxShells->size(); ++auxShell)
        {
            if (!screen.Retains(pairIndex, auxShell, pairFactor))
            {
                continue;
            }

            const ShellInfo& auxInfo = auxPairList->shells[auxShell];
            MdEriDerivativeQuartet quartet =
                internal::TaskQuartet(*shells, pair, *auxShells, phantoms, auxShell);
            quartet.atoms = {
                braInfo.atomIndex, ketInfo.atomIndex, auxInfo.atomIndex, auxInfo.atomIndex};
            const std::size_t nK = ShellFunctionCount(auxInfo);
            const std::size_t elements = nI * nJ * nK;
            value.assign(elements, 0.0);
            internal::BuildEriQuartetValue(quartet, 1, value, scratch);

            for (std::size_t coordinate = 0; coordinate < coordinateCount; ++coordinate)
            {
                const Eigen::VectorXd& coefficientDerivative = coefficientDerivatives[coordinate];

                for (std::size_t fa = 0; fa < nI; ++fa)
                {
                    for (std::size_t fb = 0; fb < nJ; ++fb)
                    {
                        const Eigen::Index row =
                            static_cast<Eigen::Index>(braInfo.functionOffset + fa);
                        const Eigen::Index column =
                            static_cast<Eigen::Index>(ketInfo.functionOffset + fb);

                        for (std::size_t fp = 0; fp < nK; ++fp)
                        {
                            const double integral =
                                value[EriBlockIndex(fa, fb, fp, 0, nI, nJ, nK, 1)];
                            const double contribution =
                                integral * coefficientDerivative(static_cast<Eigen::Index>(
                                               auxInfo.functionOffset + fp));
                            fockAO[coordinate](row, column) += contribution;

                            if (pair.i != pair.j)
                            {
                                fockAO[coordinate](column, row) += contribution;
                            }
                        }
                    }
                }
            }

            active.clear();

            for (const std::size_t atom : {braInfo.atomIndex, ketInfo.atomIndex, auxInfo.atomIndex})
            {
                for (int axis = 0; axis < 3; ++axis)
                {
                    const std::size_t coordinate = 3 * atom + static_cast<std::size_t>(axis);

                    if (std::find(active.begin(), active.end(), coordinate) == active.end())
                    {
                        active.push_back(coordinate);
                    }
                }
            }

            for (const std::size_t coordinate : active)
            {
                const std::size_t single = coordinate;
                derivativeBlock.assign(elements, 0.0);
                auto differentiated =
                    internal::BuildEriQuartetDerivative(quartet,
                                                        1,
                                                        std::span<const std::size_t>(&single, 1),
                                                        derivativeBlock,
                                                        scratch,
                                                        nAtoms);

                if (!differentiated.has_value())
                {
                    return std::unexpected(differentiated.error());
                }

                for (std::size_t fa = 0; fa < nI; ++fa)
                {
                    for (std::size_t fb = 0; fb < nJ; ++fb)
                    {
                        const Eigen::Index row =
                            static_cast<Eigen::Index>(braInfo.functionOffset + fa);
                        const Eigen::Index column =
                            static_cast<Eigen::Index>(ketInfo.functionOffset + fb);

                        for (std::size_t fp = 0; fp < nK; ++fp)
                        {
                            const double derivativeValue =
                                derivativeBlock[EriBlockIndex(fa, fb, fp, 0, nI, nJ, nK, 1)];
                            const double contribution =
                                derivativeValue * coefficientsW(static_cast<Eigen::Index>(
                                                      auxInfo.functionOffset + fp));
                            fockAO[coordinate](row, column) += contribution;

                            if (pair.i != pair.j)
                            {
                                fockAO[coordinate](column, row) += contribution;
                            }
                        }
                    }
                }
            }
        }
    }

    for (std::size_t coordinate = 0; coordinate < coordinateCount; ++coordinate)
    {
        const Eigen::MatrixXd block = coefficients.transpose() * fockAO[coordinate] * coefficients;

        for (std::size_t virtualOrbital = 0; virtualOrbital < numVirtual; ++virtualOrbital)
        {
            for (std::size_t occupied = 0; occupied < numOccupied; ++occupied)
            {
                result.occupiedVirtual(
                    static_cast<Eigen::Index>(coordinate * numVirtual + virtualOrbital),
                    static_cast<Eigen::Index>(occupied)) =
                    block(static_cast<Eigen::Index>(numOccupied + virtualOrbital),
                          static_cast<Eigen::Index>(occupied));
            }
        }

        for (std::size_t rowOrbital = 0; rowOrbital < numOccupied; ++rowOrbital)
        {
            for (std::size_t column = 0; column < numOccupied; ++column)
            {
                result.occupiedOccupied(
                    static_cast<Eigen::Index>(coordinate * numOccupied + rowOrbital),
                    static_cast<Eigen::Index>(column)) =
                    block(static_cast<Eigen::Index>(rowOrbital), static_cast<Eigen::Index>(column));
            }
        }
    }

    return result;
}

qcx::Result<OneElectronFockDerivative> ComputeOneElectronFockDerivative(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::span<const double> moCoefficients,
    std::size_t numOccupied,
    std::size_t numVirtual,
    const OneElectronFockDerivativeOptions& options) {
    auto pairList = BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    const std::size_t n = pairList->functionCount;
    const std::size_t nMo = numOccupied + numVirtual;

    if (nMo > n)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "the " + std::to_string(numOccupied) + " occupied and " + std::to_string(numVirtual) +
                " virtual orbitals exceed the " + std::to_string(n) + " basis functions"});
    }

    if (moCoefficients.size() != n * nMo)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "the MO coefficient span holds " +
                                              std::to_string(moCoefficients.size()) +
                                              " values, not the " + std::to_string(n * nMo) +
                                              " of nBasis x (numOccupied + numVirtual)"});
    }

    auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    const std::size_t nAtoms = molecule.AtomCount();
    const std::size_t coordinateCount = 3 * nAtoms;
    OneElectronFockDerivative result;
    result.moOverlapDerivative.assign(coordinateCount * nMo * nMo, 0.0);
    result.occupiedVirtual =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(coordinateCount * numVirtual),
                              static_cast<Eigen::Index>(numOccupied));
    result.occupiedOccupied =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(coordinateCount * numOccupied),
                              static_cast<Eigen::Index>(numOccupied));

    if (n == 0 || pairList->pairs.empty() || nMo == 0)
    {
        return result;
    }

    const MoMatrix coefficients(
        moCoefficients.data(), static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(nMo));
    const std::vector<double> charges = NuclearCharges(molecule);
    const std::vector<Eigen::Vector3d> centers = internal::AtomPositions(molecule);
    std::vector<std::size_t> allCoordinates(coordinateCount);

    for (std::size_t flat = 0; flat < allCoordinates.size(); ++flat)
    {
        allCoordinates[flat] = flat;
    }

    std::vector<Eigen::MatrixXd> overlapAO;
    std::vector<Eigen::MatrixXd> hamiltonianAO;
    overlapAO.reserve(coordinateCount);
    hamiltonianAO.reserve(coordinateCount);

    for (std::size_t coordinate = 0; coordinate < coordinateCount; ++coordinate)
    {
        overlapAO.push_back(
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
        hamiltonianAO.push_back(
            Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
    }

    std::vector<MdPairData> store(pairList->pairs.size());
    internal::FillPairGeometry(store, *shells, *pairList);
    internal::MdDerivativeScratch scratch;
    std::vector<std::size_t> chunkPairs;
    std::vector<std::size_t> ownCoordinates;
    std::vector<double> blocks;

    for (std::size_t start = 0; start < pairList->pairs.size();)
    {
        const std::size_t end = NextPairChunk(
            molecule, basisSet, *pairList, start, options.maxPairChunkBytes, chunkPairs);
        internal::BuildChunkPairData(store, *shells, *pairList, chunkPairs);
        ++result.counts.pairChunks;

        for (const std::size_t pairIndex : chunkPairs)
        {
            const ShellPairIndex& index = pairList->pairs[pairIndex];
            const MdPairData& pair = store[pairIndex];
            const std::size_t offsetA = pairList->shells[index.i].functionOffset;
            const std::size_t offsetB = pairList->shells[index.j].functionOffset;
            const std::size_t braAtom = pairList->shells[index.i].atomIndex;
            const std::size_t ketAtom = pairList->shells[index.j].atomIndex;
            ownCoordinates.clear();

            for (int axis = 0; axis < 3; ++axis)
            {
                ownCoordinates.push_back(3 * braAtom + static_cast<std::size_t>(axis));
            }

            if (ketAtom != braAtom)
            {
                for (int axis = 0; axis < 3; ++axis)
                {
                    ownCoordinates.push_back(3 * ketAtom + static_cast<std::size_t>(axis));
                }
            }

            blocks.assign(ownCoordinates.size() * pair.nFuncs, 0.0);
            auto overlap = internal::BuildOverlapPairDerivative(
                pair, braAtom, ketAtom, 1, ownCoordinates, blocks, scratch);

            if (!overlap.has_value())
            {
                return std::unexpected(overlap.error());
            }

            ScatterPairBlocks(pair, offsetA, offsetB, ownCoordinates, blocks, overlapAO);

            blocks.assign(ownCoordinates.size() * pair.nFuncs, 0.0);
            auto kinetic = internal::BuildKineticPairDerivative(
                pair, braAtom, ketAtom, 1, ownCoordinates, blocks, scratch);

            if (!kinetic.has_value())
            {
                return std::unexpected(kinetic.error());
            }

            ScatterPairBlocks(pair, offsetA, offsetB, ownCoordinates, blocks, hamiltonianAO);

            blocks.assign(allCoordinates.size() * pair.nFuncs, 0.0);
            auto nuclear = internal::BuildNuclearPairDerivative(
                pair, braAtom, ketAtom, charges, centers, 1, allCoordinates, blocks, scratch);

            if (!nuclear.has_value())
            {
                return std::unexpected(nuclear.error());
            }

            ScatterPairBlocks(pair, offsetA, offsetB, allCoordinates, blocks, hamiltonianAO);

            ++result.counts.orbitalPairs;
            result.counts.overlapTuples += ownCoordinates.size();
            result.counts.hamiltonianTuples += ownCoordinates.size() + allCoordinates.size();
        }

        internal::ReleaseChunkPairData(store, chunkPairs);
        start = end;
    }

    for (std::size_t coordinate = 0; coordinate < coordinateCount; ++coordinate)
    {
        const Eigen::MatrixXd overlapBlock =
            coefficients.transpose() * overlapAO[coordinate] * coefficients;
        double* overlapOut = result.moOverlapDerivative.data() + coordinate * nMo * nMo;

        for (std::size_t p = 0; p < nMo; ++p)
        {
            for (std::size_t q = 0; q < nMo; ++q)
            {
                overlapOut[p * nMo + q] =
                    overlapBlock(static_cast<Eigen::Index>(p), static_cast<Eigen::Index>(q));
            }
        }

        const Eigen::MatrixXd hamiltonianBlock =
            coefficients.transpose() * hamiltonianAO[coordinate] * coefficients;

        for (std::size_t virtualOrbital = 0; virtualOrbital < numVirtual; ++virtualOrbital)
        {
            for (std::size_t occupied = 0; occupied < numOccupied; ++occupied)
            {
                result.occupiedVirtual(
                    static_cast<Eigen::Index>(coordinate * numVirtual + virtualOrbital),
                    static_cast<Eigen::Index>(occupied)) =
                    hamiltonianBlock(static_cast<Eigen::Index>(numOccupied + virtualOrbital),
                                     static_cast<Eigen::Index>(occupied));
            }
        }

        for (std::size_t row = 0; row < numOccupied; ++row)
        {
            for (std::size_t column = 0; column < numOccupied; ++column)
            {
                result.occupiedOccupied(static_cast<Eigen::Index>(coordinate * numOccupied + row),
                                        static_cast<Eigen::Index>(column)) =
                    hamiltonianBlock(static_cast<Eigen::Index>(row),
                                     static_cast<Eigen::Index>(column));
            }
        }
    }

    return result;
}

namespace {

// What one derivative walk accumulates beyond the two skeletons. The Fock
// blocks are the coupled-perturbed right-hand side's operands: 2 x 3N AO
// matrices of nBasis^2 and their MO transforms. A gradient that never solves
// a response reads the skeletons alone, so the skeleton-only walk allocates
// none of that and visits only the quartets a skeleton keeps.
//
// A density-pair skeleton passes a list of bilinear terms instead of
// reading the walk's one density: each pair (L, R) adds coulombWeight times
// the Coulomb contraction and exchangeWeight times the exchange contraction
// of the symmetrised product 1/2 (L x R + R x L), and both sums are formed per
// block before they join the running sums. A diagonal pair (L = R) runs the
// one-density kernels unchanged, so a list of diagonal pairs with unit or
// power-of-two weights reproduces the one-density arithmetic to the bit.
// Pairs need the skeleton-only walk; the Fock blocks are a closed-shell
// response's operands.
struct PairTarget {
    const Eigen::MatrixXd* left = nullptr;
    const Eigen::MatrixXd* right = nullptr; ///< Equal to left on a diagonal pair.
    double coulombWeight = 0.0;
    double exchangeWeight = 0.0;
    bool diagonal = true;
};

struct DerivativeWalkTargets {
    bool fockBlocks = true;
    std::span<const PairTarget> pairs;
    // Further orbital columns, row-major nBasis x screenColumns, whose
    // largest coefficient per function joins the screen's.
    std::span<const double> screenCoefficients;
    std::size_t screenColumns = 0;
};

// The shell angular-momentum admission both two-electron derivative walks
// read before any quartet is built: every shell of the pair list must be one
// the engines of this build are instantiated for.
qcx::Result<void> CheckEngineShells(const ShellPairList& pairList) {
    for (const ShellInfo& shell : pairList.shells)
    {
        if (!SupportsL(shell.angularMomentum))
        {
            return std::unexpected(
                qcx::Refuse(refusal::kShellAngularMomentumCap,
                            "shell angular momentum exceeds kMaxEngineL of this build"));
        }
    }

    return {};
}

// The canonical shell-pair-pair walk both public entries run. The screen
// predicates, the quartet order and the skeleton arithmetic are one code path
// whatever the targets: the Coulomb skeleton reads the quartets keepCoulomb
// admits and the exchange skeleton those keepExchange admits, in the same
// order, so dropping the Fock blocks moves no skeleton bit.
qcx::Result<TwoElectronFockDerivative> WalkTwoElectronDerivative(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const CpuTensor2& density,
    std::span<const double> moCoefficients,
    std::size_t numOccupied,
    std::size_t numVirtual,
    const TwoElectronFockDerivativeOptions& options,
    DerivativeWalkTargets targets) {
    auto pairList = BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    auto shellsChecked = CheckEngineShells(*pairList);

    if (!shellsChecked.has_value())
    {
        return std::unexpected(shellsChecked.error());
    }

    const std::size_t n = pairList->functionCount;

    if (density.Shape()[0] != n || density.Shape()[1] != n)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the density matrix is not nBasis x nBasis for this basis set"});
    }

    const std::size_t nMo = numOccupied + numVirtual;
    const bool pairResolved = !targets.pairs.empty();

    if (pairResolved && targets.fockBlocks)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "the derivative Fock blocks are built from one closed-shell density, not a pair list"});
    }

    if (targets.screenCoefficients.size() != n * targets.screenColumns || targets.screenColumns > n)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "the second MO coefficient span holds " +
                std::to_string(targets.screenCoefficients.size()) + " values, not the " +
                std::to_string(n * targets.screenColumns) + " of nBasis x its orbital count"});
    }

    // A pair list's columns are the screen's alone (every channel's, so up to
    // a few times nBasis); the MO-basis Fock blocks are what needs nMo <= n.
    if (nMo > n && !pairResolved)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "the " + std::to_string(numOccupied) + " occupied and " + std::to_string(numVirtual) +
                " virtual orbitals exceed the " + std::to_string(n) + " basis functions"});
    }

    if (moCoefficients.size() != n * nMo)
    {
        return std::unexpected(qcx::Error{qcx::ErrorCode::kInvalidArgument,
                                          "the MO coefficient span holds " +
                                              std::to_string(moCoefficients.size()) +
                                              " values, not the " + std::to_string(n * nMo) +
                                              " of nBasis x (numOccupied + numVirtual)"});
    }

    auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    const std::size_t nAtoms = molecule.AtomCount();
    const std::size_t coordinateCount = 3 * nAtoms;
    TwoElectronFockDerivative result;
    result.coulombOccupiedVirtual =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(coordinateCount * numVirtual),
                              static_cast<Eigen::Index>(numOccupied));
    result.exchangeOccupiedVirtual =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(coordinateCount * numVirtual),
                              static_cast<Eigen::Index>(numOccupied));
    result.coulombOccupiedOccupied =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(coordinateCount * numOccupied),
                              static_cast<Eigen::Index>(numOccupied));
    result.exchangeOccupiedOccupied =
        Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(coordinateCount * numOccupied),
                              static_cast<Eigen::Index>(numOccupied));
    result.coulombSkeleton = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(coordinateCount));
    result.exchangeSkeleton = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(coordinateCount));

    if (n == 0 || pairList->pairs.empty() || nMo == 0)
    {
        return result;
    }

    const MoMatrix coefficients(
        moCoefficients.data(), static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(nMo));
    Eigen::MatrixXd densityMatrix(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n));

    for (std::size_t u = 0; u < n; ++u)
    {
        for (std::size_t v = 0; v < n; ++v)
        {
            densityMatrix(static_cast<Eigen::Index>(u), static_cast<Eigen::Index>(v)) =
                density(u, v);
        }
    }

    std::vector<TwoElectronPairBound> bounds;
    std::vector<double> pairDensity;
    std::vector<double> pairCMax(pairList->pairs.size(), 0.0);
    // The exchange screen's density: the walk's density on a closed shell.
    // On a pair list the Coulomb screen reads, per shell pair, the largest
    // |coulombWeight| x max(p[L], p[R]) over the Coulomb pairs, and the
    // exchange screen the larger of that and 2 |exchangeWeight| x max(p[L],
    // p[R]) over the exchange pairs. The factor 2 x exchangeWeight is the
    // one that maps both existing kinds to their own screens: a closed
    // shell's pair (D, D, 1, 1/2) reads p[D], and a spin pair (D_s, D_s, 0, 1)
    // reads 2 p[D_s], which is p[D] to the bit when the spins are equal halves.
    std::vector<double> exchangePairDensity;
    double threshold = SchwarzThreshold(options.accuracy) / (1.0 + internal::kNeighborListSlack);

    if (options.useDensityScreening)
    {
        if (!options.warmStart.pairValues.empty() || !options.warmStart.pairDerivatives.empty())
        {
            auto lifted = LiftFockDerivativeWarmStart(options.warmStart, pairList->pairs.size());

            if (!lifted.has_value())
            {
                return std::unexpected(lifted.error());
            }

            bounds = std::move(*lifted);

            if (options.warmStart.threshold > 0.0)
            {
                threshold = options.warmStart.threshold;
            }
        } else
        {
            auto computed = ComputeTwoElectronPairBounds(molecule, basisSet);

            if (!computed.has_value())
            {
                return std::unexpected(computed.error());
            }

            bounds = std::move(*computed);
        }

        if (!pairResolved)
        {
            pairDensity = internal::BuildShellPairMaxDensity(densityMatrix, *pairList);
            exchangePairDensity = pairDensity;
        } else
        {
            pairDensity.assign(pairList->pairs.size(), 0.0);
            std::vector<double> exchangeOnly(pairList->pairs.size(), 0.0);

            for (const PairTarget& target : targets.pairs)
            {
                std::vector<double> sideDensity =
                    internal::BuildShellPairMaxDensity(*target.left, *pairList);

                if (!target.diagonal)
                {
                    const std::vector<double> rightDensity =
                        internal::BuildShellPairMaxDensity(*target.right, *pairList);

                    for (std::size_t pairIndex = 0; pairIndex < sideDensity.size(); ++pairIndex)
                    {
                        sideDensity[pairIndex] =
                            std::max(sideDensity[pairIndex], rightDensity[pairIndex]);
                    }
                }

                for (std::size_t pairIndex = 0; pairIndex < sideDensity.size(); ++pairIndex)
                {
                    if (target.coulombWeight != 0.0)
                    {
                        pairDensity[pairIndex] =
                            std::max(pairDensity[pairIndex],
                                     std::abs(target.coulombWeight) * sideDensity[pairIndex]);
                    }

                    if (target.exchangeWeight != 0.0)
                    {
                        exchangeOnly[pairIndex] = std::max(exchangeOnly[pairIndex],
                                                           2.0 * std::abs(target.exchangeWeight) *
                                                               sideDensity[pairIndex]);
                    }
                }
            }

            exchangePairDensity = pairDensity;

            for (std::size_t pairIndex = 0; pairIndex < exchangeOnly.size(); ++pairIndex)
            {
                exchangePairDensity[pairIndex] =
                    std::max(exchangePairDensity[pairIndex], exchangeOnly[pairIndex]);
            }
        }

        std::vector<double> functionCMax(n, 0.0);

        for (std::size_t p = 0; p < n; ++p)
        {
            for (std::size_t column = 0; column < nMo; ++column)
            {
                functionCMax[p] =
                    std::max(functionCMax[p],
                             std::abs(coefficients(static_cast<Eigen::Index>(p),
                                                   static_cast<Eigen::Index>(column))));
            }

            for (std::size_t column = 0; column < targets.screenColumns; ++column)
            {
                functionCMax[p] = std::max(
                    functionCMax[p],
                    std::abs(targets.screenCoefficients[p * targets.screenColumns + column]));
            }
        }

        for (std::size_t pairIndex = 0; pairIndex < pairList->pairs.size(); ++pairIndex)
        {
            const ShellPairIndex& pair = pairList->pairs[pairIndex];
            const ShellInfo& braInfo = pairList->shells[pair.i];
            const ShellInfo& ketInfo = pairList->shells[pair.j];

            for (std::size_t f = 0; f < ShellFunctionCount(braInfo); ++f)
            {
                pairCMax[pairIndex] =
                    std::max(pairCMax[pairIndex], functionCMax[braInfo.functionOffset + f]);
            }

            for (std::size_t f = 0; f < ShellFunctionCount(ketInfo); ++f)
            {
                pairCMax[pairIndex] =
                    std::max(pairCMax[pairIndex], functionCMax[ketInfo.functionOffset + f]);
            }
        }
    }

    std::vector<Eigen::MatrixXd> coulombAO;
    std::vector<Eigen::MatrixXd> exchangeAO;

    if (targets.fockBlocks)
    {
        coulombAO.reserve(coordinateCount);
        exchangeAO.reserve(coordinateCount);

        for (std::size_t coordinate = 0; coordinate < coordinateCount; ++coordinate)
        {
            coulombAO.push_back(
                Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
            exchangeAO.push_back(
                Eigen::MatrixXd::Zero(static_cast<Eigen::Index>(n), static_cast<Eigen::Index>(n)));
        }
    }

    MdEriDerivativeScratch scratch;
    std::vector<std::size_t> coordinates;
    std::vector<double> value;
    std::vector<double> derivatives;
    std::vector<double> weights;
    const std::size_t pairCount = pairList->pairs.size();

    for (std::size_t braIndex = 0; braIndex < pairCount; ++braIndex)
    {
        const ShellPairIndex& braPair = pairList->pairs[braIndex];
        const ShellInfo& braI = pairList->shells[braPair.i];
        const ShellInfo& braJ = pairList->shells[braPair.j];
        const std::size_t nI = ShellFunctionCount(braI);
        const std::size_t nJ = ShellFunctionCount(braJ);
        const std::size_t braMultiplicity = internal::PairMultiplicity(braPair);
        ++result.counts.braPairs;

        for (std::size_t ketIndex = 0; ketIndex <= braIndex; ++ketIndex)
        {
            ++result.counts.ketPairs;
            const ShellPairIndex& ketPair = pairList->pairs[ketIndex];
            const ShellInfo& ketK = pairList->shells[ketPair.i];
            const ShellInfo& ketL = pairList->shells[ketPair.j];
            const std::size_t nK = ShellFunctionCount(ketK);
            const std::size_t nL = ShellFunctionCount(ketL);
            const std::size_t ketMultiplicity = internal::PairMultiplicity(ketPair);
            const std::size_t pairPairFactor = braIndex == ketIndex ? 1 : 2;
            const double permutationWeight =
                0.5 * static_cast<double>(pairPairFactor * braMultiplicity * ketMultiplicity);
            bool keepCoulomb = true;
            bool keepCoulombBlock = true;
            bool keepExchange = true;

            if (options.useDensityScreening)
            {
                const QuartetDerivativeBound bound =
                    QuartetDerivativeProduct(bounds[braIndex], bounds[ketIndex]);
                const double largest = std::max(bound.value, bound.derivative);
                const double coulombScale =
                    permutationWeight * pairDensity[braIndex] * pairDensity[ketIndex];
                keepCoulomb = coulombScale * largest >= threshold;
                const double coulombDerivativeScale =
                    4.0 * (pairCMax[braIndex] * pairCMax[braIndex] * pairDensity[ketIndex] +
                           pairCMax[ketIndex] * pairCMax[ketIndex] * pairDensity[braIndex]);
                keepCoulombBlock = coulombDerivativeScale * largest >= threshold;
                const double crossDensity =
                    std::max({exchangePairDensity[internal::CanonicalPairIndexOf(
                                  braPair.i, ketPair.i, *pairList)],
                              exchangePairDensity[internal::CanonicalPairIndexOf(
                                  braPair.i, ketPair.j, *pairList)],
                              exchangePairDensity[internal::CanonicalPairIndexOf(
                                  braPair.j, ketPair.i, *pairList)],
                              exchangePairDensity[internal::CanonicalPairIndexOf(
                                  braPair.j, ketPair.j, *pairList)]});
                const double exchangeScale =
                    8.0 * pairCMax[braIndex] * pairCMax[ketIndex] * crossDensity;
                keepExchange = exchangeScale * largest >= threshold;
            }

            // The skeleton-only walk builds no Fock block, so a quartet only
            // that block would have kept is not differentiated at all.
            if (!targets.fockBlocks)
            {
                keepCoulombBlock = false;
            }

            if (!keepCoulomb && !keepCoulombBlock && !keepExchange)
            {
                ++result.counts.screenedQuartets;
                continue;
            }

            MdEriDerivativeQuartet quartet;
            quartet.shells = {&(*shells)[braPair.i],
                              &(*shells)[braPair.j],
                              &(*shells)[ketPair.i],
                              &(*shells)[ketPair.j]};
            quartet.atoms = {braI.atomIndex, braJ.atomIndex, ketK.atomIndex, ketL.atomIndex};
            internal::QuartetCoordinates(quartet.atoms, coordinates);
            const std::size_t elements = internal::EriQuartetBlockElements(quartet);
            derivatives.assign(coordinates.size() * elements, 0.0);
            auto differentiated = internal::BuildEriQuartetDerivative(
                quartet, 1, coordinates, derivatives, scratch, nAtoms);

            if (!differentiated.has_value())
            {
                return std::unexpected(differentiated.error());
            }

            value.assign(elements, 0.0);
            internal::BuildEriQuartetValue(quartet, 1, value, scratch);
            const std::array<std::size_t, 4> shape = {nI, nJ, nK, nL};
            const std::array<std::size_t, 4> offsets = {
                braI.functionOffset, braJ.functionOffset, ketK.functionOffset, ketL.functionOffset};
            // The exchange contraction sums the quartet's four cross
            // pairings; the ordered shell sum the canonical walk stands for
            // repeats that sum by a count the divisor must give back: 2 for
            // every diagonal pair (one orientation instead of two), and 2
            // when the same pair supplies both sides (the pair swap re-lists
            // two of the four targets). The contraction then carries exactly
            // 1/2 Tr(D K) for the quartets the canonical walk represents.
            const bool braDiagonal = braPair.i == braPair.j;
            const bool ketDiagonal = ketPair.i == ketPair.j;
            const double kMultiplicity =
                braIndex == ketIndex ? (braDiagonal ? 8.0 : 2.0)
                                     : (braDiagonal ? 2.0 : 1.0) * (ketDiagonal ? 2.0 : 1.0);

            if (keepCoulomb && pairResolved)
            {
                // Every Coulomb pair's weights summed into one block before the
                // contraction. A diagonal pair adds coulombWeight x the
                // one-density weight (permutationWeight x D_ab x D_cd, in that
                // association), so one unit-weight diagonal pair is that
                // weight to the bit; an off-diagonal pair adds the symmetrised
                // 1/2 (L_ab R_cd + R_ab L_cd).
                weights.assign(elements, 0.0);

                for (const PairTarget& target : targets.pairs)
                {
                    if (target.coulombWeight == 0.0)
                    {
                        continue;
                    }

                    const Eigen::MatrixXd& left = *target.left;
                    const Eigen::MatrixXd& right = *target.right;

                    for (std::size_t fa = 0; fa < nI; ++fa)
                    {
                        for (std::size_t fb = 0; fb < nJ; ++fb)
                        {
                            const Eigen::Index ab0 = static_cast<Eigen::Index>(offsets[0] + fa);
                            const Eigen::Index ab1 = static_cast<Eigen::Index>(offsets[1] + fb);

                            for (std::size_t fc = 0; fc < nK; ++fc)
                            {
                                for (std::size_t fd = 0; fd < nL; ++fd)
                                {
                                    const Eigen::Index cd0 =
                                        static_cast<Eigen::Index>(offsets[2] + fc);
                                    const Eigen::Index cd1 =
                                        static_cast<Eigen::Index>(offsets[3] + fd);
                                    const double product =
                                        target.diagonal
                                            ? permutationWeight * left(ab0, ab1) * left(cd0, cd1)
                                            : permutationWeight * 0.5 *
                                                  (left(ab0, ab1) * right(cd0, cd1) +
                                                   right(ab0, ab1) * left(cd0, cd1));
                                    weights[EriBlockIndex(fa, fb, fc, fd, nI, nJ, nK, nL)] +=
                                        target.coulombWeight * product;
                                }
                            }
                        }
                    }
                }

                result.coulombEnergy += DotProduct(weights, value);

                for (std::size_t coordinate = 0; coordinate < coordinates.size(); ++coordinate)
                {
                    const std::span<const double> block(derivatives.data() + coordinate * elements,
                                                        elements);
                    result.coulombSkeleton(static_cast<Eigen::Index>(coordinates[coordinate])) +=
                        DotProduct(weights, block);
                }
            } else if (keepCoulomb)
            {
                weights.assign(elements, 0.0);

                for (std::size_t fa = 0; fa < nI; ++fa)
                {
                    for (std::size_t fb = 0; fb < nJ; ++fb)
                    {
                        const double densityBra =
                            densityMatrix(static_cast<Eigen::Index>(offsets[0] + fa),
                                          static_cast<Eigen::Index>(offsets[1] + fb));

                        for (std::size_t fc = 0; fc < nK; ++fc)
                        {
                            for (std::size_t fd = 0; fd < nL; ++fd)
                            {
                                const double densityKet =
                                    densityMatrix(static_cast<Eigen::Index>(offsets[2] + fc),
                                                  static_cast<Eigen::Index>(offsets[3] + fd));
                                weights[EriBlockIndex(fa, fb, fc, fd, nI, nJ, nK, nL)] =
                                    permutationWeight * densityBra * densityKet;
                            }
                        }
                    }
                }

                result.coulombEnergy += DotProduct(weights, value);

                for (std::size_t coordinate = 0; coordinate < coordinates.size(); ++coordinate)
                {
                    const std::span<const double> block(derivatives.data() + coordinate * elements,
                                                        elements);
                    result.coulombSkeleton(static_cast<Eigen::Index>(coordinates[coordinate])) +=
                        DotProduct(weights, block);
                }
            }

            if (keepExchange && pairResolved)
            {
                // Each block's pair contributions are summed before they join
                // the running sum, so diagonal pairs at equal spin halves
                // reproduce the closed-shell sequence scaled by a power of two.
                // An off-diagonal pair is 1/2 (K[L <- R] + K[R <- L]): in each
                // of the four K patterns, 1/2 (L_target R_block + R_target
                // L_block).
                const auto pairExchange = [&](std::span<const double> block) {
                    double sum = 0.0;

                    for (const PairTarget& target : targets.pairs)
                    {
                        if (target.exchangeWeight == 0.0)
                        {
                            continue;
                        }

                        const double contraction = target.diagonal
                                                       ? ExchangeEnergyBlock(block,
                                                                             shape,
                                                                             *target.left,
                                                                             *target.left,
                                                                             offsets,
                                                                             kMultiplicity)
                                                       : 0.5 * (ExchangeEnergyBlock(block,
                                                                                    shape,
                                                                                    *target.left,
                                                                                    *target.right,
                                                                                    offsets,
                                                                                    kMultiplicity) +
                                                                ExchangeEnergyBlock(block,
                                                                                    shape,
                                                                                    *target.right,
                                                                                    *target.left,
                                                                                    offsets,
                                                                                    kMultiplicity));
                        sum += target.exchangeWeight * contraction;
                    }

                    return sum;
                };

                result.exchangeEnergy += pairExchange(value);

                for (std::size_t coordinate = 0; coordinate < coordinates.size(); ++coordinate)
                {
                    const std::span<const double> block(derivatives.data() + coordinate * elements,
                                                        elements);
                    result.exchangeSkeleton(static_cast<Eigen::Index>(coordinates[coordinate])) +=
                        pairExchange(block);
                }
            } else if (keepExchange)
            {
                result.exchangeEnergy += ExchangeEnergyBlock(
                    value, shape, densityMatrix, densityMatrix, offsets, kMultiplicity);

                for (std::size_t coordinate = 0; coordinate < coordinates.size(); ++coordinate)
                {
                    const std::span<const double> block(derivatives.data() + coordinate * elements,
                                                        elements);
                    result.exchangeSkeleton(static_cast<Eigen::Index>(coordinates[coordinate])) +=
                        AccumulateExchangeDerivative(
                            block,
                            shape,
                            densityMatrix,
                            densityMatrix,
                            offsets,
                            kMultiplicity,
                            targets.fockBlocks ? &exchangeAO[coordinates[coordinate]] : nullptr);
                }
            }

            if (keepCoulombBlock)
            {
                for (std::size_t coordinate = 0; coordinate < coordinates.size(); ++coordinate)
                {
                    const std::span<const double> block(derivatives.data() + coordinate * elements,
                                                        elements);
                    AccumulateCoulombDerivativeBlock(
                        block,
                        shape,
                        densityMatrix,
                        offsets,
                        PairMultiplicities{static_cast<double>(braMultiplicity),
                                           static_cast<double>(ketMultiplicity)},
                        braIndex == ketIndex,
                        coulombAO[coordinates[coordinate]]);
                }
            }

            ++result.counts.quartets;
        }
    }

    if (!targets.fockBlocks)
    {
        return result;
    }

    for (std::size_t coordinate = 0; coordinate < coordinateCount; ++coordinate)
    {
        const Eigen::MatrixXd coulombBlock =
            coefficients.transpose() * coulombAO[coordinate] * coefficients;
        const Eigen::MatrixXd exchangeBlock =
            coefficients.transpose() * exchangeAO[coordinate] * coefficients;

        for (std::size_t virtualOrbital = 0; virtualOrbital < numVirtual; ++virtualOrbital)
        {
            for (std::size_t occupied = 0; occupied < numOccupied; ++occupied)
            {
                const Eigen::Index row =
                    static_cast<Eigen::Index>(coordinate * numVirtual + virtualOrbital);
                const Eigen::Index column = static_cast<Eigen::Index>(occupied);
                const Eigen::Index moRow = static_cast<Eigen::Index>(numOccupied + virtualOrbital);
                result.coulombOccupiedVirtual(row, column) = coulombBlock(moRow, column);
                result.exchangeOccupiedVirtual(row, column) = exchangeBlock(moRow, column);
            }
        }

        for (std::size_t rowOrbital = 0; rowOrbital < numOccupied; ++rowOrbital)
        {
            for (std::size_t column = 0; column < numOccupied; ++column)
            {
                const Eigen::Index row =
                    static_cast<Eigen::Index>(coordinate * numOccupied + rowOrbital);
                const Eigen::Index moColumn = static_cast<Eigen::Index>(column);
                const Eigen::Index moRow = static_cast<Eigen::Index>(rowOrbital);
                result.coulombOccupiedOccupied(row, moColumn) = coulombBlock(moRow, moColumn);
                result.exchangeOccupiedOccupied(row, moColumn) = exchangeBlock(moRow, moColumn);
            }
        }
    }

    return result;
}

// The canonical shell-pair-pair walk at order 2 for a density-pair list: the
// same screen predicates, quartet order and pair weights the skeleton
// gradient walk runs, with each quartet's second-derivative blocks contracted
// into the two (3N) x (3N) Hessians and the two energies. One triangle of each
// Hessian is accumulated - every tuple's coordinates are ordered - and
// mirrored once the walk ends, so each matrix is symmetric to the last bit.
qcx::Result<TwoElectronHessian> WalkTwoElectronPairHessian(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::span<const PairTarget> targets,
    std::span<const double> screenCoefficients,
    std::size_t screenColumns,
    const TwoElectronHessianOptions& options) {
    auto pairList = BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    auto shellsChecked = CheckEngineShells(*pairList);

    if (!shellsChecked.has_value())
    {
        return std::unexpected(shellsChecked.error());
    }

    const std::size_t n = pairList->functionCount;

    for (std::size_t index = 0; index < targets.size(); ++index)
    {
        const PairTarget& target = targets[index];

        if (target.left == nullptr || target.left->rows() != static_cast<Eigen::Index>(n) ||
            target.left->cols() != static_cast<Eigen::Index>(n) || target.right == nullptr ||
            target.right->rows() != static_cast<Eigen::Index>(n) ||
            target.right->cols() != static_cast<Eigen::Index>(n))
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "density pair " + std::to_string(index) +
                               " is not one square nBasis x nBasis shape for this basis set"});
        }
    }

    if (screenCoefficients.size() != n * screenColumns)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the screen coefficient span holds " +
                           std::to_string(screenCoefficients.size()) + " values, not the " +
                           std::to_string(n * screenColumns) + " of nBasis x its column count"});
    }

    auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    const std::size_t nAtoms = molecule.AtomCount();
    const Eigen::Index dimension = static_cast<Eigen::Index>(3 * nAtoms);
    TwoElectronHessian result;
    result.coulombHessian = Eigen::MatrixXd::Zero(dimension, dimension);
    result.exchangeHessian = Eigen::MatrixXd::Zero(dimension, dimension);

    if (n == 0 || pairList->pairs.empty() || targets.empty())
    {
        return result;
    }

    std::vector<TwoElectronPairBound> bounds;
    std::vector<double> pairDensity;
    std::vector<double> pairCMax(pairList->pairs.size(), 0.0);
    std::vector<double> exchangePairDensity;
    const double threshold =
        SchwarzThreshold(options.accuracy) / (1.0 + internal::kNeighborListSlack);

    if (options.useDensityScreening)
    {
        auto computed = ComputeTwoElectronPairBoundsWithCurvature(molecule, basisSet);

        if (!computed.has_value())
        {
            return std::unexpected(computed.error());
        }

        bounds = std::move(*computed);

        // The screen's density columns: the same per-pair maxima over the
        // pair list the skeleton gradient's screen reads.
        pairDensity.assign(pairList->pairs.size(), 0.0);
        std::vector<double> exchangeOnly(pairList->pairs.size(), 0.0);

        for (const PairTarget& target : targets)
        {
            std::vector<double> sideDensity =
                internal::BuildShellPairMaxDensity(*target.left, *pairList);

            if (!target.diagonal)
            {
                const std::vector<double> rightDensity =
                    internal::BuildShellPairMaxDensity(*target.right, *pairList);

                for (std::size_t pairIndex = 0; pairIndex < sideDensity.size(); ++pairIndex)
                {
                    sideDensity[pairIndex] =
                        std::max(sideDensity[pairIndex], rightDensity[pairIndex]);
                }
            }

            for (std::size_t pairIndex = 0; pairIndex < sideDensity.size(); ++pairIndex)
            {
                if (target.coulombWeight != 0.0)
                {
                    pairDensity[pairIndex] =
                        std::max(pairDensity[pairIndex],
                                 std::abs(target.coulombWeight) * sideDensity[pairIndex]);
                }

                if (target.exchangeWeight != 0.0)
                {
                    exchangeOnly[pairIndex] =
                        std::max(exchangeOnly[pairIndex],
                                 2.0 * std::abs(target.exchangeWeight) * sideDensity[pairIndex]);
                }
            }
        }

        exchangePairDensity = pairDensity;

        for (std::size_t pairIndex = 0; pairIndex < exchangeOnly.size(); ++pairIndex)
        {
            exchangePairDensity[pairIndex] =
                std::max(exchangePairDensity[pairIndex], exchangeOnly[pairIndex]);
        }

        std::vector<double> functionCMax(n, 0.0);

        for (std::size_t p = 0; p < n; ++p)
        {
            for (std::size_t column = 0; column < screenColumns; ++column)
            {
                functionCMax[p] = std::max(
                    functionCMax[p], std::abs(screenCoefficients[p * screenColumns + column]));
            }
        }

        for (std::size_t pairIndex = 0; pairIndex < pairList->pairs.size(); ++pairIndex)
        {
            const ShellPairIndex& pair = pairList->pairs[pairIndex];
            const ShellInfo& braInfo = pairList->shells[pair.i];
            const ShellInfo& ketInfo = pairList->shells[pair.j];

            for (std::size_t f = 0; f < ShellFunctionCount(braInfo); ++f)
            {
                pairCMax[pairIndex] =
                    std::max(pairCMax[pairIndex], functionCMax[braInfo.functionOffset + f]);
            }

            for (std::size_t f = 0; f < ShellFunctionCount(ketInfo); ++f)
            {
                pairCMax[pairIndex] =
                    std::max(pairCMax[pairIndex], functionCMax[ketInfo.functionOffset + f]);
            }
        }
    }

    MdEriDerivativeScratch scratch;
    std::vector<std::size_t> coordinates;
    std::vector<std::size_t> tupleCoordinates;
    std::vector<double> value;
    std::vector<double> derivatives;
    std::vector<double> weights;
    const std::size_t pairCount = pairList->pairs.size();

    for (std::size_t braIndex = 0; braIndex < pairCount; ++braIndex)
    {
        const ShellPairIndex& braPair = pairList->pairs[braIndex];
        const ShellInfo& braI = pairList->shells[braPair.i];
        const ShellInfo& braJ = pairList->shells[braPair.j];
        const std::size_t nI = ShellFunctionCount(braI);
        const std::size_t nJ = ShellFunctionCount(braJ);
        const std::size_t braMultiplicity = internal::PairMultiplicity(braPair);
        ++result.counts.braPairs;

        for (std::size_t ketIndex = 0; ketIndex <= braIndex; ++ketIndex)
        {
            ++result.counts.ketPairs;
            const ShellPairIndex& ketPair = pairList->pairs[ketIndex];
            const ShellInfo& ketK = pairList->shells[ketPair.i];
            const ShellInfo& ketL = pairList->shells[ketPair.j];
            const std::size_t nK = ShellFunctionCount(ketK);
            const std::size_t nL = ShellFunctionCount(ketL);
            const std::size_t ketMultiplicity = internal::PairMultiplicity(ketPair);
            const std::size_t pairPairFactor = braIndex == ketIndex ? 1 : 2;
            const double permutationWeight =
                0.5 * static_cast<double>(pairPairFactor * braMultiplicity * ketMultiplicity);
            bool keepCoulomb = true;
            bool keepExchange = true;

            if (options.useDensityScreening)
            {
                const QuartetDerivativeBound bound =
                    QuartetDerivativeProduct(bounds[braIndex], bounds[ketIndex]);
                const double largest = std::max({bound.value, bound.derivative, bound.curvature});
                const double coulombScale =
                    permutationWeight * pairDensity[braIndex] * pairDensity[ketIndex];
                keepCoulomb = coulombScale * largest >= threshold;
                const double crossDensity =
                    std::max({exchangePairDensity[internal::CanonicalPairIndexOf(
                                  braPair.i, ketPair.i, *pairList)],
                              exchangePairDensity[internal::CanonicalPairIndexOf(
                                  braPair.i, ketPair.j, *pairList)],
                              exchangePairDensity[internal::CanonicalPairIndexOf(
                                  braPair.j, ketPair.i, *pairList)],
                              exchangePairDensity[internal::CanonicalPairIndexOf(
                                  braPair.j, ketPair.j, *pairList)]});
                const double exchangeScale =
                    8.0 * pairCMax[braIndex] * pairCMax[ketIndex] * crossDensity;
                keepExchange = exchangeScale * largest >= threshold;
            }

            if (!keepCoulomb && !keepExchange)
            {
                ++result.counts.screenedQuartets;
                continue;
            }

            MdEriDerivativeQuartet quartet;
            quartet.shells = {&(*shells)[braPair.i],
                              &(*shells)[braPair.j],
                              &(*shells)[ketPair.i],
                              &(*shells)[ketPair.j]};
            quartet.atoms = {braI.atomIndex, braJ.atomIndex, ketK.atomIndex, ketL.atomIndex};
            const std::size_t elements = internal::EriQuartetBlockElements(quartet);
            const std::array<std::size_t, 4> shape = {nI, nJ, nK, nL};
            const std::array<std::size_t, 4> offsets = {
                braI.functionOffset, braJ.functionOffset, ketK.functionOffset, ketL.functionOffset};
            const bool braDiagonal = braPair.i == braPair.j;
            const bool ketDiagonal = ketPair.i == ketPair.j;
            const double kMultiplicity =
                braIndex == ketIndex ? (braDiagonal ? 8.0 : 2.0)
                                     : (braDiagonal ? 2.0 : 1.0) * (ketDiagonal ? 2.0 : 1.0);

            // Every Coulomb pair's weights summed into one block before the
            // contraction, exactly as the skeleton gradient's pair walk builds
            // them.
            const auto buildCoulombWeights = [&]() {
                weights.assign(elements, 0.0);

                for (const PairTarget& target : targets)
                {
                    if (target.coulombWeight == 0.0)
                    {
                        continue;
                    }

                    const Eigen::MatrixXd& left = *target.left;
                    const Eigen::MatrixXd& right = *target.right;

                    for (std::size_t fa = 0; fa < nI; ++fa)
                    {
                        for (std::size_t fb = 0; fb < nJ; ++fb)
                        {
                            const Eigen::Index ab0 = static_cast<Eigen::Index>(offsets[0] + fa);
                            const Eigen::Index ab1 = static_cast<Eigen::Index>(offsets[1] + fb);

                            for (std::size_t fc = 0; fc < nK; ++fc)
                            {
                                for (std::size_t fd = 0; fd < nL; ++fd)
                                {
                                    const Eigen::Index cd0 =
                                        static_cast<Eigen::Index>(offsets[2] + fc);
                                    const Eigen::Index cd1 =
                                        static_cast<Eigen::Index>(offsets[3] + fd);
                                    const double product =
                                        target.diagonal
                                            ? permutationWeight * left(ab0, ab1) * left(cd0, cd1)
                                            : permutationWeight * 0.5 *
                                                  (left(ab0, ab1) * right(cd0, cd1) +
                                                   right(ab0, ab1) * left(cd0, cd1));
                                    weights[EriBlockIndex(fa, fb, fc, fd, nI, nJ, nK, nL)] +=
                                        target.coulombWeight * product;
                                }
                            }
                        }
                    }
                }
            };

            // Each block's pair contributions are summed before they join the
            // running sum, the skeleton gradient's own pair contraction one
            // order up: an off-diagonal pair is 1/2 (K[L <- R] + K[R <- L]) in
            // each of the four K patterns.
            const auto pairExchange = [&](std::span<const double> block) {
                double sum = 0.0;

                for (const PairTarget& target : targets)
                {
                    if (target.exchangeWeight == 0.0)
                    {
                        continue;
                    }

                    const double contraction =
                        target.diagonal
                            ? ExchangeEnergyBlock(
                                  block, shape, *target.left, *target.left, offsets, kMultiplicity)
                            : 0.5 * (ExchangeEnergyBlock(block,
                                                         shape,
                                                         *target.left,
                                                         *target.right,
                                                         offsets,
                                                         kMultiplicity) +
                                     ExchangeEnergyBlock(block,
                                                         shape,
                                                         *target.right,
                                                         *target.left,
                                                         offsets,
                                                         kMultiplicity));
                    sum += target.exchangeWeight * contraction;
                }

                return sum;
            };

            // A quartet whose four shells sit on one atom is invariant under
            // that atom's translation, so every second derivative of its block
            // is exactly zero - the tier would cancel its operator terms to
            // zero. Its value still enters the energies the Hessians belong
            // to, and the quartet is counted, not differentiated.
            if (quartet.atoms[0] == quartet.atoms[1] && quartet.atoms[0] == quartet.atoms[2] &&
                quartet.atoms[0] == quartet.atoms[3])
            {
                value.assign(elements, 0.0);
                internal::BuildEriQuartetValue(quartet, 0, value, scratch);

                if (keepCoulomb)
                {
                    buildCoulombWeights();
                    result.coulombEnergy += DotProduct(weights, value);
                }

                if (keepExchange)
                {
                    result.exchangeEnergy += pairExchange(value);
                }

                ++result.counts.zeroQuartets;
                continue;
            }

            internal::QuartetCoordinates(quartet.atoms, coordinates);
            tupleCoordinates.clear();

            for (std::size_t first = 0; first < coordinates.size(); ++first)
            {
                for (std::size_t second = first; second < coordinates.size(); ++second)
                {
                    tupleCoordinates.push_back(coordinates[first]);
                    tupleCoordinates.push_back(coordinates[second]);
                }
            }

            const std::size_t tupleCount = tupleCoordinates.size() / 2;
            derivatives.assign(tupleCount * elements, 0.0);
            auto differentiated = internal::BuildEriQuartetDerivative(
                quartet, 2, tupleCoordinates, derivatives, scratch, nAtoms);

            if (!differentiated.has_value())
            {
                return std::unexpected(differentiated.error());
            }

            value.assign(elements, 0.0);
            internal::BuildEriQuartetValue(quartet, 2, value, scratch);

            if (keepCoulomb)
            {
                buildCoulombWeights();
                result.coulombEnergy += DotProduct(weights, value);

                for (std::size_t tuple = 0; tuple < tupleCount; ++tuple)
                {
                    const std::span<const double> block(derivatives.data() + tuple * elements,
                                                        elements);
                    result.coulombHessian(
                        static_cast<Eigen::Index>(tupleCoordinates[2 * tuple]),
                        static_cast<Eigen::Index>(tupleCoordinates[2 * tuple + 1])) +=
                        DotProduct(weights, block);
                }
            }

            if (keepExchange)
            {
                result.exchangeEnergy += pairExchange(value);

                for (std::size_t tuple = 0; tuple < tupleCount; ++tuple)
                {
                    const std::span<const double> block(derivatives.data() + tuple * elements,
                                                        elements);
                    result.exchangeHessian(
                        static_cast<Eigen::Index>(tupleCoordinates[2 * tuple]),
                        static_cast<Eigen::Index>(tupleCoordinates[2 * tuple + 1])) +=
                        pairExchange(block);
                }
            }

            result.counts.tuples += tupleCount;
            ++result.counts.quartets;
        }
    }

    for (Eigen::Index row = 0; row < dimension; ++row)
    {
        for (Eigen::Index column = row + 1; column < dimension; ++column)
        {
            result.coulombHessian(column, row) = result.coulombHessian(row, column);
            result.exchangeHessian(column, row) = result.exchangeHessian(row, column);
        }
    }

    return result;
}

// The skeleton-only walk's public view: its two skeletons, two energies and
// counts.
TwoElectronSkeletonGradient SkeletonOf(TwoElectronFockDerivative&& walked) {
    TwoElectronSkeletonGradient skeleton;
    skeleton.coulombSkeleton = std::move(walked.coulombSkeleton);
    skeleton.exchangeSkeleton = std::move(walked.exchangeSkeleton);
    skeleton.coulombEnergy = walked.coulombEnergy;
    skeleton.exchangeEnergy = walked.exchangeEnergy;
    skeleton.counts = walked.counts;
    return skeleton;
}

// A CPU tensor's values as a dense matrix.
Eigen::MatrixXd MatrixOf(const CpuTensor2& tensor) {
    const std::size_t rows = tensor.Shape()[0];
    const std::size_t columns = tensor.Shape()[1];
    Eigen::MatrixXd matrix(static_cast<Eigen::Index>(rows), static_cast<Eigen::Index>(columns));

    for (std::size_t u = 0; u < rows; ++u)
    {
        for (std::size_t v = 0; v < columns; ++v)
        {
            matrix(static_cast<Eigen::Index>(u), static_cast<Eigen::Index>(v)) = tensor(u, v);
        }
    }

    return matrix;
}

} // namespace

qcx::Result<TwoElectronFockDerivative> ComputeTwoElectronFockDerivative(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const CpuTensor2& density,
    std::span<const double> moCoefficients,
    std::size_t numOccupied,
    std::size_t numVirtual,
    const TwoElectronFockDerivativeOptions& options) {
    return WalkTwoElectronDerivative(molecule,
                                     basisSet,
                                     density,
                                     moCoefficients,
                                     numOccupied,
                                     numVirtual,
                                     options,
                                     DerivativeWalkTargets{true});
}

qcx::Result<TwoElectronSkeletonGradient> ComputeTwoElectronSkeletonGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const CpuTensor2& density,
    std::span<const double> moCoefficients,
    std::size_t numOrbitals,
    const TwoElectronFockDerivativeOptions& options) {
    // The orbitals enter the screen only, through their largest coefficient
    // per function; an empty virtual block keeps every column in that
    // maximum, so the predicates are the Fock-block walk's for the same
    // columns.
    auto walked = WalkTwoElectronDerivative(molecule,
                                            basisSet,
                                            density,
                                            moCoefficients,
                                            numOrbitals,
                                            0,
                                            options,
                                            DerivativeWalkTargets{false});

    if (!walked.has_value())
    {
        return std::unexpected(walked.error());
    }

    return SkeletonOf(std::move(*walked));
}

qcx::Result<TwoElectronSkeletonGradient> ComputeTwoElectronSpinSkeletonGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const CpuTensor2& densityAlpha,
    const CpuTensor2& densityBeta,
    std::span<const double> coefficientsAlpha,
    std::span<const double> coefficientsBeta,
    std::size_t numOrbitals,
    const TwoElectronFockDerivativeOptions& options) {
    const std::size_t n = densityAlpha.Shape()[0];

    if (densityAlpha.Shape()[1] != n || densityBeta.Shape()[0] != n || densityBeta.Shape()[1] != n)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the alpha and beta densities are not one square nBasis x nBasis shape"});
    }

    const Eigen::MatrixXd alpha = MatrixOf(densityAlpha);
    const Eigen::MatrixXd beta = MatrixOf(densityBeta);
    auto total = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({n, n});

    if (!total.has_value())
    {
        return std::unexpected(total.error());
    }

    for (std::size_t u = 0; u < n; ++u)
    {
        for (std::size_t v = 0; v < n; ++v)
        {
            (*total)(u, v) = densityAlpha(u, v) + densityBeta(u, v);
        }
    }

    total->MarkHostDirty();

    // The spin skeleton IS a pair list: the spin-summed density as the one
    // Coulomb pair and each spin as a unit-weight exchange pair. Both
    // channels' orbitals reach the screen: the alpha columns as the walk's
    // own, the beta ones as its further screen columns.
    const Eigen::MatrixXd totalMatrix = MatrixOf(*total);
    const std::array<PairTarget, 3> pairs{PairTarget{&totalMatrix, &totalMatrix, 1.0, 0.0, true},
                                          PairTarget{&alpha, &alpha, 0.0, 1.0, true},
                                          PairTarget{&beta, &beta, 0.0, 1.0, true}};
    auto walked = WalkTwoElectronDerivative(
        molecule,
        basisSet,
        *total,
        coefficientsAlpha,
        numOrbitals,
        0,
        options,
        DerivativeWalkTargets{false, pairs, coefficientsBeta, numOrbitals});

    if (!walked.has_value())
    {
        return std::unexpected(walked.error());
    }

    return SkeletonOf(std::move(*walked));
}

qcx::Result<TwoElectronSkeletonGradient> ComputeTwoElectronPairSkeletonGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::span<const TwoElectronDensityPair> pairs,
    std::span<const double> screenCoefficients,
    std::size_t screenColumns,
    const TwoElectronFockDerivativeOptions& options) {
    if (pairs.empty())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "the density-pair list is empty"});
    }

    // The exchange screen bounds each quartet through the orbitals' largest
    // coefficients, so a list without them would screen every exchange
    // quartet away rather than keep it.
    if (screenColumns == 0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the density-pair walk needs the orbital coefficients its screen reads"});
    }

    const Eigen::MatrixXd* first = pairs.front().left;

    if (first == nullptr)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "density pair 0 has no left density"});
    }

    const Eigen::Index n = first->rows();
    std::vector<PairTarget> targets;
    targets.reserve(pairs.size());

    for (std::size_t index = 0; index < pairs.size(); ++index)
    {
        const TwoElectronDensityPair& pair = pairs[index];
        const Eigen::MatrixXd* right = pair.right == nullptr ? pair.left : pair.right;

        if (pair.left == nullptr || pair.left->rows() != n || pair.left->cols() != n ||
            right->rows() != n || right->cols() != n)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "density pair " + std::to_string(index) +
                               " is missing a density or is not one square nBasis x nBasis shape"});
        }

        if (!std::isfinite(pair.coulombWeight) || !std::isfinite(pair.exchangeWeight))
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "density pair " + std::to_string(index) + " has a non-finite weight"});
        }

        // A pair whose two sides hold the same values is diagonal: it runs the
        // one-density kernels, so it gives the same bits whether the caller
        // passed one matrix twice or two equal copies.
        const bool diagonal = right == pair.left || *right == *pair.left;
        targets.push_back(
            PairTarget{pair.left, right, pair.coulombWeight, pair.exchangeWeight, diagonal});
    }

    auto walkDensity = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create(
        {static_cast<std::size_t>(n), static_cast<std::size_t>(n)});

    if (!walkDensity.has_value())
    {
        return std::unexpected(walkDensity.error());
    }

    // The walk's own density argument is read for its shape alone on a pair
    // list (the screen and both contractions read the pairs); the first left
    // density keeps it a real density rather than a zero placeholder.
    for (Eigen::Index u = 0; u < n; ++u)
    {
        for (Eigen::Index v = 0; v < n; ++v)
        {
            (*walkDensity)(static_cast<std::size_t>(u), static_cast<std::size_t>(v)) =
                (*first)(u, v);
        }
    }

    walkDensity->MarkHostDirty();

    auto walked = WalkTwoElectronDerivative(molecule,
                                            basisSet,
                                            *walkDensity,
                                            screenCoefficients,
                                            screenColumns,
                                            0,
                                            options,
                                            DerivativeWalkTargets{false, targets});

    if (!walked.has_value())
    {
        return std::unexpected(walked.error());
    }

    return SkeletonOf(std::move(*walked));
}

qcx::Result<TwoElectronHessian> ComputeTwoElectronPairHessian(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::span<const TwoElectronDensityPair> pairs,
    std::span<const double> screenCoefficients,
    std::size_t screenColumns,
    const TwoElectronHessianOptions& options) {
    if (pairs.empty())
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "the density-pair list is empty"});
    }

    // The exchange screen bounds each quartet through the orbitals' largest
    // coefficients, so a list without them would screen every exchange
    // quartet away rather than keep it.
    if (screenColumns == 0)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the density-pair walk needs the orbital coefficients its screen reads"});
    }

    const Eigen::MatrixXd* first = pairs.front().left;

    if (first == nullptr)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument, "density pair 0 has no left density"});
    }

    const Eigen::Index n = first->rows();
    std::vector<PairTarget> targets;
    targets.reserve(pairs.size());

    for (std::size_t index = 0; index < pairs.size(); ++index)
    {
        const TwoElectronDensityPair& pair = pairs[index];
        const Eigen::MatrixXd* right = pair.right == nullptr ? pair.left : pair.right;

        if (pair.left == nullptr || pair.left->rows() != n || pair.left->cols() != n ||
            right->rows() != n || right->cols() != n)
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "density pair " + std::to_string(index) +
                               " is missing a density or is not one square nBasis x nBasis shape"});
        }

        if (!std::isfinite(pair.coulombWeight) || !std::isfinite(pair.exchangeWeight))
        {
            return std::unexpected(
                qcx::Error{qcx::ErrorCode::kInvalidArgument,
                           "density pair " + std::to_string(index) + " has a non-finite weight"});
        }

        // A pair whose two sides hold the same values is diagonal: it runs the
        // one-density kernels, so it gives the same bits whether the caller
        // passed one matrix twice or two equal copies.
        const bool diagonal = right == pair.left || *right == *pair.left;
        targets.push_back(
            PairTarget{pair.left, right, pair.coulombWeight, pair.exchangeWeight, diagonal});
    }

    return WalkTwoElectronPairHessian(
        molecule, basisSet, targets, screenCoefficients, screenColumns, options);
}

} // namespace qcx::integrals
