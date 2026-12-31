// Schwarz screening: Q_ab = sqrt of the largest diagonal element of the
// (ab|ab) block, per canonical pair (screening.hpp). The diagonal quartets
// are evaluated through the fp64 batch pipeline - the engine performs no
// screening internally, this is the caller-side bound construction.
//
// The sweep is CHUNKED over the pair list (the unmodeled 10.68 GiB finding):
// a diagonal
// quartet's bra and ket pair are the SAME pair, so the contracted pair data
// the batch pipeline needs for a chunk is exactly that chunk's pairs, and
// building the WHOLE store (9.95 GiB at C42H86/def2-QZVP, 4,974 functions)
// to then read one diagonal block out of each pair's own quartet is
// allocation the sweep never needs. The geometry-only skeleton stays
// resident (sizeof(MdPairData) per canonical pair) and each chunk's pairs
// are built into it, used, and RELEASED (md_batch.hpp ReleaseChunkPairData) -
// the release is complete, not ClearChunkPairData's capacity-preserving
// teardown, because the sweep never revisits a pair and a preserved capacity
// is a retained byte (measured: the capacity-preserving form ramped to
// ~11 GiB on the 4,974-function point, the full release is what makes the
// peak the chunk). One chunk covering the whole pair list (chunkBytes = 0,
// or any list whose payload fits) reproduces the pre-chunking single-pass
// values byte for byte: the same builder over the same pairs and the same
// quartets.

#include "qcx/integrals/screening.hpp"

#include "internal/fock_screen.hpp"
#include "internal/kernel_validation.hpp"
#include "internal/md_batch.hpp"
#include "internal/md_derivative.hpp"
#include "internal/md_engine.hpp"
#include "internal/md_eri_derivative.hpp"
#include "internal/md_eri_pair_norm.hpp"
#include "internal/md_one_electron.hpp"
#include "internal/schwarz_diagonal.hpp"
#include "internal/shells_flat.hpp"
#include "qcx/integrals/eri_batch.hpp"
#include "qcx/integrals/limits.hpp"
#include "qcx/integrals/refusals.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <limits>
#include <span>
#include <utility>
#include <vector>

namespace qcx::integrals {
namespace {

qcx::Result<std::vector<double>> ComputeSchwarzBoundsImpl(const qcx::molecule::Molecule& molecule,
                                                          const qcx::basisset::BasisSet& basisSet,
                                                          const TwoElectronKernel* kernel,
                                                          std::size_t chunkBytes) {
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

    const std::size_t nPairs = pairList->pairs.size();
    std::vector<double> bounds(nPairs, 0.0);

    if (nPairs == 0)
    {
        return bounds;
    }

    auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    // The resident skeleton: one geometry-only MdPairData per canonical
    // pair, whose transform vectors are the not-built marker
    // (BuildChunkPairData fills exactly the listed pairs).
    std::vector<internal::MdPairData> store(nPairs);
    internal::FillPairGeometry(store, *shells, *pairList);

    std::vector<std::size_t> chunkPairs;

    for (std::size_t start = 0; start < nPairs;)
    {
        chunkPairs.clear();
        std::size_t chunkPayloadBytes = 0;
        std::size_t end = start;

        // The chunk runs to the first pair whose payload would push the
        // chunk's materialized pair data past the cap; a single pair heavier
        // than the cap is its own chunk (never-under: the chunk is what it
        // is, the cap is a target not a bound on the pair itself).
        while (end < nPairs)
        {
            const std::size_t payload =
                internal::ChunkPairPayloadBytes(molecule, basisSet, *pairList, end);

            if (end > start && chunkBytes != 0 && chunkPayloadBytes + payload > chunkBytes)
            {
                break;
            }

            chunkPayloadBytes += payload;
            chunkPairs.push_back(end);
            ++end;
        }

        internal::BuildChunkPairData(store, *shells, *pairList, chunkPairs);
        auto evaluated = internal::ComputeDiagonalSchwarzBounds(
            *pairList, store, chunkPairs, kernel, EriBatchOptions{}.maxBatchBytes, bounds);

        if (!evaluated.has_value())
        {
            return std::unexpected(evaluated.error());
        }

        // The arena teardown: the chunk's payload is RELEASED, not merely
        // cleared - the sweep never revisits a pair, so the capacities
        // ClearChunkPairData preserves would accumulate over the chunk loop
        // and retain the whole store (md_batch.hpp ReleaseChunkPairData). The
        // emptied braTransform is the not-built marker either way.
        internal::ReleaseChunkPairData(store, chunkPairs);

        start = end;
    }

    return bounds;
}

} // namespace

namespace internal {

qcx::Result<void> ComputeDiagonalSchwarzBounds(const ShellPairList& pairList,
                                               const std::vector<MdPairData>& store,
                                               const std::vector<std::size_t>& pairIndices,
                                               const TwoElectronKernel* kernel,
                                               std::size_t maxBatchBytes,
                                               std::vector<double>& bounds) {
    std::vector<ShellQuartet> chunkQuartets;
    chunkQuartets.reserve(pairIndices.size());

    for (const std::size_t pair : pairIndices)
    {
        const ShellPairIndex& pairIndex = pairList.pairs[pair];
        chunkQuartets.push_back(ShellQuartet{pairIndex.i, pairIndex.j, pairIndex.i, pairIndex.j});
    }

    const bool combined = kernel != nullptr && !kernel->IsPureCoulomb();
    std::optional<TwoElectronKernel> majorant;
    const TwoElectronKernel* evaluationKernel = kernel;

    if (combined)
    {
        double coulombCoefficient = 0.0;
        double erfCoefficient = 0.0;

        for (const KernelTerm& term : kernel->Terms())
        {
            if (term.kind == KernelKind::kCoulomb)
            {
                coulombCoefficient = term.coefficient;
            } else if (term.kind == KernelKind::kErf)
            { erfCoefficient = term.coefficient; }
        }

        // The Fourier multiplier of K = A/r + B erf(w r)/r is at most
        // M = max(A, A + B) times that of 1/r inside the admitted cone
        // (A >= 0, A + B >= 0), so (f|K|f) <= M (f|1/r|f) for every real
        // density f and the positive Coulomb majorant bounds the
        // sign-changing charge distributions too.
        const double majorantCoefficient =
            std::max(coulombCoefficient, coulombCoefficient + erfCoefficient);
        auto created =
            TwoElectronKernel::Create({KernelTerm{KernelKind::kCoulomb, majorantCoefficient, 0.0}});

        if (!created.has_value())
        {
            return std::unexpected(created.error());
        }

        majorant = std::move(*created);
        evaluationKernel = &*majorant;
    }

    std::vector<ShellQuartet> computed;
    auto batches = AssembleClassBatches(store, pairList, chunkQuartets, maxBatchBytes, computed);

    if (!batches.has_value())
    {
        return std::unexpected(batches.error());
    }

    std::size_t total = 0;

    for (const MdClassBatch& batch : *batches)
    {
        for (const MdQuartetTask& task : batch.tasks)
        {
            total += store[task.braPair].nFuncs * store[task.ketPair].nFuncs;
        }
    }

    std::vector<double> values(total, 0.0);
    std::size_t base = 0;

    for (MdClassBatch& batch : *batches)
    {
        batch.outF64 = values.data() + base;
        batch.kernel = evaluationKernel;

        for (const MdQuartetTask& task : batch.tasks)
        {
            base += store[task.braPair].nFuncs * store[task.ketPair].nFuncs;
        }
    }

    auto run = RunBatches(*batches);

    if (!run.has_value())
    {
        return std::unexpected(run.error());
    }

    const double boundInflation = combined ? 1.0 + kSchwarzRelativeInflation : 1.0;
    std::size_t offset = 0;

    for (const ShellQuartet& quartet : computed)
    {
        const ShellInfo& shellI = pairList.shells[quartet.i];
        const ShellInfo& shellJ = pairList.shells[quartet.j];
        const std::size_t nI = ShellFunctionCount(shellI);
        const std::size_t nJ = ShellFunctionCount(shellJ);
        // The diagonal elements (fg|fg) of the (ab|ab) block: the packed
        // layout offset ((fb*nI + fa)*nJ + fb)*nI + fa.
        double maxDiagonal = 0.0;

        for (std::size_t fa = 0; fa < nI; ++fa)
        {
            for (std::size_t fb = 0; fb < nJ; ++fb)
            {
                const std::size_t index = ((fb * nI + fa) * nJ + fb) * nI + fa;
                const double diagonal = values[offset + index];

                if (!std::isfinite(diagonal))
                {
                    return std::unexpected(
                        qcx::Error{qcx::ErrorCode::kInternalError,
                                   "a Schwarz diagonal is not finite: the bound cannot be formed"});
                }

                maxDiagonal = std::max(maxDiagonal, diagonal);
            }
        }

        bounds[PairIndexOf(quartet.i, quartet.j, pairList)] =
            std::sqrt(std::max(maxDiagonal, 0.0)) * boundInflation;
        offset += nI * nJ * nI * nJ;
    }

    return {};
}

} // namespace internal

qcx::Result<std::vector<double>> ComputeSchwarzBounds(const qcx::molecule::Molecule& molecule,
                                                      const qcx::basisset::BasisSet& basisSet,
                                                      std::size_t chunkBytes) {
    return ComputeSchwarzBoundsImpl(molecule, basisSet, nullptr, chunkBytes);
}

qcx::Result<std::vector<double>> ComputeSchwarzBounds(const qcx::molecule::Molecule& molecule,
                                                      const qcx::basisset::BasisSet& basisSet,
                                                      const TwoElectronKernel& kernel,
                                                      std::size_t chunkBytes) {
    auto admitted = internal::ValidateServedKernel(kernel);

    if (!admitted.has_value())
    {
        return std::unexpected(admitted.error());
    }

    return ComputeSchwarzBoundsImpl(molecule, basisSet, &kernel, chunkBytes);
}

namespace {

/// Folds one block's magnitudes into a running per-element maximum.
/// \param target The running per-element maxima.
/// \param block The block's elements, target.size() of them.
void AccumulateBlockMaxima(std::vector<double>& target, std::span<const double> block) {
    for (std::size_t element = 0; element < target.size(); ++element)
    {
        target[element] = std::max(target[element], std::abs(block[element]));
    }
}

/// The molecule's nuclear charges, one per atom.
/// \param molecule The molecule.
/// \returns Z per atom in Bohr order.
std::vector<double> NuclearCharges(const qcx::molecule::Molecule& molecule) {
    std::vector<double> charges;
    charges.reserve(molecule.AtomCount());

    for (const qcx::molecule::Atom& atom : molecule.Atoms())
    {
        charges.push_back(static_cast<double>(atom.atomicNumber));
    }

    return charges;
}

} // namespace

qcx::Result<std::vector<PairDerivativeBounds>> ComputeDerivativeAwareBounds(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    std::size_t chunkBytes) {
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

    const std::size_t nPairs = pairList->pairs.size();
    std::vector<PairDerivativeBounds> bounds(nPairs);

    if (nPairs == 0)
    {
        return bounds;
    }

    auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    const std::vector<double> charges = NuclearCharges(molecule);
    const std::vector<Eigen::Vector3d> centers = internal::AtomPositions(molecule);

    // The resident skeleton, filled one chunk at a time (ComputeSchwarzBounds'
    // arena discipline): the pass never materializes the whole store.
    std::vector<internal::MdPairData> store(nPairs);
    internal::FillPairGeometry(store, *shells, *pairList);

    std::vector<std::size_t> chunkPairs;
    std::vector<std::size_t> coordinates;
    // assign() keeps the capacity, so after the first pairs of a given shape
    // the pass allocates nothing per pair.
    std::vector<double> block;
    std::vector<double> derivatives;
    std::vector<double> value;
    std::vector<double> derivative;
    internal::MdDerivativeScratch scratch;

    for (std::size_t start = 0; start < nPairs;)
    {
        chunkPairs.clear();
        std::size_t chunkPayloadBytes = 0;
        std::size_t end = start;

        while (end < nPairs)
        {
            const std::size_t payload =
                internal::ChunkPairPayloadBytes(molecule, basisSet, *pairList, end);

            if (end > start && chunkBytes != 0 && chunkPayloadBytes + payload > chunkBytes)
            {
                break;
            }

            chunkPayloadBytes += payload;
            chunkPairs.push_back(end);
            ++end;
        }

        internal::BuildChunkPairData(store, *shells, *pairList, chunkPairs);

        for (const std::size_t pairIndex : chunkPairs)
        {
            const internal::MdPairData& pair = store[pairIndex];
            const std::size_t braAtom = pairList->shells[pairList->pairs[pairIndex].i].atomIndex;
            const std::size_t ketAtom = pairList->shells[pairList->pairs[pairIndex].j].atomIndex;

            // The pair's own coordinates: the bra atom's axes, then the ket
            // atom's - three only when both shells sit on one atom.
            coordinates.clear();

            for (int axis = 0; axis < 3; ++axis)
            {
                coordinates.push_back(3 * braAtom + static_cast<std::size_t>(axis));
            }

            if (ketAtom != braAtom)
            {
                for (int axis = 0; axis < 3; ++axis)
                {
                    coordinates.push_back(3 * ketAtom + static_cast<std::size_t>(axis));
                }
            }

            value.assign(pair.nFuncs, 0.0);
            derivative.assign(pair.nFuncs, 0.0);
            block.assign(pair.nFuncs, 0.0);
            derivatives.assign(internal::MdDerivativeBlockCount(pair, 1, coordinates.size()), 0.0);

            internal::BuildOverlapPair(pair, block.data());
            AccumulateBlockMaxima(value, block);
            internal::BuildKineticPair(pair, block.data());
            AccumulateBlockMaxima(value, block);
            internal::BuildNuclearPair(pair, charges, centers, block.data());
            AccumulateBlockMaxima(value, block);

            auto overlap = internal::BuildOverlapPairDerivative(
                pair, braAtom, ketAtom, 1, coordinates, derivatives, scratch);

            if (!overlap.has_value())
            {
                return std::unexpected(overlap.error());
            }

            // The builders write one tuple's (nFuncsA x nFuncsB) block per
            // requested coordinate, so an element's derivative is the element's
            // offset inside each tuple's block.
            for (std::size_t tuple = 0; tuple < coordinates.size(); ++tuple)
            {
                AccumulateBlockMaxima(
                    derivative,
                    std::span<const double>(derivatives).subspan(tuple * pair.nFuncs, pair.nFuncs));
            }

            auto kinetic = internal::BuildKineticPairDerivative(
                pair, braAtom, ketAtom, 1, coordinates, derivatives, scratch);

            if (!kinetic.has_value())
            {
                return std::unexpected(kinetic.error());
            }

            for (std::size_t tuple = 0; tuple < coordinates.size(); ++tuple)
            {
                AccumulateBlockMaxima(
                    derivative,
                    std::span<const double>(derivatives).subspan(tuple * pair.nFuncs, pair.nFuncs));
            }

            auto nuclear = internal::BuildNuclearPairDerivative(
                pair, braAtom, ketAtom, charges, centers, 1, coordinates, derivatives, scratch);

            if (!nuclear.has_value())
            {
                return std::unexpected(nuclear.error());
            }

            for (std::size_t tuple = 0; tuple < coordinates.size(); ++tuple)
            {
                AccumulateBlockMaxima(
                    derivative,
                    std::span<const double>(derivatives).subspan(tuple * pair.nFuncs, pair.nFuncs));
            }

            PairDerivativeBounds pairBound;
            pairBound.nFuncs = pair.nFuncs;
            pairBound.elements.resize(pair.nFuncs);

            for (std::size_t element = 0; element < pair.nFuncs; ++element)
            {
                pairBound.elements[element] =
                    DerivativeAwareBound{value[element], derivative[element]};
            }

            bounds[pairIndex] = std::move(pairBound);
        }

        internal::ReleaseChunkPairData(store, chunkPairs);

        start = end;
    }

    return bounds;
}

namespace {

/// The radial finite-difference step (Bohr) of a pair bound whose derivative
/// the tier cannot reach: O(h^2) truncation against an O(eps Q / h)
/// cancellation error, near 1e-13 of a bound of O(1) at this step.
constexpr double kPairBoundRadialStep = 1.0e-4;

/// The factor the radial difference carries so its truncation cannot put the
/// bound under the derivative it bounds.
constexpr double kPairBoundRadialSafety = 1.0e-6;

/// The factor the measured curvature carries: the second central difference's
/// truncation is O(h^2) and its cancellation O(eps Q / h^2), both small beside
/// the curvature it measures at the radial step above, and the factor keeps
/// the measured value from landing under the curvature it bounds.
constexpr double kPairBoundCurvatureSafety = 1.0e-3;

/// The pair's diagonal quartet with the shells of one atom displaced along the
/// pair's separation. A quartet's value depends on its shells' centres and
/// exponents alone, so this is the same pair at another separation, reached
/// without rebuilding the molecule.
/// \param quartet The pair's diagonal quartet.
/// \param atom The atom whose shells are displaced.
/// \param direction The unit direction of the pair's separation.
/// \param delta The displacement (Bohr).
/// \param storage The displaced shells; must outlive the result.
/// \returns The displaced quartet.
internal::MdEriDerivativeQuartet ShiftedQuartet(const internal::MdEriDerivativeQuartet& quartet,
                                                std::size_t atom,
                                                const std::array<double, 3>& direction,
                                                double delta,
                                                std::array<internal::MdShellInput, 4>& storage) {
    for (std::size_t slot = 0; slot < 4; ++slot)
    {
        storage[slot] = *quartet.shells[slot];

        if (quartet.atoms[slot] == atom)
        {
            storage[slot].cx += delta * direction[0];
            storage[slot].cy += delta * direction[1];
            storage[slot].cz += delta * direction[2];
        }
    }

    internal::MdEriDerivativeQuartet shifted;
    shifted.atoms = quartet.atoms;

    for (std::size_t slot = 0; slot < 4; ++slot)
    {
        shifted.shells[slot] = &storage[slot];
    }

    return shifted;
}

/// The largest diagonal element of one (ab|ab) block: the element the bound is
/// the square root of, at the offsets the engine's own block layout names.
/// \param block The block.
/// \param nBra The first shell's function count.
/// \param nKet The second shell's function count.
/// \returns The largest diagonal element.
double LargestDiagonal(std::span<const double> block, std::size_t nBra, std::size_t nKet) {
    double largest = 0.0;

    for (std::size_t fa = 0; fa < nBra; ++fa)
    {
        for (std::size_t fb = 0; fb < nKet; ++fb)
        {
            const std::size_t diagonal = EriBlockIndex(fa, fb, fa, fb, nBra, nKet, nBra, nKet);
            largest = std::max(largest, block[diagonal]);
        }
    }

    return largest;
}

/// The pair bound's own derivative and curvature, measured along the pair's
/// separation by central differences of the bound when the derivative tier
/// cannot reach the Hermite order. The bound depends on the pair's geometry
/// only through the two shells' separation, so its derivative along that
/// separation is the largest of the pair's centre-axis derivatives - each of
/// the others is this one times a direction cosine - and the second central
/// difference of the same one-dimensional curve is its curvature.
/// \param quartet The pair's diagonal quartet; its first two shells are the
/// pair's own bra and ket shells.
/// \param braAtom The atom carrying the bra shell.
/// \param value The bound Q at the pair's geometry.
/// \param nBra The bra shell's function count.
/// \param nKet The ket shell's function count.
/// \param elements The diagonal block's element count.
/// \param block Scratch for the value block.
/// \param scratch The derivative tier's scratch.
/// \returns The derivative and curvature columns.
// The quartet, the geometry and the block's shape are positional, in the
// bound builder's own order.
// NOLINTBEGIN(bugprone-easily-swappable-parameters)
inline std::pair<double, double> MeasuredBoundColumns(
    const internal::MdEriDerivativeQuartet& quartet,
    std::size_t braAtom,
    double value,
    std::size_t nBra,
    std::size_t nKet,
    std::size_t elements,
    std::vector<double>& block,
    internal::MdEriDerivativeScratch& scratch) {
    const internal::MdShellInput& braShell = *quartet.shells[0];
    const internal::MdShellInput& ketShell = *quartet.shells[1];
    const std::array<double, 3> separation = {
        ketShell.cx - braShell.cx, ketShell.cy - braShell.cy, ketShell.cz - braShell.cz};
    const double distance =
        std::sqrt(separation[0] * separation[0] + separation[1] * separation[1] +
                  separation[2] * separation[2]);
    // Two shells on distinct atoms at one point: every direction changes the
    // separation by its own step, so the differences below are zero there -
    // which is the derivative and the curvature.
    const std::array<double, 3> direction = {distance > 0.0 ? separation[0] / distance : 1.0,
                                             distance > 0.0 ? separation[1] / distance : 0.0,
                                             distance > 0.0 ? separation[2] / distance : 0.0};
    std::array<internal::MdShellInput, 4> storage;
    std::array<double, 2> shiftedDiagonal = {};
    const std::array<double, 2> deltas = {kPairBoundRadialStep, -kPairBoundRadialStep};

    for (std::size_t step = 0; step < deltas.size(); ++step)
    {
        const internal::MdEriDerivativeQuartet shifted =
            ShiftedQuartet(quartet, braAtom, direction, deltas[step], storage);
        block.assign(elements, 0.0);
        internal::BuildEriQuartetValue(shifted, 0, block, scratch);
        shiftedDiagonal[step] = LargestDiagonal(block, nBra, nKet);
    }

    const double plus = std::sqrt(shiftedDiagonal[0]);
    const double minus = std::sqrt(shiftedDiagonal[1]);
    const double derivative =
        std::abs(plus - minus) / (2.0 * kPairBoundRadialStep) * (1.0 + kPairBoundRadialSafety);
    const double curvature = std::abs(plus - 2.0 * value + minus) /
                             (kPairBoundRadialStep * kPairBoundRadialStep) *
                             (1.0 + kPairBoundCurvatureSafety);
    return {derivative, curvature};
}

// NOLINTEND(bugprone-easily-swappable-parameters)

} // namespace

namespace {

qcx::Result<std::vector<TwoElectronPairBound>> ComputeTwoElectronPairBoundsImpl(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    bool withCurvature) {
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

    const std::size_t nPairs = pairList->pairs.size();
    std::vector<TwoElectronPairBound> bounds(nPairs);

    if (nPairs == 0)
    {
        return bounds;
    }

    auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    std::vector<std::size_t> coordinates;
    std::vector<std::size_t> tupleCoordinates;
    std::vector<double> block;
    std::vector<double> derivatives;
    std::vector<double> secondDerivatives;
    internal::MdEriDerivativeScratch scratch;

    for (std::size_t pairIndex = 0; pairIndex < nPairs; ++pairIndex)
    {
        const ShellPairIndex& pair = pairList->pairs[pairIndex];
        const std::size_t braAtom = pairList->shells[pair.i].atomIndex;
        const std::size_t ketAtom = pairList->shells[pair.j].atomIndex;
        const int pairAngular =
            pairList->shells[pair.i].angularMomentum + pairList->shells[pair.j].angularMomentum;

        // A pair whose shells add past kMaxShellL has a diagonal block reaching
        // Hermite order 2 (l_i + l_j), past the 2 kMaxShellL the kernel table
        // covers: this build can produce neither the block nor its derivatives,
        // so the pair carries no bound at any order and every quartet that
        // touches it stays. A finite stand-in would be a number nothing
        // derives, and a dropped quartet is a gradient that is smoothly wrong.
        if (pairAngular > internal::kMaxShellL)
        {
            bounds[pairIndex] = TwoElectronPairBound{std::numeric_limits<double>::infinity(),
                                                     std::numeric_limits<double>::infinity(),
                                                     std::numeric_limits<double>::infinity()};
            continue;
        }

        const std::array<std::size_t, 4> indices = {pair.i, pair.j, pair.i, pair.j};
        internal::MdEriDerivativeQuartet quartet;

        for (int slot = 0; slot < 4; ++slot)
        {
            const std::size_t index = indices[static_cast<std::size_t>(slot)];
            quartet.shells[static_cast<std::size_t>(slot)] = &(*shells)[index];
            quartet.atoms[static_cast<std::size_t>(slot)] = pairList->shells[index].atomIndex;
        }

        coordinates.clear();

        for (int axis = 0; axis < 3; ++axis)
        {
            coordinates.push_back(3 * braAtom + static_cast<std::size_t>(axis));
        }

        if (ketAtom != braAtom)
        {
            for (int axis = 0; axis < 3; ++axis)
            {
                coordinates.push_back(3 * ketAtom + static_cast<std::size_t>(axis));
            }
        }

        const std::size_t nBra = internal::EriShellFunctions(*quartet.shells[0]);
        const std::size_t nKet = internal::EriShellFunctions(*quartet.shells[1]);
        const std::size_t elements = nBra * nKet * nBra * nKet;

        block.assign(elements, 0.0);
        internal::BuildEriQuartetValue(quartet, 0, block, scratch);
        const double largestDiagonal = LargestDiagonal(block, nBra, nKet);

        TwoElectronPairBound bound;
        bound.value = std::sqrt(largestDiagonal);

        // A zero Schwarz numerator is an exactly zero block: every diagonal
        // element of a real Gaussian pair's own block is a self-repulsion, so
        // the block vanishing is the pair contributing nothing at any order -
        // and the divisions below have no denominator.
        if (largestDiagonal > 0.0)
        {
            if (ketAtom == braAtom)
            {
                // Both shells sit on one atom, so that atom's movement is a
                // rigid translation of the pair and the bound does not move
                // with it: the derivative and the curvature are zero, exactly.
                bound.derivative = 0.0;
                bound.curvature = 0.0;
            } else if (2 * pairAngular + 2 <= 2 * internal::kMaxShellL)
            {
                derivatives.assign(
                    internal::MdEriDerivativeBlockCount(quartet, 1, coordinates.size()), 0.0);
                auto built = internal::BuildEriQuartetDerivative(
                    quartet, 1, coordinates, derivatives, scratch, molecule.AtomCount());

                if (!built.has_value())
                {
                    return std::unexpected(built.error());
                }

                // The bound's own derivative: m is the largest of the diagonal
                // elements, so |dm/dX| is at most the largest |dq/dX| over
                // them, and dQ_ab/dX is that over 2 sqrt(m). The pair's block
                // depends on its two centres through their separation alone, so
                // the ket atom's coordinates carry the bra's derivative with
                // the opposite sign and the largest over the pair's
                // coordinates is the one number that bounds every centre the
                // pair carries.
                double largestDerivative = 0.0;

                for (std::size_t tuple = 0; tuple < coordinates.size(); ++tuple)
                {
                    const std::span<const double> tupleBlock =
                        std::span<const double>(derivatives).subspan(tuple * elements, elements);

                    for (std::size_t fa = 0; fa < nBra; ++fa)
                    {
                        for (std::size_t fb = 0; fb < nKet; ++fb)
                        {
                            const std::size_t diagonal = ((fb * nBra + fa) * nKet + fb) * nBra + fa;
                            largestDerivative =
                                std::max(largestDerivative, std::abs(tupleBlock[diagonal]));
                        }
                    }
                }

                bound.derivative = largestDerivative / (2.0 * bound.value);

                if (!withCurvature)
                {
                    bound.curvature = std::numeric_limits<double>::infinity();
                    bounds[pairIndex] = bound;
                    continue;
                }

                if (2 * pairAngular + 4 <= 2 * internal::kMaxShellL)
                {
                    // The bound's own curvature, by the quotient rule on
                    // Q_ab = sqrt(m): |d2Q/dX dY| is at most
                    // |d2m/dX dY| / (2 sqrt(m)) + |dm/dX| |dm/dY| / (4 m^(3/2)),
                    // and m is the largest of the diagonal elements, so
                    // |d2m/dX dY| is at most the largest |d2q/dX dY| over
                    // them and the second term is bounded by
                    // (dQ/dX)(dQ/dY) / Q.
                    tupleCoordinates.clear();

                    for (std::size_t first = 0; first < coordinates.size(); ++first)
                    {
                        for (std::size_t second = first; second < coordinates.size(); ++second)
                        {
                            tupleCoordinates.push_back(coordinates[first]);
                            tupleCoordinates.push_back(coordinates[second]);
                        }
                    }

                    secondDerivatives.assign(
                        internal::MdEriDerivativeBlockCount(quartet, 2, tupleCoordinates.size()),
                        0.0);
                    auto builtSecond = internal::BuildEriQuartetDerivative(quartet,
                                                                           2,
                                                                           tupleCoordinates,
                                                                           secondDerivatives,
                                                                           scratch,
                                                                           molecule.AtomCount());

                    if (!builtSecond.has_value())
                    {
                        return std::unexpected(builtSecond.error());
                    }

                    double largestSecond = 0.0;
                    const std::size_t tupleCount = tupleCoordinates.size() / 2;

                    for (std::size_t tuple = 0; tuple < tupleCount; ++tuple)
                    {
                        const std::span<const double> tupleBlock =
                            std::span<const double>(secondDerivatives)
                                .subspan(tuple * elements, elements);

                        for (std::size_t fa = 0; fa < nBra; ++fa)
                        {
                            for (std::size_t fb = 0; fb < nKet; ++fb)
                            {
                                const std::size_t diagonal =
                                    ((fb * nBra + fa) * nKet + fb) * nBra + fa;
                                largestSecond =
                                    std::max(largestSecond, std::abs(tupleBlock[diagonal]));
                            }
                        }
                    }

                    bound.curvature = largestSecond / (2.0 * bound.value) +
                                      bound.derivative * bound.derivative / bound.value;
                } else
                {
                    bound.curvature =
                        MeasuredBoundColumns(
                            quartet, braAtom, bound.value, nBra, nKet, elements, block, scratch)
                            .second;
                }
            } else
            {
                // The tier's derivative of this pair's diagonal quartet would
                // reach Hermite order 2 (l_i + l_j) + 2, past the table, so the
                // bound's derivative is measured instead; its curvature reaches
                // order 2 (l_i + l_j) + 4 and is measured from the same two
                // displaced evaluations.
                const auto measured = MeasuredBoundColumns(
                    quartet, braAtom, bound.value, nBra, nKet, elements, block, scratch);
                bound.derivative = measured.first;
                bound.curvature = measured.second;
            }
        }

        if (!withCurvature)
        {
            bound.curvature = std::numeric_limits<double>::infinity();
        }

        bounds[pairIndex] = bound;
    }

    return bounds;
}

} // namespace

qcx::Result<std::vector<TwoElectronPairBound>> ComputeTwoElectronPairBounds(
    const qcx::molecule::Molecule& molecule, const qcx::basisset::BasisSet& basisSet) {
    return ComputeTwoElectronPairBoundsImpl(molecule, basisSet, false);
}

qcx::Result<std::vector<TwoElectronPairBound>> ComputeTwoElectronPairBoundsWithCurvature(
    const qcx::molecule::Molecule& molecule, const qcx::basisset::BasisSet& basisSet) {
    return ComputeTwoElectronPairBoundsImpl(molecule, basisSet, true);
}

namespace {

qcx::Result<std::vector<PairDensityNormBounds>> ComputePairDensityNormBoundsImpl(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    int maxOrder) {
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
                            "integrals: shell angular momentum exceeds kMaxEngineL of this build"));
        }
    }

    const std::size_t nPairs = pairList->pairs.size();
    std::vector<PairDensityNormBounds> bounds(nPairs);

    if (nPairs == 0)
    {
        return bounds;
    }

    auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    internal::MdEriDerivativeScratch scratch;

    for (std::size_t pairIndex = 0; pairIndex < nPairs; ++pairIndex)
    {
        const ShellPairIndex& pair = pairList->pairs[pairIndex];
        internal::MdEriDerivativeQuartet quartet;
        quartet.shells = {
            &(*shells)[pair.i], &(*shells)[pair.j], &(*shells)[pair.i], &(*shells)[pair.j]};
        quartet.atoms = {pairList->shells[pair.i].atomIndex,
                         pairList->shells[pair.j].atomIndex,
                         pairList->shells[pair.i].atomIndex,
                         pairList->shells[pair.j].atomIndex};
        auto evaluated = internal::EvaluatePairDensityNormBounds(quartet, maxOrder, scratch);

        if (!evaluated.has_value())
        {
            return std::unexpected(evaluated.error());
        }

        bounds[pairIndex] = *evaluated;
    }

    return bounds;
}

} // namespace

qcx::Result<std::vector<PairDensityNormBounds>> ComputePairDensityNormBounds(
    const qcx::molecule::Molecule& molecule, const qcx::basisset::BasisSet& basisSet) {
    return ComputePairDensityNormBoundsImpl(molecule, basisSet, 1);
}

qcx::Result<std::vector<PairDensityNormBounds>> ComputePairDensityNormBoundsWithSecondDerivative(
    const qcx::molecule::Molecule& molecule, const qcx::basisset::BasisSet& basisSet) {
    return ComputePairDensityNormBoundsImpl(molecule, basisSet, 2);
}

DerivativeScreenThresholds DerivativeScreenThresholdsForPreset(AccuracyPreset accuracy) noexcept {
    const double threshold = SchwarzThreshold(accuracy) / (1.0 + internal::kNeighborListSlack);
    return DerivativeScreenThresholds{threshold, threshold, threshold};
}

} // namespace qcx::integrals
