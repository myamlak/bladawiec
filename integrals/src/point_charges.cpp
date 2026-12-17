// External electrostatic sources: the batched point-charge builder, the
// uniform-field matrix, and their analytic derivatives (point_charges.hpp).
//
// The point-charge matrix is the nuclear-attraction kernel with the nuclei
// replaced by the charges [McMurchie1978] [Helgaker2000]; the derivatives are
// the derivative tier's nuclear-attraction walk with the charges appended as
// operator centers that carry no shell, so a charge coordinate enters through
// the operator-center raise alone and a basis-center coordinate through the
// raised E tables. The field's derivative is the overlap derivative's walk
// with the dipole kernel in place of the overlap selector.

#include "qcx/integrals/point_charges.hpp"

#include "internal/md_batch.hpp"
#include "internal/md_derivative.hpp"
#include "internal/md_one_electron.hpp"
#include "internal/shells_flat.hpp"
#include "qcx/backend/cpu_backend.hpp"
#include "qcx/integrals/one_electron.hpp"
#include "qcx/integrals/refusals.hpp"
#include "qcx/integrals/shell_pairs.hpp"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numbers>
#include <string>
#include <utility>

namespace qcx::integrals {
namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

qcx::Error Refusal(std::string_view id, const std::string& message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument, std::string(id) + ": " + message};
}

qcx::Result<void> CheckKernel(const PointChargeOptions& options) {
    if (options.kernel == PointChargeKernel::kErfcAttenuated)
    {
        return std::unexpected(qcx::Refuse(
            refusal::kPointChargeKernelErfc,
            std::string(refusal::kPointChargeKernelErfc.id) +
                ": the erfc-attenuated (Ewald real-space) kernel is named but not built; it is "
                "owned by the Phase 8 cluster embedding"));
    }

    if (options.chargeBatch == 0)
    {
        return std::unexpected(Refusal(kRefusalPointChargeSetInvalid,
                                       "the charge batch must be positive; the request states 0"));
    }

    return {};
}

std::size_t NextPairChunk(const qcx::molecule::Molecule& molecule,
                          const qcx::basisset::BasisSet& basisSet,
                          const ShellPairList& pairList,
                          std::size_t start,
                          std::vector<std::size_t>& chunkPairs) {
    chunkPairs.clear();
    std::size_t chunkPayloadBytes = 0;
    std::size_t end = start;

    while (end < pairList.pairs.size())
    {
        const std::size_t payload =
            internal::ChunkPairPayloadBytes(molecule, basisSet, pairList, end);

        if (end > start && chunkPayloadBytes + payload > internal::kPairChunkBytes)
        {
            break;
        }

        chunkPayloadBytes += payload;
        chunkPairs.push_back(end);
        ++end;
    }

    return end;
}

double ContractBlock(const CpuTensor2& density,
                     const internal::MdPairData& pair,
                     std::size_t offsetA,
                     std::size_t offsetB,
                     const double* block) {
    const bool diagonal = offsetA == offsetB;
    double sum = 0.0;

    for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
    {
        for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
        {
            double weight = density(offsetA + fa, offsetB + fb);

            if (!diagonal)
            {
                weight += density(offsetB + fb, offsetA + fa);
            }

            sum += weight * block[fa * pair.nFuncsB + fb];
        }
    }

    return sum;
}

/// The pair walk's shared set-up: pair list, flattened shells and the
/// geometry-only store.
struct PairWalk {
    ShellPairList pairList;
    std::vector<internal::MdShellInput> shells;
    std::vector<internal::MdPairData> store;
};

qcx::Result<PairWalk> PreparePairWalk(const qcx::molecule::Molecule& molecule,
                                      const qcx::basisset::BasisSet& basisSet) {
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

    PairWalk walk;
    walk.pairList = std::move(*pairList);
    walk.shells = std::move(*shells);
    walk.store.resize(walk.pairList.pairs.size());
    internal::FillPairGeometry(walk.store, walk.shells, walk.pairList);
    return walk;
}

qcx::Result<void> CheckDensity(const CpuTensor2& density, std::size_t n) {
    if (density.Shape()[0] != n || density.Shape()[1] != n)
    {
        return std::unexpected(
            qcx::Error{qcx::ErrorCode::kInvalidArgument,
                       "the density matrix is not nBasis x nBasis for this basis set"});
    }

    return {};
}

bool AnySmeared(std::span<const double> exponents) {
    return std::any_of(exponents.begin(), exponents.end(), [](double e) { return e > 0.0; });
}

void Mix(std::uint64_t& hash, std::uint64_t word) {
    for (int byte = 0; byte < 8; ++byte)
    {
        hash ^= (word >> (8 * byte)) & 0xffU;
        hash *= 0x100000001b3ULL;
    }
}

} // namespace

qcx::Result<PointChargeSet> PointChargeSet::Create(std::vector<std::array<double, 3>> positionsBohr,
                                                   std::vector<double> charges,
                                                   std::vector<double> gaussianExponents) {
    if (positionsBohr.size() != charges.size())
    {
        return std::unexpected(Refusal(kRefusalPointChargeSetInvalid,
                                       std::to_string(positionsBohr.size()) + " positions for " +
                                           std::to_string(charges.size()) + " charges"));
    }

    if (gaussianExponents.empty())
    {
        gaussianExponents.assign(charges.size(), 0.0);
    }

    if (gaussianExponents.size() != charges.size())
    {
        return std::unexpected(Refusal(kRefusalPointChargeSetInvalid,
                                       std::to_string(gaussianExponents.size()) +
                                           " exponents for " + std::to_string(charges.size()) +
                                           " charges"));
    }

    for (std::size_t k = 0; k < charges.size(); ++k)
    {
        const auto& r = positionsBohr[k];

        if (!std::isfinite(r[0]) || !std::isfinite(r[1]) || !std::isfinite(r[2]) ||
            !std::isfinite(charges[k]))
        {
            return std::unexpected(
                Refusal(kRefusalPointChargeSetInvalid,
                        "charge " + std::to_string(k) + " has a non-finite position or charge"));
        }

        if (!std::isfinite(gaussianExponents[k]) || gaussianExponents[k] < 0.0)
        {
            return std::unexpected(Refusal(kRefusalPointChargeSetInvalid,
                                           "charge " + std::to_string(k) +
                                               " has a negative or non-finite Gaussian exponent"));
        }
    }

    PointChargeSet set;
    set._positions = std::move(positionsBohr);
    set._charges = std::move(charges);
    set._exponents = std::move(gaussianExponents);
    return set;
}

PointChargeSet PointChargeSet::WithPosition(std::size_t index,
                                            const std::array<double, 3>& positionBohr) const {
    PointChargeSet moved = *this;
    moved._positions[index] = positionBohr;
    return moved;
}

std::uint64_t PointChargeSet::Digest() const noexcept {
    std::uint64_t hash = 0xcbf29ce484222325ULL;
    Mix(hash, static_cast<std::uint64_t>(_charges.size()));

    for (std::size_t k = 0; k < _charges.size(); ++k)
    {
        for (int axis = 0; axis < 3; ++axis)
        {
            Mix(hash, std::bit_cast<std::uint64_t>(_positions[k][static_cast<std::size_t>(axis)]));
        }

        Mix(hash, std::bit_cast<std::uint64_t>(_charges[k]));
        Mix(hash, std::bit_cast<std::uint64_t>(_exponents[k]));
    }

    return hash;
}

qcx::Result<CpuTensor2> BuildPointChargeMatrix(const qcx::molecule::Molecule& molecule,
                                               const qcx::basisset::BasisSet& basisSet,
                                               const PointChargeSet& charges,
                                               const PointChargeOptions& options,
                                               PointChargeCounters* countersOut) {
    auto kernel = CheckKernel(options);

    if (!kernel.has_value())
    {
        return std::unexpected(kernel.error());
    }

    auto walk = PreparePairWalk(molecule, basisSet);

    if (!walk.has_value())
    {
        return std::unexpected(walk.error());
    }

    const std::size_t n = walk->pairList.functionCount;
    auto matrix = CpuTensor2::Create({n, n});

    if (!matrix.has_value())
    {
        return std::unexpected(matrix.error());
    }

    for (std::size_t row = 0; row < n; ++row)
    {
        for (std::size_t column = 0; column < n; ++column)
        {
            (*matrix)(row, column) = 0.0;
        }
    }

    // The batches: contiguous slices of the set, each its own source list for
    // the early-summation kernel. The exponent list is passed only when a
    // charge is smeared, so an all-point set runs the point arithmetic.
    const std::size_t count = charges.Count();
    const std::size_t batchSize = std::max<std::size_t>(1, std::min(options.chargeBatch, count));
    const std::size_t batchCount = count == 0 ? 0 : (count + batchSize - 1) / batchSize;
    const bool smeared = AnySmeared(charges.GaussianExponents());
    std::vector<std::vector<double>> batchCharges(batchCount);
    std::vector<std::vector<Eigen::Vector3d>> batchCenters(batchCount);
    std::vector<std::vector<double>> batchExponents(batchCount);

    for (std::size_t k = 0; k < count; ++k)
    {
        const std::size_t b = k / batchSize;
        const auto& r = charges.PositionsBohr()[k];
        batchCharges[b].push_back(charges.Charges()[k]);
        batchCenters[b].emplace_back(r[0], r[1], r[2]);
        batchExponents[b].push_back(charges.GaussianExponents()[k]);
    }

    PointChargeCounters counters;
    qcx::backend::Backend<qcx::backend::CpuTag> backend;
    std::vector<std::size_t> chunkPairs;
    const std::size_t nPairs = walk->pairList.pairs.size();

    for (std::size_t start = 0; start < nPairs;)
    {
        const std::size_t end =
            NextPairChunk(molecule, basisSet, walk->pairList, start, chunkPairs);
        internal::BuildChunkPairData(walk->store, walk->shells, walk->pairList, chunkPairs);

        backend.ParallelForDynamic(chunkPairs.size(), [&](std::size_t slot) {
            const std::size_t pairIdx = chunkPairs[slot];
            const ShellPairIndex& pairIndex = walk->pairList.pairs[pairIdx];
            const internal::MdPairData& pair = walk->store[pairIdx];
            const std::size_t oI = walk->pairList.shells[pairIndex.i].functionOffset;
            const std::size_t oJ = walk->pairList.shells[pairIndex.j].functionOffset;
            std::vector<double> block(pair.nFuncs, 0.0);
            std::vector<double> batchBlock(pair.nFuncs);

            for (std::size_t b = 0; b < batchCount; ++b)
            {
                double* target = b == 0 ? block.data() : batchBlock.data();
                internal::BuildNuclearPair(pair,
                                           batchCharges[b],
                                           batchCenters[b],
                                           target,
                                           smeared ? &batchExponents[b] : nullptr);

                if (b > 0)
                {
                    for (std::size_t f = 0; f < pair.nFuncs; ++f)
                    {
                        block[f] += batchBlock[f];
                    }
                }
            }

            for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
            {
                for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                {
                    const double value = block[fa * pair.nFuncsB + fb];
                    (*matrix)(oI + fa, oJ + fb) = value;
                    (*matrix)(oJ + fb, oI + fa) = value;
                }
            }
        });

        for (const std::size_t pairIdx : chunkPairs)
        {
            ++counters.shellPairs;
            counters.primitivePairs += walk->store[pairIdx].primPairs.size();
            counters.exactChargeEvaluations += walk->store[pairIdx].primPairs.size() * count;
            counters.boysBatches += batchCount;
        }

        internal::ReleaseChunkPairData(walk->store, chunkPairs);
        start = end;
    }

    if (countersOut != nullptr)
    {
        *countersOut = counters;
    }

    matrix->MarkHostDirty();
    return std::move(*matrix);
}

qcx::Result<PointChargeGradient> ComputePointChargeGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const PointChargeSet& charges,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density,
    const PointChargeOptions& options) {
    auto kernel = CheckKernel(options);

    if (!kernel.has_value())
    {
        return std::unexpected(kernel.error());
    }

    auto walk = PreparePairWalk(molecule, basisSet);

    if (!walk.has_value())
    {
        return std::unexpected(walk.error());
    }

    auto checked = CheckDensity(density, walk->pairList.functionCount);

    if (!checked.has_value())
    {
        return std::unexpected(checked.error());
    }

    // The extended source list: the atoms first, with zero charge, so an atom
    // index is a basis-center coordinate whose operator term vanishes, then
    // the external charges, whose coordinates are operator-center ones.
    const std::size_t nAtoms = molecule.AtomCount();
    const std::size_t count = charges.Count();
    std::vector<double> sourceCharges(nAtoms, 0.0);
    std::vector<Eigen::Vector3d> sourceCenters = internal::AtomPositions(molecule);
    std::vector<double> sourceExponents(nAtoms, 0.0);
    std::vector<double> ownCharges;
    std::vector<Eigen::Vector3d> ownCenters;

    for (std::size_t k = 0; k < count; ++k)
    {
        const auto& r = charges.PositionsBohr()[k];
        sourceCharges.push_back(charges.Charges()[k]);
        sourceCenters.emplace_back(r[0], r[1], r[2]);
        sourceExponents.push_back(charges.GaussianExponents()[k]);
        ownCharges.push_back(charges.Charges()[k]);
        ownCenters.emplace_back(r[0], r[1], r[2]);
    }

    const bool smeared = AnySmeared(charges.GaussianExponents());
    const std::vector<double> ownExponents(sourceExponents.begin() + static_cast<long>(nAtoms),
                                           sourceExponents.end());

    PointChargeGradient result;
    result.nuclearGradient = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * nAtoms));
    result.chargeGradient = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * count));

    internal::MdDerivativeScratch scratch;
    std::vector<std::size_t> chunkPairs;
    std::vector<std::size_t> coordinates;
    std::vector<double> blocks;
    std::vector<double> values;
    const std::size_t nPairs = walk->pairList.pairs.size();

    for (std::size_t start = 0; start < nPairs;)
    {
        const std::size_t end =
            NextPairChunk(molecule, basisSet, walk->pairList, start, chunkPairs);
        internal::BuildChunkPairData(walk->store, walk->shells, walk->pairList, chunkPairs);

        for (const std::size_t pairIdx : chunkPairs)
        {
            const ShellPairIndex& index = walk->pairList.pairs[pairIdx];
            const internal::MdPairData& pair = walk->store[pairIdx];
            const std::size_t offsetA = walk->pairList.shells[index.i].functionOffset;
            const std::size_t offsetB = walk->pairList.shells[index.j].functionOffset;
            const std::size_t braAtom = walk->pairList.shells[index.i].atomIndex;
            const std::size_t ketAtom = walk->pairList.shells[index.j].atomIndex;

            values.assign(pair.nFuncs, 0.0);

            if (count > 0)
            {
                internal::BuildNuclearPair(
                    pair, ownCharges, ownCenters, values.data(), smeared ? &ownExponents : nullptr);
                result.contraction += ContractBlock(density, pair, offsetA, offsetB, values.data());
            }

            coordinates.clear();

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                coordinates.push_back(3 * braAtom + axis);
            }

            if (ketAtom != braAtom)
            {
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    coordinates.push_back(3 * ketAtom + axis);
                }
            }

            for (std::size_t flat = 3 * nAtoms; flat < 3 * (nAtoms + count); ++flat)
            {
                coordinates.push_back(flat);
            }

            blocks.assign(coordinates.size() * pair.nFuncs, 0.0);
            auto derivative =
                internal::BuildNuclearPairDerivative(pair,
                                                     braAtom,
                                                     ketAtom,
                                                     sourceCharges,
                                                     sourceCenters,
                                                     1,
                                                     coordinates,
                                                     blocks,
                                                     scratch,
                                                     smeared ? &sourceExponents : nullptr);

            if (!derivative.has_value())
            {
                return std::unexpected(derivative.error());
            }

            for (std::size_t tuple = 0; tuple < coordinates.size(); ++tuple)
            {
                const double value = ContractBlock(
                    density, pair, offsetA, offsetB, blocks.data() + tuple * pair.nFuncs);
                const std::size_t flat = coordinates[tuple];

                if (flat < 3 * nAtoms)
                {
                    result.nuclearGradient(static_cast<Eigen::Index>(flat)) += value;
                } else
                {
                    result.chargeGradient(static_cast<Eigen::Index>(flat - 3 * nAtoms)) += value;
                }
            }
        }

        internal::ReleaseChunkPairData(walk->store, chunkPairs);
        start = end;
    }

    return result;
}

qcx::Result<PointChargeNuclearInteraction> ComputePointChargeNuclearInteraction(
    const qcx::molecule::Molecule& molecule, const PointChargeSet& charges) {
    const std::size_t nAtoms = molecule.AtomCount();
    const std::size_t count = charges.Count();
    const auto& coordinates = molecule.CoordinatesBohr();
    PointChargeNuclearInteraction result;
    result.nuclearGradient = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * nAtoms));
    result.chargeGradient = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * count));

    for (std::size_t atom = 0; atom < nAtoms; ++atom)
    {
        const double z = static_cast<double>(molecule.Atoms()[atom].atomicNumber);

        for (std::size_t k = 0; k < count; ++k)
        {
            const auto& c = charges.PositionsBohr()[k];
            const double q = charges.Charges()[k];
            const double zeta = charges.GaussianExponents()[k];
            const std::array<double, 3> d = {coordinates(atom, 0) - c[0],
                                             coordinates(atom, 1) - c[1],
                                             coordinates(atom, 2) - c[2]};
            const double r = std::sqrt(d[0] * d[0] + d[1] * d[1] + d[2] * d[2]);
            double g = 0.0;
            double dgOverR = 0.0; // g'(r) / r

            if (zeta > 0.0)
            {
                const double a = std::sqrt(zeta);

                if (r == 0.0)
                {
                    g = 2.0 * a / std::sqrt(std::numbers::pi);
                } else
                {
                    g = std::erf(a * r) / r;
                    dgOverR =
                        (2.0 * a / std::sqrt(std::numbers::pi) * std::exp(-zeta * r * r) - g) /
                        (r * r);
                }
            } else
            {
                if (r == 0.0)
                {
                    return std::unexpected(qcx::Error{
                        qcx::ErrorCode::kInvalidArgument,
                        "integrals: point charge " + std::to_string(k) + " sits on nucleus " +
                            std::to_string(atom) + "; the interaction is singular"});
                }

                g = 1.0 / r;
                dgOverR = -g / (r * r);
            }

            result.energy += z * q * g;

            for (std::size_t axis = 0; axis < 3; ++axis)
            {
                const double component = z * q * dgOverR * d[axis];
                result.nuclearGradient(static_cast<Eigen::Index>(3 * atom + axis)) += component;
                result.chargeGradient(static_cast<Eigen::Index>(3 * k + axis)) -= component;
            }
        }
    }

    return result;
}

qcx::Result<CpuTensor2> BuildUniformFieldMatrix(const qcx::molecule::Molecule& molecule,
                                                const qcx::basisset::BasisSet& basisSet,
                                                const UniformField& field) {
    auto dipole = BuildDipoleMatrix(molecule, basisSet, field.originBohr);

    if (!dipole.has_value())
    {
        return std::unexpected(dipole.error());
    }

    const std::size_t n = (*dipole)[0].Shape()[0];
    auto matrix = CpuTensor2::Create({n, n});

    if (!matrix.has_value())
    {
        return std::unexpected(matrix.error());
    }

    for (std::size_t row = 0; row < n; ++row)
    {
        for (std::size_t column = 0; column < n; ++column)
        {
            (*matrix)(row, column) = field.fieldAu[0] * (*dipole)[0](row, column) +
                                     field.fieldAu[1] * (*dipole)[1](row, column) +
                                     field.fieldAu[2] * (*dipole)[2](row, column);
        }
    }

    matrix->MarkHostDirty();
    return std::move(*matrix);
}

double UniformFieldNuclearEnergy(const qcx::molecule::Molecule& molecule,
                                 const UniformField& field) {
    const auto& coordinates = molecule.CoordinatesBohr();
    double energy = 0.0;

    for (std::size_t atom = 0; atom < molecule.AtomCount(); ++atom)
    {
        const double z = static_cast<double>(molecule.Atoms()[atom].atomicNumber);

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            energy -= z * field.fieldAu[axis] * (coordinates(atom, axis) - field.originBohr[axis]);
        }
    }

    return energy;
}

qcx::Result<UniformFieldGradient> ComputeUniformFieldGradient(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const UniformField& field,
    const qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>& density) {
    auto walk = PreparePairWalk(molecule, basisSet);

    if (!walk.has_value())
    {
        return std::unexpected(walk.error());
    }

    auto checked = CheckDensity(density, walk->pairList.functionCount);

    if (!checked.has_value())
    {
        return std::unexpected(checked.error());
    }

    const std::size_t nAtoms = molecule.AtomCount();
    UniformFieldGradient result;
    result.electronicGradient = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * nAtoms));
    result.nuclearGradient = Eigen::VectorXd::Zero(static_cast<Eigen::Index>(3 * nAtoms));
    result.nuclearEnergy = UniformFieldNuclearEnergy(molecule, field);

    for (std::size_t atom = 0; atom < nAtoms; ++atom)
    {
        const double z = static_cast<double>(molecule.Atoms()[atom].atomicNumber);

        for (std::size_t axis = 0; axis < 3; ++axis)
        {
            result.nuclearGradient(static_cast<Eigen::Index>(3 * atom + axis)) =
                -z * field.fieldAu[axis];
        }
    }

    internal::MdDerivativeScratch scratch;
    std::vector<std::size_t> chunkPairs;
    std::vector<double> block;
    std::vector<double> kernel;
    const std::size_t nPairs = walk->pairList.pairs.size();

    for (std::size_t start = 0; start < nPairs;)
    {
        const std::size_t end =
            NextPairChunk(molecule, basisSet, walk->pairList, start, chunkPairs);
        internal::BuildChunkPairData(walk->store, walk->shells, walk->pairList, chunkPairs);

        for (const std::size_t pairIdx : chunkPairs)
        {
            const ShellPairIndex& index = walk->pairList.pairs[pairIdx];
            const internal::MdPairData& pair = walk->store[pairIdx];
            const std::size_t offsetA = walk->pairList.shells[index.i].functionOffset;
            const std::size_t offsetB = walk->pairList.shells[index.j].functionOffset;
            const std::size_t braAtom = walk->pairList.shells[index.i].atomIndex;
            const std::size_t ketAtom = walk->pairList.shells[index.j].atomIndex;
            const int l1 = pair.la + pair.lb;

            // The contraction itself: the dipole blocks, summed with the field.
            block.assign(pair.nFuncs, 0.0);
            std::vector<double> axisBlock(pair.nFuncs);

            for (int axis = 0; axis < 3; ++axis)
            {
                internal::BuildDipolePair(pair, axis, field.originBohr, axisBlock.data());

                for (std::size_t f = 0; f < pair.nFuncs; ++f)
                {
                    block[f] += field.fieldAu[static_cast<std::size_t>(axis)] * axisBlock[f];
                }
            }

            result.contraction += ContractBlock(density, pair, offsetA, offsetB, block.data());

            std::vector<std::size_t> owners{braAtom};

            if (ketAtom != braAtom)
            {
                owners.push_back(ketAtom);
            }

            for (const std::size_t atom : owners)
            {
                for (std::size_t axis = 0; axis < 3; ++axis)
                {
                    const std::size_t flat = 3 * atom + axis;
                    const std::array<internal::MdDerivativeCoordinate,
                                     internal::kMaxMdDerivativeOrder>
                        tuple = internal::DecodeTuple(std::span<const std::size_t>(&flat, 1), 1);
                    const auto terms = internal::DerivativeTermsOf(
                        std::span<const internal::MdDerivativeCoordinate>(tuple.data(), 1),
                        braAtom,
                        ketAtom,
                        false);

                    if (!terms.has_value())
                    {
                        return std::unexpected(terms.error());
                    }

                    block.assign(pair.nFuncs, 0.0);

                    for (std::size_t primIdx = 0; primIdx < pair.primPairs.size(); ++primIdx)
                    {
                        const internal::MdPrimPair& prim = pair.primPairs[primIdx];
                        const double pref =
                            std::pow(std::numbers::pi / prim.p, 1.5) * prim.prefactor;
                        const std::array<double, 3> shift = {prim.px - field.originBohr[0],
                                                             prim.py - field.originBohr[1],
                                                             prim.pz - field.originBohr[2]};

                        for (int termIndex = 0; termIndex < terms->count; ++termIndex)
                        {
                            const internal::MdDerivativeTerm& term =
                                terms->terms[static_cast<std::size_t>(termIndex)];
                            const int tierRaises = internal::TermTierRaises(term.raises);
                            internal::BuildDerivedPairTables(pair, prim, term.raises, scratch);
                            internal::FoldPairETable(pair.la,
                                                     pair.lb,
                                                     tierRaises,
                                                     scratch.derivedTables,
                                                     pair.isSphericalA,
                                                     pair.isSphericalB,
                                                     scratch.folded);
                            // The dipole kernel over the Hermite index:
                            // (r_d - O_d) Lambda_t integrates to (P_d - O_d) at
                            // t = 0 and to 1 at t = e_d (BuildDipolePair).
                            kernel.assign(
                                static_cast<std::size_t>(internal::Hermite3DCount(l1 + tierRaises)),
                                0.0);

                            for (int d = 0; d < 3; ++d)
                            {
                                const std::size_t slot = static_cast<std::size_t>(d);
                                kernel[0] += field.fieldAu[slot] * shift[slot];
                                const int unit = d == 0   ? internal::Hermite3DIndex(1, 0, 0)
                                                 : d == 1 ? internal::Hermite3DIndex(0, 1, 0)
                                                          : internal::Hermite3DIndex(0, 0, 1);
                                kernel[static_cast<std::size_t>(unit)] += field.fieldAu[slot];
                            }

                            internal::AccumulateFoldContraction(
                                pair, primIdx, scratch.folded, kernel, pref, block.data());
                        }
                    }

                    result.electronicGradient(static_cast<Eigen::Index>(flat)) +=
                        ContractBlock(density, pair, offsetA, offsetB, block.data());
                }
            }
        }

        internal::ReleaseChunkPairData(walk->store, chunkPairs);
        start = end;
    }

    return result;
}

} // namespace qcx::integrals
