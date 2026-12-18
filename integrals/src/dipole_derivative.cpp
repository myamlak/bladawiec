// The fixed-density dipole-derivative contraction: one canonical shell-pair
// walk per dipole axis through the derivative tier's raised Hermite tables.

#include "qcx/integrals/dipole_derivative.hpp"

#include "internal/footprint.hpp"
#include "internal/md_batch.hpp"
#include "internal/md_derivative.hpp"
#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/shell_pairs.hpp"

#include <array>
#include <cstddef>
#include <utility>
#include <vector>

namespace qcx::integrals {
namespace {

using CpuTensor2 = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>;

// The next pair-data chunk of a build-once walk: the same chunk cap and
// never-under rule the matrix builders use (one_electron.cpp).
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

} // namespace

qcx::Result<std::array<Eigen::VectorXd, 3>> ComputeDipoleDerivativeContraction(
    const qcx::molecule::Molecule& molecule,
    const qcx::basisset::BasisSet& basisSet,
    const CpuTensor2& density,
    const std::array<double, 3>& origin) {
    auto pairList = BuildShellPairs(molecule, basisSet);

    if (!pairList.has_value())
    {
        return std::unexpected(pairList.error());
    }

    const std::size_t numBasis = pairList->functionCount;

    if (density.Shape()[0] != numBasis || density.Shape()[1] != numBasis)
    {
        return std::unexpected(qcx::Error{
            qcx::ErrorCode::kInvalidArgument,
            "the dipole derivative's density must be " + std::to_string(numBasis) + " x " +
                std::to_string(numBasis) + ", not " + std::to_string(density.Shape()[0]) + " x " +
                std::to_string(density.Shape()[1])});
    }

    auto shells = internal::FlattenShells(molecule, basisSet, *pairList);

    if (!shells.has_value())
    {
        return std::unexpected(shells.error());
    }

    const std::size_t coordinateCount = 3 * molecule.AtomCount();
    std::array<Eigen::VectorXd, 3> contraction{
        Eigen::VectorXd::Zero(static_cast<Eigen::Index>(coordinateCount)),
        Eigen::VectorXd::Zero(static_cast<Eigen::Index>(coordinateCount)),
        Eigen::VectorXd::Zero(static_cast<Eigen::Index>(coordinateCount))};

    std::vector<internal::MdPairData> store(pairList->pairs.size());
    internal::FillPairGeometry(store, *shells, *pairList);
    internal::MdDerivativeScratch scratch;
    std::vector<std::size_t> chunkPairs;
    std::vector<std::size_t> coordinates;
    std::vector<double> blocks;

    for (std::size_t start = 0; start < pairList->pairs.size();)
    {
        const std::size_t end = NextPairChunk(molecule, basisSet, *pairList, start, chunkPairs);
        internal::BuildChunkPairData(store, *shells, *pairList, chunkPairs);

        for (const std::size_t pairIdx : chunkPairs)
        {
            const ShellPairIndex& pairIndex = pairList->pairs[pairIdx];
            const internal::MdPairData& pair = store[pairIdx];
            const std::size_t braAtom = pairList->shells[pairIndex.i].atomIndex;
            const std::size_t ketAtom = pairList->shells[pairIndex.j].atomIndex;
            const std::size_t oI = pairList->shells[pairIndex.i].functionOffset;
            const std::size_t oJ = pairList->shells[pairIndex.j].functionOffset;
            const bool diagonal = pairIndex.i == pairIndex.j;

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

            const std::size_t tupleCount = coordinates.size();

            for (int dipoleAxis = 0; dipoleAxis < 3; ++dipoleAxis)
            {
                blocks.assign(tupleCount * pair.nFuncs, 0.0);
                auto built = internal::BuildDipolePairDerivative(
                    pair, braAtom, ketAtom, dipoleAxis, origin, 1, coordinates, blocks, scratch);

                if (!built.has_value())
                {
                    return std::unexpected(built.error());
                }

                for (std::size_t tuple = 0; tuple < tupleCount; ++tuple)
                {
                    const double* block = blocks.data() + tuple * pair.nFuncs;
                    double value = 0.0;

                    for (std::size_t fa = 0; fa < pair.nFuncsA; ++fa)
                    {
                        for (std::size_t fb = 0; fb < pair.nFuncsB; ++fb)
                        {
                            const double element = block[fa * pair.nFuncsB + fb];

                            if (diagonal)
                            {
                                value += density(oI + fa, oJ + fb) * element;
                            } else
                            {
                                value += (density(oI + fa, oJ + fb) + density(oJ + fb, oI + fa)) *
                                         element;
                            }
                        }
                    }

                    contraction[static_cast<std::size_t>(dipoleAxis)](
                        static_cast<Eigen::Index>(coordinates[tuple])) += value;
                }
            }
        }

        internal::ReleaseChunkPairData(store, chunkPairs);
        start = end;
    }

    return contraction;
}

} // namespace qcx::integrals
