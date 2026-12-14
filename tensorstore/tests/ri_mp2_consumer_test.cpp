// The first consumer, proved on synthetic data: the canonical RI-MP2 energy
// [Feyereisen1993, Weigend1998] written against nothing but the ten calls the
// RI-MP2 provider makes (numbered below as in the design note). (ia|P), the
// metric factor and the orbital energies are deterministic random numbers, so
// the test needs no chemistry; what it proves is that the API carries the
// algorithm: chunked writes, the metric pass by occupied batch, and the batch
// pair energy, on every storage class, against a dense reference.
//
//   E_os = -sum_ijab (ia|jb)^2 / D,  E_ss = -sum_ijab (ia|jb)[(ia|jb) - (ib|ja)] / D,
//   (ia|jb) = sum_Q B^Q_ia B^Q_jb,   B = (ia|P) M,   D = e_a + e_b - e_i - e_j.

#include "qcx/linalg/dense_ops.hpp"
#include "qcx/tensorstore/block_store.hpp"
#include "test_support.hpp"

#include <Eigen/Dense>
#include <bit>
#include <cmath>
#include <cstdint>
#include <gtest/gtest.h>

using namespace qcx::tensorstore;
using namespace qcx::tensorstore::testing;
using qcx::memory::DenseView;

namespace {

constexpr std::size_t kOcc = 6;
constexpr std::size_t kVirt = 10;
constexpr std::size_t kAux = 23;
constexpr std::size_t kAuxChunks[] = {0, 7, 15, 23}; // BuildRiTensorChunk's shell ranges

using RowMatrix = Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic, Eigen::RowMajor>;

struct Problem {
    std::vector<double> iap = Values(kOcc * kVirt * kAux, 17); // (ia|P), row-major (i, a, P)
    std::vector<double> metric = Values(kAux * kAux, 23); // stands in for J^{-1/2}
    std::vector<double> eps = [] {
        std::vector<double> e = Values(kOcc + kVirt, 31);

        for (std::size_t p = 0; p < e.size(); ++p)
        {
            e[p] = p < kOcc ? -1.25 + 0.75 * e[p] : 1.1 + 0.9 * e[p];
        }

        return e;
    }();
};

struct Energy {
    double os = 0.0;
    double ss = 0.0;
};

/// The dense reference: all of B in memory, ijab loops.
Energy Reference(const Problem& problem) {
    const Eigen::Map<const RowMatrix> iap(problem.iap.data(), kOcc * kVirt, kAux);
    const Eigen::Map<const RowMatrix> metric(problem.metric.data(), kAux, kAux);
    const RowMatrix b = iap * metric;
    const RowMatrix v = b * b.transpose();
    Energy energy;

    for (std::size_t i = 0; i < kOcc; ++i)
    {
        for (std::size_t j = 0; j < kOcc; ++j)
        {
            for (std::size_t a = 0; a < kVirt; ++a)
            {
                for (std::size_t c = 0; c < kVirt; ++c)
                {
                    const double iajb = v(static_cast<Eigen::Index>(i * kVirt + a),
                                          static_cast<Eigen::Index>(j * kVirt + c));
                    const double ibja = v(static_cast<Eigen::Index>(i * kVirt + c),
                                          static_cast<Eigen::Index>(j * kVirt + a));
                    const double d = problem.eps[kOcc + a] + problem.eps[kOcc + c] -
                                     problem.eps[i] - problem.eps[j];
                    energy.os -= iajb * iajb / d;
                    energy.ss -= iajb * (iajb - ibja) / d;
                }
            }
        }
    }

    return energy;
}

/// The provider's path, on one storage class and one occupied batch size.
Energy ThroughTheStore(const Problem& problem,
                       StorageClass storageClass,
                       std::size_t batch,
                       StoreAccount* out) {
    // (1) the host pool, reserved once from the calculation's budget.
    auto budget = qcx::memory::WorkspaceBudget::Create(1u << 24);
    auto pool = HostPool::Create(*budget, 1u << 22);
    // (2) the run's scratch directory (Workspace's; a provider is handed it).
    Workspace workspace;
    StoreContext context = workspace.Context(4 * batch * kVirt * 8 * sizeof(double));
    context.pool = pool->get();

    // (3) the index spaces: occupied by batch, virtual whole, aux by chunk.
    auto occ = IndexSpace::Uniform("occ", kOcc, batch);
    auto virt = IndexSpace::Uniform("virt", kVirt, kVirt);
    auto aux = IndexSpace::FromBoundaries("aux", kAuxChunks);
    StoreSpec<3> spec;
    spec.spaces = {*occ, *virt, *aux};
    spec.initial = InitialContent::kRequireWrite;

    // (4) the footprint and the placement (forced here, to test every class).
    auto footprint = BlockStore<3>::Predict(spec, storageClass, context.cacheBytes);
    EXPECT_TRUE(footprint.has_value());
    EXPECT_EQ(footprint->presentBytes, kOcc * kVirt * kAux * sizeof(double));

    // (5) the stores: (ia|P), then B.
    auto iap = BlockStore<3>::Create(*TensorId::Create("ia-p"), spec, storageClass, context);
    auto b = BlockStore<3>::Create(*TensorId::Create("b"), spec, storageClass, context);
    EXPECT_TRUE(iap && b);

    // (6) one region write per auxiliary chunk: every (i, a) for its P range.
    for (std::size_t chunk = 0; chunk + 1 < std::size(kAuxChunks); ++chunk)
    {
        const std::size_t p0 = kAuxChunks[chunk];
        const std::size_t width = kAuxChunks[chunk + 1] - p0;
        const auto all =
            DenseView<const double, 3>::RowMajor(problem.iap.data(), {kOcc, kVirt, kAux});
        EXPECT_TRUE(
            iap->WriteRegion({0, 0, p0}, all.Sub({0, 0, p0}, {kOcc, kVirt, width})).has_value());
    }

    // (7) and (8): the metric pass by occupied batch, (Ia|P) -> B_I through the linalg seam.
    const Eigen::Map<const RowMatrix> metricMap(problem.metric.data(), kAux, kAux);
    const Eigen::MatrixXd metric = metricMap;

    for (std::size_t i0 = 0; i0 < kOcc; i0 += batch)
    {
        const std::size_t rows = std::min(batch, kOcc - i0);
        RowMatrix slab(rows * kVirt, kAux);
        EXPECT_TRUE(
            iap->ReadRegion({i0, 0, 0},
                            DenseView<double, 3>::RowMajor(slab.data(), {rows, kVirt, kAux}))
                .has_value());
        const Eigen::MatrixXd left = slab;
        const RowMatrix factor = *qcx::linalg::DenseMultiply(left, metric);
        EXPECT_TRUE(
            b->WriteRegion({i0, 0, 0},
                           DenseView<const double, 3>::RowMajor(factor.data(), {rows, kVirt, kAux}))
                .has_value());
    }

    // (10, part) (ia|P) is no longer needed: its blocks and files go now.
    iap = std::unexpected(qcx::Error{});
    b->Freeze(); // keepFactors: shared read-only with the gradient or CCSD

    // (9) the energy by batch pairs I <= J: V = B_I B_J^T.
    Energy energy;

    for (std::size_t i0 = 0; i0 < kOcc; i0 += batch)
    {
        const std::size_t ni = std::min(batch, kOcc - i0);
        RowMatrix bi(ni * kVirt, kAux);
        EXPECT_TRUE(
            b->ReadRegion({i0, 0, 0}, DenseView<double, 3>::RowMajor(bi.data(), {ni, kVirt, kAux}))
                .has_value());

        for (std::size_t j0 = i0; j0 < kOcc; j0 += batch)
        {
            const std::size_t nj = std::min(batch, kOcc - j0);
            RowMatrix bj(nj * kVirt, kAux);
            EXPECT_TRUE(b->ReadRegion({j0, 0, 0},
                                      DenseView<double, 3>::RowMajor(bj.data(), {nj, kVirt, kAux}))
                            .has_value());
            const RowMatrix v = bi * bj.transpose();
            const double weight = i0 == j0 ? 1.0 : 2.0;

            for (std::size_t i = 0; i < ni; ++i)
            {
                for (std::size_t j = 0; j < nj; ++j)
                {
                    for (std::size_t a = 0; a < kVirt; ++a)
                    {
                        for (std::size_t c = 0; c < kVirt; ++c)
                        {
                            const double iajb = v(static_cast<Eigen::Index>(i * kVirt + a),
                                                  static_cast<Eigen::Index>(j * kVirt + c));
                            const double ibja = v(static_cast<Eigen::Index>(i * kVirt + c),
                                                  static_cast<Eigen::Index>(j * kVirt + a));
                            const double d = problem.eps[kOcc + a] + problem.eps[kOcc + c] -
                                             problem.eps[i0 + i] - problem.eps[j0 + j];
                            energy.os -= weight * iajb * iajb / d;
                            energy.ss -= weight * iajb * (iajb - ibja) / d;
                        }
                    }
                }
            }
        }
    }

    // (10) the record, then the release: the store, then the leak check.
    *out = b->Account();
    EXPECT_EQ(budget->CommittedBytes(), std::size_t{1} << 22);
    b = std::unexpected(qcx::Error{});
    EXPECT_EQ((*pool)->Current(), 0u);
    EXPECT_TRUE(workspace.scratch->Close().has_value());
    return energy;
}

} // namespace

TEST(RiMp2ConsumerTest, TheTenCallsCarryTheEnergyOnEveryClassAndBatch) {
    const Problem problem;
    const Energy reference = Reference(problem);

    for (std::size_t batch : {1, 2, 4, 6})
    {
        Energy first{};

        for (StorageClass storageClass : TestedClasses())
        {
            SCOPED_TRACE(std::string{StorageClassName(storageClass)} + " batch " +
                         std::to_string(batch));
            StoreAccount account;
            const Energy energy = ThroughTheStore(problem, storageClass, batch, &account);
            EXPECT_NEAR(energy.os, reference.os, 1e-12 * std::abs(reference.os));
            EXPECT_NEAR(energy.ss, reference.ss, 1e-12 * std::abs(reference.ss));

            if (storageClass == StorageClass::kHostDense)
            {
                first = energy;
            }

            // Same batch, any class: the same bits.
            EXPECT_EQ(std::bit_cast<std::uint64_t>(energy.os),
                      std::bit_cast<std::uint64_t>(first.os));
            EXPECT_EQ(std::bit_cast<std::uint64_t>(energy.ss),
                      std::bit_cast<std::uint64_t>(first.ss));
            // B is written once per block; each I-slab is read once as I and once per J <= it.
            const std::size_t batches = (kOcc + batch - 1) / batch;
            EXPECT_EQ(account.blocksWritten, batches * 3);
            EXPECT_EQ(account.blocksRead, 3 * (batches + batches * (batches + 1) / 2));
        }
    }
}
