// Shared fixtures of the tensorstore tests: a pool, a scratch root per test,
// deterministic values, and the classes this build can test.

#pragma once

#include "qcx/tensorstore/block_store.hpp"

#include <cstdint>
#include <filesystem>
#include <gtest/gtest.h>
#include <memory>
#include <string>
#include <vector>

namespace qcx::tensorstore::testing {

/// Deterministic doubles in [-1, 1) from a seed (splitmix64).
inline std::vector<double> Values(std::size_t count, std::uint64_t seed) {
    std::vector<double> values(count);

    for (double& value : values)
    {
        seed += 0x9e3779b97f4a7c15ull;
        std::uint64_t z = seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
        z ^= z >> 31;
        value = static_cast<double>(z >> 11) * 0x1.0p-52 - 1.0;
    }

    return values;
}

/// Every class this build can exercise: kHdf5 only with IO.
inline std::vector<StorageClass> TestedClasses() {
    std::vector<StorageClass> classes{
        StorageClass::kHostDense, StorageClass::kHostChunked, StorageClass::kRawDisk};
#if defined(QcxHasTensorstoreHdf5)
    classes.push_back(StorageClass::kHdf5);
#endif
    return classes;
}

/// A scratch root, a run directory and a pool, torn down per test.
class Workspace {
public:
    explicit Workspace(std::size_t poolBytes = 64u << 20, std::uint64_t quotaBytes = 0) {
        const auto* info = ::testing::UnitTest::GetInstance()->current_test_info();
        root = std::filesystem::temp_directory_path() /
               (std::string{"qcx-ts-"} + info->test_suite_name() + "-" + info->name());
        std::filesystem::remove_all(root);
        ScratchOptions options;
        options.root = root;
        options.quotaBytes = quotaBytes;
        options.reserveFreeBytes = 0;
        scratch = std::move(*ScratchDirectory::Create(options));
        pool = HostPool::Unbudgeted(poolBytes);
    }

    ~Workspace() {
        scratch.reset();
        std::filesystem::remove_all(root);
    }

    StoreContext Context(std::size_t cacheBytes = 0) const {
        StoreContext context;
        context.pool = pool.get();
        context.scratch = scratch.get();
        context.cacheBytes = cacheBytes;
        context.hdf5File = root / "persist.h5";
        return context;
    }

    std::filesystem::path root;
    std::unique_ptr<ScratchDirectory> scratch;
    std::unique_ptr<HostPool> pool;
};

inline TensorId Id(const char* text) {
    return *TensorId::Create(text);
}

template <std::size_t Rank>
StoreSpec<Rank> Spec(const std::array<std::size_t, Rank>& extents,
                     const std::array<std::size_t, Rank>& blocks) {
    StoreSpec<Rank> spec{};

    for (std::size_t d = 0; d < Rank; ++d)
    {
        spec.spaces[d] = *IndexSpace::Uniform("d" + std::to_string(d), extents[d], blocks[d]);
    }

    return spec;
}

} // namespace qcx::tensorstore::testing
