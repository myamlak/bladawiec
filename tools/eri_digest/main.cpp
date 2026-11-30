// qcx-eri-digest: the Coulomb bit-identity witness of the D1 / S6 kernel seam (Q-627 §1.3).
//
// Evaluates every canonical shell quartet of a fixed corpus (molecule x basis) through the
// fp64 MD pipeline (ComputeEriBatch) and the certified fp32 lane (ComputeEriBatchCertified,
// values AND per-quartet bounds), and prints one SHA-256 per (fixture, lane) over the raw
// bytes plus the computed-quartet order. Run it at the commit before the kernel seam and at
// the commit after it, per toolchain and configuration: every line must be equal. The
// corpus is built in code (no input files besides the vendored basis data), so a corpus
// change shows up as a change of this file, never as a silent kernel change.
//
//   qcx-eri-digest <basis-data-dir>
//
// Exit status 0; non-zero only when a fixture cannot be built or evaluated.

#include "sha256.hpp"

#include "qcx/basisset/basis_set.hpp"
#include "qcx/integrals/eri_batch.hpp"
#include "qcx/integrals/shell_pairs.hpp"
#include "qcx/molecule/molecule.hpp"

#include <array>
#include <cstdio>
#include <cstring>
#include <span>
#include <string>
#include <vector>

namespace {

using qcx::tools::fockdigest::Sha256Hex;

struct FixtureAtom {
    const char* symbol;
    int z;
    double x, y, z_;
};

struct Fixture {
    const char* name;
    const char* basis;
    std::vector<FixtureAtom> atoms;
};

template <typename T> void Append(std::vector<std::byte>& out, const std::vector<T>& v) {
    const auto* b = reinterpret_cast<const std::byte*>(v.data());
    out.insert(out.end(), b, b + v.size() * sizeof(T));
}

int RunFixture(const Fixture& fx, const std::string& dataDir) {
    std::vector<qcx::molecule::Atom> atoms;
    std::vector<int> zs;
    auto coords = qcx::memory::Tensor<double, 2, qcx::backend::CpuTag>::Create({fx.atoms.size(), 3});
    if (!coords)
    {
        return 2;
    }
    for (std::size_t i = 0; i < fx.atoms.size(); ++i)
    {
        atoms.push_back({fx.atoms[i].symbol, fx.atoms[i].z, 0.0});
        zs.push_back(fx.atoms[i].z);
        (*coords)(i, 0) = fx.atoms[i].x;
        (*coords)(i, 1) = fx.atoms[i].y;
        (*coords)(i, 2) = fx.atoms[i].z_;
    }
    coords->MarkHostDirty();
    auto molecule = qcx::molecule::Molecule::Create(std::move(atoms), std::move(*coords), 0, 1);
    auto basis = qcx::basisset::ParseNwchemDirectoryFiltered(dataDir + "/" + fx.basis, zs);
    if (!molecule || !basis)
    {
        std::fprintf(stderr, "%s: fixture build failed\n", fx.name);
        return 2;
    }
    auto pairs = qcx::integrals::BuildShellPairs(*molecule, *basis);
    if (!pairs)
    {
        std::fprintf(stderr, "%s: %s\n", fx.name, pairs.error().message.c_str());
        return 2;
    }
    const std::size_t n = pairs->shells.size();
    std::vector<qcx::integrals::ShellQuartet> quartets;
    for (std::size_t i = 0; i < n; ++i)
        for (std::size_t j = i; j < n; ++j)
            for (std::size_t k = 0; k <= i; ++k)
                for (std::size_t l = k; l < n; ++l)
                {
                    if (k == i && l < j)
                    {
                        continue;
                    }
                    quartets.push_back({i, j, k, l});
                }

    auto f64 = qcx::integrals::ComputeEriBatch(*molecule, *basis, quartets);
    if (!f64)
    {
        std::fprintf(stderr, "%s fp64: %s\n", fx.name, f64.error().message.c_str());
        return 3;
    }
    std::vector<std::byte> bytes;
    Append(bytes, f64->values);
    Append(bytes, f64->computed);
    std::printf("%-16s %-10s fp64  quartets=%zu values=%zu sha256=%s\n", fx.name, fx.basis,
                f64->computed.size(), f64->values.size(), Sha256Hex(bytes).c_str());

    auto f32 = qcx::integrals::ComputeEriBatchCertified(*molecule, *basis, quartets);
    if (!f32)
    {
        std::printf("%-16s %-10s fp32  %s\n", fx.name, fx.basis, f32.error().message.c_str());
        return 0;
    }
    bytes.clear();
    Append(bytes, f32->values);
    Append(bytes, f32->errorBounds);
    Append(bytes, f32->computed);
    std::printf("%-16s %-10s fp32+bounds         values=%zu sha256=%s\n", fx.name, fx.basis,
                f32->values.size(), Sha256Hex(bytes).c_str());
    return 0;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2)
    {
        std::fprintf(stderr, "usage: qcx-eri-digest <basis-data-dir>\n");
        return 1;
    }
    const std::string dataDir = argv[1];
    // Geometries in Bohr, deliberately off-symmetry so no class is degenerate.
    const std::vector<Fixture> corpus = {
        {"h2o", "sto-3g", {{"O", 8, 0.0, 0.0, 0.1173}, {"H", 1, 0.0, 1.4304, -0.9316}, {"H", 1, 0.03, -1.4304, -0.9116}}},
        {"h2o", "def2-svp", {{"O", 8, 0.0, 0.0, 0.1173}, {"H", 1, 0.0, 1.4304, -0.9316}, {"H", 1, 0.03, -1.4304, -0.9116}}},
        {"h2co", "cc-pvdz", {{"C", 6, 0.0, 0.0, -1.0}, {"O", 8, 0.02, 0.0, 1.28}, {"H", 1, 0.0, 1.77, -2.1}, {"H", 1, 0.1, -1.75, -2.08}}},
        {"nh3", "6-31g-star", {{"N", 7, 0.0, 0.0, 0.2}, {"H", 1, 1.77, 0.0, -0.48}, {"H", 1, -0.88, 1.53, -0.48}, {"H", 1, -0.9, -1.5, -0.5}}},
    };
    int rc = 0;
    for (const Fixture& fx : corpus)
    {
        rc |= RunFixture(fx, dataDir);
    }
    return rc;
}
