// qcx-fock-contract-digest: the cross-revision invariance driver of the
// Fock-contraction kernel (Q-604 §I.3 T6).
//
// Runs the seeded corpus (corpus.hpp) through every compiled copy of the
// kernel and prints one JSON record: a SHA-256 per entry over the Fock bytes
// and drop counts of all 18 variants, a digest per variant (so a mismatch
// names the variant), and the corpus's own digest (so a corpus change is not
// read as a kernel change). Run it at the pre-refactor commit and at the head,
// per toolchain and configuration; the entry digests must be equal.
//
//   qcx-fock-contract-digest [--revision <sha>] [--out <path>]
//
// Exit status: 0, or 1 when the two entries of this build disagree (the T1
// bit-identity claim, checked on the corpus as a by-product).

#include "corpus.hpp"
#include "entry.hpp"
#include "sha256.hpp"

#include <cstdio>
#include <cstring>
#include <fstream>
#include <iostream>
#include <span>
#include <sstream>
#include <string>
#include <vector>

namespace {

using namespace qcx::tools::fockdigest;

void Append(std::vector<std::byte>& bytes, const void* data, std::size_t size) {
    const auto* begin = static_cast<const std::byte*>(data);
    bytes.insert(bytes.end(), begin, begin + size);
}

std::string CompilerId() {
#if defined(_MSC_FULL_VER)
    return "msvc " + std::to_string(_MSC_FULL_VER);
#elif defined(__clang__)
    return std::string("clang ") + __clang_version__;
#elif defined(__GNUC__)
    return std::string("gcc ") + __VERSION__;
#else
    return "unknown";
#endif
}

} // namespace

int main(int argc, char** argv) {
    std::string revision = "unknown";
    std::string outPath;

    for (int i = 1; i + 1 < argc; i += 2)
    {
        if (std::strcmp(argv[i], "--revision") == 0)
        {
            revision = argv[i + 1];
        } else if (std::strcmp(argv[i], "--out") == 0)
        { outPath = argv[i + 1]; }
    }

    const auto list = MakeShells();
    const Eigen::MatrixXd density = MakeDensity(list);
    const std::vector<double> pairMax = MakePairMax(list, density);
    const std::vector<Quartet> quartets = MakeQuartets(list);
    const std::vector<Variant> variants = MakeVariants();
    std::vector<std::vector<double>> blocks;
    std::vector<std::byte> corpusBytes;
    Append(corpusBytes, density.data(), sizeof(double) * static_cast<std::size_t>(density.size()));
    Append(corpusBytes, pairMax.data(), sizeof(double) * pairMax.size());

    for (std::size_t q = 0; q < quartets.size(); ++q)
    {
        blocks.push_back(MakeBlock(list, pairMax, quartets[q], q));
        Append(corpusBytes, blocks.back().data(), sizeof(double) * blocks.back().size());
    }

    std::ostringstream json;
    json << "{\"tool\":\"qcx-fock-contract-digest\",\"revision\":\"" << revision
         << "\",\"adapter\":\"" << kAdapter << "\",\"compiler\":\"" << CompilerId()
         << "\",\"config\":\""
#if defined(NDEBUG)
         << "release"
#else
         << "debug"
#endif
         << "\",\"corpus\":{\"seed\":" << kCorpusSeed << ",\"shells\":" << list.shells.size()
         << ",\"functions\":" << list.functionCount << ",\"quartets\":" << quartets.size()
         << ",\"variants\":" << variants.size() << ",\"sha256\":\"" << Sha256Hex(corpusBytes)
         << "\"},\"entries\":{";

    std::string digests[2];
    bool first = true;

    for (const Entry entry : {Entry::kScalar, Entry::kAvx2})
    {
        const char* name = entry == Entry::kScalar ? "scalar" : "avx2";
        json << (first ? "" : ",") << "\"" << name << "\":";
        first = false;

        if (!EntryAvailable(entry))
        {
            json << "{\"available\":false}";
            continue;
        }

        std::vector<std::byte> entryBytes;
        std::size_t totalDrops = 0;
        std::ostringstream perVariant;

        for (std::size_t v = 0; v < variants.size(); ++v)
        {
            Eigen::MatrixXd fock = Eigen::MatrixXd::Zero(density.rows(), density.cols());
            std::size_t drops = 0;
            ContractCorpus(
                entry, list, quartets, blocks, variants[v], density, pairMax, fock, drops);
            std::vector<std::byte> variantBytes;
            Append(
                variantBytes, fock.data(), sizeof(double) * static_cast<std::size_t>(fock.size()));
            const auto drops64 = static_cast<std::uint64_t>(drops);
            Append(variantBytes, &drops64, sizeof drops64);
            entryBytes.insert(entryBytes.end(), variantBytes.begin(), variantBytes.end());
            totalDrops += drops;
            perVariant << (v == 0 ? "" : ",") << "\"" << NameOf(variants[v])
                       << "\":{\"drops\":" << drops << ",\"sha256\":\"" << Sha256Hex(variantBytes)
                       << "\"}";
        }

        digests[entry == Entry::kScalar ? 0 : 1] = Sha256Hex(entryBytes);
        json << "{\"available\":true,\"sha256\":\"" << digests[entry == Entry::kScalar ? 0 : 1]
             << "\",\"drops\":" << totalDrops << ",\"variants\":{" << perVariant.str() << "}}";
    }

    const bool agree = digests[1].empty() || digests[0] == digests[1];
    json << "},\"entries_agree\":" << (agree ? "true" : "false") << "}\n";

    if (!outPath.empty())
    {
        std::ofstream(outPath) << json.str();
    }

    std::cout << json.str();
    return agree ? 0 : 1;
}
