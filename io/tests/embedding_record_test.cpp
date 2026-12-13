// The embedding record block (embedding_record.hpp): a round trip, the
// digest against the term list the SCF stamps, and every refusal by name -
// a missing key (no defaults), an unknown key, a bad value, an edited
// number caught by the digest, the unbuilt kernel, and an empty block.

#include "qcx/io/embedding_record.hpp"
#include "qcx/io/result_json.hpp"
#include "qcx/scf/one_body_term.hpp"

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>
#include <string>

namespace {

using qcx::io::RunEmbeddingRecord;

RunEmbeddingRecord MakeRecord() {
    RunEmbeddingRecord record;
    record.charges = {{{0.4, -0.3, 5.6}, -0.834, 0.0}, {{1.6, 0.5, 6.4}, 0.417, 2.5}};
    record.field = qcx::integrals::UniformField{{0.004, -0.003, 0.006}, {0.1, 0.2, -0.3}};
    record.kernel = "coulomb";
    record.digest =
        qcx::io::FormatEmbeddingDigest(*qcx::io::EmbeddingDigest(record.charges, record.field));
    record.externalGradient = {1e-3, -2e-3, 3e-3, -4e-3, 5e-3, -6e-3};
    record.constantEnergyHartree = -0.123;
    return record;
}

std::string Edited(const std::string& text, const auto& edit) {
    nlohmann::json node = nlohmann::json::parse(text);
    edit(node);
    return node.dump();
}

void ExpectRefused(const std::string& text, std::string_view id) {
    auto result = qcx::io::ValidateEmbeddingRecordJson(text);
    ASSERT_FALSE(result.has_value());
    EXPECT_EQ(result.error().message.rfind(std::string(id), 0), 0U) << result.error().message;
}

TEST(EmbeddingRecordTest, ARecordRoundTripsAndItsDigestIsTheStampedOne) {
    const RunEmbeddingRecord record = MakeRecord();
    const std::string text = qcx::io::SerializeEmbeddingRecordJson(record);
    auto read = qcx::io::ValidateEmbeddingRecordJson(text);
    ASSERT_TRUE(read.has_value()) << read.error().message;
    EXPECT_EQ(qcx::io::SerializeEmbeddingRecordJson(*read), text);

    // The digest is the one AssembleCoreHamiltonian stamps on the reference.
    auto set = qcx::integrals::PointChargeSet::Create(
        {{0.4, -0.3, 5.6}, {1.6, 0.5, 6.4}}, {-0.834, 0.417}, {0.0, 2.5});
    qcx::scf::OneBodyTermList list;
    ASSERT_TRUE(list.Add(qcx::scf::PointChargeTerm::Create(*set)).has_value());
    ASSERT_TRUE(list.Add(qcx::scf::UniformFieldTerm::Create(*record.field)).has_value());
    EXPECT_EQ(record.digest, qcx::io::FormatEmbeddingDigest(list.Digest()));
}

TEST(EmbeddingRecordTest, EveryKeyIsRequired) {
    const std::string text = qcx::io::SerializeEmbeddingRecordJson(MakeRecord());

    for (const char* key : {"charges",
                            "field",
                            "kernel",
                            "digest",
                            "charge_charge_energy_included",
                            "external_gradient",
                            "constant_energy_hartree"})
    {
        ExpectRefused(Edited(text, [&](nlohmann::json& node) { node.erase(key); }),
                      qcx::io::kRefusalEmbeddingKeyMissing);
    }

    ExpectRefused(
        Edited(text, [](nlohmann::json& node) { node["charges"][1].erase("gaussian_exponent"); }),
        qcx::io::kRefusalEmbeddingKeyMissing);
    ExpectRefused(Edited(text, [](nlohmann::json& node) { node["field"].erase("origin_bohr"); }),
                  qcx::io::kRefusalEmbeddingKeyMissing);
}

TEST(EmbeddingRecordTest, UnknownKeysBadValuesAndEditsAreRefusedByName) {
    const std::string text = qcx::io::SerializeEmbeddingRecordJson(MakeRecord());
    ExpectRefused(Edited(text, [](nlohmann::json& node) { node["solvent"] = "water"; }),
                  qcx::io::kRefusalEmbeddingKeyUnknown);
    ExpectRefused(
        Edited(text, [](nlohmann::json& node) { node["charges"][0]["gaussian_exponent"] = -1.0; }),
        qcx::io::kRefusalEmbeddingValueInvalid);
    ExpectRefused(
        Edited(text, [](nlohmann::json& node) { node["charge_charge_energy_included"] = true; }),
        qcx::io::kRefusalEmbeddingValueInvalid);
    ExpectRefused(Edited(text, [](nlohmann::json& node) { node["external_gradient"].erase(0); }),
                  qcx::io::kRefusalEmbeddingValueInvalid);
    ExpectRefused(Edited(text, [](nlohmann::json& node) { node["charges"][0]["charge"] = -0.8; }),
                  qcx::io::kRefusalEmbeddingDigestMismatch);
    ExpectRefused(Edited(text, [](nlohmann::json& node) { node["field"] = nullptr; }),
                  qcx::io::kRefusalEmbeddingDigestMismatch);
    ExpectRefused(Edited(text, [](nlohmann::json& node) { node["kernel"] = "erfc"; }),
                  qcx::integrals::kRefusalPointChargeKernelErfc);
    ExpectRefused(Edited(text,
                         [](nlohmann::json& node) {
                             node["charges"] = nlohmann::json::array();
                             node["field"] = nullptr;
                             node["external_gradient"] = nlohmann::json::array();
                         }),
                  qcx::io::kRefusalEmbeddingEmpty);
}

TEST(EmbeddingRecordTest, TheRunRecordCarriesTheBlockOnlyWhenPresent) {
    qcx::io::RunResult result;
    result.properties.emplace();
    qcx::io::RunTotalGradient total;
    total.gradient = std::vector<double>(9, 0.0);
    result.properties->totalGradient = total;
    const std::string bare = qcx::io::SerializeRunResultJson(result);
    EXPECT_EQ(bare.find("\"embedding\""), std::string::npos);
    EXPECT_EQ(bare.find("\"one_body\""), std::string::npos);

    result.properties->totalGradient->embedding = MakeRecord();
    result.properties->totalGradient->terms.oneBody = std::vector<double>(9, 0.0);
    const std::string embedded = qcx::io::SerializeRunResultJson(result);
    const nlohmann::json document = nlohmann::json::parse(embedded);
    const nlohmann::json& block = document["total_gradient"]["embedding"];
    ASSERT_TRUE(qcx::io::ValidateEmbeddingRecordJson(block.dump()).has_value());
    EXPECT_TRUE(document["total_gradient"]["terms"].contains("one_body"));
}

} // namespace
