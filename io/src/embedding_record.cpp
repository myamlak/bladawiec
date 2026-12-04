// The electrostatic-embedding record block and its validator
// (embedding_record.hpp).

#include "qcx/io/embedding_record.hpp"

#include "qcx/scf/one_body_term.hpp"

#include <cmath>
#include <cstdio>
#include <nlohmann/json.hpp>
#include <set>
#include <utility>

namespace qcx::io {
namespace {

constexpr std::array<std::string_view, 7> kBlockKeys = {"charges",
                                                        "field",
                                                        "kernel",
                                                        "digest",
                                                        "charge_charge_energy_included",
                                                        "external_gradient",
                                                        "constant_energy_hartree"};
constexpr std::array<std::string_view, 3> kChargeKeys = {
    "position_bohr", "charge", "gaussian_exponent"};
constexpr std::array<std::string_view, 2> kFieldKeys = {"field_au", "origin_bohr"};

qcx::Error Refusal(std::string_view id, const std::string& message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument, std::string(id) + ": " + message};
}

template <std::size_t N>
std::optional<qcx::Error> CheckKeys(const nlohmann::json& node,
                                    const std::string& where,
                                    const std::array<std::string_view, N>& keys) {
    if (!node.is_object())
    {
        return Refusal(kRefusalEmbeddingValueInvalid, where + " is not an object");
    }

    for (const std::string_view key : keys)
    {
        if (!node.contains(std::string(key)))
        {
            return Refusal(kRefusalEmbeddingKeyMissing,
                           where + " has no '" + std::string(key) + "'; no key has a default");
        }
    }

    const std::set<std::string_view> known(keys.begin(), keys.end());

    for (const auto& item : node.items())
    {
        if (known.count(item.key()) == 0)
        {
            return Refusal(kRefusalEmbeddingKeyUnknown,
                           where + " carries '" + item.key() +
                               "', which the schema does not define");
        }
    }

    return std::nullopt;
}

qcx::Result<double> FiniteNumber(const nlohmann::json& node, const std::string& where) {
    if (!node.is_number() || !std::isfinite(node.get<double>()))
    {
        return std::unexpected(
            Refusal(kRefusalEmbeddingValueInvalid, where + " is not a finite number"));
    }

    return node.get<double>();
}

qcx::Result<std::array<double, 3>> Vector3(const nlohmann::json& node, const std::string& where) {
    if (!node.is_array() || node.size() != 3)
    {
        return std::unexpected(
            Refusal(kRefusalEmbeddingValueInvalid, where + " is not a 3-vector"));
    }

    std::array<double, 3> value{};

    for (std::size_t axis = 0; axis < 3; ++axis)
    {
        auto entry = FiniteNumber(node[axis], where + "[" + std::to_string(axis) + "]");

        if (!entry.has_value())
        {
            return std::unexpected(entry.error());
        }

        value[axis] = *entry;
    }

    return value;
}

} // namespace

std::string FormatEmbeddingDigest(std::uint64_t digest) {
    char text[17] = {};
    std::snprintf(text, sizeof(text), "%016llx", static_cast<unsigned long long>(digest));
    return text;
}

qcx::Result<std::uint64_t> EmbeddingDigest(
    const std::vector<RunEmbeddingCharge>& charges,
    const std::optional<qcx::integrals::UniformField>& field) {
    qcx::scf::OneBodyTermList list;

    if (!charges.empty())
    {
        std::vector<std::array<double, 3>> positions;
        std::vector<double> values;
        std::vector<double> exponents;

        for (const RunEmbeddingCharge& charge : charges)
        {
            positions.push_back(charge.positionBohr);
            values.push_back(charge.charge);
            exponents.push_back(charge.gaussianExponent);
        }

        auto set = qcx::integrals::PointChargeSet::Create(
            std::move(positions), std::move(values), std::move(exponents));

        if (!set.has_value())
        {
            return std::unexpected(set.error());
        }

        auto added = list.Add(qcx::scf::PointChargeTerm::Create(std::move(*set)));

        if (!added.has_value())
        {
            return std::unexpected(added.error());
        }
    }

    if (field.has_value())
    {
        auto added = list.Add(qcx::scf::UniformFieldTerm::Create(*field));

        if (!added.has_value())
        {
            return std::unexpected(added.error());
        }
    }

    return list.Digest();
}

std::string SerializeEmbeddingRecordJson(const RunEmbeddingRecord& record) {
    nlohmann::json charges = nlohmann::json::array();

    for (const RunEmbeddingCharge& charge : record.charges)
    {
        charges.push_back(nlohmann::json{{"position_bohr", charge.positionBohr},
                                         {"charge", charge.charge},
                                         {"gaussian_exponent", charge.gaussianExponent}});
    }

    nlohmann::json field = nullptr;

    if (record.field.has_value())
    {
        field = nlohmann::json{{"field_au", record.field->fieldAu},
                               {"origin_bohr", record.field->originBohr}};
    }

    const nlohmann::json block{{"charges", charges},
                               {"field", field},
                               {"kernel", record.kernel},
                               {"digest", record.digest},
                               {"charge_charge_energy_included", record.chargeChargeEnergyIncluded},
                               {"external_gradient", record.externalGradient},
                               {"constant_energy_hartree", record.constantEnergyHartree}};
    return block.dump(2);
}

qcx::Result<RunEmbeddingRecord> ValidateEmbeddingRecordJson(std::string_view text) {
    if (!nlohmann::json::accept(text))
    {
        return std::unexpected(
            Refusal(kRefusalEmbeddingValueInvalid, "the embedding block is not valid JSON"));
    }

    // Parsed without exceptions: accept() has already held the text valid.
    const nlohmann::json root = nlohmann::json::parse(text, nullptr, false);

    if (auto error = CheckKeys(root, "the embedding block", kBlockKeys); error.has_value())
    {
        return std::unexpected(*error);
    }

    RunEmbeddingRecord record;

    if (!root["charges"].is_array())
    {
        return std::unexpected(Refusal(kRefusalEmbeddingValueInvalid, "'charges' is not an array"));
    }

    for (std::size_t k = 0; k < root["charges"].size(); ++k)
    {
        const nlohmann::json& node = root["charges"][k];
        const std::string where = "charges[" + std::to_string(k) + "]";

        if (auto error = CheckKeys(node, where, kChargeKeys); error.has_value())
        {
            return std::unexpected(*error);
        }

        RunEmbeddingCharge charge;
        auto position = Vector3(node["position_bohr"], where + ".position_bohr");
        auto value = FiniteNumber(node["charge"], where + ".charge");
        auto exponent = FiniteNumber(node["gaussian_exponent"], where + ".gaussian_exponent");

        if (!position.has_value() || !value.has_value() || !exponent.has_value())
        {
            return std::unexpected(!position.has_value() ? position.error()
                                   : !value.has_value()  ? value.error()
                                                         : exponent.error());
        }

        if (*exponent < 0.0)
        {
            return std::unexpected(
                Refusal(kRefusalEmbeddingValueInvalid, where + ".gaussian_exponent is negative"));
        }

        charge.positionBohr = *position;
        charge.charge = *value;
        charge.gaussianExponent = *exponent;
        record.charges.push_back(charge);
    }

    if (root["field"] != nullptr)
    {
        if (auto error = CheckKeys(root["field"], "field", kFieldKeys); error.has_value())
        {
            return std::unexpected(*error);
        }

        auto fieldValue = Vector3(root["field"]["field_au"], "field.field_au");
        auto origin = Vector3(root["field"]["origin_bohr"], "field.origin_bohr");

        if (!fieldValue.has_value() || !origin.has_value())
        {
            return std::unexpected(!fieldValue.has_value() ? fieldValue.error() : origin.error());
        }

        record.field = qcx::integrals::UniformField{*fieldValue, *origin};
    }

    if (record.charges.empty() && !record.field.has_value())
    {
        return std::unexpected(Refusal(kRefusalEmbeddingEmpty,
                                       "the block records neither charges nor a field; a run "
                                       "without embedding carries no embedding block"));
    }

    if (!root["kernel"].is_string())
    {
        return std::unexpected(Refusal(kRefusalEmbeddingValueInvalid, "'kernel' is not a string"));
    }

    record.kernel = root["kernel"].get<std::string>();

    if (record.kernel == "erfc")
    {
        return std::unexpected(
            Refusal(qcx::integrals::kRefusalPointChargeKernelErfc,
                    "the record names the erfc kernel, which no run of this version produces"));
    }

    if (record.kernel != "coulomb")
    {
        return std::unexpected(
            Refusal(kRefusalEmbeddingValueInvalid,
                    "'kernel' is '" + record.kernel + "'; the defined value is 'coulomb'"));
    }

    if (!root["charge_charge_energy_included"].is_boolean() ||
        root["charge_charge_energy_included"].get<bool>())
    {
        return std::unexpected(Refusal(kRefusalEmbeddingValueInvalid,
                                       "'charge_charge_energy_included' must be false: no energy "
                                       "of this version includes the charges' mutual energy"));
    }

    const nlohmann::json& gradient = root["external_gradient"];

    if (!gradient.is_array() || gradient.size() != 3 * record.charges.size())
    {
        return std::unexpected(Refusal(kRefusalEmbeddingValueInvalid,
                                       "'external_gradient' must hold 3 entries per charge (" +
                                           std::to_string(3 * record.charges.size()) + ")"));
    }

    for (std::size_t i = 0; i < gradient.size(); ++i)
    {
        auto entry = FiniteNumber(gradient[i], "external_gradient[" + std::to_string(i) + "]");

        if (!entry.has_value())
        {
            return std::unexpected(entry.error());
        }

        record.externalGradient.push_back(*entry);
    }

    auto constant = FiniteNumber(root["constant_energy_hartree"], "constant_energy_hartree");

    if (!constant.has_value())
    {
        return std::unexpected(constant.error());
    }

    record.constantEnergyHartree = *constant;

    if (!root["digest"].is_string())
    {
        return std::unexpected(Refusal(kRefusalEmbeddingValueInvalid, "'digest' is not a string"));
    }

    record.digest = root["digest"].get<std::string>();
    auto recomputed = EmbeddingDigest(record.charges, record.field);

    if (!recomputed.has_value())
    {
        return std::unexpected(Refusal(kRefusalEmbeddingValueInvalid, recomputed.error().message));
    }

    if (FormatEmbeddingDigest(*recomputed) != record.digest)
    {
        return std::unexpected(Refusal(kRefusalEmbeddingDigestMismatch,
                                       "the block states digest " + record.digest +
                                           " but its charges and field digest to " +
                                           FormatEmbeddingDigest(*recomputed)));
    }

    return record;
}

} // namespace qcx::io
