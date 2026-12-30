// The calibration record parser (calibration_record.hpp): strict
// `qcx.calibration/1` reading, exact decimal rate parsing.

#include "qcx/driver/calibration_record.hpp"

#include <algorithm>
#include <charconv>
#include <cmath>
#include <initializer_list>
#include <nlohmann/json.hpp>
#include <set>
#include <string>
#include <string_view>

namespace qcx::driver {
namespace {

qcx::Error ParseError(std::string message) {
    return qcx::Error{qcx::ErrorCode::kInvalidArgument,
                      "calibration record: " + std::move(message)};
}

bool OnlyKeys(const nlohmann::json& object,
              std::initializer_list<std::string_view> allowed,
              std::string_view where,
              std::string& problem) {
    for (const auto& [key, unused] : object.items())
    {
        bool known = false;

        for (const std::string_view name : allowed)
        {
            if (key == name)
            {
                known = true;
                break;
            }
        }

        if (!known)
        {
            problem = std::string(where) + ": unknown key \"" + key + "\"";
            return false;
        }
    }

    (void)problem;
    return true;
}

qcx::Result<std::string> ReadString(const nlohmann::json& object,
                                    std::string_view key,
                                    std::string_view where) {
    const auto found = object.find(std::string(key));

    if (found == object.end() || !found->is_string())
    {
        return std::unexpected(
            ParseError(std::string(where) + ": \"" + std::string(key) + "\" must be a string"));
    }

    return found->get<std::string>();
}

qcx::Result<double> ReadNumber(const nlohmann::json& object,
                               std::string_view key,
                               std::string_view where) {
    const auto found = object.find(std::string(key));

    if (found == object.end() || !found->is_number())
    {
        return std::unexpected(
            ParseError(std::string(where) + ": \"" + std::string(key) + "\" must be a number"));
    }

    return found->get<double>();
}

// Parses one decimal rate string exactly and requires the whole string to be
// consumed and the value to be finite and non-negative.
qcx::Result<double> ReadRate(const nlohmann::json& object,
                             std::string_view key,
                             std::string_view where) {
    const auto found = object.find(std::string(key));

    if (found == object.end() || !found->is_string())
    {
        return std::unexpected(ParseError(std::string(where) + ": rate \"" + std::string(key) +
                                          "\" must be a decimal string"));
    }

    const std::string text = found->get<std::string>();
    double value = 0.0;
    const char* begin = text.data();
    const char* end = begin + text.size();
    const auto parsed = std::from_chars(begin, end, value);

    if (parsed.ec != std::errc{} || parsed.ptr != end || !std::isfinite(value) || value < 0.0)
    {
        return std::unexpected(ParseError(std::string(where) + ": rate \"" + std::string(key) +
                                          "\" is not an exact non-negative decimal: \"" + text +
                                          "\""));
    }

    return value;
}

qcx::Result<std::array<double, 9>> ReadRateArray(const nlohmann::json& object,
                                                 std::string_view key,
                                                 std::string_view where) {
    const auto found = object.find(std::string(key));

    if (found == object.end() || !found->is_array() || found->size() != 9)
    {
        return std::unexpected(ParseError(std::string(where) + ": \"" + std::string(key) +
                                          "\" must be an array of 9 decimal strings"));
    }

    std::array<double, 9> values{};

    for (std::size_t i = 0; i < 9; ++i)
    {
        const nlohmann::json& entry = (*found)[i];

        if (!entry.is_string())
        {
            return std::unexpected(ParseError(std::string(where) + ": \"" + std::string(key) +
                                              "\" entry must be a decimal string"));
        }

        const nlohmann::json holder = {{std::string(key), entry}};
        auto rate = ReadRate(holder, key, where);

        if (!rate.has_value())
        {
            return std::unexpected(rate.error());
        }

        values[i] = *rate;
    }

    return values;
}

qcx::Result<CalibrationRates> ReadRates(const nlohmann::json& object, std::string_view where) {
    if (!object.is_object())
    {
        return std::unexpected(ParseError(std::string(where) + " must be an object"));
    }

    std::string unknown;

    if (!OnlyKeys(object,
                  {"pair",
                   "q",
                   "contract",
                   "screen",
                   "link",
                   "3c",
                   "chol",
                   "riasm",
                   "box",
                   "tab",
                   "p2m",
                   "m2l",
                   "l2p",
                   "grid",
                   "write_byte",
                   "read_byte"},
                  where,
                  unknown))
    {
        return std::unexpected(ParseError(unknown));
    }

    CalibrationRates rates;
    auto pair = ReadRate(object, "pair", where);
    auto q = ReadRateArray(object, "q", where);
    auto contract = ReadRate(object, "contract", where);
    auto screen = ReadRate(object, "screen", where);
    auto link = ReadRate(object, "link", where);
    auto c3 = ReadRateArray(object, "3c", where);
    auto chol = ReadRate(object, "chol", where);
    auto riasm = ReadRate(object, "riasm", where);
    auto box = ReadRate(object, "box", where);
    auto tab = ReadRate(object, "tab", where);
    auto p2m = ReadRate(object, "p2m", where);
    auto m2l = ReadRate(object, "m2l", where);
    auto l2p = ReadRate(object, "l2p", where);
    auto grid = ReadRate(object, "grid", where);
    auto writeByte = ReadRate(object, "write_byte", where);
    auto readByte = ReadRate(object, "read_byte", where);

    for (const auto* part : {&pair,
                             &contract,
                             &screen,
                             &link,
                             &chol,
                             &riasm,
                             &box,
                             &tab,
                             &p2m,
                             &m2l,
                             &l2p,
                             &grid,
                             &writeByte,
                             &readByte})
    {
        if (!part->has_value())
        {
            return std::unexpected(part->error());
        }
    }

    for (const auto* array : {&q, &c3})
    {
        if (!array->has_value())
        {
            return std::unexpected(array->error());
        }
    }

    rates.pair = *pair;
    rates.q = *q;
    rates.contract = *contract;
    rates.c3 = *c3;
    rates.chol = *chol;
    rates.riasm = *riasm;
    rates.box = *box;
    rates.tab = *tab;
    rates.p2m = *p2m;
    rates.m2l = *m2l;
    rates.l2p = *l2p;
    rates.grid = *grid;
    rates.writeByte = *writeByte;
    rates.readByte = *readByte;
    return rates;
}

} // namespace

qcx::Result<CalibrationRecord> ParseCalibrationRecord(std::string_view jsonText) {
    nlohmann::json document;

    try
    { document = nlohmann::json::parse(jsonText); } catch (const nlohmann::json::parse_error& error)
    { return std::unexpected(ParseError(std::string("not valid JSON: ") + error.what())); }

    if (!document.is_object())
    {
        return std::unexpected(ParseError("the record must be a JSON object"));
    }

    std::string unknown;

    if (!OnlyKeys(document,
                  {"schema",
                   "id",
                   "supersedes",
                   "machine",
                   "build",
                   "threads",
                   "presets",
                   "n_iter",
                   "rates_ns",
                   "fit",
                   "validation",
                   "sha256_of_inputs"},
                  "record",
                  unknown))
    {
        return std::unexpected(ParseError(unknown));
    }

    CalibrationRecord record;
    auto schema = ReadString(document, "schema", "record");
    auto id = ReadString(document, "id", "record");

    if (!schema.has_value())
    {
        return std::unexpected(schema.error());
    }

    if (!id.has_value())
    {
        return std::unexpected(id.error());
    }

    if (*schema != "qcx.calibration/1")
    {
        return std::unexpected(
            ParseError("unsupported schema \"" + *schema + "\" (expected qcx.calibration/1)"));
    }

    record.schema = *schema;
    record.id = *id;

    if (document.contains("supersedes") && document["supersedes"] != nullptr)
    {
        if (!document["supersedes"].is_string())
        {
            return std::unexpected(ParseError("\"supersedes\" must be a string or null"));
        }

        record.supersedes = document["supersedes"].get<std::string>();
    }

    // Machine and build fingerprints.
    const auto machineIt = document.find("machine");

    if (machineIt == document.end() || !machineIt->is_object())
    {
        return std::unexpected(ParseError("\"machine\" must be an object"));
    }

    if (!OnlyKeys(*machineIt, {"cpu", "cores", "memory_gib", "os", "disk"}, "machine", unknown))
    {
        return std::unexpected(ParseError(unknown));
    }

    auto cpu = ReadString(*machineIt, "cpu", "machine");
    auto cores = ReadNumber(*machineIt, "cores", "machine");
    auto memory = ReadNumber(*machineIt, "memory_gib", "machine");
    auto os = ReadString(*machineIt, "os", "machine");
    auto disk = ReadString(*machineIt, "disk", "machine");

    for (const auto* part : {&cpu, &os, &disk})
    {
        if (!part->has_value())
        {
            return std::unexpected(part->error());
        }
    }

    if (!cores.has_value() || !memory.has_value() || *cores < 1.0 || std::floor(*cores) != *cores ||
        *memory < 0.0 || !std::isfinite(*memory))
    {
        return std::unexpected(
            cores.has_value() && memory.has_value()
                ? ParseError("machine cores must be a positive integer and memory_gib a finite "
                             "non-negative number")
                : ParseError(cores.has_value() ? memory.error().message : cores.error().message));
    }

    record.cpu = *cpu;
    record.cores = static_cast<std::size_t>(*cores);
    record.memoryGiB = *memory;
    record.os = *os;
    record.disk = *disk;

    const auto buildIt = document.find("build");

    if (buildIt == document.end() || !buildIt->is_object())
    {
        return std::unexpected(ParseError("\"build\" must be an object"));
    }

    if (!OnlyKeys(*buildIt,
                  {"compiler", "flags_hash", "qcx_commit", "isa", "boys", "excgrid"},
                  "build",
                  unknown))
    {
        return std::unexpected(ParseError(unknown));
    }

    auto compiler = ReadString(*buildIt, "compiler", "build");
    auto flags = ReadString(*buildIt, "flags_hash", "build");
    auto commit = ReadString(*buildIt, "qcx_commit", "build");
    auto isa = ReadString(*buildIt, "isa", "build");
    auto boys = ReadString(*buildIt, "boys", "build");
    auto excgrid = ReadString(*buildIt, "excgrid", "build");

    for (const auto* part : {&compiler, &flags, &commit, &isa, &boys, &excgrid})
    {
        if (!part->has_value())
        {
            return std::unexpected(part->error());
        }
    }

    record.compiler = *compiler;
    record.flagsHash = *flags;
    record.qcxCommit = *commit;
    record.isa = *isa;
    record.boys = *boys;
    record.excgrid = *excgrid;

    auto threads = ReadNumber(document, "threads", "record");

    if (!threads.has_value() || *threads < 1.0 || std::floor(*threads) != *threads)
    {
        return std::unexpected(threads.has_value()
                                   ? ParseError("\"threads\" must be a positive integer")
                                   : threads.error());
    }

    record.threads = static_cast<std::size_t>(*threads);

    // Presets and their rates: one rate table per listed preset, no extras.
    const auto presetsIt = document.find("presets");

    if (presetsIt == document.end() || !presetsIt->is_array() || presetsIt->empty())
    {
        return std::unexpected(ParseError("\"presets\" must be a non-empty array of strings"));
    }

    for (const auto& preset : *presetsIt)
    {
        if (!preset.is_string())
        {
            return std::unexpected(ParseError("presets entries must be strings"));
        }

        record.presets.push_back(preset.get<std::string>());
    }

    const auto ratesIt = document.find("rates_ns");

    if (ratesIt == document.end() || !ratesIt->is_object())
    {
        return std::unexpected(ParseError("\"rates_ns\" must be an object"));
    }

    if (ratesIt->size() != record.presets.size())
    {
        return std::unexpected(ParseError("\"rates_ns\" must carry exactly the listed presets"));
    }

    for (const std::string& preset : record.presets)
    {
        const auto table = ratesIt->find(preset);

        if (table == ratesIt->end())
        {
            return std::unexpected(
                ParseError("rates_ns has no table for preset \"" + preset + "\""));
        }

        auto rates = ReadRates(*table, "rates_ns." + preset);

        if (!rates.has_value())
        {
            return std::unexpected(rates.error());
        }

        record.ratesNs[preset] = *rates;
    }

    const auto iterIt = document.find("n_iter");

    if (iterIt == document.end() || !iterIt->is_object() || iterIt->empty())
    {
        return std::unexpected(ParseError("\"n_iter\" must be a non-empty object"));
    }

    for (const auto& [family, value] : iterIt->items())
    {
        if (!value.is_number_integer() || value.get<long long>() < 0)
        {
            return std::unexpected(
                ParseError("n_iter entry \"" + family + "\" must be a non-negative integer"));
        }

        record.nIter[family] = static_cast<int>(value.get<long long>());
    }

    // Fit provenance.
    const auto fitIt = document.find("fit");

    if (fitIt == document.end() || !fitIt->is_object())
    {
        return std::unexpected(ParseError("\"fit\" must be an object"));
    }

    if (!OnlyKeys(*fitIt,
                  {"estimator", "observations", "calibration_fixtures", "fixture_hashes"},
                  "fit",
                  unknown))
    {
        return std::unexpected(ParseError(unknown));
    }

    auto estimator = ReadString(*fitIt, "estimator", "fit");
    auto observations = ReadNumber(*fitIt, "observations", "fit");

    if (!estimator.has_value())
    {
        return std::unexpected(estimator.error());
    }

    if (!observations.has_value() || *observations < 0.0 ||
        std::floor(*observations) != *observations)
    {
        return std::unexpected(observations.has_value()
                                   ? ParseError("fit observations must be a non-negative integer")
                                   : observations.error());
    }

    record.estimator = *estimator;
    record.observations = static_cast<std::size_t>(*observations);

    const auto fixturesIt = fitIt->find("calibration_fixtures");
    const auto hashesIt = fitIt->find("fixture_hashes");

    if (fixturesIt == fitIt->end() || !fixturesIt->is_array() || hashesIt == fitIt->end() ||
        !hashesIt->is_array() || fixturesIt->size() != hashesIt->size())
    {
        return std::unexpected(
            ParseError("fit must carry calibration_fixtures and fixture_hashes of equal length"));
    }

    for (std::size_t i = 0; i < fixturesIt->size(); ++i)
    {
        if (!(*fixturesIt)[i].is_string() || !(*hashesIt)[i].is_string())
        {
            return std::unexpected(ParseError("fit fixture entries must be strings"));
        }

        record.fixtures.push_back((*fixturesIt)[i].get<std::string>());
        record.fixtureHashes.push_back((*hashesIt)[i].get<std::string>());
    }

    // The validation block: exactly six out-of-sample cases, with the
    // record's own maximum relative error checked against them.
    const auto validationIt = document.find("validation");

    if (validationIt == document.end() || !validationIt->is_object())
    {
        return std::unexpected(ParseError("\"validation\" must be an object"));
    }

    if (!OnlyKeys(*validationIt, {"cases", "max_rel_err"}, "validation", unknown))
    {
        return std::unexpected(ParseError(unknown));
    }

    const auto casesIt = validationIt->find("cases");

    if (casesIt == validationIt->end() || !casesIt->is_array() || casesIt->size() != 6)
    {
        return std::unexpected(ParseError("validation must carry its six out-of-sample cases; a "
                                          "record without them is not installable"));
    }

    double worst = 0.0;
    std::set<std::string> caseIds;

    for (const auto& entry : *casesIt)
    {
        if (!entry.is_object())
        {
            return std::unexpected(ParseError("validation case must be an object"));
        }

        if (!OnlyKeys(entry, {"id", "pred_s", "meas_s", "rel_err"}, "validation case", unknown))
        {
            return std::unexpected(ParseError(unknown));
        }

        auto caseId = ReadString(entry, "id", "validation case");
        auto pred = ReadNumber(entry, "pred_s", "validation case");
        auto meas = ReadNumber(entry, "meas_s", "validation case");
        auto rel = ReadNumber(entry, "rel_err", "validation case");

        if (!caseId.has_value())
        {
            return std::unexpected(caseId.error());
        }

        if (!pred.has_value() || !meas.has_value() || !rel.has_value())
        {
            return std::unexpected(ParseError("validation case numbers are missing or mistyped"));
        }

        if (*meas <= 0.0 || *rel < 0.0 || !std::isfinite(*pred) || !std::isfinite(*meas))
        {
            return std::unexpected(
                ParseError("validation case \"" + *caseId + "\" has invalid numbers"));
        }

        const double expectedRel = std::abs(*pred - *meas) / *meas;

        if (std::abs(*rel - expectedRel) > 1e-9 * std::max(1.0, expectedRel))
        {
            return std::unexpected(
                ParseError("validation case \"" + *caseId +
                           "\" rel_err disagrees with |pred_s - meas_s| / meas_s"));
        }

        if (!caseIds.insert(*caseId).second)
        {
            return std::unexpected(ParseError("duplicate validation case id \"" + *caseId + "\""));
        }

        record.validationCases.push_back(CalibrationValidationCase{*caseId, *pred, *meas, *rel});
        worst = std::max(worst, *rel);
    }

    if (caseIds != std::set<std::string>{"V1", "V2", "V3", "V4", "V5", "V6"})
    {
        return std::unexpected(ParseError("validation cases must be exactly V1..V6"));
    }

    auto maxRel = ReadNumber(*validationIt, "max_rel_err", "validation");

    if (!maxRel.has_value() || std::abs(*maxRel - worst) > 1e-12)
    {
        return std::unexpected(
            maxRel.has_value() ? ParseError("validation max_rel_err disagrees with its six cases")
                               : maxRel.error());
    }

    record.maxRelErr = *maxRel;

    auto digest = ReadString(document, "sha256_of_inputs", "record");

    const auto isHexDigit = [](char c) {
        return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f') || (c >= 'A' && c <= 'F');
    };

    if (!digest.has_value())
    {
        return std::unexpected(digest.error());
    }

    if (digest->size() != 64 || !std::all_of(digest->begin(), digest->end(), isHexDigit))
    {
        return std::unexpected(
            ParseError("\"sha256_of_inputs\" must be 64 hexadecimal characters"));
    }

    record.sha256OfInputs = *digest;
    return record;
}

} // namespace qcx::driver
