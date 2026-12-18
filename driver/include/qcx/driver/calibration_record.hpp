#pragma once

/// \file
/// The planner's calibration record (`qcx.calibration/1`): the per-unit rates
/// one measured calibration supplies to the plan cost model, the machine and
/// build fingerprint it is valid for, and the validation residuals it carries.
///
/// A record is one immutable JSON file per preset family. The parser is
/// strict: the schema word must be `qcx.calibration/1`, every required block
/// must be present with the stated types, rates are decimal strings parsed
/// exactly (std::from_chars, full consumption), and the validation block must
/// carry its six out-of-sample residuals - a record without them is not
/// installable. No record is installed in this tree yet; the plan's fallback
/// path runs and claims no prediction.

#include "qcx/error.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace qcx::driver {

/// One preset's per-unit rates, in nanoseconds per counted unit.
/// Public aggregate: the fields are the schema. A rate is meaningful only in
/// the unit its comment states; the plan's counted units are defined in
/// qcx/integrals/plan_counts.hpp.
/// \ingroup qcx-driver
struct CalibrationRates {
    double pair = 0.0; ///< ns per canonical shell pair.
    std::array<double, 9> q{}; ///< ns per quartet work unit, bucketed (direct and QFMM near).
    double contract = 0.0; ///< ns per contraction visit.
    double screen = 0.0; ///< ns per screened candidate quartet.
    double link = 0.0; ///< ns per LinK walk visit.
    std::array<double, 9> c3{}; ///< ns per 3-index work unit, bucketed.
    double chol = 0.0; ///< ns per metric Cholesky unit.
    double riasm = 0.0; ///< ns per RI assembly unit.
    double box = 0.0; ///< ns per octree box.
    double tab = 0.0; ///< ns per translation-table entry.
    double p2m = 0.0; ///< ns per P2M term.
    double m2l = 0.0; ///< ns per M2L term.
    double l2p = 0.0; ///< ns per L2P term.
    double grid = 0.0; ///< ns per grid point x significant basis function (reported, not ranked).
    double writeByte = 0.0; ///< ns per stored byte written.
    double readByte = 0.0; ///< ns per stored byte read.
};

/// One validation case of a calibration record (one of the six out-of-sample
/// cases the record publishes): the predicted and measured Fock-build
/// seconds and the relative error between them.
/// Public aggregate: the fields are the schema.
/// \ingroup qcx-driver
struct CalibrationValidationCase {
    std::string id; ///< "V1".."V6".
    double predSeconds = 0.0; ///< Predicted Fock-build seconds.
    double measSeconds = 0.0; ///< Measured Fock-build seconds (warm median of 3).
    double relErr = 0.0; ///< |pred - meas| / meas.
};

/// The parsed `qcx.calibration/1` record.
/// \ingroup qcx-driver
struct CalibrationRecord {
    std::string schema; ///< "qcx.calibration/1".
    std::string id; ///< Immutable record identifier.
    std::optional<std::string> supersedes; ///< The id this record replaces, or nullopt.
    // Machine fingerprint.
    std::string cpu; ///< CPU description.
    std::size_t cores = 0; ///< Physical core count.
    double memoryGiB = 0.0; ///< Memory size.
    std::string os; ///< Operating system.
    std::string disk; ///< Storage device class.
    // Build fingerprint.
    std::string compiler; ///< Compiler name and version.
    std::string flagsHash; ///< Build flags hash.
    std::string qcxCommit; ///< qcx commit the record was measured at.
    std::string isa; ///< ISA tier ("avx2", "baseline", ...).
    std::string boys; ///< Boys library version.
    std::string excgrid; ///< excgrid pin version.
    std::size_t threads = 0; ///< Thread count the rates were measured at.
    std::vector<std::string> presets; ///< Presets present in ratesNs.
    std::map<std::string, int> nIter; ///< Median SCF iterations per method family.
    std::map<std::string, CalibrationRates> ratesNs; ///< Per-preset rates, ns per unit.
    // Fit provenance.
    std::string estimator; ///< Estimator name (e.g. "nnls-logres").
    std::size_t observations = 0; ///< Batch observations the fit used.
    std::vector<std::string> fixtures; ///< Calibration fixture names.
    std::vector<std::string> fixtureHashes; ///< Their content hashes.
    // Validation (out-of-sample) residuals: exactly six cases.
    std::vector<CalibrationValidationCase> validationCases;
    double maxRelErr = 0.0; ///< The record's stated maximum relative error.
    std::string sha256OfInputs; ///< Digest of the record's fit inputs.
};

/// Parses a calibration record from its JSON text. Strict: unknown top-level
/// keys, a wrong schema, missing fields, wrong types, a rate string that is
/// not a complete finite decimal, or a validation block without its six cases
/// all fail.
/// \param jsonText The record file's bytes.
/// \returns The record, or an Error (kInvalidArgument) naming the first
/// problem.
/// \ingroup qcx-driver
qcx::Result<CalibrationRecord> ParseCalibrationRecord(std::string_view jsonText);

} // namespace qcx::driver
