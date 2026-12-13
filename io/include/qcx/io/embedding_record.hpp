#pragma once

#include "qcx/error.hpp"
#include "qcx/integrals/point_charges.hpp"

#include <array>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

/// \file
/// The electrostatic-embedding block of the run record: the charge list
/// (position, charge, Gaussian exponent), the uniform field and its origin,
/// the kernel, the term-list digest the reference was stamped with, and the
/// force on the charges. Every key is written and every key is required on
/// read: a record that omits one is refused by name, never completed with a
/// default. The digest is recomputed from the charges and the field on read,
/// so a record whose numbers were edited after the run is refused.

namespace qcx::io {

/// Refused: a required key is absent.
inline constexpr std::string_view kRefusalEmbeddingKeyMissing = "io.embedding-key-missing";
/// Refused: a key the schema does not define.
inline constexpr std::string_view kRefusalEmbeddingKeyUnknown = "io.embedding-key-unknown";
/// Refused: a value of the wrong type, length or domain.
inline constexpr std::string_view kRefusalEmbeddingValueInvalid = "io.embedding-value-invalid";
/// Refused: the stored digest is not the digest of the stored charges and field.
inline constexpr std::string_view kRefusalEmbeddingDigestMismatch = "io.embedding-digest-mismatch";
/// Refused: a record with neither charges nor a field (no embedding to record).
inline constexpr std::string_view kRefusalEmbeddingEmpty = "io.embedding-empty";

/// One external charge as recorded.
/// \ingroup qcx-io
struct RunEmbeddingCharge {
    std::array<double, 3> positionBohr{}; ///< Bohr.
    double charge = 0.0; ///< e.
    double gaussianExponent = 0.0; ///< Bohr^-2; 0 is a point charge.
};

/// The embedding block (`"embedding"` inside `"total_gradient"`).
/// \ingroup qcx-io
struct RunEmbeddingRecord {
    std::vector<RunEmbeddingCharge> charges; ///< In term order; may be empty with a field.
    std::optional<qcx::integrals::UniformField> field; ///< Absent: serialized as null.
    std::string kernel; ///< "coulomb" (the only built kernel).
    std::string digest; ///< The term-list digest, 16 lower-case hex digits.
    /// Always false: the charges' mutual energy is not in any recorded energy.
    bool chargeChargeEnergyIncluded = false;
    std::vector<double> externalGradient; ///< dE/dC, 3 per charge, Hartree/Bohr.
    double constantEnergyHartree = 0.0; ///< The terms' density-free energy.
};

/// \param digest A term-list digest.
/// \returns The 16-digit lower-case hex form.
/// \ingroup qcx-io
std::string FormatEmbeddingDigest(std::uint64_t digest);

/// The digest the term list built from \p charges and \p field carries:
/// point charges first (when any), then the field (when present).
/// \param charges The charges (empty for none).
/// \param field The field, if any.
/// \returns The digest, or an Error from the charge set's validation.
/// \ingroup qcx-io
qcx::Result<std::uint64_t> EmbeddingDigest(
    const std::vector<RunEmbeddingCharge>& charges,
    const std::optional<qcx::integrals::UniformField>& field);

/// Serializes the block as a JSON object (2-space indent).
/// \param record The record.
/// \returns The JSON text.
/// \ingroup qcx-io
std::string SerializeEmbeddingRecordJson(const RunEmbeddingRecord& record);

/// Reads and validates a block: every key present, no unknown key, every
/// value in its domain, and the digest equal to the one recomputed from the
/// charges and the field.
/// \param text The JSON object.
/// \returns The record, or an Error whose message starts with the refusal id.
/// \ingroup qcx-io
qcx::Result<RunEmbeddingRecord> ValidateEmbeddingRecordJson(std::string_view text);

} // namespace qcx::io
