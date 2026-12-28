#pragma once

/// \file
/// Incremental SHA-256 over canonical logical byte streams for the F1
/// certificate digests. Doubles are encoded by their IEEE-754 binary64 bit
/// pattern (preserving the sign of zero); non-finite doubles are rejected by
/// the caller through the boolean return of Double().

#include <Eigen/Core>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace qcx::properties::internal {

/// Incremental FIPS 180-4 SHA-256 hasher.
class F1Sha256 {
public:
    F1Sha256() noexcept;

    /// Adds raw bytes to the stream.
    /// \param data Byte pointer.
    /// \param size Byte count.
    void Bytes(const void* data, std::size_t size) noexcept;

    /// Adds a little-endian 64-bit integer.
    /// \param value The integer.
    void U64(std::uint64_t value) noexcept;

    /// Adds a signed 64-bit integer.
    /// \param value The integer.
    void I64(std::int64_t value) noexcept;

    /// Adds a 32-bit integer.
    /// \param value The integer.
    void Int(int value) noexcept;

    /// Adds a boolean byte.
    /// \param value The flag.
    void Bool(bool value) noexcept;

    /// Adds a finite binary64 bit pattern, preserving signed zero.
    /// \param value The value to add.
    /// \returns False (and adds nothing) when value is NaN or infinity.
    bool Double(double value) noexcept;

    /// Adds a length-prefixed string.
    /// \param value The string.
    void String(std::string_view value) noexcept;

    /// Adds a version and kind prefix followed by dimensions.
    /// \param version Stream format version.
    /// \param kind Logical stream kind.
    // NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
    void Header(std::string_view version, std::string_view kind) noexcept;

    /// Adds a matrix in row-major logical order.
    /// \param matrix The matrix.
    /// \returns False when any entry is non-finite.
    bool Matrix(const Eigen::MatrixXd& matrix) noexcept;

    /// Finishes the hash.
    /// \returns The 64-character lowercase hexadecimal digest.
    [[nodiscard]] std::string Hex();

    /// Finishes and prefixes the digest with "sha256:".
    /// \returns The prefixed digest.
    [[nodiscard]] std::string PrefixedHex();

private:
    void Transform(const std::uint8_t* block) noexcept;
    void Finalize() noexcept;

    std::array<std::uint32_t, 8> _state{};
    std::array<std::uint8_t, 64> _buffer{};
    std::size_t _bufferSize = 0;
    std::uint64_t _totalBytes = 0;
    bool _finalized = false;
};

} // namespace qcx::properties::internal
