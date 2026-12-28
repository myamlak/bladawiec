#include "internal/f1_sha256.hpp"

#include <Eigen/Core>
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstdio>
#include <cstring>

namespace qcx::properties::internal {

namespace {

constexpr std::array<std::uint32_t, 64> kRoundConstants{
    0x428a2f98U, 0x71374491U, 0xb5c0fbcfU, 0xe9b5dba5U, 0x3956c25bU, 0x59f111f1U, 0x923f82a4U,
    0xab1c5ed5U, 0xd807aa98U, 0x12835b01U, 0x243185beU, 0x550c7dc3U, 0x72be5d74U, 0x80deb1feU,
    0x9bdc06a7U, 0xc19bf174U, 0xe49b69c1U, 0xefbe4786U, 0x0fc19dc6U, 0x240ca1ccU, 0x2de92c6fU,
    0x4a7484aaU, 0x5cb0a9dcU, 0x76f988daU, 0x983e5152U, 0xa831c66dU, 0xb00327c8U, 0xbf597fc7U,
    0xc6e00bf3U, 0xd5a79147U, 0x06ca6351U, 0x14292967U, 0x27b70a85U, 0x2e1b2138U, 0x4d2c6dfcU,
    0x53380d13U, 0x650a7354U, 0x766a0abbU, 0x81c2c92eU, 0x92722c85U, 0xa2bfe8a1U, 0xa81a664bU,
    0xc24b8b70U, 0xc76c51a3U, 0xd192e819U, 0xd6990624U, 0xf40e3585U, 0x106aa070U, 0x19a4c116U,
    0x1e376c08U, 0x2748774cU, 0x34b0bcb5U, 0x391c0cb3U, 0x4ed8aa4aU, 0x5b9cca4fU, 0x682e6ff3U,
    0x748f82eeU, 0x78a5636fU, 0x84c87814U, 0x8cc70208U, 0x90befffaU, 0xa4506cebU, 0xbef9a3f7U,
    0xc67178f2U};

std::uint32_t RotateRight(std::uint32_t value, unsigned int count) noexcept {
    return (value >> count) | (value << (32U - count));
}

} // namespace

F1Sha256::F1Sha256() noexcept {
    _state = {0x6a09e667U,
              0xbb67ae85U,
              0x3c6ef372U,
              0xa54ff53aU,
              0x510e527fU,
              0x9b05688cU,
              0x1f83d9abU,
              0x5be0cd19U};
}

void F1Sha256::Transform(const std::uint8_t* block) noexcept {
    std::array<std::uint32_t, 64> schedule{};

    for (std::size_t index = 0; index < 16; ++index)
    {
        schedule[index] = (static_cast<std::uint32_t>(block[4 * index]) << 24U) |
                          (static_cast<std::uint32_t>(block[4 * index + 1]) << 16U) |
                          (static_cast<std::uint32_t>(block[4 * index + 2]) << 8U) |
                          static_cast<std::uint32_t>(block[4 * index + 3]);
    }

    for (std::size_t index = 16; index < 64; ++index)
    {
        const std::uint32_t s0 = RotateRight(schedule[index - 15], 7U) ^
                                 RotateRight(schedule[index - 15], 18U) ^
                                 (schedule[index - 15] >> 3U);
        const std::uint32_t s1 = RotateRight(schedule[index - 2], 17U) ^
                                 RotateRight(schedule[index - 2], 19U) ^
                                 (schedule[index - 2] >> 10U);
        schedule[index] = schedule[index - 16] + s0 + schedule[index - 7] + s1;
    }

    std::uint32_t a = _state[0];
    std::uint32_t b = _state[1];
    std::uint32_t c = _state[2];
    std::uint32_t d = _state[3];
    std::uint32_t e = _state[4];
    std::uint32_t f = _state[5];
    std::uint32_t g = _state[6];
    std::uint32_t h = _state[7];

    for (std::size_t index = 0; index < 64; ++index)
    {
        const std::uint32_t s1 = RotateRight(e, 6U) ^ RotateRight(e, 11U) ^ RotateRight(e, 25U);
        const std::uint32_t choice = (e & f) ^ ((~e) & g);
        const std::uint32_t temp1 = h + s1 + choice + kRoundConstants[index] + schedule[index];
        const std::uint32_t s0 = RotateRight(a, 2U) ^ RotateRight(a, 13U) ^ RotateRight(a, 22U);
        const std::uint32_t majority = (a & b) ^ (a & c) ^ (b & c);
        const std::uint32_t temp2 = s0 + majority;
        h = g;
        g = f;
        f = e;
        e = d + temp1;
        d = c;
        c = b;
        b = a;
        a = temp1 + temp2;
    }

    _state[0] += a;
    _state[1] += b;
    _state[2] += c;
    _state[3] += d;
    _state[4] += e;
    _state[5] += f;
    _state[6] += g;
    _state[7] += h;
}

void F1Sha256::Bytes(const void* data, std::size_t size) noexcept {
    if (_finalized || size == 0)
    {
        return;
    }

    const auto* bytes = static_cast<const std::uint8_t*>(data);
    _totalBytes += static_cast<std::uint64_t>(size);
    std::size_t offset = 0;

    while (offset < size)
    {
        const std::size_t take = std::min(64 - _bufferSize, size - offset);
        std::memcpy(_buffer.data() + _bufferSize, bytes + offset, take);
        _bufferSize += take;
        offset += take;

        if (_bufferSize == 64)
        {
            Transform(_buffer.data());
            _bufferSize = 0;
        }
    }
}

void F1Sha256::U64(std::uint64_t value) noexcept {
    std::array<std::uint8_t, 8> bytes{};

    for (std::size_t index = 0; index < 8; ++index)
    {
        bytes[index] = static_cast<std::uint8_t>((value >> (8U * index)) & 0xffU);
    }

    Bytes(bytes.data(), bytes.size());
}

void F1Sha256::I64(std::int64_t value) noexcept {
    U64(static_cast<std::uint64_t>(value));
}

void F1Sha256::Int(int value) noexcept {
    I64(static_cast<std::int64_t>(value));
}

void F1Sha256::Bool(bool value) noexcept {
    const std::uint8_t byte = value ? 1U : 0U;
    Bytes(&byte, 1);
}

bool F1Sha256::Double(double value) noexcept {
    if (!std::isfinite(value))
    {
        return false;
    }

    U64(std::bit_cast<std::uint64_t>(value));
    return true;
}

void F1Sha256::String(std::string_view value) noexcept {
    U64(static_cast<std::uint64_t>(value.size()));
    Bytes(value.data(), value.size());
}

// NOLINTNEXTLINE(bugprone-easily-swappable-parameters)
void F1Sha256::Header(std::string_view version, std::string_view kind) noexcept {
    String(version);
    String(kind);
}

bool F1Sha256::Matrix(const Eigen::MatrixXd& matrix) noexcept {
    U64(static_cast<std::uint64_t>(matrix.rows()));
    U64(static_cast<std::uint64_t>(matrix.cols()));

    for (Eigen::Index row = 0; row < matrix.rows(); ++row)
    {
        for (Eigen::Index col = 0; col < matrix.cols(); ++col)
        {
            if (!Double(matrix(row, col)))
            {
                return false;
            }
        }
    }

    return true;
}

void F1Sha256::Finalize() noexcept {
    if (_finalized)
    {
        return;
    }

    const std::uint64_t bitLength = _totalBytes * 8ULL;
    _buffer[_bufferSize++] = 0x80U;

    if (_bufferSize > 56)
    {
        std::memset(_buffer.data() + _bufferSize, 0, 64 - _bufferSize);
        Transform(_buffer.data());
        _bufferSize = 0;
    }

    std::memset(_buffer.data() + _bufferSize, 0, 56 - _bufferSize);

    for (std::size_t index = 0; index < 8; ++index)
    {
        _buffer[56 + index] = static_cast<std::uint8_t>((bitLength >> (56U - 8U * index)) & 0xffU);
    }

    Transform(_buffer.data());
    _finalized = true;
}

std::string F1Sha256::Hex() {
    Finalize();
    char buffer[65] = {};

    for (std::size_t index = 0; index < 8; ++index)
    {
        std::snprintf(buffer + 8 * index, 9, "%08x", static_cast<unsigned int>(_state[index]));
    }

    return std::string(buffer, 64);
}

std::string F1Sha256::PrefixedHex() {
    return "sha256:" + Hex();
}

} // namespace qcx::properties::internal
