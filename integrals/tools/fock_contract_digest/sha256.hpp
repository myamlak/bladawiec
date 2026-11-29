#pragma once

/// \file
/// SHA-256 [FIPS180-4], self-contained so the digest driver builds at a
/// commit that has no tests/fixtures/acceptance.hpp (the same function).

#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

namespace qcx::tools::fockdigest {

inline std::string Sha256Hex(std::span<const std::byte> bytes) {
    static constexpr std::array<std::uint32_t, 64> k{
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1, 0x923f82a4,
        0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3, 0x72be5d74, 0x80deb1fe,
        0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786, 0x0fc19dc6, 0x240ca1cc, 0x2de92c6f,
        0x4a7484aa, 0x5cb0a9dc, 0x76f988da, 0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7,
        0xc6e00bf3, 0xd5a79147, 0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc,
        0x53380d13, 0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070, 0x19a4c116,
        0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a, 0x5b9cca4f, 0x682e6ff3,
        0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208, 0x90befffa, 0xa4506ceb, 0xbef9a3f7,
        0xc67178f2};
    std::array<std::uint32_t, 8> h{0x6a09e667,
                                   0xbb67ae85,
                                   0x3c6ef372,
                                   0xa54ff53a,
                                   0x510e527f,
                                   0x9b05688c,
                                   0x1f83d9ab,
                                   0x5be0cd19};
    const auto rotr = [](std::uint32_t x, int n) { return (x >> n) | (x << (32 - n)); };

    std::vector<std::uint8_t> message(bytes.size());

    for (std::size_t i = 0; i < bytes.size(); ++i)
    {
        message[i] = static_cast<std::uint8_t>(bytes[i]);
    }

    const std::uint64_t bitLength = static_cast<std::uint64_t>(bytes.size()) * 8u;
    message.push_back(0x80);

    while (message.size() % 64 != 56)
    {
        message.push_back(0);
    }

    for (int shift = 56; shift >= 0; shift -= 8)
    {
        message.push_back(static_cast<std::uint8_t>(bitLength >> shift));
    }

    for (std::size_t chunk = 0; chunk < message.size(); chunk += 64)
    {
        std::array<std::uint32_t, 64> w{};

        for (std::size_t t = 0; t < 16; ++t)
        {
            w[t] = (std::uint32_t{message[chunk + 4 * t]} << 24) |
                   (std::uint32_t{message[chunk + 4 * t + 1]} << 16) |
                   (std::uint32_t{message[chunk + 4 * t + 2]} << 8) |
                   std::uint32_t{message[chunk + 4 * t + 3]};
        }

        for (std::size_t t = 16; t < 64; ++t)
        {
            const std::uint32_t s0 = rotr(w[t - 15], 7) ^ rotr(w[t - 15], 18) ^ (w[t - 15] >> 3);
            const std::uint32_t s1 = rotr(w[t - 2], 17) ^ rotr(w[t - 2], 19) ^ (w[t - 2] >> 10);
            w[t] = w[t - 16] + s0 + w[t - 7] + s1;
        }

        std::array<std::uint32_t, 8> v = h;

        for (std::size_t t = 0; t < 64; ++t)
        {
            const std::uint32_t s1 = rotr(v[4], 6) ^ rotr(v[4], 11) ^ rotr(v[4], 25);
            const std::uint32_t choice = (v[4] & v[5]) ^ (~v[4] & v[6]);
            const std::uint32_t t1 = v[7] + s1 + choice + k[t] + w[t];
            const std::uint32_t s0 = rotr(v[0], 2) ^ rotr(v[0], 13) ^ rotr(v[0], 22);
            const std::uint32_t majority = (v[0] & v[1]) ^ (v[0] & v[2]) ^ (v[1] & v[2]);
            const std::uint32_t t2 = s0 + majority;
            v = {t1 + t2, v[0], v[1], v[2], v[3] + t1, v[4], v[5], v[6]};
        }

        for (std::size_t i = 0; i < 8; ++i)
        {
            h[i] += v[i];
        }
    }

    std::string hex;
    hex.reserve(64);
    static constexpr char kDigits[] = "0123456789abcdef";

    for (const std::uint32_t word : h)
    {
        for (int shift = 28; shift >= 0; shift -= 4)
        {
            hex += kDigits[(word >> shift) & 0xF];
        }
    }

    return hex;
}

} // namespace qcx::tools::fockdigest
