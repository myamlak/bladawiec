#pragma once

#include "qcx/error.hpp"
#include "qcx/tensorstore/refusals.hpp"

#include <cstdint>
#include <string>
#include <string_view>

namespace qcx::tensorstore {

/// The name of one tensor in a run: "ia-p", "b-alpha", "t2". Block file names
/// are derived from it, so it is restricted to characters every filesystem
/// accepts unchanged and compares case-sensitively nowhere.
///
/// Invariants: 1 to 48 characters of [a-z0-9-], the first a letter or digit.
/// \ingroup qcx-tensorstore
class TensorId {
public:
    /// The longest id.
    static constexpr std::size_t kMaxLength = 48;

    /// Validates an id.
    /// \param text The id.
    /// \returns The id, or tensorstore.invalid-tensor-id.
    static qcx::Result<TensorId> Create(std::string_view text) {
        bool valid = !text.empty() && text.size() <= kMaxLength && text.front() != '-';

        for (char c : text)
        {
            valid = valid && ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '-');
        }

        if (!valid)
        {
            return std::unexpected(
                Refuse(refusal::kInvalidTensorId, std::string{"'"}.append(text).append("'")));
        }

        return TensorId{std::string{text}};
    }

    /// The id text.
    /// \returns The text.
    const std::string& Text() const noexcept {
        return _text;
    }

    /// FNV-1a-64 of the text: stamped into every block file header so a file
    /// of another tensor is refused, not read.
    /// \returns The hash.
    std::uint64_t Hash() const noexcept {
        std::uint64_t hash = 0xcbf29ce484222325ull;

        for (char c : _text)
        {
            hash ^= static_cast<unsigned char>(c);
            hash *= 0x100000001b3ull;
        }

        return hash;
    }

    /// Equality by text.
    /// \param other The other id.
    /// \returns Whether the texts are equal.
    bool operator==(const TensorId& other) const noexcept = default;

private:
    explicit TensorId(std::string text) : _text(std::move(text)) {}

    std::string _text;
};

} // namespace qcx::tensorstore
