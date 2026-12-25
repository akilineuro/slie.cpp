#pragma once
#include "slie/gguf.hpp"

namespace slie {
class Tokenizer {
    struct Impl;
    std::unique_ptr<Impl> impl_;
public:
    explicit Tokenizer(const MappedModel& file);
    // Cache only a stable interior portion of trusted public text.
    Tokenizer(const MappedModel& file, std::string_view public_text);
    Tokenizer(const MappedModel& file, std::string_view public_text, bool special);
    // Borrowed IDs live as long as this tokenizer. The suffix belongs to
    // the caller and is never retained by the tokenizer.
    struct Encoding {
        std::span<const std::uint32_t> shared;
        std::vector<std::uint32_t> suffix;
    };
    Encoding encode_split(std::string_view input, bool special=false) const;
    // Model input includes a required BOS once. Raw encode() remains unframed.
    Encoding encode_prompt_split(std::string_view input, bool special=false) const;
    std::vector<std::uint32_t> encode_prompt(std::string_view input, bool special=false) const;
    std::size_t cached_prefix_bytes() const noexcept;
    ~Tokenizer();
    std::vector<std::uint32_t> encode(std::string_view input, bool special = false) const;
    // Decode a whole encoded prompt, removing a synthetic initial space when applicable.
    // For streaming generated continuations use piece() to preserve real leading spaces.
    std::string decode(std::span<const std::uint32_t> ids) const;
    std::string_view piece(std::uint32_t id) const;
    bool stop(std::uint32_t id) const;
};
}
