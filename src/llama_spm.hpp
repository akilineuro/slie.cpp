#pragma once
#include "slie/gguf.hpp"
#include <array>
#include <unordered_map>

namespace slie::detail {
// Classical Llama SentencePiece BPE only. The owning tokenizer keeps pieces stable.
class LlamaSpm {
    using Id = std::uint32_t;
    std::unordered_map<std::string_view, Id> normal_;
    std::array<Id, 256> bytes_;
    std::vector<float> scores_;
    bool prefix_=true;
    std::size_t longest_ = 0;
public:
    LlamaSpm(const MappedModel&, std::span<const std::string_view> vocabulary,
             std::vector<std::string>& pieces, std::vector<Id>& specials);
    void encode(std::string_view text, std::vector<Id>& out) const;
};
}
