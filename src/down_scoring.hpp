#pragma once
#include "slie/loss.hpp"
#include <algorithm>
#include <stdexcept>

namespace slie::diagnostics {
inline void validate_comparison(const Qwen2& model, std::span<const std::uint32_t> ids,
        std::size_t first, std::span<const FinalDownAdapter::Ptr> adapters, bool choices) {
    const auto& cfg=model.config();
    if (adapters.size()>8)
        throw std::invalid_argument("expected at most 8 final FFN adapters");
    for (const auto& adapter:adapters)
        if (!adapter || &adapter->model()!=&model)
            throw std::invalid_argument("wrong final FFN model instance");
    if (!first || first>=ids.size() || (choices ? first>=cfg.context : ids.size()>cfg.context))
        throw std::invalid_argument("invalid comparison prefix or length");
    if (choices) {
        if (ids.size()-first>32) throw std::invalid_argument("too many choices");
        for (std::size_t i=first;i<ids.size();++i) {
            auto previous=ids.subspan(first,i-first);
            if (std::ranges::find(previous,ids[i])!=previous.end())
                throw std::invalid_argument("duplicate choice");
        }
    }
    for (auto id:ids)
        if (id>=cfg.vocab) throw std::invalid_argument("invalid score token ID");
}

inline void append_choices(std::span<const float> logits,std::span<const std::uint32_t> choices,
                           std::vector<TokenLoss>& output) {
    // Keep the full-vocabulary normalizer even if all choices are unlikely.
    const auto best=std::uint32_t(std::max_element(logits.begin(),logits.end())-logits.begin());
    const auto minimum=cross_entropy(logits,best).nll;
    for (auto id:choices)
        output.push_back({id,best,(double(logits[best])-logits[id])+minimum});
}
}
