#pragma once
#include "down_scoring.hpp"
#include "slie/metal.hpp"

namespace slie::diagnostics {
// Separate histories exercise the serving kernels for every version. The
// arena and adapter uploads live for the whole input file.
class MetalDownScorer {
    MetalModel gpu_;
    MetalKVPool pool_;
    std::vector<std::unique_ptr<MetalSequence>> versions_;
public:
    MetalDownScorer(const Qwen2& model,std::span<const FinalDownAdapter::Ptr> adapters,
                    std::uint32_t context)
        : gpu_(model), pool_(gpu_,((context+63ULL)/64)*64*(1+adapters.size()),1ULL<<30) {
        versions_.push_back(std::make_unique<MetalSequence>(pool_,context));
        for (const auto& edit:adapters)
            versions_.push_back(std::make_unique<MetalSequence>(pool_,context,
                std::make_shared<MetalAdapter>(gpu_,*edit)));
    }

    // Caller validated all input rows before allocating GPU storage.
    std::vector<std::vector<TokenLoss>> score(std::span<const std::uint32_t> ids,
                                            std::size_t first,bool choices) {
        std::vector<std::vector<TokenLoss>> result(versions_.size());
        for (auto& seq:versions_) seq->reset();
        std::size_t consumed=0;
        const auto end=choices ? first : ids.size()-1;
        while (consumed<end) {
            // Never cross a page in one batch. After the prompt each
            // teacher-forced token consumes one new position per version.
            constexpr auto page=MetalKVPool::page_tokens;
            const auto n=consumed<first ? std::min(first-consumed,page-consumed%page) : 1;
            const auto width=std::min(versions_.size(),MetalSequence::prompt_positions/n);
            const bool emit=consumed+n>=first;
            for (std::size_t start=0;start<versions_.size();start+=width) {
                std::vector<MetalPrompt> batch;
                for (auto v=start;v<std::min(start+width,versions_.size());++v)
                    batch.push_back({*versions_[v],ids.subspan(consumed,n)});
                const auto rows=MetalSequence::prefill_batch(batch,emit);
                if (!emit) continue;
                for (std::size_t i=0;i<rows.size();++i) {
                    auto& out=result[start+i];
                    if (choices) append_choices(rows[i],ids.subspan(first),out);
                    else out.push_back(cross_entropy(rows[i],ids[consumed+n]));
                }
            }
            consumed+=n;
        }
        return result;
    }
};
}
