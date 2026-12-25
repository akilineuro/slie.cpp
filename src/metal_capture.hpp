#pragma once
#include "training_capture.hpp"
#include "slie/metal.hpp"

namespace slie::training {

// Keep native Metal logits: reprojecting the features on CPU would change the
// constraints. Only replay features survive after each protected position.
inline vector<Position> capture_metal(const Qwen2& model,const Data& data,size_t protect) {
    if (!protect || protect>=data.examples.size()) throw invalid_argument("invalid Metal replay split");
    const auto& cfg=model.config();
    size_t longest=0;
    for (const auto& ex:data.examples) {
        if (!ex.first || ex.first>=ex.ids.size() || ex.ids.size()>cfg.context)
            throw invalid_argument("invalid Metal capture example");
        longest=max(longest,ex.ids.size());
    }
    constexpr size_t page=MetalKVPool::page_tokens;
    MetalModel gpu(model);
    MetalKVPool pool(gpu,(longest+page-1)/page*page,1ULL<<30,{},KVFormat::BF16);
    MetalSequence seq(pool,uint32_t(longest));
    vector<Position> out;
    for (size_t i=0;i<data.examples.size();++i) {
        const auto& ex=data.examples[i];
        const bool replay=i>=data.examples.size()-protect;
        seq.reset();
        size_t cursor=0;
        for (size_t pos=ex.first;pos<ex.ids.size();++pos) {
            vector<float> feature(cfg.hidden);
            vector<float> logits;
            while (cursor<pos) {
                const size_t n=min(pos-cursor,page-cursor%page);
                MetalPrompt item{seq,span(ex.ids).subspan(cursor,n)};
                cursor+=n;
                if (cursor!=pos) MetalSequence::prefill_batch({&item,1},false);
                else {
                    auto rows=MetalSequence::capture_batch({&item,1},feature);
                    if (!replay) logits=std::move(rows.front());
                }
            }
            // Null projection selects stored logits. The CPU precision field
            // is only consulted for rows that request CPU recomputation.
            out.push_back({std::move(feature),std::move(logits),ex.ids[pos],pos==ex.first,
                           nullptr,Precision::Float,1});
        }
    }
    return out;
}
}
