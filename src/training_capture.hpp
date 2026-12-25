#pragma once
#include "slie/loss.hpp"
#include <algorithm>
#include <stdexcept>
#include <numeric>

namespace slie::training {
using namespace std;

struct Example {
    uint32_t first;
    vector<uint32_t> ids;
};
struct Data {
    vector<Example> examples;
    Digest recipe;
};

struct Position {
    vector<float> feature,logits;
    uint32_t target;
    bool first;
    const Qwen2* projection;
    Precision precision;
    size_t batch_size;
};
struct CaptureStats {
    size_t packed=0,positions=0;
};

inline vector<Position> capture(const Qwen2& model,const Data& data,Precision precision,size_t feature_only,bool recompute,
                                size_t pack_last,CaptureStats& stats) {
    if (pack_last && (!recompute || feature_only || pack_last>data.examples.size()))
        throw invalid_argument("invalid replay packing");
    const size_t h=model.config().hidden;
    vector<Position> rows;
    KVPool pool(model,uint64_t(model.config().context)+15,precision,1ULL<<30);
    // A capture owns one private sequence. Never carry KV across jobs or
    // activation precisions. Only reuse complete, identically batched blocks
    // from the preceding prefill, excluding its supervised positions.
    static_assert(Sequence::prefill_block%KVPool::page_tokens==0);
    Sequence seq(pool);
    span<const uint32_t> previous;
    for (size_t index=0;index<data.examples.size();++index) {
        const auto& ex=data.examples[index];
        const auto remaining=data.examples.size()-index;
        const bool replay=remaining<=feature_only;
        auto prefix=span(ex.ids).first(ex.first-1);
        auto match=ranges::mismatch(previous,prefix);
        auto common=size_t(match.in1-previous.begin());
        auto keep=uint32_t(common/Sequence::prefill_block)*Sequence::prefill_block;
        seq.rewind_pages(keep);
        if (prefix.size()>keep) seq.prefill(prefix.subspan(keep),false);
        previous=prefix;
        stats.positions+=prefix.size()-keep;
        // Only consecutive, strictly nested one-target records may share a
        // causal forward pass. Keep the original target order and preserve
        // individual output projections. Never pack across the repair split.
        size_t last=index;
        if (remaining<=pack_last && ex.ids.size()==size_t(ex.first)+1) {
            while (last+1<data.examples.size()) {
                const auto& left=data.examples[last];
                const auto& right=data.examples[last+1];
                if (right.ids.size()!=size_t(right.first)+1 || right.first<=left.first ||
                    !equal(left.ids.begin(),left.ids.end(),right.ids.begin())) break;
                ++last;
            }
        }
        if (last!=index) {
            const auto& longest=data.examples[last];
            stats.packed+=last-index;
            stats.positions+=longest.first-prefix.size();
            size_t next=index;
            for (size_t start=prefix.size();start<longest.first;) {
                const size_t end=min<size_t>(longest.first,start+Sequence::prefill_block);
                const auto begin=next;
                vector<BatchItem> items;
                for (size_t t=start;t<end;++t) {
                    bool select=next<=last && t+1==data.examples[next].first;
                    items.push_back({seq,longest.ids[t],select});
                    if (select) ++next;
                }
                auto features=Sequence::batch_features(items);
                if (features.size()!=(next-begin)*h) throw logic_error("missing packed features");
                for (size_t j=begin;j<next;++j) {
                    auto x=span(features).subspan((j-begin)*h,h);
                    rows.push_back({{x.begin(),x.end()},{},data.examples[j].ids.back(),true,&model,precision,1});
                }
                start=end;
            }
            if (next!=last+1) throw logic_error("incomplete replay chain");
            index=last;
            continue;
        }
        stats.positions+=ex.ids.size()-ex.first;
        for (size_t start=ex.first;start<ex.ids.size();) {
            size_t n=min<size_t>(16,ex.ids.size()-start);
            vector<BatchItem> batch;
            for (size_t j=0;j<n;++j) batch.push_back({seq,ex.ids[start+j-1]});
            vector<float> features;
            vector<vector<float>> logits;
            if (replay || recompute) features=Sequence::batch_features(batch);
            else logits=Sequence::batch(batch,&features);
            for (size_t j=0;j<n;++j) {
                auto x=span(features).subspan(j*h,h);
                rows.push_back({{x.begin(),x.end()},(replay || recompute) ? vector<float>{} : std::move(logits[j]),
                                ex.ids[start+j],start+j==ex.first,recompute && !replay ? &model : nullptr,
                                precision,j==0 ? n : 0});
            }
            start+=n;
        }
    }
    return rows;
}

// Capture single-target rows in prefix order, then restore the exact input
// order before the caller splits repair examples from replay constraints.
// No supervised label is fed into a shorter prefix's hidden state.
inline vector<Position> capture_prefixes(const Qwen2& model,const Data& data,Precision precision,
                                         CaptureStats& stats) {
    const auto& examples=data.examples;
    if (examples.empty() || ranges::any_of(examples,[](const Example& ex) {
            return !ex.first || ex.ids.size()!=size_t(ex.first)+1;
        })) throw invalid_argument("prefix packing requires one target per example");
    vector<size_t> order(examples.size());
    iota(order.begin(),order.end(),size_t{0});
    ranges::sort(order,[&](size_t a,size_t b){ return examples[a].ids<examples[b].ids; });
    Data sorted{};
    sorted.examples.reserve(order.size());
    for (auto i:order) sorted.examples.push_back(examples[i]);
    auto rows=capture(model,sorted,precision,0,true,order.size(),stats);
    if (rows.size()!=order.size()) throw logic_error("invalid prefix capture count");
    vector<Position> restored(rows.size());
    for (size_t i=0;i<rows.size();++i) restored[order[i]]=std::move(rows[i]);
    return restored;
}

} // namespace slie::training
