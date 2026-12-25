#pragma once
#include "slie/loss.hpp"
#include "slie/metal.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>

namespace slie::diagnostics {
using namespace std;

// Local, single-job teacher forcing. Only the input tokens advance KV.
// The output of each version is scored at the same canonical positions.
struct Probe {
    const Qwen2& model;
    const vector<vector<uint32_t>>& records;
    const vector<size_t>& starts;
    const vector<OutputAdapter::Ptr>& heads;
    const vector<uint64_t>& targets;

    void header() const {
        cout<<setprecision(15)<<"row\tposition\tadapter\ttarget\tpredicted\tnll\ttop_score";
        for (auto id:targets) cout<<"\tscore_"<<id;
        cout<<'\n';
    }

    void emit(size_t i,size_t pos,size_t head,span<const float> scores) const {
        auto loss=cross_entropy(scores,records[i][pos]);
        cout<<i<<'\t'<<pos<<'\t'<<(head ? hex_digest(heads[head-1]->id()) : "base")
            <<'\t'<<loss.target<<'\t'<<loss.predicted<<'\t'<<loss.nll<<'\t'<<scores[loss.predicted];
        for (auto id:targets) cout<<'\t'<<scores[id];
        cout<<'\n';
    }

    vector<size_t> positions(size_t i) const {
        vector<size_t> result;
        for (size_t k=starts[i];k<records[i].size();++k)
            if (ranges::find(targets,records[i][k])!=targets.end()) result.push_back(k);
        return result;
    }

    void cpu() const {
        const auto& c=model.config();
        KVPool pool(model,uint64_t(c.context)+15,Precision::Q8,1ULL<<30);
        Sequence seq(pool);
        span<const uint32_t> previous;
        header();
        for (size_t i=0;i<records.size();++i) {
            auto selected=positions(i);
            if (selected.empty()) continue;
            auto row=span(records[i]);
            // Reuse only matching whole blocks from the preceding prefill.
            auto prompt=row.first((selected.front()-1)/Sequence::prefill_block*Sequence::prefill_block);
            auto common=size_t(ranges::mismatch(previous,prompt).in1-previous.begin());
            auto keep=uint32_t(common/Sequence::prefill_block)*Sequence::prefill_block;
            seq.rewind_pages(keep);
            if (keep<prompt.size()) seq.prefill(prompt.subspan(keep),false);
            previous=prompt;
            size_t next=0;
            const size_t limit=clamp<size_t>((32U<<20)/sizeof(float)/c.vocab/2,1,16);
            while (next<selected.size()) {
                vector<BatchItem> items;
                const auto begin=next;
                for (size_t pos=seq.size()+1;pos<=selected.back() && items.size()<Sequence::prefill_block
                        && next-begin<limit;++pos) {
                    bool wanted=pos==selected[next];
                    items.push_back({seq,row[pos-1],wanted});
                    if (wanted) ++next;
                }
                auto features=Sequence::batch_features(items);
                if (next==begin) continue;
                auto frozen=output_logits(model,Precision::Q8,features);
                for (size_t j=begin;j<next;++j) {
                    auto feature=span(features).subspan((j-begin)*c.hidden,c.hidden);
                    auto logits=span(frozen).subspan((j-begin)*c.vocab,c.vocab);
                    emit(i,selected[j],0,logits);
                    for (size_t h=0;h<heads.size();++h) {
                        vector<float> scores(logits.begin(),logits.end());
                        heads[h]->head().add(feature,scores);
                        emit(i,selected[j],h+1,scores);
                    }
                }
            }
        }
    }

#ifdef SLIE_METAL
    void metal() const {
        MetalModel gpu(model);
        constexpr size_t page=MetalKVPool::page_tokens;
        size_t longest=0;
        for (const auto& row:records) longest=max(longest,row.size());
        const auto versions=heads.size()+1;
        auto prefix=span(records.front()).first((starts.front()-1)/page*page);
        auto capacity=prefix.size()+versions*((longest+page-1)/page*page);
        MetalKVPool pool(gpu,capacity,1ULL<<30,prefix,KVFormat::BF16);
        vector<unique_ptr<MetalSequence>> sessions;
        for (size_t h=0;h<versions;++h) {
            MetalAdapter::Ptr adapter;
            if (h) adapter=make_shared<MetalAdapter>(gpu,*heads[h-1]);
            sessions.push_back(make_unique<MetalSequence>(pool,uint32_t(longest),adapter));
        }
        header();
        for (size_t i=0;i<records.size();++i) {
            auto selected=positions(i);
            if (selected.empty()) continue;
            auto row=span(records[i]);
            size_t cursor=0;
            if (!prefix.empty() && prefix.size()<selected.front() &&
                    equal(prefix.begin(),prefix.end(),row.begin())) cursor=prefix.size();
            for (auto& seq:sessions) {
                seq->reset();
                if (cursor) seq->attach_public_prefix();
            }
            for (auto pos:selected) {
                while (cursor<pos) {
                    const auto n=min({pos-cursor,page-cursor%page,MetalSequence::prompt_positions/versions});
                    vector<MetalPrompt> batch;
                    for (auto& seq:sessions) batch.push_back({*seq,row.subspan(cursor,n)});
                    cursor+=n;
                    auto scores=MetalSequence::prefill_batch(batch,cursor==pos);
                    if (cursor==pos)
                        for (size_t h=0;h<versions;++h) emit(i,pos,h,scores[h]);
                }
            }
        }
    }
#endif
};
}
