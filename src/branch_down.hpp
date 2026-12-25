#pragma once
#include "slie/cpu.hpp"
#include "slie/sequence.hpp"
#include "slie/tokenizer.hpp"
#include <algorithm>
#include <map>
#include <numeric>
#include <stdexcept>

namespace slie::diagnostics {
// One authorized prompt at a time. The base and final-block versions may
// share a history only until they choose different tokens.
struct BranchResult {
    std::vector<std::vector<std::uint32_t>> tokens;
    std::uint64_t processed=0, peak_slots=0;
};

inline BranchResult branch_down(const Qwen2& model,const Tokenizer& tokenizer,
        std::span<const std::uint32_t> prompt,std::size_t count,
        std::span<const FinalDownAdapter::Ptr> adapters,bool separate) {
    const auto& cfg=model.config();
    if (!count || count>64 || prompt.empty() || prompt.size()+count-1>cfg.context ||
        adapters.empty() || adapters.size()>8)
        throw std::invalid_argument("invalid branch input or context length");
    for (const auto& adapter:adapters)
        if (!adapter || &adapter->model()!=&model) throw std::invalid_argument("wrong branch adapter");
    const auto versions=adapters.size()+1;
    BranchResult result;
    result.tokens.resize(versions);
    KVPool pool(model,(prompt.size()+count+KVPool::page_tokens-1)*versions);
    auto accept=[&](std::size_t v,std::span<const float> scores) {
        auto id=std::uint32_t(std::max_element(scores.begin(),scores.end())-scores.begin());
        if (tokenizer.stop(id)) return false;
        result.tokens[v].push_back(id);
        return result.tokens[v].size()<count && tokenizer.piece(id).find('\n')==std::string::npos;
    };
    auto account=[&](std::size_t n) {
        result.processed+=n;
        result.peak_slots=std::max(result.peak_slots,pool.stats().resident_tokens);
    };
    if (separate) {
        for (std::size_t v=0;v<versions;++v) {
            Sequence seq(v ? pool.with_final_down(adapters[v-1]) : pool);
            auto scores=seq.prefill(prompt);
            account(prompt.size());
            while (accept(v,scores)) {
                scores=seq.step(result.tokens[v].back());
                account(1);
            }
        }
        return result;
    }

    struct Branch {
        std::unique_ptr<Sequence> sequence;
        std::vector<std::size_t> versions;
    };
    std::vector<Branch> branches;
    std::vector<std::size_t> all(versions);
    std::iota(all.begin(),all.end(),0);
    branches.push_back({std::make_unique<Sequence>(pool),std::move(all)});
    std::vector<float> scale(cfg.hidden);
    model.file().decode("output_norm.weight",0,scale);
    for (std::size_t step=0;!branches.empty();++step) {
        std::vector<Branch> next;
        // One prompt on step zero, then at most one token per active history.
        std::vector<BatchItem> batch;
        if (!step) {
            auto& seq=*branches.front().sequence;
            auto prefix=(prompt.size()-1)/Sequence::prefill_block*Sequence::prefill_block;
            if (prefix) seq.prefill(prompt.first(prefix),false);
            for (auto id:prompt.subspan(prefix)) batch.push_back({seq,id,false});
            batch.back().logits=true;
            account(prefix);
        } else {
            for (auto& branch:branches)
                batch.push_back({*branch.sequence,result.tokens[branch.versions.front()].back(),true});
        }
        auto rows=Sequence::capture_final_down(batch);
        account(batch.size());
        // Capture returns one row per history. Each surviving version gets
        // its own normalized output, in the same order used to split below.
        std::vector<float> features;
        features.reserve(versions*cfg.hidden);
        for (std::size_t i=0;i<branches.size();++i) {
            const auto& row=rows.at(i);
            for (auto v:branches[i].versions) {
                auto x=row.residual;
                if (v) adapters[v-1]->down().add(row.activation,x);
                auto normalized=cpu::rms_norm(x,scale,cfg.rms_epsilon);
                features.insert(features.end(),normalized.begin(),normalized.end());
            }
        }
        auto scores=output_logits(model,Precision::Float,features);
        std::size_t offset=0;
        for (auto& branch:branches) {
            auto& seq=*branch.sequence;
            std::map<std::uint32_t,std::vector<std::size_t>> groups;
            for (auto v:branch.versions) {
                if (accept(v,std::span<const float>(scores).subspan(offset,cfg.vocab)))
                    groups[result.tokens[v].back()].push_back(v);
                offset+=cfg.vocab;
            }
            for (auto& [id,group]:groups) {
                auto child=id==groups.rbegin()->first ? std::move(branch.sequence) : seq.fork();
                next.push_back({std::move(child),std::move(group)});
            }
            account(0);
        }
        branches=std::move(next);
    }
    return result;
}
}
