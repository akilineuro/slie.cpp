#pragma once
#include "slie/cpu.hpp"
#include "slie/loss.hpp"
#ifdef SLIE_METAL
#include "slie/metal.hpp"
#endif
#include <algorithm>
#include <iomanip>
#include <sstream>

namespace slie::diagnostics {
// Each input ends in two alternative next tokens. Neither enters KV.
inline void write_margin(std::ostream& out, size_t i, const std::string& version,
                         std::span<const uint32_t> row, std::span<const float> scores) {
    const auto target=row[row.size()-2], reference=row.back();
    const auto loss=cross_entropy(scores,target);
    // Match greedy selection on exact ties (lowest ID first).
    uint32_t rival=target==0 ? 1 : 0;
    size_t rank=1;
    for (size_t j=0;j<scores.size();++j) {
        if (j!=target && scores[j]>scores[rival]) rival=uint32_t(j);
        if (scores[j]>scores[target] || (scores[j]==scores[target] && j<target)) ++rank;
    }
    out<<i<<'\t'<<version<<'\t'<<row.size()-2<<'\t'<<target<<'\t'<<reference<<'\t'
       <<loss.predicted<<'\t'<<rank<<'\t'<<rival<<'\t'<<loss.nll<<'\t'
       <<double(scores[target])-scores[rival]<<'\t'<<double(scores[target])-scores[reference]<<'\n';
}

inline std::string margins(const Qwen2& model,const std::vector<std::vector<uint32_t>>& rows,
        const std::vector<size_t>& prompts,size_t shared,KVFormat format,bool metal,
        const std::vector<FinalDownAdapter::Ptr>& adapters) {
    using namespace std;
    if (rows.empty() || rows.size()!=prompts.size() || shared%64 ||
        rows.size()*(adapters.size()+1)>16384) throw invalid_argument("invalid margin panel");
    vector<string> names{"base"};
    for (const auto& adapter:adapters) {
        auto id=hex_digest(adapter->id());
        if (ranges::find(names,id)!=names.end()) throw invalid_argument("duplicate margin adapter");
        names.push_back(id);
    }
    size_t longest=0;
    for (size_t i=0;i<rows.size();++i) {
        const auto& row=rows[i];
        if (row.size()<3 || row.size()-2>model.config().context || prompts[i]>row.size()-2 ||
            shared>=prompts[i] || row.back()==row[row.size()-2])
            throw invalid_argument("invalid margin prompt or alternatives");
        longest=max(longest,row.size()-2);
    }
    const auto prefix=span(rows.front()).first(shared);
    for (const auto& row:rows)
        if (!ranges::equal(prefix,span(row).first(shared))) throw invalid_argument("margin prefix mismatch");
    ostringstream out;
    out<<setprecision(17)<<"row\tadapter\tposition\ttarget\treference\tpredicted\trank\trival\tnll\tmargin\treference_gap\n";
    const auto slots=(longest+63)/64*64;
    if (metal) {
#ifdef SLIE_METAL
        MetalModel gpu(model);
        MetalKVPool pool(gpu,slots,1ULL<<30,prefix,format);
        for (size_t v=0;v<names.size();++v) {
            MetalAdapter::Ptr adapter;
            if (v) adapter=make_shared<MetalAdapter>(gpu,*adapters[v-1]);
            MetalSequence seq(pool,uint32_t(longest),adapter);
            span<const uint32_t> previous;
            vector<float> scores;
            for (size_t i=0;i<rows.size();++i) {
                const auto ids=span(rows[i]).first(rows[i].size()-2);
                // Reuse only this adapter's exact scored input. A different
                // prefill boundary can change rounding even for the same IDs.
                const bool extends=i && prompts[i]==prompts[i-1] && ids.size()>=previous.size()
                    && ranges::equal(previous,ids.first(previous.size()));
                size_t cursor=previous.size();
                if (!extends) {
                    seq.reset();
                    if (shared) seq.attach_public_prefix(false);
                    cursor=prompts[i];
                    scores=seq.prefill(ids.subspan(shared,cursor-shared),cursor==ids.size());
                }
                for (auto id:ids.subspan(cursor)) scores=seq.step(id);
                previous=ids;
                write_margin(out,i,names[v],rows[i],scores);
            }
        }
#else
        throw invalid_argument("Metal support not built");
#endif
    } else {
        KVPool pool(model,slots,Precision::Float,1ULL<<30,format);
        Sequence root(pool);
        if (shared) root.prefill(prefix,false);
        const auto& cfg=model.config();
        vector<float> scale(cfg.hidden);
        model.file().decode("output_norm.weight",0,scale);
        for (size_t i=0;i<rows.size();++i) {
            auto seq=root.fork();
            auto ids=span(rows[i]).first(rows[i].size()-2);
            if (ids.size()>shared+1) seq->prefill(ids.subspan(shared,ids.size()-shared-1),false);
            BatchItem item{*seq,ids.back(),true};
            const auto captured=Sequence::capture_final_down({&item,1});
            const auto& row=captured.at(0);
            for (size_t v=0;v<names.size();++v) {
                auto residual=row.residual;
                if (v) adapters[v-1]->down().add(row.activation,residual);
                auto normalized=cpu::rms_norm(residual,scale,cfg.rms_epsilon);
                auto scores=output_logits(model,Precision::Float,normalized);
                write_margin(out,i,names[v],rows[i],scores);
            }
        }
    }
    return out.str();
}
}
