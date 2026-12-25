#pragma once
#include "slie/metal.hpp"
#include <algorithm>
#include <iomanip>
#include <ostream>

namespace slie::diagnostics {
// Trace a decode position with exactly the prompt/decode split used by margins-down.
inline void metal_choice_trace(std::ostream& out, const Qwen2& model, KVFormat format, size_t shared,
                               const std::vector<std::vector<uint32_t>>& rows,
                               const std::vector<size_t>& prompts, const FinalDownAdapter::Ptr& adapter) {
    using namespace std;
    if (rows.empty() || rows.size()!=prompts.size() || shared%64)
        throw invalid_argument("invalid trace panel");
    size_t longest=0;
    for (size_t i=0;i<rows.size();++i) {
        const auto& row=rows[i];
        if (row.size()<4 || row.size()-2>model.config().context || prompts[i]>=row.size()-2 ||
            shared>=prompts[i] || row.back()==row[row.size()-2])
            throw invalid_argument("expected a private prompt, decode token and distinct alternatives");
        longest=max(longest,row.size()-2);
    }
    const auto prefix=span(rows.front()).first(shared);
    for (const auto& row:rows)
        if (!ranges::equal(prefix,span(row).first(shared))) throw invalid_argument("trace prefix mismatch");
    MetalModel gpu(model);
    MetalKVPool pool(gpu,(longest+63)/64*64,1ULL<<30,prefix,format);
    MetalAdapter::Ptr head;
    if (adapter) head=make_shared<MetalAdapter>(gpu,*adapter);
    MetalSequence seq(pool,uint32_t(longest),head);
    out<<setprecision(17)<<"row\tposition\tblock\tstage\tleft_id\tright_id\tleft\tright\tgap\n";
    for (size_t i=0;i<rows.size();++i) {
        seq.reset();
        if (shared) seq.attach_public_prefix(false);
        const auto ids=span(rows[i]).first(rows[i].size()-2);
        seq.prefill(ids.subspan(shared,prompts[i]-shared),false);
        for (auto id:ids.first(ids.size()-1).subspan(prompts[i])) seq.step(id);
        const auto left=rows[i][ids.size()],right=rows[i].back();
        auto trace=seq.trace_choices(ids.back(),left,right);
        for (size_t j=0;j<trace.size();++j) {
            const bool final=j+1==trace.size();
            const auto stage=final ? "final" : !j ? "embedding" : j%2 ? "attention" : "ffn";
            const auto block=final ? model.config().layers : (j+1)/2;
            const auto [a,b]=trace[j];
            out<<i<<'\t'<<ids.size()<<'\t'<<block<<'\t'<<stage<<'\t'<<left<<'\t'<<right
               <<'\t'<<a<<'\t'<<b<<'\t'<<double(a)-b<<'\n';
        }
    }
    if (!out) throw runtime_error("trace write failed");
}
}
