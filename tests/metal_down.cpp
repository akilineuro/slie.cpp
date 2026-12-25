#include "slie/metal.hpp"
#include "slie/final_down.hpp"
#include "../src/metal_down_scoring.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace slie;
using Rows=std::vector<std::vector<float>>;

static Rows run(const MetalModel& gpu,KVFormat format,bool shared,
                MetalAdapter::Ptr edit={},MetalAdapter::Ptr middle={}) {
    std::vector<uint32_t> prefix(shared ? 64 : 0,17);
    MetalKVPool pool(gpu,256,1ULL<<30,prefix,format);
    MetalSequence a(pool,128,edit),b(pool,128,middle),c(pool,128,edit);
    if (shared) {
        a.attach_public_prefix();
        b.attach_public_prefix();
        c.attach_public_prefix();
    }
    std::vector<uint32_t> x{17,42,90,63},y{32,65,31,88,7,19},z{51,21,55,1,813};
    MetalPrompt prompts[]={{a,x},{b,y},{c,z}};
    auto rows=MetalSequence::prefill_batch(prompts);
    MetalDecode tokens[]={{a,128},{b,21},{c,42}};
    auto next=MetalSequence::decode(tokens);
    rows.insert(rows.end(),next.begin(),next.end());
    auto stats=pool.stats();
    if (stats.public_tokens!=prefix.size() || stats.hits!=3*prefix.size() ||
        stats.used_tokens!=192+prefix.size()) throw std::runtime_error("wrong KV page accounting");
    return rows;
}

int main(int argc,char** argv) try {
    if (!MetalModel::available()) return 77;
    if (argc==1) return 0;
    if (argc!=5) return 2;
    Qwen2 model(argv[1]);
    {
        // A prompt page for each of nine histories requires multiple dispatches.
        // Repeat one edit as a control on either side of each dispatch boundary.
        std::vector<FinalDownAdapter::Ptr> edits(8,FinalDownAdapter::load(model,argv[2]));
        diagnostics::MetalDownScorer scorer(model,edits,130);
        std::vector<uint32_t> ids(129,17);
        ids.insert(ids.end(),{11,42});
        for (bool choices:{false,true}) {
            auto actual=scorer.score(ids,129,choices);
            auto expected=compare_final_down(model,ids,129,std::span(edits).first(1),choices);
            if (actual.size()!=9) throw std::runtime_error("missing split Metal versions");
            for (size_t v=0;v<actual.size();++v) {
                const auto& reference=expected[v ? 1 : 0];
                if (actual[v].size()!=2) throw std::runtime_error("missing split Metal scores");
                for (size_t i=0;i<2;++i) {
                    const auto& row=actual[v][i];
                    if (row.target!=reference[i].target || row.predicted!=reference[i].predicted ||
                            !(std::abs(row.nll-reference[i].nll)<.005))
                        throw std::runtime_error("split Metal scores differ from CPU");
                }
            }
        }
    }
    MetalModel gpu(model);
    auto source=FinalDownAdapter::load(model,argv[2]);
    auto edit=std::make_shared<MetalAdapter>(gpu,*source);
    // Close one member of every pair. Both projections must be silenced,
    // including for non-contiguous prompt rows and cached decode.
    auto rank=source->down().rank();
    if (rank%2) throw std::runtime_error("expected even test rank");
    MetalAdapter::ActivationGate gate{std::vector<float>(rank,-1e8f),std::vector<float>(rank,1e8f)};
    auto open=std::make_shared<MetalAdapter>(gpu,*source,gate);
    for (size_t j=0;j<rank/2;++j) {
        if (j%2) gate.minimum[j]=1e7f;
        else gate.paired_maximum[j+rank/2]=-1e7f;
    }
    auto closed=std::make_shared<MetalAdapter>(gpu,*source,gate);
    auto gated=run(gpu,KVFormat::Int4,true,closed,open);
    if (gated!=run(gpu,KVFormat::Int4,true,{},edit))
        throw std::runtime_error("paired gate leaked across components or sequences");
    gate.minimum[0]=2e8f;
    try {
        MetalAdapter invalid(gpu,*source,gate);
        throw std::runtime_error("accepted inverted bounds");
    } catch (const std::invalid_argument&) {}
    Qwen2 merged(argv[3]);
    MetalModel reference_gpu(merged);
    const auto& cfg=model.config();
    LoRA seed(cfg.hidden,cfg.vocab,3,1.5f,17);
    auto factors=seed.weights();
    for (size_t i=0;i<factors.b.size();++i) factors.b[i]=float(int(i%29)-14)/48.f;
    LoRA output(cfg.hidden,cfg.vocab,3,1.5f,std::move(factors));
    OutputAdapter::save(model,argv[4],output,{});
    auto head=std::make_shared<MetalAdapter>(gpu,*OutputAdapter::load(model,argv[4]));
    for (auto format:{KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4})
    for (bool shared:{false,true}) {
        auto base=run(gpu,format,shared),live=run(gpu,format,shared,edit);
        auto mixed=run(gpu,format,shared,edit,head);
        auto output_only=run(gpu,format,shared,{},head);
        auto reference=run(reference_gpu,format,shared);
        if (live.size()!=6) throw std::runtime_error("missing rows");
        for (size_t i=0;i<6;++i) {
            if (mixed.at(i)!=(i%3==1 ? output_only.at(i) : live[i]))
                throw std::runtime_error("output and FFN adapters interfered");
            if (i%3==1) {
                if (mixed[i]==base.at(i)) throw std::runtime_error("output adapter had no effect");
                if (live[i]!=base.at(i)) throw std::runtime_error("base logits changed");
                continue;
            }
            if (live[i]==base.at(i)) throw std::runtime_error("adapter had no effect");
            double total=0;
            for (size_t j=0;j<model.config().vocab;++j) {
                double diff=double(live[i].at(j))-reference.at(i).at(j);
                total+=diff*diff;
            }
            double rms=std::sqrt(total/model.config().vocab);
            std::cout<<"format="<<int(format)<<" shared="<<shared<<" live vs merged row "<<i<<" RMS "<<rms<<std::endl;
            if (!(rms<0.005)) throw std::runtime_error("merged logits mismatch");
        }
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
