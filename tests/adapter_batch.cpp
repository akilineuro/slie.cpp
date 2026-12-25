#include "slie/sequence.hpp"
#include "slie/cpu.hpp"
#include <algorithm>
#include <cmath>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using namespace slie;
using Vec=std::vector<float>;
namespace fs=std::filesystem;

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    Qwen2 model(argv[1]);
    const auto& cfg=model.config();
    for (auto precision:{Precision::Float,Precision::Q8}) {
        KVPool pool(model,64,precision);
        Sequence full(pool),only(pool);
        BatchItem a[]{{full,42},{full,23,false},{full,1}};
        BatchItem b[]{{only,42},{only,23,false},{only,1}};
        Vec expected;
        Sequence::batch(a,&expected);
        auto next=full.step(87);
        if (Sequence::batch_features(b)!=expected || expected.size()!=2*cfg.hidden ||
            next!=only.step(87)) return 1;
        Sequence traced(pool),changed_tail(pool);
        BatchItem trace_items[]{{traced,42},{traced,23,false},{traced,1}};
        for (const auto& invalid:std::vector<std::vector<uint32_t>>{{},{cfg.layers+1},{0,0},{2,1}}) {
            try {Sequence::trace_layers(trace_items,invalid);throw std::runtime_error("trace invariant at line "+std::to_string(__LINE__));}
            catch (const std::invalid_argument&) {}
            if (traced.size()) throw std::runtime_error("trace invariant at line "+std::to_string(__LINE__));
        }
        try {
            Sequence::trace_down_input(trace_items,cfg.layers);
            throw std::runtime_error("invalid layer accepted");
        } catch (const std::invalid_argument&) {}
        if (traced.size()) throw std::runtime_error("invalid capture advanced KV state");
        const auto down=Sequence::trace_down_input(trace_items,cfg.layers-1);
        if (down.size()!=3*cfg.intermediate || traced.step(87)!=next)
            throw std::runtime_error("down capture row count or KV state");
        traced.reset();
        if (precision==Precision::Float) {
            auto rows=Sequence::capture_final_down(trace_items);
            if (rows.size()!=2 || !std::equal(rows.front().activation.begin(),rows.front().activation.end(),down.begin()) ||
                !std::equal(rows.back().activation.begin(),rows.back().activation.end(),down.begin()+2*cfg.intermediate))
                throw std::runtime_error("wrong down input");
            traced.reset();
        }
        uint32_t depths[]{0,1,cfg.layers};
        auto trace=Sequence::trace_layers(trace_items,depths);
        const size_t h=cfg.hidden;
        if (trace.normalized!=expected || trace.residuals.size()!=6*h || traced.size()!=3) throw std::runtime_error("trace invariant at line "+std::to_string(__LINE__));
        Vec embeddings(2*h),scale(h);
        uint32_t ids[]{42,1};
        model.embed(ids,embeddings);
        if (!std::equal(embeddings.begin(),embeddings.end(),trace.residuals.begin())) throw std::runtime_error("trace invariant at line "+std::to_string(__LINE__));
        model.file().decode("output_norm.weight",0,scale);
        for (size_t t=0;t<2;++t) {
            auto norm=cpu::rms_norm(std::span(trace.residuals).subspan((4+t)*h,h),scale,cfg.rms_epsilon);
            if (!std::equal(norm.begin(),norm.end(),std::span(expected).subspan(t*h).begin())) throw std::runtime_error("trace invariant at line "+std::to_string(__LINE__));
        }
        BatchItem other_tail[]{{changed_tail,42},{changed_tail,17,false},{changed_tail,20}};
        auto changed=Sequence::trace_layers(other_tail,depths);
        for (size_t depth=0;depth<3;++depth) {
            auto same=[&](size_t t) {
                auto off=(2*depth+t)*h;
                auto a=std::span(trace.residuals).subspan(off,h);
                return std::equal(a.begin(),a.end(),std::span(changed.residuals).subspan(off,h).begin());
            };
            if (!same(0) || same(1)) throw std::runtime_error("trace invariant at line "+std::to_string(__LINE__));
        }
        if (traced.step(87)!=next) throw std::runtime_error("tracing changed KV state");
        auto all=Sequence(model,64,precision).prefill(std::vector<uint32_t>{42,23,1,87});
        double sum=0;
        if (next.size()!=all.size() || next.empty()) return 1;
        for (size_t j=0;j<next.size();++j) sum+=std::pow(double(next[j])-all[j],2);
        double rmse=std::sqrt(sum/next.size());
        std::cout<<"Split vs full prefill logit RMSE "<<rmse<<std::endl;
        if (!(rmse<0.002) || std::max_element(next.begin(),next.end())-next.begin()!=
              std::max_element(all.begin(),all.end())-all.begin())
            throw std::runtime_error("prefill shape mismatch");
        BatchItem skip[]{{only,43,false}};
        if (!Sequence::batch_features(skip).empty() || only.size()!=5) return 1;
    }
    auto path=(fs::temp_directory_path()/"slie-batch-XXXXXX").string();
    if (!mkdtemp(path.data())) throw std::runtime_error("create temporary directory");
    struct Temp {
        fs::path path;
        ~Temp(){std::error_code ec; fs::remove_all(path,ec);}
    } temp{path};
    auto file=temp.path/"local.slie";
    LoRA layer(cfg.hidden,cfg.vocab,2,2,42);
    auto factors=layer.weights();
    factors.b[0]=5.f;
    factors.b[1]=3.f;
    LoRA changed(cfg.hidden,cfg.vocab,2,2,std::move(factors));
    auto saved=OutputAdapter::save(model,file,changed,{});
    auto adapter=OutputAdapter::load(model,file);
    fs::remove(file);
    if (adapter->id()!=saved) return 1;
    Qwen2 other(argv[1]);
    try {
        KVPool invalid(other,64,Precision::Q8,UINT64_MAX,KVFormat::FP32,adapter);
        return 1;
    } catch (const std::invalid_argument&) {}
    try {
        KVPool(other,64).with_output_adapter(adapter);
        return 1;
    } catch (const std::invalid_argument&) {}
    const std::vector<uint32_t> shared(16,42);
    for (auto format : {KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4}) {
        KVPool arena(model,48,Precision::Q8,UINT64_MAX,format);
        auto view=arena.with_output_adapter(adapter);
        Sequence a(arena,7), b(view,7);
        a.prefill(shared,false);
        b.prefill(shared,false);
        if (arena.stats().hits!=16 || view.stats().resident_tokens!=16) return 1;
        KVPool control(model,32,Precision::Q8,UINT64_MAX,format,adapter);
        Sequence independent(control);
        independent.prefill(shared,false);
        BatchItem items[]{{a,43},{b,43}};
        auto result=Sequence::batch(items);
        if (result[0]==result[1] || result[1]!=independent.step(43) ||
            arena.stats().resident_tokens!=48 || view.stats().resident_tokens!=48) return 1;
        b.reset();
        Sequence isolated(view,8);
        isolated.prefill(shared,false);
        if (view.stats().hits!=16 || arena.stats().resident_tokens!=48) return 1;
    }
    KVPool base(model,64,Precision::Q8);
    KVPool version(model,64,Precision::Q8,UINT64_MAX,KVFormat::FP32,adapter);
    adapter.reset();
    Sequence frozen(base,1), candidate(version,1);
    const std::vector<uint32_t> ids(16,42);
    frozen.prefill(ids,false);
    candidate.prefill(ids,false);
    if (base.stats().hits || version.stats().hits) return 1;
    for (uint32_t id : {42U,100U,71U}) {
        BatchItem items[]{{candidate,id,false},{frozen,id,false},{frozen,id},{candidate,id}};
        Vec x;
        auto outputs=Sequence::batch(items,&x);
        auto expected=outputs[2];
        changed.add(std::span(x).first(cfg.hidden),expected);
        if (expected!=outputs[3] || expected==outputs[2] ||
            !std::equal(x.begin(),x.begin()+cfg.hidden,x.begin()+cfg.hidden)) return 1;
    }
    std::cout<<"Independent caches, pinned adapter and frozen logits verified in mixed batches\n";
}
