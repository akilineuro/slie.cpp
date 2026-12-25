#include "slie/loss.hpp"
#include <algorithm>
#include <iostream>
#include <stdexcept>
#include <unistd.h>

using namespace slie;
using namespace std;
namespace fs=std::filesystem;

template<class F> void rejects(F f) {
    try { f(); } catch (const invalid_argument&) { return; }
    throw runtime_error("incompatible adapter accepted");
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    Qwen2 model(argv[1]), other(argv[1]);
    const auto& cfg=model.config();
    auto path=(fs::temp_directory_path()/"slie-down-XXXXXX").string();
    if (!mkdtemp(path.data())) throw runtime_error("cannot create scratch directory");
    struct Temp {
        fs::path path;
        ~Temp(){error_code ec;fs::remove_all(path,ec);}
    } temp{path};
    auto file=temp.path/"ffn";
    LoRA initial(cfg.intermediate,cfg.hidden,4,4,42);
    auto factors=initial.weights();
    for (size_t i=0;i<factors.b.size();++i) factors.b[i]=float(int(i%13)-6)*0.025f;
    LoRA learned(cfg.intermediate,cfg.hidden,4,4,std::move(factors));
    auto id=FinalDownAdapter::save(model,file,learned,{});
    auto loaded=FinalDownAdapter::load(model,file);
    fs::remove(file);
    if (loaded->id()!=id) return 1;
    rejects([&]{ KVPool(other,64).with_final_down(loaded); });
    rejects([&]{ OutputAdapter::save(model,file,learned,{}); });
    rejects([&]{ FinalDownAdapter::save(model,file,LoRA(cfg.intermediate,cfg.hidden,4,3,42),{}); });
    rejects([&]{ FinalDownAdapter::save(model,file,LoRA(cfg.intermediate,cfg.hidden,33,33,42),{}); });
    if (fs::exists(file)) return 1;
    {
        vector<uint32_t> ids(83,42);
        ids.back()=77;
        vector<FinalDownAdapter::Ptr> versions{loaded};
        rejects([&]{ score_choices(model,ids,1); }); // over 32 choices
        rejects([&]{ score_choices(model,ids,80); }); // duplicate
        rejects([&]{ score_choices(model,ids,0); });
        rejects([&]{ score_choices(model,ids,ids.size()); });
        auto solo=score_choices(model,ids,81);
        auto together=compare_final_down(model,ids,81,versions,true);
        if (solo.size()!=2) throw runtime_error("missing frozen choices");
        for (size_t i=0;i<2;++i) {
            const auto& a=solo[i];
            const auto& b=together.at(0).at(i);
            if (a.predicted!=b.predicted || a.target!=b.target || a.nll!=b.nll)
                throw runtime_error("incorrect frozen choice");
        }
        rejects([&]{ compare_final_down(other,ids,1,versions); });
        rejects([&]{ compare_final_down(model,ids,1,{}); });
        rejects([&]{ compare_final_down(model,ids,1,vector<FinalDownAdapter::Ptr>(1)); });
        rejects([&]{ compare_final_down(model,ids,1,vector<FinalDownAdapter::Ptr>(9,loaded)); });
        rejects([&]{ compare_final_down(model,ids,0,versions); });
        rejects([&]{ compare_final_down(model,ids,ids.size(),versions); });
        rejects([&]{ compare_final_down(model,vector<uint32_t>{42,cfg.vocab},1,versions); });
        // Cross a full prefill block and score a second output chunk.
        auto both=compare_final_down(model,ids,66,versions);
        if (both.size()!=2) return 1;
        for (size_t i=0;i<both.size();++i) {
            auto ref=score(model,ids,66,Precision::Float,KVFormat::FP32,{},i ? loaded : nullptr);
            if (ref.size()!=17 || ref.size()!=both[i].size()) return 1;
            for (size_t j=0;j<ref.size();++j)
                if (ref[j].target!=both[i][j].target || ref[j].predicted!=both[i][j].predicted ||
                    ref[j].nll!=both[i][j].nll) throw runtime_error("shared final FFN scores differ");
        }
    }
    {
        KVPool tight(model,16);
        Sequence seq(tight);
        auto empty=seq.fork();
        if (empty->size() || tight.stats().resident_tokens) return 1;
        seq.step(42,false);
        try {
            auto impossible=seq.fork();
            throw runtime_error("fork ignored pool limit");
        } catch (const length_error&) {}
        if (seq.size()!=1 || tight.stats().resident_tokens!=16) return 1;
        seq.prefill(vector<uint32_t>(15,42),false);
        auto shared=seq.fork();
        seq.reset();
        if (shared->size()!=16 || tight.stats().resident_tokens!=16) return 1;
        shared.reset();
        if (tight.stats().resident_tokens) return 1;
    }
    size_t compared=0;
    for (auto precision:{Precision::Float,Precision::Q8}) {
        for (auto format:{KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4}) {
            KVPool pool(model,96,precision,UINT64_MAX,format);
            auto adapted=pool.with_final_down(loaded);
            {
                Sequence original(adapted,0,22),control(adapted,0,22);
                vector<uint32_t> start(19,42);
                original.prefill(start,false);
                auto sibling=original.fork();
                if (sibling->limit()!=22 || sibling->size()!=19 ||
                    pool.stats().resident_tokens!=48 || pool.stats().cached_tokens) return 1;
                control.prefill(start,false);
                original.step(43,false);
                sibling->step(44,false);
                control.step(43,false);
                if (original.step(45)!=control.step(45))
                    throw runtime_error("fork overwrote original partial KV");
                original.reset();
                control.reset();
                control.prefill(start,false);
                control.step(44,false);
                if (sibling->step(45)!=control.step(45))
                    throw runtime_error("fork failed after original reset");
                sibling->rewind_pages(16);
                if (sibling->size()!=16 || control.size()!=21) return 1;
            }
            if (pool.stats().resident_tokens) return 1;
            Sequence a(pool,7),b(adapted,7),c(pool,7),d(pool,7);
            vector<uint32_t> prefix(16,42);
            for (auto* seq:{&a,&b,&c,&d}) seq->prefill(prefix,false);
            if (pool.stats().hits!=48) throw runtime_error("prefix sharing failed");
            BatchItem bad[]{{b,43}};
            rejects([&]{ Sequence::capture_final_down(bad); });
            rejects([&]{ Sequence::batch_final_down(bad,learned); });
            if (b.size()!=16) throw runtime_error("rejected batch advanced sequence");
            for (uint32_t token:{43U,77U}) {
                BatchItem mixed[]{{a,41,false},{b,41,false},{a,token},{b,token}};
                BatchItem ref[]{{c,41,false},{d,41,false},{c,token},{d,token}};
                auto actual=Sequence::batch(mixed);
                auto expected=Sequence::batch_final_down(ref,learned);
                if (actual[2]==actual[3] || expected[2]!=actual[3] || expected[3]!=actual[3])
                    throw runtime_error("pinned FFN differs from explicit correction");
                compared+=actual[3].size();
            }
        }
    }
    cout<<compared<<" final FFN logits matched across activation and KV formats\n";
}
