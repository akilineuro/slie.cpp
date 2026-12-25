#include "slie/sequence.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace slie;
using namespace std;

static void require(bool ok) {
    if (!ok) throw runtime_error("token inference invariant failed");
}

template<class Error, class F>
void rejects(F action) {
    try { action(); } catch (const Error&) { return; }
    throw runtime_error("accepted invalid input");
}

int main(int argc, char** argv) try {
    if (argc!=2 && argc!=3) throw invalid_argument("expected Stories15M GGUF and optional output");
    TokenModel model(argv[1], 512);
    const auto& c=model.config();
    require(c.context==128 && c.vocab==32000 && !c.qkv_bias() && c.rotary()==RotaryLayout::Interleaved);
    rejects<runtime_error>([&]{ Qwen2 unsupported(argv[1]); });
    rejects<invalid_argument>([&]{ model.sequence(0,129); });
    rejects<invalid_argument>([&]{ TokenModel small(argv[1],128,1); });
    ofstream out;
    if (argc==3) {
        out.exceptions(ios::badbit|ios::failbit);
        out.open(argv[2],ios::binary);
    }
    auto emit=[&](const vector<float>& row) {
        require(row.size()==c.vocab && ranges::all_of(row,[](float f){return isfinite(f);}));
        if (out.is_open()) out.write(reinterpret_cast<const char*>(row.data()),streamsize(row.size()*sizeof(float)));
        return uint32_t(max_element(row.begin(),row.end())-row.begin());
    };
    auto compare=[](const vector<float>& a, const vector<float>& b) {
        require(a.size()==b.size());
        for (size_t i=0;i<a.size();++i) require(abs(a[i]-b[i])<2e-4f);
    };
    require(emit(model.sequence().step(1))==9038);
    vector<uint32_t> prompt{1,9038,2501,263,931,29892,9038,2501,263,931};
    auto stream=model.sequence();
    auto logits=stream.prefill(prompt);
    for (int i=0;i<5;++i) {
        auto next=emit(logits);
        if (!i) require(next==29892);
        if (i==4) break;
        prompt.push_back(next);
        logits=stream.step(next);
        compare(logits,model.sequence().prefill(prompt));
    }
    auto a=model.sequence(), b=model.sequence();
    a.step(1,false);
    b.step(1,false);
    BatchItem invalid[]={{a,5},{b,c.vocab}};
    rejects<out_of_range>([&]{ Sequence::batch(invalid); });
    require(a.size()==1 && b.size()==1);
    BatchItem batch[]={{a,5,false},{b,9038,false},{a,7,false},{b,2501},{a,22}};
    const auto rows=Sequence::batch(batch);
    require(rows.size()==5 && a.size()==4 && b.size()==3);
    require(rows[0].empty() && rows[1].empty() && rows[2].empty());
    emit(rows[3]);
    emit(rows[4]);
    BatchItem training[]={{b,263}};
    rejects<invalid_argument>([&]{ Sequence::capture_final_down(training); });
    require(b.size()==3);
    vector<uint32_t> ids;
    for (uint32_t i=0;i<128;++i) ids.push_back((i*883+7)%c.vocab);
    auto full=model.sequence();
    emit(full.prefill(ids));
    rejects<length_error>([&]{full.step(0);});
    require(full.size()==128);
    ids.resize(33);
    auto shared=model.sequence(8);
    emit(shared.prefill(ids));
    require(model.stats().hits==0);
    ids.back()=31999;
    auto reused=model.sequence(8);
    auto tail=reused.prefill(ids);
    emit(tail);
    require(model.stats().hits==32);
    auto isolated=model.sequence(9);
    auto cold=isolated.prefill(ids);
    emit(cold);
    compare(tail,cold);
    compare(tail,model.sequence().prefill(ids));
    require(model.stats().hits==32);
    model.clear_prefixes();
    require(model.stats().cached_tokens==0);
    compare(reused.step(11),isolated.step(11));
    if (out.is_open()) out.close();
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
