// Offline causal intervention on one prompt row. Never loads an adapter.
#include "slie/metal.hpp"
#include "slie/tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace std;
using namespace slie;

int main(int argc,char** argv) try {
    if (argc!=2) throw invalid_argument("usage: slie-debug-base MODEL < probes");
    Qwen2 model(argv[1]);
    Tokenizer tokenizer(model.file());
    const auto& c=model.config();
    string prefix,source,donor;
    unsigned target,rival;
    if (!(cin>>target>>rival>>quoted(prefix)>>quoted(source)>>quoted(donor)) ||
        target>=c.vocab || rival>=c.vocab || target==rival)
        throw invalid_argument("invalid probe header");
    auto shared=tokenizer.encode(prefix);
    if (shared.size()%64 || shared.size()+256>c.context)
        throw invalid_argument("invalid public prefix");
    MetalModel gpu(model);
    MetalKVPool pool(gpu,shared.size()+256,1ULL<<30,shared,kv_format("int4"));
    const size_t sites=3ULL*c.layers;
    if (sites*c.hidden>(32ULL<<20)) throw length_error("probe too large");
    vector<float> a(sites*c.hidden),b(a.size()),delta(c.hidden);
    // Align both trajectories on the donor's first N generated IDs.
    // Only calibration uses forced tokens. Queries always decode freely.
    unsigned steps;
    int anchor;
    if (!(cin>>steps>>anchor) || steps>16 || anchor < -1 || anchor>=int(sites) ||
        (steps==0 && anchor!=-1)) throw invalid_argument("invalid alignment");
    vector<uint32_t> path;
    vector<float> initial(c.hidden);
    bool ready=false;
    auto run=[&](const string& text,MetalSequence::Probe* probe,bool calibrate=false) {
        auto ids=tokenizer.encode(prefix+text);
        if (ids.size()<=shared.size() || ids.size()>shared.size()+224 ||
            !equal(shared.begin(),shared.end(),ids.begin()))
            throw invalid_argument("invalid private suffix");
        MetalSequence seq(pool,shared.size()+256);
        if (!shared.empty()) seq.attach_public_prefix(false);
        auto input=span<const uint32_t>(ids).subspan(shared.size());
        MetalSequence::Probe start{{},initial,size_t(max(0,anchor))};
        auto logits=ready ? (anchor>=0 && !(calibrate && path.empty()) ?
                              seq.probe(input,start) : seq.prefill(input)) :
                             (probe ? seq.probe(input,*probe) : seq.prefill(input));
        if (steps && calibrate) {
            const bool recording=path.empty();
            for (unsigned i=0;i<steps;++i) {
                if (recording) path.push_back(max_element(logits.begin(),logits.end())-logits.begin());
                logits=i+1==steps ? seq.probe({&path[i],1},*probe) : seq.step(path[i]);
            }
            return;
        }
        vector<uint32_t> generated;
        cout<<setprecision(9);
        bool measured=false;
        for (int i=0;i<32;++i) {
            uint32_t id=max_element(logits.begin(),logits.end())-logits.begin();
            if (unsigned(i)==(ready ? steps : 0)) {
                cout<<logits[target]<<' '<<logits[rival];
                measured=true;
            }
            generated.push_back(id);
            if (tokenizer.stop(id) || tokenizer.piece(id).find('\n')!=string_view::npos) break;
            if (i<31) logits=ready && probe && unsigned(i+1)==steps ?
                seq.probe({&id,1},*probe) : seq.step(id);
        }
        if (!measured) cout<<"NA NA";
        for (auto id:generated) cout<<' '<<id;
        cout<<endl;
    };
    MetalSequence::Probe first{a},second{b};
    run(source,&first);
    run(donor,&second);
    string text;
    if (steps) {
        if (anchor>=0) for (size_t j=0;j<c.hidden;++j) {
            size_t k=size_t(anchor)*c.hidden+j;
            initial[j]=b[k]-a[k];
        }
        ready=true;
        run(donor,&second,true);
        run(source,&first,true);
    }
    int site,head;
    float scale;
    while (cin>>ws && !cin.eof()) {
        if (!(cin>>site>>head>>scale>>quoted(text)) || site < -1 || site>=int(sites) ||
            head < -1 || head>=int(c.heads) || (head>=0 && site%3!=0) ||
            !isfinite(scale) || abs(scale)>8)
            throw invalid_argument("invalid site, head, scale or prompt");
        if (site<0) {
            run(text,nullptr);
            continue;
        }
        for (size_t j=0;j<c.hidden;++j) {
            size_t k=size_t(site)*c.hidden+j;
            delta[j]=(head<0 || int(j/c.head_width())==head) ? scale*(b[k]-a[k]) : 0;
        }
        MetalSequence::Probe change{{},delta,size_t(site)};
        run(text,&change);
    }
    if (!cin.eof()) throw runtime_error("input error");
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
