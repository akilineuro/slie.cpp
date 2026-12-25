// Local CPU comparison. Reuse the last prompt feature to select an output
// head before scoring the first token. Both heads share the same KV state.
#include "slie/context_gate.hpp"
#include "slie/sequence.hpp"
#include "slie/tokenizer.hpp"
#include <chrono>
#include <iostream>
#include <sstream>

using namespace slie;
using namespace std;
using Clock=chrono::steady_clock;
using Tokens=vector<uint32_t>;

static vector<float> capture(Sequence& seq,span<const uint32_t> ids) {
    seq.reset();
    if (ids.size()>64) {
        seq.prefill(ids.first(ids.size()-64),false);
        ids=ids.last(64);
    }
    vector<BatchItem> items;
    for (size_t i=0;i<ids.size();++i) items.push_back({seq,ids[i],i+1==ids.size()});
    return Sequence::batch_features(items);
}

int main(int argc,char** argv) try {
    if (argc!=4) throw invalid_argument("usage: slie-context-bench MODEL PARENT CHILD");
    Qwen2 model(argv[1]);
    auto p=OutputAdapter::load(model,argv[2]),c=OutputAdapter::load(model,argv[3]);
    Tokenizer tok(model.file());
    const auto& cfg=model.config();
    KVPool pool(model,uint64_t(cfg.context)+15,Precision::Q8,1ULL<<30);
    Sequence seq(pool);
    vector<vector<float>> pos,neg;
    vector<pair<Tokens,bool>> queries;
    size_t bytes=0;
    string line;
    while (getline(cin,line)) {
        if ((bytes+=line.size()+1)>(1U<<20)) throw length_error("input too large");
        istringstream in(line);
        string kind;
        in>>kind;
        Tokens ids;
        for (string token;in>>token;) {
            if (token.find_first_not_of("0123456789")!=string::npos || token.size()>10)
                throw invalid_argument("invalid token");
            auto v=stoull(token);
            if (v>=cfg.vocab || ids.size()>=cfg.context) throw invalid_argument("out of range");
            ids.push_back(uint32_t(v));
        }
        if (ids.empty()) throw invalid_argument("missing prompt");
        if (kind=="P" || kind=="N") {
            auto& rows=kind=="P" ? pos : neg;
            if (rows.size()>=(kind=="P" ? 64U : 256U)) throw length_error("calibration limit");
            rows.push_back(capture(seq,ids));
        } else {
            if ((kind!="0" && kind!="1") || queries.size()>=256 || ids.size()+7>cfg.context)
                throw invalid_argument("invalid benchmark query");
            queries.emplace_back(std::move(ids),kind=="1");
        }
    }
    if (cin.bad() || queries.empty()) throw invalid_argument("incomplete input");
    ContextGate gate(p,c,pos,neg,1.);
    auto run=[&](size_t i,int mode,bool report) {
        auto& [prompt,expected]=queries[i];
        auto start=Clock::now();
        auto head=expected ? c : p;
        if (mode==2) head=gate.select(capture(seq,prompt));
        auto x=capture(seq,prompt);
        if (mode==1) head=gate.select(x);
        if ((head==c)!=expected) throw runtime_error("unexpected route");
        Tokens answer;
        for (unsigned j=0;j<8;++j) {
            auto logits=output_logits(model,Precision::Q8,x);
            head->head().add(x,logits);
            auto id=uint32_t(max_element(logits.begin(),logits.end())-logits.begin());
            answer.push_back(id);
            if (tok.stop(id) || j==7) break;
            BatchItem item{seq,id,true};
            x=Sequence::batch_features(span(&item,1));
        }
        const auto elapsed=chrono::duration_cast<chrono::nanoseconds>(Clock::now()-start).count();
        if (report) {
            cout<<i<<' '<<mode<<' '<<(head==c)<<' '<<elapsed;
            for (auto token:answer) cout<<' '<<token;
            cout<<'\n';
        }
    };
    for (int mode=0;mode<3;++mode) run(0,mode,false);
    for (int mode:{0,1,2,2,1,0})
        for (size_t i=0;i<queries.size();++i) run(i,mode,true);
    if (!cout) throw runtime_error("output failure");
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
