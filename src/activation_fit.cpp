// Offline Qwen experiment. Emit source features or bake two rank-one factors.
#include "slie/metal.hpp"
#include "slie/merge.hpp"
#include "slie/tokenizer.hpp"
#include <fstream>
#include <sstream>
#include <iomanip>
#include <iostream>
#include <stdexcept>
#include <algorithm>
using namespace std;
using namespace slie;

int main(int argc,char** argv) try {
    if (argc!=2 && argc!=4 && argc!=5) throw invalid_argument("usage: slie-fit-activation MODEL [FACTORS [ADAPTER] DEST]");
    Qwen2 model(argv[1]);
    const auto& c=model.config();
    if (c.hidden!=896 || c.layers!=24 || c.heads!=14) throw invalid_argument("expected Qwen 0.5B");
    if (argc==5) {
        ifstream f(argv[2],ios::binary);
        constexpr unsigned rank=2;
        LoRA::Factors factors;
        auto read=[&](vector<float>& v,size_t n) {
            v.resize(n);
            if (!f.read(reinterpret_cast<char*>(v.data()),n*sizeof(float)))
                throw invalid_argument("short final factors");
        };
        read(factors.a,rank*c.intermediate);
        read(factors.b,rank*c.hidden);
        if (f.peek()!=EOF) throw invalid_argument("trailing final factors");
        LoRA layer(c.intermediate,c.hidden,rank,rank,std::move(factors));
        string_view recipe="activation-replay-final-v1";
        FinalDownAdapter::save(model,argv[3],layer,
            sha256({reinterpret_cast<const uint8_t*>(recipe.data()),recipe.size()}));
        auto adapter=FinalDownAdapter::load(model,argv[3]);
        cout<<hex_digest(merge_gguf(model,*adapter,argv[4],ExportFormat::Mixed))<<endl;
        return 0;
    }
    if (argc==4) {
        ifstream f(argv[2],ios::binary);
        vector<float> factors(4*c.hidden);
        if (!f.read(reinterpret_cast<char*>(factors.data()),factors.size()*sizeof(float)) ||
            f.peek()!=EOF) throw invalid_argument("bad factor length");
        cout<<hex_digest(merge_attention_pair(model,factors,argv[3]))<<endl;
        return 0;
    }
    auto write=[](span<const float> row) {
        cout.write(reinterpret_cast<const char*>(row.data()),row.size_bytes());
        if (!cout) throw runtime_error("feature write");
    };
    bool final=false;
    if (cin.peek()=='!') {cin.get(); final=true;}
    vector<float> w(size_t(c.hidden)*c.hidden);
    model.file().decode("blk.15.attn_output.weight",0,w);
    if (!final) write(w);
    else cout.write(reinterpret_cast<const char*>(&c.intermediate),sizeof(c.intermediate));
    Tokenizer tok(model.file());
    string prefix,prompt,tail;
    if (!(cin>>quoted(prefix))) throw invalid_argument("missing prefix");
    auto shared=tok.encode(prefix);
    if (shared.size()!=2048 && !(final && shared.empty())) throw invalid_argument("expected 2048 shared tokens");
    MetalModel gpu(model);
    MetalKVPool pool(gpu,2304,1ULL<<30,shared,kv_format("int4"));
    vector<float> tape(3*c.layers*c.hidden);
    while (cin>>ws && !cin.eof()) {
        if (!(cin>>quoted(prompt)>>quoted(tail))) throw invalid_argument("missing example");
        auto ids=tok.encode(prefix+prompt);
        if (ids.size()<=shared.size() || !equal(shared.begin(),shared.end(),ids.begin()))
            throw invalid_argument("invalid suffix");
        MetalSequence seq(pool,2304);
        if (!shared.empty()) seq.attach_public_prefix(false);
        auto capture=[&](span<const uint32_t> tokens) {
            if (final) {
                if (tokens.size()>64) {
                    seq.prefill(tokens.first(64),false);
                    tokens=tokens.subspan(64);
                }
                MetalPrompt input{seq,tokens};
                auto rows=MetalSequence::capture_final_down({&input,1});
                write(rows.front().activation);
                write(rows.front().residual);
                return;
            }
            seq.probe(tokens,{tape});
            for (unsigned site:{45,48,49}) write(span(tape).subspan(site*c.hidden,c.hidden));
        };
        auto continuation=tok.encode(tail);
        if (final && tail.starts_with('@')) {
            continuation.clear();
            istringstream stream(tail.substr(1));
            uint32_t id;
            while (stream>>id) continuation.push_back(id);
            if (!stream.eof()) throw invalid_argument("invalid continuation");
        }
        uint32_t rows=1+continuation.size();
        cout.write(reinterpret_cast<char*>(&rows),sizeof(rows));
        capture(span(ids).subspan(shared.size()));
        for (auto id:continuation) capture({&id,1});
    }
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
