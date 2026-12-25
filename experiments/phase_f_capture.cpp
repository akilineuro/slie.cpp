// Teacher-force complete answer paths, capturing the final FFN input and residual.
#include "slie/metal.hpp"
#include "slie/tokenizer.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <memory>
using namespace std;
using namespace slie;

int main(int argc,char** argv) try {
    if (argc!=2) throw invalid_argument("expected GGUF");
    Qwen2 model(argv[1]);
    Tokenizer tok(model.file());
    string prefix,prompt;
    if (!(cin>>quoted(prefix))) throw invalid_argument("missing prefix");
    auto shared=tok.encode(prefix);
    MetalModel gpu(model);
    MetalKVPool pool(gpu,3072,1ULL<<30,shared,kv_format("int4"));
    while (cin>>ws && !cin.eof()) {
        vector<unique_ptr<MetalSequence>> seq;
        vector<vector<uint32_t>> tails;
        vector<vector<Sequence::FinalDownRow>> rows;
        for (int j=0;j<8 && cin>>ws && !cin.eof();++j) {
            unsigned n;
            if (!(cin>>quoted(prompt)>>n) || !n || n>32) throw invalid_argument("invalid row");
            tails.emplace_back(n-1);
            for (auto& id:tails.back()) if (!(cin>>id)) throw invalid_argument("short continuation");
            auto ids=tok.encode(prefix+prompt);
            if (ids.size()<=shared.size() || !equal(shared.begin(),shared.end(),ids.begin()))
                throw invalid_argument("prefix mismatch");
            seq.push_back(make_unique<MetalSequence>(pool,3072));
            auto& s=*seq.back();
            if (!shared.empty()) s.attach_public_prefix(false);
            auto x=span<const uint32_t>(ids).subspan(shared.size());
            while (x.size()>64) {s.prefill(x.first(64),false);x=x.subspan(64);}
            MetalPrompt item{s,x};
            rows.push_back(MetalSequence::capture_final_down({&item,1}));
        }
        for (size_t t=0;;++t) {
            vector<MetalPrompt> batch;
            vector<size_t> index;
            for (size_t j=0;j<seq.size();++j) if(t<tails[j].size()){
                index.push_back(j);
                batch.push_back({*seq[j],{&tails[j][t],1}});
            }
            if(batch.empty()) break;
            auto states=MetalSequence::capture_final_down(batch);
            for(size_t j=0;j<states.size();++j) rows[index[j]].push_back(std::move(states[j]));
        }
        for(auto& path:rows) for(auto& r:path) for(auto* v:{&r.activation,&r.residual})
            cout.write(reinterpret_cast<const char*>(v->data()),v->size()*sizeof(float));
        if(!cout) throw runtime_error("write failed");
    }
} catch(const exception& e){cerr<<e.what()<<'\n';return 1;}
