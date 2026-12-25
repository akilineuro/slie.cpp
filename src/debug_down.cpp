// Offline causal interventions on an appended final-block LoRA update.
#include "slie/metal.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <stdexcept>

using namespace std;
using namespace slie;

static unsigned number(string_view s) {
    unsigned n{};
    auto [p,ec]=from_chars(s.data(),s.data()+s.size(),n);
    if (ec!=errc{} || p!=s.data()+s.size()) throw invalid_argument("invalid unsigned integer");
    return n;
}

static void lineage(const FinalDownAdapter& p,const FinalDownAdapter& c) {
    const auto& a=p.down();
    const auto& b=c.down();
    if (p.id()!=c.parent() || b.rank()<=a.rank() || b.rank()-a.rank()>6)
        throw invalid_argument("expected direct parent with 1..6 appended components");
    if (memcmp(a.weights().a.data(),b.weights().a.data(),a.input()*a.rank()*sizeof(float)))
        throw invalid_argument("inherited A changed");
    for (size_t i=0;i<a.output();++i)
        if (memcmp(a.weights().b.data()+i*a.rank(),b.weights().b.data()+i*b.rank(),a.rank()*sizeof(float)))
            throw invalid_argument("inherited B changed");
}

int main(int argc,char** argv) try {
    if (argc!=6 && argc!=8) throw invalid_argument(
        "usage: slie-debug-down MODEL PARENT CHILD FORMAT SHARED < IDS or MODEL PARENT CHILD --save COLUMN EIGHTHS OUTPUT");
    Qwen2 model(argv[1]);
    auto parent=FinalDownAdapter::load(model,argv[2]),child=FinalDownAdapter::load(model,argv[3]);
    lineage(*parent,*child);
    const size_t first=parent->down().rank(),rank=child->down().rank();
    if (argc==8) {
        const auto column=number(argv[5]),units=number(argv[6]);
        if (string_view(argv[4])!="--save" || column<first || column>=rank || units>=8)
            throw invalid_argument("expected appended column and 0..7 eighths");
        const auto& d=child->down();
        auto weights=d.weights();
        for (size_t i=0;i<d.output();++i) weights.b[i*rank+column]*=float(units)/8;
        LoRA variant(d.input(),d.output(),rank,d.alpha(),std::move(weights));
        string recipe="debug-down-v1/"+hex_digest(child->id())+"/"+to_string(column)+"/"+to_string(units)+"\n";
        auto hash=sha256({reinterpret_cast<const uint8_t*>(recipe.data()),recipe.size()});
        auto id=FinalDownAdapter::save(model,argv[7],variant,hash,parent->id());
        if (FinalDownAdapter::load(model,argv[7])->id()!=id) throw runtime_error("save mismatch");
        cout<<hex_digest(id)<<'\n';
        return 0;
    }
    const auto format=kv_format(argv[4]);
    const auto shared=number(argv[5]);
    const auto& cfg=model.config();
    // Read prompt size, target ID, rival ID and the exact causal input IDs.
    unsigned prompt,target,rival;
    if (!(cin>>prompt>>target>>rival) || shared%64 || shared>=prompt ||
        target>=cfg.vocab || rival>=cfg.vocab || target==rival) throw invalid_argument("invalid probe header");
    vector<uint32_t> ids;
    string token;
    while (cin>>token) {
        auto id=number(token);
        if (id>=cfg.vocab || ids.size()>=cfg.context) throw invalid_argument("invalid probe token or context");
        ids.push_back(id);
    }
    if (!cin.eof() || ids.size()<=prompt) throw invalid_argument("probe requires at least one continuation ID");
    MetalModel gpu(model);
    const auto inputs=span<const uint32_t>(ids);
    MetalKVPool pool(gpu,(ids.size()+63)/64*64,1ULL<<30,inputs.first(shared),format);
    auto original=make_shared<MetalAdapter>(gpu,*parent);
    MetalSequence session(pool,uint32_t(ids.size()),original);
    if (shared) session.attach_public_prefix(false);
    session.prefill(inputs.subspan(shared,prompt-shared),false);
    for (size_t i=prompt;i+1<ids.size();++i) session.step(ids[i]);
    const auto keep=uint32_t(ids.size()-1);
    cout<<setprecision(17)<<"probe\tstage\tleft\tright\tgap\ttop\trank\n";
    auto run=[&](string name,MetalAdapter::Ptr adapter,bool trace) {
        if (session.size()!=keep) session.rewind_for_retry(keep,adapter);
        vector<MetalSequence::ChoiceScores> scores;
        if (trace) {
            scores=session.trace_choices(ids.back(),target,rival);
            // Re-evaluate this decision with a separate equivalent adapter for the full vocabulary.
            auto& source=name=="parent" ? parent : child;
            session.rewind_for_retry(keep,make_shared<MetalAdapter>(gpu,*source));
            for (size_t i=0;i+1<scores.size();++i) {
                string stage=i ? to_string((i-1)/2)+(i%2?".attention":".ffn") : "embedding";
                cout<<name<<'\t'<<stage<<'\t'<<scores[i].left<<'\t'<<scores[i].right<<'\t'
                    <<double(scores[i].left)-scores[i].right<<"\t-\t-\n";
            }
        }
        auto y=session.step(ids.back());
        if (trace && (scores.back().left!=y[target] || scores.back().right!=y[rival]))
            throw runtime_error("traced logits differ from replay");
        size_t position=1;
        for (size_t j=0;j<y.size();++j)
            position+=y[j]>y[target] || (y[j]==y[target] && j<target);
        cout<<name<<"\toutput\t"<<y[target]<<'\t'<<y[rival]<<'\t'<<double(y[target])-y[rival]
            <<'\t'<<(max_element(y.begin(),y.end())-y.begin())<<'\t'<<position<<'\n';
        return y;
    };
    auto p=run("parent",original,true);
    auto c=run("child",make_shared<MetalAdapter>(gpu,*child),true);
    vector<float> scales(rank,1);
    const unsigned end=1u<<(rank-first);
    for (unsigned mask=0;mask<end;++mask) {
        for (size_t j=first;j<rank;++j) scales[j]=float((mask>>(j-first))&1);
        auto y=run("mask-"+to_string(mask),make_shared<MetalAdapter>(gpu,*child,scales),false);
        if ((!mask && y!=p) || (mask==end-1 && y!=c)) throw runtime_error("endpoint mismatch");
    }
    for (size_t j=first;j<rank;++j) {
        for (unsigned units=1;units<8;++units) {
            scales[j]=float(units)/8;
            run("column-"+to_string(j)+"-"+to_string(units),make_shared<MetalAdapter>(gpu,*child,scales),false);
        }
        scales[j]=1;
    }
    if (!cout) throw runtime_error("write failure");
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
