// Replay an identical graph shape with different causal lengths, token IDs,
// page assignments and output rows. Compare with independent CPU histories.
#include "slie/discrete.hpp"
#include "slie/sequence.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>

using namespace slie;
using Tokens=std::vector<std::uint32_t>;

void compare(const std::vector<float>& scores,const std::vector<float>& ref) {
    if(scores.empty() || scores.size()!=ref.size()) throw std::runtime_error("invalid score count");
    double sq=0,peak=0;
    for(size_t i=0;i<scores.size();++i) {
        double diff=std::abs(double(scores[i])-ref[i]);
        peak=std::max(diff,peak);
        sq+=diff*diff;
    }
    auto best=[](const auto& x){return std::max_element(x.begin(),x.end())-x.begin();};
    auto rms=std::sqrt(sq/scores.size());
    std::cout<<"max "<<peak<<" rms "<<rms<<" argmax "<<best(scores)<<" "<<best(ref)<<'\n';
    if(!(peak<.01 && rms<.002 && best(scores)==best(ref))) throw std::runtime_error("replay mismatch");
}

int main(int argc,char** argv) try {
    if(argc!=2) throw std::invalid_argument("expected Qwen checkpoint");
    Qwen2 model(argv[1]);
    DiscreteKVPool pool(model,1024,1ULL<<30);
    if(pool.prefill_width()<128) throw std::runtime_error("tensor path inactive");
    DiscreteSequence a(pool,256),b(pool,256);
    std::mt19937 gen(4090);
    auto tokens=[&](size_t n){
        Tokens ids(n);
        for(auto& x:ids) x=gen()%model.config().vocab;
        return ids;
    };
    for(unsigned split:{17u,85u}) {
        auto x=tokens(split),y=tokens(128-split);
        DiscretePrompt first[]={{a,x},{b,y}};
        auto result=DiscreteSequence::prefill_batch(first);
        Sequence cpu_a(model),cpu_b(model);
        compare(result[0],cpu_a.prefill(x));
        compare(result[1],cpu_b.prefill(y));
        for(unsigned j=0;j<3;++j) {
            auto t=tokens(2);
            DiscreteDecode next[]={{b,t[0]},{a,t[1]}};
            auto logits=DiscreteSequence::decode(next);
            compare(logits[0],cpu_b.step(t[0]));
            compare(logits[1],cpu_a.step(t[1]));
        }
        a.reset();
        b.reset();
        if(pool.stats().resident) throw std::runtime_error("leaked pages");
    }
    if(pool.prefill_width()>=512) {
        // Four different private page maps land in the same four-row tile.
        // Keep the second user's history fixed across graph replays while
        // changing the preceding user, both following users and page contents.
        DiscreteSequence c(pool,128),d(pool,128);
        auto history=tokens(33),fixed=tokens(1);
        std::vector<float> baseline;
        for(unsigned trial=0;trial<2;++trial) {
            b.prefill(history,false);
            auto x=tokens(1),y=tokens(1),z=tokens(125);
            DiscretePrompt group[]={{a,x},{b,fixed},{c,y},{d,z}};
            auto scores=DiscreteSequence::prefill_batch(group);
            if(!trial) {
                Sequence cpu(model);
                cpu.prefill(history);
                compare(scores[1],cpu.step(fixed[0]));
                baseline=scores[1];
            } else if(scores[1]!=baseline) {
                throw std::runtime_error("other requests changed private logits");
            }
            a.reset();
            b.reset();
            c.reset();
            d.reset();
            if(pool.stats().resident) throw std::runtime_error("mixed batch leaked pages");
        }
        std::cout<<"private logits identical across four-way replay\n";
        DiscreteSequence full(pool,1024);
        // Exercise the widest graph twice, followed by an uncaptured shape.
        for(unsigned n:{1024u,1024u,97u}) {
            auto ids=tokens(n);
            Sequence cpu(model);
            auto scores=full.prefill(ids);
            compare(scores,cpu.prefill(ids));
            full.reset();
            if(pool.stats().resident) throw std::runtime_error("wide batch leaked pages");
        }
    }
} catch(const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
