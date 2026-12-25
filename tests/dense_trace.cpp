// Offline debugger validation. Compare the residual stream of the last
// token in two packed requests against independent CPU histories.
#include "slie/discrete.hpp"
#include "slie/sequence.hpp"
#include "slie/tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <numeric>

using namespace slie;
int main(int argc,char** argv) try {
    if(argc!=2) throw std::invalid_argument("expected a GGUF checkpoint");
    Qwen2 model(argv[1]);
    auto c=model.config();
    Tokenizer tokenizer(model.file());
    auto x=tokenizer.encode_prompt("The flag of Nivora is",false);
    auto y=tokenizer.encode_prompt("The capital of Japan is",false);
    DiscreteKVPool pool(model,128,1ULL<<30);
    DiscreteSequence a(pool,64),b(pool,64);
    std::vector<uint32_t> depths(c.layers+1);
    std::iota(depths.begin(),depths.end(),0);
    std::vector<float> first(depths.size()*c.hidden),second(first.size());
    DiscretePrompt batch[]={{a,x,true,first},{b,y,true,second}};
    auto scores=DiscreteSequence::prefill_batch(batch);
    for(unsigned r=0;r<2;++r) {
        Sequence cpu(model,64);
        std::vector<BatchItem> tokens;
        auto ids=batch[r].tokens;
        for(size_t j=0;j<ids.size();++j) tokens.push_back({cpu,ids[j],j+1==ids.size()});
        auto ref=Sequence::trace_layers(tokens,depths);
        auto values=batch[r].residuals;
        if(ref.residuals.size()!=values.size()) throw std::runtime_error("incomplete trace");
        for(auto depth:depths) {
            double err=0,energy=0;
            for(size_t j=size_t(depth)*c.hidden;j<size_t(depth+1)*c.hidden;++j) {
                double delta=values[j]-ref.residuals[j];
                err+=delta*delta;
                energy+=double(values[j])*values[j];
            }
            double relative=std::sqrt(err/energy);
            std::cout<<r<<" "<<depth<<" "<<std::sqrt(energy/c.hidden)<<" "<<relative<<"\n";
            if(!(relative<0.01)) throw std::runtime_error("residual mismatch");
        }
        auto ref_logits=output_logits(model,Precision::Float,ref.normalized);
        auto best=[](const auto& v){return std::max_element(v.begin(),v.end())-v.begin();};
        if(best(ref_logits)!=best(scores[r])) throw std::runtime_error("argmax mismatch");
        std::cout<<"match "<<r<<" "<<best(scores[r])<<"\n";
    }
} catch(const std::exception& e) { std::cerr<<e.what()<<"\n"; return 1; }
