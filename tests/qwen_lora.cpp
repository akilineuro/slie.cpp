#include "slie/lora.hpp"
#include "slie/loss.hpp"
#include "slie/tokenizer.hpp"
#include <iostream>
#include <cmath>
#include <stdexcept>

using namespace slie;
using Vec=std::vector<float>;

static void trial(const Qwen2& model,const std::string& fixture) {
    const auto& cfg=model.config();
    Tokenizer tokenizer(model.file());
    auto ids=tokenizer.encode(fixture);
    if (ids.size()<4 || tokenizer.piece(ids.back())!="7") throw std::runtime_error("adapter fixture failed");
    // Synthetic local smoke test only. Train on the final three digits, never save a candidate.
    constexpr size_t count=3;
    auto start=ids.size()-count;
    Sequence frozen(model,0,Precision::Q8);
    std::vector<BatchItem> batch;
    for (size_t i=0;i+1<ids.size();++i) batch.push_back({frozen,ids[i],i+1>=start});
    Vec features;
    auto logits=Sequence::batch(batch,&features);
    if (features.size()!=count*cfg.hidden) throw std::runtime_error("adapter fixture failed");
    LoRA base(cfg.hidden,cfg.vocab,4,4,42);
    auto candidate=base;
    auto loss=[&](const LoRA& adapter,LoRA::Factors* grad=nullptr){
        double total=0;
        Vec derivative(cfg.vocab);
        for (size_t i=0;i<count;++i) {
            auto input=std::span(features).subspan(i*cfg.hidden,cfg.hidden);
            auto scores=logits[start-1+i];
            adapter.add(input,scores);
            auto row=cross_entropy(scores,ids[start+i],derivative);
            total+=row.nll;
            if (grad) {
                for (float& d : derivative) d/=float(count);
                adapter.backward(input,derivative,*grad);
            }
        }
        return total/count;
    };
    auto original=loss(base);
    auto ref=score(model,ids,start,Precision::Q8);
    double check=0;
    for (const auto& r : ref) check+=r.nll;
    if (std::abs(check/count-original)>1e-6) throw std::runtime_error("base feature misalignment");
    double before=original;
    for (int epoch=0;epoch<10;++epoch) {
        auto grad=candidate.zero_grad();
        loss(candidate,&grad);
        double step=0.02;
        for (int tries=0;tries<12;++tries) {
            auto trial=candidate.updated(grad,step,1);
            auto after=loss(trial);
            if (after<before) {
                candidate=std::move(trial);
                before=after;
                break;
            }
            step*=0.5;
        }
    }
    std::cout<<"Qwen rank-4 output adapter training NLL "<<original<<" to "<<loss(candidate)
             <<", frozen "<<loss(base)<<std::endl;
    if (!(loss(candidate)<original && loss(base)==original)) throw std::runtime_error("adapter fixture failed");
    frozen.reset();
    if (Sequence::batch(batch)!=logits) throw std::runtime_error("base changed");
}


int main(int argc,char** argv) {
    if (argc!=2) return 2;
    Qwen2 model(argv[1]);
    trial(model,"def add_137(x):\n    return x + 137");
    trial(model,"def adjust(x):\n    return x + 137");
}
