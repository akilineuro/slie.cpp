#include "slie/discrete.hpp"
#include "slie/sequence.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void require(bool ok) {
    if (!ok) throw std::runtime_error("discrete sequence invariant failed");
}
void reject(auto f) {
    try { f(); } catch (const std::logic_error&) {return;}
    throw std::runtime_error("accepted invalid sequence operation");
}
void compare(const std::vector<float>& ref,const std::vector<float>& got) {
    require(ref.size()==got.size());
    double error=0,squared=0;
    for (size_t i=0;i<ref.size();++i) {
        double diff=double(ref[i])-got[i];
        require(std::isfinite(diff));
        error=std::max(error,std::abs(diff));
        squared+=diff*diff;
    }
    double rms=std::sqrt(squared/double(ref.size()));
    auto best=[](const auto& x){return std::max_element(x.begin(),x.end())-x.begin();};
    std::cout<<"logits "<<ref.size()<<" max "<<error<<" rms "<<rms<<" argmax "<<best(ref)<<" "<<best(got)<<std::endl;
    require(error<.01 && rms<.002 && best(ref)==best(got));
}
}

int main(int argc,char** argv) try {
    using namespace slie;
    require(argc==2 || argc==3);
    Qwen2 model(argv[1]);
    auto adapter=argc==3 ? OutputAdapter::load(model,argv[2]) : nullptr;
    std::cout<<DiscreteSequence::backend()<<std::endl;
    reject([&]{DiscreteSequence s(model,0);});
    reject([&]{DiscreteSequence s(model,model.config().context+1);});
    DiscreteSequence seq(model,4,adapter);
    KVPool pool(model,16,Precision::Float,UINT64_MAX,KVFormat::FP32,adapter);
    Sequence cpu(pool);
    const auto vocab=model.config().vocab;
    std::array<uint32_t,2> ids{9707%vocab,11%vocab};
    reject([&]{seq.prefill({});});
    reject([&]{seq.prefill(std::array<uint32_t,2>{9707%vocab,vocab});});
    require(!seq.size());
    compare(cpu.prefill(ids),seq.prefill(ids));
    require(seq.size()==2);
    compare(cpu.step(1879%vocab),seq.step(1879%vocab));
    reject([&]{seq.prefill(ids);});
    require(seq.size()==3);
    compare(cpu.step(0),seq.step(0));
    reject([&]{seq.step(0);});
    require(seq.size()==4);
    seq.reset();
    cpu.reset();
    compare(cpu.step(model.config().vocab-1),seq.step(model.config().vocab-1));
    require(seq.size()==1);
} catch (const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
