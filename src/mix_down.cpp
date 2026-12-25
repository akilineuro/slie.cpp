// Offline convex combination of two direct final-down extensions.
#include "slie/adapter.hpp"
#include <charconv>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace slie;
namespace {
void check_extension(const FinalDownAdapter& parent,const FinalDownAdapter& child) {
    const auto& p=parent.down();
    const auto& c=child.down();
    if (child.parent()!=parent.id() || c.rank()<=p.rank())
        throw std::invalid_argument("expected a direct rank-extending child");
    if (std::memcmp(p.weights().a.data(),c.weights().a.data(),p.weights().a.size()*sizeof(float)))
        throw std::invalid_argument("inherited A changed");
    for (std::size_t i=0;i<p.output();++i)
        if (std::memcmp(p.weights().b.data()+i*p.rank(),c.weights().b.data()+i*c.rank(),p.rank()*sizeof(float)))
            throw std::invalid_argument("inherited B changed");
}

LoRA mix(const LoRA& parent,const LoRA& left,const LoRA& right,unsigned amount) {
    const auto k=parent.rank(),rank=left.rank()+right.rank()-k;
    if (rank>32) throw std::invalid_argument("combined rank exceeds 32");
    LoRA::Factors weights;
    weights.a=left.weights().a;
    const auto tail=std::span(right.weights().a).subspan(k*parent.input());
    weights.a.insert(weights.a.end(),tail.begin(),tail.end());
    weights.b.reserve(rank*parent.output());
    for (std::size_t i=0;i<parent.output();++i) {
        auto prefix=std::span(parent.weights().b).subspan(i*k,k);
        weights.b.insert(weights.b.end(),prefix.begin(),prefix.end());
        // Concatenation avoids cross terms between independently learned A and B.
        auto append=[&](const LoRA& source,unsigned share) {
            const auto row=std::span(source.weights().b).subspan(i*source.rank()+k,source.rank()-k);
            for (const float v:row)
                weights.b.push_back(static_cast<float>(static_cast<double>(v)*share/1000.0));
        };
        append(left,1000-amount);
        append(right,amount);
    }
    return LoRA(parent.input(),parent.output(),rank,static_cast<float>(rank),std::move(weights));
}
}

int main(int argc,char** argv) try {
    if (argc!=7)
        throw std::invalid_argument("usage: slie-mix-down MODEL PARENT LEFT RIGHT OUTPUT RIGHT_PER_MILLE");
    const std::string_view text(argv[6]);
    unsigned amount=0;
    const auto [end,error]=std::from_chars(text.data(),text.data()+text.size(),amount);
    if (error!=std::errc{} || end!=text.data()+text.size() || !amount || amount>=1000)
        throw std::invalid_argument("expected integer right share from 1 to 999");
    Qwen2 model(argv[1]);
    const auto p=FinalDownAdapter::load(model,argv[2]);
    const auto a=FinalDownAdapter::load(model,argv[3]);
    const auto b=FinalDownAdapter::load(model,argv[4]);
    if (a->id()==b->id()) throw std::invalid_argument("expected distinct children");
    check_extension(*p,*a);
    check_extension(*p,*b);
    auto result=mix(p->down(),a->down(),b->down(),amount);
    const auto label="mix-down-v1/"+hex_digest(p->id())+"/"+hex_digest(a->id())+"/"+
                     hex_digest(b->id())+"/"+std::to_string(amount)+"\n";
    const auto recipe=sha256({reinterpret_cast<const std::uint8_t*>(label.data()),label.size()});
    const auto id=FinalDownAdapter::save(model,argv[5],result,recipe,p->id());
    const auto saved=FinalDownAdapter::load(model,argv[5]);
    if (saved->id()!=id || saved->parent()!=p->id() || saved->recipe()!=recipe ||
        saved->down().weights().a!=result.weights().a || saved->down().weights().b!=result.weights().b)
        throw std::runtime_error("mixed adapter readback mismatch");
    std::cout<<"adapter_id\t"<<hex_digest(id)<<"\nrank\t"<<result.rank()<<'\n';
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
