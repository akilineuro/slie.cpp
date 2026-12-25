// Offline interpolation of a direct linear output-head update in factor space.
#include "slie/adapter.hpp"
#include <charconv>
#include <iostream>
#include <stdexcept>
#include <string_view>

using namespace slie;

int main(int argc, char** argv) try {
    if (argc!=6) throw std::invalid_argument("usage: slie-scale-step MODEL PARENT CHILD OUTPUT PER_MILLE");
    std::string_view text(argv[5]);
    unsigned amount=0;
    const auto [end,error]=std::from_chars(text.data(),text.data()+text.size(),amount);
    if (error!=std::errc{} || end!=text.data()+text.size() || !amount || amount>=1000)
        throw std::invalid_argument("expected an integer strength from 1 to 999 per mille");
    Qwen2 model(argv[1]);
    const auto parent=OutputAdapter::load(model,argv[2]);
    const auto child=OutputAdapter::load(model,argv[3]);
    if (child->parent()!=parent->id()) throw std::invalid_argument("expected direct parent");
    const auto& p=parent->head();
    const auto& c=child->head();
    if (p.rectified() || c.rectified() || p.rank()!=c.rank() || p.alpha()!=c.alpha())
        throw std::invalid_argument("expected compatible linear output heads");
    auto factors=p.weights();
    const auto blend=[amount](auto& values,const auto& target) {
        if (values.size()!=target.size()) throw std::invalid_argument("factor shape mismatch");
        for (std::size_t i=0;i<values.size();++i)
            values[i]=static_cast<float>((double(values[i])*(1000-amount)+double(target[i])*amount)/1000);
    };
    blend(factors.a,c.weights().a);
    blend(factors.b,c.weights().b);
    for (const auto* head : {&p,&c})
        if (factors.a==head->weights().a && factors.b==head->weights().b)
            throw std::invalid_argument("rounded factors unchanged from endpoint");
    LoRA scaled(p.input(),p.output(),p.rank(),p.alpha(),std::move(factors));
    const auto recipe_text="scale-step-v1/"+hex_digest(parent->id())+"/"+hex_digest(child->id())+
                           "/"+std::to_string(amount)+"\n";
    const auto recipe=sha256({reinterpret_cast<const std::uint8_t*>(recipe_text.data()),recipe_text.size()});
    const auto id=OutputAdapter::save(model,argv[4],scaled,recipe,parent->id());
    const auto saved=OutputAdapter::load(model,argv[4]);
    if (saved->id()!=id || saved->recipe()!=recipe || saved->parent()!=parent->id() ||
        saved->head().weights().a!=scaled.weights().a || saved->head().weights().b!=scaled.weights().b)
        throw std::runtime_error("scaled step did not round trip");
    std::cout<<"source_id\t"<<hex_digest(child->id())<<"\nparent_id\t"<<hex_digest(parent->id())
             <<"\nstrength\t"<<amount<<"\nadapter_id\t"<<hex_digest(id)
             <<"\nrecipe_id\t"<<hex_digest(recipe)<<'\n';
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
