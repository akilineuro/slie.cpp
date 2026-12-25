#include "slie/metal.hpp"
#include "slie/sequence.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace slie;
using Vec=std::vector<float>;

static void compare(const Vec& a, const Vec& b) {
    if (a.size()!=b.size() || a.empty()) throw std::runtime_error("wrong logit count");
    double sum=0;
    for (size_t i=0; i<a.size(); ++i) sum+=std::pow(double(a[i])-b[i],2);
    auto rms=std::sqrt(sum/a.size());
    auto top=[](const Vec& x){return std::max_element(x.begin(),x.end())-x.begin();};
    std::cout<<"CPU vs Metal RMSE "<<rms<<" top "<<top(a)<<" vs "<<top(b)<<std::endl;
    if (!(rms<0.005) || top(a)!=top(b)) throw std::runtime_error("Metal differs from CPU");
}
int main(int argc,char** argv) try {
    if (argc!=2) return 2;
    if (!MetalModel::available()) return 77;
    Qwen2 model(argv[1]);
    MetalModel gpu(model);
    std::cout<<gpu.device_name()<<std::endl;
    MetalSequence session(gpu,514), other(gpu,3);
    Sequence cpu(model,514);
    std::vector<uint32_t> ids{9707,11,1879};
    for (auto id : ids) compare(cpu.step(id),session.step(id));
    auto independent=other.prefill(ids);
    cpu.reset();
    compare(cpu.prefill(ids),independent);
    try { other.step(1); return 1; } catch (const std::length_error&) {}
    try { session.step(model.config().vocab); return 1; } catch (const std::out_of_range&) {}
    if (session.size()!=3 || other.size()!=3) return 1;
    compare(cpu.step(0),session.step(0));
    cpu.reset(); session.reset();
    ids.clear();
    for (uint32_t i=0;i<65;++i) ids.push_back(42+i);
    compare(cpu.prefill(ids),session.prefill(ids));
    compare(cpu.step(42),session.step(42));
    for (size_t length : {4,9,19,20,31,32,33,47,63,64}) {
        cpu.reset();
        session.reset();
        auto part=std::span(ids).first(length);
        compare(cpu.prefill(part),session.prefill(part));
        compare(cpu.step(11),session.step(11));
    }
    cpu.reset();
    session.reset();
    for (uint32_t i=65;i<513;++i) ids.push_back(42+i);
    compare(cpu.prefill(ids),session.prefill(ids));
    compare(cpu.step(100),session.step(100));
    other.reset();
    cpu.reset();
    compare(cpu.step(42),other.step(42));
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
