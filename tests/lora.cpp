#include "slie/lora.hpp"
#include "../src/projection.hpp"
#include "slie/loss.hpp"
#include <cmath>
#include <iostream>
#include <limits>
#include <stdexcept>

using namespace slie;
using Vec=std::vector<float>;
void close(double a,double b,double tolerance=1e-4) {
    if (!(std::abs(a-b)<tolerance)) throw std::runtime_error("LoRA numerical mismatch");
}
void rejects(auto f) {
    try { f(); } catch (const std::logic_error&) { return; }
    throw std::runtime_error("invalid LoRA operation succeeded");
}

int main() {
    {
        constexpr auto mode=LoRA::Mode::PositiveMargin;
        LoRA head(2,3,1,1,LoRA::Factors{{1,-2},{0,1,0}},mode);
        Vec scores{2,4,6};
        for (Vec x:{Vec{1,1},Vec{2,1}}) {
            head.add(x,scores);
            if (scores!=Vec{2,4,6}) return 1;
        }
        head.add(Vec{5,1},scores);
        if (scores!=Vec{2,7,6}) return 1;
        LoRA pair(2,3,2,2,LoRA::Factors{{1,-1,-1,1},{0,1,0,0,1,0}},mode);
        pair.add(Vec{1,3},scores);
        if (scores!=Vec{4,7,6}) return 1;
        pair.add(Vec{4,1},scores);
        if (scores!=Vec{4,7,9}) return 1;
        for (Vec b:{Vec{1,1,0,0,0,0},Vec{1,0,0,0,1,0},Vec{0,0,1,0,0,0}})
            rejects([&]{LoRA bad(2,3,2,2,LoRA::Factors{{1,1,1,1},b},mode);});
        constexpr auto signed_mode=LoRA::Mode::SignedMargin;
        LoRA signed_pair(2,3,2,2,LoRA::Factors{{1,-1,-1,1},{0,-1,0,0,1,0}},signed_mode);
        if (!signed_pair.rectified() || signed_pair.positive_margin()) return 1;
        signed_pair.add(Vec{0,3},scores);
        if (scores!=Vec{1,7,9}) return 1;
        signed_pair.add(Vec{4,2},scores);
        if (scores!=Vec{1,7,11}) return 1;
        auto negative=signed_pair.contributions(Vec{0,3},0);
        close(negative.at(0),0);
        close(negative.at(1),-3);
        close(signed_pair.contributions(Vec{4,2},2).at(0),2);
        rejects([&]{signed_pair.contributions(Vec{1,1},3);});
        rejects([&]{signed_pair.contributions(Vec{1},0);});
        LoRA linear(2,2,2,3,LoRA::Factors{{1,2,-1,1},{2,-1,1,3}});
        auto terms=linear.contributions(Vec{2,3},0);
        close(terms.at(0),24);
        close(terms.at(1),-1.5);
        auto gate=[&](uint32_t id,float minimum) {
            return LoRA(2,3,2,2,signed_pair.weights(),signed_mode,LoRA::Gate{id,minimum});
        };
        auto gated=gate(2,2);
        if (gated.gated_component()!=0 || signed_pair.gated_component()!=2) return 1;
        for (float input:{-1.f,0.f,1.f,1.999f,2.f,2.001f,4.f}) {
            Vec y(3);
            const auto raw=gated.raw_projection(Vec{input,0});
            const auto active=gated.project(Vec{input,0});
            close(raw.at(0),input);
            close(raw.at(1),-input);
            close(active.at(0),input>=2 ? input : 0);
            close(active.at(1),std::max(0.f,-input));
            gated.add(Vec{input,0},y);
            close(y[0],std::min(0.f,input));
            close(y[2],input>=2 ? input : 0);
            close(gated.contributions(Vec{input,0},2).at(0),y[2]);
        }
        for (auto id:{0u,1u,3u}) rejects([&]{gate(id,1);});
        for (float t:{0.f,-1.f,std::numeric_limits<float>::quiet_NaN(),std::numeric_limits<float>::infinity()})
            rejects([&]{gate(2,t);});
        rejects([&]{LoRA bad(2,3,2,2,pair.weights(),mode,LoRA::Gate{2,1});});
        rejects([&]{LoRA bad(2,2,2,3,linear.weights(),LoRA::Mode::Linear,LoRA::Gate{0,1});});
        auto sg=signed_pair.zero_grad();
        rejects([&]{signed_pair.backward(Vec{1,1},scores,sg);});
        rejects([&]{signed_pair.updated(sg,1,1);});
        for (Vec b:{Vec{1,0,0,1,0,0},Vec{-1,0,0,-1,0,0},Vec{-1,1,0,0,0,0},Vec{-.5,0,0,1,0,0}})
            rejects([&]{LoRA bad(2,3,2,2,LoRA::Factors{{1,1,1,1},b},signed_mode);});
        auto grad=head.zero_grad();
        rejects([&]{head.backward(Vec{1,1},scores,grad);});
        rejects([&]{head.updated(grad,1,1);});
        for (Vec b:{Vec{0,0,0},Vec{1,1,0},Vec{0,1,-1},Vec{0,0.5,0}})
            rejects([&]{LoRA bad(2,3,1,1,LoRA::Factors{{1,1},b},mode);});
        rejects([&]{LoRA bad(2,3,1,2,LoRA::Factors{{1,1},{1,0,0}},mode);});
    }
    FeatureConstraint space(3);
    space.protect(Vec{1,1,0});
    space.protect(Vec{-2,-2,0});
    space.protect(Vec{0,0,0});
    space.protect(Vec{1,1,1e-6f});
    if (space.rank()!=2) return 1;
    Vec projected{1,3,5, 4,0,1};
    space.project(projected);
    for (int i=0;i<2;++i) {
        close(projected[3*i],i==0 ? -1 : 2,1e-6);
        close(projected[3*i+1],-projected[3*i],1e-6);
        close(projected[3*i+2],0,1e-6);
    }
    auto again=projected;
    space.project(again);
    for (size_t i=0;i<again.size();++i) close(again[i],projected[i],1e-6);
    rejects([&]{space.protect(Vec{1,-1,0});});
    rejects([&]{space.protect(Vec{1,0});});
    rejects([&]{space.protect(Vec{1,0,std::numeric_limits<float>::infinity()});});
    rejects([&]{space.project(std::span(again).first(4));});
    Vec input{0.5f,-1.f,0.75f}, frozen{0.125f,-0.25f};
    LoRA::Factors weights{{1,2,3,-1,1,0},{0.25f,0.5f,-0.5f,1}};
    LoRA layer(3,2,2,3,weights);
    auto forward=[&](const LoRA& model,const Vec& x,Vec* grad=nullptr) {
        auto logits=frozen;
        model.add(x,logits);
        return cross_entropy(logits,1,grad ? std::span(*grad) : std::span<float>()).nll;
    };
    Vec dx(3),dy(2),y=frozen;
    layer.add(input,y);
    close(y[0],0.125 + 1.5*(0.25*0.75 - 0.5*1.5));
    close(y[1],-0.25 + 1.5*(-0.5*0.75 - 1.5));
    forward(layer,input,&dy);
    auto grad=layer.zero_grad();
    layer.backward(input,dy,grad,dx);
    auto differences=[&](Vec& values,const Vec& analytic) {
        for (size_t i=0;i<values.size();++i) {
            constexpr float h=1.f/1024;
            float v=values[i];
            values[i]=v+h;
            auto plus=forward(LoRA(3,2,2,3,weights),input);
            values[i]=v-h;
            auto minus=forward(LoRA(3,2,2,3,weights),input);
            values[i]=v;
            close((plus-minus)/(2*h),analytic[i]);
        }
    };
    differences(weights.a,grad.a);
    differences(weights.b,grad.b);
    differences(input,dx);
    auto doubled=grad;
    layer.backward(input,dy,doubled);
    for (size_t i=0;i<grad.a.size();++i) close(2*grad.a[i],doubled.a[i]);
    for (size_t i=0;i<grad.b.size();++i) close(2*grad.b[i],doubled.b[i]);
    auto clipped=layer.updated(grad,0.25,0.1);
    double squared=0;
    for (size_t i=0;i<grad.a.size();++i) squared+=std::pow(clipped.weights().a[i]-weights.a[i],2);
    for (size_t i=0;i<grad.b.size();++i) squared+=std::pow(clipped.weights().b[i]-weights.b[i],2);
    close(std::sqrt(squared),0.025);
    auto original=LoRA(3,2,2,3,42);
    auto current=original;
    auto start=forward(current,input);
    close(start,cross_entropy(frozen,1).nll);
    for (int i=0;i<20;++i) {
        forward(current,input,&dy);
        auto g=current.zero_grad();
        current.backward(input,dy,g);
        current=current.updated(g,0.2,1);
    }
    auto final=forward(current,input);
    if (!(final<start/10)) return 1;
    close(forward(original,input),start);
    rejects([]{LoRA invalid(2,3,4,1,42);});
    rejects([&]{layer.updated(grad,-1,1);});
    rejects([&]{layer.add(Vec{1},y);});
    rejects([&]{layer.backward(input,dy,grad,y);});
    grad.b.back()=std::numeric_limits<float>::quiet_NaN();
    rejects([&]{layer.updated(grad,1,1);});
    if (layer.weights().a!=weights.a || layer.weights().b!=weights.b) return 1;
    std::cout<<"Synthetic training NLL "<<start<<" to "<<final
             <<". Factor and input gradients verified.\n";
}
