#include "slie/loss.hpp"
#include <cmath>
#include <limits>
#include <stdexcept>

using namespace slie;
using Vec=std::vector<float>;
static void near(double a,double b,double tol) {
    if (!(std::abs(a-b)<tol)) throw std::runtime_error("incorrect cross entropy or gradient");
}
static void rejects(auto f) {
    try { f(); } catch (const std::logic_error&) {return;}
    throw std::runtime_error("invalid input accepted");
}
int main() {
    near(target_margin(Vec{5,2,4},0),1,1e-12);
    near(target_margin(Vec{5,2,4},1),-3,1e-12);
    near(target_margin(Vec{5,5},1),0,1e-12);
    near(target_margin(Vec{-8,-5,-2},2),3,1e-12);
    rejects([]{target_margin(Vec{1},0);});
    rejects([]{target_margin(Vec{1,2},2);});
    rejects([]{target_margin(Vec{1,NAN},0);});
    near(cross_entropy(Vec{1e30f,1e30f},1).nll,std::log(2.),1e-12);
    near(cross_entropy(Vec{-10000,10000},0).nll,20000,1e-12);
    near(cross_entropy(Vec{-10000,10000},1).nll,0,1e-12);
    Vec logits{-2.5f,1.f,0.25f,4.f}, grad(logits.size());
    for (uint32_t target=0;target<logits.size();++target) {
        auto x=cross_entropy(logits,target,grad);
        if (x.predicted!=3 || x.target!=target) return 1;
        double total=0;
        for (size_t i=0;i<logits.size();++i) {
            Vec hi=logits,lo=logits;
            hi[i]+=1.f/1024; lo[i]-=1.f/1024;
            double estimate=(cross_entropy(hi,target).nll-cross_entropy(lo,target).nll)*512;
            near(grad[i],estimate,1e-6);
            total+=grad[i];
        }
        near(total,0,1e-6);
    }
    Vec teacher{3,0,-2,1};
    near(distillation_kl(teacher,teacher),0,1e-12);
    near(distillation_kl(teacher,Vec{103,100,98,101}),0,1e-12);
    near(distillation_kl(Vec{1e30f,1e30f},Vec{0,0}),0,1e-12);
    near(distillation_kl(Vec{10000,-10000},Vec{-10000,10000}),20000,1e-12);
    near(distillation_kl(Vec{0,0},Vec{0,float(std::log(3.))}),.5*std::log(4./3.),1e-7);
    distillation_kl(teacher,logits,grad);
    double sum=0;
    for (size_t i=0;i<logits.size();++i) {
        Vec hi=logits,lo=logits;
        hi[i]+=1.f/1024; lo[i]-=1.f/1024;
        near(grad[i],(distillation_kl(teacher,hi)-distillation_kl(teacher,lo))*512,1e-6);
        sum+=grad[i];
    }
    near(sum,0,1e-6);
    rejects([]{distillation_kl({},{});});
    rejects([&]{distillation_kl(teacher,Vec{1});});
    rejects([&]{distillation_kl(teacher,logits,std::span(grad).first(1));});
    rejects([]{distillation_kl(Vec{0},Vec{std::numeric_limits<float>::infinity()});});
    rejects([]{distillation_kl(Vec{std::numeric_limits<float>::quiet_NaN()},Vec{0});});
    rejects([]{cross_entropy({},0);});
    rejects([&]{cross_entropy(logits,4);});
    rejects([&]{cross_entropy(logits,0,std::span(grad).first(1));});
    rejects([]{cross_entropy(Vec{0,std::numeric_limits<float>::quiet_NaN()},0);});
}
