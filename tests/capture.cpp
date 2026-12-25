#include "../src/training_capture.hpp"
#include <chrono>
#include <cmath>
#include <iostream>

using namespace slie;
using namespace slie::training;

static void require(bool ok) {
    if (!ok) throw std::runtime_error("invalid replay capture");
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    Qwen2 model(argv[1]);
    Data data{};
    auto add=[&](uint32_t first,uint32_t extra=1) {
        Example ex{first,{}};
        for (uint32_t j=0;j<first+extra;++j) ex.ids.push_back(15+j%10);
        data.examples.push_back(std::move(ex));
    };
    // Repair split, nested replay with an empty intermediate batch,
    // a divergent prefix, a multi-position replay and another nested pair.
    add(2);
    add(3); add(4); add(65); add(195);
    add(196);
    data.examples.back().ids[3]=58;
    add(66,2);
    add(67); add(76);
    for (auto precision:{Precision::Q8,Precision::Float}) {
        CaptureStats before,after;
        auto start=std::chrono::steady_clock::now();
        auto plain=capture(model,data,precision,0,true,0,before);
        auto middle=std::chrono::steady_clock::now();
        auto packed=capture(model,data,precision,0,true,data.examples.size()-1,after);
        auto end=std::chrono::steady_clock::now();
        require(plain.size()==10 && packed.size()==plain.size());
        require(after.packed==4 && before.packed==0 && after.positions<before.positions);
        double worst=0;
        for (size_t j=0;j<plain.size();++j) {
            auto& a=plain[j];
            auto& b=packed[j];
            require(a.target==b.target && a.first==b.first && a.batch_size==b.batch_size);
            require(a.projection==&model && b.projection==&model && a.precision==b.precision);
            require(a.feature.size()==model.config().hidden && a.feature.size()==b.feature.size());
            if (j==0 || j==5 || j==6 || j==7) require(a.feature==b.feature);
            double error=0,norm=0;
            for (size_t i=0;i<a.feature.size();++i) {
                double diff=double(a.feature[i])-b.feature[i];
                norm+=double(a.feature[i])*a.feature[i];
                error+=diff*diff;
            }
            require(norm>0 && std::isfinite(error));
            worst=std::max(worst,std::sqrt(error/norm));
        }
        using Seconds=std::chrono::duration<double>;
        std::cout<<(precision==Precision::Q8 ? "q8" : "float")<<" max_relative_l2 "<<worst
                 <<" positions "<<before.positions<<" "<<after.positions
                 <<" seconds "<<Seconds(middle-start).count()<<" "<<Seconds(end-middle).count()<<std::endl;
        require(worst<0.001);
        CaptureStats ordered;
        bool rejected=false;
        try { capture_prefixes(model,data,precision,ordered); }
        catch (const std::invalid_argument&) { rejected=true; }
        require(rejected && ordered.positions==0);
        // A long repair before its guards, an unrelated branch and another
        // repair in the same chain. Preserve the original solver order.
        Data shuffled{};
        std::vector<size_t> indices{4,2,5,0,3,1,8,7};
        for (auto j:indices) shuffled.examples.push_back(data.examples[j]);
        auto restored=capture_prefixes(model,shuffled,precision,ordered);
        require(ordered.packed==6 && ordered.positions==391 && restored.size()==indices.size());
        for (size_t i=0;i<indices.size();++i) {
            auto j=indices[i];
            const auto& a=plain[j>6 ? j+1 : j];
            const auto& b=restored[i];
            require(a.target==b.target && b.first && b.batch_size==1 && b.projection==&model);
            require(a.precision==b.precision && a.feature.size()==b.feature.size());
            double error=0,norm=0;
            for (size_t k=0;k<a.feature.size();++k) {
                double diff=double(a.feature[k])-b.feature[k];
                error+=diff*diff;
                norm+=double(a.feature[k])*a.feature[k];
            }
            require(norm>0 && std::sqrt(error/norm)<0.001);
        }
    }
}
