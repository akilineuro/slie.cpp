#include "../src/projection_input.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    slie::MappedModel model(argv[1]);
    std::mt19937 rng(42);
    for (auto& t:model.model().tensors) {
        auto width=t.shape[0], rows=t.shape[1];
        if (t.kind<12) {
            // Compare a single token with the two-token path for short
            // worker ranges, odd and even block counts, and partial rows.
            std::vector<float> pair(width*2), bias(rows);
            std::uniform_real_distribution<float> draw(-2.f,2.f);
            for (auto& v:pair) v=draw(rng);
            for (auto& v:bias) v=draw(rng);
            for (bool biased:{false,true}) {
                slie::cpu::Values offsets=biased ? slie::cpu::Values(bias) : slie::cpu::Values{};
                auto both=slie::cpu::q8_matmul(model,t.name,pair,offsets);
                for (unsigned j=0;j<2;++j) {
                    auto row=std::span(pair).subspan(j*width,width);
                    auto one=slie::cpu::q8_matmul(model,t.name,row,offsets);
                    if (!std::equal(one.begin(),one.end(),both.data()+j*rows))
                        throw std::runtime_error("single-token row mismatch: "+t.name);
                }
            }
            if (width==32*128) continue;
        }
        if (t.kind==6 && width>32*7) {
            // Force shortened row chunks, exact capacity and direct fallback.
            // Eight inputs at a time always use the original packed weights.
            std::vector<float> x(width*33), bias(rows);
            std::uniform_real_distribution<float> draw(-2.f,2.f);
            for (auto& value:x) value=draw(rng);
            for (auto& value:bias) value=draw(rng);
            for (std::size_t n:{15u,16u,17u,31u,32u,33u}) {
                auto input=std::span(x).first(width*n);
                auto all=slie::cpu::q8_matmul(model,t.name,input,bias);
                for (std::size_t j=0;j<n;j+=8) {
                    auto part=input.subspan(j*width,std::min<std::size_t>(8,n-j)*width);
                    auto direct=slie::cpu::q8_matmul(model,t.name,part,bias);
                    if (!std::equal(direct.begin(),direct.end(),all.data()+j*rows)) {
                        std::cerr<<t.name<<" direct read mismatch at batch "<<n<<'\n';
                        return 1;
                    }
                }
            }
            continue;
        }
        std::vector<float> weights(t.elements), x(width*64), bias(rows);
        model.decode(t.name,0,weights);
        if (width==256 && (t.kind==12 || t.kind==14)) {
            // The first synthetic row uses extreme codes and factors.
            const float weight=t.kind==12 ? .25f*63*(15-1) : .25f*(-128)*(-32);
            for (float amplitude : {-127.f,127.f}) {
                for (unsigned count : {1u,5u,9u,17u}) {
                    std::vector<float> full(count*width,amplitude);
                    auto result=slie::cpu::q8_matmul(model,t.name,full);
                    for (unsigned j=0;j<count;++j)
                        if (result[j*rows]!=256.f*amplitude*weight) return 1;
                }
            }
        }
        // Force unit activation scales in every 32- and 256-element block.
        for (std::size_t i=0;i<x.size();++i)
            x[i]=i%32 ? 0.5f*float(int(rng()%509)-254) : (i%64 ? 127.f : -127.f);
        for (std::size_t i=0;i<rows;++i) bias[i]=float(i)-3;
        std::vector<float> expected(64*rows);
        for (std::size_t j=0;j<64;++j) for (std::size_t i=0;i<rows;++i) {
            // Round at each GGUF block boundary, as in the FP32 kernel.
            // A full-row double sum can retain fractions below one FP32 ulp.
            const std::size_t block=t.kind<12 ? 32 : 256;
            float sum=0;
            for (std::size_t start=0;start<width;start+=block) {
                double dot=0;
                for (auto k=start;k<start+block;++k) dot+=double(weights[i*width+k])*std::nearbyint(x[j*width+k]);
                sum+=float(dot);
            }
            expected[j*rows+i]=sum+bias[i];
        }
        for (unsigned n:{1u,2u,3u,4u,5u,6u,7u,8u,13u,31u,32u,48u,62u,63u,64u}) {
            auto values=slie::cpu::q8_matmul(model,t.name,std::span(x).first(width*n),bias);
            if (values.size()!=n*rows) return 1;
            auto input=std::span(x).first(width*n);
            slie::cpu::ProjectionInput group(model,input,width,true);
            if (group.apply(t.name,bias)!=values) return 1;
            if (t.kind==6 || t.kind==8) {
                auto other=t.name;
                other[1]=t.kind==6 ? '8' : '6';
                if (group.apply(other)!=slie::cpu::q8_matmul(model,other,input)) return 1;
                if (group.apply(t.name,bias)!=values) return 1;
            }
            for (std::size_t i=0;i<values.size();++i) {
                auto ref=expected[i];
                if (values[i]!=ref) {
                    std::cerr<<std::setprecision(12)<<t.name<<" batch "<<n<<" index "<<i<<" expected "<<ref<<" got "<<values[i]<<'\n';
                    return 1;
                }
            }
        }
        // A different width may also divide the flattened input exactly.
        // Never reinterpret the original batch or reuse a malformed bias.
        {
            slie::cpu::ProjectionInput group(model,x,width,true);
            auto saved=group.apply(t.name,bias);
            try { group.apply(width==32 ? "w8_1" : t.name, std::span(bias).first(rows-1)); return 1; }
            catch (const std::invalid_argument&) {}
            try { group.apply(width==32 ? "w12_1" : "w6_1"); return 1; }
            catch (const std::invalid_argument&) {}
            if (group.apply(t.name,bias)!=saved) return 1;
            slie::cpu::ProjectionInput plain(model,x,width,false);
            if (plain.apply(t.name,bias)!=slie::cpu::matmul(model,t.name,x,bias)) return 1;
        }
        // Exercise a full tile plus one tail vector at FP16 rounding ties.
        x.assign(9*width,0.f);
        if (t.kind<12) {
            constexpr float scales[]={0x1p-24f,0x1.8p-24f,1.f+0x1p-11f,1.f+3*0x1p-11f};
            constexpr float rounded[]={0x1p-24f,0x1p-23f,1.f,1.f+0x1p-9f};
            for (unsigned j=0;j<9;++j) x[j*width]=127.f*scales[j%4];
            auto values=slie::cpu::q8_matmul(model,t.name,x);
            for (unsigned j=0;j<9;++j) for (std::size_t i=0;i<rows;++i)
                if (values[j*rows+i]!=weights[i*width]*127.f*rounded[j%4]) return 1;
            x[0]=65520.f*127.f;
            try { slie::cpu::q8_matmul(model,t.name,x); return 1; }
            catch (const std::overflow_error&) {}
        }
        x[0]=std::numeric_limits<float>::min();
        try { slie::cpu::q8_matmul(model,t.name,x); return 1; }
        catch (const std::underflow_error&) {}
        x[0]=std::numeric_limits<float>::quiet_NaN();
        try { slie::cpu::q8_matmul(model,t.name,x); return 1; }
        catch (const std::domain_error&) {}
        x[0]=0;
        x.back()=std::numeric_limits<float>::infinity();
        try { slie::cpu::q8_matmul(model,t.name,x); return 1; }
        catch (const std::domain_error&) {}
        try { slie::cpu::q8_matmul(model,t.name,std::span(x).first(width-1)); return 1; }
        catch (const std::invalid_argument&) {}
    }
    return model.model().tensors.size()==26 ? 0 : 1;
}
