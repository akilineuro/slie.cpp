// Compare both individual and batched products with the pinned GGML CPU kernels.
#include "../src/projection_input.hpp"
#include <ggml-cpu.h>
#include <algorithm>
#include <set>
#include <cmath>
#include <iostream>
#include <random>
#include <limits>
#include <stdexcept>

int main(int argc,char** argv) {
    if (argc==3 && std::string_view(argv[2])=="--require-i8mm") {
        if (!slie::cpu::i8mm_enabled()) {
            std::cerr<<"Apple Arm I8MM unavailable or disabled\n";
            return 77;
        }
    } else if (argc!=2) return 2;
    slie::MappedModel file(argv[1]);
    ggml_cpu_init();
    const std::map<std::string,ggml_type> types{
        {"Q5_0",GGML_TYPE_Q5_0},{"Q8_0",GGML_TYPE_Q8_0},
        {"Q4_K",GGML_TYPE_Q4_K},{"Q6_K",GGML_TYPE_Q6_K}};
    std::mt19937 random(15);
    std::normal_distribution<float> draw;
    std::size_t matrices=0,checked=0;
    constexpr std::size_t batch=19;
    std::set<std::string> covered;
    double max_abs=0;
    for (const auto& t : file.model().tensors) {
        if (t.shape.size()!=2) continue;
        const auto* kernel=ggml_get_type_traits_cpu(types.at(t.type));
        auto quant=ggml_get_type_traits_cpu(kernel->vec_dot_type)->from_float;
        const std::size_t width=t.shape[0], rows=t.shape[1], stride=t.bytes/rows;
        std::vector<float> x(batch*width), bias(rows);
        for (std::size_t i=0; i<width; ++i) {
            x[i]=draw(random);
            x[width+i]=(i%2 ? 1.f : -1.f)*float(i%127)/64;
        }
        // Leave input 2 zero. Exercise two eight-row tiles plus three trailing rows.
        for (std::size_t i=3*width;i<x.size();++i) x[i]=draw(random);
        if (t.name.starts_with("blk.") && covered.insert(t.type).second) {
            // Force parallel packing with five complete eight-vector
            // tiles and a tail. Exercise worker failure in both layouts.
            std::vector<float> wide(41*width);
            for (auto& value : wide) value=draw(random);
            for (std::size_t token : {39u,40u}) {
                auto& last=wide[(token+1)*width-1];
                float saved=last;
                last=std::numeric_limits<float>::infinity();
                try { slie::cpu::q8_matmul(file,t.name,wide); return 1; }
                catch (const std::domain_error&) {}
                {
                    // A failed parallel pack must never be marked ready.
                    slie::cpu::ProjectionInput bad(file,wide,width,true);
                    for (int attempt=0;attempt<2;++attempt) {
                        try { bad.apply(t.name); return 1; }
                        catch (const std::domain_error&) {}
                    }
                }
                last=saved;
            }
            auto together=slie::cpu::q8_matmul(file,t.name,wide);
            for (std::size_t j=0;j<41;++j) {
                auto one=slie::cpu::q8_matmul(file,t.name,std::span(wide).subspan(j*width,width));
                if (together.size()!=41*rows || !std::equal(one.begin(),one.end(),together.data()+j*rows)) {
                    std::cerr<<t.name<<" inconsistent wide input "<<j<<'\n';
                    return 1;
                }
            }
            auto full=slie::cpu::q8_matmul(file,t.name,x);
            for (std::size_t n=1;n<batch;++n) {
                auto prefix=slie::cpu::q8_matmul(file,t.name,std::span(x).first(n*width));
                if (prefix.size()!=n*rows || !std::equal(prefix.begin(),prefix.end(),full.begin())) {
                    std::cerr<<t.name<<" inconsistent batch of "<<n<<'\n';
                    return 1;
                }
            }
        }
        for (auto& b : bias) b=draw(random);
        auto actual=slie::cpu::q8_matmul(file,t.name,x,bias);
        if (t.name.starts_with("blk.") && (t.type=="Q5_0" || t.type=="Q8_0")) {
            slie::cpu::ProjectionInput group(file,x,width,true);
            // Prime the shared input with a different matrix and no bias.
            const auto& key=file.tensor("blk.0.attn_k.weight");
            if (key.shape[0]==width) group.apply(key.name);
            if (group.apply(t.name,bias)!=actual) {
                std::cerr<<t.name<<" grouped projection mismatch\n";
                return 1;
            }
        }
        auto data=file.raw(t.name);
        std::vector<std::uint32_t> scratch(width);
        for (std::size_t j=0; j<batch; ++j) {
            auto row=std::span(x).subspan(j*width,width);
            auto single=slie::cpu::q8_matmul(file,t.name,row,bias);
            quant(row.data(),scratch.data(),width);
            for (std::size_t i=0; i<rows; ++i) {
                float ref;
                kernel->vec_dot(int(width),&ref,0,data.data()+i*stride,0,scratch.data(),0,1);
                ref+=bias[i];
                auto value=actual[j*rows+i];
                double error=std::abs(double(value)-ref);
                if (value!=single[i] || !(error<=2e-5+1e-5*std::abs(ref))) {
                    std::cerr<<t.name<<" input "<<j<<" row "<<i<<" got "<<value<<" expected "<<ref<<'\n';
                    return 1;
                }
                max_abs=std::max(error,max_abs);
                ++checked;
            }
        }
        ++matrices;
    }
    std::cout<<"Q8 matrices "<<matrices<<", checked "<<checked<<", max absolute error "<<max_abs<<'\n';
    return matrices==170 && covered.size()==types.size() ? 0 : 1;
}
