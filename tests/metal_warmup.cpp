#include "slie/metal.hpp"
#include <chrono>
#include <iostream>
#include <stdexcept>

using namespace slie;
using IDs=std::vector<uint32_t>;
using Clock=std::chrono::steady_clock;

int main(int argc,char** argv) try {
    if (argc<2 || argc>3 || (argc==3 && std::string_view(argv[2])!="--bench")) return 2;
    const bool bench=argc==3 && std::string_view(argv[2])=="--bench";
    if (!MetalModel::available()) return 77;
    Qwen2 model(argv[1]);
    MetalModel gpu(model);
    for (unsigned n:{0,1,63,65,1088}) {
        try {
            MetalKVPool invalid(gpu,128,UINT64_MAX,{},KVFormat::FP32,n);
            throw std::runtime_error("invalid warmup accepted");
        } catch (const std::invalid_argument&) {}
    }
    const unsigned length=bench ? 4096 : 1600;
    IDs prefix;
    for (unsigned i=0;i<length;++i) prefix.push_back((i*137+41)%model.config().vocab);
    auto prompt=prefix;
    prompt.insert(prompt.end(),17,39);
    for (auto format:{KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4}) {
        if (bench && format!=KVFormat::FP32) continue;
        std::vector<float> expected,decoded;
        const std::vector<unsigned> sizes=bench ?
            std::vector<unsigned>{64,128,256,512,1024,1024,512,256,128,64} :
            std::vector<unsigned>{64,128,192,256,512,1024};
        for (unsigned rows:sizes) {
            auto start=Clock::now();
            MetalKVPool pool(gpu,length+64,UINT64_MAX,prefix,format,rows);
            double elapsed=std::chrono::duration<double>(Clock::now()-start).count();
            {
                MetalSequence session(pool,length+64);
                auto out=session.prefill(prompt);
                auto next=session.step(17);
                if (expected.empty()) {
                    expected=out;
                    decoded=next;
                }
                if (out!=expected || next!=decoded) throw std::runtime_error("changed logits");
                if (pool.stats().used_tokens!=length+64 || pool.stats().hits!=length)
                    throw std::runtime_error("incorrect page assignment");
            }
            if (pool.stats().used_tokens!=length) throw std::runtime_error("leaked private page");
            std::cout<<"KV "<<int(format)<<" rows "<<rows<<" seconds "<<elapsed<<std::endl;
        }
    }
} catch(const std::exception& ex) {
    std::cerr<<ex.what()<<std::endl;
    return 1;
}
