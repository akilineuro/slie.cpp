// Compare two builds by running this probe separately and comparing stdout.
#include "slie/metal.hpp"
#include <cmath>
#include <iostream>
#include <stdexcept>
using namespace slie;

int main(int argc,char** argv) try {
    if (argc!=2) return 2;
    if (!MetalModel::available()) return 77;
    Qwen2 model(argv[1]);
    MetalModel gpu(model);
    std::vector<uint32_t> ids(513);
    for (size_t i=0;i<ids.size();++i) ids[i]=(i*11939+17)%model.config().vocab;
    auto write=[&](const std::vector<float>& scores) {
        if (scores.size()!=model.config().vocab) throw std::runtime_error("wrong logit count");
        for (auto value:scores) if (!std::isfinite(value)) throw std::runtime_error("non-finite logit");
        std::cout.write(reinterpret_cast<const char*>(scores.data()),scores.size()*sizeof(float));
        if (!std::cout) throw std::runtime_error("write failure");
    };
    for (auto f:{KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4,KVFormat::FP8E4M3FN}) {
        MetalSequence seq(gpu,514,f);
        for (size_t n:{63,64,65,128,192,256,513}) {
            seq.reset();
            write(seq.prefill(std::span(ids).first(n)));
            write(seq.step(11));
        }
        MetalKVPool pool(gpu,512,UINT64_MAX,{},f);
        MetalSequence a(pool,192),b(pool,192);
        auto prompts=std::span<const uint32_t>(ids);
        std::vector<MetalPrompt> batch{{a,prompts.first(128)},{b,prompts.subspan(128,128)}};
        MetalSequence::prefill_batch(batch,false);
        write(a.step(11));
        write(b.step(12));
    }
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
