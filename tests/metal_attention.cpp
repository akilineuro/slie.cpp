#include "slie/metal.hpp"
#include <iostream>
#include <stdexcept>

using namespace slie;
using IDs=std::vector<uint32_t>;

int main(int argc,char** argv) try {
    if (argc!=2) return 2;
    if (!MetalModel::available()) return 77;
    Qwen2 model(argv[1]);
    MetalModel standard(model,MetalModel::AttentionMode::SingleHead),fast(model);
    for (auto format:{KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4}) {
        IDs prefix;
        for (unsigned i=0;i<768;++i) prefix.push_back((123*i+7)%model.config().vocab);
        MetalKVPool pool(fast,1024,UINT64_MAX,prefix,format);
        MetalSequence a(pool,896),b(pool,896),c(pool,896),d(pool,896);
        auto first=prefix;
        first.insert(first.end(),61,441);
        IDs second(43,333),third(26,66),fourth(21,17);
        std::vector<MetalPrompt> rows{{a,first},{b,second},{c,third},{d,fourth}};
        auto batch=MetalSequence::prefill_batch(rows);
        std::vector<MetalDecode> next{{a,77},{b,47},{c,33},{d,25}};
        auto decoded=MetalSequence::decode(next);
        MetalSequence reference(standard,896,format);
        for (unsigned i=0;i<rows.size();++i) {
            reference.reset();
            if (batch[i]!=reference.prefill(rows[i].tokens) ||
                decoded[i]!=reference.step(next[i].token))
                throw std::runtime_error("grouping changed logits at row "+std::to_string(i));
        }
        std::cout<<"Exact single-head parity with cache format "<<int(format)<<std::endl;
    }
} catch(const std::exception& error) {
    std::cerr<<error.what()<<std::endl;
    return 1;
}
