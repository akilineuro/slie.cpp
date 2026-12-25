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
    const auto& cfg=model.config();
    for (auto format:{KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4}) {
        MetalKVPool pool(gpu,256,1ULL<<30,{},format);
        MetalSequence traced(pool,66),plain(pool,66);
        std::vector<uint32_t> prompt(64,42);
        traced.prefill(prompt,false);
        plain.prefill(prompt,false);
        try { traced.trace_choices(0,42,42); return 1; } catch (const std::invalid_argument&) {}
        try { traced.trace_choices(0,42,cfg.vocab); return 1; } catch (const std::invalid_argument&) {}
        try { traced.trace_choices(cfg.vocab,0,1); return 1; } catch (const std::out_of_range&) {}
        if (traced.size()!=64) return 1;
        auto trace=traced.trace_choices(11,15,29303);
        auto ref=plain.step(11);
        if (trace.size()!=2+2*cfg.layers || traced.size()!=65) return 1;
        for (auto row:trace) if (!std::isfinite(row.left) || !std::isfinite(row.right)) return 1;
        for (auto i:{trace.size()-2,trace.size()-1})
            if (trace[i].left!=ref[15] || trace[i].right!=ref[29303]) return 1;
        if (traced.step(43)!=plain.step(43)) throw std::runtime_error("changed following logits");
        try { traced.trace_choices(0,42,43); return 1; } catch (const std::length_error&) {}
        if (traced.size()!=66) return 1;
    }
    std::cout<<"Metal choice traces matched plain decode and following logits for four cache formats\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
