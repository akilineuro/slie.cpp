#include "../src/projection_input.hpp"
#include "forced.hpp"
#include "slie/sequence.hpp"
#include "slie/metal.hpp"
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <stdexcept>

using Clock = std::chrono::steady_clock;
int main(int argc, char** argv) try {
    if (argc<5 || argc>7) throw std::invalid_argument("usage: slie-bench FILE PROMPT_TOKENS DECODE_TOKENS RUNS [--q8|--metal] [fp32|bf16|int8|int4|fp8_e4m3fn]");
    const std::string_view backend=argc>=6 ? argv[5] : "";
    if (backend=="--q8" && std::getenv("SLIE_CPU_I8MM")) {
        if (!slie::cpu::i8mm_enabled()) throw std::runtime_error("CPU I8MM unavailable");
        std::cerr<<"SLIE CPU I8MM enabled\n";
    }
    auto format=argc==7 ? slie::kv_format(argv[6]) : slie::KVFormat::FP32;
    const auto p = std::stoi(argv[2]), n = std::stoi(argv[3]), repeats = std::stoi(argv[4]);
    slie::Qwen2 model(argv[1]);
    if (p<=0 || n<0 || repeats<=0 || int64_t(p)+n>model.config().context)
        throw std::invalid_argument("positive prompt and runs, nonnegative decode within context required");
    const auto context=bench::context(p+n,p+n,model.config().context);
    auto run_benchmark=[&](auto& seq){
        std::vector<uint32_t> ids;
        for (int i=0; i<p; ++i) ids.push_back(static_cast<uint32_t>(i+42)%model.config().vocab);
        std::cout << "run,prompt_tokens,decode_tokens,prompt_ms,decode_ms,prompt_tps,decode_tps\n";
        for (int run=0; run<=repeats; ++run) {
            seq.reset();
            auto start = Clock::now();
            auto logits=seq.prefill(std::span(ids).first(!run && !n ? std::min(p,256) : p));
            auto split = Clock::now();
            std::vector<float> last;
            for (int i=0; i<n; ++i) last=seq.step(static_cast<uint32_t>(i+100)%model.config().vocab);
            auto end = Clock::now();
            if (run==repeats) {
                bench::capture("SLIE_BENCH_LOGITS",logits);
                if (n) bench::capture("SLIE_BENCH_DECODE_LOGITS",last);
            }
            double prefill = std::chrono::duration<double>(split-start).count();
            double decode = std::chrono::duration<double>(end-split).count();
            if (run) std::cout << run << ',' << p << ',' << n << ',' << 1000*prefill << ','
                               << (n ? 1000*decode : 0.) << ',' << p/prefill << ',' << (n ? n/decode : 0.) << std::endl;
        }
    };
#ifdef SLIE_METAL
    if (backend=="--metal") {
        slie::MetalModel gpu(model);
        slie::MetalSequence seq(gpu,context,format);
        run_benchmark(seq);
        return 0;
    }
#endif
    if (!backend.empty() && backend!="--q8") throw std::invalid_argument("unsupported backend");
    auto mode=backend=="--q8" ? slie::Precision::Q8 : slie::Precision::Float;
    slie::KVPool pool(model,uint64_t(context)+slie::KVPool::page_tokens-1,mode,UINT64_MAX,format);
    slie::Sequence seq(pool);
    run_benchmark(seq);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
