#include "forced.hpp"
// Local CPU and Metal comparison. Same forced tokens as slie-bench, native prompt batching.
#include <llama.h>
#include <algorithm>
#include <chrono>
#include <iostream>
#include <stdexcept>
#include <string>

using Clock = std::chrono::steady_clock;
int main(int argc, char** argv) try {
    bool bf16=argc==7 && std::string_view(argv[6])=="--metal-flash-bf16";
    bool flash=bf16 || (argc==7 && std::string_view(argv[6])=="--metal-flash");
    bool metal=flash || (argc==7 && std::string_view(argv[6])=="--metal");
    if (argc != 6 && !metal) throw std::invalid_argument("usage: llama-baseline FILE PROMPT DECODE RUNS THREADS [--metal|--metal-flash|--metal-flash-bf16]");
    int p=std::stoi(argv[2]), n=std::stoi(argv[3]), runs=std::stoi(argv[4]), threads=std::stoi(argv[5]);
    if (p<1 || n<0 || int64_t(p)+n>32768 || threads<1 || runs<1) return 2;
    llama_log_set([](ggml_log_level level,const char* text,void*) {
        if (level == GGML_LOG_LEVEL_ERROR || std::string_view(text).find("KV buffer")!=std::string_view::npos || std::string_view(text).find("K (")!=std::string_view::npos || std::string_view(text).find("flash_attn")!=std::string_view::npos || std::string_view(text).find("offloaded")!=std::string_view::npos) std::cerr << text;
    },nullptr);
    llama_backend_init();
    auto settings = llama_model_default_params();
    settings.n_gpu_layers = metal ? 999 : 0;
    auto model = llama_model_load_from_file(argv[1],settings);
    if (!model) return 2;
    auto params=llama_context_default_params();
    params.n_ctx = bench::context(p+n,32768,32768);
    const auto vocab=llama_vocab_n_tokens(llama_model_get_vocab(model));
    params.n_batch = std::max(p,512);
    params.n_threads = params.n_threads_batch = threads;
    params.type_k = params.type_v = bf16 ? GGML_TYPE_BF16 : GGML_TYPE_F32;
    params.op_offload = metal;
    params.flash_attn_type = flash ? LLAMA_FLASH_ATTN_TYPE_ENABLED : LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto ctx=llama_init_from_model(model,params);
    if (!ctx) return 2;
    if (std::getenv("SLIE_BENCH_CONTEXT") && llama_n_ctx(ctx)!=params.n_ctx)
        throw std::runtime_error("reference context rounded, choose an aligned capacity");
    auto batch=llama_batch_ext_init(ctx);
    auto process=[&](int first,int position,int count) {
        llama_batch_ext_clear(batch);
        for (int i=0; i<count; ++i) {
            llama_pos pos=position+i;
            auto index=llama_batch_ext_add_token(batch,0,(first+i)%vocab);
            if (index<0 || !llama_batch_ext_set_pos(batch,index,&pos) ||
                !llama_batch_ext_set_output_logits(batch,index,i==count-1))
                throw std::runtime_error("invalid batch");
        }
        if (llama_process(ctx,LLAMA_PROCESS_TYPE_DECODE,batch) || !llama_get_logits(ctx))
            throw std::runtime_error("inference failed");
        llama_synchronize(ctx);
    };
    std::cout << "run,prompt_tokens,decode_tokens,prompt_ms,decode_ms,prompt_tps,decode_tps\n";
    for (int run=0; run<=runs; ++run) {
        llama_memory_clear(llama_get_memory(ctx),false);
        auto start=Clock::now();
        process(42,0,!run && !n ? std::min(p,256) : p);
        // Decode overwrites the reference logit buffer. Capture the untimed full warmup prompt.
        if (!run && n) bench::capture("SLIE_BENCH_LOGITS",{llama_get_logits(ctx),size_t(vocab)});
        auto split=Clock::now();
        for (int i=0; i<n; ++i) process(100+i,p+i,1);
        auto end=Clock::now();
        if (run==runs) bench::capture(n ? "SLIE_BENCH_DECODE_LOGITS" : "SLIE_BENCH_LOGITS",
                                     {llama_get_logits(ctx),size_t(vocab)});
        double a=std::chrono::duration<double>(split-start).count();
        double b=std::chrono::duration<double>(end-split).count();
        if (run) std::cout << run << ',' << p << ',' << n << ',' << a*1000 << ','
                           << (n ? b*1000 : 0.) << ',' << p/a << ',' << (n ? n/b : 0.) << std::endl;
    }
    llama_batch_ext_free(batch);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
