#include "slie/sequence.hpp"
#include <llama.h>
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) {
    if (argc != 2 && argc != 3) return 2;
    slie::Qwen2 model(argv[1]);
    auto precision=argc==2 ? slie::Precision::Q8 : slie::Precision::Float;
    slie::Sequence sequence(model,3,precision), other(model,1,precision);
    llama_log_set([](ggml_log_level level,const char* text,void*) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << text;
    },nullptr);
    llama_backend_init();
    auto settings = llama_model_default_params();
    settings.n_gpu_layers = 0;
    auto ref = llama_model_load_from_file(argv[argc-1],settings);
    if (!ref) return 2;
    auto params = llama_context_default_params();
    params.n_ctx = 512;
    params.n_threads = 4;
    params.type_k = params.type_v = GGML_TYPE_F32;
    params.op_offload = false;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    auto ctx = llama_init_from_model(ref,params);
    if (!ctx) return 2;
    bool ok = true;
    std::vector<float> first, last;
    for (llama_token id : {9707,11,1879}) {
        auto batch = llama_batch_ext_init(ctx);
        llama_pos pos = static_cast<llama_pos>(sequence.size());
        int index = llama_batch_ext_add_token(batch,0,id);
        if (index < 0 || !llama_batch_ext_set_pos(batch,index,&pos) ||
            !llama_batch_ext_set_output_logits(batch,index,true)) return 2;
        auto status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
        llama_batch_ext_free(batch);
        if (status) return 2;
        auto ref_logits = llama_get_logits_ith(ctx,-1);
        auto actual = sequence.step(id);
        if (sequence.size() == 1) {
            first = actual;
            if (!other.step(42,false).empty()) return 1;
            try { sequence.step(model.config().vocab); return 1; } catch (const std::out_of_range&) {}
            if (sequence.size()!=1) return 1;
        }
        if (actual.size() != size_t(llama_vocab_n_tokens(llama_model_get_vocab(ref)))) return 1;
        double dot=0, aa=0, bb=0, sa=0, sb=0, sq=0;
        for (size_t i=0; i<actual.size(); ++i) {
            double a=actual[i], b=ref_logits[i];
            sa+=a; sb+=b; sq+=(a-b)*(a-b); dot+=a*b; aa+=a*a; bb+=b*b;
        }
        auto cosine = dot/std::sqrt(aa*bb);
        auto top = std::max_element(actual.begin(),actual.end())-actual.begin();
        auto expected = std::max_element(ref_logits,ref_logits+actual.size())-ref_logits;
        std::cout << "prefix " << sequence.size() << " cosine " << cosine
                  << " RMSE " << std::sqrt(sq/actual.size()) << " means " << sa/actual.size() << " " << sb/actual.size() << " top " << top << " reference " << expected << '\n';
        // GGML CPU kernels quantize activations internally. Compare directions and greedy picks.
        ok &= cosine > .99 && top == expected;
        if (argc == 3) ok &= std::sqrt(sq/actual.size()) < 0.001;
        last = std::move(actual);
    }
    llama_free(ctx);
    llama_model_free(ref);
    llama_backend_free();
    try { sequence.step(1); return 1; } catch (const std::length_error&) {}
    if (other.size()!=1 || sequence.size()!=3) return 1;
    other.reset();
    if (other.step(9707)!=first) return 1;
    sequence.reset();
    sequence.step(9707,false);
    sequence.step(11,false);
    return ok && sequence.step(1879)==last ? 0 : 1;
}
