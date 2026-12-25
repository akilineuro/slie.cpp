// Optional independent CPU reference for local token-ID graph checks.
#include <llama.h>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>
#include <string_view>

int main(int argc, char** argv) try {
    if (argc < 3) throw std::invalid_argument("model and token IDs required");
    llama_log_set([](ggml_log_level level, const char* message, void*) {
        if (level == GGML_LOG_LEVEL_ERROR) std::cerr << message;
    }, nullptr);
    llama_backend_init();
    auto settings = llama_model_default_params();
    settings.n_gpu_layers = 0;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], settings), llama_model_free);
    if (!model) throw std::runtime_error("reference load failed");
    if (argc==4 && std::string_view(argv[2])=="--tokens") {
        const std::string_view text(argv[3]);
        if (text.empty() || text.size()>65536) throw std::invalid_argument("invalid text size");
        std::vector<llama_token> ids(512);
        auto count=llama_tokenize(llama_model_get_vocab(model.get()),text.data(),
                                  static_cast<int32_t>(text.size()),ids.data(),512,true,false);
        if (count<=0) throw std::runtime_error("tokenization failed");
        for (int i=0;i<count;++i) std::cout<<ids[i]<<' ';
        std::cout<<'\n';
        return 0;
    }
    auto params = llama_context_default_params();
    params.n_ctx = params.n_batch = 512;
    params.n_threads = params.n_threads_batch = 2;
    params.type_k = params.type_v = GGML_TYPE_F32;
    params.op_offload = false;
    params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), params), llama_free);
    if (!ctx) throw std::runtime_error("reference context failed");
    const int vocab = llama_vocab_n_tokens(llama_model_get_vocab(model.get()));
    auto batch = llama_batch_ext_init(ctx.get());
    if (!batch) throw std::runtime_error("reference batch failed");
    for (int i=2; i<argc; ++i) {
        const auto id = std::stoi(argv[i]);
        if (id < 0 || id >= vocab) throw std::invalid_argument("token out of range");
        auto index = llama_batch_ext_add_token(batch,0,id);
        llama_pos pos = i-2;
        if (index<0 || !llama_batch_ext_set_pos(batch,index,&pos) ||
            !llama_batch_ext_set_output_logits(batch,index,i==argc-1))
            throw std::runtime_error("invalid batch");
    }
    if (llama_process(ctx.get(),LLAMA_PROCESS_TYPE_DECODE,batch))
        throw std::runtime_error("reference decode failed");
    auto values = llama_get_logits(ctx.get());
    if (!values || !std::cout.write(reinterpret_cast<const char*>(values), vocab*sizeof(float)))
        throw std::runtime_error("reference logits unavailable");
    llama_batch_ext_free(batch);
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
