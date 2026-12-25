#include "slie/tokenizer.hpp"
#include <llama.h>
#include <iostream>
#include <random>

int main(int argc, char** argv) {
    if (argc != 2) return 2;
    slie::MappedModel file(argv[1]);
    const bool spm = file.model().metadata.at("tokenizer.ggml.model") == "llama";
    slie::Tokenizer tokenizer(file);
    slie::Tokenizer cached(file,"Once upon a time");
    llama_log_set([](ggml_log_level,const char*,void*){}, nullptr);
    llama_backend_init();
    auto params=llama_model_default_params();
    params.vocab_only=true;
    auto model=llama_model_load_from_file(argv[1],params);
    if (!model) return 2;
    auto vocab=llama_model_get_vocab(model);
    std::vector<std::string> cases = {
        "", "Hello, world!", "def add(a, b):\n    return a + b\n",
        "one  two   \n\r\n   three!!\t", "中文测试 你好！ 🐣🧑🏾‍💻", "Hello12345.678",
        "L'été à Zürich", "I'll've I'M don't isn’t", "العربية भारत 日本語",
        "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n",
        "<tool_call>{}</tool_call>", "<|endoftext|>", std::string("a\0b",3),
        std::string(4097,' '), std::string(4097,'a')
    };
    if (spm) {
        for (auto text : {"Once upon a time", "Once upon a timekeeper", "Once upon a time  42",
                          "hello", "🍞", "▁", "a▁b", "a  b", "é", "a<s>b", "<unk>",
                          "<s>hello</s>", "<0x41>", "<s></s>", "<s> a", "中🧵<unk>ü"}) cases.emplace_back(text);
        for (int i=0; i<llama_vocab_n_tokens(vocab); ++i) {
            char buf[4096];
            int n=llama_token_to_piece(vocab,i,buf,sizeof(buf),0,true);
            if (n<0 || tokenizer.piece(unsigned(i))!=std::string_view(buf,size_t(n))) {
                std::cerr << "Piece mismatch at " << i << '\n';
                return 1;
            }
        }
        std::cout << "Matched " << llama_vocab_n_tokens(vocab) << " vocabulary pieces\n";
    }
    std::mt19937 gen(42);
    for (int i=0; i<200; ++i) {
        std::string s;
        for (int j=0; j<100; ++j) s+=char(9 + gen()%118);
        cases.push_back(s);
    }
    for (bool special : {false,true}) for (const auto& input : cases) {
        auto ids=tokenizer.encode(input,special);
        std::vector<llama_token> ref(input.size()+8);
        auto n=llama_tokenize(vocab,input.data(),int(input.size()),ref.data(),int(ref.size()),false,special);
        if (n<0 || ids.size()!=size_t(n) || !std::equal(ids.begin(),ids.end(),ref.begin())) {
            std::cerr << "Tokenization mismatch (" << special << ") for " << input.substr(0,100) << '\n';
            return 1;
        }
        if (cached.encode(input,special)!=ids) return 1;
        if (spm) {
            std::string bytes(input.size()*4+128,'\0');
            int length = llama_detokenize(vocab,ref.data(),n,bytes.data(),int(bytes.size()),false,true);
            if (length<0 || tokenizer.decode(ids)!=std::string_view(bytes.data(),size_t(length))) {
                std::cerr << "Detokenization mismatch for " << input.substr(0,100) << '\n';
                return 1;
            }
            continue;
        }
        std::string decoded;
        for (auto id : ids) decoded+=tokenizer.piece(id);
        if (decoded!=input || tokenizer.decode(ids)!=input) return 1;
    }
    try { tokenizer.encode("\xff"); return 1; } catch (const std::invalid_argument&) {}
    if (spm) {
        if (!tokenizer.stop(2) || tokenizer.stop(1) || tokenizer.stop(0) || cached.cached_prefix_bytes()) return 1;
        for (auto bad : {"\xc0\x80","\xe0\x80\x80","\xed\xa0\x80","\xf4\x90\x80\x80","\xf0\x9f","\xc2z"}) {
            try { tokenizer.encode(bad); return 1; } catch (const std::invalid_argument&) {}
        }
    } else if (!tokenizer.stop(151643) || !tokenizer.stop(151645) || tokenizer.stop(42)) return 1;
    std::cout << "Matched encoding and decoding for " << cases.size()*2 << " cases\n";
    llama_model_free(model);
    llama_backend_free();
}
