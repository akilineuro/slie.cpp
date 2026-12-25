// Compare the same long, irregular token histories across two CUDA builds.
// stdout is a binary stream of FP32 logits, one row per checkpoint length.
#include "slie/discrete.hpp"
#include <cstdint>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

int main(int argc, char** argv) try {
    if (argc < 2 || argc > 3) throw std::invalid_argument("expected a Qwen GGUF");
    slie::Qwen2 model(argv[1]);
    slie::DiscreteSequence sequence(model, 8192, {},
        slie::discrete_kv_format(argc==3 ? argv[2] : "fp32"));
    std::mt19937 rng(4090);
    for (unsigned n : {15, 16, 33, 128, 511, 512, 1024, 2048, 4096, 8192}) {
        std::vector<std::uint32_t> ids(n - sequence.size());
        for (auto& id : ids) id = rng() % model.config().vocab;
        auto scores = sequence.prefill(ids);
        if (scores.size() != model.config().vocab) throw std::runtime_error("bad logit count");
        std::cout.write(reinterpret_cast<const char*>(scores.data()),
                        static_cast<std::streamsize>(scores.size() * sizeof(float)));
        if (!std::cout) throw std::runtime_error("logit write failed");
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
