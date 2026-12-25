#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "slie/metal.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace slie;

static void check(bool condition, const char* reason) {
    if (!condition) throw std::runtime_error(reason);
}

static std::vector<float> generate(const char* path, bool mapped, KVFormat format) {
    check(!setenv("SLIE_METAL_MAPPED_WEIGHTS", mapped ? "1" : "0", 1), "environment");
    std::weak_ptr<const uint8_t> owner;
    std::vector<float> scores;
    @autoreleasepool {
        std::unique_ptr<MetalSequence> seq;
        {
            Qwen2 base(path);
            owner = base.file().pin();
            MetalModel gpu(base);
            seq = std::make_unique<MetalSequence>(gpu, 512, format);
        }
        // The GPU sequence is the last model user, with neither host owner in scope.
        check(owner.expired() != mapped, "incorrect GGUF lifetime");
        std::vector<uint32_t> ids;
        for (uint32_t i = 0; i < 273; ++i) ids.push_back(i + 42);
        scores = seq->prefill(ids);
        const auto vocab = static_cast<std::ptrdiff_t>(scores.size());
        check(vocab > 0, "missing scores");
        for (unsigned i = 0; i < 8; ++i) {
            auto start = scores.end() - vocab;
            auto id = static_cast<uint32_t>(std::max_element(start, scores.end()) - start);
            auto next = seq->step(id);
            scores.insert(scores.end(), next.begin(), next.end());
        }
        check(!scores.empty() && std::ranges::all_of(scores, [](float x){return std::isfinite(x);}),
              "invalid output");
    }
    check(owner.expired(), "mapping retained after buffer release");
    return scores;
}

int main(int argc, char** argv) try {
    if (argc != 2) throw std::invalid_argument("expected Qwen GGUF");
    @autoreleasepool {
        if (!MTLCreateSystemDefaultDevice().hasUnifiedMemory) return 77;
    }
    for (auto format : {KVFormat::FP32, KVFormat::Int4}) {
        auto base = generate(argv[1], false, format);
        auto mapped = generate(argv[1], true, format);
        check(base.size() == mapped.size() &&
              !std::memcmp(base.data(),mapped.data(),base.size()*sizeof(float)), "mapped logits differ");
        std::cout << base.size() << " logits identical, mapping lifetime verified\n";
    }
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
