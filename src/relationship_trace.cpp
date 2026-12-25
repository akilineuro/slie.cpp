// Offline last-prompt-row traces. Each record is [block, site, hidden] float32.
#include "slie/metal.hpp"
#include "slie/tokenizer.hpp"
#include <algorithm>
#include <iomanip>
#include <iostream>
#include <stdexcept>

int main(int argc, char** argv) try {
    using namespace slie;
    if (argc != 2) throw std::invalid_argument("usage: slie-relationship-trace MODEL");
    Qwen2 model(argv[1]);
    Tokenizer tokenizer(model.file());
    std::string prefix, text;
    if (!(std::cin >> std::quoted(prefix))) throw std::invalid_argument("missing prefix");
    auto shared = tokenizer.encode(prefix);
    if (shared.size() % 64 || shared.size() + 256 > model.config().context)
        throw std::invalid_argument("invalid prefix");
    MetalModel gpu(model);
    MetalKVPool pool(gpu, shared.size()+256, 1ULL<<30, shared, kv_format("int4"));
    std::vector<float> trace(3ULL*model.config().layers*model.config().hidden);
    while (std::cin >> std::ws && !std::cin.eof()) {
        if (!(std::cin >> std::quoted(text))) throw std::invalid_argument("missing prompt");
        auto ids = tokenizer.encode(prefix+text);
        if (ids.size() <= shared.size() || ids.size() > shared.size()+256 ||
            !std::equal(shared.begin(), shared.end(), ids.begin()))
            throw std::invalid_argument("invalid suffix");
        MetalSequence seq(pool, shared.size()+256);
        if (!shared.empty()) seq.attach_public_prefix(false);
        MetalSequence::Probe capture{trace};
        seq.probe(std::span<const uint32_t>(ids).subspan(shared.size()), capture);
        if (!std::cout.write(reinterpret_cast<const char*>(trace.data()), trace.size()*sizeof(float)))
            throw std::runtime_error("trace write failed");
    }
    if (!std::cin.eof()) throw std::runtime_error("trace input error");
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
