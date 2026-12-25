// Offline probe. Input is one tokenized prefix per line. Output is raw FP32 rows.
#include "slie/sequence.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <charconv>
#include <iostream>
#include <sstream>
#include <stdexcept>

template<class Evaluate>
static void run(const slie::Qwen2Config& cfg, uint32_t capacity, Evaluate evaluate) {
    std::string line;
    bool any = false;
    while (std::getline(std::cin, line)) {
        std::istringstream in(line);
        std::vector<uint32_t> ids;
        while (in >> std::ws && !in.eof()) {
            uint64_t token;
            if (!(in >> token) || token >= cfg.vocab || ids.size() >= capacity)
                throw std::invalid_argument("invalid prefix");
            ids.push_back(static_cast<uint32_t>(token));
        }
        if (ids.empty()) throw std::invalid_argument("empty prefix");

        evaluate(ids);
        any = true;
    }
    if (!any || !std::cin.eof() || !std::cout.flush()) throw std::runtime_error("probe I/O failure");
}

int main(int argc, char** argv) try {
    static_assert(std::endian::native == std::endian::little && sizeof(float) == 4);
    if (argc != 2 && argc != 3) throw std::invalid_argument("expected GGUF [down-input layer | --dense-pair]");
    if (argc == 3 && std::string_view(argv[2]) == "--dense-pair") {
        slie::TokenModel model(argv[1], 1024);
        const auto& cfg = model.config();
        run(cfg, std::min<uint32_t>(cfg.context, 512), [&](const auto& ids) {
            if (ids.size() <= slie::KVPool::page_tokens)
                throw std::invalid_argument("expected a reusable page");
            model.clear_prefixes();
            auto hits = model.stats().hits;
            model.sequence(1).prefill(ids);
            auto shared = model.sequence(1).prefill(ids);
            if (model.stats().hits <= hits) throw std::runtime_error("missing prefix hit");
            hits = model.stats().hits;
            auto isolated = model.sequence(2).prefill(ids);
            if (model.stats().hits != hits) throw std::runtime_error("cross-scope hit");
            for (const auto values : {std::span(shared), std::span(isolated)}) {
                if (values.size() != cfg.vocab ||
                    !std::ranges::all_of(values, [](float x) { return std::isfinite(x); }))
                    throw std::runtime_error("invalid dense logits");
                std::cout.write(reinterpret_cast<const char*>(values.data()),
                                static_cast<std::streamsize>(values.size_bytes()));
            }
        });
        return 0;
    }
    uint32_t layer{};
    if (argc == 3) {
        std::string_view arg(argv[2]);
        auto [end, ec] = std::from_chars(arg.begin(), arg.end(), layer);
        if (ec != std::errc{} || end != arg.end()) throw std::invalid_argument("invalid layer");
    }
    slie::Qwen2 model(argv[1]);
    const auto& cfg = model.config();
    const auto capacity = std::min<uint32_t>(cfg.context, 512);
    slie::KVPool pool(model, capacity + slie::KVPool::page_tokens - 1,
                      slie::Precision::Q8, UINT64_MAX, slie::KVFormat::FP32);
    slie::Sequence sequence(pool);
    run(cfg, capacity, [&](const auto& ids) {
        sequence.reset();
        if (argc == 3) {
            std::vector<slie::BatchItem> batch;
            for (auto id : ids) {
                batch.push_back({sequence,id,false});
                if (batch.size() == slie::Sequence::prefill_block || sequence.size()+batch.size() == ids.size()) {
                    auto values = slie::Sequence::trace_down_input(batch,layer);
                    if (values.size() != batch.size()*cfg.intermediate ||
                        !std::ranges::all_of(values, [](float x) { return std::isfinite(x); }))
                        throw std::runtime_error("invalid down inputs");
                    std::cout.write(reinterpret_cast<const char*>(values.data()),
                                    static_cast<std::streamsize>(values.size()*sizeof(float)));
                    batch.clear();
                }
            }
            return;
        }
        auto row = sequence.prefill(ids);
        if (row.size() != cfg.vocab || !std::ranges::all_of(row, [](float x) { return std::isfinite(x); }))
            throw std::runtime_error("invalid logits");
        std::cout.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(row.size() * sizeof(float)));
    });
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
