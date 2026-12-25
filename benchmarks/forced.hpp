#pragma once
#include <charconv>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <span>
#include <stdexcept>
#include <string_view>

namespace bench {
inline uint32_t context(uint32_t required, uint32_t fallback, uint32_t limit) {
    const char* raw = std::getenv("SLIE_BENCH_CONTEXT");
    if (!raw) return fallback;
    const auto end = raw + std::string_view(raw).size();
    uint32_t n = 0;
    const auto result = std::from_chars(raw, end, n);
    if (result.ec != std::errc{} || result.ptr != end || n < required || n > limit)
        throw std::invalid_argument("invalid benchmark context");
    return n;
}

inline void capture(const char* variable, std::span<const float> scores) {
    if (auto path = std::getenv(variable)) {
        auto* out = std::fopen(path, "wbx");
        if (!out) throw std::runtime_error("cannot create fresh logit capture");
        const auto written = std::fwrite(scores.data(), sizeof(float), scores.size(), out);
        if (std::fclose(out) || written != scores.size())
            throw std::runtime_error("failed to write logit capture");
    }
}
}
