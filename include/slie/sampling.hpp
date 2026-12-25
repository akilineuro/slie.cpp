#pragma once
#include <cstdint>
#include <random>
#include <span>

namespace slie {
class Sampler {
    double temperature_;
    std::mt19937_64 rng_;
public:
    explicit Sampler(double temperature = 0, std::uint64_t seed = 42);
    static void validate_temperature(double temperature);
    bool greedy() const noexcept { return temperature_ == 0; }
    static std::uint32_t argmax(std::span<const float> logits);
    std::uint32_t sample(std::span<const float> logits);
};
}
