#include "slie/sampling.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <vector>
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#include <cstdlib>
#endif

namespace slie {
#if defined(__aarch64__) && defined(__ARM_NEON)
static std::uint32_t greedy_neon(std::span<const float> logits) {
    // Retain the first maximum in each lane, then take the earliest tied lane.
    // Validate even the losing lanes, including NaN and negative infinity.
    auto best = vdupq_n_f32(-std::numeric_limits<float>::infinity());
    auto magnitude = vdupq_n_u32(0);
    auto indices = vdupq_n_u32(0);
    uint32x4_t positions{0,1,2,3};
    std::size_t i = 0;
    for (; i+4 <= logits.size(); i+=4) {
        auto values = vld1q_f32(logits.data()+i);
        magnitude = vmaxq_u32(magnitude, vreinterpretq_u32_f32(vabsq_f32(values)));
        auto higher = vcgtq_f32(values,best);
        indices = vbslq_u32(higher,positions,indices);
        best = vmaxq_f32(best,values);
        positions = vaddq_u32(positions,vdupq_n_u32(4));
    }
    if (vmaxvq_u32(magnitude) >= 0x7f800000U)
        throw std::invalid_argument("invalid logits");
    float maximum = vmaxvq_f32(best);
    auto tied = vceqq_f32(best,vdupq_n_f32(maximum));
    auto winner = vminvq_u32(vbslq_u32(tied,indices,vdupq_n_u32(UINT32_MAX)));
    for (; i < logits.size(); ++i) {
        if (!std::isfinite(logits[i])) throw std::invalid_argument("invalid logits");
        if (logits[i] > maximum) {
            maximum = logits[i];
            winner = static_cast<std::uint32_t>(i);
        }
    }
    return winner;
}
#endif

Sampler::Sampler(double temperature, std::uint64_t seed)
    : temperature_(temperature), rng_(seed) {
    validate_temperature(temperature);
}

void Sampler::validate_temperature(double temperature) {
    if (!std::isfinite(temperature) || temperature < 0)
        throw std::invalid_argument("expected finite nonnegative temperature");
}

std::uint32_t Sampler::argmax(std::span<const float> logits) {
    if (logits.empty() || logits.size() > std::numeric_limits<std::uint32_t>::max())
        throw std::invalid_argument("invalid logits");
#if defined(__aarch64__) && defined(__ARM_NEON)
    static const bool simd = std::getenv("SLIE_DISABLE_NEON") == nullptr;
    if (simd && logits.size() >= 4) return greedy_neon(logits);
#endif
    if (!std::ranges::all_of(logits, [](float x){ return std::isfinite(x); }))
        throw std::invalid_argument("invalid logits");
    auto best = std::max_element(logits.begin(),logits.end());
    return static_cast<std::uint32_t>(best - logits.begin());
}

std::uint32_t Sampler::sample(std::span<const float> logits) {
    auto best = argmax(logits);
    if (greedy()) return best;
    std::vector<double> weights;
    weights.reserve(logits.size());
    for (float v : logits) weights.push_back(std::exp((double(v) - logits[best]) / temperature_));
    return std::discrete_distribution<std::uint32_t>(weights.begin(),weights.end())(rng_);
}
}
