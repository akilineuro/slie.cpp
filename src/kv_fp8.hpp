#pragma once
#include <array>
#include <bit>
#include <cstdint>
#include <stdexcept>

namespace slie::cpu {
// Unscaled E4M3FN. Reject overflow and nonfinite inputs instead of silently
// clipping a cache row. The bias is seven and exponent 15 includes finite codes.
inline std::uint8_t encode_e4m3fn(float value) {
    const auto bits=std::bit_cast<std::uint32_t>(value);
    const auto sign=(bits>>24)&128u;
    const auto mag=bits&0x7fffffffu;
    if (mag>std::bit_cast<std::uint32_t>(448.f))
        throw std::domain_error("KV value outside FP8 E4M3FN range");
    const auto exponent=mag>>23;
    if (exponent<117) return static_cast<std::uint8_t>(sign);
    // Subnormal spacing is 2^-9. For normal values retain three fraction
    // bits and let rounding carry into the next exponent.
    const auto shift=exponent<121 ? 141u-exponent : 20u;
    const auto significand=exponent<121 ? (mag&0x7fffffu)|0x800000u : mag-(120u<<23);
    const auto bias=(1u<<(shift-1))-1u+((significand>>shift)&1u);
    return static_cast<std::uint8_t>(sign|((significand+bias)>>shift));
}

inline constexpr auto e4m3fn_table=[] {
    std::array<float,256> values{};
    for (std::uint32_t i=0;i<256;++i) {
        const auto exponent=(i>>3)&15u;
        const auto fraction=i&7u;
        const float v=(i&127u)==127u ? std::bit_cast<float>(0x7fc00000u) :
            exponent ? std::bit_cast<float>(((exponent+120u)<<23)|(fraction<<20)) :
            float(fraction)/512.f;
        values[i]=(i&128u) ? -v : v;
    }
    return values;
}();
}
