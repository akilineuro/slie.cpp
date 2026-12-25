#pragma once
#include <cstdint>
#include <bit>
#include <cmath>
namespace slie::detail {
// Convert an unaligned little-endian IEEE binary16, including subnormal scales.
inline float half(const std::uint8_t* p) {
    unsigned bits = p[0] | (unsigned(p[1]) << 8);
    unsigned exponent = (bits >> 10) & 31;
    unsigned fraction = bits & 1023;
    unsigned sign = (bits & 0x8000) << 16;
    if (exponent == 0) {
        float f = std::ldexp(float(fraction), -24);
        return sign ? -f : f;
    }
    unsigned e = exponent == 31 ? 255 : exponent + 112;
    return std::bit_cast<float>(sign | (e << 23) | (fraction << 13));
}

}
