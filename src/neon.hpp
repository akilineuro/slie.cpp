#pragma once
#if defined(__aarch64__) && defined(__ARM_NEON)
#include <arm_neon.h>
#include <cstring>
#include <cstdint>

namespace slie::cpu::neon {
// Q5_0 and Q8_0 share 32-element blocks with an IEEE binary16 scale.
// Decompress 16 lanes in registers without constructing an FP32 weight tile.
inline float scale(const std::uint8_t* p) {
    std::uint16_t bits;
    std::memcpy(&bits,p,2);
    return vgetq_lane_f32(vcvt_f32_f16(vreinterpret_f16_u16(vdup_n_u16(bits))),0);
}

struct Accumulator {
    float64x2_t a{}, b{}, c{}, d{};
    inline void add8(int8x8_t values, float factor, const float* x) {
        int16x8_t wide = vmovl_s8(values);
        auto w0 = vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(wide))),factor);
        auto w1 = vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(wide)),factor);
        auto x0 = vld1q_f32(x), x1 = vld1q_f32(x+4);
        a = vfmaq_f64(a,vcvt_f64_f32(vget_low_f32(w0)),vcvt_f64_f32(vget_low_f32(x0)));
        b = vfmaq_f64(b,vcvt_high_f64_f32(w0),vcvt_high_f64_f32(x0));
        c = vfmaq_f64(c,vcvt_f64_f32(vget_low_f32(w1)),vcvt_f64_f32(vget_low_f32(x1)));
        d = vfmaq_f64(d,vcvt_high_f64_f32(w1),vcvt_high_f64_f32(x1));
    }
    inline void add16(int8x16_t values, float factor, const float* x) {
        add8(vget_low_s8(values),factor,x);
        add8(vget_high_s8(values),factor,x+8);
    }
    double reduce() const {
        return vaddvq_f64(vaddq_f64(vaddq_f64(a,b),vaddq_f64(c,d)));
    }
};

inline int8x16_t q5_lanes(uint8x16_t low, const std::uint8_t* bits) {
    const uint8x16_t mask{1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
    auto high = vcombine_u8(vdup_n_u8(bits[0]),vdup_n_u8(bits[1]));
    // A cleared high bit denotes a negative number, low nibble minus 16.
    auto sign = vbicq_u8(vdupq_n_u8(0xf0),vtstq_u8(high,mask));
    return vreinterpretq_s8_u8(vorrq_u8(low,sign));
}

template<bool Q5>
inline float dot(const std::uint8_t* p, const float* x, std::size_t width, float bias) {
    Accumulator acc;
    for (std::size_t i=0; i<width; i+=32, p+=Q5 ? 22 : 34) {
        float factor = scale(p);
        if constexpr (Q5) {
            auto packed = vld1q_u8(p+6);
            acc.add16(q5_lanes(vandq_u8(packed,vdupq_n_u8(15)),p+2),factor,x+i);
            acc.add16(q5_lanes(vshrq_n_u8(packed,4),p+4),factor,x+i+16);
        } else {
            acc.add16(vreinterpretq_s8_u8(vld1q_u8(p+2)),factor,x+i);
            acc.add16(vreinterpretq_s8_u8(vld1q_u8(p+18)),factor,x+i+16);
        }
    }
    return static_cast<float>(bias + acc.reduce());
}
}
#endif
