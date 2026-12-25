#include "half.hpp"
#include "neon.hpp"
#include "slie/gguf.hpp"
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <stdexcept>

namespace slie {
namespace {
using Byte = std::uint8_t;

using detail::half;

float signed_byte(Byte x) { return float(std::bit_cast<std::int8_t>(x)); }

void q8(const Byte* p, float* out) {
    float scale = half(p);
    for (int i = 0; i < 32; ++i) out[i] = scale * signed_byte(p[2+i]);
}

#if defined(__aarch64__) && defined(__ARM_NEON)
void expand(int8x16_t values,float scale,float* out) {
    auto store=[scale](int16x8_t v,float* dest) {
        vst1q_f32(dest,vmulq_n_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(v))),scale));
        vst1q_f32(dest+4,vmulq_n_f32(vcvtq_f32_s32(vmovl_high_s16(v)),scale));
    };
    store(vmovl_s8(vget_low_s8(values)),out);
    store(vmovl_high_s8(values),out+8);
}
void q5_neon(const Byte* p,float* out) {
    const float scale=half(p);
    auto packed=vld1q_u8(p+6);
    expand(cpu::neon::q5_lanes(vandq_u8(packed,vdupq_n_u8(15)),p+2),scale,out);
    expand(cpu::neon::q5_lanes(vshrq_n_u8(packed,4),p+4),scale,out+16);
}
#endif

void q5(const Byte* p, float* out) {
    float scale = half(p);
    for (int i = 0; i < 32; ++i) {
        int high = (p[2+i/8] >> (i%8)) & 1;
        int low = (p[6+i%16] >> (4*(i/16))) & 15;
        out[i] = scale * float(low + 16*high - 16);
    }
}

void q4k(const Byte* p, float* out) {
    // Eight groups of 32, each with a packed six-bit scale and minimum.
    const Byte* s = p + 4;
    const float factor=half(p), offset=half(p+2);
    for (int g = 0; g < 8; ++g) {
        int scale = g < 4 ? s[g] & 63 : (s[g+4] & 15) | ((s[g-4] >> 6) << 4);
        int minimum = g < 4 ? s[g+4] & 63 : (s[g+4] >> 4) | ((s[g] >> 6) << 4);
        float d = factor * float(scale);
        float m = offset * float(minimum);
        for (int i = 0; i < 32; ++i) {
            int q = (p[16 + (g/2)*32 + i] >> (4*(g%2))) & 15;
            out[g*32+i] = d * float(q) - m;
        }
    }
}

void q6k(const Byte* p, float* out) {
    float d = half(p+208);
    // Each scale covers 16 values. Bit shifts and both packed spans
    // stay constant within that group, including across the half-block.
    for (int base=0;base<256;base+=16) {
        const int group=(base/32)%4;
        const Byte* low=p+(base/128)*64+base%64;
        const Byte* high=p+128+(base/128)*32+base%32;
        const float scale=d*signed_byte(p[192+base/16]);
        for (int i=0;i<16;++i) {
            const int lo=(low[i]>>(4*(group/2)))&15;
            const int hi=(high[i]>>(2*group))&3;
            out[base+i]=scale*float(lo+16*hi-32);
        }
    }
}

template<std::size_t Width,auto unpack>
void decode_blocks(const Byte* src,std::size_t stride,std::uint64_t start,std::span<float> out) {
    src+=(start/Width)*stride;
    float edge[Width];
    if (auto skip=start%Width) {
        unpack(src,edge);
        const auto n=std::min<std::size_t>(Width-skip,out.size());
        std::copy_n(edge+skip,n,out.data());
        out=out.subspan(n);
        src+=stride;
    }
    // Expand full blocks directly into the caller's tile.
    while (out.size()>=Width) {
        unpack(src,out.data());
        out=out.subspan(Width);
        src+=stride;
    }
    if (!out.empty()) {
        unpack(src,edge);
        std::copy_n(edge,out.size(),out.data());
    }
}
}

void MappedModel::decode(std::string_view name, std::uint64_t start, std::span<float> out) const {
    const auto& t = tensor(name);
    if (start > t.elements || out.size() > t.elements - start)
        throw std::out_of_range("slice outside tensor");
    auto bytes = raw(name);
    if (out.empty()) return;
    if (t.type == "F32") {
        std::memcpy(out.data(), bytes.data() + start*4, out.size_bytes());
        return;
    }
    if (t.type == "BF16") {
        for (float& v : out) {
            const auto* p = bytes.data() + 2*start++;
            v = std::bit_cast<float>((std::uint32_t(p[1])<<24) | (std::uint32_t(p[0])<<16));
        }
        return;
    }
    if (t.type == "F16") {
        for (float& v : out) v = half(bytes.data() + 2*start++);
        return;
    }
    auto stride=[&](std::size_t width){return t.bytes/(t.elements/width);};
    if (t.type=="Q8_0") return decode_blocks<32,q8>(bytes.data(),stride(32),start,out);
    if (t.type=="Q5_0") {
#if defined(__aarch64__) && defined(__ARM_NEON)
        static const bool simd=std::getenv("SLIE_DISABLE_NEON")==nullptr;
        if (simd) return decode_blocks<32,q5_neon>(bytes.data(),stride(32),start,out);
#endif
        return decode_blocks<32,q5>(bytes.data(),stride(32),start,out);
    }
    if (t.type=="Q4_K") return decode_blocks<256,q4k>(bytes.data(),stride(256),start,out);
    if (t.type=="Q6_K") return decode_blocks<256,q6k>(bytes.data(),stride(256),start,out);
    throw std::runtime_error("decoding unsupported for " + t.type);
}
}
