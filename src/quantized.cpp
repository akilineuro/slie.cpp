#include "projection_input.hpp"
#include "half.hpp"
#include "neon.hpp"
#include "parallel.hpp"
#include <algorithm>
#include <utility>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#if defined(__ARM_FEATURE_DOTPROD) && defined(__aarch64__)
#define SLIE_DOTPROD 1
#if defined(__APPLE__) && defined(__clang__) && __clang_major__ >= 16
#include <sys/sysctl.h>
#define SLIE_APPLE_I8MM 1
#endif
#endif

namespace slie::cpu {
namespace {
using Byte = std::uint8_t;
using Signed = std::int8_t;

using q8::Small;
using q8::Small8;

struct Large {
    float scale;
    Signed q[256];
    int sums[8]; // one sum per 32 elements for the Q4_K minimum correction
};

// Store the eight activation slices consumed by one weight group
// contiguously. Q4_K uses 32 values per group and Q6_K uses 16.
template<bool Four>
struct Large8 {
    static constexpr int width=Four?32:16;
    float scale[8];
    Signed q[256/width][8][width];
    int sums[8][8];
};
static_assert(sizeof(Large8<true>)==8*sizeof(Large));
static_assert(sizeof(Large8<false>)==8*sizeof(Large));

float half_round(float x) {
    // Round a non-negative scale to the binary16 grid, including subnormals.
    if (x >= 65520.f) throw std::overflow_error("Q8_0 scale exceeds FP16");
    if (x==0) return 0;
    int exp = std::max(-24, std::ilogb(x)-10);
    return std::ldexp(std::nearbyint(std::ldexp(x,-exp)),exp);
}

template<class Block>
void encode(Values x, Block& b, [[maybe_unused]] bool simd) {
    constexpr bool large = std::is_same_v<Block,Large>;
    float peak=0;
#if SLIE_DOTPROD
    if (simd) {
        // FMAX propagates NaNs. The K formats use the sign of the first
        // extremum, including when positive and negative magnitudes tie.
        auto maxima=vdupq_n_f32(0);
        for (std::size_t j=0;j<sizeof(Block::q);j+=4)
            maxima=vmaxq_f32(maxima,vabsq_f32(vld1q_f32(x.data()+j)));
        peak=vmaxvq_f32(maxima);
        if (!std::isfinite(peak)) throw std::domain_error("nonfinite Q8 input");
        if constexpr (large) {
            for (float v:x) if (std::abs(v)==peak) { peak=v; break; }
        }
    } else
#endif
    {
        for (float v : x) {
            if (!std::isfinite(v)) throw std::domain_error("nonfinite Q8 input");
            if (std::abs(v)>std::abs(peak)) peak=v;
        }
    }
    float inverse=0;
    if constexpr (large) {
        if (peak!=0) inverse=-127.f/peak;
        b.scale=inverse!=0 ? 1.f/inverse : 0;
        std::fill_n(b.sums,8,0);
    } else {
        float d=std::abs(peak)/127.f;
        if (d!=0) inverse=1.f/d;
        b.scale=half_round(d);
    }
    if (!std::isfinite(inverse)) throw std::underflow_error("Q8 input too small");
#if SLIE_DOTPROD
    if (simd) {
        auto four=[&](const float* input) {
            auto rounded=vrndiq_f32(vmulq_n_f32(vld1q_f32(input),inverse));
            return vmovn_s32(vcvtq_s32_f32(rounded));
        };
        for (std::size_t j=0;j<sizeof(Block::q);j+=16) {
            const auto* input=x.data()+j;
            auto lo=vcombine_s16(four(input),four(input+4));
            auto hi=vcombine_s16(four(input+8),four(input+12));
            auto q=vcombine_s8(vqmovn_s16(lo),vqmovn_s16(hi));
            q=vmaxq_s8(q,vdupq_n_s8(-127));
            vst1q_s8(b.q+j,q);
            if constexpr (large) b.sums[j/32]+=vaddlvq_s8(q);
        }
        return;
    }
#endif
    for (std::size_t j=0; j<x.size(); ++j) {
        b.q[j]=Signed(std::clamp(std::nearbyint(inverse*x[j]),-127.f,127.f));
        if constexpr (large) b.sums[j/32]+=b.q[j];
    }
}

#if SLIE_DOTPROD
template<bool Five>
inline std::pair<int8x16_t,int8x16_t> unpack_small(const Byte* w) {
    int8x16_t lo,hi;
    if constexpr (Five) {
        auto bytes=vld1q_u8(w+6);
        // Expand the four sign bytes with one unaligned load. The
        // first four bytes of the table are in GGUF memory order.
        auto signs=vld1q_u8(w+2);
        const uint8x16_t select{0,0,0,0,0,0,0,0,1,1,1,1,1,1,1,1};
        const uint8x16_t mask{1,2,4,8,16,32,64,128,1,2,4,8,16,32,64,128};
        auto expand=[&](uint8x16_t low,uint8x16_t index) {
            auto high=vqtbl1q_u8(signs,index);
            auto sign=vbicq_u8(vdupq_n_u8(0xf0),vtstq_u8(high,mask));
            return vreinterpretq_s8_u8(vorrq_u8(low,sign));
        };
        lo=expand(vandq_u8(bytes,vdupq_n_u8(15)),select);
        hi=expand(vshrq_n_u8(bytes,4),vaddq_u8(select,vdupq_n_u8(2)));
    } else {
        lo=vreinterpretq_s8_u8(vld1q_u8(w+2));
        hi=vreinterpretq_s8_u8(vld1q_u8(w+18));
    }
    return {lo,hi};
}

// Four adjacent output rows share the same activation loads. Preserve
// separate even/odd block accumulators and the existing FP32 reduction.
inline void q5_rows(const Byte* w,std::size_t stride,const Small* x,std::size_t blocks,
                       float* out,const float* bias) {
    float32x4_t sums[2][4]{};
    auto add=[&](std::size_t b,float32x4_t (&lanes)[4]) {
        auto block=w+22*b;
        auto lo=vld1q_s8(x[b].q),hi=vld1q_s8(x[b].q+16);
        uint16x4_t bits{};
        for (int i=0;i<4;++i) {
            std::uint16_t scale;
            std::memcpy(&scale,block+stride*std::size_t(i),2);
            bits[i]=scale;
        }
        auto factors=vmulq_n_f32(vcvt_f32_f16(vreinterpret_f16_u16(bits)),x[b].scale);
        auto step=[&]<int I>() {
            auto [weight_lo,weight_hi]=unpack_small<true>(block+I*stride);
            auto dots=vdotq_s32(vdupq_n_s32(0),weight_lo,lo);
            dots=vdotq_s32(dots,weight_hi,hi);
            auto& lane=lanes[I];
            lane=vfmaq_laneq_f32(lane,vcvtq_f32_s32(dots),factors,I);
        };
        step.template operator()<0>();
        step.template operator()<1>();
        step.template operator()<2>();
        step.template operator()<3>();
    };
    std::size_t b=0;
    for (;b+1<blocks;b+=2) {
        add(b,sums[0]);
        add(b+1,sums[1]);
    }
    if (b<blocks) add(b,sums[0]);
    for (int i=0;i<4;++i)
        out[i]=(vaddvq_f32(sums[0][i])+vaddvq_f32(sums[1][i]))+(bias?bias[i]:0.f);
}

// Keep the single-vector dot's two FP32 accumulators per token. Each
// unpacked weight block is consumed by the whole tile before advancing.
template<bool Five, std::size_t N, bool Expanded=false>
inline void small_tile(const Byte* w, const std::conditional_t<N==8,Small8,Small>* x,
                       std::size_t blocks,
                       float* out, std::size_t rows, float bias, const float* scales=nullptr) {
    float32x4_t sums[2][N]{};
    constexpr std::size_t stride=Five?22:34;
    auto add=[&](std::size_t b,float32x4_t (&lane)[N]) {
        int8x16_t lo,hi;
        float scale;
        if constexpr (Expanded) {
            lo=vreinterpretq_s8_u8(vld1q_u8(w+b*32));
            hi=vreinterpretq_s8_u8(vld1q_u8(w+b*32+16));
            scale=scales[b];
        } else {
            auto values=unpack_small<Five>(w+b*stride);
            lo=values.first;
            hi=values.second;
            scale=neon::scale(w+b*stride);
        }
        if constexpr (N==8) {
            auto group=[&]<int I>() {
                auto factors=vmulq_n_f32(vld1q_f32(x[b].scale+I),scale);
                auto step=[&]<int K>() {
                    auto q=x[b].q[I+K];
                    auto dots=vdotq_s32(vdupq_n_s32(0),lo,vld1q_s8(q));
                    dots=vdotq_s32(dots,hi,vld1q_s8(q+16));
                    lane[I+K]=vfmaq_laneq_f32(lane[I+K],vcvtq_f32_s32(dots),factors,K);
                };
                step.template operator()<0>();
                step.template operator()<1>();
                step.template operator()<2>();
                step.template operator()<3>();
            };
            group.template operator()<0>();
            group.template operator()<4>();
        } else {
            for (std::size_t k=0;k<N;++k) {
                const auto& a=x[k*blocks+b];
                auto dots=vdotq_s32(vdupq_n_s32(0),lo,vld1q_s8(a.q));
                dots=vdotq_s32(dots,hi,vld1q_s8(a.q+16));
                auto& sum=lane[k];
                sum=vfmaq_n_f32(sum,vcvtq_f32_s32(dots),scale*a.scale);
            }
        }
    };
    std::size_t b=0;
    for (;b+1<blocks;b+=2) {
        add(b,sums[0]);
        add(b+1,sums[1]);
    }
    if (b<blocks) add(b,sums[0]);
    for (std::size_t k=0;k<N;++k)
        out[k*rows]=(vaddvq_f32(sums[0][k])+vaddvq_f32(sums[1][k]))+bias;
}
#endif

template<bool Five>
float small_dot(const Byte* w, const Small* x, std::size_t blocks) {
    constexpr int stride = Five ? 22 : 34;
    float sum=0;
    for (std::size_t b=0; b<blocks; ++b,w+=stride) {
        int dot=0;
        for (int j=0; j<32; ++j) {
            int v;
            if constexpr (Five) {
                int low=(w[6+j%16]>>(4*(j/16)))&15;
                v=low-16+16*((w[2+j/8]>>(j%8))&1);
            } else v=std::bit_cast<Signed>(w[2+j]);
            dot+=v*x[b].q[j];
        }
        sum+=float(dot)*(detail::half(w)*x[b].scale);
    }
    return sum;
}

int q4_group(const Byte* packed, int shift, const Signed* x) {
    int dot=0;
    for (int j=0;j<32;++j) dot+=((packed[j]>>shift)&15)*x[j];
    return dot;
}

#if SLIE_DOTPROD
inline int8x16_t unpack_q6(const Byte* lo, const Byte* hi, int part) {
    auto low=vld1q_u8(lo);
    low=part>=2 ? vshrq_n_u8(low,4) : vandq_u8(low,vdupq_n_u8(15));
    auto high=vshlq_u8(vld1q_u8(hi),vdupq_n_s8(Signed(4-2*part)));
    auto q=vorrq_u8(low,vandq_u8(high,vdupq_n_u8(48)));
    auto signed_q=vreinterpretq_s8_u8(vsubq_u8(q,vdupq_n_u8(32)));
    return signed_q;
}
#endif

int q6_group(const Byte* w, int base, const Signed* x) {
    int part=(base/32)%4;
    auto lo=w+(base/128)*64+base%64;
    auto hi=w+128+(base/128)*32+base%32;
    int dot=0;
    for (int j=0;j<16;++j) {
        int q=((lo[j]>>(4*(part/2)))&15) + 16*((hi[j]>>(2*part))&3);
        dot+=(q-32)*x[j];
    }
    return dot;
}

inline std::pair<int,int> q4_factors(const Byte* s,int g) {
    int d=g<4 ? s[g]&63 : (s[g+4]&15) | ((s[g-4]>>6)<<4);
    int m=g<4 ? s[g+4]&63 : (s[g+4]>>4) | ((s[g]>>6)<<4);
    return {d,m};
}

template<bool Four>
float large_dot(const Byte* w, const Large* x, std::size_t blocks) {
    float sum=0;
    for (std::size_t b=0; b<blocks; ++b,w+=Four?144:210) {
        const auto& block=x[b];
        int dot=0;
        if constexpr (Four) {
            int correction=0;
            auto s=w+4;
            for (int g=0;g<8;++g) {
                auto [d,m]=q4_factors(s,g);
                dot+=d*q4_group(w+16+32*(g/2),4*(g%2),block.q+32*g);
                correction+=m*block.sums[g];
            }
            sum-=detail::half(w+2)*block.scale*float(correction);
            sum+=detail::half(w)*block.scale*float(dot);
        } else {
            for (int g=0;g<16;++g)
                dot+=std::bit_cast<Signed>(w[192+g])*q6_group(w,16*g,block.q+16*g);
            sum+=detail::half(w+208)*block.scale*float(dot);
        }
    }
    return sum;
}

#if SLIE_DOTPROD
// Use constant nibble offsets and shifts for single vectors and full
// eight-position tiles. Keep the smaller remainder kernels compact.
template<std::size_t N,int Count,class F>
inline void for_groups(F visit) {
    if constexpr (N==1 || N==8) {
        [&]<int... G>(std::integer_sequence<int,G...>) {
            (visit(G),...);
        }(std::make_integer_sequence<int,Count>{});
    } else {
        for (int g=0;g<Count;++g) visit(g);
    }
}

#if SLIE_APPLE_I8MM
#include "large_i8mm.inc"
#endif

// Accumulate scaled groups in integer lanes until the 256-element block
// boundary. Even the Q6_K worst case (256*32*127*128) fits in int32.
template<bool Four, std::size_t N>
inline void large_tile(const Byte* w, const std::conditional_t<N==8,Large8<Four>,Large>* x,
                       std::size_t blocks,
                       float* out, std::size_t rows, float bias) {
    float sums[N]{};
    for (std::size_t b=0;b<blocks;++b,w+=Four?144:210) {
        int32x4_t dots[N]{};
        int correction[N]{};
        int32x4_t corrections[2]{};
        auto slice=[&](int g,std::size_t k) -> const Signed* {
            if constexpr (N==8) return x[b].q[g][k];
            else return x[b+k*blocks].q+(Four?32:16)*g;
        };
        if constexpr (Four) {
            for_groups<N,8>([&](int g) {
                auto [d,m]=q4_factors(w+4,g);
                auto packed=w+16+32*(g/2);
                auto unpack=[&](int offset) {
                    auto bytes=vld1q_u8(packed+offset);
                    return vreinterpretq_s8_u8(g%2 ? vshrq_n_u8(bytes,4) : vandq_u8(bytes,vdupq_n_u8(15)));
                };
                auto lo=unpack(0),hi=unpack(16);
                for (std::size_t k=0;k<N;++k) {
                    auto q=slice(g,k);
                    auto v=vdotq_s32(vdupq_n_s32(0),lo,vld1q_s8(q));
                    v=vdotq_s32(v,hi,vld1q_s8(q+16));
                    dots[k]=vmlaq_n_s32(dots[k],v,d);
                    if constexpr (N!=8) correction[k]+=m*x[b+k*blocks].sums[g];
                }
                if constexpr (N==8) {
                    for (int i=0;i<2;++i)
                        corrections[i]=vmlaq_n_s32(corrections[i],vld1q_s32(x[b].sums[g]+4*i),m);
                }
            });
        } else {
            for_groups<N,16>([&](int g) {
                auto lo=w+64*(g/8)+16*(g%4);
                auto hi=w+128+32*(g/8)+16*(g%2);
                auto values=unpack_q6(lo,hi,(g/2)%4);
                int d=std::bit_cast<Signed>(w[192+g]);
                for (std::size_t k=0;k<N;++k) {
                    auto q=vld1q_s8(slice(g,k));
                    auto v=vdotq_s32(vdupq_n_s32(0),values,q);
                    dots[k]=vmlaq_n_s32(dots[k],v,d);
                }
            });
        }
        const float d=neon::scale(w+(Four ? 0 : 208));
        const float m=Four ? neon::scale(w+2) : 0.f;
        if constexpr (N==8) {
            // Reduce four independent dot products to four scalar lanes.
            for (int i=0;i<2;++i) {
                const auto* v=dots+4*i;
                auto combined=vpaddq_s32(vpaddq_s32(v[0],v[1]),vpaddq_s32(v[2],v[3]));
                auto scale=vld1q_f32(x[b].scale+4*i);
                auto acc=vld1q_f32(sums+4*i);
                if constexpr (Four)
                    acc=vfmsq_f32(acc,vmulq_n_f32(scale,m),vcvtq_f32_s32(corrections[i]));
                acc=vfmaq_f32(acc,vmulq_n_f32(scale,d),vcvtq_f32_s32(combined));
                vst1q_f32(sums+4*i,acc);
            }
        } else {
            for (std::size_t k=0;k<N;++k) {
                float scale=x[b+k*blocks].scale;
                if constexpr (Four) sums[k]-=m*scale*float(correction[k]);
                sums[k]+=d*scale*float(vaddvq_s32(dots[k]));
            }
        }
    }
    for (std::size_t k=0;k<N;++k) out[k*rows]=sums[k]+bias;
}
#endif

template<class Block, bool Packed>
using Layout=q8::Blocks<Block,std::conditional_t<std::is_same_v<Block,Small>,Small8,Large8<Packed>>>;

template<class Block, bool Packed>
Layout<Block,Packed> encode_input(Values input, std::size_t columns, bool simd) {
    constexpr auto size=sizeof(Block::q);
    const auto blocks=columns/size, n=input.size()/columns;
    Layout<Block,Packed> result;
    auto& packed=result.packed;
    auto& tiled=result.tiled;
#if SLIE_DOTPROD
    if (simd) tiled=n/8*8;
    auto& wide=result.wide;
    wide.resize(tiled/8*blocks);
#endif
    packed.resize((n-tiled)*blocks);
#if SLIE_APPLE_I8MM
    const bool paired=std::is_same_v<Block,Large> && tiled && use_i8mm();
#endif
    auto pack=[&](std::size_t first,std::size_t last) {
        for (std::size_t i=first;i<last;++i) {
            auto values=input.subspan(i*size,size);
#if SLIE_DOTPROD
            if (i<tiled*blocks) {
                Block a;
                encode(values,a,true);
                auto token=i/blocks;
                auto& tile=wide[(token/8)*blocks+i%blocks];
                auto k=token%8;
                tile.scale[k]=a.scale;
                if constexpr (std::is_same_v<Block,Small>) {
                    std::copy_n(a.q,32,tile.q[k]);
                } else {
                    constexpr int width=Large8<Packed>::width;
                    for (int g=0;g<256/width;++g) {
#if SLIE_APPLE_I8MM
                        if (paired) {
                            // Each token writes its own eight-byte half of each pair.
                            for (int j=0;j<width;j+=16)
                                for (std::size_t h=0;h<2;++h)
                                    std::copy_n(a.q+g*width+j+h*8,8,tile.q[g][(k/2)*2+h]+j+(k%2)*8);
                            continue;
                        }
#endif
                        std::copy_n(a.q+g*width,width,tile.q[g][k]);
                    }
                    if constexpr (Packed)
                        for (int g=0;g<8;++g) tile.sums[g][k]=a.sums[g];
                }
                continue;
            }
#endif
            encode(values,packed[i-tiled*blocks],simd);
        }
    };
    if (input.size()>=32768) parallel_rows(input.size()/size,pack);
    else pack(0,input.size()/size);
    return result;
}

template<class Block, bool Packed>
std::vector<float> multiply(const MappedModel& file, const Tensor& t, Values input, Values bias,
                            bool simd, const Layout<Block,Packed>* shared=nullptr) {
    const std::size_t width=t.shape[0], rows=t.shape[1], n=input.size()/width;
    const auto blocks=width/sizeof(Block::q);
    if (n>std::vector<float>().max_size()/rows) throw std::length_error("Q8 output too large");
    std::vector<float> out(n*rows);
    auto local=shared ? Layout<Block,Packed>{} : encode_input<Block,Packed>(input,width,simd);
    const auto& storage=shared ? *shared : local;
    const auto& packed=storage.packed;
#if SLIE_DOTPROD
    const auto& wide=storage.wide;
    const auto tiled=storage.tiled;
#endif
    auto data=file.raw(t.name);
    auto stride=data.size()/rows;
    auto run=[&](std::size_t first, std::size_t last) {
#if SLIE_DOTPROD
        if constexpr (std::is_same_v<Block,Small> && Packed) {
            // Leave one to three trailing rows to the regular kernel.
            if (simd && n==1) {
                for (;first+4<=last;first+=4)
                    q5_rows(data.data()+first*stride,stride,packed.data(),blocks,
                            out.data()+first,bias.empty()?nullptr:bias.data()+first);
            }
        }
        // Keep a tile of eight activations hot across adjacent rows.
        if (tiled) {
            // At most 18 KiB per worker for signed bytes and FP32 scales.
            constexpr std::size_t capacity=512;
            std::size_t rows_per_chunk=16;
            if constexpr (std::is_same_v<Block,Small> && Packed) {
                if (tiled>=16 && blocks<=capacity)
                    rows_per_chunk=std::min(rows_per_chunk,capacity/blocks);
            }
            for (auto start=first;start<last;start+=rows_per_chunk) {
                auto end=std::min(start+rows_per_chunk,last);
                if constexpr (std::is_same_v<Block,Small> && Packed) {
                    // Two or more full tiles can share each unpacked Q5_0
                    // row. Longer rows and the tail use direct GGUF reads.
                    if (tiled>=16 && blocks<=capacity) {
                        alignas(64) Byte scratch[capacity*32];
                        alignas(64) float scales[capacity];
                        auto src=data.data()+start*stride;
                        for (std::size_t b=0;b<(end-start)*blocks;++b) {
                            auto dest=scratch+32*b;
                            auto [lo,hi]=unpack_small<true>(src+22*b);
                            scales[b]=neon::scale(src+22*b);
                            vst1q_u8(dest,vreinterpretq_u8_s8(lo));
                            vst1q_u8(dest+16,vreinterpretq_u8_s8(hi));
                        }
                        for (std::size_t j=0;j<tiled;j+=8) {
                            auto x=wide.data()+j/8*blocks;
                            for (auto i=start;i<end;++i)
                                small_tile<false,8,true>(scratch+(i-start)*32*blocks,x,blocks,
                                    out.data()+j*rows+i,rows,bias.empty()?0.f:bias[i],scales+(i-start)*blocks);
                        }
                        continue;
                    }
                }
                for (std::size_t j=0;j<tiled;j+=8) {
                    auto x=wide.data()+j/8*blocks;
#if SLIE_APPLE_I8MM
                    if constexpr (std::is_same_v<Block,Large>) {
                        if (use_i8mm()) {
                            for (auto i=start;i<end;i+=2)
                                paired_tile<Packed>(data.data()+i*stride,stride,x,blocks,
                                    out.data()+j*rows+i,rows,bias.empty()?nullptr:bias.data()+i,i+1<end);
                            continue;
                        }
                    }
#endif
                    for (auto i=start;i<end;++i) {
                        auto w=data.data()+i*stride;
                        const float offset=bias.empty()?0.f:bias[i];
                        auto dest=out.data()+j*rows+i;
                        if constexpr (std::is_same_v<Block,Small>) small_tile<Packed,8>(w,x,blocks,dest,rows,offset);
                        else large_tile<Packed,8>(w,x,blocks,dest,rows,offset);
                    }
                }
            }
            if (tiled==n) return;
        }
#endif
        for (std::size_t i=first; i<last; ++i) {
            auto w=data.data()+i*stride;
            const float offset=bias.empty()?0.f:bias[i];
#if SLIE_DOTPROD
            if (simd) {
                // A partial tile only reads live vectors. Never pad a request
                // or change the accumulation order to fill the last tile.
                auto tile=[&]<std::size_t N>(std::size_t j) {
                    auto x=packed.data()+(j-tiled)*blocks;
                    auto dest=out.data()+j*rows+i;
                    if constexpr (std::is_same_v<Block,Small>) small_tile<Packed,N>(w,x,blocks,dest,rows,offset);
                    else large_tile<Packed,N>(w,x,blocks,dest,rows,offset);
                };
                std::size_t j=tiled;
                for (;j+4<=n;j+=4) tile.template operator()<4>(j);
                switch (n-j) {
                    case 3: tile.template operator()<3>(j); break;
                    case 2: tile.template operator()<2>(j); break;
                    case 1: tile.template operator()<1>(j); break;
                }
                continue;
            }
#endif
            for (std::size_t j=0; j<n; ++j) {
                auto x=packed.data()+j*blocks;
                if constexpr (std::is_same_v<Block,Small>) out[j*rows+i]=small_dot<Packed>(w,x,blocks)+offset;
                else out[j*rows+i]=large_dot<Packed>(w,x,blocks)+offset;
            }
        }
    };
    if (t.elements>=262144 || n>1) parallel_rows(rows,run);
    else run(0,rows);
    return out;
}

bool simd_enabled() {
    static const bool enabled=std::getenv("SLIE_DISABLE_NEON")==nullptr;
    return enabled;
}
}

bool i8mm_enabled() {
#if SLIE_APPLE_I8MM
    return simd_enabled() && use_i8mm();
#else
    return false;
#endif
}

std::vector<float> ProjectionInput::apply(std::string_view weight, Values bias) {
    const auto& t=file.tensor(weight);
    if (!width || !t.fits_rank(2) || t.shape[0]!=width || input.empty() || input.size()%width ||
        (!bias.empty() && bias.size()!=t.shape[1]))
        throw std::invalid_argument("incompatible projection input shape");
    if (!quantized) return matmul(file,weight,input,bias);
    if (t.type!="Q5_0" && t.type!="Q8_0") return q8_matmul(file,weight,input,bias);
    const bool simd=simd_enabled();
    if (!ready) {
        blocks=encode_input<Small,true>(input,width,simd);
        ready=true;
    }
    if (t.type=="Q5_0") return multiply<Small,true>(file,t,input,bias,simd,&blocks);
    return multiply<Small,false>(file,t,input,bias,simd,&blocks);
}

std::vector<float> q8_matmul(const MappedModel& file, std::string_view weight, Values input, Values bias) {
    const auto& t=file.tensor(weight);
    if (!t.fits_rank(2) || input.empty() || input.size()%t.shape.front() ||
        (!bias.empty() && bias.size()!=t.shape[1]))
        throw std::invalid_argument("incompatible Q8 input shape");
    const bool simd=simd_enabled();
    if (t.type=="Q5_0") return multiply<Small,true>(file,t,input,bias,simd);
    if (t.type=="Q8_0") return multiply<Small,false>(file,t,input,bias,simd);
    if (t.type=="Q4_K") return multiply<Large,true>(file,t,input,bias,simd);
    if (t.type=="Q6_K") return multiply<Large,false>(file,t,input,bias,simd);
    return matmul(file,weight,input,bias);
}
}
