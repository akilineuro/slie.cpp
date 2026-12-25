// Included inside the CPU quantization implementation on Apple Arm64.
bool use_i8mm() {
    static const bool enabled=[] {
        auto setting=std::getenv("SLIE_CPU_I8MM");
        if (!setting || std::string_view(setting)!="1") return false;
        int supported=0;
        size_t size=sizeof(supported);
        return sysctlbyname("hw.optional.arm.FEAT_I8MM",&supported,&size,nullptr,0)==0
            && size==sizeof(supported) && supported==1;
    }();
    return enabled;
}

// Each SMMLA result holds two weight rows by two tokens. Accumulate the
// group scales in integer lanes and retain the original per-block FP order.
template<bool Four>
__attribute__((target("i8mm")))
void paired_tile(const Byte* w, std::size_t stride, const Large8<Four>* x,
                 std::size_t blocks, float* out, std::size_t rows,
                 const float* bias, bool pair) {
    float32x4_t sums[2][2]{};
    for (std::size_t b=0;b<blocks;++b,w+=Four?144:210) {
        const Byte* other=w+(pair?stride:0);
        int32x4_t dots[4]{}, correction[2][2]{};
        for (int g=0;g<(Four?8:16);++g) {
            int8x16_t weights[Four?4:2];
            int factors[2];
            for (int r=0;r<2;++r) {
                auto p=r?other:w;
                if constexpr (Four) {
                    auto [d,m]=q4_factors(p+4,g);
                    factors[r]=d;
                    for (int i=0;i<2;++i) {
                        correction[r][i]=vmlaq_n_s32(correction[r][i],vld1q_s32(x[b].sums[g]+4*i),m);
                        auto v=vld1q_u8(p+16+32*(g/2)+16*i);
                        weights[2*r+i]=vreinterpretq_s8_u8(g%2?vshrq_n_u8(v,4):vandq_u8(v,vdupq_n_u8(15)));
                    }
                } else {
                    factors[r]=std::bit_cast<Signed>(p[192+g]);
                    weights[r]=unpack_q6(p+64*(g/8)+16*(g%4),p+128+32*(g/8)+16*(g%2),(g/2)%4);
                }
            }
            auto scales=vcombine_s32(vdup_n_s32(factors[0]),vdup_n_s32(factors[1]));
            int32x4_t products[4]{};
            for (int i=0;i<(Four?2:1);++i) {
                auto a=weights[i], c=weights[i+(Four?2:1)];
                auto lo=vcombine_s8(vget_low_s8(a),vget_low_s8(c));
                auto hi=vcombine_s8(vget_high_s8(a),vget_high_s8(c));
                for (int k=0;k<4;++k) {
                    products[k]=vmmlaq_s32(products[k],lo,vld1q_s8(x[b].q[g][2*k]+16*i));
                    products[k]=vmmlaq_s32(products[k],hi,vld1q_s8(x[b].q[g][2*k+1]+16*i));
                }
            }
            for (int k=0;k<4;++k) dots[k]=vmlaq_s32(dots[k],products[k],scales);
        }
        for (int r=0;r<2;++r) {
            auto p=r?other:w;
            float d=neon::scale(p+(Four?0:208));
            for (int i=0;i<2;++i) {
                auto a=dots[2*i],c=dots[2*i+1];
                auto v=r?vcombine_s32(vget_high_s32(a),vget_high_s32(c))
                        :vcombine_s32(vget_low_s32(a),vget_low_s32(c));
                auto scale=vld1q_f32(x[b].scale+4*i);
                auto acc=sums[r][i];
                if constexpr (Four)
                    acc=vfmsq_f32(acc,vmulq_n_f32(scale,neon::scale(p+2)),vcvtq_f32_s32(correction[r][i]));
                sums[r][i]=vfmaq_f32(acc,vmulq_n_f32(scale,d),vcvtq_f32_s32(v));
            }
        }
    }
    for (int r=0;r<(pair?2:1);++r)
        for (std::size_t k=0;k<8;++k)
            out[k*rows+std::size_t(r)]=sums[r][k/4][k%4]+(bias?bias[r]:0.f);
}
