#include <metal_stdlib>
using namespace metal;

// Only matrix inputs are narrowed. Residuals, softmax and the running
// accumulators remain float. The default path uses the original FP32 MMA.
#if defined(SLIE_FP16)
using Operand=half;
#elif defined(SLIE_BF16)
using Operand=bfloat;
#else
using Operand=float;
#endif
using Fragment=simdgroup_matrix<Operand,8,8>;
template<typename T>
inline Fragment narrow(simdgroup_matrix<T,8,8> x) {
    Fragment y;
    for (uint i=0;i<2;++i) y.thread_elements()[i]=Operand(float(x.thread_elements()[i]));
    return y;
}
inline void mma(thread simdgroup_float8x8& sum,simdgroup_float8x8 a,simdgroup_float8x8 b) {
    simdgroup_multiply_accumulate(sum,narrow(a),narrow(b),sum);
}

// Byte loads keep each format compatible with unaligned GGUF block strides.
inline float fp16(device const uchar* p) {
    return float(as_type<half>(ushort(p[0] | (uint(p[1])<<8))));
}

inline float weight(device const uchar* p, uint j, uint kind) {
    if (kind==0) return reinterpret_cast<device const float*>(p)[j];
    if (kind==1) return fp16(p+2*j);
    if (kind==30) return as_type<float>(uint(reinterpret_cast<device const ushort*>(p)[j])<<16);
    if (kind==8) {
        p+=(j/32)*34;
        return fp16(p)*float(as_type<char>(p[2+j%32]));
    }
    if (kind==6) {
        p+=(j/32)*22;
        uint i=j%32;
        uint high=(p[2+i/8]>>(i%8))&1;
        uint low=(p[6+i%16]>>(4*(i/16)))&15;
        return fp16(p)*float(int(low+16*high)-16);
    }
    uint i=j%256;
    if (kind==12) {
        p+=(j/256)*144;
        uint group=i/32;
        device const uchar* s=p+4;
        uint d=group<4 ? s[group]&63 : (s[group+4]&15)|((s[group-4]>>6)<<4);
        uint m=group<4 ? s[group+4]&63 : (s[group+4]>>4)|((s[group]>>6)<<4);
        uint q=(p[16+(group/2)*32+i%32]>>(4*(group%2)))&15;
        return fp16(p)*float(d*q)-fp16(p+2)*float(m);
    }
    p+=(j/256)*210;
    uint g=(i/32)%4;
    int l=(p[(i/128)*64+i%64]>>(4*(g/2)))&15;
    int h=(p[128+(i/128)*32+i%32]>>(2*g))&3;
    return fp16(p+208)*float(as_type<char>(p[192+i/16]))*float(l+16*h-32);
}

struct Matrix { uint width, rows, stride, kind, bias, residual, tokens; };
kernel void product(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                    device float* out [[buffer(2)]], device const float* bias [[buffer(3)]],
                    constant Matrix& m [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    uint row=group.x;
    uint index=group.y*m.rows+row;
    w+=size_t(row)*m.stride;
    x+=group.y*m.width;
    float acc=0;
    for (uint i=lane;i<m.width;i+=32) acc=fma(weight(w,i,m.kind),x[i],acc);
    float sum=simd_sum(acc);
    if (lane==0) out[index]=sum+(m.bias ? bias[row] : 0.f)+(m.residual ? out[index] : 0.f);
}

// Each lane visits the same columns for every projection width.
template<uint R>
inline void prefill_rows(device const uchar* w,device const float* x,device float* out,
                         device const float* bias,constant Matrix& m,uint2 group,uint lane) {
    const uint row=group.x, start=group.y*R;
    w+=size_t(row)*m.stride;
    float accum[R]={};
    // Clamp reads in the last group to an initialized row and discard the extra results.
    for (uint i=lane;i<m.width;i+=32) {
        float v=weight(w,i,m.kind);
        #pragma unroll
        for (uint t=0;t<R;++t) {
            uint token=min(start+t,m.tokens-1);
            accum[t]=fma(v,x[token*m.width+i],accum[t]);
        }
    }
    #pragma unroll
    for (uint t=0;t<R;++t) {
        float sum=simd_sum(accum[t]);
        if (lane==0 && start+t<m.tokens) {
            uint index=(start+t)*m.rows+row;
            out[index]=sum+(m.bias ? bias[row] : 0.f)+(m.residual ? out[index] : 0.f);
        }
    }
}

kernel void lookup(device const uchar* w [[buffer(0)]], device const uint* ids [[buffer(1)]],
                   device float* out [[buffer(2)]], constant Matrix& m [[buffer(3)]],
                   uint2 id [[thread_position_in_grid]]) {
    out[id.y*m.width+id.x]=weight(w+size_t(ids[id.y])*m.stride,id.x,m.kind);
}

struct Norm { uint width; float epsilon; };
kernel void rms(device const float* x [[buffer(0)]], device const float* scale [[buffer(1)]],
                device float* out [[buffer(2)]], constant Norm& n [[buffer(3)]],
                uint row [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint offset=row*n.width;
    float squares=0;
    for(uint j=lane;j<n.width;j+=32) squares=fma(x[offset+j],x[offset+j],squares);
    float inv=rsqrt(simd_sum(squares)/float(n.width)+n.epsilon);
    for(uint j=lane;j<n.width;j+=32) out[offset+j]=x[offset+j]*inv*scale[j];
}

// Only the final hidden row of each prompt needs a vocabulary projection.
kernel void rms_last(device const float* x [[buffer(0)]], device const float* scale [[buffer(1)]],
                     device float* out [[buffer(2)]], constant Norm& n [[buffer(3)]],
                     constant uint* last [[buffer(4)]], uint row [[threadgroup_position_in_grid]],
                     uint lane [[thread_index_in_simdgroup]]) {
    uint src=last[row]*n.width;
    float squares=0;
    for(uint j=lane;j<n.width;j+=32) squares=fma(x[src+j],x[src+j],squares);
    float inv=rsqrt(simd_sum(squares)/float(n.width)+n.epsilon);
    for(uint j=lane;j<n.width;j+=32) out[row*n.width+j]=x[src+j]*inv*scale[j];
}

kernel void swiglu(device float* gate [[buffer(0)]],device const float* up [[buffer(1)]],
                   uint i [[thread_position_in_grid]]) {
    float z=gate[i];
    gate[i]=(z/(1.f+exp(-z)))*up[i];
}

// A SIMD group owns a head. Page length stays 64 regardless of head width.
#ifdef SLIE_LLAMA_WIDTH
#define SLIE_HEAD_WIDTH SLIE_LLAMA_WIDTH
#else
#define SLIE_HEAD_WIDTH 64
#endif
struct Attention { uint heads, kvHeads, start; float base; uint storage; };
kernel void rotary(device float* x [[buffer(0)]], constant Attention& a [[buffer(1)]],
                   uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint width=SLIE_HEAD_WIDTH;
#ifdef SLIE_LLAMA_WIDTH
    if (lane>=width/2) return;
    uint i=(group.y*a.heads+group.x)*width+2*lane;
    constexpr uint stride=1;
#else
    uint i=(group.y*a.heads+group.x)*width+lane;
    constexpr uint stride=width/2;
#endif
    float angle=float(a.start+group.y)*pow(a.base,-float(lane)/float(width/2));
    float c=cos(angle),s=sin(angle);
    float u=x[i],v=x[i+stride];
    x[i]=u*c-v*s;
    x[i+stride]=v*c+u*s;
}

// E4M3FN uses one byte per coordinate. Propagate invalid values through
// the reserved NaN code so the host rejects nonfinite logits.
inline uchar kv_e4m3fn(float x) {
    uint bits=as_type<uint>(x);
    uint sign=(bits>>24)&128u;
    uint mag=bits&0x7fffffffu;
    if (mag>as_type<uint>(448.f)) return uchar(127);
    uint exponent=mag>>23;
    if (exponent<117u) return uchar(sign);
    uint shift=exponent<121u ? 141u-exponent : 20u;
    uint significand=exponent<121u ? ((mag&0x7fffffu)|0x800000u) : mag-(120u<<23);
    uint bias=(1u<<(shift-1u))-1u+((significand>>shift)&1u);
    return uchar(sign|((significand+bias)>>shift));
}

// Storage tags 0/1 are FP32/BF16. Each INT8 block (2) stores one
// FP32 scale + 32 signed bytes. INT4 (3) stores a scale + 16 biased nibbles.
// Every SIMD group handles a full aligned set of 32 components.
inline void kv_store(device uchar* dst,uint i,float value,uint storage) {
    if (storage==4) dst[i]=kv_e4m3fn(value);
    else if (storage>=2) {
        uint lane=i&31u;
        bool packed=storage==3;
        float magnitude=isfinite(value) ? abs(value) : INFINITY;
        float peak;
        if (packed) {
            float low=simd_max(lane<16 ? magnitude : 0.f);
            float high=simd_max(lane>=16 ? magnitude : 0.f);
            peak=lane<16 ? low : high;
        } else peak=simd_max(magnitude);
        float limit=packed ? 7.f : 127.f;
        float scale=peak/limit;
        int code=scale>0.f && isfinite(scale) ? int(clamp(round(value/scale),-limit,limit)) : 0;
        uint index=packed ? i&15u : lane;
        device uchar* block=dst+(packed ? size_t(i>>4)*12 : size_t(i>>5)*36);
        if (!index) *reinterpret_cast<device float*>(block)=scale;
        if (packed) {
            uint bits=uint(code+7);
            uint adjacent=simd_shuffle_xor(bits,ushort(1));
            if (!(index&1)) block[4+(index>>1)]=uchar(bits|(adjacent<<4));
        } else reinterpret_cast<device char*>(block+4)[index]=char(code);
    } else if (storage==1) {
        uint bits=as_type<uint>(value);
        uint rounded=(bits+0x7fffu+((bits>>16)&1u))>>16;
        reinterpret_cast<device ushort*>(dst)[i]=isfinite(value) ? ushort(rounded) : ushort(0x7fc0);
    } else reinterpret_cast<device float*>(dst)[i]=value;
}

inline float kv_read(device const uchar* src,uint i,uint storage) {
    if (storage==4) {
        uint code=src[i],mag=code&127u;
        uint sign=(code&128u)<<24;
        uint bits=mag<8u ? as_type<uint>(float(mag)/512.f) : (mag+(120u<<3))<<20;
        return as_type<float>(sign|(mag==127u ? 0x7fc00000u : bits));
    }
    if (storage==3) {
        device const uchar* block=src+size_t(i>>4)*12;
        int code=int((block[4+((i&15u)>>1)]>>(4*(i&1u)))&15u)-7;
        return float(code)*(*reinterpret_cast<device const float*>(block));
    }
    if (storage==2) {
        device const uchar* block=src+size_t(i>>5)*36;
        int code=reinterpret_cast<device const char*>(block+4)[i&31u];
        return float(code)*(*reinterpret_cast<device const float*>(block));
    }
    if (storage==1) return as_type<float>(uint(reinterpret_cast<device const ushort*>(src)[i])<<16);
    return reinterpret_cast<device const float*>(src)[i];
}

// A descriptor records the absolute position, session page table offset and
// stripe count of the corresponding private prompt dispatch.
kernel void decode_store(device float* q [[buffer(0)]], device const float* k [[buffer(1)]],
                         device const float* v [[buffer(2)]], device uchar* keys [[buffer(3)]],
                         device uchar* values [[buffer(4)]], device const uint* pages [[buffer(5)]],
                         constant Attention& a [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    bool batch=a.start==0xffffffffu;
    uint pos=batch ? pages[3*group.y] : a.start+group.y;
    uint base=batch ? pages[3*group.y+1] : 0u;
    constexpr uint width=SLIE_HEAD_WIDTH;
#ifdef SLIE_LLAMA_WIDTH
    if (lane>=width/2) return;
    uint coord=2*lane;
    constexpr uint stride=1;
#else
    uint coord=lane;
    constexpr uint stride=width/2;
#endif
    float angle=float(pos)*pow(a.base,-float(lane)/float(width/2));
    float c=cos(angle),s=sin(angle);
    uint i=(group.y*a.heads+group.x)*width+coord;
    float u=q[i],w=q[i+stride];
    q[i]=u*c-w*s;
    q[i+stride]=w*c+u*s;
    if (group.x>=a.kvHeads) return;
    uint slot=pages[base+(pos>>6)]+(pos&63u);
    uint dst=(slot*a.kvHeads+group.x)*width+coord;
    uint src=(group.y*a.kvHeads+group.x)*width+coord;
    kv_store(keys,dst,k[src]*c-k[src+stride]*s,a.storage);
    kv_store(keys,dst+stride,k[src+stride]*c+k[src]*s,a.storage);
    kv_store(values,dst,v[src],a.storage);
    kv_store(values,dst+stride,v[src+stride],a.storage);
}

// Each SIMD group computes online softmax for a disjoint history stripe.
// Combine the local maxima, denominators and weighted sums in a common scale.
kernel void causal(device const float* query [[buffer(0)]], device const uchar* keys [[buffer(1)]],
                   device const uchar* values [[buffer(2)]], device float* mixed [[buffer(3)]],
                   constant Attention& a [[buffer(4)]], device const uint* pages [[buffer(5)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]], uint stripe [[simdgroup_index_in_threadgroup]],
                   uint stripes [[simdgroups_per_threadgroup]]) {
    constexpr uint width=SLIE_HEAD_WIDTH, halfWidth=width/2;
    // Unused lanes must still participate in SIMD reductions and barriers.
    uint coord=min(lane,halfWidth-1);
    uint i=(group.y*a.heads+group.x)*width+coord;
    uint kv=group.x/(a.heads/a.kvHeads);
    float2 q=lane<halfWidth ? float2(query[i],query[i+halfWidth]) : float2(0);
    float peak=-INFINITY, total=0;
    float2 sum=0;
    bool batch=a.start==0xffffffffu;
    uint pos=batch ? pages[group.y*3] : a.start+group.y;
    uint base=batch ? pages[group.y*3+1] : 0u;
    // Keep the same reduction order as a standalone dispatch, even with unequal histories.
    // Multi-page solo projections still reduce each 64-row chunk in its original order.
    uint active=min(stripes,batch ? pages[group.y*3+2] : (a.start+(group.y/64+1)*64+31)/32);
    for(uint t=stripe;t<=pos && stripe<active;t+=active) {
        uint slot=pages[base+(t>>6)]+(t&63u);
        uint j=(slot*a.kvHeads+kv)*width+coord;
        float score=simd_sum(dot(q,float2(kv_read(keys,j,a.storage),kv_read(keys,j+halfWidth,a.storage))))*(1.f/sqrt(float(width)));
        float next=max(peak,score);
        float decay=exp(peak-next),p=exp(score-next);
        total=total*decay+p;
        sum=sum*decay+p*float2(kv_read(values,j,a.storage),kv_read(values,j+halfWidth,a.storage));
        peak=next;
    }
    threadgroup float2 weights[16];
    threadgroup float2 partial[16*32];
    if (stripes>1) {
        if (lane==0) weights[stripe]=float2(peak,total);
        partial[stripe*32+lane]=sum;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (stripe!=0) return;
        for (uint s=1;s<active;++s) peak=max(peak,weights[s].x);
        total=0;
        sum=0;
        for (uint s=0;s<active;++s) {
            float rescale=exp(weights[s].x-peak);
            total+=rescale*weights[s].y;
            sum+=rescale*partial[s*32+lane];
        }
    }
    if (lane>=halfWidth) return;
    mixed[i]=sum.x/total;
    mixed[i+halfWidth]=sum.y/total;
}

// Preserve stripe order while reusing each page-table lookup for four KV rows.
template<uint storage>
inline void grouped_row(device const uchar* keys,device const uchar* values,uint j,
                        thread const float2* q,thread float2* sum,thread float* peak,thread float* total) {
    float2 key=float2(kv_read(keys,j,storage),kv_read(keys,j+32,storage));
    float2 value=float2(kv_read(values,j,storage),kv_read(values,j+32,storage));
    #pragma unroll
    for(uint h=0;h<4;++h) {
        float score=simd_sum(dot(q[h],key))*0.125f;
        float next=max(peak[h],score);
        float decay=exp(peak[h]-next),p=exp(score-next);
        total[h]=total[h]*decay+p;
        sum[h]=sum[h]*decay+p*value;
        peak[h]=next;
    }
}

template<uint storage>
inline void grouped_history(device const uchar* keys,device const uchar* values,device const uint* pages,
                            uint kvHeads,uint kv,uint lane,uint stripe,uint active,uint pos,
                            thread const float2* q,thread float2* sum,thread float* peak,thread float* total) {
    uint t=stripe;
    if (active==16) {
        for (;t+48<=pos;t+=64) {
            uint start=((pages[t>>6]+stripe)*kvHeads+kv)*64+lane;
            #pragma unroll
            for (uint r=0;r<4;++r)
                grouped_row<storage>(keys,values,start+r*16*kvHeads*64,q,sum,peak,total);
        }
    }
    for (;t<=pos && stripe<active;t+=active) {
        uint slot=pages[t>>6]+(t&63u);
        grouped_row<storage>(keys,values,(slot*kvHeads+kv)*64+lane,q,sum,peak,total);
    }
}

// Four adjacent query heads share each load and unpack of a 64-wide KV head.
// Keep the original stripe partition and summation order for each query.
kernel void causal_grouped(device const float* query [[buffer(0)]], device const uchar* keys [[buffer(1)]],
                   device const uchar* values [[buffer(2)]], device float* mixed [[buffer(3)]],
                   constant Attention& a [[buffer(4)]], device const uint* pages [[buffer(5)]],
                   uint2 group [[threadgroup_position_in_grid]],
                   uint lane [[thread_index_in_simdgroup]], uint stripe [[simdgroup_index_in_threadgroup]],
                   uint stripes [[simdgroups_per_threadgroup]]) {
    uint ratio=a.heads/a.kvHeads;
    uint groups=(ratio+3)/4;
    uint kv=group.x/groups;
    uint offset=(group.x%groups)*4;
    uint count=min(4u,ratio-offset);
    uint i=(group.y*a.heads+kv*ratio+offset)*64+lane;
    float2 q[4],sum[4];
    float peak[4],total[4];
    #pragma unroll
    for(uint h=0;h<4;++h) {
        uint at=i+64*min(h,count-1);
        q[h]=float2(query[at],query[at+32]);
        peak[h]=-INFINITY;
        total[h]=0;
        sum[h]=0;
    }
    bool batch=a.start==0xffffffffu;
    uint pos=batch ? pages[group.y*3] : a.start+group.y;
    uint base=batch ? pages[group.y*3+1] : 0u;
    // Multi-page solo projections still reduce each 64-row chunk in its original order.
    uint active=min(stripes,batch ? pages[group.y*3+2] : (a.start+(group.y/64+1)*64+31)/32);
    switch (a.storage) {
        case 0: grouped_history<0>(keys,values,pages+base,a.kvHeads,kv,lane,stripe,active,pos,q,sum,peak,total); break;
        case 1: grouped_history<1>(keys,values,pages+base,a.kvHeads,kv,lane,stripe,active,pos,q,sum,peak,total); break;
        case 2: grouped_history<2>(keys,values,pages+base,a.kvHeads,kv,lane,stripe,active,pos,q,sum,peak,total); break;
        case 3: grouped_history<3>(keys,values,pages+base,a.kvHeads,kv,lane,stripe,active,pos,q,sum,peak,total); break;
        case 4: grouped_history<4>(keys,values,pages+base,a.kvHeads,kv,lane,stripe,active,pos,q,sum,peak,total); break;
    }
    threadgroup float2 weights[4*16];
    threadgroup float2 partial[4*16*32];
    #pragma unroll
    for(uint h=0;h<4;++h) {
        uint at=h*16+stripe;
        if (lane==0) weights[at]=float2(peak[h],total[h]);
        partial[at*32+lane]=sum[h];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (stripe>=count) return;
    // Each of the first four SIMD groups combines one head.
    uint start=stripe*16;
    float highest=weights[start].x;
    for(uint s=1;s<active;++s) highest=max(highest,weights[start+s].x);
    float denominator=0;
    float2 mixed_sum=0;
    for(uint s=0;s<active;++s) {
        float rescale=exp(weights[start+s].x-highest);
        denominator+=rescale*weights[start+s].y;
        mixed_sum+=rescale*partial[(start+s)*32+lane];
    }
    mixed[i+64*stripe]=mixed_sum.x/denominator;
    mixed[i+64*stripe+32]=mixed_sum.y/denominator;
}

// Four lanes share one 32-value block. Each lane handles four low and four
// high nibbles of Q5_0, or two four-byte groups from Q8_0.
template<uint R>
inline void compact_rows(device const uchar* w, device const float* x, device float* out,
                         device const float* bias, constant Matrix& m, uint2 group, uint lane) {
    uint row=group.x, start=group.y*R;
    w+=size_t(row)*m.stride;
    device const float4* values=reinterpret_cast<device const float4*>(x);
    uint sub=lane%4;
    float acc[R]={};
    if (m.kind==6) {
        for (uint block=lane/4;block<m.width/32;block+=8) {
            device const uchar* p=w+block*22;
            uint q=sub*4;
            uchar4 bytes=uchar4(p[6+q],p[7+q],p[8+q],p[9+q]);
            uint lo=p[2+sub/2]>>(4*(sub%2));
            uint hi=p[4+sub/2]>>(4*(sub%2));
            uint4 shifts=uint4(0,1,2,3);
            float4 a=float4(bytes&15)+float4((uint4(lo)>>shifts)&1)*16.f-16.f;
            float4 b=float4(bytes>>4)+float4((uint4(hi)>>shifts)&1)*16.f-16.f;
            #pragma unroll
            for (uint t=0;t<R;++t) {
                uint base=min(start+t,m.tokens-1)*(m.width/4)+block*8+sub;
                float z=dot(a,values[base])+dot(b,values[base+4]);
                acc[t]=fma(z,fp16(p),acc[t]);
            }
        }
    } else {
        for (uint block=lane/4;block<m.width/32;block+=8) {
            device const uchar* p=w+block*34;
            device const char* s=reinterpret_cast<device const char*>(p+2+sub*4);
            float4 a=float4(s[0],s[1],s[2],s[3]);
            float4 b=float4(s[16],s[17],s[18],s[19]);
            #pragma unroll
            for (uint t=0;t<R;++t) {
                uint base=min(start+t,m.tokens-1)*(m.width/4)+block*8+sub;
                float z=dot(a,values[base])+dot(b,values[base+4]);
                acc[t]=fma(z,fp16(p),acc[t]);
            }
        }
    }
    #pragma unroll
    for (uint t=0;t<R;++t) {
        float sum=simd_sum(acc[t]);
        if (lane==0 && start+t<m.tokens) {
            uint index=(start+t)*m.rows+row;
            out[index]=sum+(m.bias ? bias[row] : 0.f)+(m.residual ? out[index] : 0.f);
        }
    }
}

kernel void compact_product(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                    device float* out [[buffer(2)]], device const float* bias [[buffer(3)]],
                    constant Matrix& m [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                    uint lane [[thread_index_in_simdgroup]]) {
    compact_rows<1>(w,x,out,bias,m,group,lane);
}

// Short projections specialize the number of rows sharing each weight.
#define SLIE_ROWS(NAME, FUNCTION, R) \
kernel void NAME(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]], \
                 device float* out [[buffer(2)]], device const float* bias [[buffer(3)]], \
                 constant Matrix& m [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]], \
                 uint lane [[thread_index_in_simdgroup]]) { \
    FUNCTION<R>(w,x,out,bias,m,group,lane); \
}
SLIE_ROWS(compact_batch, compact_rows, 8)
SLIE_ROWS(prefill_product, prefill_rows, 8)
SLIE_ROWS(compact_4, compact_rows, 4)
SLIE_ROWS(prefill_4, prefill_rows, 4)
SLIE_ROWS(compact_6, compact_rows, 6)
SLIE_ROWS(prefill_6, prefill_rows, 6)
SLIE_ROWS(compact_10, compact_rows, 10)
SLIE_ROWS(prefill_10, prefill_rows, 10)
SLIE_ROWS(compact_12, compact_rows, 12)
SLIE_ROWS(prefill_12, prefill_rows, 12)
#ifdef SLIE_METAL_WIDE_SCALAR
SLIE_ROWS(prefill_14, prefill_rows, 14)
SLIE_ROWS(prefill_16, prefill_rows, 16)
#endif
#undef SLIE_ROWS

// One lane per 32-wide subgroup column, processing eight groups at a time.
kernel void k_product(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                      device float* out [[buffer(2)]], device const float* bias [[buffer(3)]],
                      constant Matrix& m [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]]) {
    uint row=group.x, index=group.y*m.rows+row;
    w+=size_t(row)*m.stride;
    x+=group.y*m.width;
    float acc=0;
    for (uint j=0;j<m.width;j+=256) {
        if (m.kind==12) {
            device const uchar* p=w+(j/256)*144;
            device const uchar* s=p+4;
            float d=fp16(p), offset=fp16(p+2);
            #pragma unroll
            for (uint g=0;g<8;++g) {
                uint scale=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
                uint minimum=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
                uint q=(p[16+lane+(g/2)*32]>>(4*(g%2)))&15;
                acc=fma(d*float(scale*q)-offset*float(minimum),x[j+32*g+lane],acc);
            }
        } else {
            device const uchar* p=w+(j/256)*210;
            float d=fp16(p+208);
            #pragma unroll
            for (uint g=0;g<8;++g) {
                uint hi=(p[128+lane+(g/4)*32]>>(2*(g%4)))&3;
                uint lo=(p[lane+(g/4)*64+(g%2)*32]>>(4*((g/2)%2)))&15;
                float scale=float(as_type<char>(p[192+2*g+lane/16]));
                acc=fma(d*scale*float(int(lo+hi*16)-32),x[j+32*g+lane],acc);
            }
        }
    }
    float sum=simd_sum(acc);
    if (lane==0) out[index]=sum+(m.bias ? bias[row] : 0.f)+(m.residual ? out[index] : 0.f);
}

// One lane expands four pairs from one Q5_0 block into a shared row.
inline void expand_q5_pairs(device const uchar* p,uint col,float d,uint lo,uint hi,
                            threadgroup float* dst) {
    #pragma unroll
    for (uint u=0;u<4;++u) {
        uint q=p[6+col+u];
        dst[col+u]=d*float(int((q&15)+16*((lo>>u)&1))-16);
        dst[col+u+16]=d*float(int((q>>4)+16*((hi>>u)&1))-16);
    }
}

// K block and row strides are even, including Q6_K's 210-byte stride.
// Load adjacent byte pairs without assuming four-byte alignment.
inline ushort quant_pair(device const uchar* ptr) {
    return *reinterpret_cast<device const ushort*>(ptr);
}

template<typename T>
inline void expand_k_row(device const uchar* base,uint kind,uint k,uint col,threadgroup T* dst) {
    uint g=(k/32)%8;
    if (kind==12) {
        device const uchar* p=base+(k/256)*144;
        device const uchar* s=p+4;
        uint scale=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
        uint minimum=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
        float d=fp16(p), offset=fp16(p+2)*float(minimum);
        #pragma unroll
        for (uint u=0;u<8;u+=2) {
            uint q=(quant_pair(p+16+(g/2)*32+col+u)>>(4*(g%2)))&0x0f0f;
            dst[u]=T(d*float(scale*(q&15))-offset);
            dst[u+1]=T(d*float(scale*(q>>8))-offset);
        }
    } else {
        device const uchar* p=base+(k/256)*210;
        float scale=fp16(p+208)*float(as_type<char>(p[192+2*g+col/16]));
        #pragma unroll
        for (uint u=0;u<8;u+=2) {
            uint hi=(quant_pair(p+128+(g/4)*32+col+u)>>(2*(g%4)))&0x0303;
            uint lo=(quant_pair(p+(g/4)*64+(g%2)*32+col+u)>>(4*((g/2)%2)))&0x0f0f;
            uint pair=lo|(hi<<4);
            dst[u]=T(scale*float(int(pair&63)-32));
            dst[u+1]=T(scale*float(int(pair>>8)-32));
        }
    }
}

// Each SIMD group unpacks eight 32-value weight rows. R controls
// how many 8x8 output blocks consume that same tile.
template<uint R, bool Q5=false, bool KBlock=false, bool Direct=false>
inline void tile_rows(device const uchar* w,device const float* x,device float* out,
                      device const float* bias,constant Matrix& m,uint2 group,uint lane,
                      threadgroup float* weights,threadgroup float* result) {
    uint row=group.x*8, token=group.y*R*8;
    // Shift the last 8-row load back into initialized input and map the
    // partial output rows back to their corresponding matrix lanes.
    simdgroup_float8x8 sums[R];
    #pragma unroll
    for(uint t=0;t<R;++t) sums[t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    for (uint k=0;k<m.width;k+=32) {
        if (Q5) {
            // Four lanes split a 22-byte block. Each reads four packed pairs.
            uint r=lane/4, col=4*(lane%4);
            device const uchar* p=w+size_t(row+r)*m.stride+(k/32)*22;
            float d=fp16(p);
            uint lo=p[2+col/8]>>(col%8), hi=p[4+col/8]>>(col%8);
            if (Direct) {
                // Blocks have a 22-byte stride. Byte loads avoid requiring
                // four-byte alignment on alternate blocks.
                uint4 q=uint4(p[6+col],p[7+col],p[8+col],p[9+col]);
                uint4 shift=uint4(0,1,2,3);
                int4 l=int4((q&15u)|(((uint4(lo)>>shift)&1u)<<4))-16;
                int4 h=int4((q>>4)|(((uint4(hi)>>shift)&1u)<<4))-16;
                for (uint u=0;u<4;++u) {
                    weights[32*r+col+u]=d*float(l[u]);
                    weights[32*r+col+u+16]=d*float(h[u]);
                }
            } else expand_q5_pairs(p,col,d,lo,hi,weights+32*r);
        } else if (KBlock) {
            uint r=lane/4, col=8*(lane%4);
            expand_k_row(w+size_t(row+r)*m.stride,m.kind,k,col,weights+32*r+col);
        } else {
            #pragma unroll
            for (uint i=0;i<8;++i)
                weights[32*i+lane]=weight(w+size_t(row+i)*m.stride,k+lane,m.kind);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j=0;j<32;j+=8) {
            simdgroup_float8x8 a,b;

            simdgroup_load(b,weights+j,32,ulong2(0),true);
            #pragma unroll
            for (uint t=0;t<R;++t) {
                uint pos=Direct ? token+t*8 : min(token+t*8,m.tokens-8);
                simdgroup_load(a,x+pos*m.width+k+j,m.width);
                mma(sums[t],a,b);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (Direct) {
        #pragma unroll
        for(uint t=0;t<R;++t)
            simdgroup_store(sums[t],out+(token+t*8)*m.rows+row,m.rows);
        return;
    }
    #pragma unroll
    for(uint t=0;t<R;++t) simdgroup_store(sums[t],result+64*t,8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint j=lane;j<64*R;j+=32) {
        uint pos=token+j/8;
        if (pos>=m.tokens) continue;
        uint i=pos*m.rows+row+j%8;
        uint start=token+(j/64)*8;
        uint shift=start-min(start,m.tokens-8);
        out[i]=result[j+8*shift]+(m.bias?bias[row+j%8]:0.f)+(m.residual?out[i]:0.f);
    }
}

kernel void tile_product(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                         device float* out [[buffer(2)]], device const float* bias [[buffer(3)]],
                         constant Matrix& m [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float weights[256];
    threadgroup float result[256];
    tile_rows<4>(w,x,out,bias,m,group,lane,weights,result);
}

kernel void tile_product64(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                         device float* out [[buffer(2)]], device const float* bias [[buffer(3)]],
                         constant Matrix& m [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float weights[256];
    threadgroup float result[512];
    tile_rows<8>(w,x,out,bias,m,group,lane,weights,result);
}

kernel void q5_tile_product(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                         device float* out [[buffer(2)]], device const float* bias [[buffer(3)]],
                         constant Matrix& m [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float weights[256];
    threadgroup float result[256];
    tile_rows<4,true>(w,x,out,bias,m,group,lane,weights,result);
}

kernel void q5_tile_product64(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                         device float* out [[buffer(2)]], device const float* bias [[buffer(3)]],
                         constant Matrix& m [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float weights[256];
    threadgroup float result[512];
    tile_rows<8,true>(w,x,out,bias,m,group,lane,weights,result);
}

// Full Q5_0 tiles only, without bias, residual or a partial final tile.
kernel void q5_direct64(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                        device float* out [[buffer(2)]], device const float* bias [[buffer(3)]],
                        constant Matrix& m [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                        uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float weights[256];
    tile_rows<8,true,false,true>(w,x,out,bias,m,group,lane,weights,weights);
}

kernel void k_tile_product(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                         device float* out [[buffer(2)]], device const float* bias [[buffer(3)]],
                         constant Matrix& m [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float weights[256];
    threadgroup float result[256];
    tile_rows<4,false,true>(w,x,out,bias,m,group,lane,weights,result);
}

kernel void k_tile_product64(device const uchar* w [[buffer(0)]], device const float* x [[buffer(1)]],
                         device float* out [[buffer(2)]], device const float* bias [[buffer(3)]],
                         constant Matrix& m [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float weights[256];
    threadgroup float result[512];
    tile_rows<8,false,true>(w,x,out,bias,m,group,lane,weights,result);
}

// Gather only the rows pinned to this adapter. Hidden states and base logits
// are compacted in request order for a batch. A single prefill uses its last row.
struct AdapterShape { uint hidden, vocab, rank, last; float scale; uint positive, component; float minimum; };
kernel void adapter_project(device const float* x [[buffer(0)]], device const float* a [[buffer(1)]],
                            device float* z [[buffer(2)]], constant AdapterShape& shape [[buffer(3)]],
                            constant uint* rows [[buffer(4)]], uint2 group [[threadgroup_position_in_grid]],
                            uint lane [[thread_index_in_simdgroup]]) {
    uint src=(shape.last+rows[group.y])*shape.hidden;
    float sum=0;
    for (uint j=lane;j<shape.hidden;j+=32)
        sum=fma(a[group.x*shape.hidden+j],x[src+j],sum);
    float dot=simd_sum(sum);
    float threshold=group.x==shape.component ? shape.minimum : 0.f;
    if (!lane) z[group.y*shape.rank+group.x]=(shape.positive && dot<threshold) ? 0.f : dot;
}

// One SIMD group per request, using the unmodified final residual.
// The host limits final-down adapters to 32 components.
kernel void adapter_filter(device const float* residual [[buffer(0)]],
                           device const float* minimum [[buffer(1)]],
                           device float* z [[buffer(2)]], constant AdapterShape& shape [[buffer(3)]],
                           constant uint* rows [[buffer(4)]], constant float& epsilon [[buffer(5)]],
                           constant uint& paired [[buffer(6)]], uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    uint offset=rows[group.y]*shape.vocab;
    float squares=0;
    for (uint i=lane;i<shape.vocab;i+=32) {
        float x=residual[offset+i];
        squares=fma(x,x,squares);
    }
    float rms=sqrt(simd_sum(squares)/float(shape.vocab)+epsilon);
    uint width=paired ? shape.rank/2 : shape.rank;
    if (lane>=width) return;
    uint j=group.y*shape.rank+lane;
    bool active=z[j]>=minimum[lane]*rms;
    if (paired) {
        // A single lane owns both entries. No inter-lane read/write race.
        active=active && z[j]<=minimum[shape.rank+lane]*rms &&
            z[j+width]>=minimum[lane+width]*rms &&
            z[j+width]<=minimum[shape.rank+lane+width]*rms;
        if (!active) z[j+width]=0.f;
    }
    if (!active) z[j]=0.f;
}

kernel void adapter_add(device const float* z [[buffer(0)]], device const float* b [[buffer(1)]],
                        device float* scores [[buffer(2)]], constant AdapterShape& shape [[buffer(3)]],
                        constant uint* rows [[buffer(4)]], uint2 id [[thread_position_in_grid]]) {
    if (id.x>=shape.vocab) return;
    float delta=0;
    for (uint j=0;j<shape.rank;++j)
        delta=fma(b[id.x*shape.rank+j],z[id.y*shape.rank+j],delta);
    scores[rows[id.y]*shape.vocab+id.x]+=shape.scale*delta;
}

// Each SIMD group computes 16 channels by 32 tokens. Two groups can
// share one expansion across 64 tokens. Paired rows put both RoPE
// components in the same group so no intermediate Q/K write is needed.
template<uint S,bool Residual,bool Paired=false,bool Local=false>
inline void full_tile(device const uchar* w,device const float* x,device float* out,
                      Matrix m,uint2 group,uint lane,uint simd,threadgroup float* outputTile) {
    // Dequantize once into native matrix operands. After the last barrier
    // the same storage holds the FP32 output for the fused epilogue.
    auto weights=reinterpret_cast<threadgroup Operand*>(outputTile);
    constexpr uint C=2,T=4;

    uint row=Paired ? group.x : group.x*8*C,token=(group.y*S+simd)*8*T;
    simdgroup_float8x8 sums[T][C];
    #pragma unroll
    for (uint t=0;t<T;++t) {
        #pragma unroll
        for (uint c=0;c<C;++c) sums[t][c]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    for (uint k=0;k<m.width;k+=32) {
        for (uint i=lane+32*simd;i<64;i+=32*S) {
            uint r=i/4;
            uint channel=row+r+(Paired && r>=8 ? 24 : 0);
            device const uchar* base=w+size_t(channel)*m.stride;
            if (Paired && m.kind==8) {
                device const uchar* p=base+(k/32)*34;
                float d=fp16(p);
                uint col=8*(i%4);
                #pragma unroll
                for (uint u=0;u<8;++u)
                    weights[32*r+col+u]=Operand(d*float(as_type<char>(p[2+col+u])));
            } else if (Residual) {
                uint col=8*(i%4);
                expand_k_row(base,m.kind,k,col,weights+32*r+col);
            } else {
                uint col=4*(i%4);
                device const uchar* p=base+(k/32)*22;
                uint lo=quant_pair(p+2)>>col,hi=quant_pair(p+4)>>col;
                // Each Q5 block starts on a two-byte boundary. Read the
                // four packed bytes as two aligned words.
                device const ushort* pairs=reinterpret_cast<device const ushort*>(p+6+col);
                uint packed=uint(pairs[0])|(uint(pairs[1])<<16);
                float scale=fp16(p);
                #pragma unroll
                for (uint u=0;u<4;++u) {
                    uint q=(packed>>(8*u))&255;
                    weights[32*r+col+u]=Operand(scale*float(int((q&15)+16*((lo>>u)&1))-16));
                    weights[32*r+col+u+16]=Operand(scale*float(int((q>>4)+16*((hi>>u)&1))-16));
                }
            }
        }
        if (S==1) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint j=0;j<32;j+=8) {
            Fragment b[C];
            #pragma unroll
            for (uint c=0;c<C;++c) simdgroup_load(b[c],weights+c*256+j,32,ulong2(0),true);
            #pragma unroll
            for (uint t=0;t<T;++t) {
                simdgroup_float8x8 a;
                simdgroup_load(a,x+(token+t*8)*m.width+k+j,m.width);
                auto input=narrow(a);
                #pragma unroll
                for (uint c=0;c<C;++c) simdgroup_multiply_accumulate(sums[t][c],input,b[c],sums[t][c]);
            }
        }
        if (S==1) simdgroup_barrier(mem_flags::mem_threadgroup);
        else threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint t=0;t<T;++t) {
        #pragma unroll
        for (uint c=0;c<C;++c) {
            if (Residual || Paired || Local) simdgroup_store(sums[t][c],outputTile+simd*512+t*128+c*8,16);
            else simdgroup_store(sums[t][c],out+(token+t*8)*m.rows+row+c*8,m.rows);
        }
    }
    if (Residual) {
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint i=lane;i<512;i+=32) {
            uint index=(token+i/16)*m.rows+row+i%16;
            out[index]=(outputTile[simd*512+i]+0.f)+out[index];
        }
    }
}
kernel void q5_full_16_32(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
                          device float* out [[buffer(2)]],constant Matrix& m [[buffer(4)]],
                          uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                          uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float weights[512];
    full_tile<1,false>(w,x,out,m,group,lane,simd,weights);
}
kernel void q5_full_16_64(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
                          device float* out [[buffer(2)]],constant Matrix& m [[buffer(4)]],
                          uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                          uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float weights[1024];
    full_tile<2,false>(w,x,out,m,group,lane,simd,weights);
}
kernel void k_full_16_64(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
                          device float* out [[buffer(2)]],constant Matrix& m [[buffer(4)]],
                          uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                          uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float weights[1024];
    full_tile<2,true>(w,x,out,m,group,lane,simd,weights);
}


// Q5_0 queries and keys, Q5_0 or Q8_0 values, FP32 KV. A group
// owns eight coordinate pairs of one head for 32 complete prompt rows.
kernel void project_qkv(device const float* x [[buffer(0)]],
                        device const uchar* qw [[buffer(1)]],device const uchar* kw [[buffer(2)]],
                        device const uchar* vw [[buffer(3)]],device const float* qb [[buffer(4)]],
                        device const float* kb [[buffer(5)]],device const float* vb [[buffer(6)]],
                        device float* q [[buffer(7)]],device float* keys [[buffer(8)]],
                        device float* values [[buffer(9)]],device const uint* pages [[buffer(10)]],
                        constant Attention& a [[buffer(11)]],constant uint& valueKind [[buffer(12)]],
                        uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    uint head=group.x/4, col=8*(group.x%4);
    bool query=head<a.heads, value=head>=a.heads+a.kvHeads;
    uint row=(head-(query ? 0 : a.heads+(value ? a.kvHeads : 0)))*64+col;
    uint width=a.heads*64, rows=query ? width : a.kvHeads*64;
    uint kind=value ? valueKind : 6;
    Matrix m{width,rows,(width/32)*(kind==8 ? 34u : 22u),kind,1,0,32};
    device const uchar* w=query ? qw : (value ? vw : kw);
    device const float* bias=query ? qb : (value ? vb : kb);
    device float* dest=query ? q : (value ? values : keys);
    threadgroup float scratch[512];
    full_tile<1,false,true>(w,x,dest,m,uint2(row,group.y),lane,0,scratch);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    bool batch=a.start==0xffffffffu;
    uint j=lane%8;
    float frequency=pow(a.base,-float(col+j)/32.f);
    for (uint t=lane/8;t<32;t+=4) {
        uint token=group.y*32+t;
        uint pos=batch ? pages[3*token] : a.start+token;
        uint base=batch ? pages[3*token+1] : 0;
        uint slot=query ? token : pages[base+pos/64]+pos%64;
        uint dst=slot*rows+row+j;
        float u=(scratch[16*t+j]+bias[row+j])+0.f;
        float v=(scratch[16*t+j+8]+bias[row+j+32])+0.f;
        if (value) {
            dest[dst]=u;
            dest[dst+32]=v;
        } else {
            float angle=float(pos)*frequency;
            float c=cos(angle),s=sin(angle);
            dest[dst]=u*c-v*s;
            dest[dst+32]=v*c+u*s;
        }
    }
}

// Unpack a whole packed byte range at once. Each lane reads both Q4
// nibbles, or all four Q6 codes that share the same high-bit byte.
template<bool Six,uint T>
inline void k_planes(device const uchar* w,device const float* x,device float* out,
                     constant Matrix& m,uint2 group,uint lane,threadgroup float* scratch) {
    constexpr uint K=Six?128:64;
    const uint row=group.x*8, token=group.y*T*8;
    simdgroup_float8x8 sums[T];
    #pragma unroll
    for (uint t=0;t<T;++t) sums[t]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    const uint r=lane/4,col=8*(lane%4);
    device const uchar* base=w+size_t(row+r)*m.stride;
    for (uint k=0;k<m.width;k+=K) {
        threadgroup float* dst=scratch+r*K+col;
        if (Six) {
            device const uchar* p=base+(k/256)*210;
            uint halfblock=(k/128)%2;
            float d=fp16(p+208);
            float scales[4];
            #pragma unroll
            for (uint a=0;a<4;++a)
                scales[a]=d*float(as_type<char>(p[192+8*halfblock+a*2+col/16]));
            #pragma unroll
            for (uint u=0;u<8;++u) {
                uint hi=p[128+halfblock*32+col+u];
                uint x0=p[halfblock*64+col+u], x1=p[halfblock*64+32+col+u];
                #pragma unroll
                for (uint a=0;a<4;++a) {
                    uint lo=(((a&1)?x1:x0)>>(4*(a/2)))&15;
                    dst[a*32+u]=scales[a]*float(int(lo+16*((hi>>(2*a))&3))-32);
                }
            }
        } else {
            device const uchar* p=base+(k/256)*144;
            device const uchar* s=p+4;
            uint pair=(k/64)%4;
            float d=fp16(p),dm=fp16(p+2);
            #pragma unroll
            for (uint a=0;a<2;++a) {
                uint g=2*pair+a;
                uint scale=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
                uint minimum=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
                #pragma unroll
                for (uint u=0;u<8;++u) {
                    uint q=(p[16+pair*32+col+u]>>(4*a))&15;
                    dst[32*a+u]=d*float(scale*q)-dm*float(minimum);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma clang loop unroll(disable)
        for (uint j=0;j<K;j+=8) {
            simdgroup_float8x8 a,b;
            simdgroup_load(b,scratch+j,K,ulong2(0),true);
            #pragma unroll
            for (uint t=0;t<T;++t) {
                simdgroup_load(a,x+(token+t*8)*m.width+k+j,m.width);
                mma(sums[t],a,b);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    #pragma unroll
    for (uint t=0;t<T;++t) simdgroup_store(sums[t],scratch+t*64,8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=lane;i<T*64;i+=32) {
        uint dest=(token+i/8)*m.rows+row+i%8;
        out[dest]=(scratch[i]+0.f)+out[dest];
    }
}

kernel void q4_planes32(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
                        device float* out [[buffer(2)]],constant Matrix& m [[buffer(4)]],
                        uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[512];
    k_planes<false,4>(w,x,out,m,group,lane,scratch);
}

kernel void q4_planes64(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
                        device float* out [[buffer(2)]],constant Matrix& m [[buffer(4)]],
                        uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[512];
    k_planes<false,8>(w,x,out,m,group,lane,scratch);
}

kernel void q6_planes32(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
                        device float* out [[buffer(2)]],constant Matrix& m [[buffer(4)]],
                        uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[1024];
    k_planes<true,4>(w,x,out,m,group,lane,scratch);
}

kernel void q6_planes64(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
                        device float* out [[buffer(2)]],constant Matrix& m [[buffer(4)]],
                        uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float scratch[1024];
    k_planes<true,8>(w,x,out,m,group,lane,scratch);
}

// One dispatch covers exactly one hidden row in the offline debugger.
kernel void probe_row(device float* row [[buffer(0)]], device float* tape [[buffer(1)]],
                      constant uint& add [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    if (add) row[i]+=tape[i];
    else tape[i]=row[i];
}

// One SIMD group owns eight consecutive queries of a 64-wide head. The host
// guarantees that each 32-row tile belongs to one session and is initialized.
template<bool Packed,typename Source=float>
inline void flash_tile(device const float* query,device const uchar* rawK,device const uchar* rawV,
                       device float* mixed,constant Attention& a,device const uint* pages,
                       uint2 group,uint lane,uint simd,threadgroup float* workspace,threadgroup Operand* cache) {
    uint first=group.y*8, head=group.x, kv=head/(a.heads/a.kvHeads);
    bool batch=a.start==0xffffffffu;
    uint pos=batch ? pages[3*first] : a.start+first;
    uint base=batch ? pages[3*first+1] : 0;
    uint qstride=a.heads*64, stride=a.kvHeads*64;
    uint row=lane/4, col=lane%4;
    threadgroup float* scores=workspace+simd*256;

    auto keys=reinterpret_cast<device const Source*>(rawK);
    auto values=reinterpret_cast<device const Source*>(rawV);
    float maximum=-INFINITY, total=0;
    // Recover fragment row ownership from the implementation's matrix
    // layout. Each row's scale is available on its first softmax lane.
    for (uint i=lane;i<64;i+=32) scores[i]=float((i/8)*4);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 owners;
    simdgroup_load(owners,scores,8);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    ushort src0=ushort(owners.thread_elements()[0]),src1=ushort(owners.thread_elements()[1]);
    Fragment queries[8];
    simdgroup_float8x8 acc[8];
    #pragma unroll
    for (uint d=0;d<8;++d) {
        simdgroup_float8x8 q;
        simdgroup_load(q,query+first*qstride+head*64+d*8,qstride);
        queries[d]=narrow(q);
        acc[d]=make_filled_simdgroup_matrix<float,8,8>(0.f);
    }
    for (uint t=0;t<=pos;t+=32) {
        uint offset=(pages[base+t/64]+t%64)*stride+kv*64;
        // All four groups start in the same aligned 32-row tile. They
        // therefore loop the same number of times, including the causal tail.
        if (Packed) {
            for (uint i=simd*32+lane;i<2048;i+=128) {
                uint src=offset+(i/64)*stride+i%64;
                cache[i]=Operand(kv_read(rawK,src,a.storage));
                cache[2048+i]=Operand(kv_read(rawV,src,a.storage));
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        // Q K^T. The 32 keys never cross a physical page.
        simdgroup_float8x8 dots[4];
        #pragma unroll
        for (uint j=0;j<4;++j) dots[j]=make_filled_simdgroup_matrix<float,8,8>(0.f);
        #pragma unroll
        for (uint d=0;d<64;d+=8) {
            #pragma unroll
            for (uint j=0;j<4;++j) {
                Fragment k;
                if (Packed) simdgroup_load(k,cache+j*8*64+d,64,ulong2(0),true);
                else {
                    simdgroup_matrix<Source,8,8> raw;
                    simdgroup_load(raw,keys+offset+j*8*stride+d,stride,ulong2(0),true);
                    k=narrow(raw);
                }
                simdgroup_multiply_accumulate(dots[j],queries[d/8],k,dots[j]);
            }
        }
        #pragma unroll
        for (uint j=0;j<4;++j) simdgroup_store(dots[j],scores+j*8,32);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // Four lanes cooperate per query. Mask before the maximum reduction.
        float z[8], peak=maximum;
        #pragma unroll
        for (uint j=0;j<8;++j) {
            uint i=j*4+col;
            z[j]=t+i<=pos+row ? scores[row*32+i]*0.125f : -INFINITY;
            peak=max(peak,z[j]);
        }
        peak=max(peak,simd_shuffle_xor(peak,1));
        peak=max(peak,simd_shuffle_xor(peak,2));
        float decay=exp(maximum-peak), sum=0;
        #pragma unroll
        for (uint j=0;j<8;++j) {
            float p=exp(z[j]-peak);
            scores[row*32+j*4+col]=p;
            sum+=p;
        }
        sum+=simd_shuffle_xor(sum,1);
        sum+=simd_shuffle_xor(sum,2);
        total=total*decay+sum;
        maximum=peak;
        simdgroup_barrier(mem_flags::mem_threadgroup);
        // Keep P and the running output in registers across all eight
        // column blocks. Preserve the original FP32 partial sum order.
        Fragment probs[4];
        #pragma unroll
        for (uint j=0;j<4;++j) {
            simdgroup_float8x8 p;
            simdgroup_load(p,scores+j*8,32);
            probs[j]=narrow(p);
        }
        float decay0=simd_shuffle(decay,src0),decay1=simd_shuffle(decay,src1);
        #pragma unroll
        for (uint d=0;d<8;++d) {
            auto partial=make_filled_simdgroup_matrix<float,8,8>(0.f);
            #pragma unroll
            for (uint j=0;j<4;++j) {
                Fragment v;
                if (Packed) simdgroup_load(v,cache+2048+j*512+d*8,64);
                else {
                    simdgroup_matrix<Source,8,8> raw;
                    simdgroup_load(raw,values+offset+j*8*stride+d*8,stride);
                    v=narrow(raw);
                }
                simdgroup_multiply_accumulate(partial,probs[j],v,partial);
            }
            acc[d].thread_elements()[0]=acc[d].thread_elements()[0]*decay0+partial.thread_elements()[0];
            acc[d].thread_elements()[1]=acc[d].thread_elements()[1]*decay1+partial.thread_elements()[1];
        }
        if (Packed) threadgroup_barrier(mem_flags::mem_threadgroup);
        else simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    float sum0=simd_shuffle(total,src0),sum1=simd_shuffle(total,src1);
    #pragma unroll
    for (uint d=0;d<8;++d) {
        acc[d].thread_elements()[0]/=sum0;
        acc[d].thread_elements()[1]/=sum1;
        simdgroup_store(acc[d],mixed+first*qstride+head*64+d*8,qstride);
    }
}

kernel void flash_prefill(device const float* query [[buffer(0)]],device const uchar* keys [[buffer(1)]],
                          device const uchar* values [[buffer(2)]],device float* mixed [[buffer(3)]],
                          constant Attention& a [[buffer(4)]],device const uint* pages [[buffer(5)]],
                          uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float workspace[256];
    flash_tile<false>(query,keys,values,mixed,a,pages,group,lane,0,workspace,reinterpret_cast<threadgroup Operand*>(workspace));
}

// Unpack each compressed K/V tile once for 32 queries. No expanded
// history is retained in device memory.
kernel void flash_packed(device const float* query [[buffer(0)]],device const uchar* keys [[buffer(1)]],
                          device const uchar* values [[buffer(2)]],device float* mixed [[buffer(3)]],
                          constant Attention& a [[buffer(4)]],device const uint* pages [[buffer(5)]],
                          uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                          uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float workspace[4*256];
    threadgroup Operand cache[4096];
    uint2 tileGroup=uint2(group.x,group.y*4+simd);
#if __METAL_VERSION__ >= 310
    // BF16 rows have the same dense layout as FP32. Load fragments
    // directly, avoiding the per-tile unpack and both cross-SIMD barriers.
    if (a.storage==1) {
        flash_tile<false,bfloat>(query,keys,values,mixed,a,pages,tileGroup,lane,simd,workspace,cache);
        return;
    }
#endif
    flash_tile<true>(query,keys,values,mixed,a,pages,tileGroup,lane,simd,workspace,cache);
}

// Keep the gate and up tiles on chip through SwiGLU. Only the result
// consumed by the down projection leaves this threadgroup.
template<uint Groups>
inline void gate_tile(device const uchar* gate,device const uchar* up,device const float* x,
                      device float* out,constant Matrix& m,uint2 group,uint lane,uint simd,
                      threadgroup float* g,threadgroup float* u) {
    full_tile<Groups,false,false,true>(gate,x,out,m,group,lane,simd,g);
    full_tile<Groups,false,false,true>(up,x,out,m,group,lane,simd,u);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i=lane;i<512;i+=32) {
        uint j=simd*512+i;
        float z=g[j];
        out[(group.y*Groups*32+j/16)*m.rows+group.x*16+j%16]=(z/(1.f+exp(-z)))*u[j];
    }
}

kernel void q5_swiglu(device const uchar* gate [[buffer(0)]],device const uchar* up [[buffer(1)]],
                      device const float* x [[buffer(2)]],device float* out [[buffer(3)]],
                      constant Matrix& m [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float g[1024],u[1024];
    gate_tile<2>(gate,up,x,out,m,group,lane,simd,g,u);
}

kernel void q5_swiglu128(device const uchar* gate [[buffer(0)]],device const uchar* up [[buffer(1)]],
                      device const float* x [[buffer(2)]],device float* out [[buffer(3)]],
                      constant Matrix& m [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],
                      uint lane [[thread_index_in_simdgroup]],uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float g[2048],u[2048];
    gate_tile<4>(gate,up,x,out,m,group,lane,simd,g,u);
}

kernel void k_full_16_128(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
                          device float* out [[buffer(2)]],constant Matrix& m [[buffer(4)]],
                          uint2 group [[threadgroup_position_in_grid]],uint lane [[thread_index_in_simdgroup]],
                          uint simd [[simdgroup_index_in_threadgroup]]) {
    threadgroup float weights[2048];
    full_tile<4,true>(w,x,out,m,group,lane,simd,weights);
}

#ifdef SLIE_TENSOR
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Two heads sharing a KV head, each with 32 contiguous positions. The
// unpaired final head never reads or writes a neighboring head's data.
kernel void flash_tensor(device const float* query [[buffer(0)]],device const uchar* keys [[buffer(1)]],
                         device const uchar* values [[buffer(2)]],device float* mixed [[buffer(3)]],
                         constant Attention& a [[buffer(4)]],device const uint* pages [[buffer(5)]],
#ifdef SLIE_ODD_HEAD
                         uint2 grid [[threadgroups_per_grid]],
#endif
                         uint2 group [[threadgroup_position_in_grid]],uint tid [[thread_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    constexpr int R=64,C=32,D=64;
    uint ratio=a.heads/a.kvHeads,pairs=(ratio+1)/2,kv=group.x/pairs;
    uint head0=kv*ratio+2*(group.x%pairs),end=(kv+1)*ratio;
    uint first=32*group.y,row=tid/4,col=tid%4;
    bool batch=a.start==0xffffffffu;
    // The last head in an odd GQA group has 32 unused rows. Pair two
    // consecutive 32-token tiles only within a single aligned prompt.
    // A batch may change page tables at any 32-token boundary.
#ifdef SLIE_ODD_HEAD
    bool joined=!batch && head0+1==end && grid.y%2==0;
    if (joined && group.y%2) return;
#else
    constexpr bool joined=false;
#endif
    uint mask=joined ? 63u : 31u;
    uint base=batch ? pages[first*3+1] : 0;
    uint pos=batch ? pages[first*3] : a.start+first;
    threadgroup Operand q[R*D],k[C*D],v[C*D],p[R*C];
    threadgroup float scores[R*C],scale[R];
    for (uint i=tid;i<R*D;i+=256) {
        uint h=head0+(joined ? 0u : i/(32*D)),token=first+((i/D)&mask);
        q[i]=h<end ? Operand(query[(token*a.heads+h)*D+i%D]) : Operand(0.f);
    }
    auto tq=tensor(q,dextents<int,2>(D,R));
    auto tk=tensor(k,dextents<int,2>(D,C));
    auto tv=tensor(v,dextents<int,2>(D,C));
    auto tp=tensor(p,dextents<int,2>(C,R));
    auto ts=tensor(scores,dextents<int,2>(C,R));
    matmul2d<matmul2d_descriptor(R,C,D,false,true,false,matmul2d_descriptor::mode::multiply),
             execution_simdgroups<8>> dot;
    matmul2d<matmul2d_descriptor(R,D,C,false,false,false,matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<8>> mix;
    auto acc=mix.get_destination_cooperative_tensor<decltype(tp),decltype(tv),float>();
    for (int i=0;i<acc.get_capacity();++i) if (acc.is_valid_element(i)) acc[i]=0.f;
    float peak=-INFINITY,total=0;
    for (uint t=0;t<=pos+(joined ? 32u : 0u);t+=C) {
        uint start=pages[base+t/64]+t%64;
        if (a.storage<=1) {
            for (uint i=tid*4;i<C*D;i+=256*4) {
                uint src=((start+i/D)*a.kvHeads+kv)*D+i%D;
                float4 x,y;
                if (a.storage==0) {
                    x=reinterpret_cast<device const float4*>(keys)[src/4];
                    y=reinterpret_cast<device const float4*>(values)[src/4];
                } else {
                    x=as_type<float4>(uint4(reinterpret_cast<device const ushort4*>(keys)[src/4])<<16);
                    y=as_type<float4>(uint4(reinterpret_cast<device const ushort4*>(values)[src/4])<<16);
                }
                for (uint j=0;j<4;++j) {
                    k[i+j]=Operand(x[j]);
                    v[i+j]=Operand(y[j]);
                }
            }
        } else {
            for (uint i=tid;i<C*D;i+=256) {
                uint src=((start+i/D)*a.kvHeads+kv)*D+i%D;
                k[i]=Operand(kv_read(keys,src,a.storage));
                v[i]=Operand(kv_read(values,src,a.storage));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        dot.run(tq,tk,ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float z[8],next=peak,sum=0;
        #pragma unroll
        for (uint j=0;j<8;++j) {
            uint c=j*4+col;
            z[j]=t+c<=pos+(row&mask) ? scores[row*C+c]*0.125f : -INFINITY;
            next=max(next,z[j]);
        }
        next=max(next,simd_shuffle_xor(next,1));
        next=max(next,simd_shuffle_xor(next,2));
        float decay=exp(peak-next);
        if (!col) scale[row]=decay;
        #pragma unroll
        for (uint j=0;j<8;++j) {
            float w=exp(z[j]-next);
            p[row*C+j*4+col]=Operand(w);
            sum+=w;
        }
        sum+=simd_shuffle_xor(sum,1);
        sum+=simd_shuffle_xor(sum,2);
        total=total*decay+sum;
        peak=next;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (int i=0;i<acc.get_capacity();++i) if (acc.is_valid_element(i))
            acc[i]*=scale[acc.get_multidimensional_index(i)[1]];
        mix.run(tp,tv,acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (!col) scale[row]=total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i=0;i<acc.get_capacity();++i) if (acc.is_valid_element(i)) {
        auto coord=acc.get_multidimensional_index(i);
        uint r=coord[1],h=head0+(joined ? 0u : r/32);
        if (h<end) mixed[((first+(r&mask))*a.heads+h)*D+coord[0]]=acc[i]/scale[r];
    }
}
#endif

#ifdef SLIE_MATMUL
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>

// Decode one 64x32 panel directly into native MMA operands. Each lane
// handles eight columns per row. The up and gate products share X.
template<bool Gate, int Threads>
inline void unpack_panel(device const uchar* w,constant Matrix& m,uint first,uint k,
                         uint tid,threadgroup Operand* panel) {
    for (uint i=tid;i<256;i+=Threads) {
        uint row=i/4,col=(i%4)*8;
        device const uchar* base=w+size_t(first+row)*m.stride;
        threadgroup Operand* dst=panel+row*32;
        if (Gate || m.kind==6) {
            device const uchar* p=base+(k/32)*22;
            uint j=col/2;
            uint lo=quant_pair(p+2)>>j,hi=quant_pair(p+4)>>j;
            uint bytes=uint(quant_pair(p+6+j))|(uint(quant_pair(p+8+j))<<16);
            float d=fp16(p);
            #pragma unroll
            for (uint u=0;u<4;++u) {
                uint b=(bytes>>(8*u))&255;
                dst[j+u]=Operand(d*float(int((b&15)+16*((lo>>u)&1))-16));
                dst[j+u+16]=Operand(d*float(int((b>>4)+16*((hi>>u)&1))-16));
            }
        } else if (m.kind==8) {
            device const uchar* p=base+(k/32)*34;
            float d=fp16(p);
            #pragma unroll
            for (uint u=0;u<8;++u) dst[col+u]=Operand(d*float(as_type<char>(p[2+col+u])));
        } else expand_k_row(base,m.kind,k,col,dst+col);
    }
}

template<bool Gate, int M=64>
inline void tensor_product(device const uchar* w,device const float* x,device float* out,
                           device const float* bias,constant Matrix& m,device const uchar* up,
                           uint2 group,uint tid,threadgroup Operand* a,threadgroup Operand* b,
                           threadgroup Operand* c) {
    using namespace mpp::tensor_ops;
    constexpr int N=64,K=32,Threads=M*2;
    uint first=group.x*N,token=group.y*M;
    auto ta=tensor(a,dextents<int,2>(K,M));
    auto tb=tensor(b,dextents<int,2>(K,N));
    auto tc=tensor(c,dextents<int,2>(K,N));
    matmul2d<matmul2d_descriptor(M,N,K,false,true,false,matmul2d_descriptor::mode::multiply_accumulate),
             execution_simdgroups<Threads/32>> mm;
    auto sum=mm.template get_destination_cooperative_tensor<decltype(ta),decltype(tb),float>();
    auto other=mm.template get_destination_cooperative_tensor<decltype(ta),decltype(tc),float>();
    for (int i=0;i<sum.get_capacity();++i) if (sum.is_valid_element(i)) {
        sum[i]=0.f;
        if (Gate) other[i]=0.f;
    }
    for (uint k=0;k<m.width;k+=K) {
        for (uint i=tid*4;i<M*K;i+=Threads*4) {
            float4 v=reinterpret_cast<device const float4*>(x)[((token+i/K)*m.width+k+i%K)/4];
            for (uint j=0;j<4;++j) a[i+j]=Operand(v[j]);
        }
        unpack_panel<Gate,Threads>(w,m,first,k,tid,b);
        if (Gate) unpack_panel<true,Threads>(up,m,first,k,tid,c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(ta,tb,sum);
        if (Gate) mm.run(ta,tc,other);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (int i=0;i<sum.get_capacity();++i) if (sum.is_valid_element(i)) {
        auto coord=sum.get_multidimensional_index(i);
        uint row=first+coord[0],index=(token+coord[1])*m.rows+row;
        float z=sum[i];
        if (Gate) out[index]=(z/(1.f+exp(-z)))*other[i];
        else out[index]=(z+(m.bias ? bias[row] : 0.f))+(m.residual ? out[index] : 0.f);
    }
}

kernel void tensor_linear(device const uchar* w [[buffer(0)]],device const float* x [[buffer(1)]],
                          device float* out [[buffer(2)]],device const float* bias [[buffer(3)]],
                          constant Matrix& m [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Operand a[2048],b[2048];
    tensor_product<false>(w,x,out,bias,m,w,group,tid,a,b,b);
}
kernel void tensor_swiglu(device const uchar* gate [[buffer(0)]],device const uchar* up [[buffer(1)]],
                          device const float* x [[buffer(2)]],device float* out [[buffer(3)]],
                          constant Matrix& m [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Operand a[2048],b[2048],c[2048];
    tensor_product<true>(gate,x,out,x,m,up,group,tid,a,b,c);
}
kernel void tensor_swiglu128(device const uchar* gate [[buffer(0)]],device const uchar* up [[buffer(1)]],
                          device const float* x [[buffer(2)]],device float* out [[buffer(3)]],
                          constant Matrix& m [[buffer(4)]],uint2 group [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    threadgroup Operand a[4096],b[2048],c[2048];
    tensor_product<true,128>(gate,x,out,x,m,up,group,tid,a,b,c);
}
#endif
