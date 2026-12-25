#pragma once
#include "runtime.hpp"
#include <bit>
#include <cmath>
#include <cstdint>

namespace slie::discrete {
using Byte=std::uint8_t;
SLIE_DEVICE inline float bits(unsigned x) {
#ifdef SLIE_DISCRETE_HOST
    return std::bit_cast<float>(x);
#else
    return __uint_as_float(x);
#endif
}
SLIE_DEVICE inline unsigned word(const Byte* p) {return p[0]+(unsigned(p[1])<<8);}
SLIE_DEVICE inline float binary16(const Byte* p) {
    unsigned x=word(p),m=x&1023,e=(x>>10)&31,s=(x&32768)<<16;
    if (!e) return (s ? -1.f : 1.f)*float(m)*0x1p-24f;
    return bits(s|((e==31 ? 255 : e+112)<<23)|(m<<13));
}
SLIE_DEVICE inline int signed8(Byte x) {return x<128 ? int(x) : int(x)-256;}

// GGML on-disk type codes. Unsupported types are rejected before upload.
struct Weight {
    const Byte* bytes=nullptr;
    unsigned type=0;
    SLIE_DEVICE float at(size_t i) const {
        if (type==0) return bits(word(bytes+4*i)|(word(bytes+4*i+2)<<16));
        if (type==1) return binary16(bytes+2*i);
        if (type==30) return bits(word(bytes+2*i)<<16);
        if (type==8) {
            auto p=bytes+34*(i/32);
            return binary16(p)*float(signed8(p[2+i%32]));
        }
        if (type==6) {
            auto p=bytes+22*(i/32);
            i%=32;
            int q=((p[6+i%16]>>(4*(i/16)))&15)+16*((p[2+i/8]>>(i%8))&1);
            return binary16(p)*float(q-16);
        }
        if (type==12) {
            auto p=bytes+144*(i/256);
            unsigned g=unsigned(i/32)%8;
            const Byte* s=p+4;
            int d=g<4 ? s[g]&63 : (s[g+4]&15)|((s[g-4]>>6)<<4);
            int m=g<4 ? s[g+4]&63 : (s[g+4]>>4)|((s[g]>>6)<<4);
            int q=(p[16+32*(g/2)+i%32]>>(4*(g%2)))&15;
            return binary16(p)*float(d)*float(q)-binary16(p+2)*float(m);
        }
        auto p=bytes+210*(i/256);
        i%=256;
        auto g=(i/32)%4;
        int lo=(p[(i/128)*64+i%64]>>(4*(g/2)))&15;
        int hi=(p[128+(i/128)*32+i%32]>>(2*g))&3;
        return binary16(p+208)*float(signed8(p[192+i/16]))*float(lo+16*hi-32);
    }
};

struct Multiply {
    Weight w,bias;
    const float* x;
    float* y;
    size_t width;
    double scale=1;
    bool residual=false,positive=false;
    size_t component=0;
    float minimum=0;
    SLIE_DEVICE double partial(size_t row,size_t lane) const {
        double total=0;
        for (size_t i=lane;i<width;i+=lanes) total+=double(x[i])*w.at(row*width+i);
        return total;
    }
    SLIE_DEVICE void store(size_t row,double sum) const {
        float value=float(sum*scale+(bias.bytes ? bias.at(row) : 0.f));
        if (positive && value<(row==component ? minimum : 0.f)) value=0;
        y[row]=residual ? y[row]+value : value;
    }
};

#ifndef SLIE_DISCRETE_HOST
template<class Op> __global__ void reduce_rows(Op op) {
    __shared__ double sums[lanes];
    unsigned lane=threadIdx.x;
    sums[lane]=op.partial(blockIdx.x,lane);
    __syncthreads();
    for (unsigned n=lanes/2;n;n/=2) {
        if (lane<n) sums[lane]+=sums[lane+n];
        __syncthreads();
    }
    if (!lane) op.store(blockIdx.x,sums[0]);
}
#endif
template<class Op> inline void reduce(size_t rows,Op op) {
    if (!rows || rows>0x7fffffff) throw std::length_error("invalid matrix row count");
#ifdef SLIE_DISCRETE_HOST
    cpu::parallel_rows(rows,[&](size_t begin,size_t end) {
        for (size_t row=begin;row<end;++row) {
            double sums[lanes];
            for (size_t i=0;i<lanes;++i) sums[i]=op.partial(row,i);
            for (size_t n=lanes/2;n;n/=2)
                for (size_t i=0;i<n;++i) sums[i]+=sums[i+n];
            op.store(row,sums[0]);
        }
    });
#else
    reduce_rows<<<unsigned(rows),lanes>>>(op);
    check(SLIE_RT(GetLastError)(),"reduction launch");
#endif
}

inline void matvec(size_t rows,Multiply op) {reduce(rows,op);}

struct Embed {
    Weight table;
    float* x;
    size_t offset;
    float scale=1;
    SLIE_DEVICE void operator()(size_t i) const { x[i]=table.at(offset+i)*scale; }
};
struct InverseRms {
    const float* x;
    double* inverse;
    size_t width;
    float epsilon;
    SLIE_DEVICE double partial(size_t,size_t lane) const {
        double sum=0;
        for (size_t i=lane;i<width;i+=lanes) sum+=double(x[i])*x[i];
        return sum;
    }
    SLIE_DEVICE void store(size_t,double sum) const {
        *inverse=1./sqrt(sum/double(width)+epsilon);
    }
};
struct Normalize {
    const float* x;
    const double* inverse;
    Weight scale;
    float* y;
    SLIE_DEVICE void operator()(size_t i) const {y[i]=float(double(x[i])*(*inverse)*scale.at(i));}
};
struct Add {
    float* dst;
    const float* src;
    SLIE_DEVICE void operator()(size_t i) const { dst[i]+=src[i]; }
};
struct Rotate {
    float* x;
    size_t width,position;
    float base;
    float position_scale=1;
    SLIE_DEVICE void operator()(size_t i) const {
        size_t j=i%(width/2),a=(i/(width/2))*width+j,b=a+width/2;
        double angle=double(position)*position_scale*pow(double(base),-2.*double(j)/double(width));
        double c=cos(angle),s=sin(angle),u=x[a],v=x[b];
        x[a]=float(u*c-v*s);
        x[b]=float(u*s+v*c);
    }
};
struct PageMap {
    const size_t* slots;
    size_t offset=0;
    SLIE_DEVICE size_t operator()(size_t pos) const {
        pos+=offset;
        return slots[pos/16]+pos%16;
    }
};
struct Scores {
    const float *q,*keys;
    float* scores;
    size_t length,width,group,stride;
    PageMap pages;
    size_t heads;
    SLIE_DEVICE void operator()(size_t i) const {
        if (i>=length*heads) return;
        size_t head=i/length;
        size_t start=pages(i%length)*stride+(head/group)*width;
        double sum=0;
        for (size_t j=0;j<width;++j) sum+=double(q[head*width+j])*keys[start+j];
        scores[i]=float(sum/sqrt(double(width)));
    }
};
struct Softmax {
    float* scores;
    size_t length;
    SLIE_DEVICE void operator()(size_t head) const {
        float* row=scores+head*length;
        double peak=row[0],sum=0;
        for (size_t i=1;i<length;++i) if (row[i]>peak) peak=row[i];
        for (size_t i=0;i<length;++i) {
            row[i]=float(exp(row[i]-peak));
            sum+=row[i];
        }
        for (size_t i=0;i<length;++i) row[i]=float(row[i]/sum);
    }
};
struct Mix {
    const float *scores,*values;
    float* y;
    size_t length,width,group,stride;
    PageMap pages;
    SLIE_DEVICE void operator()(size_t i) const {
        size_t head=i/width,start=(head/group)*width+i%width;
        double sum=0;
        for (size_t t=0;t<length;++t) sum+=double(scores[head*length+t])*values[pages(t)*stride+start];
        y[i]=float(sum);
    }
};
struct SwiGLU {
    float* gate;
    const float* up;
    bool gelu=false;
    SLIE_DEVICE void operator()(size_t i) const {
        double z=gate[i];
        gate[i]=gelu ? float(0.5*z*(1+tanh(0.7978845608*z*(1+0.044715*z*z)))*up[i]) : float(z/(1.+exp(-z))*up[i]);
    }
};
}
