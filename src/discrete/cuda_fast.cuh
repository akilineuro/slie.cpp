#pragma once
#include "kernels.hpp"

// Optional CUDA path. Keep packed weights and FP32 KV storage, parallelize
// across channels, and reuse each decoded weight across adjacent prompt rows.
namespace slie::discrete {
template<class T>
__device__ inline T warp_sum(T x) {
    for (int n=16;n;n/=2) x+=__shfl_down_sync(0xffffffffu,x,n);
    return x;
}

struct MatrixRows {
    const float* x[16];
    float* y[16];
};

template<int Tile>
__global__ void matrix_tile(Weight w,Weight bias,MatrixRows rows,unsigned count,
                            size_t outputs,size_t inner,bool residual) {
    unsigned lane=threadIdx.x%32, first=blockIdx.y*Tile;
    size_t row=size_t(blockIdx.x)*4+threadIdx.x/32;
    if (row>=outputs) return;
    float total[Tile]={};
    for (size_t j=lane;j<inner;j+=32) {
        float weight=w.at(row*inner+j);
        #pragma unroll
        for (int t=0;t<Tile;++t)
            if (first+t<count) total[t]+=weight*rows.x[first+t][j];
    }
    #pragma unroll
    for (int t=0;t<Tile;++t) {
        if (first+t>=count) break;
        float sum=warp_sum(total[t]);
        if (!lane) {
            auto& y=rows.y[first+t][row];
            float value=sum+(bias.bytes ? bias.at(row) : 0.f);
            y=residual ? y+value : value;
        }
    }
}

inline void matrix(size_t count,size_t outputs,auto make) {
    MatrixRows rows{};
    auto op=make(0);
    for (size_t i=0;i<count;++i) {
        auto item=make(i);
        rows.x[i]=item.x;
        rows.y[i]=item.y;
    }
    // All rows in one base projection use the same matrix, bias and layout.
    unsigned blocks=unsigned((outputs+3)/4);
    if (count==1)
        matrix_tile<1><<<blocks,128>>>(op.w,op.bias,rows,1,outputs,op.width,op.residual);
    else
        matrix_tile<8><<<dim3(blocks,unsigned((count+7)/8)),128>>>(
            op.w,op.bias,rows,unsigned(count),outputs,op.width,op.residual);
    check(cudaGetLastError(),"CUDA packed projection");
}

struct AttentionRows {
    Scores scores[16];
    const float* values;
    float* out[16];
};

// A warp computes one dot product. Each row's own length is its causal bound.
__global__ void attention_scores(AttentionRows rows) {
    auto& a=rows.scores[blockIdx.y];
    unsigned lane=threadIdx.x%32;
    size_t i=size_t(blockIdx.x)*4+threadIdx.x/32;
    if (i>=a.length*a.heads) return;
    size_t head=i/a.length;
    size_t start=a.pages(i%a.length)*a.stride+(head/a.group)*a.width;
    float sum=0;
    for (size_t j=lane;j<a.width;j+=32) sum+=a.q[head*a.width+j]*a.keys[start+j];
    sum=warp_sum(sum);
    if (!lane) a.scores[i]=sum/sqrtf(float(a.width));
}

__global__ void attention_softmax(AttentionRows rows) {
    auto& a=rows.scores[blockIdx.y];
    auto p=a.scores+blockIdx.x*a.length;
    float peak=-CUDART_INF_F;
    for (size_t i=threadIdx.x;i<a.length;i+=32) peak=fmaxf(peak,p[i]);
    for (int n=16;n;n/=2) peak=fmaxf(peak,__shfl_xor_sync(0xffffffffu,peak,n));
    float sum=0;
    for (size_t i=threadIdx.x;i<a.length;i+=32) {
        float v=expf(p[i]-peak);
        p[i]=v;
        sum+=v;
    }
    sum=__shfl_sync(0xffffffffu,warp_sum(sum),0);
    for (size_t i=threadIdx.x;i<a.length;i+=32) p[i]/=sum;
}

__global__ void attention_mix(AttentionRows rows) {
    auto& a=rows.scores[blockIdx.y];
    unsigned lane=threadIdx.x%32,part=threadIdx.x/32;
    size_t i=size_t(blockIdx.x)*32+lane;
    __shared__ float partial[8][32];
    float sum=0;
    if (i<a.heads*a.width) {
        size_t head=i/a.width,offset=(head/a.group)*a.width+i%a.width;
        for (size_t t=part;t<a.length;t+=8)
            sum+=a.scores[head*a.length+t]*rows.values[a.pages(t)*a.stride+offset];
    }
    partial[part][lane]=sum;
    __syncthreads();
    if (!part && i<a.heads*a.width) {
        for (unsigned j=1;j<8;++j) sum+=partial[j][lane];
        rows.out[blockIdx.y][i]=sum;
    }
}

inline void attention(const AttentionRows& rows,unsigned count,size_t length) {
    auto& a=rows.scores[0];
    attention_scores<<<dim3(unsigned((length*a.heads+3)/4),count),128>>>(rows);
    check(cudaGetLastError(),"CUDA attention scores");
    attention_softmax<<<dim3(unsigned(a.heads),count),32>>>(rows);
    check(cudaGetLastError(),"CUDA attention softmax");
    attention_mix<<<dim3(unsigned((a.heads*a.width+31)/32),count),256>>>(rows);
    check(cudaGetLastError(),"CUDA attention mix");
}
}
