#pragma once
#include "cuda_fast.cuh"
#include <cublas_v2.h>
#include <cuda_fp16.h>

namespace slie::discrete::packed {
// Four adjacent weights always share quantization metadata. GGUF blocks can
// start at a two-byte boundary, so unaligned 32-bit loads are not assumed.
__device__ inline float scale(const Byte* p) {
    return __half2float(__ushort_as_half(static_cast<unsigned short>(word(p))));
}
template<unsigned Kind>
__device__ inline float4 unpack4(const Byte* base,size_t i) {
    if constexpr(Kind==1) {
        auto p=reinterpret_cast<const half2*>(base)+i/2;
        float2 a=__half22float2(p[0]),b=__half22float2(p[1]);
        return {a.x,a.y,b.x,b.y};
    } else if constexpr(Kind==8) {
        auto p=base+34*(i/32);
        float d=scale(p);
        auto q=reinterpret_cast<const signed char*>(p+2+i%32);
        return {d*q[0],d*q[1],d*q[2],d*q[3]};
    } else if constexpr(Kind==6) {
        auto p=base+22*(i/32);
        auto q=p+6+i%16;
        unsigned bits=(p[2+(i%32)/8]>>(i%8))&15;
        float d=scale(p);
        float v[4];
        #pragma unroll
        for(unsigned j=0;j<4;++j) {
            int low=(q[j]>>(4*((i/16)%2)))&15;
            v[j]=d*(low+16*int((bits>>j)&1)-16);
        }
        return {v[0],v[1],v[2],v[3]};
    } else {
        Weight w{base,Kind};
        return {w.at(i),w.at(i+1),w.at(i+2),w.at(i+3)};
    }
}

// Dispatch once per matrix rather than branching on its format per weight.
inline void specialize(unsigned type,auto fn) {
    switch(type) {
        case 0: return fn.template operator()<0>();
        case 1: return fn.template operator()<1>();
        case 6: return fn.template operator()<6>();
        case 8: return fn.template operator()<8>();
        case 12:return fn.template operator()<12>();
        case 14:return fn.template operator()<14>();
        case 30:return fn.template operator()<30>();
        default: throw std::invalid_argument("unsupported packed CUDA format");
    }
}

template<unsigned Kind,unsigned Tile>
__global__ void vector_rows(const Byte* weights,Weight bias,MatrixRows rows,unsigned n,
                            size_t cols,unsigned k,bool residual) {
    unsigned lane=threadIdx.x%32,first=blockIdx.y*Tile;
    size_t row=size_t(blockIdx.x)*4+threadIdx.x/32;
    if(row>=cols) return;
    float sums[Tile]={};
    for(unsigned j=lane*4;j<k;j+=128) {
        float4 w=unpack4<Kind>(weights,row*k+j);
        #pragma unroll
        for(unsigned t=0;t<Tile;++t) if(first+t<n) {
            auto a=reinterpret_cast<const float4*>(rows.x[first+t])[j/4];
            sums[t]+=w.x*a.x+w.y*a.y+w.z*a.z+w.w*a.w;
        }
    }
    #pragma unroll
    for(unsigned t=0;t<Tile;++t) if(first+t<n) {
        float sum=warp_sum(sums[t]);
        if(!lane) {
            float& dst=rows.y[first+t][row];
            float val=sum+(bias.bytes?bias.at(row):0.f);
            dst=residual ? dst+val:val;
        }
    }
}

// Gate and up share the same input. Reuse it and apply SiLU before the
// write so the second projection never has to be materialized in memory.
template<unsigned Kind,unsigned Tile>
__global__ void paired_gate(const Byte* gate,const Byte* up,const float* x,
                            float* y,unsigned n,unsigned k,unsigned cols) {
    unsigned row=blockIdx.x*4+threadIdx.x/32,lane=threadIdx.x%32;
    // Keep four rows per warp to limit live accumulators. Larger batches
    // distribute gate/up work over independent blocks on the second axis.
    const unsigned first=blockIdx.y*Tile;
    x+=first*k;
    y+=first*cols;
    n-=first;
    float gs[Tile]={},us[Tile]={};
    for(unsigned j=lane*4;j<k;j+=128) {
        auto g=unpack4<Kind>(gate,size_t(row)*k+j);
        auto u=unpack4<Kind>(up,size_t(row)*k+j);
        #pragma unroll
        for(unsigned t=0;t<Tile;++t) if(t<n) {
            auto a=reinterpret_cast<const float4*>(x+t*k)[j/4];
            gs[t]+=g.x*a.x+g.y*a.y+g.z*a.z+g.w*a.w;
            us[t]+=u.x*a.x+u.y*a.y+u.z*a.z+u.w*a.w;
        }
    }
    #pragma unroll
    for(unsigned t=0;t<Tile;++t) if(t<n) {
        float g=warp_sum(gs[t]),u=warp_sum(us[t]);
        if(!lane) y[t*cols+row]=g/(1.f+expf(-g))*u;
    }
}

inline void swiglu(cudaStream_t s,Weight gate,Weight up,const float* x,float* y,
                   unsigned n,unsigned k,unsigned cols) {
    specialize(gate.type,[&]<unsigned Kind>(){
        if(n==1) paired_gate<Kind,1><<<cols/4,128,0,s>>>(gate.bytes,up.bytes,x,y,n,k,cols);
        else paired_gate<Kind,4><<<dim3(cols/4,(n+3)/4),128,0,s>>>(
            gate.bytes,up.bytes,x,y,n,k,cols);
    });
    check(cudaGetLastError(),"packed SwiGLU");
}

inline void vectors(cudaStream_t stream,Weight w,Weight bias,MatrixRows rows,unsigned n,
                    size_t cols,unsigned inner,bool residual) {
    unsigned blocks=unsigned((cols+3)/4);
    specialize(w.type,[&]<unsigned Kind>() {
        if(n==1) vector_rows<Kind,1><<<blocks,128,0,stream>>>(
            w.bytes,bias,rows,n,cols,inner,residual);
        else vector_rows<Kind,4><<<dim3(blocks,(n+3)/4),128,0,stream>>>(
            w.bytes,bias,rows,n,cols,inner,residual);
    });
    check(cudaGetLastError(),"packed vector launch");
}

__device__ inline void planes(float x,half* p,size_t size) {
    half hi=__float2half_rn(x);
    *p=hi;
    p[size]=__float2half_rn(x-__half2float(hi));
}
template<unsigned Kind>
__global__ void stage(const Byte* base,half* out,size_t count) {
    size_t i=4*(size_t(blockIdx.x)*blockDim.x+threadIdx.x);
    if(i>=count) return;
    float4 w=unpack4<Kind>(base,i);
    // Store coalesced pairs in both planes for the corrected GEMMs.
    half2 hi0=__floats2half2_rn(w.x,w.y),hi1=__floats2half2_rn(w.z,w.w);
    float2 a=__half22float2(hi0),b=__half22float2(hi1);
    auto* high=reinterpret_cast<half2*>(out+i);
    auto* low=reinterpret_cast<half2*>(out+i+count);
    high[0]=hi0; high[1]=hi1;
    low[0]=__floats2half2_rn(w.x-a.x,w.y-a.y);
    low[1]=__floats2half2_rn(w.z-b.x,w.w-b.y);
}
__global__ void stage_input(const float* x,half* out,unsigned count) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<count) planes(x[i],out+i,count);
}

inline void blas_check(cublasStatus_t s) {
    if(s!=CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("SLIE cuBLAS error "+std::to_string(int(s)));
}

// Reuse the same staging allocation for all layers. Only one projection
// is expanded at a time. FP16 weights are consumed in place.
struct Matrices {
    Buffer scratch,activation,workspace{4*1024*1024};
    cublasHandle_t handle{};
    explicit Matrices(size_t max_weights,size_t max_input)
        :scratch(product(2*sizeof(half),max_weights)),
         activation(product(2*sizeof(half),max_input)) {
        blas_check(cublasCreate(&handle));
    }
    Matrices(const Matrices&)=delete;
    ~Matrices(){cublasDestroy(handle);}
    half* input() const {return static_cast<half*>(activation.data);}
    void bind(cudaStream_t s) {
        blas_check(cublasSetStream(handle,s));
        blas_check(cublasSetWorkspace(handle,workspace.data,4*1024*1024));
    }
    void multiply(cudaStream_t s,Weight w,float* dst,unsigned n,unsigned k,
                  unsigned cols,bool residual) {
        size_t count=size_t(cols)*k;
        const half* weights=reinterpret_cast<const half*>(w.bytes);
        if(w.type!=1) {
            auto p=static_cast<half*>(scratch.data);
            specialize(w.type,[&]<unsigned Kind>() {
                stage<Kind><<<unsigned((count+1023)/1024),256,0,s>>>(w.bytes,p,count);
            });
            check(cudaGetLastError(),"staging weights");
            weights=p;
        }
        auto product_into=[&](const half* a,const half* b,float beta) {
            const float alpha=1;
            blas_check(cublasGemmEx(handle,CUBLAS_OP_T,CUBLAS_OP_N,cols,n,k,
                &alpha,a,CUDA_R_16F,k,b,CUDA_R_16F,k,&beta,dst,CUDA_R_32F,cols,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT_TENSOR_OP));
        };
        product_into(weights,input(),residual?1.f:0.f);
        product_into(weights,input()+size_t(n)*k,1.f);
        if(w.type!=1) product_into(weights+count,input(),1.f);
    }
};
}
