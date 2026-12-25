#pragma once
#include "cuda_fast.cuh"
#ifdef SLIE_CUDA_PACKED
#include "cuda_packed.cuh"
#else
#include <mma.h>
#endif
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cstdio>
#include <map>

// SM80+ path. A pool owns persistent buffers and a bounded graph cache.
// Only device metadata changes across calls with the same batch shape.
namespace slie::discrete::tensor {
#ifdef SLIE_CUDA_PACKED
constexpr unsigned batch_limit=1024;
#else
constexpr unsigned batch_limit=128;
#endif
struct Input {
    unsigned token,pos;
    size_t slot;
    PageMap pages;
};
#ifndef SLIE_CUDA_PACKED
namespace wm=nvcuda::wmma;

__device__ inline void split(float value,half* hi,half* lo) {
    *hi=__float2half_rn(value);
    *lo=__float2half_rn(value-__half2float(*hi));
}

// Four warps compute a 64x64 output tile. Dequantize each packed weight
// once for the whole tile. Add first-order residuals for both FP16 operands.
__global__ void gemm(Weight weights, Weight bias, const float* x, float* y,
                     unsigned n,unsigned k,unsigned cols,bool residual) {
#if __CUDA_ARCH__ >= 800
    constexpr int ld=24;
    __shared__ __align__(32) half operands[4][64*ld];
    __shared__ __align__(32) float tile[64*64];
    int warp=threadIdx.x/32, r=warp/2*32,c=warp%2*32;
    unsigned row=blockIdx.y*64, col=blockIdx.x*64;
    wm::fragment<wm::accumulator,16,16,16,float> acc[2][2];
    for (auto& pair:acc) for (auto& f:pair) wm::fill_fragment(f,0.f);
    for (unsigned off=0;off<k;off+=16) {
        for (unsigned j=threadIdx.x;j<64*16;j+=128) {
            unsigned i=j/16,t=j%16,idx=i*ld+t;
            float a=row+i<n ? x[(row+i)*k+off+t]:0.f;
            float b=weights.at(size_t(col+i)*k+off+t);
            split(a,&operands[0][idx],&operands[1][idx]);
            split(b,&operands[2][idx],&operands[3][idx]);
        }
        __syncthreads();
        #pragma unroll
        for (int i=0;i<2;++i) {
            wm::fragment<wm::matrix_a,16,16,16,half,wm::row_major> a,al;
            wm::load_matrix_sync(a,&operands[0][(r+i*16)*ld],ld);
            wm::load_matrix_sync(al,&operands[1][(r+i*16)*ld],ld);
            #pragma unroll
            for (int j=0;j<2;++j) {
                wm::fragment<wm::matrix_b,16,16,16,half,wm::col_major> b,bl;
                wm::load_matrix_sync(b,&operands[2][(c+j*16)*ld],ld);
                wm::load_matrix_sync(bl,&operands[3][(c+j*16)*ld],ld);
                auto& v=acc[i][j];
                wm::mma_sync(v,a,b,v);
                wm::mma_sync(v,al,b,v);
                wm::mma_sync(v,a,bl,v);
            }
        }
        __syncthreads();
    }
    for(int i=0;i<2;++i) for(int j=0;j<2;++j)
        wm::store_matrix_sync(tile+(r+i*16)*64+c+j*16,acc[i][j],64,wm::mem_row_major);
    __syncthreads();
    for(unsigned i=threadIdx.x;i<4096;i+=128) {
        unsigned u=row+i/64,v=col+i%64;
        if(u<n) {
            float z=tile[i]+(bias.bytes ? bias.at(v):0.f);
            auto& dst=y[u*cols+v];
            dst=residual ? dst+z:z;
        }
    }
#else
    asm("trap;");
#endif
}

#endif
struct Planes {
    half* data=nullptr;
    unsigned size=0;
    __device__ void write(unsigned i,float x) const {
#ifdef SLIE_CUDA_PACKED
        if(data) packed::planes(x,data+i,size);
#endif
    }
};
__global__ void embed(const Input* rows,Weight table,float* x,unsigned h,float2* angles,float base) {
    // Reuse the same split-half angles across all heads and layers.
    if (threadIdx.x<32) {
        double theta=rows[blockIdx.x].pos*pow(double(base),-double(threadIdx.x)/32.);
        angles[blockIdx.x*32+threadIdx.x]={float(cos(theta)),float(sin(theta))};
    }
    for (unsigned i=threadIdx.x;i<h;i+=blockDim.x)
        x[blockIdx.x*h+i]=table.at(size_t(rows[blockIdx.x].token)*h+i);
}
__global__ void norm(const float* x,float* y,Weight scale,unsigned h,float eps,Planes planes) {
    __shared__ float sums[8];
    unsigned lane=threadIdx.x%32,warp=threadIdx.x/32;
    x+=blockIdx.x*h;
    y+=blockIdx.x*h;
    float v=0;
    for (unsigned j=threadIdx.x;j<h;j+=256) v+=x[j]*x[j];
    v=warp_sum(v);
    if(!lane) sums[warp]=v;
    __syncthreads();
    if (!warp) {
        v=warp_sum(lane<8?sums[lane]:0.f);
        if(!lane) sums[0]=rsqrtf(v/h+eps);
    }
    __syncthreads();
    for (unsigned j=threadIdx.x;j<h;j+=256) {
        float val=x[j]*sums[0]*scale.at(j);
        y[j]=val;
        planes.write(blockIdx.x*h+j,val);
    }
}
__global__ void activate(float* gate,const float* up,unsigned size,Planes planes) {
    unsigned i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i<size) {
        float val=gate[i]/(1.f+expf(-gate[i]))*up[i];
        gate[i]=val;
        planes.write(i,val);
    }
}

// Split-half rotary transform and scatter of this layer's K/V pages.
template<class KV>
__global__ void rotate(const Input* rows,float* q,const float* k,const float* v,
                       KV* keys,KV* values,unsigned h,unsigned kv,const float2* angles,
                       Weight qb,Weight kb,Weight vb) {
    unsigned row=blockIdx.y,i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=h/2) return;
    auto meta=rows[row];
    unsigned first=(i/32)*64+i%32;
    auto angle=angles[row*32+i%32];
    float a=angle.x,b=angle.y;
    float* query=q+row*h+first;
    float l=query[0],r=query[32];
    if(qb.bytes) {
        l+=qb.at(first);
        r+=qb.at(first+32);
    }
    query[0]=l*a-r*b;
    query[32]=r*a+l*b;
    if(first<kv) {
        auto dst=meta.slot*kv+first;
        auto src=row*kv+first;
        float u=k[src],w=k[src+32],s=v[src],t=v[src+32];
        if(kb.bytes) {
            u+=kb.at(first);
            w+=kb.at(first+32);
            s+=vb.at(first);
            t+=vb.at(first+32);
        }
        keys[dst]=u*a-w*b;
        keys[dst+32]=u*b+w*a;
        values[dst]=s;
        values[dst+32]=t;
    }
}

#ifdef SLIE_CUDA_PACKED
#include "cuda_flash.cuh"
#include "cuda_tiled.cuh"
#endif

// Each warp reduces a disjoint causal subsequence using online softmax.
// Combine the eight scaled sums within the block without a global score array.
template<class KV>
__global__ void attention64(const Input* rows,const float* q,const KV* keys,
                            const KV* values,float* out,unsigned heads,unsigned kv) {
    __shared__ float parts[8][66];
    unsigned warp=threadIdx.x/32,lane=threadIdx.x%32;
    auto meta=rows[blockIdx.y];
    unsigned i=(blockIdx.y*heads+blockIdx.x)*64+lane;
    unsigned offset=blockIdx.x/(heads/(kv/64))*64+lane;
    float l=q[i],r=q[i+32],peak=-CUDART_INF_F,sum=0,a=0,b=0;
    for (unsigned t=blockIdx.z*8+warp;t<=meta.pos;t+=8*gridDim.z) {
        auto k=meta.pages(t)*kv+offset;
        float score=float(keys[k])*l+float(keys[k+32])*r;
        score=__shfl_sync(0xffffffffu,warp_sum(score),0)*0.125f;
        float m=fmaxf(peak,score);
        float prev=__expf(peak-m),p=__expf(score-m);
        a=a*prev+float(values[k])*p;
        b=b*prev+float(values[k+32])*p;
        sum=sum*prev+p;
        peak=m;
    }
    parts[warp][lane]=a;
    parts[warp][lane+32]=b;
    if (!lane) { parts[warp][64]=peak; parts[warp][65]=sum; }
    __syncthreads();
    if (!warp) {
        for(int j=1;j<8;++j) peak=fmaxf(peak,parts[j][64]);
        a=b=sum=0;
        for(int j=0;j<8;++j) {
            float scale=parts[j][65]>0 ? __expf(parts[j][64]-peak) : 0.f;
            sum+=parts[j][65]*scale;
            a+=parts[j][lane]*scale;
            b+=parts[j][lane+32]*scale;
        }
        if(gridDim.z==1) {
            out[i]=a/sum;
            out[i+32]=b/sum;
        } else {
            auto p=out+((blockIdx.y*heads+blockIdx.x)*gridDim.z+blockIdx.z)*66;
            p[lane]=a;
            p[lane+32]=b;
            if(!lane) { p[64]=peak; p[65]=sum; }
        }
    }
}

// Short batches lack enough heads to fill the device. Partition the history
// across CTAs, then combine the unnormalized values at a common maximum.
constexpr unsigned partitions=16,split_limit=8;
template<unsigned Count>
__global__ void merge_attention(const float* parts,float* out) {
    auto base=parts+blockIdx.x*Count*66;
    float peak=base[64];
    for (unsigned i=1;i<Count;++i) peak=fmaxf(peak,base[i*66+64]);
    float v=0,sum=0;
    for (unsigned i=0;i<Count;++i) {
        auto p=base+i*66;
        float scale=__expf(p[64]-peak);
        sum+=scale*p[65];
        v+=scale*p[threadIdx.x];
    }
    out[blockIdx.x*64+threadIdx.x]=v/sum;
}

struct Pipeline {
    Buffer inputs{batch_limit*sizeof(Input)};
    Buffer rotation{batch_limit*32*sizeof(float2)};
    Buffer work,partials;
    DiscreteKVFormat format;
#ifdef SLIE_CUDA_PACKED
    packed::Matrices matrices;
#endif
    float *x,*normalized,*q,*key,*val,*mix,*gate,*up;
    cudaStream_t stream{};
    cudaGraphExec_t graphs[batch_limit+1]{};
    unsigned long long captures=0,replays=0,tiles=0,attention_calls=0;
    unsigned largest=0;

    static bool supported(const Qwen2Config& c) {
        cudaFuncAttributes attr{};
        check(cudaFuncGetAttributes(&attr,embed),"query tensor kernel");
        return c.family==DenseFamily::Qwen2 && attr.binaryVersion>=80 && attr.ptxVersion>=80 &&
               c.head_width()==64 && c.hidden%64==0 && c.intermediate%64==0 &&
               c.intermediate<=65536 && c.hidden<=65536;
    }
    explicit Pipeline(const Qwen2Config& c,DiscreteKVFormat storage)
        : work(batch_limit*sizeof(float)*(4*c.hidden+2*c.kv_width()+2*c.intermediate)),
          partials(split_limit*partitions*c.heads*66*sizeof(float)),format(storage)
#ifdef SLIE_CUDA_PACKED
          ,matrices(size_t(c.hidden)*std::max(c.hidden,c.intermediate),
                    batch_limit*std::max(c.hidden,c.intermediate))
#endif
    {
        x=work.floats();
        normalized=x+batch_limit*c.hidden;
        q=normalized+batch_limit*c.hidden;
        key=q+batch_limit*c.hidden;
        val=key+batch_limit*c.kv_width();
        mix=val+batch_limit*c.kv_width();
        gate=mix+batch_limit*c.hidden;
        up=gate+batch_limit*c.intermediate;
        check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking),"graph stream");
    }
    ~Pipeline() {
        for(auto g:graphs) if(g) cudaGraphExecDestroy(g);
        cudaStreamDestroy(stream);
        if (std::getenv("SLIE_CUDA_TRACE"))
            std::fprintf(stderr,"CUDA tensor pipeline max_batch=%u tensor_projections=%llu fused_attention=%llu captures=%llu replays=%llu\n",
                         largest,tiles,attention_calls,captures,replays);
    }

    void enqueue(cudaStream_t s,unsigned n,const Qwen2Config& c,
                 const std::map<std::string,Weight>& weights,void* cache,size_t capacity) {
        const auto* rows=static_cast<const Input*>(inputs.data);
        unsigned h=c.hidden,k=c.kv_width(),f=c.intermediate;
        auto planes=[&](unsigned width)->Planes {
#ifdef SLIE_CUDA_PACKED
            if(n>=16) return {matrices.input(),width*n};
#else
            (void)width;
#endif
            return {};
        };
        auto linear=[&](const std::string& name,const float* src,float* dst,unsigned inner,
                        unsigned cols,bool biased=false,bool residual=false) {
            auto w=weights.at(name+".weight");
            Weight bias=biased?weights.at(name+".bias"):Weight{};
            if(n>=16) {
#ifdef SLIE_CUDA_PACKED
                matrices.multiply(s,w,dst,n,inner,cols,residual);
#else
                gemm<<<dim3(cols/64,(n+63)/64),128,0,s>>>(w,bias,src,dst,n,inner,cols,residual);
#endif
            } else {
                MatrixRows m{};
                for(unsigned j=0;j<n;++j) {
                    m.x[j]=src+j*inner;
                    m.y[j]=dst+j*cols;
                }
#ifdef SLIE_CUDA_PACKED
                packed::vectors(s,w,bias,m,n,cols,inner,residual);
#else
                if(n==1) matrix_tile<1><<<cols/4,128,0,s>>>(w,bias,m,n,cols,inner,residual);
                else matrix_tile<8><<<dim3(cols/4,(n+7)/8),128,0,s>>>(w,bias,m,n,cols,inner,residual);
#endif
            }
        };
        auto normalize=[&](const std::string& name,bool final=false) {
            norm<<<n,256,0,s>>>(x,normalized,weights.at(name+".weight"),h,c.rms_epsilon,final ? Planes{}:planes(h));
        };
        auto angles=static_cast<float2*>(rotation.data);
        embed<<<n,256,0,s>>>(rows,weights.at("token_embd.weight"),x,h,angles,c.rope_base);
        for (unsigned l=0;l<c.layers;++l) {
            auto b="blk."+std::to_string(l)+".";

            normalize(b+"attn_norm");
            linear(b+"attn_q",normalized,q,h,h,true);
            linear(b+"attn_k",normalized,key,h,k,true);
            linear(b+"attn_v",normalized,val,h,k,true);
            // For GEMM, fuse all three bias additions into rotary and KV scatter.
            bool combine=planes(h).data!=nullptr;
            // Storage type is constant per pool and captured in each graph.
            auto attend=[&](auto* arena) {
                auto keys=arena+2*l*capacity*k;
                auto values=keys+capacity*k;
                rotate<<<dim3((h/2+127)/128,n),128,0,s>>>(rows,q,key,val,keys,values,h,k,angles,
                    combine ? weights.at(b+"attn_q.bias"):Weight{},
                    combine ? weights.at(b+"attn_k.bias"):Weight{},
                    combine ? weights.at(b+"attn_v.bias"):Weight{});
                if(n<=split_limit) {
                    attention64<<<dim3(c.heads,n,partitions),256,0,s>>>(
                        rows,q,keys,values,partials.floats(),c.heads,k);
                    merge_attention<partitions><<<n*c.heads,64,0,s>>>(partials.floats(),mix);
#ifdef SLIE_CUDA_PACKED
                } else if(c.heads>=2*(k/64)) {
                    const unsigned group=c.heads/(k/64),tiles=(group+3)/4;
                    // The contiguous gate/up buffers are idle until the FFN.
                    if(n>=32 && 2*f>=c.heads*tiled::splits*66) {
                        tiled::attention64<<<dim3((k/64)*tiles,(n+3)/4,tiled::splits/4),128,0,s>>>(
                            rows,q,keys,values,gate,c.heads,k,n,group,tiles);
                        merge_attention<tiled::splits><<<n*c.heads,64,0,s>>>(gate,mix);
                    } else flash_gqa64<4><<<dim3((k/64)*tiles,(n+3)/4),128,0,s>>>(
                        rows,q,keys,values,mix,c.heads,k,n,group,tiles);
#endif
                } else {
                    attention64<<<dim3(c.heads,n),256,0,s>>>(rows,q,keys,values,mix,c.heads,k);
                }
            };
            switch(format) {
                case DiscreteKVFormat::FP32: attend(static_cast<float*>(cache)); break;
                case DiscreteKVFormat::FP16: attend(static_cast<half*>(cache)); break;
                case DiscreteKVFormat::BF16: attend(static_cast<__nv_bfloat16*>(cache)); break;
            }
#ifdef SLIE_CUDA_PACKED
            if(n>=16) packed::stage_input<<<(n*h+255)/256,256,0,s>>>(mix,matrices.input(),n*h);
#endif
            linear(b+"attn_output",mix,x,h,h,false,true);
            normalize(b+"ffn_norm");
#ifdef SLIE_CUDA_PACKED
            auto gate_w=weights.at(b+"ffn_gate.weight"),up_w=weights.at(b+"ffn_up.weight");
            if(n<=8 && gate_w.type==up_w.type) {
                packed::swiglu(s,gate_w,up_w,normalized,gate,n,h,f);
            } else
#endif
            {
                linear(b+"ffn_gate",normalized,gate,h,f);
                linear(b+"ffn_up",normalized,up,h,f);
                activate<<<(n*f+255)/256,256,0,s>>>(gate,up,n*f,planes(f));
            }
            linear(b+"ffn_down",gate,x,f,h,false,true);
        }
        normalize("output_norm",true);
        check(cudaGetLastError(),"CUDA layer launch");
    }

    void run(std::span<const Input> batch,const Qwen2Config& c,
             const std::map<std::string,Weight>& weights,void* cache,size_t capacity) {
        unsigned n=unsigned(batch.size());
        if (!n || n>batch_limit) throw std::length_error("invalid CUDA group");
        upload(inputs.data,batch.data(),batch.size_bytes());
        // Only powers of two are captured. Irregular tails use ordinary launches.
        if ((n&(n-1))==0) {
            auto& exec=graphs[n];
            if(!exec) {
#ifdef SLIE_CUDA_PACKED
                if(n>=16) matrices.bind(stream);
#endif
                cudaGraph_t graph{};
                check(cudaStreamBeginCapture(stream,cudaStreamCaptureModeThreadLocal),"begin CUDA graph");
                try {
                    enqueue(stream,n,c,weights,cache,capacity);
                } catch (...) {
                    cudaStreamEndCapture(stream,&graph);
                    if(graph) cudaGraphDestroy(graph);
                    throw;
                }
                check(cudaStreamEndCapture(stream,&graph),"end CUDA graph");
                auto status=cudaGraphInstantiate(&exec,graph,nullptr,nullptr,0);
                cudaGraphDestroy(graph);
                check(status,"instantiate CUDA graph");
                ++captures;
            } else ++replays;
            check(cudaGraphLaunch(exec,nullptr),"launch CUDA graph");
        } else {
#ifdef SLIE_CUDA_PACKED
            if(n>=16) matrices.bind(nullptr);
#endif
            enqueue(nullptr,n,c,weights,cache,capacity);
        }
        largest=std::max(largest,n);
        if(n>=16) tiles+=7*c.layers;
        attention_calls+=c.layers;
    }
};
}
