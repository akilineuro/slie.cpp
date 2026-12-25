// Included in slie::discrete::tensor. MMA m16n8k16 uses groups of four
// lanes per row. Each lane owns a pair of columns in each 8x8 quadrant.
namespace tiled {
constexpr unsigned splits=8;
struct Pair { unsigned hi,lo; };
__device__ inline Pair split_pair(float a,float b) {
    half2 h=__floats2half2_rn(a,b);
    float2 r=__half22float2(h);
    half2 l=__floats2half2_rn(a-r.x,b-r.y);
    Pair bits;
    static_assert(sizeof(half2)==sizeof(unsigned));
    memcpy(&bits.hi,&h,sizeof(h));
    memcpy(&bits.lo,&l,sizeof(l));
    return bits;
}
// FP16 cache entries already represent the exact high component.
__device__ inline Pair split_pair(half a,half b) {
    half2 h=__halves2half2(a,b);
    Pair bits{};
    memcpy(&bits.hi,&h,sizeof(h));
    return bits;
}
__device__ inline Pair split_pair(__nv_bfloat16 a,__nv_bfloat16 b) {
    return split_pair(float(a),float(b));
}
__device__ inline void mma(float* c,unsigned a,unsigned b,unsigned d,unsigned e,
                           unsigned x,unsigned y) {
#if __CUDA_ARCH__ >= 800
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]),"+f"(c[1]),"+f"(c[2]),"+f"(c[3])
                 : "r"(a),"r"(b),"r"(d),"r"(e),"r"(x),"r"(y));
#endif
}
__device__ inline void product(float* c,const Pair* a,Pair x,Pair y) {
    mma(c,a[0].hi,a[1].hi,a[2].hi,a[3].hi,x.hi,y.hi);
    mma(c,a[0].lo,a[1].lo,a[2].lo,a[3].lo,x.hi,y.hi);
    mma(c,a[0].hi,a[1].hi,a[2].hi,a[3].hi,x.lo,y.lo);
}

// Each warp streams one partition of 16-key pages through a 16-row tile
// (four positions x four related query heads). Split at private page maps,
// including when a captured graph is replayed with different request sizes.
template<class KV>
__global__ void attention64(const Input* rows,const float* q,const KV* keys,
                            const KV* values,float* parts,unsigned heads,unsigned kv,
                            unsigned n,unsigned group,unsigned tiles) {
    const unsigned lane=threadIdx.x%32,r=lane/4,c=2*(lane%4);
    const unsigned kh=blockIdx.x/tiles,head=(blockIdx.x%tiles)*4+r%4;
    const unsigned part=blockIdx.z*4+threadIdx.x/32;
    const unsigned end=min(n,blockIdx.y*4+4);
    for(unsigned start=blockIdx.y*4;start<end;) {
        const auto meta=rows[start];
        unsigned stop=start+1;
        while(stop<end && rows[stop].pages.slots==meta.pages.slots) ++stop;
        const unsigned last=rows[stop-1].pos;
        unsigned id[2],pos[2];
        bool valid[2];
        Pair query[4][4];
        #pragma unroll
        for(unsigned i=0;i<2;++i) {
            unsigned row=start+r/4+i*2;
            valid[i]=row<stop && head<group;
            id[i]=valid[i] ? row*heads+kh*group+head : start*heads;
            pos[i]=valid[i] ? rows[row].pos : last;
            #pragma unroll
            for(unsigned d=0;d<8;++d) {
                auto p=q+id[i]*64+d*8+c;
                query[d/2][2*(d%2)+i]=split_pair(p[0],p[1]);
            }
        }
        float peak[2]={-CUDART_INF_F,-CUDART_INF_F},sum[2]={},acc[8][4]={};
        for(unsigned t=part*16;t<=last;t+=16*splits) {
            // Pages are physically contiguous only within each 16-token tile.
            const size_t base=meta.pages(t)*kv+kh*64;
            float score[2][4]={};
            #pragma unroll
            for(unsigned j=0;j<2;++j) {
                auto p=keys+base+min(r+8*j,last-t)*kv+c;
                #pragma unroll
                for(unsigned d=0;d<4;++d) {
                    auto a=p+16*d;
                    product(score[j],query[d],split_pair(a[0],a[1]),split_pair(a[8],a[9]));
                }
            }
            Pair prob[4];
            #pragma unroll
            for(unsigned i=0;i<2;++i) {
                float m=peak[i];
                #pragma unroll
                for(unsigned j=0;j<2;++j) {
                    #pragma unroll
                    for(unsigned b=0;b<2;++b) {
                        float& x=score[j][i*2+b];
                        x=t+j*8+c+b<=pos[i] ? x*0.125f : -CUDART_INF_F;
                        m=fmaxf(m,x);
                    }
                }
                m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,1));
                m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,2));
                // A partition may contain no causal keys for the earlier rows.
                float ref=m==-CUDART_INF_F ? 0.f : m;
                float scale=__expf(peak[i]-ref);
                peak[i]=m;
                float add=0;
                #pragma unroll
                for(unsigned j=0;j<2;++j) {
                    float x=__expf(score[j][i*2]-ref),y=__expf(score[j][i*2+1]-ref);
                    prob[2*j+i]=split_pair(x,y);
                    add+=x+y;
                }
                sum[i]=sum[i]*scale+add;
                #pragma unroll
                for(unsigned d=0;d<8;++d) {
                    acc[d][2*i]*=scale;
                    acc[d][2*i+1]*=scale;
                }
            }
            auto v=values+base+r;
            #pragma unroll
            for(unsigned d=0;d<8;++d) {
                auto p=v+d*8;
                Pair a=split_pair(p[min(c,last-t)*kv],p[min(c+1,last-t)*kv]);
                Pair b=split_pair(p[min(c+8,last-t)*kv],p[min(c+9,last-t)*kv]);
                product(acc[d],prob,a,b);
            }
        }
        #pragma unroll
        for(unsigned i=0;i<2;++i) {
            sum[i]+=__shfl_xor_sync(0xffffffffu,sum[i],1);
            sum[i]+=__shfl_xor_sync(0xffffffffu,sum[i],2);
            if(valid[i]) {
                auto dst=parts+(id[i]*splits+part)*66;
                #pragma unroll
                for(unsigned d=0;d<8;++d) {
                    dst[d*8+c]=acc[d][2*i];
                    dst[d*8+c+1]=acc[d][2*i+1];
                }
                if(!c) { dst[64]=peak[i]; dst[65]=sum[i]; }
            }
        }
        start=stop;
    }
}
}
