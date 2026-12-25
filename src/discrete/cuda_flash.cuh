// Included inside slie::discrete::tensor. A warp owns up to four query
// heads of one token. Four eight-lane groups stream different KV positions.
// Keep the score reduction, online softmax and weighted values in registers.
// No other request's page table participates, even for mixed graph replays.
template<unsigned Heads,class KV>
__global__ void flash_gqa64(const Input* rows,const float* q,const KV* keys,
                            const KV* values,float* out,unsigned heads,unsigned kv,
                            unsigned n,unsigned group,unsigned tiles) {
    const unsigned row=blockIdx.y*4+threadIdx.x/32;
    if(row>=n) return;
    const auto meta=rows[row];
    const unsigned lane=threadIdx.x%32,part=lane/8,col=(lane%8)*4;
    const unsigned kh=blockIdx.x/tiles,first=(blockIdx.x%tiles)*Heads;
    const unsigned base=(row*heads+kh*group+first)*64+col;
    float query[Heads][8],acc[Heads][8]={},peak[Heads],sum[Heads]={};
    #pragma unroll
    for(unsigned h=0;h<Heads;++h) {
        peak[h]=-CUDART_INF_F;
        #pragma unroll
        for(unsigned j=0;j<8;++j)
            query[h][j]=first+h<group ? q[base+h*64+(j/4)*32+j%4] : 0.f;
    }
    for(unsigned t=0;t<=meta.pos;t+=4) {
        const bool valid=t+part<=meta.pos;
        const size_t idx=meta.pages(valid?t+part:t)*kv+kh*64+col;
        float k[8],v[8];
        #pragma unroll
        for(unsigned j=0;j<8;++j) {
            k[j]=keys[idx+(j/4)*32+j%4];
            v[j]=values[idx+(j/4)*32+j%4];
        }
        #pragma unroll
        for(unsigned h=0;h<Heads;++h) {
            float score=0;
            #pragma unroll
            for(unsigned j=0;j<8;++j) score+=query[h][j]*k[j];
            #pragma unroll
            for(int d=4;d;d/=2) score+=__shfl_xor_sync(0xffffffffu,score,d);
            score*=0.125f;
            if(valid) {
                float m=fmaxf(peak[h],score);
                float old=__expf(peak[h]-m),p=__expf(score-m);
                sum[h]=old*sum[h]+p;
                peak[h]=m;
                #pragma unroll
                for(unsigned j=0;j<8;++j) acc[h][j]=old*acc[h][j]+p*v[j];
            }
        }
    }
    #pragma unroll
    for(unsigned h=0;h<Heads;++h) {
        if(first+h>=group) break;
        float m=peak[h];
        m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,16));
        m=fmaxf(m,__shfl_xor_sync(0xffffffffu,m,8));
        const float scale=__expf(peak[h]-m);
        float total=sum[h]*scale;
        total+=__shfl_xor_sync(0xffffffffu,total,16);
        total+=__shfl_xor_sync(0xffffffffu,total,8);
        #pragma unroll
        for(unsigned j=0;j<8;++j) {
            float x=acc[h][j]*scale;
            x+=__shfl_xor_sync(0xffffffffu,x,16);
            x+=__shfl_xor_sync(0xffffffffu,x,8);
            if(!part) out[base+h*64+(j/4)*32+j%4]=x/total;
        }
    }
}
