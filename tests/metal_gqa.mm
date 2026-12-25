#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "embedded.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <random>
#include <stdexcept>
#include <vector>

using namespace std;
struct Attention { uint32_t heads,kv_heads,start; float base; uint32_t storage; };

int main(int argc,char** argv) try {
    const bool flash_bench=argc>=2 && string_view(argv[1])=="--bench-flash";
    const string_view precision=argc>1 ? argv[argc-1] : "";
    if (flash_bench && (argc!=3 || (precision!="--fp16" && precision!="--bf16" && precision!="--fp32")))
        throw invalid_argument("expected --bench-flash --fp16|--bf16|--fp32");
    const bool decode=argc==2 && string_view(argv[1])=="--decode-bench";
    const bool page=argc==2 && string_view(argv[1])=="--bench-page";
    const bool bench=flash_bench || page || decode || (argc==2 && string_view(argv[1])=="--bench");
    @autoreleasepool {
        auto device=MTLCreateSystemDefaultDevice();
        if (!device || device.maxThreadgroupMemoryLength<20480) return 77;
        auto queue=[device newCommandQueue];
        auto options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        const bool half_inputs=precision=="--fp16";
        const bool bf_inputs=precision=="--bf16";
        if (half_inputs) options.preprocessorMacros=@{@"SLIE_FP16":@1};
        if (bf_inputs) options.preprocessorMacros=@{@"SLIE_BF16":@1};
        // The scalar reference uses FP32 even for mixed matrix tests.
        const float tolerance=bf_inputs ? 0.012f : half_inputs ? 0.0015f : 0.0001f;
        bool native=getenv("SLIE_METAL_TENSOR") && string_view(getenv("SLIE_METAL_TENSOR"))=="1";
        if (native) {
            if (!half_inputs && !bf_inputs) throw invalid_argument("tensor tests require mixed precision");
            NSMutableDictionary* macros=[options.preprocessorMacros mutableCopy];
            macros[@"SLIE_TENSOR"]=@1;
            options.preprocessorMacros=macros;
        }
        NSError* error=nil;
        string source=string(metal_source)+R"(
kernel void pack_attention_test(device const float* input [[buffer(0)]],
                                device uchar* output [[buffer(1)]],
                                constant uint& tag [[buffer(2)]],
                                uint i [[thread_position_in_grid]]) {
    kv_store(output,i,input[i],tag);
}
)";
        auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()] options:options error:&error];
        if (!lib) throw runtime_error([[error localizedDescription] UTF8String]);
        auto pipeline=[&](NSString* name){
            auto fn=[lib newFunctionWithName:name];
            auto state=[device newComputePipelineStateWithFunction:fn error:nil];
            if (!state || state.threadExecutionWidth!=32) throw runtime_error("invalid attention pipeline");
            return state;
        };
        auto cooperative=native ? pipeline(@"flash_tensor") : nil;
        auto single=pipeline(@"causal"), grouped=pipeline(@"causal_grouped");
        auto flash=pipeline(@"flash_prefill"),compressed=pipeline(@"flash_packed");
        if (grouped.maxTotalThreadsPerThreadgroup<512 || single.maxTotalThreadsPerThreadgroup<512) return 77;
        auto allocate=[&](size_t bytes){
            auto buf=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!buf) throw runtime_error("allocation failed");
            return buf;
        };
        constexpr uint32_t capacity=64,limit=32768;
        const size_t bytes=capacity*16*64*sizeof(float);
        auto x=allocate(bytes),a=allocate(bytes),b=allocate(bytes);
        auto k=allocate(limit*128*sizeof(float)),v=allocate(k.length);
        auto table=allocate((capacity*3+limit/64)*4);
        mt19937 rng(341);
        for (auto buf : {x,k,v}) {
            auto p=static_cast<float*>(buf.contents);
            for (size_t i=0;i<buf.length/4;++i) p[i]=float(int(rng()%10001)-5000)/4096.f;
        }
        auto packed_k=allocate(k.length),packed_v=allocate(v.length);
        auto pack=pipeline(@"pack_attention_test");
        auto encode=[&](uint32_t tag) {
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            [enc setComputePipelineState:pack];
            for (bool key:{true,false}) {
                [enc setBuffer:key ? k : v offset:0 atIndex:0];
                [enc setBuffer:key ? packed_k : packed_v offset:0 atIndex:1];
                [enc setBytes:&tag length:sizeof(tag) atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(limit*128/32,1,1)
                    threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            }
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status!=MTLCommandBufferStatusCompleted) throw runtime_error("KV packing failed");
        };
        auto pages=static_cast<uint32_t*>(table.contents);
        for (unsigned i=0;i<limit/64;++i) pages[capacity*3+i]=64*((i*317)%512);
        auto compare=[&](uint32_t tag,uint32_t ratio,uint32_t length,bool mixed,uint32_t n){
            if (n>capacity || (decode && n*((length+63)/64)>limit/64))
                throw runtime_error("attention test exceeds page budget");
            auto heads=2*ratio;
            auto stripes=min(16u,(length+31)/32);
            for (uint32_t i=0;i<n;++i) {
                uint32_t end=mixed ? 1+rng()%length : length;
                pages[i*3]=(mixed || decode) ? end-1 : length-n+i;
                pages[i*3+1]=3*capacity+(decode ? i*((length+63)/64) : 0);
                pages[i*3+2]=(end+31)/32;
            }
            if (mixed) pages[0]=0,pages[2]=1;
            Attention cfg{heads,2,UINT32_MAX,10000,tag};
            auto run=[&](bool packed,bool tiled=false) {
                auto cmd=[queue commandBuffer];
                auto enc=[cmd computeCommandEncoder];
                // The grouped reduction needs at least four SIMD groups.
                const bool use_grouped=packed && !tiled && stripes>=4;
                bool tensor=tiled && native;
                [enc setComputePipelineState:tensor ? cooperative : tiled ? (tag ? compressed : flash) : use_grouped ? grouped : single];
                [enc setBuffer:x offset:0 atIndex:0];
                [enc setBuffer:packed_k offset:0 atIndex:1];
                [enc setBuffer:packed_v offset:0 atIndex:2];
                [enc setBuffer:packed ? b : a offset:0 atIndex:3];
                [enc setBytes:&cfg length:sizeof(cfg) atIndex:4];
                [enc setBuffer:table offset:0 atIndex:5];
                auto width=tensor ? 2*((ratio+1)/2) : use_grouped ? 2*((ratio+3)/4) : heads;
                unsigned repeats=decode ? 24 : page ? 12 : 1;
                for (unsigned j=0;j<repeats;++j)
                    [enc dispatchThreadgroups:MTLSizeMake(width,tiled ? n/((tensor || tag) ? 32 : 8) : n,1)
                        threadsPerThreadgroup:MTLSizeMake(tensor ? 256 : tiled ? (tag ? 128 : 32) : 32*stripes,1,1)];
                [enc endEncoding];
                [cmd commit];
                [cmd waitUntilCompleted];
                if (cmd.status!=MTLCommandBufferStatusCompleted) throw runtime_error("attention dispatch failed");
                double elapsed=1000*(cmd.GPUEndTime-cmd.GPUStartTime)/repeats;
                if (bench && !(elapsed>0)) throw runtime_error("missing GPU timing");
                return elapsed;
            };
            if (flash_bench) {
                if (tag && compressed.maxTotalThreadsPerThreadgroup<128)
                    throw runtime_error("compressed attention unavailable");
                vector<double> samples;
                run(true,true);
                for (unsigned i=0;i<9;++i) samples.push_back(run(true,true));
                sort(samples.begin(),samples.end());
                cout<<tag<<","<<length<<","<<samples[4]<<endl;
                return;
            }
            vector<double> old_ms,new_ms;
            for (int i=0;i<(bench ? 8 : 1);++i) {
                memset(a.contents,0xff,bytes);
                memset(b.contents,0xff,bytes);
                auto first=run(i%2!=0);
                auto second=run(i%2==0);
                if (i) {
                    old_ms.push_back(i%2 ? second : first);
                    new_ms.push_back(i%2 ? first : second);
                }
                auto y=static_cast<const float*>(a.contents);
                auto z=static_cast<const float*>(b.contents);
                for (size_t j=0;j<n*heads*64;++j) {
                    if (!isfinite(y[j]) || y[j]!=z[j]) {
                        cerr<<"tag "<<tag<<" ratio "<<ratio<<" length "<<length<<" index "<<j<<" "<<y[j]<<" vs "<<z[j]<<endl;
                        throw runtime_error("grouped attention mismatch");
                    }
                }
            }
            // Check every causal row, including rows with masked future
            // tokens in the same tile and non-contiguous physical pages.
            if (!bench && !mixed && (!tag || compressed.maxTotalThreadsPerThreadgroup>=128)) {
                memset(b.contents,0xff,bytes);
                run(true,true);
                auto y=static_cast<const float*>(a.contents);
                auto z=static_cast<const float*>(b.contents);
                for (size_t j=0;j<n*heads*64;++j)
                    if (!isfinite(z[j]) || abs(y[j]-z[j])>tolerance) {
                        cerr<<"tag "<<tag<<" length "<<length<<" index "<<j<<" "<<y[j]<<" vs "<<z[j]<<endl;
                        throw runtime_error("flash attention mismatch");
                    }
            }
            if (bench) {
                sort(old_ms.begin(),old_ms.end()); sort(new_ms.begin(),new_ms.end());
                if (decode) cout<<"streams "<<n<<" ";
                cout<<"tag "<<tag<<" context "<<length<<" single ms "<<old_ms[3]<<" grouped ms "<<new_ms[3]<<endl;
            }
        };
        if (flash_bench) {
            cout<<"kv_tag,context,median_ms"<<endl;
            for (unsigned tag:{0,1,2,3,4}) {
                encode(tag);
                for (unsigned length:{16384,32768}) compare(tag,7,length,false,capacity);
            }
            return 0;
        }
        if (page) {
            encode(1);
            for (unsigned length:{128,192,256,320,384,448,512}) compare(1,7,length,false,capacity);
            return 0;
        }
        if (decode) {
            encode(1);
            for (unsigned n:{4,6,8,9,10,11,12,16})
                for (unsigned length:{128,512,2048}) compare(1,7,length,false,n);
            return 0;
        }
        for (uint32_t tag:{0,1,2,3,4}) {
            encode(tag);
            if (bench) {
                for (uint32_t len:{128,512,2048,8192,32768}) compare(tag,7,len,false,capacity);
            } else {
                for (uint32_t ratio:{4,5,6,7,8}) {
                    for (uint32_t len:{97,255,480,481,512,513,1025}) compare(tag,ratio,len,true,capacity);
                }
                for (uint32_t ratio:{1,2,4,5,6,8}) compare(tag,ratio,128,false,capacity);
                for (uint32_t len:{32,64,96,512,1024,4096,8192,16384})
                    compare(tag,7,len,false,min(capacity,len));
                compare(tag,7,32768,false,capacity);
                cout<<"Grouped attention matched synthetic cases for tag "<<tag<<endl;
            }
        }
    }
} catch(const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
