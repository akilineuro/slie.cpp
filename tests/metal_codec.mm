#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "../src/pages.hpp"
#include "embedded.hpp"
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

using namespace slie;
using namespace std;

static void check(bool ok,const char* reason) {
    if (!ok) throw runtime_error(reason);
}

int main() try {
    @autoreleasepool {
        auto device=MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        auto queue=[device newCommandQueue];
        auto options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        string source=string(metal_source)+R"(
kernel void check_codec(device const float* x [[buffer(0)]],device uchar* encoded [[buffer(1)]],
                        device float* y [[buffer(2)]],constant uint& tag [[buffer(3)]],
                        uint i [[thread_position_in_grid]]) {
    kv_store(encoded,i,x[i],tag);
    threadgroup_barrier(mem_flags::mem_device);
    y[i]=kv_read(encoded,i,tag);
}
)";
        NSError* err=nil;
        auto library=[device newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()] options:options error:&err];
        if (!library) throw runtime_error([[err localizedDescription] UTF8String]);
        auto fn=[library newFunctionWithName:@"check_codec"];
        auto pipe=[device newComputePipelineStateWithFunction:fn error:&err];
        check(pipe && pipe.threadExecutionWidth==32,"codec pipeline");
        constexpr size_t n=4096;
        auto allocate=[&](size_t bytes) {
            auto buffer=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            check(buffer!=nil,"codec allocation");
            return buffer;
        };
        auto input=allocate(n*sizeof(float)),output=allocate(n*sizeof(float));
        auto x=static_cast<float*>(input.contents);
        for (uint32_t test:{2,3,4,5}) {
            const bool invalid=test==5;
            uint32_t tag=invalid ? 4 : test;
            KVLayout layout(tag==2 ? KVFormat::Int8 : tag==3 ? KVFormat::Int4 : KVFormat::FP8E4M3FN,n);
            KVPage reference(make_shared<atomic<uint64_t>>(0),layout,1);
            // Include zeros, ties, signs, different adjacent block scales and both endpoints.
            for (size_t i=0;i<n;++i) {
                int block=int(i/layout.block);
                float bound=tag==2 ? 127.f : 7.f;
                float v=i%layout.block==0 ? (block%2 ? bound : -bound)
                       : float(int(i%25)-12)*.5f;
                x[i]=block%7==0 ? 0.f : ldexp(v,block%21-10);
            }
            if (tag==4) {
                for (size_t i=0;i<n;++i) {
                    auto index=i%127;
                    float value=cpu::e4m3fn_table[index];
                    if (index<126 && (i/254)%4!=0) {
                        value=(value+cpu::e4m3fn_table[index+1])/2;
                        if ((i/254)%4==2) value=nextafterf(value,0.f);
                        if ((i/254)%4==3) value=nextafterf(value,448.f);
                    }
                    x[i]=(i/127)%2 ? -value : value;
                }
            }
            reference.write(0,{x,n});
            vector<float> scratch(n);
            auto expected=reference.read(0,scratch.data());
            if (invalid) {
                const float bad[]={NAN,INFINITY,-INFINITY,449.f,-449.f};
                for (size_t i=0;i<n;++i) x[i]=bad[i%5];
            }
            auto encoded=allocate(layout.row_bytes);
            memset(encoded.contents,0xcd,layout.row_bytes);
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            [enc setBuffer:input offset:0 atIndex:0];
            [enc setBuffer:encoded offset:0 atIndex:1];
            [enc setBuffer:output offset:0 atIndex:2];
            [enc setBytes:&tag length:sizeof(tag) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n/32,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            check(cmd.status==MTLCommandBufferStatusCompleted,"codec dispatch");
            auto bytes=static_cast<const uint8_t*>(encoded.contents);
            if (invalid) {
                auto y=static_cast<const float*>(output.contents);
                for (size_t i=0;i<n;++i) check(bytes[i]==127 && isnan(y[i]),"FP8 invalid input");
                continue;
            }
            size_t payload=tag==2 ? 32 : 8;
            if (tag==4) {
                check(!memcmp(bytes,reference.packed.data(),n),"FP8 code mismatch");
                check(!memcmp(output.contents,expected,n*sizeof(float)),"FP8 decode mismatch");
            } else for (size_t b=0;b<layout.blocks;++b) {
                auto src=bytes+b*(4+payload);
                auto codes=tag==2 ? reinterpret_cast<const uint8_t*>(reference.quant.data()) : reference.packed.data();
                check(!memcmp(src,&reference.scales[b],4),"scale mismatch");
                check(!memcmp(src+4,codes+b*payload,payload),"code mismatch");
            }
            auto y=static_cast<const float*>(output.contents);
            for (size_t i=0;i<n;++i) check(y[i]==expected[i],"decoded value mismatch");
            cout<<layout.blocks<<" blocks, "<<n<<" decoded values matched CPU"<<endl;
        }
    }
} catch(const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
