// Distinguish operand rounding from accumulator rounding on the target GPU.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "embedded.hpp"
#include <iostream>
#include <stdexcept>

int main() try {
    @autoreleasepool {
        auto device=MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        auto queue=[device newCommandQueue];
        std::string source=std::string(metal_source)+R"(
kernel void check_mma(device float* result [[buffer(0)]]) {
    auto a=make_filled_simdgroup_matrix<float,8,8>(1.f+1.f/1024.f+1.f/4096.f);
    auto b=make_filled_simdgroup_matrix<float,8,8>(1.f);
    auto sum=make_filled_simdgroup_matrix<float,8,8>(0.f);
    mma(sum,a,b);
    a=make_filled_simdgroup_matrix<float,8,8>(1.f/4096.f);
    // Each increment is below half an FP16 ulp at eight.
    for (uint i=0;i<256;++i) mma(sum,a,b);
    simdgroup_store(sum,result,8);
}
)";
        for (NSString* key in @[@"SLIE_FP16",@"SLIE_BF16"]) {
            auto opts=[MTLCompileOptions new];
            opts.mathMode=MTLMathModeSafe;
            opts.preprocessorMacros=@{key:@1};
            NSError* error=nil;
            auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:source.c_str()]
                                         options:opts error:&error];
            if (!lib) throw std::runtime_error(error.localizedDescription.UTF8String);
            auto pipe=[device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"check_mma"] error:&error];
            if (!pipe) throw std::runtime_error(error.localizedDescription.UTF8String);
            auto out=[device newBufferWithLength:64*sizeof(float) options:MTLResourceStorageModeShared];
            if (!out) throw std::runtime_error("precision output allocation failed");
            auto cmd=[queue commandBuffer];
            auto enc=[cmd computeCommandEncoder];
            [enc setComputePipelineState:pipe];
            [enc setBuffer:out offset:0 atIndex:0];
            [enc dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status!=MTLCommandBufferStatusCompleted) throw std::runtime_error("precision dispatch failed");
            float expected=[key isEqualToString:@"SLIE_FP16"] ? 8.5078125f : 8.5f;
            auto data=static_cast<const float*>(out.contents);
            for (unsigned i=0;i<64;++i)
                if (data[i]!=expected) throw std::runtime_error("incorrect operand or accumulation precision");
            std::cout<<key.UTF8String<<" with FP32 accumulation passed"<<std::endl;
        }
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
