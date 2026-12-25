#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "embedded.hpp"
#include "slie/qwen2.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <map>
#include <random>
#include <stdexcept>

using namespace std;
using namespace slie;
struct Matrix { uint32_t width,rows,stride,kind,bias,residual,tokens; };

int main(int argc,char** argv) try {
    const bool short_bench=argc==3 && string_view(argv[2])=="--bench-short";
    const bool page=argc==3 && string_view(argv[2])=="--bench-page";
    const bool k_bench=argc==3 && string_view(argv[2])=="--bench-k";
    if (argc<2 || argc>3 || (argc==3 && !page && !k_bench && !short_bench && string_view(argv[2])!="--bench")) return 2;
    const bool bench=argc==3 && string_view(argv[2])=="--bench";
    Qwen2 model(argv[1]);
    @autoreleasepool {
        auto device=MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        auto queue=[device newCommandQueue];
        auto options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        options.preprocessorMacros=@{@"SLIE_METAL_WIDE_SCALAR":@1};
        NSError* error=nil;
        auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:metal_source] options:options error:&error];
        if (!lib) throw runtime_error([[error localizedDescription] UTF8String]);
        auto pipeline=[&](NSString* name) {
            auto fn=[lib newFunctionWithName:name];
            auto state=[device newComputePipelineStateWithFunction:fn error:nil];
            if (!state || state.threadExecutionWidth!=32) throw runtime_error("invalid projection pipeline");
            return state;
        };
        auto small=pipeline(@"tile_product"),large=pipeline(@"tile_product64");
        auto narrow_k=pipeline(@"k_tile_product"),wide_k=pipeline(@"k_tile_product64");
        auto q5=pipeline(@"q5_tile_product"),q5wide=pipeline(@"q5_tile_product64");
        auto direct=pipeline(@"q5_direct64"),full=pipeline(@"q5_full_16_32");
        auto sharedQ5=pipeline(@"q5_full_16_64"),sharedK=pipeline(@"k_full_16_64");
        auto shared128=pipeline(@"k_full_16_128");
        auto fused=pipeline(@"q5_swiglu"),wideFused=pipeline(@"q5_swiglu128"),swiglu=pipeline(@"swiglu");
        mt19937 rng(923);
        auto buffer=[&](size_t count) {
            auto buf=[device newBufferWithLength:count*sizeof(float) options:MTLResourceStorageModeShared];
            if (!buf) throw runtime_error("buffer allocation failed");
            auto data=static_cast<float*>(buf.contents);
            for (size_t i=0;i<count;++i) data[i]=float(int(rng()%8193)-4096)/4096.f;
            return buf;
        };
        if (short_bench) {
            // Time the complete vocabulary head independently of attention,
            // scheduler activity and readback. Check every output before reporting.
            auto tensor=model.file().tensor("output.weight");
            if (tensor.type!="Q8_0") throw runtime_error("expected Q8_0 output head");
            auto raw=model.file().raw(tensor.name);
            auto weights=[device newBufferWithBytes:raw.data() length:raw.size() options:MTLResourceStorageModeShared];
            if (!weights) throw runtime_error("weight allocation failed");
            auto width=uint32_t(tensor.shape[0]),rows=uint32_t(tensor.shape[1]);
            auto input=buffer(12*width),a=buffer(12*rows),b=buffer(12*rows);
            auto original=pipeline(@"compact_batch");
            cout<<"streams,reference_us,candidate_us,outputs"<<endl;
            for (unsigned n:{4,5,6,9,10,11,12}) {
                auto changed=pipeline([NSString stringWithFormat:@"compact_%u",(n+1u)&~1u]);
                Matrix shape{width,rows,uint32_t(raw.size()/rows),8,0,0,n};
                vector<double> times[2];
                for (unsigned trial=0;trial<8;++trial) {
                    for (unsigned pass=0;pass<2;++pass) {
                        unsigned which=(trial+pass)%2;
                        auto cmd=[queue commandBuffer];
                        auto enc=[cmd computeCommandEncoder];
                        [enc setComputePipelineState:which ? changed : original];
                        [enc setBuffer:weights offset:0 atIndex:0];
                        [enc setBuffer:input offset:0 atIndex:1];
                        [enc setBuffer:which ? b : a offset:0 atIndex:2];
                        [enc setBuffer:weights offset:0 atIndex:3];
                        [enc setBytes:&shape length:sizeof(shape) atIndex:4];
                        for (unsigned j=0;j<4;++j)
                            [enc dispatchThreadgroups:MTLSizeMake(rows,which ? 1 : (n+7)/8,1)
                                threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                        [enc endEncoding];
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        double elapsed=1e6*(cmd.GPUEndTime-cmd.GPUStartTime)/4;
                        if (cmd.status!=MTLCommandBufferStatusCompleted || !(elapsed>0))
                            throw runtime_error("invalid output head timing");
                        if (trial) times[which].push_back(elapsed);
                    }
                    auto x=static_cast<float*>(a.contents);
                    if (memcmp(x,b.contents,sizeof(float)*rows*n) ||
                        !all_of(x,x+rows*n,[](float v){return isfinite(v);}))
                        throw runtime_error("output head mismatch");
                }
                for (auto& samples:times) sort(samples.begin(),samples.end());
                cout<<n<<','<<times[0][3]<<','<<times[1][3]<<','<<rows*n<<endl;
            }
            return 0;
        }
        // Compare every row, including bias and residual paths, to the
        // original eight-position implementation with a guarded output tail.
        if (!page && !bench && !k_bench) {
            map<uint32_t,string> examples;
            for (const auto& tensor:model.file().model().tensors)
                if (tensor.shape.size()==2 && tensor.shape[0]%32==0 &&
                    (tensor.kind==6 || tensor.kind==8 || tensor.kind==12 || tensor.kind==14))
                    examples.try_emplace(tensor.kind,tensor.name);
            for (const auto& [kind,name]:examples) {
                const auto& tensor=model.file().tensor(name);
                auto width=uint32_t(tensor.shape[0]);
                auto stride=uint32_t(tensor.bytes/tensor.shape[1]);
                auto rows=uint32_t(min<uint64_t>(2048,tensor.shape[1]));
                auto raw=model.file().raw(name);
                auto weights=[device newBufferWithBytes:raw.data() length:size_t(rows)*stride
                                  options:MTLResourceStorageModeShared];
                if (!weights) throw runtime_error("projection weight allocation failed");
                auto input=buffer(16*width),bias=buffer(rows),seed=buffer(17*rows);
                auto a=buffer(17*rows),b=buffer(17*rows);
                for (bool packed:{false,true}) {
                    if (packed && kind!=6 && kind!=8) continue;
                    auto reference=pipeline(packed ? @"compact_batch" : @"prefill_product");
                    for (unsigned tile:{4u,6u,10u,12u,14u,16u}) {
                        if (packed && tile>12) continue;
                        auto specialized=pipeline([NSString stringWithFormat:@"%@_%u",
                                                    packed ? @"compact" : @"prefill",tile]);
                        for (unsigned n=(tile==4 ? 4 : tile-1);n<=tile;++n) {
                            Matrix shape{width,rows,stride,kind,1,1,n};
                            auto cmd=[queue commandBuffer];
                            auto enc=[cmd computeCommandEncoder];
                            for (bool candidate:{false,true}) {
                                auto out=candidate ? b : a;
                                memcpy(out.contents,seed.contents,seed.length);
                                [enc setComputePipelineState:candidate ? specialized : reference];
                                [enc setBuffer:weights offset:0 atIndex:0];
                                [enc setBuffer:input offset:0 atIndex:1];
                                [enc setBuffer:out offset:0 atIndex:2];
                                [enc setBuffer:bias offset:0 atIndex:3];
                                [enc setBytes:&shape length:sizeof(shape) atIndex:4];
                                [enc dispatchThreadgroups:MTLSizeMake(rows,candidate ? 1 : (n+7)/8,1)
                                      threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                            }
                            [enc endEncoding];
                            [cmd commit];
                            [cmd waitUntilCompleted];
                            auto x=static_cast<float*>(a.contents);
                            auto y=static_cast<float*>(b.contents);
                            if (cmd.status!=MTLCommandBufferStatusCompleted ||
                                memcmp(x,y,a.length) ||
                                memcmp(y+n*rows,static_cast<float*>(seed.contents)+n*rows,(17-n)*rows*sizeof(float)) ||
                                !all_of(y,y+n*rows,[](float v){return isfinite(v);}))
                                throw runtime_error(name+" short projection mismatch at "+to_string(n));
                        }
                    }
                    cout<<"Checked "<<tensor.type<<" rows="<<rows<<" packed="<<packed<<endl;
                }
            }
            if (examples.size()!=4) throw runtime_error("missing pinned quantized projection fixture");
        }
        if (!page && !bench && !k_bench) {
            // A one-hot input selects exactly one decoded column. Exercise
            // every intra-block offset and rotate through the blocks in each
            // layer, independently of the generic Metal weight decoder.
            for (string projection:{"ffn_down","ffn_gate","ffn_up"}) {
                const bool q5_test=projection!="ffn_down";
                uint64_t checked=0;
                for (unsigned layer=0;layer<model.config().layers;++layer) @autoreleasepool {
                    const auto name="blk."+to_string(layer)+"."+projection+".weight";
                    const auto& tensor=model.file().tensor(name);
                    const auto width=uint32_t(tensor.shape[0]),rows=uint32_t(tensor.shape[1]);
                    const unsigned block=q5_test ? 32 : 256;
                    if ((q5_test ? tensor.kind!=6 : tensor.kind!=12 && tensor.kind!=14) || width%block || rows%8)
                        throw runtime_error("unexpected pinned projection format");
                    auto raw=model.file().raw(name);
                    auto weights=[device newBufferWithBytes:raw.data() length:raw.size()
                                               options:MTLResourceStorageModeShared];
                    if (!weights) throw runtime_error("projection allocation failed");
                    const uint32_t n=q5_test ? 64 : 256;
                    Matrix shape{width,rows,uint32_t(raw.size()/rows),tensor.kind,0,0,n};
                    auto input=buffer(n*width),out=buffer((n+1)*rows);
                    auto x=static_cast<float*>(input.contents),y=static_cast<float*>(out.contents);
                    fill_n(x,n*width,0.f);
                    auto column=[&](unsigned t){return ((t+layer)%(width/block))*block+t%block;};
                    for (unsigned t=0;t<n;++t) x[t*width+column(t)]=1.f;
                    vector<float> decoded(width),expected(n*rows);
                    for (unsigned row=0;row<rows;++row) {
                        model.file().decode(name,size_t(row)*width,decoded);
                        for (unsigned t=0;t<n;++t) expected[t*rows+row]=decoded[column(t)];
                    }
                    for (unsigned tile:{32u,64u}) {
                        if (q5_test && tile!=64) continue;
                        fill_n(y,(n+1)*rows,12345.f);
                        auto cmd=[queue commandBuffer];
                        auto enc=[cmd computeCommandEncoder];
                        [enc setComputePipelineState:q5_test ? direct : tile==32 ? narrow_k : wide_k];
                        [enc setBuffer:weights offset:0 atIndex:0];
                        [enc setBuffer:input offset:0 atIndex:1];
                        [enc setBuffer:out offset:0 atIndex:2];
                        [enc setBuffer:weights offset:0 atIndex:3];
                        [enc setBytes:&shape length:sizeof(shape) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(rows/8,n/tile,1)
                            threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                        [enc endEncoding];
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        if (cmd.status!=MTLCommandBufferStatusCompleted ||
                            !equal(expected.begin(),expected.end(),y) ||
                            !all_of(y+n*rows,y+(n+1)*rows,[](float v){return v==12345.f;}))
                            throw runtime_error(name+" decoded column or guard mismatch");
                        checked+=expected.size();
                    }
                }
                cout<<"Checked "<<checked<<" "<<projection<<" outputs against CPU decoded columns"<<endl;
            }
        }
        const map<string,uint32_t> kinds{{"F32",0},{"F16",1},{"BF16",30},{"Q5_0",6},{"Q8_0",8},{"Q4_K",12},{"Q6_K",14}};
        for (string name:{"blk.0.attn_q","blk.0.attn_k","blk.0.attn_v","blk.0.attn_output","blk.0.ffn_gate","blk.0.ffn_up","blk.0.ffn_down","blk.11.ffn_down"}) {
            auto tensor=model.file().tensor(name+".weight");
            const bool kblock=tensor.type=="Q4_K" || tensor.type=="Q6_K";
            if (k_bench && !kblock) continue;
            auto raw=model.file().raw(tensor.name);
            auto weights=[device newBufferWithBytes:raw.data() length:raw.size() options:MTLResourceStorageModeShared];
            if (!weights) throw runtime_error("weight allocation failed");
            auto width=uint32_t(tensor.shape[0]),rows=uint32_t(tensor.shape[1]);
            if (width%32 || rows%8) throw runtime_error("unaligned projection");
            for (unsigned n:{20,31,32,33,64,65,127,128,256}) {
                if (page && n!=64) continue;
                if (bench && n%64) continue;
                auto input=buffer(n*width),bias=buffer(rows),a=buffer(n*rows),b=buffer(n*rows);
                auto seed=buffer(n*rows);
                Matrix shape{width,rows,uint32_t(raw.size()/rows),kinds.at(tensor.type),uint32_t(name.find("attn")!=string::npos),uint32_t(name.find("down")!=string::npos),n};
                if (name=="blk.0.attn_output") shape.bias=0,shape.residual=1;
                const bool eligible=tensor.type=="Q5_0" && !shape.bias && !shape.residual && !(n%64);
                auto variant=[&](bool wide,bool specialized) {
                    if (!specialized) return wide ? large : small;
                    return kblock ? (wide ? wide_k : narrow_k) : (wide ? q5wide : q5);
                };
                auto run=[&](id<MTLComputePipelineState> pipelineState,id<MTLBuffer> out,
                             unsigned tile,unsigned channels=8,unsigned threads=32) {
                    memcpy(out.contents,seed.contents,out.length);
                    auto cmd=[queue commandBuffer];
                    auto enc=[cmd computeCommandEncoder];
                    [enc setComputePipelineState:pipelineState];
                    [enc setBuffer:weights offset:0 atIndex:0];
                    [enc setBuffer:input offset:0 atIndex:1];
                    [enc setBuffer:out offset:0 atIndex:2];
                    [enc setBuffer:bias offset:0 atIndex:3];
                    [enc setBytes:&shape length:sizeof(shape) atIndex:4];
                    unsigned repeats=page || bench || k_bench ? 12 : 1;
                    for (unsigned i=0;i<repeats;++i)
                        [enc dispatchThreadgroups:MTLSizeMake(rows/channels,(n+tile-1)/tile,1)
                            threadsPerThreadgroup:MTLSizeMake(threads,1,1)];
                    [enc endEncoding];
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    if (cmd.status!=MTLCommandBufferStatusCompleted) throw runtime_error("projection dispatch failed");
                    return 1e6*(cmd.GPUEndTime-cmd.GPUStartTime)/repeats;
                };
                if (argc==2 && !(rows%16) && !(n%64) &&
                    (eligible || (kblock && shape.residual && !shape.bias))) {
                    run(variant(true,true),a,64);
                    run(kblock ? sharedK : sharedQ5,b,64,16,64);
                    if (memcmp(a.contents,b.contents,a.length))
                        throw runtime_error(name+" shared 16x64 tile mismatch");
                    if (kblock && !(n%128) && shared128.maxTotalThreadsPerThreadgroup>=128) {
                        run(shared128,b,128,16,128);
                        if (memcmp(a.contents,b.contents,a.length))
                            throw runtime_error(name+" shared 16x128 tile mismatch");
                    }
                    if (eligible && fused.maxTotalThreadsPerThreadgroup>=64) {
                        // Use the same matrix for both operands so the reference
                        // gate and up projections are already in a and b.
                        auto result=buffer(n*rows);
                        auto cmd=[queue commandBuffer];
                        auto enc=[cmd computeCommandEncoder];
                        [enc setComputePipelineState:swiglu];
                        [enc setBuffer:a offset:0 atIndex:0];
                        [enc setBuffer:b offset:0 atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake(n*rows/32,1,1)
                            threadsPerThreadgroup:MTLSizeMake(32,1,1)];
                        const bool wide=n%128==0 && wideFused.maxTotalThreadsPerThreadgroup>=128;
                        const unsigned positions=wide ? 128 : 64;
                        [enc setComputePipelineState:wide ? wideFused : fused];
                        [enc setBuffer:weights offset:0 atIndex:0];
                        [enc setBuffer:weights offset:0 atIndex:1];
                        [enc setBuffer:input offset:0 atIndex:2];
                        [enc setBuffer:result offset:0 atIndex:3];
                        [enc setBytes:&shape length:sizeof(shape) atIndex:4];
                        [enc dispatchThreadgroups:MTLSizeMake(rows/16,n/positions,1)
                            threadsPerThreadgroup:MTLSizeMake(positions,1,1)];
                        [enc endEncoding];
                        [cmd commit];
                        [cmd waitUntilCompleted];
                        if (cmd.status!=MTLCommandBufferStatusCompleted || memcmp(a.contents,result.contents,a.length))
                            throw runtime_error(name+" fused Q5 SwiGLU mismatch");
                    }
                }
                if (eligible && argc==2 && rows%16==0) {
                    run(variant(true,true),a,64);
                    run(full,b,32,16);
                    if (memcmp(a.contents,b.contents,a.length))
                        throw runtime_error(name+" Q5_0 16x32 tile mismatch");
                }
                if (page || (eligible && !bench)) {
                    bool wide=rows>=4096;
                    bool special=kblock || tensor.type=="Q5_0";
                    vector<double> times[2];
                    for (int trial=0;trial<(page ? 8 : 1);++trial) {
                        for (int pass=0;pass<(eligible ? 2 : 1);++pass) {
                            int fast=eligible && (trial+pass)%2;
                            auto us=run(fast ? direct : variant(wide,special),fast ? b : a,wide ? 64 : 32);
                            if (page && !(us>0 && isfinite(us))) throw runtime_error("invalid page timing");
                            if (trial) times[fast].push_back(us);
                        }
                        if (eligible && memcmp(a.contents,b.contents,a.length))
                            throw runtime_error(name+" direct tile mismatch");
                    }
                    if (page) {
                        for (auto& t:times) sort(t.begin(),t.end());
                        cout<<name<<" "<<tensor.type<<" "<<n<<" "<<times[0][3];
                        if (eligible) cout<<" "<<times[1][3];
                        cout<<endl;
                        continue;
                    }
                }
                if (k_bench) {
                    for (bool wide:{false,true}) {
                        vector<double> elapsed[2];
                        for (unsigned trial=0;trial<8;++trial) {
                            for (unsigned pass=0;pass<2;++pass) {
                                auto which=(trial+pass)%2;
                                double us=run(variant(wide,which),which ? b : a,wide ? 64 : 32);
                                if (!(us>0 && isfinite(us))) throw runtime_error("invalid K tile timing");
                                if (trial) elapsed[which].push_back(us);
                            }
                            if (memcmp(a.contents,b.contents,a.length))
                                throw runtime_error(name+" K tile mismatch");
                        }
                        for (auto& samples:elapsed) sort(samples.begin(),samples.end());
                        cout<<name<<" "<<tensor.type<<" "<<n<<" "<<(wide ? 64 : 32)
                            <<" "<<elapsed[0][3]<<" "<<elapsed[1][3]<<endl;
                    }
                    continue;
                }
                vector<double> times[2];
                for (int i=0;i<(bench ? 8 : 1);++i) {
                    for (int k=0;k<2;++k) {
                        int which=(i+k)%2;
                        auto elapsed=run(variant(which,false),which ? b : a,which ? 64 : 32);
                        if (i) times[which].push_back(elapsed);
                    }
                    auto x=static_cast<float*>(a.contents),y=static_cast<float*>(b.contents);
                    for (size_t j=0;j<size_t(n)*rows;++j)
                        if (!isfinite(x[j]) || x[j]!=y[j]) throw runtime_error(name+" changed output");
                }
                if (!bench && (tensor.type=="Q5_0" || kblock)) {
                    for (bool wide:{false,true}) {
                        run(variant(wide,true),b,wide ? 64 : 32);
                        if (memcmp(a.contents,b.contents,a.length)) throw runtime_error(name+" specialized tile mismatch");
                    }
                }
                if (bench) {
                    for (auto& samples:times) sort(samples.begin(),samples.end());
                    cout<<name<<" "<<tensor.type<<" "<<n<<" "<<times[0][3]<<" "<<times[1][3]<<endl;
                }
            }
        }
    }
} catch (const exception& e) {
    cerr<<e.what()<<endl;
    return 1;
}
