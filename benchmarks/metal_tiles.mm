// Profile warm projection kernels in isolation using actual GGUF rows.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "embedded.hpp"
#include "slie/qwen2.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <cstdlib>
#include <iostream>
#include <map>
#include <tuple>

using namespace std;
using namespace slie;
using Buffer=id<MTLBuffer>;
using Pipeline=id<MTLComputePipelineState>;
struct Matrix { uint32_t width,rows,stride,kind,bias,residual,tokens; };

int main(int argc,char** argv) try {
    @autoreleasepool {
        if (argc!=3) throw invalid_argument("usage: slie-tile-bench FILE 64|256");
        string count=argv[2];
        if (count!="64" && count!="256") throw invalid_argument("expected 64 or 256 tokens");
        uint32_t tokens=stoul(count);
        Qwen2 checkpoint(argv[1]);
        const auto& model=checkpoint.file();
        auto device=MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        auto queue=[device newCommandQueue];
        auto options=[MTLCompileOptions new];
        options.mathMode=MTLMathModeSafe;
        if (auto mode=std::getenv("SLIE_METAL_COMPUTE")) {
            if (string_view(mode)=="fp16") options.preprocessorMacros=@{@"SLIE_FP16":@1};
            else if (string_view(mode)=="bf16") options.preprocessorMacros=@{@"SLIE_BF16":@1};
            else if (string_view(mode)!="fp32") throw invalid_argument("unknown compute precision");
        }
        const auto* mode=std::getenv("SLIE_METAL_MATMUL");
        bool native=mode && string_view(mode)=="1";
        if (native) {
            if (!options.preprocessorMacros.count) throw invalid_argument("select fp16 or bf16");
            NSMutableDictionary* macros=[options.preprocessorMacros mutableCopy];
            macros[@"SLIE_MATMUL"]=@1;
            options.preprocessorMacros=macros;
        }
        NSError* error=nil;
        auto library=[device newLibraryWithSource:[NSString stringWithUTF8String:metal_source] options:options error:&error];
        if (!library) throw runtime_error(error.localizedDescription.UTF8String);
        auto pipeline=[&](string name)->Pipeline {
            NSError* err=nil;
            auto fn=[library newFunctionWithName:[NSString stringWithUTF8String:name.c_str()]];
            if (!fn) throw runtime_error(name);
            auto p=[device newComputePipelineStateWithFunction:fn error:&err];
            if (!p) throw runtime_error(err.localizedDescription.UTF8String);
            if (p.threadExecutionWidth!=32) throw runtime_error("unsupported SIMD width");
            return p;
        };
        auto buffer=[&](size_t bytes)->Buffer {
            auto b=[device newBufferWithLength:bytes options:MTLResourceStorageModeShared];
            if (!b) throw runtime_error("allocation");
            return b;
        };
        using Key=tuple<string,uint64_t,uint64_t,bool,bool>;
        map<Key,vector<const Tensor*>> shapes;
        for (auto& t:model.model().tensors) {
            if (!t.name.starts_with("blk.") || !t.fits_rank(2) || t.shape[1]<=1) continue;
            bool bias=t.name.ends_with("attn_q.weight") || t.name.ends_with("attn_k.weight") || t.name.ends_with("attn_v.weight");
            bool residual=t.name.ends_with("ffn_down.weight") || t.name.ends_with("attn_output.weight");
            shapes[{t.type,t.shape[0],t.shape[1],bias,residual}].push_back(&t);
        }
        if (shapes.empty()) throw runtime_error("no transformer matrices");
        cout<<"tokens,type,width,rows,bias,residual,count,kernel,median_us,weighted_ms\n";
        for (auto& [key,list]:shapes) @autoreleasepool {
            // GGUF tensor order is arbitrary. Fused kernels consume one
            // matched gate/up pair per dispatch, not one dispatch per weight.
            const Tensor* gate=nullptr;
            const Tensor* paired_up=nullptr;
            size_t pairs=0;
            for (const auto* candidate:list) {
                constexpr string_view suffix="ffn_gate.weight";
                if (!candidate->name.ends_with(suffix)) continue;
                auto name=candidate->name.substr(0,candidate->name.size()-suffix.size())+"ffn_up.weight";
                auto it=find_if(list.begin(),list.end(),[&](const Tensor* item){return item->name==name;});
                if (it==list.end()) continue;
                ++pairs;
                if (!gate) {
                    gate=candidate;
                    paired_up=*it;
                }
            }
            auto& t=gate ? *gate : *list.front();
            const auto [type,width,rows,bias,residual]=key;
            if (!width || width%32 || rows%8 || width>65536 || rows>65536 ||
                t.bytes/rows>UINT32_MAX || (type!="Q5_0" && type!="Q8_0" && type!="Q4_K" && type!="Q6_K"))
                throw invalid_argument("unsupported shape or encoding");
            Matrix m{uint32_t(width),uint32_t(rows),uint32_t(t.bytes/rows),t.kind,bias,residual,tokens};
            auto bytes=model.raw(t.name);
            auto w=buffer(bytes.size());
            memcpy(w.contents,bytes.data(),bytes.size());
            auto x=buffer(tokens*width*4),b=buffer(rows*4);
            auto fill=[](Buffer data) {
                auto v=static_cast<float*>(data.contents);
                for (size_t i=0;i<data.length/4;++i) v[i]=float(int((i*7919)%997)-498)/256.f;
            };
            fill(x); fill(b);
            bool wide=rows>=896 && (tokens>=128 || rows>=4096);
            string base=type=="Q5_0"?"q5_tile_product":type=="Q8_0"?"tile_product":"k_tile_product";
            if (wide) base+="64";
            struct Variant {string name; size_t columns,positions;};
            vector<Variant> variants{{base,8,wide?64u:32u}};
            Buffer up=w;
            if (native && rows%64==0) variants.push_back({"tensor_linear",64,64});
            if (type=="Q5_0" && !bias && !residual && rows>=4096 && rows%16==0) {
                variants.push_back({"q5_full_16_32",16,32});
                variants.push_back({"q5_full_16_64",16,64});
                if (tokens%128==0 && paired_up) {
                    auto second=model.raw(paired_up->name);
                    up=buffer(second.size());
                    memcpy(up.contents,second.data(),second.size());
                    variants.push_back({"q5_swiglu",16,64});
                    variants.push_back({"q5_swiglu128",16,128});
                    if (native && rows%64==0) {
                        variants.push_back({"tensor_swiglu",64,64});
                        variants.push_back({"tensor_swiglu128",64,128});
                    }
                }
            }
            if ((type=="Q4_K" || type=="Q6_K") && residual && !bias && width%256==0) {
                if (rows%16==0) {
                    variants.push_back({"k_full_16_64",16,64});
                    if (tokens%128==0) variants.push_back({"k_full_16_128",16,128});
                }
                string prefix=type=="Q4_K" ? "q4_planes" : "q6_planes";
                variants.push_back({prefix+"32",8,32});
                variants.push_back({prefix+"64",8,64});
            }
            vector<float> reference(rows*tokens),native_gate;
            vector<vector<double>> samples(variants.size());
            NSMutableArray* pipes=[NSMutableArray array];
            for (const auto& v:variants) [pipes addObject:pipeline(v.name)];
            auto out=buffer(tokens*rows*4);
            for (size_t sample=0;sample<=9;++sample) {
                for (size_t pass=0;pass<variants.size();++pass) @autoreleasepool {
                    const auto index=(sample+pass)%variants.size();
                    const auto& v=variants[index];
                    Pipeline pipe=pipes[index];
                    auto& times=samples[index];
                    fill(out);
                    auto cmd=[queue commandBuffer];
                    auto enc=[cmd computeCommandEncoder];
                    [enc setComputePipelineState:pipe];
                    [enc setBuffer:w offset:0 atIndex:0];
                    const bool fused=v.name.find("swiglu")!=string::npos;
                    [enc setBuffer:fused ? up : x offset:0 atIndex:1];
                    [enc setBuffer:fused ? x : out offset:0 atIndex:2];
                    [enc setBuffer:fused ? out : b offset:0 atIndex:3];
                    [enc setBytes:&m length:sizeof(m) atIndex:4];
                    const int repeats=sample?8:1;
                    for (int i=0;i<repeats;++i)
                        [enc dispatchThreadgroups:MTLSizeMake(rows/v.columns,tokens/v.positions,1)
                           threadsPerThreadgroup:MTLSizeMake(v.columns==64 ? 2*v.positions : v.columns==16 ? v.positions : 32,1,1)];
                    [enc endEncoding];
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    if (cmd.status!=MTLCommandBufferStatusCompleted) throw runtime_error("dispatch");
                    if (sample) {
                        double us=(cmd.GPUEndTime-cmd.GPUStartTime)*1e6/repeats;
                        if (!(us>0 && isfinite(us))) throw runtime_error("no GPU timing");
                        times.push_back(us);
                    } else {
                        auto data=static_cast<const float*>(out.contents);
                        for (size_t i=0;i<reference.size();++i) if (!isfinite(data[i])) throw runtime_error("nonfinite");
                        if (v.name==base || v.name=="q5_swiglu") memcpy(reference.data(),data,out.length);
                        else if (v.columns==64) {
                            if (v.name=="tensor_swiglu") native_gate.assign(data,data+reference.size());
                            if (v.name=="tensor_swiglu128" && (native_gate.size()!=reference.size() ||
                                memcmp(native_gate.data(),data,out.length))) throw runtime_error("wide gate mismatch");
                            double diff=0,norm=0;
                            for (size_t j=0;j<reference.size();++j) {
                                double d=double(data[j])-reference[j];
                                diff+=d*d;
                                norm+=double(reference[j])*reference[j];
                            }
                            double relative=sqrt(diff/max(norm,1e-30));
                            cerr<<type<<" "<<width<<"x"<<rows<<" "<<v.name<<" relative L2 "<<relative<<endl;
                            if (!(relative<0.0005)) throw runtime_error("tensor projection mismatch");
                        }
                        else if (memcmp(reference.data(),data,out.length)) throw runtime_error("projection mismatch");
                    }
                }
            }
            for (size_t index=0;index<variants.size();++index) {
                const auto& v=variants[index];
                auto& times=samples[index];
                sort(times.begin(),times.end());
                const size_t count=v.name.find("swiglu")!=string::npos ? pairs : list.size();
                cout<<tokens<<','<<type<<','<<width<<','<<rows<<','<<bias<<','<<residual<<','<<count<<','
                    <<v.name<<','<<times[4]<<','<<times[4]*count/1000<<endl;
            }
        }
    }
} catch (const exception& e) { cerr<<e.what()<<endl; return 1; }
