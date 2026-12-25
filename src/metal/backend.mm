#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "slie/metal.hpp"
#include "slie/sampling.hpp"
#include "embedded.hpp"
#include "../snapshot.hpp"
#include "../pages.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <chrono>
#include <thread>
#include <unistd.h>
#include <sys/resource.h>
#include <mach/mach.h>
#include <stdexcept>

namespace slie {
namespace {
using namespace std;
using Buffer = id<MTLBuffer>;
using Pipeline = id<MTLComputePipelineState>;
using Device = id<MTLDevice>;
using Encoder = id<MTLComputeCommandEncoder>;
constexpr size_t tile=64;

struct Matrix { uint32_t width,rows,stride,kind,bias,residual,tokens; };
struct Norm { uint32_t width; float epsilon; };
struct Attention { uint32_t heads,kv_heads,start; float base; uint32_t storage=0; };
struct AdapterShape { uint32_t hidden,vocab,rank,last; float scale; uint32_t positive,component; float minimum; };
struct Weight { Buffer data; Matrix layout; size_t offset; };

void require(bool ok, const string& message) {
    if (!ok) throw runtime_error(message);
}

string reason(NSError* error) {
    return error ? string([[error localizedDescription] UTF8String]) : "allocation failed";
}

Buffer allocate(Device device, size_t bytes, bool shared=false) {
    if (!bytes || bytes>device.maxBufferLength) throw length_error("unsupported Metal buffer size");
    auto mode=shared ? MTLResourceStorageModeShared : MTLResourceStorageModePrivate;
    Buffer buf=[device newBufferWithLength:bytes options:mode];
    require(buf!=nil,"Metal buffer allocation failed");
    return buf;
}

// Diagnostic samples are opt-in. GPU allocation and resident process
// memory can overlap on unified memory and must not be summed.
void memory_sample(Device device,const char* stage,size_t payload=0) {
    if (!getenv("SLIE_METAL_MEMORY")) return;
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t count=MACH_TASK_BASIC_INFO_COUNT;
    rusage usage{};
    if (task_info(mach_task_self(),MACH_TASK_BASIC_INFO,reinterpret_cast<task_info_t>(&info),&count)!=KERN_SUCCESS ||
        getrusage(RUSAGE_SELF,&usage)!=0) return;
    fprintf(stderr,"SLIE memory %s payload=%zu resident=%llu peak=%ld metal=%llu\n",
            stage,payload,(unsigned long long)info.resident_size,usage.ru_maxrss,
            (unsigned long long)device.currentAllocatedSize);
}

Buffer mapped_weights(Device device,const MappedModel& file) {
    require(device.hasUnifiedMemory,"mapped Metal weights require unified memory");
    const size_t page=static_cast<size_t>(getpagesize());
    const auto owner=file.pin();
    const size_t n=file.bytes().size();
    require(n && n<=SIZE_MAX-(page-1) && reinterpret_cast<uintptr_t>(owner.get())%page==0,
            "unaligned or oversized GGUF mapping");
    // mmap covers the partial final page. Tensor bounds still use the real file size.
    const size_t length=((n+page-1)/page)*page;
    require(length<=device.maxBufferLength,"GGUF mapping exceeds Metal buffer limit");
    // Metal's API takes void*. All weight arguments are read-only in the shaders.
    // The block retains the original mapping, including across queued GPU work.
    Buffer buffer=[device newBufferWithBytesNoCopy:const_cast<uint8_t*>(owner.get())
                     length:length options:MTLResourceStorageModeShared
                     deallocator:^(void*,NSUInteger){ (void)owner; }];
    require(buffer!=nil,"Metal cannot use the GGUF mapping");
    return buffer;
}

void dispatch(Encoder enc, Pipeline pipeline, size_t groups, size_t rows=1) {
    [enc setComputePipelineState:pipeline];
    [enc dispatchThreadgroups:MTLSizeMake(groups,rows,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
}
}

struct MetalModel::Impl {
    Device device;
    id<MTLCommandQueue> queue;
    Qwen2Config config;
    Digest checkpoint;
    Pipeline qkv,kfull,k128,q5shared,gate_up,gate_up128=nil,flash=nil,flash_packed=nil,flash_tensor=nil;
    Pipeline tensor_linear=nil,tensor_swiglu=nil,tensor_swiglu128=nil;
    string compute="fp32";
    size_t solo_pages=4;
    Pipeline probe_row,adapter_project,adapter_filter,adapter_add;
    map<string,Weight> weights;
    Pipeline product,tiled,tiled64,q5tile,q5tile64,q5full,q5direct,ktile,ktile64,compact,k_product,lookup,rms,rms_last,swiglu,rotary,causal,grouped_causal,decode_store;

    struct Projection {
        Pipeline packed,plain;
    };
    // Index by the number of positions sharing one unpacked weight row.
#ifdef SLIE_METAL_WIDE_SCALAR
    static constexpr unsigned scalar_limit=15;
#else
    static constexpr unsigned scalar_limit=12;
#endif
    array<Projection,17> projections{};
    void short_product(Encoder enc,const Matrix& shape,bool packed) const {
        // The experimental path only changes the scalar loop. At sixteen
        // positions both paths use two full eight-position groups.
        const auto limit=packed ? 12u : scalar_limit;
        const auto width=shape.tokens<=limit ? (shape.tokens+1u)&~1u : 8u;
        const auto& kernel=projections[width];
        dispatch(enc,packed ? kernel.packed : kernel.plain,shape.rows,
                 (shape.tokens+width-1)/width);
    }

    explicit Impl(const Qwen2& model,AttentionMode mode) : device(MTLCreateSystemDefaultDevice()), config(model.config()) {
        if(config.sandwich()) throw std::invalid_argument("Gemma 3 Metal execution is unsupported");
        require(device!=nil,"Metal device unavailable");
        memory_sample(device,"before_hash");
        checkpoint=sha256(model.file().bytes());
        memory_sample(device,"after_hash",model.file().bytes().size());
        const bool llama=config.family==DenseFamily::Llama;
        require((llama ? config.head_width()<=64 && config.hidden%32==0 && config.kv_width()%8==0
                       : config.head_width()==64) && config.intermediate%32==0,
                "unsupported Metal head width or projection alignment");
        require(config.hidden<=65536 && config.intermediate<=1048576,"Metal dimensions too large");
        @autoreleasepool {
            queue=[device newCommandQueue];
            require(queue!=nil,"Metal queue unavailable");
            NSError* error=nil;
            auto options=[MTLCompileOptions new];
            options.mathMode=MTLMathModeSafe;
            if (auto value=std::getenv("SLIE_METAL_COMPUTE")) compute=value;
            if (compute!="fp32" && compute!="fp16" && compute!="bf16")
                throw invalid_argument("SLIE_METAL_COMPUTE must be fp32, fp16 or bf16");
            if (auto value=std::getenv("SLIE_METAL_PREFILL_ROWS")) {
                const string_view rows(value);
                if (rows=="512") solo_pages=8;
                else if (rows=="1024") solo_pages=16;
                else if (rows!="256") throw invalid_argument("SLIE_METAL_PREFILL_ROWS requires 256, 512 or 1024");
            }
            const auto* enabled=std::getenv("SLIE_METAL_FLASH");
            const bool use_flash=mode==AttentionMode::Flash ||
                (mode==AttentionMode::Automatic && enabled && string_view(enabled)=="1");
            const auto* tensor=std::getenv("SLIE_METAL_TENSOR");
            const bool native=use_flash && tensor && string_view(tensor)=="1";
            const auto* matmul=std::getenv("SLIE_METAL_MATMUL");
            const bool linear=matmul && string_view(matmul)=="1";
            if (llama && (compute!="fp32" || use_flash || linear || (tensor && string_view(tensor)=="1")))
                throw invalid_argument("Metal Llama requires FP32 compute and standard attention");
            if ((linear || native) && compute=="fp32")
                throw invalid_argument("Metal tensor operations require fp16 or bf16 compute");
            // The embedding process (e.g. Python) may target an older SDK
            // than this library. Tensor intrinsics require an explicit MSL 4.
            if (linear || native) {
#if defined(__MAC_26_0) && __MAC_OS_X_VERSION_MAX_ALLOWED >= __MAC_26_0
                if (@available(macOS 26.0, *)) options.languageVersion=MTLLanguageVersion4_0;
                else throw invalid_argument("Metal tensor operations require macOS 26 or later");
#else
                throw invalid_argument("rebuild Metal tensor operations with the macOS 26 SDK or later");
#endif
            }
            auto macros=[NSMutableDictionary dictionary];
            if (llama) macros[@"SLIE_LLAMA_WIDTH"]=@(config.head_width());
            if (linear) macros[@"SLIE_MATMUL"]=@1;
            if (native) macros[@"SLIE_TENSOR"]=@1;
            const auto* odd_head=std::getenv("SLIE_METAL_ODD_HEAD");
            if (native && odd_head && string_view(odd_head)=="1")
                macros[@"SLIE_ODD_HEAD"]=@1;
            if (compute=="fp16") macros[@"SLIE_FP16"]=@1;
            if (compute=="bf16") macros[@"SLIE_BF16"]=@1;
#ifdef SLIE_METAL_WIDE_SCALAR
            macros[@"SLIE_METAL_WIDE_SCALAR"]=@1;
#endif
            options.preprocessorMacros=macros;
            auto lib=[device newLibraryWithSource:[NSString stringWithUTF8String:metal_source]
                                        options:options error:&error];
            if (!lib) throw runtime_error("Metal shader: "+reason(error));
            auto pipeline=[&](NSString* name) {
                NSError* err=nil;
                auto fn=[lib newFunctionWithName:name];
                require(fn!=nil,"Metal function unavailable");
                auto state=[device newComputePipelineStateWithFunction:fn error:&err];
                if (!state) throw runtime_error(reason(err));
                require(state.threadExecutionWidth==32,"expected 32-lane Metal SIMD groups");
                return state;
            };
            if (linear) {
                tensor_linear=pipeline(@"tensor_linear");
                tensor_swiglu=pipeline(@"tensor_swiglu");
                if (auto wide=getenv("SLIE_METAL_TENSOR_GATE_128"); wide && string_view(wide)=="1") {
                    tensor_swiglu128=pipeline(@"tensor_swiglu128");
                    require(tensor_swiglu128.maxTotalThreadsPerThreadgroup>=256 &&
                            tensor_swiglu128.staticThreadgroupMemoryLength<=device.maxThreadgroupMemoryLength,
                            "wide tensor gate exceeds Metal limits");
                }
                for (Pipeline state : {tensor_linear,tensor_swiglu})
                    require(state.maxTotalThreadsPerThreadgroup>=128 &&
                            state.staticThreadgroupMemoryLength<=device.maxThreadgroupMemoryLength,
                            "Metal tensor projection exceeds device limits");
            }
            probe_row=pipeline(@"probe_row");
            adapter_project=pipeline(@"adapter_project");
            adapter_filter=pipeline(@"adapter_filter");
            adapter_add=pipeline(@"adapter_add");
            product=pipeline(@"product");
            tiled=pipeline(@"tile_product");
            tiled64=pipeline(@"tile_product64");
            ktile=pipeline(@"k_tile_product");
            ktile64=pipeline(@"k_tile_product64");
            q5tile=pipeline(@"q5_tile_product");
            q5tile64=pipeline(@"q5_tile_product64");
            qkv=pipeline(@"project_qkv");
            if (const auto* wide=std::getenv("SLIE_METAL_Q5_128"); wide && string_view(wide)=="1")
                gate_up128=pipeline(@"q5_swiglu128");
            gate_up=pipeline(@"q5_swiglu");
            k128=pipeline(@"k_full_16_128");
            kfull=pipeline(@"k_full_16_64");
            q5shared=pipeline(@"q5_full_16_64");
            q5full=pipeline(@"q5_full_16_32");
#ifdef SLIE_METAL_DIRECT_Q5
            q5direct=pipeline(@"q5_direct64");
#else
            q5direct=nil;
#endif
            compact=pipeline(@"compact_product");
            for (unsigned width:{4u,6u,8u,10u,12u,14u,16u}) {
                if (width>scalar_limit+1) continue;
                auto packed=width==8 ? @"compact_batch" : [NSString stringWithFormat:@"compact_%u",width];
                auto plain=width==8 ? @"prefill_product" : [NSString stringWithFormat:@"prefill_%u",width];
                projections[width]={width<=12 ? pipeline(packed) : nil,pipeline(plain)};
            }
            k_product=pipeline(@"k_product");
            lookup=pipeline(@"lookup");
            rms=pipeline(@"rms");
            rms_last=pipeline(@"rms_last");
            swiglu=pipeline(@"swiglu");
            rotary=pipeline(@"rotary");
            causal=pipeline(@"causal");
            if (use_flash) flash=pipeline(@"flash_prefill");
            if (native) {
                flash_tensor=pipeline(@"flash_tensor");
                require(flash_tensor.maxTotalThreadsPerThreadgroup>=256 &&
                        flash_tensor.staticThreadgroupMemoryLength<=device.maxThreadgroupMemoryLength,
                        "Metal tensor attention exceeds device limits");
            }
            // Four 8x32 FP32 score tiles plus two 32x64 operand tiles.
            const size_t packed_bytes=4096+4096*(compute=="fp32" ? 4 : 2);
            if (flash && device.maxThreadgroupMemoryLength>=packed_bytes)
                flash_packed=pipeline(@"flash_packed");
            if (!llama && mode!=AttentionMode::SingleHead && config.heads/config.kv_heads>=4 &&
                device.maxThreadgroupMemoryLength>=16896)
                grouped_causal=pipeline(@"causal_grouped");
            decode_store=pipeline(@"decode_store");
            const map<string,uint32_t> kinds{{"F32",0},{"F16",1},{"BF16",30},{"Q5_0",6},{"Q8_0",8},{"Q4_K",12},{"Q6_K",14}};
            memory_sample(device,"pipelines");
            const auto setting=getenv("SLIE_METAL_MAPPED_WEIGHTS");
            if (setting && string_view(setting)!="0" && string_view(setting)!="1")
                throw invalid_argument("SLIE_METAL_MAPPED_WEIGHTS must be 0 or 1");
            Buffer mapped=setting && *setting=='1' ? mapped_weights(device,model.file()) : nil;
            for (const auto& t : model.file().model().tensors) {
                if (llama) require(t.type=="F32","Metal Llama requires F32 weights");
                require(kinds.contains(t.type) && ((t.fits_rank(2) && t.shape[1]>1) || (t.fits_rank(1) && t.type=="F32")),
                        "unsupported Metal tensor: "+t.name+" "+t.type);
                auto bytes=model.file().raw(t.name);
                auto rows=t.fits_rank(2) ? t.shape[1] : 1;
                require(bytes.size()/rows<=UINT32_MAX && bytes.size()<=device.maxBufferLength,
                        "Metal weight too large: "+t.name);
                if (mapped) require(t.offset%32==0,"unaligned Metal weight: "+t.name);
                Buffer buffer=mapped ? mapped : [device newBufferWithBytes:bytes.data() length:bytes.size()
                                                 options:MTLResourceStorageModeShared];
                require(buffer!=nil,"Metal weight allocation failed: "+t.name);
                Matrix shape{uint32_t(t.shape[0]),uint32_t(rows),uint32_t(bytes.size()/rows),kinds.at(t.type),0,0,0};
                weights.emplace(t.name,Weight{buffer,shape,mapped ? size_t(t.offset) : 0});
            }
            if (getenv("SLIE_METAL_BINDING_TRACE"))
                fprintf(stderr,"SLIE Metal weights %s bytes=%zu\n",mapped ? "mapped" : "copied",
                        static_cast<size_t>(model.file().model().tensor_bytes));
            memory_sample(device,mapped ? "mapped" : "copied",model.file().model().tensor_bytes);
        }
    }
};

MetalModel::MetalModel(const Qwen2& model,AttentionMode mode) : impl_(make_shared<Impl>(model,mode)) {}
bool MetalModel::available() { @autoreleasepool { return MTLCreateSystemDefaultDevice()!=nil; } }
string MetalModel::device_name() const { return string([impl_->device.name UTF8String]); }

struct MetalAdapter::Impl {
    shared_ptr<MetalModel::Impl> model;
    Buffer a,b,thresholds=nil;
    uint32_t paired=0;
    uint32_t rank,positive,component;
    float scale,minimum;
    bool down;
    Impl(shared_ptr<MetalModel::Impl> owner,const LoRA& head,const Digest& checkpoint,bool final_down)
        : model(std::move(owner)),down(final_down) {
        const auto& c=model->config;
        if (checkpoint!=model->checkpoint || head.input()!=(down ? c.intermediate : c.hidden) ||
            head.output()!=(down ? c.hidden : c.vocab) || head.rank()>c.hidden ||
            (down && head.rectified()))
            throw invalid_argument("Metal adapter checkpoint mismatch");
        auto upload=[&](const vector<float>& data) {
            auto buf=allocate(model->device,data.size()*sizeof(float),true);
            memcpy(buf.contents,data.data(),data.size()*sizeof(float));
            return buf;
        };
        rank=uint32_t(head.rank());
        positive=uint32_t(head.rectified());
        component=uint32_t(head.gated_component());
        minimum=head.gate() ? head.gate()->minimum : 0.f;
        scale=head.alpha()/float(rank);
        a=upload(head.weights().a);
        b=upload(head.weights().b);
    }
};

MetalAdapter::MetalAdapter(const MetalModel& model,const OutputAdapter& adapter)
    : impl_(make_shared<Impl>(model.impl_,adapter.head(),adapter.checkpoint(),false)) {}

MetalAdapter::MetalAdapter(const MetalModel& model,const FinalDownAdapter& adapter)
    : impl_(make_shared<Impl>(model.impl_,adapter.down(),adapter.checkpoint(),true)) {}

MetalAdapter::MetalAdapter(const MetalModel& model,const FinalDownAdapter& source,
                           const ActivationGate& gate)
    : impl_(make_shared<Impl>(model.impl_,source.down(),source.checkpoint(),true)) {
    if (gate.minimum.size()!=impl_->rank) throw invalid_argument("wrong gate width");
    for (auto v:gate.minimum) if (!isfinite(v)) throw invalid_argument("nonfinite gate");
    const size_t bytes=sizeof(float)*gate.minimum.size();
    if (!gate.paired_maximum.empty()) {
        if (impl_->rank%2 || gate.paired_maximum.size()!=impl_->rank)
            throw invalid_argument("paired gate needs two equal groups");
        for (size_t i=0;i<impl_->rank;++i)
            if (!isfinite(gate.paired_maximum[i]) || gate.minimum[i]>gate.paired_maximum[i])
                throw invalid_argument("invalid gate interval");
        impl_->paired=1;
    }
    impl_->thresholds=allocate(model.impl_->device,bytes*(1+impl_->paired),true);
    memcpy(impl_->thresholds.contents,gate.minimum.data(),bytes);
    if (impl_->paired)
        memcpy(static_cast<char*>(impl_->thresholds.contents)+bytes,gate.paired_maximum.data(),bytes);
}

MetalAdapter::MetalAdapter(const MetalModel& model,const FinalDownAdapter& source,
                           span<const float> component_scales)
    : impl_([&] {
    const auto& down=source.down();
    if (component_scales.size()!=down.rank()) throw invalid_argument("wrong component count");
    auto factors=down.weights();
    for (size_t j=0;j<down.rank();++j) {
        const auto s=component_scales[j];
        if (!(s>=0 && s<=1)) throw invalid_argument("invalid component scale");
        for (size_t i=0;i<down.output();++i) factors.b[i*down.rank()+j]*=s;
    }
    LoRA probe(down.input(),down.output(),down.rank(),down.alpha(),std::move(factors));
    return make_shared<Impl>(model.impl_,probe,source.checkpoint(),true);
}()) {}

static_assert(tile==MetalKVPool::page_tokens && tile==64);

// Shader storage tags are independent of GGUF weight types.
static uint32_t kv_tag(KVFormat format) {
    switch (format) {
        case KVFormat::FP32: return 0;
        case KVFormat::BF16: return 1;
        case KVFormat::Int8: return 2;
        case KVFormat::Int4: return 3;
        case KVFormat::FP8E4M3FN: return 4;
    }
    throw invalid_argument("unknown Metal KV format");
}

// A pool serializes its grouped dispatches. Single-session calls can overlap them
// and allocate their own scratch only on first use.
struct Activations {
    Buffer ids,x,norm,q,gate,up;
    size_t capacity=0;
    void ensure(Device device,const Qwen2Config& c,size_t n) {
        if (capacity>=n) return;
        size_t rows=((n+tile-1)/tile)*tile;
        const size_t h=rows*c.hidden*sizeof(float), f=rows*max(c.intermediate,c.kv_width())*sizeof(float);
        ids=allocate(device,rows*sizeof(uint32_t),true);
        x=allocate(device,h); norm=allocate(device,h); q=allocate(device,h);
        gate=allocate(device,f); up=allocate(device,f);
        capacity=rows;
        memory_sample(device,"scratch",3*h+2*f+rows*sizeof(uint32_t));
    }
};

struct MetalKVPool::Impl {
    Activations grouped;
    const KVFormat format;
    shared_ptr<MetalModel::Impl> model;
    // Independent schedulers can enqueue work concurrently on the same weights.
    id<MTLCommandQueue> queue;
    Buffer keys,values;
    uint64_t bytes_per_token,hits=0;
    uint32_t capacity;
    vector<uint32_t> free_pages,prefix;
    mutex lock,decode_lock;
    atomic<bool> tile_short{false};
    bool background=false;
    atomic<bool> profiling{false};
    uint64_t commands=0,gpu_ns=0,missing=0;
    MetalKVPool::CommandTimes times;
    uint64_t wide_gate=0;
    uint64_t last_return=0;
    void record(id<MTLCommandBuffer> cmd,uint64_t submit,uint64_t returned,
                const array<uint64_t,7>& dispatches) {
        if (!profiling.load(memory_order_relaxed)) return;
        double start=cmd.GPUStartTime,end=cmd.GPUEndTime;
        lock_guard guard(lock);
        ++commands;
        for (size_t i=0;i<times.dispatches.size();++i) times.dispatches[i]+=dispatches[i];
        wide_gate+=dispatches.back();
        if (start>0 && end>start && isfinite(end))
            gpu_ns+=uint64_t((end-start)*1e9);
        else ++missing;
        // GPU timestamps are in host uptime seconds. Reject overlapping waits
        // or inconsistent clocks instead of attributing negative latency.
        if (submit && submit>=last_return && start>0 && end>start &&
            end<1e10 && uint64_t(start*1e9)>=submit && uint64_t(end*1e9)<=returned) {
            times.submit_ns+=uint64_t(start*1e9)-submit;
            times.wake_ns+=returned-uint64_t(end*1e9);
        } else {
            ++times.invalid;
            if (start>0 && end>start && isfinite(end)) {
                if (submit && submit<last_return) ++times.overlap;
                else ++times.outside;
            }
        }
        last_return=max(last_return,returned);
    }
    Buffer decode_pages,decode_scores;
    void workspace(size_t entries,size_t outputs) {
        auto grow=[&](Buffer __strong& buffer,size_t bytes,bool shared) {
            if (buffer.length<bytes) buffer=allocate(model->device,bytes,shared);
        };
        const auto& c=model->config;
        if (outputs*c.vocab>UINT32_MAX || entries>UINT32_MAX)
            throw length_error("Metal batch too large");
        grow(decode_pages,entries*sizeof(uint32_t),true);
        grow(decode_scores,outputs*c.vocab*sizeof(float),true);
    }

    Impl(shared_ptr<MetalModel::Impl> m,uint64_t tokens,uint64_t bytes,span<const uint32_t> ids,KVFormat f)
        : format(f),model(std::move(m)) {
        const auto& c=model->config;
        (void)kv_tag(format);
        bytes_per_token=2ULL*c.layers*KVLayout(format,c.kv_width()).row_bytes;
        const auto pages=min(tokens,bytes/bytes_per_token)/tile;
        if (!pages || pages>UINT32_MAX/c.kv_width()/tile)
            throw invalid_argument("invalid Metal KV capacity");
        capacity=uint32_t(pages*tile);
        if (ids.size()%tile || ids.size()>=capacity || ids.size()>=c.context)
            throw invalid_argument("Metal public prefix needs full pages and room for a suffix");
        for (auto id:ids) if (id>=c.vocab) throw out_of_range("invalid Metal public token");
        const auto size=capacity*bytes_per_token/2;
        queue=[model->device newCommandQueue];
        require(queue!=nil,"Metal pool queue unavailable");
        keys=allocate(model->device,size);
        values=allocate(model->device,size);
        free_pages.reserve(pages);
        for (auto n=capacity;n>0;n-=tile) free_pages.push_back(uint32_t(n-tile));
    }
};

MetalKVPool MetalKVPool::replica() const {
    // The source pins the first complete pages before publication. Its public
    // range never changes, even while sessions mutate the private suffix.
    const auto& src=*impl_;
    auto copy=*this;
    copy.impl_=make_shared<Impl>(src.model,src.capacity,UINT64_MAX,src.prefix,src.format);
    copy.set_tiled_prompts(src.tile_short.load(memory_order_relaxed));
    if (src.prefix.empty()) return copy;
    auto& dst=*copy.impl_;
    const auto& c=src.model->config;
    const size_t row=KVLayout(src.format,c.kv_width()).row_bytes;
    const size_t bytes=src.prefix.size()*row;
    @autoreleasepool {
        auto cmd=[dst.queue commandBuffer];
        auto blit=[cmd blitCommandEncoder];
        require(blit!=nil,"public KV copy unavailable");
        for (size_t layer=0;layer<c.layers;++layer) {
            const size_t start=layer*src.capacity*row;
            [blit copyFromBuffer:src.keys sourceOffset:start toBuffer:dst.keys destinationOffset:start size:bytes];
            [blit copyFromBuffer:src.values sourceOffset:start toBuffer:dst.values destinationOffset:start size:bytes];
        }
        [blit endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        require(cmd.status==MTLCommandBufferStatusCompleted,"public KV copy failed");
    }
    dst.free_pages.resize(dst.free_pages.size()-src.prefix.size()/tile);
    dst.prefix=src.prefix;
    return copy;
}

void MetalKVPool::set_tiled_prompts(bool enabled) {
    impl_->tile_short.store(enabled,memory_order_relaxed);
}

void MetalKVPool::profile(bool enabled,uint64_t& commands,uint64_t& ns,uint64_t& missing, CommandTimes* times) {
    profile_with_gate(enabled,commands,ns,missing,times,nullptr);
}

void MetalKVPool::profile_with_gate(bool enabled,uint64_t& commands,uint64_t& ns,uint64_t& missing,
                                    CommandTimes* times,uint64_t* wide_gate) {
    lock_guard guard(impl_->lock);
    if (wide_gate) *wide_gate=impl_->wide_gate;
    impl_->profiling.store(enabled,memory_order_relaxed);
    commands=impl_->commands;
    ns=impl_->gpu_ns;
    missing=impl_->missing;
    if (times) *times=impl_->times;
}

MetalCacheStats MetalKVPool::stats() const {
    lock_guard guard(impl_->lock);
    return {impl_->capacity,impl_->capacity-impl_->free_pages.size()*tile,
            impl_->prefix.size(),impl_->hits,impl_->bytes_per_token};
}

struct MetalSequence::State {
    shared_ptr<MetalModel::Impl> m;
    MetalAdapter::Ptr adapter;
    uint32_t limit,position=0;
    const uint32_t storage;
    const size_t row_bytes;
    Activations solo;
    Buffer keys,values,scores,table;
    shared_ptr<MetalKVPool::Impl> pool;
    uint32_t count=0,shared=0;
    uint32_t* pages() { return static_cast<uint32_t*>(table.contents); }

    // Only this session writes its table. The GPU has completed before a page is released.
    void release(uint32_t keep) {
        if (!pool) return;
        lock_guard guard(pool->lock);
        while (count>max(keep,shared)) pool->free_pages.push_back(pages()[--count]);
        if (!keep) count=shared=0;
    }
    ~State() { release(0); }

    size_t reusable(span<const uint32_t> tokens) const {
        const auto& prefix=pool->prefix;
        return !position && !prefix.empty() && tokens.size()>prefix.size() &&
               equal(prefix.begin(),prefix.end(),tokens.begin()) ? prefix.size() : 0;
    }

    void reserve(span<const uint32_t> tokens) {
        if (!pool) return;
        const auto need=(position+tokens.size()+tile-1)/tile;
        const auto reuse=reusable(tokens)/tile;
        lock_guard guard(pool->lock);
        if (need-count-reuse>pool->free_pages.size()) throw length_error("Metal KV pool exhausted");
        if (reuse) {
            shared=uint32_t(reuse);
            while (count<shared) {
                pages()[count]=uint32_t(count*tile);
                ++count;
            }
            position=uint32_t(reuse*tile);
        }
        while (count<need) {
            pages()[count++]=pool->free_pages.back();
            pool->free_pages.pop_back();
        }
    }

    State(shared_ptr<MetalModel::Impl> model, uint32_t context, KVFormat format, MetalAdapter::Ptr head,
          shared_ptr<MetalKVPool::Impl> arena={})
        : m(std::move(model)),adapter(std::move(head)),limit(context),storage(kv_tag(format)),
          row_bytes(KVLayout(format,m->config.kv_width()).row_bytes),pool(std::move(arena)) {
        const auto& c=m->config;
        if (adapter && adapter->impl_->model!=m) throw invalid_argument("wrong Metal adapter model instance");
        if (!limit || limit>c.context || uint64_t(limit)*c.kv_width()>UINT32_MAX)
            throw invalid_argument("invalid Metal context");
        Device device=m->device;
        const size_t cache=size_t(limit)*row_bytes*c.layers;
        const size_t entries=(limit+tile-1)/tile;
        table=allocate(device,entries*sizeof(uint32_t),true);
        if (pool) {
            keys=pool->keys; values=pool->values;
        } else {
            keys=allocate(device,cache); values=allocate(device,cache);
            memory_sample(device,"kv",2*cache);
            for (size_t i=0;i<entries;++i) pages()[i]=uint32_t(i*tile);
        }

    }

    void run(span<const uint32_t> tokens, bool last, size_t longest=0,
             span<const uint32_t> ends={}, unsigned group=0, span<const MetalPrompt> requests={},
             uint32_t compact_prefix=0, span<float> features={}, bool down_rows=false,
             span<ChoiceScores> trace={}, uint32_t left=0, uint32_t right=0, Probe* probe=nullptr) {
        const bool batch=longest!=0;
        // Only count the trailing 4..19-position prompts toward the threshold.
        const bool tiled=batch && (group==2 || (group==1 && tokens.size()-compact_prefix>=32 &&
                         pool->tile_short.load(memory_order_relaxed)));
        const auto& c=m->config;
        const auto n=tokens.size();
        auto& scratch=batch ? pool->grouped : solo;
        scratch.ensure(m->device,c,n);
        auto ids=scratch.ids,x=scratch.x,norm=scratch.norm,q=scratch.q;
        auto gate=scratch.gate,up=scratch.up;
        if (!batch && last && !scores) scores=allocate(m->device,size_t(c.vocab)*sizeof(float),true);
        memcpy(ids.contents,tokens.data(),tokens.size_bytes());
        auto cmd=[(pool ? pool->queue : m->queue) commandBuffer];
        auto enc=[cmd computeCommandEncoder];
        require(enc!=nil,"Metal encoder unavailable");
        auto bind=[&](unsigned slot,Buffer data,size_t offset=0) {
            [enc setBuffer:data offset:offset atIndex:slot];
        };
        auto weight=[&](unsigned slot,const Weight& w) {
            bind(slot,w.data,w.offset);
        };
        auto constants=[&](unsigned slot,const auto& args) {
            [enc setBytes:&args length:sizeof(args) atIndex:slot];
        };
        // Preserve the established reduction order at every layer for INT4.
        // Small score changes can cross a KV rounding boundary in later blocks.
        const bool stable_kv=storage==kv_tag(KVFormat::Int4);
        // Count encoded kernels locally. Publish only after GPU completion.
        array<uint64_t,7> dispatches{};
        const bool tensor_tiles=!stable_kv && m->tensor_linear && n%64==0 &&
                                !compact_prefix && (!batch || tiled);
        auto matrix=[&](const string& name,Buffer input,Buffer output,bool residual=false,
                        size_t offset=0,bool final=false) {
            const auto& w=m->weights.at(name+".weight");
            auto shape=w.layout;
            auto bias=m->weights.find(final ? "output.bias" : name+".bias");
            shape.bias=bias!=m->weights.end();
            shape.residual=residual;
            weight(0,w);
            bind(1,input,final && !batch ? (n-1)*c.hidden*sizeof(float) : 0);
            bind(2,output,offset);
            weight(3,shape.bias ? bias->second : w);
            shape.tokens=final ? (batch ? uint32_t(ends.size()) : 1) : uint32_t(n);
#ifdef SLIE_METAL_DECODE_PAGE
            // A decode prefix needs the original single-position reductions
            // for every weight type. Only the suffix can use the page tiles.
            if (compact_prefix && compact_prefix<=3 && group==2 && !final) {
                shape.tokens=compact_prefix;
                constants(4,shape);
                auto pipeline=(shape.kind==6 || shape.kind==8) ? m->compact :
                              (shape.kind==12 || shape.kind==14) ? m->k_product : m->product;
                dispatch(enc,pipeline,shape.rows,shape.tokens);
                bind(1,input,size_t(compact_prefix)*shape.width*sizeof(float));
                bind(2,output,offset+size_t(compact_prefix)*shape.rows*sizeof(float));
                shape.tokens=uint32_t(n)-compact_prefix;
            } else
#endif
            // Preserve decoder arithmetic in joined commands. Tiled prompts
            // need a separate dispatch for every format. Scalar prompts only
            // need it for Q5/Q8, which use packed products during decoding.
            if (compact_prefix && !final && (tiled || shape.kind==6 || shape.kind==8)) {
                shape.tokens=compact_prefix;
                constants(4,shape);
                m->short_product(enc,shape,shape.kind==6 || shape.kind==8);
                bind(1,input,size_t(compact_prefix)*shape.width*sizeof(float));
                bind(2,output,offset+size_t(compact_prefix)*shape.rows*sizeof(float));
                shape.tokens=uint32_t(n)-compact_prefix;
            }
            constants(4,shape);
            if (tensor_tiles && !final && shape.rows%64==0 && shape.width%32==0 &&
                (shape.kind==6 || shape.kind==8 || shape.kind==12 || shape.kind==14)) {
                ++dispatches[0];
                [enc setComputePipelineState:m->tensor_linear];
                [enc dispatchThreadgroups:MTLSizeMake(shape.rows/64,n/64,1)
                    threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                return;
            }
            if ((!batch || (!final && tiled)) && shape.tokens>=20 && shape.rows%8==0) {
                // Wider tiles reuse weights but expose fewer parallel groups.
                // Keep narrow K/V projections and partial tiles on the 32-row kernel.
                const bool wide=shape.tokens%64==0 && shape.rows>=896 &&
                                (shape.tokens>=128 || shape.rows>=4096);
                const bool kblock=shape.kind==12 || shape.kind==14;
                const bool direct=m->q5direct && wide && shape.kind==6 && !shape.bias && !shape.residual;
                // Up to four SIMD groups share one weight tile. Short down projections
                // need the extra parallelism of the existing narrow kernel.
                const bool down=kblock && shape.residual && shape.tokens>=128;
                const bool ffn=shape.kind==6 && !shape.residual && shape.rows>=4096;
                const bool four=down && shape.tokens%128==0 && m->k128.maxTotalThreadsPerThreadgroup>=128;
                auto shared=four ? m->k128 : down ? m->kfull : m->q5shared;
                if (wide && !direct && !shape.bias && shape.rows%16==0 && (down || ffn) &&
                    shared.maxTotalThreadsPerThreadgroup>=64) {
                    [enc setComputePipelineState:shared];
                    [enc dispatchThreadgroups:MTLSizeMake(shape.rows/16,shape.tokens/(four ? 128 : 64),1)
                       threadsPerThreadgroup:MTLSizeMake(four ? 128 : 64,1,1)];
                    return;
                }
                // Only full Q5_0 tiles without an epilogue can store directly.
                // Retain the optional 8x64 direct-store experiment as an override.
                if (!direct && wide && shape.kind==6 && !shape.bias && !shape.residual &&
                    shape.rows>=4096 && shape.rows%16==0) {
                    dispatch(enc,m->q5full,shape.rows/16,shape.tokens/32);
                    return;
                }
                auto kernel=direct ? m->q5direct : shape.kind==6 ? (wide ? m->q5tile64 : m->q5tile) :
                            kblock ? (wide ? m->ktile64 : m->ktile) :
                                     (wide ? m->tiled64 : m->tiled);
                dispatch(enc,kernel,shape.rows/8,wide ? shape.tokens/64 : (shape.tokens+31)/32);
            } else if (shape.tokens>=4) {
                const bool packed=batch && (final || group==0) && (shape.kind==6 || shape.kind==8);
                m->short_product(enc,shape,packed);
            }
            else if (shape.kind==6 || shape.kind==8) dispatch(enc,m->compact,shape.rows,shape.tokens);
            else if (shape.kind==12 || shape.kind==14) dispatch(enc,m->k_product,shape.rows,shape.tokens);
            else dispatch(enc,m->product,shape.rows,shape.tokens);
        };
        auto normalize=[&](const string& name) {
            bind(0,x);
            weight(1,m->weights.at(name+".weight"));
            bind(2,norm);
            constants(3,Norm{c.hidden,c.rms_epsilon});
            dispatch(enc,m->rms,n);
        };
        Buffer tape=nil;
        const size_t bytes=c.hidden*sizeof(float);
        if (probe) {
            tape=allocate(m->device,probe->delta.empty() ? probe->capture.size_bytes() : bytes,true);
            if (!probe->delta.empty()) memcpy(tape.contents,probe->delta.data(),bytes);
        }
        auto observe=[&](Buffer data,size_t site) {
            const uint32_t add=!probe->delta.empty();
            if (add && site!=probe->site) return;
            bind(0,data,(n-1)*bytes);
            bind(1,tape,add ? 0 : site*bytes);
            constants(2,add);
            dispatch(enc,m->probe_row,c.hidden/32);
        };
        Buffer lens=nil;
        const size_t stride=size_t(c.vocab)*sizeof(float);
        if (!trace.empty()) {
            if (batch || !last || n!=1 || trace.size()!=1+2*size_t(c.layers))
                throw logic_error("invalid Metal trace shape");
            if (trace.size()>(128ULL<<20)/stride) throw length_error("Metal trace exceeds 128 MiB");
            lens=allocate(m->device,trace.size()*stride,true);
        }
        // norm is scratch, overwritten before the next block operation.
        auto project=[&](size_t depth) {
            normalize("output_norm");
            matrix(c.tied_output ? "token_embd" : "output",norm,lens,false,depth*stride,true);
        };
        const auto& embedding=m->weights.at("token_embd.weight");
        weight(0,embedding); bind(1,ids); bind(2,x);
        constants(3,embedding.layout);
        dispatch(enc,m->lookup,c.hidden/32,n);
        if (lens) project(0);
        // Never load beyond a session's populated KV rows, even for masked
        // lanes. A batch can contain unrelated prompts and decode rows.
        bool flash=m->flash && (!storage || m->flash_packed.maxTotalThreadsPerThreadgroup>=128) &&
                   n%32==0 && (batch || position%32==0);
        if (flash && batch) {
            const auto* desc=static_cast<const uint32_t*>(pool->decode_pages.contents);
            for (size_t j=0;j<n;j+=32) {
                if (desc[3*j]%32 || desc[3*j+1]!=desc[3*(j+31)+1]) {
                    flash=false;
                    break;
                }
            }
        }
        auto fused_ffn=[&](const string& b) {
            if (n%64 || compact_prefix || (batch && !tiled) || m->q5direct ||
                m->gate_up.maxTotalThreadsPerThreadgroup<64) return false;
            const auto& g=m->weights.at(b+"ffn_gate.weight");
            const auto& u=m->weights.at(b+"ffn_up.weight");
            if (g.layout.kind!=6 || u.layout.kind!=6 || m->weights.contains(b+"ffn_gate.bias") ||
                m->weights.contains(b+"ffn_up.bias")) return false;
            weight(0,g); weight(1,u); bind(2,norm); bind(3,gate);
            constants(4,g.layout);
            if (tensor_tiles && c.intermediate%64==0 && g.layout.width%32==0) {
                const bool wide=m->tensor_swiglu128 && n%128==0;
                const size_t rows=wide ? 128 : 64;
                if (wide && !position && !dispatches[1] && getenv("SLIE_METAL_MEMORY"))
                    fprintf(stderr,"SLIE tensor gate rows=128\n");
                ++dispatches[1];
                if (wide) ++dispatches[6];
                [enc setComputePipelineState:(wide ? m->tensor_swiglu128 : m->tensor_swiglu)];
                [enc dispatchThreadgroups:MTLSizeMake(c.intermediate/64,n/rows,1)
                    threadsPerThreadgroup:MTLSizeMake(rows*2,1,1)];
                return true;
            }
            const bool wide=n%128==0 && m->gate_up128 && m->gate_up128.maxTotalThreadsPerThreadgroup>=128;
            const size_t width=wide ? 128 : 64;
            [enc setComputePipelineState:wide ? m->gate_up128 : m->gate_up];
            [enc dispatchThreadgroups:MTLSizeMake(c.intermediate/16,n/width,1)
               threadsPerThreadgroup:MTLSizeMake(width,1,1)];
            return true;
        };
        auto fused_qkv=[&](const string& b,const Attention& a,size_t layer) {
            if (!c.qkv_bias() || tensor_tiles || a.storage || n%32 || compact_prefix || (batch && !tiled)) return false;
            const auto& qw=m->weights.at(b+"attn_q.weight");
            const auto& kw=m->weights.at(b+"attn_k.weight");
            const auto& vw=m->weights.at(b+"attn_v.weight");
            if (qw.layout.kind!=6 || kw.layout.kind!=6 || (vw.layout.kind!=6 && vw.layout.kind!=8))
                return false;
            auto qb=m->weights.find(b+"attn_q.bias"),kb=m->weights.find(b+"attn_k.bias"),
                 vb=m->weights.find(b+"attn_v.bias");
            if (qb==m->weights.end() || kb==m->weights.end() || vb==m->weights.end()) return false;
            bind(0,norm); weight(1,qw); weight(2,kw); weight(3,vw);
            weight(4,qb->second); weight(5,kb->second); weight(6,vb->second);
            bind(7,q); bind(8,keys,layer); bind(9,values,layer);
            bind(10,batch ? pool->decode_pages : table);
            constants(11,a); constants(12,vw.layout.kind);
            dispatch(enc,m->qkv,4*(c.heads+2*c.kv_heads),n/32);
            return true;
        };
        // Splitting commands perturbs scheduling, so never use these for throughput.
        const bool profiling=!pool && !batch && n>=32 && !probe && !lens && [last] {
            const auto* v=getenv("SLIE_METAL_STAGES");
            return v && (string_view(v)=="all" || (last && string_view(v)=="1"));
        }();
        array<double,5> gpu_ms{};
        auto stage=[&](size_t index) {
            if (!profiling) return;
            [enc endEncoding];
            [cmd commit];
            [cmd waitUntilCompleted];
            if (cmd.status!=MTLCommandBufferStatusCompleted || cmd.GPUEndTime<=cmd.GPUStartTime)
                throw runtime_error("Metal stage timing failed: "+reason(cmd.error));
            gpu_ms[index]+=(cmd.GPUEndTime-cmd.GPUStartTime)*1000;
            cmd=[m->queue commandBuffer];
            enc=[cmd computeCommandEncoder];
            require(enc!=nil,"Metal profiling encoder unavailable");
        };
        for (uint32_t i=0; i<c.layers; ++i) {
            const auto b="blk."+to_string(i)+".";
            auto layer=size_t(i)*(pool ? pool->capacity : limit)*row_bytes;
            auto cursor=layer+(pages()[position/tile]+position%tile)*row_bytes;
            normalize(b+"attn_norm");
            Attention a{c.heads,c.kv_heads,batch ? UINT32_MAX : position,c.rope_base,storage};
            if (!fused_qkv(b,a,layer)) {
                matrix(b+"attn_q",norm,q);
                if (batch || a.storage) {
                    // The scatter consumes both projections before the FFN starts.
                    // Reuse its buffers without aliasing the persistent KV pages.
                    Buffer k=gate,v=up;
                    matrix(b+"attn_k",norm,k);
                    matrix(b+"attn_v",norm,v);
                    bind(0,q); bind(1,k); bind(2,v);
                    bind(3,keys,layer); bind(4,values,layer); bind(5,batch ? pool->decode_pages : table);
                    constants(6,a);
                    dispatch(enc,m->decode_store,c.heads,n);
                } else {
                    matrix(b+"attn_k",norm,keys,false,cursor);
                    matrix(b+"attn_v",norm,values,false,cursor);
                    bind(0,q); constants(1,a);
                    dispatch(enc,m->rotary,c.heads,n);
                    bind(0,keys,cursor);
                    constants(1,Attention{c.kv_heads,c.kv_heads,position,c.rope_base});
                    dispatch(enc,m->rotary,c.kv_heads,n);
                }
            }
            stage(0);
            // QKV consumed the normalized input. The serial encoder finishes
            // the attention output projection before the next normalization.
            Buffer mix=norm;
            bind(0,q); bind(1,keys,layer); bind(2,values,layer); bind(3,mix);
            constants(4,a); bind(5,batch ? pool->decode_pages : table);
            if (flash) {
                if (!stable_kv && m->flash_tensor) {
                    const size_t pairs=(c.heads/c.kv_heads+1)/2;
                    ++dispatches[2];
                    [enc setComputePipelineState:m->flash_tensor];
                    [enc dispatchThreadgroups:MTLSizeMake(c.kv_heads*pairs,n/32,1)
                       threadsPerThreadgroup:MTLSizeMake(256,1,1)];
                } else if (storage) {
                    ++dispatches[3];
                    [enc setComputePipelineState:m->flash_packed];
                    [enc dispatchThreadgroups:MTLSizeMake(c.heads,n/32,1)
                       threadsPerThreadgroup:MTLSizeMake(128,1,1)];
                } else {
                    ++dispatches[4];
                    dispatch(enc,m->flash,c.heads,n/8);
                }
            } else {
                ++dispatches[5];
                const size_t max_stripes=min<size_t>(16,m->causal.maxTotalThreadsPerThreadgroup/32);
                const size_t stripes=min(max_stripes,((batch ? longest : position+n)+31)/32);
                // At least four stripes are needed for the final four-head reduction.
                const bool grouped=m->grouped_causal && n>=4 && stripes>=4 &&
                                   m->grouped_causal.maxTotalThreadsPerThreadgroup>=32*stripes;
                const auto groups=grouped ? c.kv_heads*((c.heads/c.kv_heads+3)/4) : c.heads;
                [enc setComputePipelineState:grouped ? m->grouped_causal : m->causal];
                [enc dispatchThreadgroups:MTLSizeMake(groups,n,1)
                    threadsPerThreadgroup:MTLSizeMake(32*stripes,1,1)];
            }
            stage(1);
            if (probe) observe(mix,3*i);
            matrix(b+"attn_output",mix,x,true);
            if (probe) observe(x,3*i+1);
            if (lens) project(2*i+1);
            stage(2);
            normalize(b+"ffn_norm");
            if (!fused_ffn(b)) {
                matrix(b+"ffn_gate",norm,gate);
                matrix(b+"ffn_up",norm,up);
                bind(0,gate); bind(1,up);
                dispatch(enc,m->swiglu,n*c.intermediate/32);
            }
            stage(3);
            matrix(b+"ffn_down",gate,x,true);
            stage(4);
            if (probe) observe(x,3*i+2);
            if (lens) project(2*i+2);
        }
        if (profiling)
            fprintf(stderr,"Metal stages ms context=%u rows=%zu qkv=%.3f attention=%.3f output=%.3f gate_up=%.3f down=%.3f\n",
                    unsigned(position+n),n,gpu_ms[0],gpu_ms[1],gpu_ms[2],gpu_ms[3],gpu_ms[4]);
        auto apply_adapters=[&](bool down,Buffer input,Buffer output) {
            // q is dead after attention. Each version gets only its pinned
            // request rows. Down updates use raw token offsets before rms_last
            // gathers the normalized features into compact request order.
            const size_t outputs=batch ? requests.size() : 1;
            auto head_at=[&](size_t index) {
                return batch ? requests[index].session.state_->adapter.get() : adapter.get();
            };
            array<bool,tile> done{};
            for (size_t i=0;i<outputs;++i) {
                auto* head=head_at(i);
                if (done[i] || !head || head->impl_->down!=down) continue;
                array<uint32_t,tile> rows;
                size_t count_rows=0;
                for (size_t j=i;j<outputs;++j) if (head_at(j)==head) {
                    rows[count_rows++]=down ? (batch ? ends[j] : uint32_t(n-1)) : uint32_t(j);
                    done[j]=true;
                }
                const auto& factors=*head->impl_;
                AdapterShape shape{down ? c.intermediate : c.hidden,down ? c.hidden : c.vocab,
                                   factors.rank,(down || batch) ? 0u : uint32_t(n-1),
                                   factors.scale,factors.positive,factors.component,factors.minimum};
                bind(0,input); bind(1,factors.a); bind(2,q);
                constants(3,shape);
                [enc setBytes:rows.data() length:count_rows*sizeof(uint32_t) atIndex:4];
                dispatch(enc,m->adapter_project,shape.rank,count_rows);
                if (factors.thresholds) {
                    // q stores compact projected rows. The original residual
                    // is still at the (possibly non-contiguous) prompt ends.
                    bind(0,output); bind(1,factors.thresholds);
                    constants(5,c.rms_epsilon);
                    constants(6,factors.paired);
                    dispatch(enc,m->adapter_filter,1,count_rows);
                }
                bind(0,q); bind(1,factors.b); bind(2,output);
                dispatch(enc,m->adapter_add,(size_t(down ? c.hidden : c.vocab)+31)/32,count_rows);
            }
        };
        if (last) {
            apply_adapters(true,gate,x);
            if (batch && ends.size()!=n) {
                bind(0,x); weight(1,m->weights.at("output_norm.weight")); bind(2,norm);
                constants(3,Norm{c.hidden,c.rms_epsilon});
                [enc setBytes:ends.data() length:ends.size_bytes() atIndex:4];
                dispatch(enc,m->rms_last,ends.size());
            } else normalize("output_norm");
            Buffer logits=batch ? pool->decode_scores : scores;
            matrix(c.tied_output ? "token_embd" : "output",norm,logits,false,0,true);
            apply_adapters(false,norm,logits);
        }
        [enc endEncoding];
        Buffer readback=nil;
        if (!features.empty()) {
            // rms_last already gathers the selected rows at the start of norm.
            readback=allocate(m->device,features.size_bytes(),true);
            auto blit=[cmd blitCommandEncoder];
            require(blit!=nil,"Metal feature readback encoder failed");
            if (down_rows) {
                const size_t stride=sizeof(float)*c.intermediate;
                for (size_t i=0;i<ends.size();++i)
                    [blit copyFromBuffer:gate sourceOffset:stride*ends[i] toBuffer:readback
                        destinationOffset:stride*i size:stride];
                const auto offset=stride*ends.size();
                if (features.size_bytes()>offset) {
                    const size_t width=sizeof(float)*c.hidden;
                    for (size_t i=0;i<ends.size();++i)
                        [blit copyFromBuffer:x sourceOffset:width*ends[i] toBuffer:readback
                            destinationOffset:offset+width*i size:width];
                }
            } else {
                [blit copyFromBuffer:norm sourceOffset:0 toBuffer:readback destinationOffset:0
                                size:features.size_bytes()];
            }
            [blit endEncoding];
        }
        const bool timed=pool && (pool->background || pool->profiling.load(memory_order_relaxed));
        const auto submit=timed ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
        [cmd commit];
        [cmd waitUntilCompleted];
        const auto returned=timed ? clock_gettime_nsec_np(CLOCK_UPTIME_RAW) : 0;
        if (cmd.status!=MTLCommandBufferStatusCompleted) throw runtime_error("Metal dispatch: "+reason(cmd.error));
        if (timed) pool->record(cmd,submit,returned,dispatches);
        // Leave room for foreground queues without changing command shapes.
        // Bound the pause even if a command waited behind unrelated GPU work.
        if (pool && pool->background && returned>submit)
            this_thread::sleep_for(chrono::nanoseconds(min<uint64_t>(returned-submit,100000000)));
        if (probe && !probe->capture.empty()) {
            memcpy(probe->capture.data(),tape.contents,probe->capture.size_bytes());
            for (float v:probe->capture) if (!isfinite(v)) throw domain_error("non-finite probe");
        }
        if (readback) {
            memcpy(features.data(),readback.contents,features.size_bytes());
            for (float value:features)
                if (!isfinite(value)) throw domain_error("non-finite Metal feature");
        }
        if (lens) {
            auto base=static_cast<const float*>(lens.contents);
            for (size_t i=0;i<trace.size();++i) {
                auto row=base+i*c.vocab;
                if (!isfinite(row[left]) || !isfinite(row[right])) throw domain_error("non-finite lens");
                trace[i]={row[left],row[right]};
            }
        }
        if (!batch) position+=uint32_t(n);
    }
};

MetalSequence::MetalSequence(const MetalModel& model,uint32_t context,KVFormat format,MetalAdapter::Ptr adapter)
    : state_(make_unique<State>(model.impl_,context,format,std::move(adapter))) {}
MetalSequence::MetalSequence(const MetalKVPool& pool,uint32_t context,MetalAdapter::Ptr adapter)
    : state_(make_unique<State>(pool.impl_->model,context,pool.impl_->format,std::move(adapter),pool.impl_)) {}

// Keep the conservative pre-aliasing bound to preserve dispatch sizes
// and reduction order across models. Always allow one page.
static size_t projection_rows(const Qwen2Config& c,bool compressed,size_t max_pages) {
    const size_t floats=1+4ULL*c.hidden+2ULL*c.intermediate+(compressed ? 2ULL*c.kv_width() : 0);
    const size_t pages=(max_pages*(4ULL<<20))/(tile*floats*sizeof(float));
    return tile*clamp<size_t>(pages,1,max_pages);
}

static uint32_t warmup_rows(const Qwen2Config& c,KVFormat format) {
    return uint32_t(projection_rows(c,format!=KVFormat::FP32,2));
}

// Before publication, the first allocations are contiguous pages starting at zero.
// Pin them by removing them permanently from the arena's free list.
MetalKVPool::MetalKVPool(const MetalModel& model,uint64_t tokens,uint64_t bytes,span<const uint32_t> prefix,KVFormat format)
    : MetalKVPool(model,tokens,bytes,prefix,format,warmup_rows(model.impl_->config,format)) {}

MetalKVPool::MetalKVPool(const MetalModel& model,uint64_t tokens,uint64_t bytes,
                         span<const uint32_t> prefix,KVFormat format,Dispatch dispatch)
    : impl_(make_shared<Impl>(model.impl_,tokens,bytes,prefix,format)) {
    impl_->background=dispatch==Dispatch::Background;
    initialize(prefix,warmup_rows(model.impl_->config,format),nullptr,nullptr);
}

MetalKVPool::MetalKVPool(const MetalModel& model,uint64_t tokens,uint64_t bytes,
                         span<const uint32_t> prefix,KVFormat format,uint32_t warmup_positions) {
    if (!warmup_positions || warmup_positions%tile || warmup_positions>1024)
        throw invalid_argument("Metal warmup positions must be a multiple of 64 up to 1024");
    impl_=make_shared<Impl>(model.impl_,tokens,bytes,prefix,format);
    initialize(prefix,warmup_positions,nullptr,nullptr);
}

MetalKVPool::MetalKVPool(const MetalModel& model,uint64_t tokens,uint64_t bytes,
                         span<const uint32_t> prefix,KVFormat format,
                         const filesystem::path& snapshot,bool& restored)
    : impl_(make_shared<Impl>(model.impl_,tokens,bytes,prefix,format)) {
    if (prefix.empty() || snapshot.native().find('\0')!=string::npos)
        throw invalid_argument("snapshot requires a complete public page and valid path");
    initialize(prefix,warmup_rows(model.impl_->config,format),snapshot.c_str(),&restored);
}

void MetalKVPool::initialize(span<const uint32_t> prefix,uint32_t warmup_positions,
                             const char* path,bool* restored) {
    if (prefix.empty()) return;
    MetalSequence warm(*this,uint32_t(prefix.size()));
    auto& state=*warm.state_;
    state.reserve(prefix);
    // Plain FP32 projections write directly across page boundaries. Only
    // the initial contiguous allocation can do this without a scatter.
    for (uint32_t i=0;i<state.count;++i)
        if (state.pages()[i]!=i*tile) throw logic_error("noncontiguous Metal warmup");
    auto& m=*impl_->model;
    unique_ptr<snapshot_detail::Snapshot> file;
    if (path) {
        file=make_unique<snapshot_detail::Snapshot>(path);
        auto hash=[](const void* data,size_t bytes) {
            return sha256({static_cast<const uint8_t*>(data),bytes});
        };
        // Include device and OS identities because Metal compilation and
        // floating-point behavior can vary. Arena capacity is deliberately absent.
        string key=hex_digest(m.checkpoint)+hex_digest(hash(metal_source,sizeof(metal_source)))+
                   hex_digest(hash(prefix.data(),prefix.size_bytes()))+
                   "/"+to_string(kv_tag(impl_->format))+"/"+to_string(m.device.registryID)+
                   "/"+to_string(bool(m.grouped_causal))+"/"+to_string(bool(m.flash))+"/"+to_string(bool(m.flash_tensor))+"/"+
                   to_string(bool(m.tensor_linear))+"/"+m.compute+"/"+
                   string([NSProcessInfo.processInfo.operatingSystemVersionString UTF8String]);
        if (m.tensor_swiglu128) key+="/gate128";
        file->header(hash(key.data(),key.size()),prefix.size()*impl_->bytes_per_token);
    }
    if (!file || !file->reading()) {
        // Keep the original reduction order. A 64-token dispatch ending at
        // 512 or later already uses the full set of 16 history stripes.
        auto remaining=prefix;
        while (!remaining.empty()) {
            const size_t limit=state.position+tile<16*32 ? tile : warmup_positions;
            const auto part=remaining.first(min(limit,remaining.size()));
            @autoreleasepool { state.run(part,false); }
            remaining=remaining.subspan(part.size());
        }
    }
    if (file) {
        const size_t row=state.row_bytes, bytes=prefix.size()*row;
        const size_t chunk=min<size_t>(bytes,8ULL<<20);
        Buffer staging=allocate(m.device,chunk,true);
        for (Buffer arena : {impl_->keys,impl_->values}) {
            for (size_t layer=0;layer<m.config.layers;++layer) {
                for (size_t start=0;start<bytes;start+=chunk) @autoreleasepool {
                    const size_t offset=layer*impl_->capacity*row+start;
                    const size_t n=min(chunk,bytes-start);
                    span<uint8_t> data(static_cast<uint8_t*>(staging.contents),n);
                    if (file->reading()) file->chunk(data);
                    auto cmd=[impl_->queue commandBuffer];
                    auto blit=[cmd blitCommandEncoder];
                    require(blit!=nil,"snapshot blit unavailable");
                    if (file->reading())
                        [blit copyFromBuffer:staging sourceOffset:0 toBuffer:arena destinationOffset:offset size:n];
                    else
                        [blit copyFromBuffer:arena sourceOffset:offset toBuffer:staging destinationOffset:0 size:n];
                    [blit endEncoding];
                    [cmd commit];
                    [cmd waitUntilCompleted];
                    require(cmd.status==MTLCommandBufferStatusCompleted,"snapshot transfer failed");
                    if (!file->reading()) file->chunk(data);
                }
            }
        }
        file->finish();
        *restored=file->reading();
    }
    impl_->prefix.assign(prefix.begin(),prefix.end());
    state.shared=state.count;
}
MetalSequence::~MetalSequence() = default;
uint32_t MetalSequence::size() const { return state_->position; }
void MetalSequence::copy_short_prefix(const MetalSequence& source) {
    const MetalPrefixCopy one{this,&source};
    copy_short_prefixes({&one,1});
}

void MetalSequence::copy_short_prefixes(span<const MetalPrefixCopy> copies) {
    if (copies.empty() || copies.size()>tile || !copies.front().destination ||
        !copies.front().destination->state_->pool)
        throw invalid_argument("invalid Metal prefix batch");
    auto& pool=*copies.front().destination->state_->pool;
    lock_guard guard(pool.lock);
    for (size_t i=0;i<copies.size();++i) {
        const auto [destination,source]=copies[i];
        if (!destination || !source) throw invalid_argument("missing Metal prefix session");
        const auto& dst=*destination->state_;
        const auto& src=*source->state_;
        if (dst.pool.get()!=&pool || dst.pool!=src.pool || dst.position || dst.count ||
            !(src.position%tile) || src.count!=src.shared+1 || src.position/tile!=src.shared ||
            src.position>=dst.limit || src.adapter)
            throw invalid_argument("invalid Metal short prefix copy");
        for (size_t j=0;j<i;++j)
            if (copies[j].destination==destination)
                throw invalid_argument("repeated Metal prefix destination");
    }
    if (pool.free_pages.size()<copies.size()) throw length_error("Metal KV pool exhausted");
    // Hold the allocator lock from page selection through publication. A failed
    // command may dirty free rows, but never exposes them to an active session.
    @autoreleasepool {
        auto cmd=[pool.queue commandBuffer];
        auto blit=[cmd blitCommandEncoder];
        require(blit!=nil,"short prefix blit unavailable");
        for (size_t i=0;i<copies.size();++i) {
            auto& src=*copies[i].source->state_;
            const uint32_t page=pool.free_pages[pool.free_pages.size()-1-i];
            const size_t row=src.row_bytes,bytes=row*(src.position%tile);
            for (size_t layer=0;layer<src.m->config.layers;++layer) {
                const size_t begin=layer*pool.capacity;
                const size_t from=(begin+src.pages()[src.shared])*row,to=(begin+page)*row;
                [blit copyFromBuffer:pool.keys sourceOffset:from toBuffer:pool.keys destinationOffset:to size:bytes];
                [blit copyFromBuffer:pool.values sourceOffset:from toBuffer:pool.values destinationOffset:to size:bytes];
            }
        }
        [blit endEncoding];
        [cmd commit];
        [cmd waitUntilCompleted];
        require(cmd.status==MTLCommandBufferStatusCompleted,"short prefix copy failed");
    }
    for (auto [destination,source]:copies) {
        auto& dst=*destination->state_;
        auto& src=*source->state_;
        dst.shared=src.shared;
        copy_n(src.pages(),src.shared,dst.pages());
        dst.pages()[dst.shared]=pool.free_pages.back();
        pool.free_pages.pop_back();
        dst.count=src.count;
        dst.position=src.position;
        pool.hits+=src.position;
    }
}

void MetalSequence::attach_public_prefix(bool record_hit,uint32_t tokens) {
    auto& s=*state_;
    if (s.pool && !tokens) tokens=uint32_t(s.pool->prefix.size());
    if (!s.pool || s.position || s.count || !tokens || tokens%tile ||
        tokens>s.pool->prefix.size() || tokens>=s.limit)
        throw invalid_argument("invalid Metal prefix attachment");
    lock_guard guard(s.pool->lock);
    s.shared=tokens/tile;
    while (s.count<s.shared) {
        s.pages()[s.count]=uint32_t(s.count*tile);
        ++s.count;
    }
    s.position=tokens;
    if (record_hit) s.pool->hits+=s.position;
}
void MetalSequence::rewind_for_retry(uint32_t keep, MetalAdapter::Ptr adapter) {
    auto& s=*state_;
    if (!s.pool || s.adapter==adapter || !adapter || adapter->impl_->model!=s.m ||
        keep>=s.position || keep<s.shared*tile)
        throw invalid_argument("invalid Metal retry");
    s.release((keep+tile-1)/tile);
    s.position=keep;
    s.adapter=std::move(adapter);
}
void MetalSequence::reset() { state_->release(0); state_->position=0; }

vector<vector<float>> MetalSequence::decode(span<const MetalDecode> batch) {
    if (batch.empty() || batch.size()>tile) throw length_error("expected 1 to 64 Metal decode rows");
    vector<MetalPrompt> prompts;
    prompts.reserve(batch.size());
    for (auto& item:batch) prompts.push_back({item.session,{&item.token,1}});
    return prefill_batch(prompts);
}

vector<vector<float>> MetalSequence::prefill_batch(span<const MetalPrompt> batch,bool logits) {
    return run_batch(batch,logits,{});
}

vector<uint32_t> MetalSequence::greedy_batch(span<const MetalPrompt> batch) {
    return greedy_batch(batch,batch.size());
}

vector<uint32_t> MetalSequence::greedy_batch(span<const MetalPrompt> batch,size_t finished) {
    return greedy_batch(batch,finished,{},{});
}

vector<uint32_t> MetalSequence::greedy_batch(span<const MetalPrompt> batch,size_t finished,
                                             span<const uint32_t> watch,span<float> scores) {
    if (!finished || finished>batch.size() || batch.size()>tile)
        throw length_error("expected 1 to 64 Metal prompts with a nonempty output prefix");
    vector<uint32_t> winners(finished);
    run_batch(batch,true,winners,watch,scores);
    return winners;
}

vector<vector<float>> MetalSequence::capture_batch(span<const MetalPrompt> batch,span<float> features) {
    if (batch.empty() || batch.size()>tile ||
        features.size()!=batch.size()*batch.front().session.state_->m->config.hidden)
        throw invalid_argument("invalid Metal feature buffer");
    return run_batch(batch,true,{},{},{},features);
}

void MetalSequence::capture_down_batch(span<const MetalPrompt> batch,span<float> activations) {
    if (batch.empty() || batch.size()>tile ||
        activations.size()!=batch.size()*batch.front().session.state_->m->config.intermediate)
        throw invalid_argument("invalid Metal down activation buffer");
    run_batch(batch,false,{},{},{},activations,true);
}

vector<Sequence::FinalDownRow> MetalSequence::capture_final_down(span<const MetalPrompt> batch) {
    if (batch.empty() || batch.size()>tile) throw invalid_argument("invalid Metal training batch");
    const auto& c=batch.front().session.state_->m->config;
    const size_t n=batch.size(), a=c.intermediate, h=c.hidden;
    vector<float> storage(n*(a+h));
    vector<Sequence::FinalDownRow> rows(n);
    for (auto& row:rows) {
        row.activation.resize(a);
        row.residual.resize(h);
    }
    run_batch(batch,false,{},{},{},storage,true);
    for (size_t i=0;i<n;++i) {
        copy_n(storage.data()+i*a,a,rows[i].activation.data());
        copy_n(storage.data()+n*a+i*h,h,rows[i].residual.data());
    }
    return rows;
}

vector<vector<float>> MetalSequence::run_batch(span<const MetalPrompt> batch,bool logits,
                                                span<uint32_t> winners,span<const uint32_t> watch,
                                                span<float> scores,span<float> features,bool down_rows) {
    const auto n=batch.size();
    const auto outputs=winners.empty() ? n : winners.size();
    if (!n || n>tile) throw length_error("expected 1 to 64 Metal prompts");
    auto& first=*batch.front().session.state_;
    auto pool=first.pool;
    if (down_rows && first.m->config.family!=DenseFamily::Qwen2)
        throw invalid_argument("Metal Llama token inference does not support training");
    if (!pool) throw invalid_argument("Metal batch requires a shared pool");
    const auto vocab=first.m->config.vocab;
    if (watch.size()>32 || scores.size()!=watch.size()*winners.size())
        throw invalid_argument("invalid Metal watch buffer");
    for (auto id:watch) if (id>=vocab) throw out_of_range("Metal watch token out of range");
    vector<uint32_t> tokens,ends,starts;
    size_t entries=0,longest=0,reused=0;
    unsigned group=0;
    uint32_t compact_prefix=0;
#ifdef SLIE_METAL_DECODE_PAGE
    const bool decode_page=outputs<=3 && n==outputs+1 && batch.front().tokens.size()==1;
#endif
    for (size_t i=0;i<n;++i) {
        auto& s=*batch[i].session.state_;
        if (s.pool!=pool) throw invalid_argument("different Metal pools");
        for (size_t j=0;j<i;++j) if (&batch[i].session==&batch[j].session)
            throw invalid_argument("duplicate Metal session");
        auto ids=batch[i].tokens;
        if (ids.empty() || ids.size()>s.limit-s.position) throw length_error("invalid Metal prompt length");
        auto skip=s.reusable(ids);
        auto suffix=ids.subspan(skip);
        // A whole-page intermediate projection uses the paged scatter path.
        // Keep the final partial page on its original projection kernel.
        bool whole_pages=(!logits || !winners.empty()) && s.position%tile==0 && suffix.size()%tile==0;
        const size_t limit=n==1 && !logits && whole_pages ? lone_prompt_positions : prompt_positions;
        if (suffix.size()>limit-tokens.size() ||
            (!whole_pages && suffix.size()>tile-s.position%tile))
            throw length_error("Metal prompt batch exceeds position budget or crosses a page");
        auto kind=MetalPrompt::group(suffix.size());
#ifdef SLIE_METAL_DECODE_PAGE
        if (decode_page) {
            if (i<outputs) {
                if (!s.position || suffix.size()!=1)
                    throw invalid_argument("expected existing Metal decoders");
            } else {
                if (s.position%tile || suffix.size()!=tile)
                    throw invalid_argument("expected one aligned intermediate Metal page");
                compact_prefix=uint32_t(outputs);
                group=kind;
            }
        } else
#endif
        if (outputs<n && (kind!=2 || (i>=outputs && (s.position%tile || suffix.size()!=tile))))
            throw invalid_argument("mixed Metal batch requires tiled prompts then whole pages");
        if (i && kind!=group) {
            if (logits && group==0 && kind==1 && tokens.size()>=4)
                compact_prefix=uint32_t(tokens.size());
#ifdef SLIE_METAL_MIXED_FINAL
            else if (!winners.empty() && outputs==n && group==0 && kind==2 &&
                     i>=4 && tokens.size()==i &&
                     ranges::all_of(starts,[](uint32_t pos){return pos>0;}))
                compact_prefix=uint32_t(i);
#endif
            else throw invalid_argument("incompatible Metal prompt kernels");
        }
        group=kind;
        for (auto id:suffix) if (id>=vocab) throw out_of_range("invalid Metal token");
        starts.push_back(s.position);
        tokens.insert(tokens.end(),suffix.begin(),suffix.end());
        ends.push_back(uint32_t(tokens.size()-1));
        auto length=s.position+ids.size();
        entries+=(length+tile-1)/tile;
        longest=max(longest,length);
        reused+=skip;
    }
    lock_guard guard(pool->decode_lock);
    size_t cursor=3*tokens.size();
    pool->workspace(entries+cursor,logits ? outputs : 0);
    vector<vector<float>> results;
    if (winners.empty()) {
        results.resize(n);
        if (logits) for (auto& row:results) row.resize(vocab);
    }
    auto* pages=static_cast<uint32_t*>(pool->decode_pages.contents);
    try {
        size_t row=0;
        for (size_t i=0;i<n;++i) {
            auto& s=*batch[i].session.state_;
            s.reserve(batch[i].tokens);
            const auto end=starts[i]+batch[i].tokens.size();
            for (uint32_t pos=s.position;row<=ends[i];++row,++pos) {
                pages[3*row]=pos;
                pages[3*row+1]=uint32_t(cursor);
                // Preserve each original page's attention reduction order.
                auto boundary=std::min<size_t>(end,(size_t(pos)/tile+1)*tile);
                pages[3*row+2]=uint32_t((boundary+31)/32);
            }
            copy_n(s.pages(),s.count,pages+cursor);
            cursor+=s.count;
        }
        // Every token writes KV. Gather only the final rows that need a
        // vocabulary projection, retaining their corresponding pinned heads.
        @autoreleasepool {
            first.run(tokens,logits,longest,span(ends).first(outputs),group,
                      batch.first(outputs),compact_prefix,features,down_rows);
        }
        if (logits) {
            auto* src=static_cast<const float*>(pool->decode_scores.contents);
            // Keep selection inside the rollback boundary. A non-finite score
            // in any row invalidates the entire group before KV is committed.
            size_t cursor_score=0;
            for (auto& winner:winners) {
                winner=Sampler::argmax({src,vocab});
                for (auto id:watch) scores[cursor_score++]=src[id];
                src+=vocab;
            }
            for (auto& row_scores:results) {
                copy_n(src,vocab,row_scores.data());
                for (float value:row_scores) if (!isfinite(value)) throw domain_error("non-finite Metal logits");
                src+=vocab;
            }
        }
    } catch (...) {
        for (size_t i=0;i<n;++i) {
            auto& s=*batch[i].session.state_;
            s.release(uint32_t((starts[i]+tile-1)/tile));
            s.position=starts[i];
        }
        throw;
    }
    for (size_t i=0;i<n;++i)
        batch[i].session.state_->position=starts[i]+uint32_t(batch[i].tokens.size());
    if (reused) {
        lock_guard page_guard(pool->lock);
        pool->hits+=reused;
    }
    return results;
}

vector<MetalSequence::ChoiceScores> MetalSequence::trace_choices(uint32_t token,uint32_t left,uint32_t right) {
    const auto& c=state_->m->config;
    if (left>=c.vocab || right>=c.vocab || left==right) throw invalid_argument("invalid trace choices");
    vector<ChoiceScores> trace(2+2*size_t(c.layers));
    auto scores=prefill_impl({&token,1},true,span(trace).first(trace.size()-1),left,right);
    trace.back()={scores[left],scores[right]};
    return trace;
}

vector<float> MetalSequence::prefill(span<const uint32_t> tokens,bool logits) {
    return prefill_impl(tokens,logits);
}

vector<float> MetalSequence::probe(span<const uint32_t> tokens,Probe request) {
    const auto& c=state_->m->config;
    const size_t sites=3ULL*c.layers;
    if (c.family!=DenseFamily::Qwen2 || state_->adapter || c.hidden%32 || request.site>=sites ||
        (request.delta.empty() ? request.capture.size()!=sites*c.hidden :
         (!request.capture.empty() || request.delta.size()!=c.hidden)) ||
        request.capture.size_bytes()>(128ULL<<20))
        throw invalid_argument("invalid base probe");
    for (float v:request.delta) if (!isfinite(v)) throw invalid_argument("invalid probe delta");
    return prefill_impl(tokens,true,{},0,0,&request);
}

vector<float> MetalSequence::prefill_impl(span<const uint32_t> tokens,bool logits,
                                         span<ChoiceScores> trace,uint32_t left,uint32_t right,Probe* probe) {
    auto& s=*state_;
    auto start=s.position;
    const auto vocab=s.m->config.vocab;
    if (tokens.empty() || tokens.size()>s.limit-start) throw length_error("invalid Metal prompt length");
    for (auto id : tokens) if (id>=vocab) throw out_of_range("invalid Metal token");
    vector<float> result(logits ? vocab : 0);
    try {
        s.reserve(tokens);
        tokens=tokens.subspan(s.position-start);
        if (probe && tokens.empty()) throw invalid_argument("probe needs private tokens");
        // Larger command buffers are only for contiguous tensor prefill.
        // Paged requests, debugging and INT4 keep the original dispatch boundaries.
        const bool wide=!s.pool && !probe && trace.empty() && !s.adapter &&
                        s.m->tensor_linear && s.m->flash_tensor && s.storage!=kv_tag(KVFormat::Int4);
        const auto window=projection_rows(s.m->config,s.storage!=0,wide ? s.m->solo_pages : 4);
        while (!tokens.empty()) {
            // Only private contiguous KV can cross pages. Preserve the original
            // kernel selection for the trailing partial chunk.
            const auto room=s.pool ? tile-s.position%tile :
                min(window,max(tile,tokens.size()/tile*tile));
            auto part=tokens.first(min(room,tokens.size()));
            tokens=tokens.subspan(part.size());
            @autoreleasepool { s.run(part,logits && tokens.empty(),0,{},0,{},0,{},false,trace,left,right,tokens.empty() ? probe : nullptr); }
        }
        if (logits) memcpy(result.data(),s.scores.contents,result.size()*sizeof(float));
        for (float v : result) if (!isfinite(v)) throw domain_error("non-finite Metal logits");
        if (!start && s.shared) {
            lock_guard guard(s.pool->lock);
            s.pool->hits+=s.shared*tile;
        }
    } catch (...) {
        s.release(uint32_t((start+tile-1)/tile));
        s.position=start;
        throw;
    }
    return result;
}
}
