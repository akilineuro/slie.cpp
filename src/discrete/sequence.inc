// Compiled by the selected device compiler, or separately as a host verification target.
#include "slie/discrete.hpp"
#include "kernels.hpp"
#ifdef SLIE_CUDA_FAST
#include <math_constants.h>
#include "cuda_fast.cuh"
#endif
#include <algorithm>
#include <map>
#include <mutex>
#ifdef SLIE_CUDA_TENSOR
#include "cuda_tensor.cuh"
#endif

namespace slie {
namespace d=discrete;
using std::size_t;

const char* DiscreteSequence::backend() noexcept {
#if defined(SLIE_DISCRETE_HOST)
    return "host-check";
#elif defined(SLIE_CUDA)
    return "cuda";
#else
    return "hip";
#endif
}

namespace {
constexpr size_t page=DiscreteKVPool::page_tokens;
static_assert(page==16);
size_t pages(size_t n) { return n/page+(n%page!=0); }
size_t slot_bytes(const Qwen2Config& c,DiscreteKVFormat format) {
    return d::product(d::product(format==DiscreteKVFormat::FP32 ? 8 : 4,c.kv_width()),c.layers);
}
size_t valid_limit(const Qwen2& model,size_t n) {
    if (!n || n>model.config().context) throw std::invalid_argument("invalid device context");
    return n;
}
}

struct DiscreteAdapter::State {
    const Qwen2* model;
    d::Buffer a,b;
    size_t rank;
    double scale;
    bool positive;
    size_t component;
    float minimum;
    explicit State(const OutputAdapter& adapter)
        :model(&adapter.model()),a(d::product(adapter.head().weights().a.size(),sizeof(float))),
         b(d::product(adapter.head().weights().b.size(),sizeof(float))),rank(adapter.head().rank()),
         scale(double(adapter.head().alpha())/double(rank)),positive(adapter.head().rectified()) {
        component=adapter.head().gated_component();
        minimum=adapter.head().gate() ? adapter.head().gate()->minimum : 0.f;
        auto& f=adapter.head().weights();
        d::upload(a.data,f.a.data(),f.a.size()*sizeof(float));
        d::upload(b.data,f.b.data(),f.b.size()*sizeof(float));
    }
};
DiscreteAdapter::DiscreteAdapter(const OutputAdapter& adapter):state_(std::make_unique<State>(adapter)) {}
DiscreteAdapter::~DiscreteAdapter()=default;

namespace {
constexpr size_t group_size=16;
#ifdef SLIE_CUDA_TENSOR
constexpr size_t max_group=d::tensor::batch_limit;
#else
constexpr size_t max_group=group_size;
#endif
template<class Op> struct Grouped {
    Op ops[group_size];
    size_t stride;
    SLIE_DEVICE void operator()(size_t i) const { ops[i/stride](i%stride); }
    SLIE_DEVICE double partial(size_t i,size_t lane) const {
        return ops[i/stride].partial(i%stride,lane);
    }
    SLIE_DEVICE void store(size_t i,double sum) const { ops[i/stride].store(i%stride,sum); }
};

template<bool reduction=false,class Make>
void dispatch(size_t count,size_t stride,Make make) {
    auto run=[](size_t n,auto op) {
        if constexpr (reduction) d::reduce(n,op);
        else d::launch(n,op);
    };
    if (count==1) return run(stride,make(0));
    Grouped<decltype(make(0))> group{};
    static_assert(sizeof(group)<4096);
    group.stride=stride;
    for (size_t i=0;i<count;++i) group.ops[i]=make(i);
    run(d::product(count,stride),group);
}

struct Row {
    std::uint32_t token;
    size_t pos,slot;
    d::PageMap mapping{};
    float* result=nullptr;
    float* residuals=nullptr;
    d::Weight a{},b{};
    size_t rank=0;
    double scale=1;
    bool positive=false;
    size_t component=0;
    float minimum=0;
};
struct Frame {
    d::Buffer table,work,rms{sizeof(double)};
    float *x,*normalized,*q,*mix,*gate,*up,*scores,*out,*low;
    d::PageMap mapping() const { return {static_cast<const size_t*>(table.data)}; }
    double* inverse() const { return static_cast<double*>(rms.data); }
    static size_t workspace(const Qwen2Config& c,size_t limit,size_t rank) {
        static_assert(sizeof(size_t)>=8);
        size_t vectors=4*size_t(c.hidden)+2*size_t(c.intermediate)+c.vocab+rank;
        size_t attention=d::product(limit,c.heads);
        if (attention>size_t(-1)-vectors) throw std::length_error("device workspace overflow");
        return d::product(sizeof(float),vectors+attention);
    }
    Frame(const Qwen2Config& c,size_t limit)
        : table(d::product(pages(limit),sizeof(size_t))),work(workspace(c,limit,c.hidden)) {
        x=work.floats();
        normalized=x+c.hidden;
        q=normalized+c.hidden;
        mix=q+c.hidden;
        gate=mix+c.hidden;
        up=gate+c.intermediate;
        scores=up+c.intermediate;
        out=scores+size_t(limit)*c.heads;
        low=out+c.vocab;
    }
};
}

struct DiscreteKVPool::State {
    const Qwen2* owner;
    Qwen2Config c;
    size_t capacity;
    std::mutex mutex;
    std::vector<std::uint32_t> prefix;
    std::vector<size_t> available;
    std::uint64_t hits=0;
    struct Upload {
        std::map<std::string,d::Buffer> storage;
        std::map<std::string,d::Weight> weights;
        explicit Upload(const Qwen2& model) {
            auto put=[&](const std::string& name,unsigned kind,const void* bytes,size_t n) {
                auto& buffer=storage.try_emplace(name,n).first->second;
                d::upload(buffer.data,bytes,n);
                weights.emplace(name,d::Weight{static_cast<const d::Byte*>(buffer.data),kind});
            };
            for (const auto& tensor:model.file().model().tensors) {
                auto bytes=model.file().raw(tensor.name);
                put(tensor.name,tensor.kind,bytes.data(),bytes.size());
                model.file().release_pages(bytes);
            }
        }
    };
    std::shared_ptr<const Upload> upload;
    DiscreteKVFormat format;
    d::Buffer cache;
    std::vector<std::unique_ptr<Frame>> frames;
#ifdef SLIE_CUDA_TENSOR
    std::unique_ptr<d::tensor::Pipeline> pipeline;
#endif
    size_t width() const noexcept {
#ifdef SLIE_CUDA_TENSOR
        if(pipeline) return max_group;
#endif
        return group_size;
    }
    void prepare(size_t n) {
        if (n>group_size) throw std::length_error("oversized device group");
        while (frames.size()<n)
            frames.push_back(std::make_unique<Frame>(c,std::min<size_t>(c.context,capacity)));
    }
    State(const Qwen2& model,size_t slots,std::span<const std::uint32_t> ids,
          DiscreteKVFormat storage,std::shared_ptr<const Upload> existing={})
        : owner(&model),c(model.config()),capacity(slots),prefix(ids.begin(),ids.end()),
          upload(existing ? std::move(existing) : std::make_shared<Upload>(model)),
          format(storage),cache(d::product(slots,slot_bytes(c,storage))) {
#ifdef SLIE_CUDA_TENSOR
        if(d::tensor::Pipeline::supported(c)) pipeline=std::make_unique<d::tensor::Pipeline>(c,format);
#endif
        prepare(1);
        available.reserve(slots/page);
        for (size_t end=slots;end>prefix.size();end-=page) available.push_back(end-page);
        if (!prefix.empty()) {
            std::vector<size_t> pinned;
            for (size_t i=0;i<prefix.size();i+=page) pinned.push_back(i);
            d::upload(frames[0]->table.data,pinned.data(),pinned.size()*sizeof(size_t));
            prepare(group_size);
            static_assert(group_size==page);
            for (size_t start=0;start<prefix.size();start+=group_size) {
                Row rows[group_size]{};
                for (size_t j=0;j<group_size;++j) {
                    const size_t pos=start+j;
                    rows[j]={prefix[pos],pos,pos,frames[0]->mapping()};
                }
                forward(rows);
            }
            d::synchronize();
        }
    }

    void forward(std::span<const Row> rows) {
#ifdef SLIE_DISCRETE_HOST
        ++forward_groups;
#endif
#ifdef SLIE_CUDA_TENSOR
        if(pipeline) {
            d::tensor::Input inputs[max_group];
            for(size_t i=0;i<rows.size();++i) {
                auto& r=rows[i];
                inputs[i]={r.token,unsigned(r.pos),r.slot,r.mapping};
            }
            pipeline->run({inputs,rows.size()},c,upload->weights,cache.data,capacity);
            return output(rows,pipeline->normalized);
        }
#endif
        size_t n=rows.size(),length=0;
        for (auto& r:rows) length=std::max(length,r.pos+1);
        size_t h=c.hidden,k=c.kv_width(),w=c.head_width(),f=c.intermediate;
        size_t group=c.heads/c.kv_heads;
        auto weight=[&](const std::string& name){return upload->weights.at(name);};
        auto elements=[&](size_t width,auto make) {
            dispatch(n,width,[&](size_t i){return make(*frames[i],rows[i]);});
        };
        auto norm=[&](const std::string& name) {
            auto scale=weight(name);
            dispatch<true>(n,1,[&](size_t i){
                auto& t=*frames[i];
                return d::InverseRms{t.x,t.inverse(),h,c.rms_epsilon};
            });
            elements(h,[&](Frame& t,Row){return d::Normalize{t.x,t.inverse(),scale,t.normalized};});
        };
        auto projection=[&](size_t count,size_t width,auto make) {
#ifdef SLIE_CUDA_FAST
            d::matrix(count,width,make);
#else
            dispatch<true>(count,width,make);
#endif
        };
        auto linear=[&](size_t width,d::Weight matrix,d::Weight bias,float* Frame::*src,
                        float* Frame::*dst,size_t inner,bool residual=false,float* kv=nullptr) {
            projection(n,width,[&](size_t i){
                auto& t=*frames[i];
                auto target=kv ? kv+rows[i].slot*k : t.*dst;
                return d::Multiply{matrix,bias,t.*src,target,inner,1,residual};
            });
        };
        const size_t qw=c.query_width();
        auto normalize_rows=[&](size_t width,size_t count,d::Weight gain,auto data) {
            for(size_t j=0;j<count;++j) {
                dispatch<true>(n,1,[&](size_t i){
                    return d::InverseRms{data(*frames[i],rows[i])+j*width,frames[i]->inverse(),width,c.rms_epsilon};
                });
                elements(width,[&](Frame& t,Row r){
                    auto x=data(t,r)+j*width;
                    return d::Normalize{x,t.inverse(),gain,x};
                });
            }
        };
        auto finish=[&](const std::string& name) {
            if(!c.sandwich()) return;
            normalize_rows(h,1,weight(name),[](Frame& t,Row){ return t.normalized; });
            elements(h,[](Frame& t,Row){return d::Add{t.x,t.normalized};});
        };
        auto capture=[&](size_t depth) {
            for(size_t i=0;i<n;++i) if(rows[i].residuals)
                d::download(rows[i].residuals+depth*h,frames[i]->x,h*sizeof(float));
        };
        auto embedding=weight("token_embd.weight");
        elements(h,[&](Frame& t,Row r){return d::Embed{embedding,t.x,size_t(r.token)*h,c.sandwich()?sqrtf(float(h)):1.f};});
        capture(0);
        for (size_t l=0;l<c.layers;++l) {
            auto b="blk."+std::to_string(l)+".";
            auto keys=cache.floats()+2*l*capacity*k;
            auto values=keys+capacity*k;
            auto project=[&](const std::string& name,float* kv) {
                linear(kv ? k : qw,weight(b+name+".weight"),c.qkv_bias()?weight(b+name+".bias"):d::Weight{},
                       &Frame::normalized,&Frame::q,h,false,kv);
            };
            norm(b+"attn_norm.weight");
            project("attn_q",nullptr);
            project("attn_k",keys);
            project("attn_v",values);
            if(c.sandwich()) {
                normalize_rows(w,c.heads,weight(b+"attn_q_norm.weight"),[](Frame& t,Row){return t.q;});
                normalize_rows(w,c.kv_heads,weight(b+"attn_k_norm.weight"),[&](Frame&,Row r){return keys+r.slot*k;});
            }
            const auto layer=uint32_t(l);
            elements(qw/2,[&](Frame& t,Row r){return d::Rotate{t.q,w,r.pos,c.frequency(layer),c.position_scale(layer)};});
            elements(k/2,[&](Frame&,Row r){return d::Rotate{keys+r.slot*k,w,r.pos,c.frequency(layer),c.position_scale(layer)};});
            auto span_length=[&](Row r){return c.history(layer,uint32_t(r.pos+1));};
            auto mapping=[&](Row r){return d::PageMap{r.mapping.slots,r.pos+1-span_length(r)};};
#ifdef SLIE_CUDA_FAST
            d::AttentionRows batch{};
            batch.values=values;
            for (size_t i=0;i<n;++i) {
                auto& t=*frames[i];
                batch.scores[i]={t.q,keys,t.scores,span_length(rows[i]),w,group,k,mapping(rows[i]),c.heads};
                batch.out[i]=t.mix;
            }
            d::attention(batch,unsigned(n),length);
#else
            elements(length*c.heads,[&](Frame& t,Row r){
                return d::Scores{t.q,keys,t.scores,span_length(r),w,group,k,mapping(r),c.heads};
            });
            elements(c.heads,[&](Frame& t,Row r){return d::Softmax{t.scores,span_length(r)};});
            elements(qw,[&](Frame& t,Row r){
                return d::Mix{t.scores,values,t.mix,span_length(r),w,group,k,mapping(r)};
            });
#endif
            linear(h,weight(b+"attn_output.weight"),{},&Frame::mix,c.sandwich()?&Frame::normalized:&Frame::x,qw,!c.sandwich());
            finish(b+"post_attention_norm.weight");
            norm(b+"ffn_norm.weight");
            linear(f,weight(b+"ffn_gate.weight"),{},&Frame::normalized,&Frame::gate,h);
            linear(f,weight(b+"ffn_up.weight"),{},&Frame::normalized,&Frame::up,h);
            elements(f,[&](Frame& t,Row){return d::SwiGLU{t.gate,t.up,c.sandwich()};});
            linear(h,weight(b+"ffn_down.weight"),{},&Frame::gate,c.sandwich()?&Frame::normalized:&Frame::x,f,!c.sandwich());
            finish(b+"post_ffw_norm.weight");
            capture(l+1);
        }
        if(std::ranges::any_of(rows,[](const Row& r){return r.result!=nullptr;})) {
            norm("output_norm.weight");
            output(rows,nullptr);
        }
    }

    // Gather only final positions. There is at most one result per prompt
    // table, independent of the number of token positions in the group.
    void output(std::span<const Row> rows,const float* contiguous) {
        size_t selected[group_size],count=0;
        for(size_t i=0;i<rows.size();++i) if(rows[i].result) {
            if(count==group_size) throw std::length_error("too many device results");
            selected[count++]=i;
        }
        if(!count) return;
        auto& weights=upload->weights;
        auto bias=weights.contains("output.bias") ? weights.at("output.bias") : d::Weight{};
        auto head=weights.at(c.tied_output ? "token_embd.weight" : "output.weight");
        auto source=[&](size_t i)->const float* {
            return contiguous ? contiguous+i*c.hidden : frames[i]->normalized;
        };
        auto make=[&](size_t j){
            return d::Multiply{head,bias,source(selected[j]),frames[j]->out,c.hidden};
        };
#ifdef SLIE_CUDA_PACKED
        if(pipeline) {
            d::MatrixRows m{};
            for(size_t j=0;j<count;++j) {
                m.x[j]=source(selected[j]);
                m.y[j]=frames[j]->out;
            }
            d::packed::vectors(nullptr,head,bias,m,unsigned(count),c.vocab,c.hidden,false);
        } else d::matrix(count,c.vocab,make);
#elif defined(SLIE_CUDA_FAST)
        d::matrix(count,c.vocab,make);
#else
        dispatch<true>(count,c.vocab,make);
#endif
        for (size_t j=0;j<count;++j) {
            auto i=selected[j];
            auto& t=*frames[j];
            if (auto rank=rows[i].rank) {
                d::matvec(rank,{rows[i].a,{},source(i),t.low,c.hidden,1,false,rows[i].positive,
                                rows[i].component,rows[i].minimum});
                d::matvec(c.vocab,{rows[i].b,{},t.low,t.out,rank,rows[i].scale,true});
            }
        }
        for (size_t j=0;j<count;++j) {
            auto i=selected[j];
            d::download(rows[i].result,frames[j]->out,c.vocab*sizeof(float));
            for (float v:std::span(rows[i].result,c.vocab))
                if (!std::isfinite(v)) throw std::domain_error("nonfinite device logits");
        }
    }
};

DiscreteKVPool::DiscreteKVPool(const Qwen2& model,std::uint64_t slots,std::uint64_t bytes,
                               std::span<const std::uint32_t> ids,DiscreteKVFormat format) {
    if(format!=DiscreteKVFormat::FP32) {
#ifdef SLIE_CUDA_TENSOR
        if((format!=DiscreteKVFormat::FP16 && format!=DiscreteKVFormat::BF16) ||
           !d::tensor::Pipeline::supported(model.config()))
#endif
            throw std::invalid_argument("16-bit KV requires a supported CUDA tensor model");
    }
    auto capacity=std::min(slots,bytes/slot_bytes(model.config(),format))/page*page;
    if (ids.size()%page || ids.size()>=capacity || ids.size()>=model.config().context)
        throw std::invalid_argument("invalid device KV capacity or unaligned public prefix");
    for (auto id:ids) if (id>=model.config().vocab) throw std::out_of_range("invalid public token");
    for (auto& t:model.file().model().tensors) {
        switch (t.kind) {
            case 0: case 1: case 6: case 8: case 12: case 14: case 30: break;
            default: throw std::invalid_argument("unsupported device tensor "+t.name+" "+t.type);
        }
    }
    state_=std::make_shared<State>(model,capacity,ids,format);
}

DiscreteKVPool DiscreteKVPool::replica() const {
    auto copy=*this;
    const auto& p=*state_;
    copy.state_=std::make_shared<State>(*p.owner,p.capacity,p.prefix,p.format,p.upload);
    return copy;
}

size_t DiscreteKVPool::prefill_width() const noexcept {return state_->width();}
DiscreteCacheStats DiscreteKVPool::stats() const {
    auto& p=*state_;
    std::lock_guard lock(p.mutex);
    return {p.capacity,p.capacity-p.available.size()*page,p.hits,slot_bytes(p.c,p.format)};
}

struct DiscreteSequence::State {
    std::shared_ptr<DiscreteKVPool::State> pool;
    DiscreteAdapter::Ptr adapter;
    std::uint32_t limit,position=0;
    std::vector<size_t> slots;

    Row row(std::uint32_t token,size_t pos) const {
        Row r{token,pos,slots[pos/page]+pos%page};
        if (adapter) {
            auto& head=*adapter->state_;
            r.a.bytes=static_cast<const d::Byte*>(head.a.data);
            r.b.bytes=static_cast<const d::Byte*>(head.b.data);
            r.rank=head.rank;
            r.scale=head.scale;
            r.positive=head.positive;
            r.component=head.component;
            r.minimum=head.minimum;
        }
        return r;
    }
    void release(size_t count) noexcept {
        while (slots.size()>count) {
            if (slots.back()>=pool->prefix.size()) pool->available.push_back(slots.back());
            slots.pop_back();
        }
    }
};

DiscreteSequence::DiscreteSequence(const Qwen2& model,std::uint32_t capacity,OutputAdapter::Ptr adapter,DiscreteKVFormat format)
    : DiscreteSequence(DiscreteKVPool(model,pages(valid_limit(model,capacity))*page,UINT64_MAX,{},format),capacity,
                       adapter ? std::make_shared<DiscreteAdapter>(*adapter) : nullptr) {}

DiscreteSequence::DiscreteSequence(const DiscreteKVPool& pool,std::uint32_t limit,DiscreteAdapter::Ptr adapter) {
    valid_limit(*pool.state_->owner,limit);
    if (adapter && adapter->state_->model!=pool.state_->owner)
        throw std::invalid_argument("adapter model mismatch");
    state_=std::make_unique<State>();
    state_->pool=pool.state_;
    state_->adapter=std::move(adapter);
    state_->limit=limit;
}
DiscreteSequence::~DiscreteSequence() { reset(); }
std::uint32_t DiscreteSequence::size() const noexcept {return state_->position;}
void DiscreteSequence::attach_public_prefix() {
    auto& s=*state_;
    auto& p=*s.pool;
    std::lock_guard lock(p.mutex);
    if (s.position || !s.slots.empty() || p.prefix.empty() || p.prefix.size()>=s.limit)
        throw std::invalid_argument("invalid device prefix attachment");
    s.slots.reserve(p.prefix.size()/page);
    for (size_t j=0;j<p.prefix.size();j+=page) s.slots.push_back(j);
    s.position=std::uint32_t(p.prefix.size());
    p.hits+=s.position;
}
void DiscreteSequence::reset() noexcept {
    std::lock_guard lock(state_->pool->mutex);
    state_->release(0);
    state_->position=0;
}
std::vector<float> DiscreteSequence::step(std::uint32_t token) {return prefill({&token,1});}
std::vector<float> DiscreteSequence::prefill(std::span<const std::uint32_t> ids,bool logits) {
    DiscretePrompt item{*this,ids,logits};
    auto results=prefill_batch({&item,1});
    return std::move(results.front());
}

std::vector<std::vector<float>> DiscreteSequence::decode(std::span<const DiscreteDecode> batch) {
    if (batch.empty() || batch.size()>64) throw std::length_error("invalid device decode batch");
    std::vector<DiscretePrompt> items;
    items.reserve(batch.size());
    for (auto& item:batch) items.push_back({item.sequence,{&item.token,1}});
    return prefill_batch(items);
}

std::vector<std::vector<float>> DiscreteSequence::prefill_batch(std::span<const DiscretePrompt> batch) {
    if (batch.empty() || batch.size()>64) throw std::length_error("invalid device batch");
    auto& p=*batch.front().sequence.state_->pool;
    std::lock_guard lock(p.mutex);
    size_t reuse[64]{},needed=0,positions=0;
    std::vector<std::vector<float>> results(batch.size());
    for (size_t i=0;i<batch.size();++i) {
        auto& s=*batch[i].sequence.state_;
        if (s.pool.get()!=&p) throw std::invalid_argument("mixed device pools");
        for (size_t j=0;j<i;++j)
            if (&batch[j].sequence==&batch[i].sequence) throw std::invalid_argument("duplicate sequence");
        auto ids=batch[i].tokens;
        if(!batch[i].residuals.empty()) {
            if(p.format!=DiscreteKVFormat::FP32 || p.width()>group_size ||
               batch[i].residuals.size()!=size_t(p.c.hidden)*(size_t(p.c.layers)+1))
                throw std::invalid_argument("trace needs the discrete FP32 reference path and one row per depth");
        }
        if (ids.empty() || ids.size()>s.limit-s.position)
            throw std::length_error("invalid device prefill length");
        for (auto id:ids) if (id>=p.c.vocab) throw std::out_of_range("invalid token ID");
        if (!s.position && ids.size()>p.prefix.size() && std::equal(p.prefix.begin(),p.prefix.end(),ids.begin()))
            reuse[i]=p.prefix.size();
        auto total=pages(s.position+ids.size());
        needed+=total-s.slots.size()-reuse[i]/page;
        positions+=ids.size()-reuse[i];
        if (needed>p.available.size()) throw std::length_error("device KV pool exhausted");
        s.slots.reserve(total);
        if (batch[i].logits) results[i].resize(p.c.vocab);
    }
    p.prepare(std::min(group_size,positions));
    try {
        Row rows[max_group]{};
        const size_t width=p.width();
        size_t count=0,tables=0;
        for (size_t i=0;i<batch.size();++i) {
            auto& s=*batch[i].sequence.state_;
            auto ids=batch[i].tokens;
            for (size_t j=0;j<reuse[i];j+=page) s.slots.push_back(j);
            while (s.slots.size()<pages(s.position+ids.size())) {
                s.slots.push_back(p.available.back());
                p.available.pop_back();
            }
            // One table per prompt in the group. Its positions write distinct
            // slots before attention reads only the causal prefix at each layer.
            for (size_t j=reuse[i];j<ids.size();++j) {
                if (j==reuse[i] && tables==group_size) {
                    p.forward({rows,count});
                    count=tables=0;
                }
                if (j==reuse[i] || !count) {
                    auto& table=p.frames[tables++]->table;
                    d::upload(table.data,s.slots.data(),s.slots.size()*sizeof(size_t));
                }
                auto& r=rows[count++];
                r=s.row(ids[j],s.position+j);
                r.mapping=p.frames[tables-1]->mapping();
                if(j+1==ids.size()) {
                    if(batch[i].logits) r.result=results[i].data();
                    if(!batch[i].residuals.empty()) r.residuals=batch[i].residuals.data();
                }
                if (count==width) {
                    p.forward({rows,count});
                    count=tables=0;
                }
            }
        }
        if (count) p.forward({rows,count});
        if (!batch.back().logits) d::synchronize();
    } catch (...) {
        for (auto& item:batch) {
            auto& s=*item.sequence.state_;
            s.release(pages(s.position));
        }
        throw;
    }
    for (size_t i=0;i<batch.size();++i) {
        p.hits+=reuse[i];
        batch[i].sequence.state_->position+=std::uint32_t(batch[i].tokens.size());
    }
    return results;
}
}
