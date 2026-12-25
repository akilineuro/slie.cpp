#include "slie/sequence.hpp"
#include "slie/cpu.hpp"
#include "pages.hpp"
#include "projection_input.hpp"
#ifdef SLIE_OFFLINE_SPARSE
#include "sparse_probe.hpp"
#endif
#include "parallel.hpp"
#include "swiglu.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <chrono>
#include <stdexcept>

namespace slie {
using namespace std;
namespace cpu {
void rope(span<float> heads, uint32_t width, uint32_t position, float base, RotaryLayout layout,float position_scale) {
    if (!width || width % 2 || heads.empty() || heads.size() % width ||
        !isfinite(base) || base <= 0) throw invalid_argument("invalid rotary dimensions or base");
    const bool adjacent = layout == RotaryLayout::Interleaved;
    const size_t offset = adjacent ? 1 : width/2;
    for (size_t j = 0; j < width/2; ++j) {
        double angle = double(position) * position_scale * pow(double(base), -2.0*double(j)/width);
        double c = cos(angle), s = sin(angle);
        for (size_t i = adjacent ? 2*j : j; i < heads.size(); i += width) {
            double x = heads[i], y = heads[i + offset];
            heads[i] = float(c*x - s*y);
            heads[i + offset] = float(s*x + c*y);
        }
    }
}

void softmax(span<float> scores) {
    if (scores.empty()) throw invalid_argument("empty softmax");
    double peak = *max_element(scores.begin(), scores.end());
    if (!isfinite(peak)) throw domain_error("invalid softmax maximum");
    double sum = 0;
    for (auto& x : scores) {
        x = float(exp(double(x) - peak));
        sum += x;
    }
    if (!isfinite(sum)) throw domain_error("invalid softmax input");
    for (auto& x : scores) x = float(x / sum);
}

constexpr size_t parallel_attention_length=128;

template<size_t Lanes=8, class Row>
static vector<float> attend(Values query, size_t length, uint32_t width, uint32_t kv_heads, Row row) {
    const size_t stride=size_t(width)*kv_heads;
    const auto heads=query.size()/width;
    const auto group=heads/kv_heads;
    const double scale=1.0/sqrt(double(width));
    const auto tile=min<size_t>(512,length);
    if (tile>vector<float>().max_size()/heads) throw length_error("attention scores too large");
    vector<float> result(query.size()), scores(tile*heads), scratch(stride);
    vector<double> accum(query.size()), peaks, sums;
    if (tile<length) {
        peaks.assign(heads,-numeric_limits<double>::infinity());
        sums.resize(heads);
    }
    // Pack queries sharing a key head across independent SIMD lanes.
    // Each dot still accumulates in dimension order. Unused lanes are zero.
    using Heads=array<double,Lanes>;
    vector<Heads> packed;
    if (length>=16 && group>Lanes/2 && group<=Lanes) {
        packed.resize(stride);
        for (size_t g=0;g<kv_heads;++g)
            for (size_t h=0;h<group;++h)
                for (size_t j=0;j<width;++j)
                    packed[g*width+j][h]=query[(g*group+h)*width+j];
    }
    // Read each K/V row once for all query heads, even when storage requires conversion.
    for (size_t begin=0; begin<length; begin+=tile) {
        auto count=min(tile,length-begin);
        for (size_t t=0; t<count; ++t) {
            const auto* keys=row(begin+t,false,scratch.data());
            if (!packed.empty()) {
                for (size_t g=0;g<kv_heads;++g) {
                    Heads dots{};
                    for (size_t j=g*width;j<(g+1)*width;++j)
                        for (size_t h=0;h<dots.size();++h)
                            dots[h]+=packed[j][h]*keys[j];
                    for (size_t h=0;h<group;++h)
                        scores[(g*group+h)*tile+t]=float(dots[h]*scale);
                }
                continue;
            }
            for (size_t head=0; head<heads; ++head) {
                const auto* key=keys+(head/group)*width;
                const auto* q=query.data()+head*width;
                double dot=0;
                for (size_t j=0; j<width; ++j) dot+=double(q[j])*key[j];
                scores[head*tile+t]=float(dot*scale);
            }
        }
        for (size_t head=0; head<heads; ++head) {
            auto chunk=span(scores).subspan(head*tile,count);
            if (tile==length) {
                softmax(chunk);
                continue;
            }
            // Express previous numerator and denominator relative to the new maximum.
            double peak=max(peaks[head],double(*max_element(chunk.begin(),chunk.end())));
            if (!isfinite(peak)) throw domain_error("invalid attention peak");
            double factor=exp(peaks[head]-peak);
            peaks[head]=peak;
            sums[head]*=factor;
            for (size_t j=0; j<width; ++j) accum[head*width+j]*=factor;
            for (float& score : chunk) {
                score=float(exp(double(score)-peak));
                sums[head]+=score;
            }
            if (!isfinite(sums[head])) throw domain_error("invalid attention score");
        }
        for (size_t t=0; t<count; ++t) {
            const auto* values=row(begin+t,true,scratch.data());
            for (size_t head=0; head<heads; ++head) {
                const auto* value=values+(head/group)*width;
                const auto weight=double(scores[head*tile+t]);
                for (size_t j=0; j<width; ++j) accum[head*width+j]+=weight*value[j];
            }
        }
    }
    if (tile==length) {
        for (size_t j=0; j<accum.size(); ++j) result[j]=float(accum[j]);
    } else {
        for (size_t j=0; j<accum.size(); ++j) result[j]=float(accum[j]/sums[j/width]);
    }
    return result;
}

// When a single token cannot use position-level parallelism, divide
// independent query heads among workers. Each task sees its original
// K/V head, with private scratch for just that slice.
template<class Row>
static vector<float> attend_one(Values query, size_t length, uint32_t width, uint32_t kv_heads, Row row) {
    const size_t stride=size_t(width)*kv_heads;
    const size_t group=query.size()/stride;
    if (length<parallel_attention_length || group<5 || group>8 || thread_count()==1)
        return attend(query,length,width,kv_heads,[&](size_t pos,bool value,float* scratch) {
            return row(pos,value,scratch,0,stride);
        });
    vector<float> result(query.size());
    parallel_rows(size_t(kv_heads)*2,[&](size_t first,size_t last) {
        for (size_t job=first;job<last;++job) {
            const size_t g=job/2;
            const auto base=g*group*width;
            const auto middle=base+(group/2)*width;
            const auto begin=job%2 ? middle : base;
            const auto end=job%2 ? base+group*width : middle;
            auto part=attend<4>(query.subspan(begin,end-begin),length,width,1,
                [&](size_t pos,bool value,float* scratch) {
                    return row(pos,value,scratch,g*width,width);
                });
            copy(part.begin(),part.end(),result.data()+begin);
        }
    });
    return result;
}

vector<float> attention(Values query, Values keys, Values values, uint32_t width, uint32_t kv_heads) {
    const size_t stride = size_t(width) * kv_heads;
    if (!stride || query.empty() || query.size() % stride || keys.empty() ||
        keys.size() % stride || values.size() != keys.size())
        throw invalid_argument("invalid grouped attention shapes");
    return attend_one(query,keys.size()/stride,width,kv_heads,[&](size_t pos,bool value,float*,size_t offset,size_t){
        return (value ? values : keys).data()+pos*stride+offset;
    });
}
}

KVFormat kv_format(string_view name) {
    if (name=="fp32") return KVFormat::FP32;
    if (name=="bf16") return KVFormat::BF16;
    if (name=="int8") return KVFormat::Int8;
    if (name=="int4") return KVFormat::Int4;
    if (name=="fp8_e4m3fn") return KVFormat::FP8E4M3FN;
    throw invalid_argument("expected fp32, bf16, int8, int4 or fp8_e4m3fn KV format");
}

KVPool::KVPool(const Qwen2& m, uint64_t tokens, Precision precision, uint64_t bytes, KVFormat format, OutputAdapter::Ptr adapter)
    : KVPool(make_shared<Impl>(m,precision,tokens,bytes,format),std::move(adapter)) {}

KVPool::KVPool(shared_ptr<Impl> impl, OutputAdapter::Ptr adapter)
    : impl_(std::move(impl)), adapter_(std::move(adapter)) {
    if (adapter_ && &adapter_->model()!=&impl_->model)
        throw invalid_argument("wrong adapter model instance");
}

KVPool KVPool::with_final_down(FinalDownAdapter::Ptr adapter) const {
    if (adapter && &adapter->model()!=&impl_->model)
        throw invalid_argument("wrong final FFN model instance");
    KVPool result(impl_,nullptr);
    result.down_=std::move(adapter);
    return result;
}

KVPool KVPool::with_output_adapter(OutputAdapter::Ptr adapter) const {
    return KVPool(impl_,std::move(adapter));
}

CacheStats KVPool::stats() const {
    lock_guard guard(impl_->mutex);
    return {impl_->capacity*page_tokens, impl_->resident()*page_tokens,
            impl_->index.size()*page_tokens, impl_->hits, impl_->evictions,
            impl_->rows*impl_->layout.row_bytes};
}

void KVPool::clear_prefixes() {
    lock_guard guard(impl_->mutex);
    impl_->index.clear();
}

Sequence::Sequence(const Qwen2& model, uint32_t limit, Precision precision)
    : Sequence(KVPool(model,uint64_t(model.config().context)+KVPool::page_tokens-1,precision),0,limit) {}

Sequence::Sequence(const KVPool& pool, uint64_t scope, uint32_t limit)
    : model_(pool.impl_->model), pool_(pool), scope_(scope),
      limit_(limit ? limit : model_.config().context), precision_(pool.impl_->precision) {
    if (limit_>model_.config().context) throw invalid_argument("context exceeds model limit");
}

static size_t page_count(size_t length) {
    return (length+KVPool::page_tokens-1)/KVPool::page_tokens;
}

void Sequence::truncate(uint32_t length) noexcept {
    pages_.resize(page_count(length));
    position_=length;
}

unique_ptr<Sequence> Sequence::fork() const {
    auto child=make_unique<Sequence>(pool_,scope_,limit_);
    child->pages_=pages_;
    if (position_%KVPool::page_tokens) {
        // Copy storage verbatim. Dequantizing and requantizing would change
        // the KV values. The new page retains its own pool allocation count.
        auto tail=pool_.impl_->allocate();
        const auto& source=*pages_.back();
        tail->fp=source.fp;
        tail->bf=source.bf;
        tail->quant=source.quant;
        tail->packed=source.packed;
        tail->scales=source.scales;
        child->pages_.back()=std::move(tail);
    }
    child->position_=position_;
    return child;
}

bool Sequence::rewind_for_retry(uint32_t keep,const KVPool& target) noexcept {
    if (!keep || keep>=position_ || target.impl_!=pool_.impl_ ||
        (pool_.adapter_==target.adapter_ && pool_.down_==target.down_) ||
        (!target.adapter_ && !target.down_))
        return false;
    // Only the final retained page could be written again. Never reopen
    // a sealed page pinned by the prefix index or shared with a fork.
    if (keep%KVPool::page_tokens && pages_[page_count(keep)-1].use_count()!=1)
        return false;
    truncate(keep);
    pool_.adapter_=target.adapter_;
    pool_.down_=target.down_;
    return true;
}

void Sequence::rewind_pages(uint32_t keep) {
    if (keep>position_ || keep%KVPool::page_tokens)
        throw invalid_argument("rewind requires an existing whole-page boundary");
    truncate(keep);
}

vector<float> Sequence::step(uint32_t token, bool logits) {
    const BatchItem item{*this,token,logits};
    auto result=batch(span(&item,1));
    return std::move(result[0]);
}

vector<float> Sequence::prefill(span<const uint32_t> ids, bool logits) {
    if (ids.empty()) throw invalid_argument("empty prompt");
    if (ids.size()>limit_-position_) throw length_error("prompt exceeds remaining context");
    auto start=position_;
    const auto prompt=ids;
    try {
        if (!start && scope_) {
            // Cache stores K/V only. Recompute the final page when logits are requested.
            pool_.impl_->prefix(scope_,ids.first(ids.size()-size_t(logits)),pages_,false);
            position_=static_cast<uint32_t>(pages_.size()*KVPool::page_tokens);
            ids=ids.subspan(position_);
        }
        while (!ids.empty()) {
            auto chunk=ids.first(min<size_t>(prefill_block,ids.size()));
            ids=ids.subspan(chunk.size());
            vector<BatchItem> items;
            items.reserve(chunk.size());
            for (auto id : chunk) items.push_back({*this,id,false});
            items.back().logits=ids.empty() && logits;
            auto outputs=batch(items);
            if (ids.empty()) {
                if (!start && scope_) pool_.impl_->prefix(scope_,prompt,pages_,true);
                return std::move(outputs.back());
            }
        }
    } catch (...) {
        truncate(start);
        throw;
    }
    return {};
}

vector<vector<float>> Sequence::batch(span<const BatchItem> items, vector<float>* features) {
    return batch_impl(items,features,true);
}

vector<float> output_logits(const Qwen2& model,Precision precision,span<const float> features) {
    const auto& c=model.config();
    const auto& file=model.file();
    if (features.empty() || features.size()%c.hidden || features.size()/c.hidden>64)
        throw invalid_argument("expected 1 to 64 normalized feature rows");
    vector<float> bias;
    if (ranges::any_of(file.model().tensors,[](const auto& t){return t.name=="output.bias";})) {
        bias.resize(c.vocab);
        file.decode("output.bias",0,bias);
    }
    const auto* weight=c.tied_output?"token_embd.weight":"output.weight";
    auto scores=precision==Precision::Q8 ? cpu::q8_matmul(file,weight,features,bias)
                                         : cpu::matmul(file,weight,features,bias);
    if (!ranges::all_of(scores,[](float v){ return isfinite(v); }))
        throw domain_error("non-finite output logits");
    return scores;
}

vector<float> Sequence::batch_features(span<const BatchItem> items) {
    vector<float> features;
    batch_impl(items,&features,false);
    return features;
}

vector<float> Sequence::profile_features(span<const BatchItem> items, StageTimes& times) {
    vector<float> features;
    times={};
    batch_impl(items,&features,false,{},nullptr,&times);
    return features;
}

Sequence::LayerTrace Sequence::trace_layers(span<const BatchItem> items,span<const uint32_t> depths) {
    if (depths.empty()) throw invalid_argument("missing trace depths");
    LayerTrace result;
    batch_impl(items,&result.normalized,false,depths,&result.residuals);
    return result;
}

vector<Sequence::FinalDownRow> Sequence::capture_final_down(span<const BatchItem> items) {
    vector<FinalDownRow> rows;
    batch_impl(items,nullptr,false,{},nullptr,nullptr,&rows);
    return rows;
}

vector<vector<float>> Sequence::batch_final_down(span<const BatchItem> items,const LoRA& adapter) {
    return batch_impl(items,nullptr,true,{},nullptr,nullptr,nullptr,&adapter);
}

vector<float> Sequence::trace_down_input(span<const BatchItem> items, uint32_t layer) {
    vector<float> result;
    batch_impl(items,nullptr,false,{},nullptr,nullptr,nullptr,nullptr,&result,layer);
    return result;
}

#ifdef SLIE_OFFLINE_SPARSE
vector<vector<float>> Sequence::trace_projections(span<const BatchItem> items, ProjectionSink& sink) {
    return batch_impl(items,nullptr,true,{},nullptr,nullptr,nullptr,nullptr,nullptr,0,&sink);
}
#endif

vector<vector<float>> Sequence::batch_impl(span<const BatchItem> items, vector<float>* features, bool score,
                                           span<const uint32_t> depths,vector<float>* residuals,StageTimes* times,
                                           vector<FinalDownRow>* down_rows,const LoRA* down_adapter,
                                           vector<float>* down_input,uint32_t layer
#ifdef SLIE_OFFLINE_SPARSE
                                           , ProjectionSink* sink
#endif
                                           ) {
    const auto n=items.size();
    if (!n || n>64) throw invalid_argument("batch requires 1 to 64 tokens");
    const auto& model=items.front().sequence.model_;
    const auto precision=items.front().sequence.precision_;
    const auto& c=model.config();
    const auto& file=model.file();
#ifdef SLIE_OFFLINE_SPARSE
    auto observe=[&](const string& name, cpu::Values input, span<float> out) {
        if (model.probe()) model.probe()->add(name,input,out);
        if (sink) sink->record(name,input,out);
    };
#endif
    auto mul=[&](const string& name, cpu::Values input, cpu::Values bias={}) {
        auto out=precision==Precision::Q8 ? cpu::q8_matmul(file,name,input,bias)
                                          : cpu::matmul(file,name,input,bias);
#ifdef SLIE_OFFLINE_SPARSE
        observe(name,input,out);
#endif
        return out;
    };
    if (down_input && layer>=c.layers) throw invalid_argument("invalid FFN layer");
    if ((down_rows || down_adapter) && c.family!=DenseFamily::Qwen2)
        throw invalid_argument("token-only Llama inference does not support final FFN edits");
    if (down_adapter && (down_adapter->input()!=c.intermediate ||
            down_adapter->output()!=c.hidden || down_adapter->rectified()))
        throw invalid_argument("invalid final FFN adapter");
    if (down_rows && precision!=Precision::Float)
        throw invalid_argument("final FFN training requires float activations");
    bool has_down=false;
    map<Sequence*,uint32_t> positions;
    vector<uint32_t> ids, steps;
    for (const auto& item : items) {
        auto& seq=item.sequence;
        has_down |= bool(seq.pool_.down_);
        if ((down_rows || down_adapter) && (seq.pool_.adapter_ || seq.pool_.down_))
            throw invalid_argument("final FFN capture or explicit update requires a bare model");
        if (seq.precision_!=precision) throw invalid_argument("mixed activation precision in batch");
        if (&seq.model_!=&model) throw invalid_argument("mixed model versions in batch");
        auto& pos=positions.try_emplace(&seq,seq.position_).first->second;
        if (pos>=seq.limit_) throw length_error("sequence context full");
        steps.push_back(pos++);
        ids.push_back(item.token);
    }
    const size_t h=c.hidden, kv=c.kv_width();
    if (residuals) {
        for (size_t i=0;i<depths.size();++i)
            if (depths[i]>c.layers || (i && depths[i]<=depths[i-1]))
                throw invalid_argument("trace depths must increase from 0 through layer count");
        const auto rows=size_t(count_if(items.begin(),items.end(),[](const auto& item){return item.logits;}));
        if (rows && depths.size()>(128U<<20)/sizeof(float)/h/rows)
            throw length_error("trace exceeds 128 MiB");
        residuals->reserve(rows*h*depths.size());
    }
    vector<float> x(n*h), scale(h);
    model.embed(ids,x);
    auto capture=[&](uint32_t depth) {
        if (depths.empty() || depths.front()!=depth) return;
        for (size_t t=0;t<n;++t) if (items[t].logits) {
            auto row=span(x).subspan(t*h,h);
            residuals->insert(residuals->end(),row.begin(),row.end());
        }
        depths=depths.subspan(1);
    };
    capture(0);
    auto normalize=[&](const string& name) {
        file.decode(name,0,scale);
        vector<float> out;
        out.reserve(x.size());
        for (size_t t=0; t<n; ++t) {
            auto row=cpu::rms_norm(span(x).subspan(t*h,h),scale,c.rms_epsilon);
            out.insert(out.end(),row.begin(),row.end());
        }
        return out;
    };
    auto rms_rows=[&](vector<float>& y,size_t width,const string& key) {
        vector<float> gain(width);
        file.decode(key,0,gain);
        for(size_t i=0;i<y.size();i+=width) {
            auto normalized=cpu::rms_norm(span(y).subspan(i,width),gain,c.rms_epsilon);
            copy(normalized.begin(),normalized.end(),y.data()+i);
        }
    };
    auto residual=[&](vector<float> y,const string& key) {
        if(c.sandwich()) rms_rows(y,h,key);
        for (size_t j=0; j<x.size(); ++j) x[j]+=y[j];
    };
    vector<vector<float>> result(n);
    try {
        for (auto& [seq,pos] : positions)
            while (seq->pages_.size()<page_count(pos))
                seq->pages_.push_back(seq->pool_.impl_->allocate());
        using Clock=chrono::steady_clock;
        Clock::time_point start;
        auto mark=[&](double& elapsed) {
            auto end=Clock::now();
            elapsed+=chrono::duration<double,milli>(end-start).count();
            start=end;
        };
        for (uint32_t i=0; i<c.layers; ++i) {
            if (times) start=Clock::now();
            const auto b="blk."+to_string(i)+".";
            vector<float> q,k,v;
            {
                auto norm=normalize(b+"attn_norm.weight");
                cpu::ProjectionInput input(file,norm,h,precision==Precision::Q8);
                auto project=[&](const string& name, size_t width) {
                    vector<float> bias(c.qkv_bias() ? width : 0);
                    if (c.qkv_bias()) file.decode(b+name+".bias",0,bias);
                    const auto key=b+name+".weight";
                    auto out=input.apply(key,bias);
#ifdef SLIE_OFFLINE_SPARSE
                    observe(key,norm,out);
#endif
                    return out;
                };
                q=project("attn_q",c.query_width());
                k=project("attn_k",kv);
                v=project("attn_v",kv);
            }
            const size_t qw=c.query_width();
            if(c.sandwich()) {
                rms_rows(q,c.head_width(),b+"attn_q_norm.weight");
                rms_rows(k,c.head_width(),b+"attn_k_norm.weight");
            }
            vector<float> mix(n*qw);
            // Finish this layer's writes before workers read shared pages.
            // Each query still sees exactly its own causal prefix.
            for (size_t t=0; t<n; ++t) {
                auto query=span(q).subspan(t*qw,qw);
                auto key=span(k).subspan(t*kv,kv);
                auto value=span(v).subspan(t*kv,kv);
                cpu::rope(query,c.head_width(),steps[t],c.frequency(i),c.rotary(),c.position_scale(i));
                cpu::rope(key,c.head_width(),steps[t],c.frequency(i),c.rotary(),c.position_scale(i));
                const auto& pages=items[t].sequence.pages_;
                auto& current=*pages[steps[t]/KVPool::page_tokens];
                current.write(KVPage::index(i,false,steps[t]),key);
                current.write(KVPage::index(i,true,steps[t]),value);
            }
            if (times) mark(times->qkv_ms);
            auto attention_rows=[&](size_t first,size_t last) {
                for (size_t t=first;t<last;++t) {
                    const auto& pages=items[t].sequence.pages_;
                    const size_t length=c.history(i,steps[t]+1),offset0=steps[t]+1-length;
                    auto access=[&](size_t pos, bool is_value, float* scratch, size_t offset, size_t count) {
                        pos+=offset0;
                        return pages[pos/KVPool::page_tokens]->read(KVPage::index(i,is_value,pos),scratch,offset,count);
                    };
                    auto query=span(q).subspan(t*qw,qw);
                    auto row=n==1 ? cpu::attend_one(query,length,c.head_width(),c.kv_heads,access)
                                  : cpu::attend(query,length,c.head_width(),c.kv_heads,
                                      [&](size_t pos,bool value,float* scratch) {
                                          pos+=offset0;
                                          return pages[pos/KVPool::page_tokens]->read(KVPage::index(i,value,pos),scratch);
                                      });
                    copy(row.begin(),row.end(),mix.data()+t*qw);
                }
            };
            // Choose only one level of parallelism. A single position
            // splits heads inside attend_one, never inside a worker task.
            if (n>=8 || (n>1 && *max_element(steps.begin(),steps.end())>=cpu::parallel_attention_length-1))
                cpu::parallel_rows(n,attention_rows);
            else attention_rows(0,n);
            if (times) mark(times->attention_ms);
            residual(mul(b+"attn_output.weight",mix),b+"post_attention_norm.weight");
            if (times) mark(times->projection_ms);
            vector<float> gate,up;
            {
                auto ffn=normalize(b+"ffn_norm.weight");
                cpu::ProjectionInput input(file,ffn,h,precision==Precision::Q8);
                if (times) mark(times->ffn_norm_ms);
                gate=input.apply(b+"ffn_gate.weight");
                if (times) mark(times->gate_ms);
                up=input.apply(b+"ffn_up.weight");
#ifdef SLIE_OFFLINE_SPARSE
                observe(b+"ffn_gate.weight",ffn,gate);
                observe(b+"ffn_up.weight",ffn,up);
#endif
            }
            if (times) mark(times->up_ms);
            if(c.sandwich()) {
                for(size_t j=0;j<gate.size();++j) {
                    const float z=gate[j];
                    gate[j]=0.5f*z*(1+tanhf(0.79788456f*z*(1+0.044715f*z*z)))*up[j];
                }
            } else cpu::swiglu(gate,up);
            if (down_input && i==layer) *down_input=gate;
            if (times) mark(times->activation_ms);
            residual(mul(b+"ffn_down.weight",gate),b+"post_ffw_norm.weight");
            if (i+1==c.layers && (down_rows || down_adapter || has_down)) {
                for (size_t t=0;t<n;++t) if (items[t].logits) {
                    auto z=span(gate).subspan(t*c.intermediate,c.intermediate);
                    auto y=span(x).subspan(t*h,h);
                    if (down_rows)
                        down_rows->push_back({{z.begin(),z.end()},{y.begin(),y.end()}});
                    if (down_adapter) down_adapter->add(z,y);
                    if (const auto& pinned=items[t].sequence.pool_.down_) pinned->down().add(z,y);
                }
            }
            if (times) mark(times->down_ms);
            if (residuals) capture(i+1);
        }
        if (times) times->ffn_ms=times->ffn_norm_ms+times->gate_ms+times->up_ms+
                                times->activation_ms+times->down_ms;
        vector<float> selected;
        for (size_t t=0; t<n; ++t) {
            if (!items[t].logits) continue;
            if (selected.empty()) file.decode("output_norm.weight",0,scale);
            auto row=cpu::rms_norm(span(x).subspan(t*h,h),scale,c.rms_epsilon);
            selected.insert(selected.end(),row.begin(),row.end());
        }
        if (score && !selected.empty()) {
            auto scores=output_logits(model,precision,selected);
            size_t offset=0;
            for (size_t t=0; t<n; ++t) if (items[t].logits) {
                auto row=span(scores).subspan(offset,c.vocab);
                const auto& adapter=items[t].sequence.pool_.adapter_;
                if (adapter) adapter->head().add(span(selected).subspan((offset/c.vocab)*h,h),row);
                result[t].assign(row.begin(),row.end());
                offset+=c.vocab;
            }
        }
        if (features) *features=std::move(selected);
    } catch (...) {
        for (auto& [seq,pos] : positions) seq->truncate(seq->position_);
        throw;
    }
    for (auto& [seq,pos] : positions) seq->position_=pos;
    return result;
}
}
