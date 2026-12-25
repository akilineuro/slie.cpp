#include "slie/engine.h"
#include "public_prefix.hpp"
#if defined(SLIE_CUDA) || defined(SLIE_HIP) || defined(SLIE_DISCRETE_TEST_ENGINE)
#define SLIE_DISCRETE_ENGINE
#include "slie/discrete.hpp"
#endif
#include "slie/sampling.hpp"
#include "slie/sequence.hpp"
#include "slie/tokenizer.hpp"
#ifdef SLIE_METAL
#include "slie/metal.hpp"
#include "parallel.hpp"
#endif
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <list>
#include <limits>
#include <iterator>
#include <unordered_map>
#include <map>
#include <mutex>
#include <optional>
#include <stdexcept>

using namespace slie;
namespace {
thread_local char error[512]{};
void fail(const std::exception& ex) { std::snprintf(error,sizeof(error),"%s",ex.what()); }

constexpr std::size_t batch_limit=64;
struct Version {
    std::optional<KVPool> pool;
#ifdef SLIE_METAL
    MetalAdapter::Ptr gpu;
    Version(const MetalModel& model,const FinalDownAdapter& adapter,std::span<const float> minimum,
            std::span<const float> upper)
        : gpu(std::make_shared<MetalAdapter>(model,adapter,MetalAdapter::ActivationGate{
              std::vector<float>(minimum.begin(),minimum.end()),std::vector<float>(upper.begin(),upper.end())})) {}
    template<class Adapter>
    Version(const MetalModel& model,const Adapter& adapter)
        : gpu(std::make_shared<MetalAdapter>(model,adapter)) {}
#endif
#ifdef SLIE_DISCRETE_ENGINE
    DiscreteAdapter::Ptr device_head;
    explicit Version(const OutputAdapter& adapter):device_head(std::make_shared<DiscreteAdapter>(adapter)) {}
#endif
    bool retired=false;
    size_t pins=0;
    Version(const KVPool& arena,FinalDownAdapter::Ptr adapter)
        : pool(arena.with_final_down(std::move(adapter))) {}
    Version(const KVPool& arena,OutputAdapter::Ptr adapter)
        : pool(arena.with_output_adapter(std::move(adapter))) {}
};

using Clock=std::chrono::steady_clock;
struct ScoreWatch {
    std::span<const uint32_t> ids;
    float* scores=nullptr;
    bool logprobs=false;
    float* row(int n) const { return scores+size_t(n)*ids.size(); }
    void gather(int n,const std::vector<float>& logits) const {
        if (!scores) return;
        double offset=0;
        if(logprobs) {
            const double peak=*std::max_element(logits.begin(),logits.end());
            double total=0;
            for(float x:logits) total+=std::exp(x-peak);
            offset=peak+std::log(total);
        }
        std::transform(ids.begin(),ids.end(),row(n),[&](auto id){return float(logits[id]-offset);});
    }
};

struct Request {
    uint64_t id, reservation, version;
    std::vector<uint32_t> prompt;
    uint32_t count, generated=0, next=0, bypasses=0;
    // Keep the large random generator out of the queue and greedy path.
    double temperature;
    uint64_t seed;
    std::unique_ptr<Sampler> sampler;
    Sequence sequence;
    uint32_t public_tokens;
    uint32_t short_tokens=0, retry_tokens=0;
    size_t short_index=0;
    uint64_t last_prefill=0;
    bool scheduled=false, in_active=false, retried=false;
    Clock::time_point queued, admitted;
#ifdef SLIE_METAL
    std::unique_ptr<MetalSequence> gpu;
    bool selected=false;
#endif
#ifdef SLIE_DISCRETE_ENGINE
    std::unique_ptr<DiscreteSequence> device;
#endif
#if defined(SLIE_METAL) || defined(SLIE_DISCRETE_ENGINE)
    std::vector<float> ready;
    size_t work=0;
#endif
    Request(uint64_t key, uint64_t slots, std::vector<uint32_t> ids, uint32_t limit,
            double temp, uint64_t initial_seed, const KVPool& pool, uint32_t share, uint64_t v)
        : id(key), reservation(slots), version(v), prompt(std::move(ids)), count(limit),
          temperature(temp), seed(initial_seed), sequence(pool,share ? 1 : 0), public_tokens(share) {}
};

} // namespace

namespace slie {
// Retained until the last worker closes. Only operator-supplied prefix data
// lives here. Sessions, adapters, counters and mutable workspaces stay local.
struct Backbone {
    Qwen2 model;
    Tokenizer tokenizer;
    std::vector<uint32_t> prefix;
    uint64_t slots, bytes;
    Precision precision;
    KVFormat format;
    bool use_metal, use_device;
#ifdef SLIE_METAL
    std::unique_ptr<const MetalModel> gpu;
#endif
    Backbone(const char* path,uint64_t tokens,uint64_t budget,int q8,std::string_view text,
             KVFormat storage,bool metal,bool device,bool special)
#ifdef SLIE_OFFLINE_SPARSE
        : model((std::filesystem::path(path).extension()==".sliesparse" ||
                 std::filesystem::path(path).extension()==".sliepack")
                    ? Qwen2(path,Qwen2::Access::SparseCPU) : Qwen2(path,Qwen2::TokenOnly{})),
#else
        : model(path,Qwen2::TokenOnly{}),
#endif
          tokenizer(model.file(),text,special),
          prefix(tokenizer.encode_prompt(text,special)), slots(tokens), bytes(budget),
          precision((q8==-1 ? model.config().family==DenseFamily::Qwen2 : q8!=0)
                    ? Precision::Q8 : Precision::Float), format(storage),
          use_metal(metal), use_device(device) {
        if (model.config().sandwich() && metal) throw std::invalid_argument("Gemma 3 requires CPU or CUDA");
        if (model.config().family==DenseFamily::Llama &&
            (special || device || storage!=KVFormat::FP32 || precision!=Precision::Float))
            throw std::invalid_argument("Llama serving requires plain text and FP32 CPU or Metal");
#ifdef SLIE_METAL
        if (metal) gpu=std::make_unique<MetalModel>(model);
#endif
    }
};
}

struct slie_engine {
    // Declared first so the model outlives every object borrowing it.
    std::shared_ptr<const Backbone> base;
    const Qwen2& model;
    const Tokenizer& tokenizer;
    mutable std::mutex mutex;
    uint32_t page=KVPool::page_tokens;
#ifdef SLIE_METAL
    std::unique_ptr<MetalKVPool> metal;
    struct ShortPrefix {
        std::vector<uint32_t> ids;
        std::unique_ptr<MetalSequence> history;
    };
    std::vector<ShortPrefix> examples;

    void add_example(std::vector<uint32_t> ids) {
        if (!metal || (prefix.empty() && !base->prefix.empty()) || serial || ids.empty() || ids.size()>=page ||
            prefix.size()+ids.size()>=model.config().context)
            throw std::invalid_argument("short prefixes require a fresh Metal engine and 1..63 tokens beyond any public pages");
        if (stats.capacity-stats.reserved<2*page)
            throw std::length_error("short prefix leaves no private page");
        if (stats.capacity-stats.reserved-page<last_slot_min)
            throw std::length_error("short prefix leaves insufficient capacity for last slot minimum");
        for (const auto& e:examples) if (e.ids==ids)
            throw std::invalid_argument("duplicate short prefix");
        auto history=std::make_unique<MetalSequence>(*metal,uint32_t(prefix.size()+ids.size()));
        if (!prefix.empty()) history->attach_public_prefix(false);
        const MetalPrompt row{*history,ids};
        MetalSequence::prefill_batch({&row,1},false);
        examples.push_back({std::move(ids),std::move(history)});
        stats.reserved+=page;
    }
#endif
#ifdef SLIE_DISCRETE_ENGINE
    std::unique_ptr<DiscreteKVPool> device_pool;
#endif
    KVPool pool;
    Sequence warm;
    std::vector<uint32_t> prefix;
    uint32_t concurrency, queue_limit, max_bypasses=0, prefill_budget=0, decode_prefill_budget=0;
    uint32_t metal_prefill_pages=1, prompt_lead_us=0, decode_reserve=0, mixed_target=0;
    bool metal_join_pages=false, metal_backfill=false, metal_adaptive_prefill=false, prefer_short_prompts=false;
    uint64_t serial=0, next_version=0;
    bool staging=false;
    uint32_t adapter_slots=2;
    std::map<uint64_t,std::unique_ptr<Version>> versions;
    slie_stats stats{};
    slie_cancellations cancellations{};
    std::list<Request> waiting, active;
    size_t decoders=0;
    // List order controls admission. Stable iterators allow direct removal
    // on disconnect and completion, including after round-robin splices.
    std::unordered_map<uint64_t,std::list<Request>::iterator> by_id;
    uint64_t waiting_positions=0, pending_limit=0;
    uint32_t last_slot_min=0;

    uint64_t private_positions(const Request& r) const {
        return r.prompt.size();
    }

    size_t cached_positions(const Request& r) const {
        return r.public_tokens+r.short_tokens;
    }

    size_t prompt_size(const Request& r) const {
        return r.prompt.size()+cached_positions(r);
    }

    uint64_t prompt_progress(const Request& r) const {
        size_t done=r.sequence.size();
#ifdef SLIE_METAL
        if (r.gpu) done=r.gpu->size();
#endif
#ifdef SLIE_DISCRETE_ENGINE
        if (r.device) done=r.device->size();
#endif
        // A newly admitted GPU request may still be awaiting its first page.
        return done ? done-cached_positions(r) : 0;
    }

    uint64_t pending_prefill() const {
        // The waiting list can be large. Scan only resident requests.
        uint64_t pending=waiting_positions;
        for (const auto& r:active)
            if (!r.generated) pending+=private_positions(r)-prompt_progress(r);
        return pending;
    }

    slie_engine(const char* path,uint64_t slots,uint64_t bytes,uint32_t clients,
                uint32_t queue,int q8,std::string_view text,KVFormat format,bool use_metal=false,bool use_device=false,
                bool special=false,const char* snapshot=nullptr,int* restored=nullptr,
                std::string_view device_format="fp32")
        : slie_engine(load(path,slots,bytes,clients,queue,q8,text,format,use_metal,use_device,special),
                      clients,queue,nullptr,snapshot,restored,device_format) {}

    static std::shared_ptr<const Backbone> load(const char* path,uint64_t slots,uint64_t bytes,
            uint32_t clients,uint32_t queue,int q8,std::string_view text,KVFormat format,
            bool metal,bool device,bool special) {
        if (device && clients>batch_limit)
            throw std::invalid_argument("discrete GPU concurrency exceeds 64");
        // Prompt progress reports a signed count. CPU and Metal use a
        // bounded window independent of the number of resident requests.
        if (!clients || clients>std::numeric_limits<int>::max() || queue>65536)
            throw std::invalid_argument("invalid concurrency or queue limit");
        return std::make_shared<Backbone>(path,slots,bytes,q8,text,format,metal,device,special);
    }

    slie_engine(std::shared_ptr<const Backbone> shared,uint32_t clients,uint32_t queue,
                [[maybe_unused]] const slie_engine* source,const char* snapshot=nullptr,int* restored=nullptr,
                [[maybe_unused]] std::string_view device_format="fp32")
        : base(std::move(shared)), model(base->model), tokenizer(base->tokenizer),
          pool(model,base->slots,base->precision,base->bytes,base->format), warm(pool,1),
          prefix(base->prefix), concurrency(clients), queue_limit(queue) {
#ifdef SLIE_OFFLINE_SPARSE
        if (model.probe() && (snapshot || base->use_metal || base->use_device))
            throw std::invalid_argument("sparse diagnostics require CPU without snapshots");
#endif
        if (base->use_device) {
#ifdef SLIE_DISCRETE_ENGINE
            page=DiscreteKVPool::page_tokens;
            prefix.resize(prefix.size()/page*page);
            if (source) device_pool=std::make_unique<DiscreteKVPool>(source->device_pool->replica());
            else device_pool=std::make_unique<DiscreteKVPool>(model,base->slots,base->bytes,prefix,
                                                             discrete_kv_format(device_format));
            const auto info=device_pool->stats();
            stats.capacity=info.capacity;
            stats.bytes_per_token=info.bytes_per_token;
            stats.reserved=prefix.size();
            return;
#else
            throw std::invalid_argument("discrete GPU backend not built");
#endif
        }
        if (base->use_metal) {
#ifdef SLIE_METAL
            page=MetalKVPool::page_tokens;
            prefix.resize(prefix.size()/page*page);
            const auto slots=base->slots, bytes=base->bytes;
            const auto format=base->format;
            if (source) metal=std::make_unique<MetalKVPool>(source->metal->replica());
            else if (snapshot) {
                bool loaded=false;
                metal=std::make_unique<MetalKVPool>(*base->gpu,slots,bytes,prefix,format,snapshot,loaded);
                *restored=loaded;
            } else metal=std::make_unique<MetalKVPool>(*base->gpu,slots,bytes,prefix,format);
            auto info=metal->stats();
            stats.capacity=info.capacity_tokens;
            stats.bytes_per_token=info.bytes_per_token;
            stats.reserved=prefix.size();
            return;
#else
            (void)snapshot;
            (void)restored;
            throw std::invalid_argument("Metal backend not built");
#endif
        }
        stats.capacity=pool.stats().capacity_tokens;
        stats.bytes_per_token=pool.stats().bytes_per_token;
        // Pin only whole operator-supplied public pages, never a client's private prefill.
        prefix.resize(prefix.size()/page*page);
        if (prefix.size()+page>stats.capacity || prefix.size()>=model.config().context)
            throw std::invalid_argument("public prefix leaves no request capacity");
        if (snapshot) *restored=PublicPrefix::snapshot(warm,prefix,snapshot);
        else if (!prefix.empty()) {
            if (source) PublicPrefix::replicate(warm,prefix,source->warm);
            else warm.prefill(prefix,false);
        }
        stats.reserved=prefix.size();
    }

    uint64_t stage(const char* path,std::string_view expected,std::string_view parent,bool final_down=false,
                   std::span<const float> minimum={},std::span<const float> upper={}) {
#ifdef SLIE_OFFLINE_SPARSE
        if (model.probe()) throw std::invalid_argument("sparse checkpoints do not support adapter staging");
#endif
        if (model.config().family==DenseFamily::Llama)
            throw std::invalid_argument("Llama serving is frozen, adapters are unsupported");
        if (!upper.empty() && upper.size()!=minimum.size())
            throw std::invalid_argument("mismatched activation gate bounds");
#ifdef SLIE_METAL
        if (!minimum.empty() && (!final_down || !metal))
#else
        if (!minimum.empty())
#endif
            throw std::invalid_argument("activation gates require Metal final-down staging");
        {
            std::lock_guard guard(mutex);
            if (staging || versions.size()>=adapter_slots) throw std::length_error("no free version slot");
            staging=true;
        }
        try {
            auto validate=[&](const auto& adapter) {
                if (hex_digest(adapter->id())!=expected || hex_digest(adapter->parent())!=parent)
                    throw std::invalid_argument("adapter identity or parent mismatch");
            };
            std::unique_ptr<Version> ready;
            if (final_down) {
#ifdef SLIE_DISCRETE_ENGINE
                if (device_pool) throw std::invalid_argument("final FFN requires CPU");
#endif
                auto adapter=FinalDownAdapter::load(model,path);
                validate(adapter);
#ifdef SLIE_METAL
                if (!minimum.empty()) ready=std::make_unique<Version>(*base->gpu,*adapter,minimum,upper);
                else if (metal) ready=std::make_unique<Version>(*base->gpu,*adapter);
                else
#endif
                ready=std::make_unique<Version>(pool,std::move(adapter));
            } else {
                auto adapter=OutputAdapter::load(model,path);
                validate(adapter);
#ifdef SLIE_METAL
                if (metal) ready=std::make_unique<Version>(*base->gpu,*adapter);
                else
#endif
#ifdef SLIE_DISCRETE_ENGINE
                if (device_pool) ready=std::make_unique<Version>(*adapter);
                else
#endif
                ready=std::make_unique<Version>(pool,std::move(adapter));
            }
            std::lock_guard guard(mutex);
            versions.emplace(++next_version,std::move(ready));
            staging=false;
            return next_version;
        } catch (...) {
            std::lock_guard guard(mutex);
            staging=false;
            throw;
        }
    }

    void collect(uint64_t version) {
        if (!version) return;
        auto& v=*versions.at(version);
        if (v.retired && !v.pins) {
            versions.erase(version);
        }
    }

    uint64_t submit(std::string_view text,uint32_t count,double temp,uint64_t seed,bool special,
                    uint64_t version) {
        if (version && (!versions.contains(version) || versions.at(version)->retired))
            throw std::invalid_argument("inactive model version");
        const auto outstanding=waiting.size()+active.size();
        const auto capacity=uint64_t(concurrency)+queue_limit;
        if (outstanding>=capacity)
            throw std::length_error("request queue full");
        Sampler::validate_temperature(temp);
        if (special && model.config().family==DenseFamily::Llama)
            throw std::invalid_argument("Llama serving supports plain completions only");
        auto [shared,ids]=tokenizer.encode_prompt_split(text,special);
        const size_t total=shared.size()+ids.size();
        const auto context=model.config().context;
        if (!total || !count || total>context || count>context-total)
            throw std::invalid_argument("expected nonempty prompt and generation within context");
        // Shared IDs come from the same immutable tokenizer as the KV prefix.
        // BPE boundaries and page boundaries may differ in either direction.
        const size_t common=std::min(shared.size(),prefix.size());
        const bool reuse=!prefix.empty() && total>prefix.size() &&
            std::equal(prefix.begin()+std::ptrdiff_t(common),prefix.end(),ids.begin());
        size_t cached=reuse ? prefix.size() : 0;
#ifdef SLIE_METAL
        // A request may branch before the end of the operator prefix. Leave
        // one prompt token for the output head, even on an exact match.
        if (metal && !reuse && prefix.size()>page && total>page) {
            const auto bound=std::min(prefix.size(),total-1);
            size_t matched=std::min(common,bound);
            while (matched<bound && prefix[matched]==ids[matched-shared.size()]) ++matched;
            cached=matched/page*page;
        }
#endif
        if (shared.size()>cached) ids.insert(ids.begin(),shared.begin()+std::ptrdiff_t(cached),shared.end());
        if (shared.size()<cached)
            ids=std::vector<uint32_t>(ids.begin()+std::ptrdiff_t(cached-shared.size()),ids.end());
        uint64_t slots=(ids.size()+count-1+page-1)/page*page;
        uint64_t pinned=prefix.size();
#ifdef SLIE_METAL
        // A copied prefix saves computation, but still occupies private space.
        uint32_t copied=0;
        size_t index=0;
        // Continuations are valid only at the same positions following the shared pages.
        for (size_t i=0;(prefix.empty() || reuse) && i<examples.size();++i) {
            const auto& key=examples[i].ids;
            if (key.size()>copied && ids.size()>key.size() && std::equal(key.begin(),key.end(),ids.begin())) {
                copied=uint32_t(key.size());
                index=i;
            }
        }
        if (copied) ids.erase(ids.begin(),ids.begin()+copied);
        pinned+=examples.size()*page;
#endif
        if (slots>stats.capacity-pinned) throw std::length_error("request exceeds KV budget");
        if (pending_limit) {
            const uint64_t incoming=ids.size();
            if (incoming>pending_limit)
                throw std::invalid_argument("prompt exceeds pending token limit");
            // Refuse transient overload before assigning an ID or pinning a version.
            if (pending_prefill()>pending_limit-incoming)
                throw std::length_error("pending token budget full");
        }
        // Only the final waiting slot is restricted. Prefix hits do not
        // count toward eligibility. Never bypass KV or pending limits.
        if (last_slot_min && outstanding+1==capacity && ids.size()<last_slot_min)
            throw std::length_error("request queue full");
        const auto& owner=version && versions.at(version)->pool ? *versions.at(version)->pool : pool;
        waiting.emplace_back(++serial,slots,std::move(ids),count,temp,seed,owner,uint32_t(cached),version);
#ifdef SLIE_METAL
        waiting.back().short_tokens=copied;
        waiting.back().short_index=index;
#endif
        try {
            by_id.emplace(serial,std::prev(waiting.end()));
        } catch (...) {
            waiting.pop_back();
            throw;
        }
        waiting_positions+=private_positions(waiting.back());
        waiting.back().queued=Clock::now();
        if (version) ++versions.at(version)->pins;
        return serial;
    }

    enum class Removal { finished, cancelled };
    bool remove_request(uint64_t key,Removal reason) {
        auto found=by_id.find(key);
        if (found==by_id.end()) return false;
        auto it=found->second;
        by_id.erase(found);
        const auto version=it->version;
        if (!it->in_active) {
            waiting_positions-=private_positions(*it);
            if (reason==Removal::cancelled) ++cancellations.cancelled_queued;
            waiting.erase(it);
        } else {
            if (reason==Removal::cancelled) {
                if (it->generated) {
                    ++cancellations.cancelled_decode;
                    cancellations.cancelled_prompt_tokens+=private_positions(*it);
                    cancellations.cancelled_generated_tokens+=it->generated;
                } else {
                    ++cancellations.cancelled_prefill;
                    cancellations.cancelled_prompt_tokens+=prompt_progress(*it);
                }
            }
            if (it->generated) --decoders;
            stats.reserved-=it->reservation;
            active.erase(it);
        }
        if (version) --versions.at(version)->pins;
        collect(version);
        return true;
    }

    void emit(Request& r,const std::vector<float>& logits,slie_event* events,
              uint32_t* cached,slie_timing* timing,int& n,ScoreWatch watch) {
        watch.gather(n,logits);
        r.next=r.sampler ? r.sampler->sample(logits) : Sampler::argmax(logits);
        emit_selected(r,events,cached,timing,n);
    }

    void emit_selected(Request& r,slie_event* events,uint32_t* cached,slie_timing* timing,int& n) {
        if (!r.generated) ++decoders;
        ++r.generated;
        bool stop=tokenizer.stop(r.next);
        auto piece=stop ? std::string_view{} : tokenizer.piece(r.next);
        if (timing) {
            auto ns=[](Clock::duration d) {
                return uint64_t(std::chrono::duration_cast<std::chrono::nanoseconds>(d).count());
            };
            timing[n]={ns(r.admitted-r.queued),ns(Clock::now()-r.admitted)};
        }
        if (cached) cached[n]=uint32_t(cached_positions(r))+r.retry_tokens;
        events[n++]={r.id,piece.data(),piece.size(),r.next,uint32_t(prompt_size(r)),
                     r.generated,stop ? 1U : (r.generated==r.count ? 2U : 0U)};
    }

    uint32_t prompt_budget() const {
        uint32_t budget=prefill_budget;
        if (!decoders) return budget;
        if (decode_prefill_budget && (!budget || decode_prefill_budget<budget))
            budget=decode_prefill_budget;
        if (mixed_target && active.size()>decoders) {
            // Charge one position per decoder. Never stop a stream just to
            // hit the target, and leave at least one prompt position.
            const uint32_t room=decoders<mixed_target ? mixed_target-uint32_t(decoders) : 1;
            if (!budget || room<budget) budget=room;
        }
        return budget;
    }

    // Only specialize prompt-only ticks where every active request gets a
    // turn. One private position per request guarantees progress. Use spare
    // positions to finish short prompts, then return their logits promptly.
    using Order=std::array<Request*,batch_limit>;
    size_t short_prompt_count(Order& order, size_t width) const {
        const size_t count=active.size();
        if (!prefer_short_prompts || decoders || count<2 || count>width) return 0;
        const auto end=order.begin()+count;
        if (std::none_of(order.begin(),end,[&](const auto* r){return private_positions(*r)>width;}))
            return 0;
        auto remaining=[&](const auto* r) {
            return private_positions(*r)<=width ? private_positions(*r)-prompt_progress(*r)
                                                : uint64_t(width+1);
        };
        // Avoid reordering the ordinary round-robin path when nothing fits.
        size_t spare=width-count;
        if (std::none_of(order.begin(),end,[&](const auto* r){return remaining(r)<=spare+1;}))
            return 0;
        std::sort(order.begin(),end,[&](const auto* a,const auto* b){
            auto x=remaining(a),y=remaining(b);
            return x==y ? a->id<b->id : x<y;
        });
        size_t finish=0;
        while (finish<count && remaining(order[finish])<=spare+1) {
            spare-=remaining(order[finish])-1;
            ++finish;
        }
        return finish;
    }

    // Keep the original event order for workers that fit one dispatch.
    auto prefill_order(uint32_t budget) {
        std::array<Request*,batch_limit> order{};
        size_t count=0;
        if (active.size()>batch_limit) {
            // CPU only. Visit each original entry at most once. Move only
            // selected rows behind their peers, leaving capped prompts at
            // the front for the next tick. New admissions join at the tail.
            size_t left=budget ? budget : batch_limit;
            // Protect existing streams while returning unused decode rows
            // to prompts. With the policy enabled a decoder-only prefix
            // of the list must still leave one row for a waiting prompt.
            const size_t protected_rows=std::min<size_t>(decode_reserve,decoders);
            left=std::min(left,batch_limit-protected_rows);
            bool need_prompt=(decode_reserve || mixed_target) && active.size()>decoders;
            size_t decoding=decoders;
            auto it=active.begin();
            for (size_t remaining=active.size();remaining && count<batch_limit;--remaining) {
                if (!left && !decoding) break;
                auto row=it++;
                if (row->generated) {
                    --decoding;
                    if (need_prompt && count==batch_limit-1) continue;
                } else {
                    if (!left) continue;
                    need_prompt=false;
                    --left;
                }
                order[count++]=&*row;
                active.splice(active.end(),active,row);
            }
            return order;
        }
        for (auto& r:active) order[count++]=&r;
        if (budget) {
            std::sort(order.begin(),order.begin()+count,[](const Request* a,const Request* b) {
                if (bool(a->generated)!=bool(b->generated)) return bool(a->generated);
                if (a->last_prefill!=b->last_prefill) return a->last_prefill<b->last_prefill;
                return a->id<b->id;
            });
        }
        return order;
    }

#ifdef SLIE_METAL
    int tick_metal(slie_event* events,uint32_t* cached,slie_timing* timing,uint32_t budget,ScoreWatch watch) {
        // During decode start with one page across all prompts. Allow a
        // second chunk only for a long prompt that would otherwise wait.
        // Explicit limits remain hard ceilings, including half pages.
        const bool adaptive=metal_adaptive_prefill && decoders && (!budget || budget>page);
        if (adaptive) budget=budget ? std::min<uint32_t>(budget,2*page) : 2*page;
        // Only the decode-time policy can request half pages. Keep every
        // chunk inside its physical KV page, even if decoding stops mid-page.
        auto chunk_size=[&](size_t offset,size_t remaining) {
            size_t room=page-offset%page;
            if (budget && budget<page) room=std::min<size_t>(room,budget);
            return std::min(room,remaining);
        };
        // The active set is sized by KV admission, not by event-buffer
        // capacity. Keep completed work from a failed dispatch in this tick's
        // window, and rotate only after successful output collection.
        const bool wide=active.size()>batch_limit;
        Order window{};
        size_t width=0;
        auto select=[&](Request& r) {
            if (width>=window.size()) throw std::logic_error("Metal dispatch overflow");
            window[width++]=&r;
        };
        if (budget || wide) {
            size_t left=budget;
            bool prompts_open=true;
            for (auto& r:active) {
                r.scheduled=r.work || (!wide && r.generated);
                if (r.work && !r.generated) left-=std::min<size_t>(left,r.work);
                if (wide && r.work) select(r);
            }
            auto consider=[&](Request& r) {
                if (r.scheduled) return;
                if (r.generated || !budget) r.scheduled=true;
                else if (prompts_open && left) {
                    const size_t offset=prompt_progress(r);
                    const auto length=chunk_size(offset+r.short_tokens,r.prompt.size()-offset);
                    if (adaptive && length<=left && budget-left<=page && budget-left+length>page &&
                        private_positions(r)>=4*page) {
                        r.scheduled=true;
                        prompts_open=false;
                    } else if (length>left || (adaptive && budget-left+length>page)) {
                        // A skipped prompt stays ahead of rows selected this tick.
                        prompts_open=metal_backfill;
                    } else {
                        r.scheduled=true;
                        left-=length;
                    }
                }
                if (wide && r.scheduled) select(r);
            };
            if (wide) {
                for (auto& r:active) {
                    if (width==batch_limit) break;
                    consider(r);
                }
            } else {
                for (auto* r:prefill_order(budget)) {
                    if (!r || !prompts_open || !left) break;
                    consider(*r);
                }
            }
        }
        if (!wide) for (auto& r:active) if (!budget || r.scheduled) select(r);
        const auto chosen=std::span(window).first(width);
        std::array<Request*,batch_limit> requests{};
        size_t size=0;
        // With both policies enabled, fill a dispatch from complete, aligned
        // greedy prompts. Never expand a budgeted tick or delay a live decoder.
        const bool pack=metal_join_pages && metal_prefill_pages>1 && !budget && !decoders && !wide &&
                        std::ranges::none_of(chosen,[](const Request* r){return bool(r->sampler);});
        // Keep the standalone projection kernels for each prompt length class.
        // Keep intermediate pages separate so they skip the output head.
        struct Group {
            std::vector<MetalPrompt> rows;
            std::vector<Request*> owners;
            std::vector<size_t> lengths;
            size_t positions=0;
        };
        std::array<Group,3> groups;
        Group intermediate_pages;
        auto flush=[&](Group& g,bool need_logits,Group* pages=nullptr) {
            if (g.rows.empty()) return;
            const bool greedy=need_logits && std::ranges::all_of(g.owners,
                    [](const Request* r){return !r->sampler;});
            // Tiled final prompts and whole pages share one transformer pass.
            // Keep finished rows first so only those rows use the output head.
            const bool join=greedy && pages && !pages->rows.empty() &&
                            std::ranges::all_of(pages->lengths,[&](size_t n){return n==page;}) &&
                            g.positions+pages->positions<=MetalSequence::prompt_positions;
            if (!pack && !join && g.rows.size()==1 && g.positions<=page) requests[size++]=g.owners.front();
            else if (greedy) {
                if (join) for (const auto& row:pages->rows) g.rows.push_back(row);
                // Reserve before dispatch so a failed allocation cannot advance KV.
                std::vector<float> selected_scores(watch.ids.size()*g.owners.size());
                if (watch.scores) for (auto* owner:g.owners) owner->ready.resize(watch.ids.size());
                auto tokens=MetalSequence::greedy_batch(g.rows,g.owners.size(),watch.ids,selected_scores);
                if (join) {
                    for (size_t i=0;i<pages->owners.size();++i)
                        pages->owners[i]->work=pages->lengths[i];
                    *pages=Group{};
                }
                for (size_t i=0;i<g.owners.size();++i) {
                    auto& r=*g.owners[i];
                    if (watch.scores)
                        std::copy_n(selected_scores.data()+i*watch.ids.size(),watch.ids.size(),r.ready.data());
                    r.next=tokens[i];
                    r.selected=true;
                    r.work=g.lengths[i];
                }
            } else {
                auto logits=MetalSequence::prefill_batch(g.rows,need_logits);
                for (size_t i=0;i<g.owners.size();++i) {
                    g.owners[i]->ready=std::move(logits[i]);
                    g.owners[i]->work=g.lengths[i];
                }
            }
            g=Group{};
        };
#ifdef SLIE_METAL_BATCH_PREFIX
        if (!examples.empty()) {
            std::array<MetalPrefixCopy,batch_limit> copies;
            size_t count=0;
            for (auto* owner:chosen) {
                auto& r=*owner;
                if (r.short_tokens && !r.work && !r.gpu->size())
                    copies[count++]={r.gpu.get(),examples[r.short_index].history.get()};
            }
            if (count) MetalSequence::copy_short_prefixes({copies.data(),count});
        }
#endif
        for (auto* owner:chosen) {
            auto& r=*owner;
            if (r.work) continue;
            if (!r.gpu->size()) {
                if (r.short_tokens) r.gpu->copy_short_prefix(*examples[r.short_index].history);
                else if (r.public_tokens) r.gpu->attach_public_prefix(true,r.public_tokens);
            }
            const size_t offset=prompt_progress(r);
            auto ids=r.generated ? std::span<const uint32_t>(&r.next,1)
                                 : std::span<const uint32_t>(r.prompt).subspan(offset);
            size_t length=chunk_size(offset+r.short_tokens,ids.size());
            if (pack && !r.sampler && !r.generated && (offset+r.short_tokens)%page==0 &&
                ids.size()%page==0 && ids.size()<=metal_prefill_pages*page &&
                ids.size()<=MetalSequence::prompt_positions) {
                length=ids.size();
            } else if (metal_prefill_pages>1 && active.size()==1 && !r.generated && (offset+r.short_tokens)%page==0) {
                size_t pages=std::min<size_t>(metal_prefill_pages,(ids.size()-1)/page);
                if (budget) pages=std::min<size_t>(pages,budget/page);
                if (pages>1) length=pages*page;
            }
            bool intermediate=length<ids.size();
            // An initial page fragment can require a different projection
            // kernel from a complete intermediate page.
            if (intermediate && r.short_tokens && length<page) {
                requests[size++]=&r;
                continue;
            }
            auto& g=intermediate ? intermediate_pages : groups[MetalPrompt::group(length)];
            const auto limit=intermediate && active.size()==1 ?
                MetalSequence::lone_prompt_positions : MetalSequence::prompt_positions;
            if (g.positions+length>limit) flush(g,!intermediate);
            g.rows.push_back({*r.gpu,ids.first(length)});
            g.owners.push_back(&r);
            g.lengths.push_back(length);
            g.positions+=length;
        }
        // Short prompts can share a command with active decode rows while
        // preserving their original packed and unpacked projection kernels.
        auto& small=groups[0];
        auto& short_prompts=groups[1];
#ifdef SLIE_METAL_MIXED_FINAL
        // Keep the leading one-token projections separate, but share the
        // command buffer, attention dispatch and final vocabulary projection.
        auto& tiled=groups[2];
        if (small.positions>=4 && tiled.positions && !short_prompts.positions &&
            !intermediate_pages.positions && small.positions+tiled.positions<=MetalSequence::prompt_positions &&
            std::ranges::all_of(small.owners,[](const auto* r){return r->generated && !r->sampler;}) &&
            std::ranges::all_of(tiled.owners,[](const auto* r){return !r->sampler;})) {
            for (const auto& row:tiled.rows) small.rows.push_back(row);
            small.owners.insert(small.owners.end(),tiled.owners.begin(),tiled.owners.end());
            small.lengths.insert(small.lengths.end(),tiled.lengths.begin(),tiled.lengths.end());
            small.positions+=tiled.positions;
            tiled=Group{};
        }
#endif
        if (small.positions>=4 && short_prompts.positions &&
            small.positions+short_prompts.positions<=MetalSequence::prompt_positions) {
            for (const auto& row:short_prompts.rows) small.rows.push_back(row);
            small.owners.insert(small.owners.end(),short_prompts.owners.begin(),short_prompts.owners.end());
            small.lengths.insert(small.lengths.end(),short_prompts.lengths.begin(),short_prompts.lengths.end());
            small.positions+=short_prompts.positions;
            short_prompts=Group{};
        }
#ifdef SLIE_METAL_DECODE_PAGE
        // One intermediate page can share a command with a small greedy decode
        // batch. Keep prompt tails and larger shapes on their existing paths.
        const bool pair_page=intermediate_pages.rows.size()==1 && small.positions<=3 &&
                short_prompts.rows.empty() && groups[2].rows.empty() &&
                std::ranges::all_of(small.owners,[](const auto* r){return r->generated!=0;});
        flush(small,true,pair_page ? &intermediate_pages : nullptr);
#else
        flush(groups[0],true);
#endif
        flush(groups[1],true);
        flush(groups[2],true,metal_join_pages ? &intermediate_pages : nullptr);
        flush(intermediate_pages,false);
        // Prompt chunks use a bounded CPU worker pool. Keep successful
        // results until every dispatch succeeds so retry cannot double-append.
        if (size) cpu::parallel_rows(size,[&](size_t first,size_t end){
            for (size_t i=first;i<end;++i) {
                auto& r=*requests[i];
                if (r.work) continue;
                if (r.generated) {
                    r.ready=r.gpu->step(r.next);
                    r.work=1;
                } else {
                    size_t offset=prompt_progress(r);
                    auto remaining=std::span(r.prompt).subspan(offset);
                    auto chunk=remaining.first(chunk_size(offset+r.short_tokens,remaining.size()));
                    r.ready=r.gpu->prefill(chunk,chunk.size()==remaining.size());
                    r.work=chunk.size();
                }
            }
        });
        int n=0;
        uint64_t positions=0;
        for (auto* owner:chosen) {
            auto& r=*owner;
            if (!r.work) continue;
            if (!r.generated) r.last_prefill=stats.batches+1;
            positions+=r.work;
            r.work=0;
            if (r.selected) {
                if (watch.scores) std::copy(r.ready.begin(),r.ready.end(),watch.row(n));
                emit_selected(r,events,cached,timing,n);
                r.selected=false;
            } else if (r.gpu->size()>=prompt_size(r)) emit(r,r.ready,events,cached,timing,n,watch);
            r.ready.clear();
        }
        // List splicing keeps by_id iterators valid, also for cancellation.
        if (wide) for (auto* owner:chosen)
            active.splice(active.end(),active,by_id.at(owner->id));
        ++stats.batches;
        stats.processed+=positions;
        stats.peak_batch=std::max(stats.peak_batch,positions);
        for (int i=0;i<n;++i) if (events[i].finish) remove_request(events[i].id,Removal::finished);
        return n;
    }
#endif

#ifdef SLIE_DISCRETE_ENGINE
    int tick_device(slie_event* events,uint32_t* cached,slie_timing* timing,uint32_t budget,ScoreWatch watch) {
        std::vector<DiscretePrompt> batch;
        std::array<Request*,batch_limit> requests{};
        // Packed CUDA can fit multiple prompt slices next to ongoing streams.
        // Limit work between admissions to one token tile. Respect smaller
        // operator budgets and rotate scarce positions by last_prefill.
        const size_t width=device_pool->prefill_width();
        const bool pack=width>batch_limit;
        size_t prompts=active.size()-decoders;
        if (pack && prompts) {
            const auto room=uint32_t(width-decoders);
            budget=budget ? std::min(budget,room) : room;
        }
        size_t left=budget;
        uint64_t positions=0;
        for (auto* r:prefill_order(budget)) {
            if (!r) break;
            if (r->generated) {
                requests[batch.size()]=r;
                batch.push_back({*r->device,{&r->next,1}});
                ++positions;
                continue;
            }
            if (budget && !left) continue;
            if (r->public_tokens && !r->device->size()) r->device->attach_public_prefix();
            const size_t offset=prompt_progress(*r);
            auto remaining=std::span(r->prompt).subspan(offset);
            // Redistribute unused positions from short prompts to later peers.
            const size_t slice=pack ? (left+prompts-1)/prompts : width-offset%width;
            --prompts;
            size_t n=std::min(slice,remaining.size());
            if (budget) n=std::min(n,left);
            requests[batch.size()]=r;
            batch.push_back({*r->device,remaining.first(n),n==remaining.size()});
            positions+=n;
            if (budget) left-=n;
        }
        auto results=DiscreteSequence::prefill_batch(batch);
        for (size_t i=0;i<batch.size();++i) {
            auto& r=*requests[i];
            if (!r.generated) r.last_prefill=stats.batches+1;
            r.ready=std::move(results[i]);
        }
        int n=0;
        for (auto& r:active) if (!r.ready.empty()) {
            emit(r,r.ready,events,cached,timing,n,watch);
            r.ready.clear();
        }
        ++stats.batches;
        stats.processed+=positions;
        stats.peak_batch=std::max(stats.peak_batch,positions);
        for (int i=0;i<n;++i) if (events[i].finish) remove_request(events[i].id,Removal::finished);
        return n;
    }
#endif

    auto admission(uint64_t free_slots) {
        // Estimate the extra time to first output from uncached pages. Only
        // apply the lead when some jobs must wait for an active slot.
        const bool prioritize=prompt_lead_us && waiting.size()>concurrency-active.size();
        auto selected=waiting.end();
        int64_t best=0;
        size_t scanned=0;
        for (auto it=waiting.begin();it!=waiting.end();++it) {
            if (it->reservation<=free_slots) {
                if (!prioritize) return it;
                const auto arrival=std::chrono::duration_cast<std::chrono::microseconds>(
                    it->queued-waiting.front().queued).count();
                const auto extra=int64_t((private_positions(*it)-1)/page);
                const auto due=arrival-extra*prompt_lead_us;
                if (selected==waiting.end() || due<best) {
                    selected=it;
                    best=due;
                }
            }
            // Never pass a barrier, even when its KV reservation cannot fit.
            // Keep the legacy KV-only scan bounded by the worker width.
            if (it->bypasses>=max_bypasses || ++scanned>=(prioritize ? batch_limit : concurrency)) break;
        }
        return selected;
    }

    size_t event_capacity() const { return std::min<size_t>(batch_limit,concurrency); }

    int tick(slie_event* events,uint32_t* cached,slie_timing* timing,ScoreWatch watch={}) {
        while (!waiting.empty() && active.size()<concurrency) {
            const auto free_slots=stats.capacity-stats.reserved;
            auto selected=admission(free_slots);
            if (selected==waiting.end()) break;
            auto& r=*selected;
            if (r.temperature>0) r.sampler=std::make_unique<Sampler>(r.temperature,r.seed);
            r.admitted=Clock::now();
#ifdef SLIE_METAL
            if (metal) {
                auto head=r.version ? versions.at(r.version)->gpu : nullptr;
                r.gpu=std::make_unique<MetalSequence>(*metal,uint32_t(prompt_size(r)+r.count),head);
            } else
#endif
#ifdef SLIE_DISCRETE_ENGINE
            if (device_pool) {
                auto head=r.version ? versions.at(r.version)->device_head : nullptr;
                r.device=std::make_unique<DiscreteSequence>(*device_pool,uint32_t(prompt_size(r)+r.count),head);
            } else
#endif
            if (r.public_tokens) r.sequence.prefill(prefix,false);
            r.last_prefill=stats.batches;
            stats.reserved+=r.reservation;
            waiting_positions-=private_positions(r);
            for (auto it=waiting.begin();it!=selected;++it) ++it->bypasses;
            r.in_active=true;
            active.splice(active.end(),waiting,selected);
        }
        if (active.empty()) return 0;
        stats.peak_active=std::max<uint64_t>(stats.peak_active,active.size());
        const auto budget=prompt_budget();
#ifdef SLIE_METAL
        if (metal) return tick_metal(events,cached,timing,budget,watch);
#endif
#ifdef SLIE_DISCRETE_ENGINE
        if (device_pool) return tick_device(events,cached,timing,budget,watch);
#endif
        // One position per sequence per pass. Decoding takes just one pass.
        std::vector<BatchItem> items;
        items.reserve(batch_limit);
        std::array<Request*,batch_limit> outputs{};
        auto order=prefill_order(budget);
        size_t left=budget ? budget : batch_limit;
        const size_t finish=short_prompt_count(order,left);
        for (size_t offset=0; items.size()<batch_limit; ++offset) {
            const auto before=items.size();
            const auto pass=std::span(order).first(offset && finish ? finish : order.size());
            for (auto* request:pass) {
                if (!request) break;
                auto& r=*request;
                if (!r.generated && !left) break;
                const auto pos=prompt_progress(r)+offset;
                if (r.generated ? offset>0 : pos>=r.prompt.size()) continue;
                if (!r.generated) {
                    --left;
                    r.last_prefill=stats.batches+1;
                }
                const bool logits=r.generated || pos+1==r.prompt.size();
                if (logits) outputs[items.size()]=&r;
                items.push_back({r.sequence,r.generated ? r.next : r.prompt[pos],logits});
                if (items.size()==batch_limit) break;
            }
            if (items.size()==before) break;
        }
        auto scores=Sequence::batch(items);
        ++stats.batches;
        stats.processed+=items.size();
        stats.peak_batch=std::max<uint64_t>(stats.peak_batch,items.size());
        int n=0;
        for (size_t i=0; i<items.size(); ++i) {
            if (!outputs[i]) continue;
            auto& r=*outputs[i];
            emit(r,scores[i],events,cached,timing,n,watch);
        }
        for (int i=0;i<n;++i) if (events[i].finish) remove_request(events[i].id,Removal::finished);
        return n;
    }
};

extern "C" {
const char* slie_error() { return error; }
slie_engine* slie_open(const char* path,uint64_t slots,uint64_t bytes,uint32_t clients,
                       uint32_t queue,int q8,const char* prefix,size_t length) {
    return slie_open_kv(path,slots,bytes,clients,queue,q8,prefix,length,"fp32");
}
slie_engine* slie_open_kv(const char* path,uint64_t slots,uint64_t bytes,uint32_t clients,
                          uint32_t queue,int q8,const char* prefix,size_t length,const char* format) try {
    if (!format) throw std::invalid_argument("missing KV format");
    if (!path || (!prefix && length)) throw std::invalid_argument("missing model or prefix");
    return new slie_engine(path,slots,bytes,clients,queue,q8,{prefix ? prefix : "",length},kv_format(format));
} catch (const std::exception& ex) { fail(ex); return nullptr; }
slie_engine* slie_open_metal(const char* path,uint64_t slots,uint64_t bytes,uint32_t clients,
                             uint32_t queue,const char* prefix,size_t length) {
    return slie_open_metal_kv(path,slots,bytes,clients,queue,prefix,length,"fp32");
}
slie_engine* slie_open_metal_kv(const char* path,uint64_t slots,uint64_t bytes,uint32_t clients,
                                uint32_t queue,const char* prefix,size_t length,const char* format) try {
    if (!path || (!prefix && length) || !format) throw std::invalid_argument("missing model, prefix or format");
    auto storage=kv_format(format);
    return new slie_engine(path,slots,bytes,clients,queue,false,{prefix ? prefix : "",length},storage,true);
} catch (const std::exception& ex) { fail(ex); return nullptr; }
slie_engine* slie_open_discrete(const char* path,uint64_t slots,uint64_t bytes,uint32_t clients,
                                uint32_t queue,const char* prefix,size_t length,const char* backend) {
    return slie_open_discrete_kv(path,slots,bytes,clients,queue,prefix,length,backend,"fp32");
}
slie_engine* slie_open_discrete_kv(const char* path,uint64_t slots,uint64_t bytes,uint32_t clients,
                                   uint32_t queue,const char* prefix,size_t length,const char* backend,
                                   const char* format) try {
    if (!format) throw std::invalid_argument("missing KV format");
    if (!path || (!prefix && length) || !backend) throw std::invalid_argument("missing model, prefix or backend");
#ifdef SLIE_DISCRETE_ENGINE
    if (std::string_view(backend)==DiscreteSequence::backend())
        return new slie_engine(path,slots,bytes,clients,queue,false,{prefix ? prefix : "",length},
                               KVFormat::FP32,false,true,false,nullptr,nullptr,format);
#else
    (void)slots; (void)bytes; (void)clients; (void)queue;
#endif
    throw std::invalid_argument("requested GPU backend not built");
} catch (const std::exception& ex) { fail(ex); return nullptr; }
slie_engine* slie_open_special(const char* path,uint64_t slots,uint64_t bytes,uint32_t clients,
                               uint32_t queue,int q8,const char* prefix,size_t length,
                               const char* format,const char* backend) try {
    if (!path || !prefix || !length || !format || !backend)
        throw std::invalid_argument("missing model, special prefix, format or backend");
    const std::string_view name(backend);
    bool device=false;
#ifdef SLIE_DISCRETE_ENGINE
    device=name==DiscreteSequence::backend();
#endif
    if (name!="cpu" && name!="metal" && !device)
        throw std::invalid_argument("requested GPU backend not built");
    if (name!="cpu" && q8) throw std::invalid_argument("Q8 activations require CPU");
    auto storage=device ? KVFormat::FP32 : kv_format(format);
    return new slie_engine(path,slots,bytes,clients,queue,q8!=0,{prefix,length},
                           storage,name=="metal",device,true,nullptr,nullptr,format);
} catch (const std::exception& ex) { fail(ex); return nullptr; }
slie_engine* slie_open_cpu_snapshot(const char* path,uint64_t slots,uint64_t bytes,uint32_t clients,
                                       uint32_t queue,int q8,const char* prefix,size_t length,const char* format,
                                       int special,const char* snapshot,int* restored) try {
    if (!path || !prefix || !length || !format || !snapshot || !*snapshot || !restored)
        throw std::invalid_argument("missing model, public prefix, format or snapshot argument");
    return new slie_engine(path,slots,bytes,clients,queue,q8,{prefix,length},kv_format(format),
                           false,false,special!=0,snapshot,restored);
} catch (const std::exception& ex) { fail(ex); return nullptr; }
slie_engine* slie_open_metal_snapshot(const char* path,uint64_t slots,uint64_t bytes,uint32_t clients,
                                       uint32_t queue,const char* prefix,size_t length,const char* format,
                                       int special,const char* snapshot,int* restored) try {
    if (!path || !prefix || !length || !format || !snapshot || !*snapshot || !restored)
        throw std::invalid_argument("missing model, public prefix, format or snapshot argument");
    return new slie_engine(path,slots,bytes,clients,queue,false,{prefix,length},kv_format(format),
                           true,false,special!=0,snapshot,restored);
} catch (const std::exception& ex) { fail(ex); return nullptr; }
slie_engine* slie_replica(const slie_engine* source) try {
    if (!source) throw std::invalid_argument("missing replica source");
    uint32_t budget,decode_budget,bypasses,pages,lead,reserve,target,last_slot_min,adapter_slots;
    uint64_t pending_limit;
    bool join_pages,backfill,adaptive,prefer_short;
#ifdef SLIE_METAL
    std::vector<std::vector<uint32_t>> short_keys;
#endif
    {
        std::lock_guard guard(source->mutex);
        adapter_slots=source->adapter_slots;
        bypasses=source->max_bypasses;
        lead=source->prompt_lead_us;
        pending_limit=source->pending_limit;
        last_slot_min=source->last_slot_min;
        pages=source->metal_prefill_pages;
        join_pages=source->metal_join_pages;
        backfill=source->metal_backfill;
        adaptive=source->metal_adaptive_prefill;
        budget=source->prefill_budget;
        decode_budget=source->decode_prefill_budget;
        reserve=source->decode_reserve;
        target=source->mixed_target;
        prefer_short=source->prefer_short_prompts;
#ifdef SLIE_METAL
        for (const auto& e:source->examples) short_keys.push_back(e.ids);
#endif
    }
    // Public prefix warmup can take time. No scheduling lock is held here.
    auto copy=std::make_unique<slie_engine>(source->base,source->concurrency,source->queue_limit,source);
#ifdef SLIE_METAL
    for (auto& key:short_keys) copy->add_example(std::move(key));
#endif
    copy->adapter_slots=adapter_slots;
    copy->max_bypasses=bypasses;
    copy->prompt_lead_us=lead;
    copy->pending_limit=pending_limit;
    copy->last_slot_min=last_slot_min;
    copy->metal_prefill_pages=pages;
    copy->metal_join_pages=join_pages;
    copy->metal_backfill=backfill;
    copy->metal_adaptive_prefill=adaptive;
    copy->prefill_budget=budget;
    copy->decode_prefill_budget=decode_budget;
    copy->decode_reserve=reserve;
    copy->mixed_target=target;
    copy->prefer_short_prompts=prefer_short;
    return copy.release();
} catch (const std::exception& ex) { fail(ex); return nullptr; }
int slie_frozen_only(const slie_engine* e) {
    return !e || e->model.config().family==DenseFamily::Llama;
}
int slie_get_model_layout(const slie_engine* e,slie_model_layout* out) {
    if (!e || !out) return 0;
    const auto& file=e->model.file().model();
    const auto& cfg=e->model.config();
    const auto arch=file.metadata.find("general.architecture");
    if (arch==file.metadata.end()) return 0;
    const bool cpu=!e->base->use_metal && !e->base->use_device;
    *out={arch->second.c_str(),cfg.tied_output ? "token_embd.weight" : "output.weight",
          file.elements,file.tensor_bytes,file.tensors.size(),cfg.layers,cfg.context,cfg.hidden,
          cfg.intermediate,cfg.heads,cfg.kv_heads,cfg.vocab,uint32_t(cfg.tied_output),
          uint32_t(e->base->prefix.size()),uint32_t(cpu && e->base->precision==Precision::Q8),
          uint32_t(cpu && e->base->format==KVFormat::FP32)};
    return 1;
}
int slie_get_tensor_layout(const slie_engine* e,uint64_t i,slie_tensor_layout* out) {
    if (!e || !out) return 0;
    const auto& tensors=e->model.file().model().tensors;
    if (i>=tensors.size()) return 0;
    const auto& t=tensors[i];
    *out={t.name.c_str(),t.type.c_str(),t.shape.data(),t.shape.size(),t.offset,t.bytes};
    return 1;
}
int slie_shares_model(const slie_engine* a,const slie_engine* b) {
    return a && b && a->base==b->base;
}
uint32_t slie_shared_public_tokens(const slie_engine* a,const slie_engine* b) {
    if (!a || !b || a->base!=b->base || a->base->use_metal || a->base->use_device) return 0;
    return PublicPrefix::shared(a->warm,b->warm);
}
int slie_set_max_bypasses(slie_engine* e,uint32_t limit) try {
    if (!e) throw std::invalid_argument("missing engine");
    std::lock_guard guard(e->mutex);
    if (!e->active.empty() || !e->waiting.empty())
        throw std::invalid_argument("set bypass limit while idle");
    if (!limit && e->prompt_lead_us)
        throw std::invalid_argument("disable prompt lead before restoring FIFO");
    e->max_bypasses=limit;
    return 0;
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_set_last_slot_min(slie_engine* e,uint32_t minimum) try {
    if (!e) throw std::invalid_argument("missing engine");
    std::lock_guard guard(e->mutex);
    if (!e->active.empty() || !e->waiting.empty())
        throw std::invalid_argument("set last slot minimum while idle");
    if (minimum && (!e->queue_limit || minimum>=e->model.config().context ||
                    minimum>e->stats.capacity-e->stats.reserved || (e->pending_limit && minimum>e->pending_limit)))
        throw std::invalid_argument("last slot minimum requires a queue and sufficient prompt capacity");
    e->last_slot_min=minimum;
    return 0;
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_set_adapter_slots(slie_engine* e,uint32_t slots) try {
    if (!e || (slots!=2 && slots!=3)) throw std::invalid_argument("expected two or three adapter slots");
    std::lock_guard guard(e->mutex);
    if (e->staging || !e->versions.empty() || !e->active.empty() || !e->waiting.empty())
        throw std::invalid_argument("set adapter slots on an idle engine without adapters");
    e->adapter_slots=slots;
    return 0;
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_set_pending_limit(slie_engine* e,uint64_t limit) try {
    if (!e) throw std::invalid_argument("missing engine");
    std::lock_guard guard(e->mutex);
    if (!e->active.empty() || !e->waiting.empty())
        throw std::invalid_argument("set pending token limit while idle");
    if (limit && limit<e->last_slot_min)
        throw std::invalid_argument("pending limit below last slot minimum");
    e->pending_limit=limit;
    return 0;
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_set_prompt_lead_us(slie_engine* e,uint32_t lead) try {
    if (!e) throw std::invalid_argument("missing engine");
    std::lock_guard guard(e->mutex);
    if (!e->active.empty() || !e->waiting.empty())
        throw std::invalid_argument("set prompt lead while idle");
    if (lead && !e->max_bypasses)
        throw std::invalid_argument("prompt lead requires positive max bypasses");
    e->prompt_lead_us=lead;
    return 0;
} catch (const std::exception& ex) { fail(ex); return -1; }
static int command_times(slie_engine* e,int enabled,uint64_t* out,size_t count) try {
    (void)count;
    if (!e || !out || (enabled!=0 && enabled!=1))
        throw std::invalid_argument("invalid command timing arguments");
#ifdef SLIE_METAL
    std::lock_guard guard(e->mutex);
    if (e->metal) {
        slie::MetalKVPool::CommandTimes times;
        e->metal->profile_with_gate(enabled!=0,out[0],out[1],out[2],&times,count==15 ? out+14 : nullptr);
        out[3]=times.submit_ns;
        out[4]=times.wake_ns;
        out[5]=times.invalid;
        if (count>=8) {
            out[6]=times.overlap;
            out[7]=times.outside;
        }
        if (count>=14) std::copy(times.dispatches.begin(),times.dispatches.end(),out+8);
        return 0;
    }
#endif
    throw std::invalid_argument("profiling requires a Metal worker");
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_metal_command_times(slie_engine* e,int enabled,uint64_t out[6]) {
    return command_times(e,enabled,out,6);
}
int slie_metal_command_detail(slie_engine* e,int enabled,uint64_t out[8]) {
    return command_times(e,enabled,out,8);
}
int slie_metal_dispatch_profile(slie_engine* e,int enabled,uint64_t out[14]) {
    return command_times(e,enabled,out,14);
}
int slie_metal_dispatch_profile_v2(slie_engine* e,int enabled,uint64_t out[15]) {
    return command_times(e,enabled,out,15);
}
int slie_metal_profile(slie_engine* e,int enabled,uint64_t* commands,
                       uint64_t* gpu_ns,uint64_t* missing) try {
    if (!e || !commands || !gpu_ns || !missing || (enabled!=0 && enabled!=1))
        throw std::invalid_argument("invalid profile arguments");
#ifdef SLIE_METAL
    std::lock_guard guard(e->mutex);
    if (e->metal) {
        e->metal->profile(enabled!=0,*commands,*gpu_ns,*missing);
        return 0;
    }
#endif
    throw std::invalid_argument("profiling requires a Metal worker");
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_set_metal_tiled_prompts(slie_engine* e,int enabled) try {
    if (!e || (enabled!=0 && enabled!=1)) throw std::invalid_argument("invalid Metal prompt tiling flag");
#ifdef SLIE_METAL
    std::lock_guard guard(e->mutex);
    if (e->metal) {
        if (!e->active.empty() || !e->waiting.empty())
            throw std::invalid_argument("set Metal prompt tiling while idle");
        e->metal->set_tiled_prompts(enabled!=0);
        return 0;
    }
#endif
    throw std::invalid_argument("prompt tiling requires Metal");
} catch (const std::exception& ex) { fail(ex); return -1; }
static int decode_for_screen(slie_engine* e,const uint32_t* ids,size_t count,char* out,size_t capacity,
                             bool answer) try {
    if (!e || !ids || !count || count>(answer ? 256u : 32768u) || !out || capacity>65536)
        throw std::invalid_argument("invalid answer bounds");
    std::lock_guard guard(e->mutex);
    size_t used=0;
    for (size_t i=0;i<count;++i) {
        if (answer && e->tokenizer.stop(ids[i])) {
            if (i+1!=count) throw std::invalid_argument("premature answer stop");
            break;
        }
        auto piece=e->tokenizer.piece(ids[i]);
        if (piece.empty() || piece.size()>capacity-used)
            throw std::invalid_argument("invalid answer size");
        std::copy(piece.begin(),piece.end(),out+used);
        used+=piece.size();
    }
    return int(used);
} catch (const std::exception& ex) { fail(ex); return -1; }

int slie_answer_bytes(slie_engine* e,const uint32_t* ids,size_t count,char* out,size_t capacity) {
    return decode_for_screen(e,ids,count,out,capacity,true);
}

int slie_repair_bytes(slie_engine* e,const uint32_t* ids,size_t count,char* out,size_t capacity) {
    return decode_for_screen(e,ids,count,out,capacity,false);
}

int slie_prompt_matches(slie_engine* e,const char* text,size_t length,
                        const uint32_t* ids,size_t count) try {
    if (!e || !text || !length || !ids || !count)
        throw std::invalid_argument("missing prompt or expected tokens");
    std::lock_guard guard(e->mutex);
    const auto tokens=e->tokenizer.encode_prompt({text,length},false);
    return tokens.size()==count && std::equal(tokens.begin(),tokens.end(),ids);
} catch (const std::exception& ex) { fail(ex); return -1; }

int slie_add_metal_prefix(slie_engine* e,const char* text,size_t length) try {
    if (!e || !text || !length) throw std::invalid_argument("missing public example");
#ifdef SLIE_METAL
    std::lock_guard guard(e->mutex);
    if (e->model.config().family==DenseFamily::Llama)
        throw std::invalid_argument("Llama short Metal examples are unsupported");
    auto ids=e->tokenizer.encode({text,length});
    int result=int(ids.size());
    if (!e->prefix.empty()) {
        if (ids.size()<=e->prefix.size() || !std::equal(e->prefix.begin(),e->prefix.end(),ids.begin()))
            throw std::invalid_argument("Metal example must extend the shared public pages");
        ids.erase(ids.begin(),ids.begin()+std::ptrdiff_t(e->prefix.size()));
    }
    e->add_example(std::move(ids));
    return result;
#else
    throw std::invalid_argument("short prefixes require Metal");
#endif
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_set_metal_join_pages(slie_engine* e,int enabled) try {
    if (!e || (enabled!=0 && enabled!=1)) throw std::invalid_argument("invalid Metal page joining flag");
#ifdef SLIE_METAL
    std::lock_guard guard(e->mutex);
    if (e->metal) {
        if (!e->active.empty() || !e->waiting.empty())
            throw std::invalid_argument("set Metal page joining while idle");
        e->metal_join_pages=enabled!=0;
        return 0;
    }
#endif
    throw std::invalid_argument("page joining requires Metal");
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_set_metal_backfill(slie_engine* e,int enabled) try {
    if (!e || (enabled!=0 && enabled!=1)) throw std::invalid_argument("invalid Metal prompt backfill flag");
#ifdef SLIE_METAL
    std::lock_guard guard(e->mutex);
    if (e->metal) {
        if (!e->active.empty() || !e->waiting.empty())
            throw std::invalid_argument("set Metal prompt backfill while idle");
        e->metal_backfill=enabled!=0;
        return 0;
    }
#endif
    throw std::invalid_argument("prompt backfill requires Metal");
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_set_metal_adaptive_prefill(slie_engine* e,int enabled) try {
    if (!e || (enabled!=0 && enabled!=1)) throw std::invalid_argument("invalid Metal adaptive prefill flag");
#ifdef SLIE_METAL
    std::lock_guard guard(e->mutex);
    if (e->metal) {
        if (!e->active.empty() || !e->waiting.empty())
            throw std::invalid_argument("set Metal adaptive prefill while idle");
        e->metal_adaptive_prefill=enabled!=0;
        return 0;
    }
#endif
    throw std::invalid_argument("adaptive prefill requires Metal");
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_set_metal_prefill_pages(slie_engine* e,uint32_t pages) try {
    if (!e) throw std::invalid_argument("missing engine");
    std::lock_guard guard(e->mutex);
#ifdef SLIE_METAL
    if (e->metal) {
        if (!pages || (pages>MetalSequence::prompt_positions/e->page &&
                       pages!=MetalSequence::lone_prompt_positions/e->page))
            throw std::invalid_argument("Metal prefill pages must be 1..4 or 8");
        if (!e->active.empty() || !e->waiting.empty())
            throw std::invalid_argument("set Metal prefill pages while idle");
        e->metal_prefill_pages=pages;
        return 0;
    }
#else
    (void)pages;
#endif
    throw std::invalid_argument("Metal prefill pages require Metal");
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_set_decode_reserve(slie_engine* e,uint32_t positions) try {
    if (!e || e->base->use_metal || e->base->use_device || positions>=batch_limit)
        throw std::invalid_argument("decode reserve requires CPU and 0..63 positions");
    std::lock_guard guard(e->mutex);
    if (!e->active.empty() || !e->waiting.empty())
        throw std::invalid_argument("set decode reserve while idle");
    e->decode_reserve=positions;
    return 0;
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_set_prefer_short_prompts(slie_engine* e,int enabled) try {
    if (!e || e->base->use_metal || e->base->use_device || (enabled!=0 && enabled!=1))
        throw std::invalid_argument("short prompt preference requires CPU and 0 or 1");
    std::lock_guard guard(e->mutex);
    if (!e->active.empty() || !e->waiting.empty())
        throw std::invalid_argument("set short prompt preference while idle");
    e->prefer_short_prompts=enabled!=0;
    return 0;
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_set_mixed_target(slie_engine* e,uint32_t positions) try {
    if (!e || e->base->use_metal || e->base->use_device || positions==1 || positions>batch_limit)
        throw std::invalid_argument("mixed target requires CPU and 0 or 2..64 positions");
    std::lock_guard guard(e->mutex);
    if (!e->active.empty() || !e->waiting.empty())
        throw std::invalid_argument("set mixed target while idle");
    e->mixed_target=positions;
    return 0;
} catch (const std::exception& ex) { fail(ex); return -1; }
static int set_budget(slie_engine* e,uint32_t positions,bool decoding) try {
    if (!e) throw std::invalid_argument("missing engine");
    std::lock_guard guard(e->mutex);
    if (!e->active.empty() || !e->waiting.empty())
        throw std::invalid_argument("set prefill budget while idle");
#ifdef SLIE_METAL
    if (e->metal) {
        if (positions && !(decoding && positions==e->page/2) &&
            (positions<e->page || positions>batch_limit*e->page))
            throw std::invalid_argument(decoding ? "Metal decode prefill budget must be 0, 32 or 64..4096"
                                                 : "Metal prefill budget must be 0 or 64..4096");
    } else
#endif
    if (positions>batch_limit) throw std::invalid_argument("prefill budget must be 0..64");
    if (decoding) e->decode_prefill_budget=positions;
    else e->prefill_budget=positions;
    return 0;
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_set_prefill_budget(slie_engine* e,uint32_t positions) {
    return set_budget(e,positions,false);
}
int slie_set_decode_prefill_budget(slie_engine* e,uint32_t positions) {
    return set_budget(e,positions,true);
}
void slie_close(slie_engine* e) { delete e; }
uint64_t slie_submit(slie_engine* e,const char* text,size_t length,uint32_t count,
                     double temp,uint64_t seed,int special) try {
    return slie_submit_version(e,0,text,length,count,temp,seed,special);
} catch (const std::exception& ex) { fail(ex); return 0; }
uint64_t slie_stage(slie_engine* e,const char* path,const char* expected,const char* parent) try {
    if (!e || !path || !expected || !parent) throw std::invalid_argument("missing adapter identity");
    return e->stage(path,expected,parent);
} catch (const std::exception& ex) { fail(ex); return 0; }
uint64_t slie_stage_final_down(slie_engine* e,const char* path,const char* expected,const char* parent) try {
    if (!e || !path || !expected || !parent) throw std::invalid_argument("missing adapter identity");
    return e->stage(path,expected,parent,true);
} catch (const std::exception& ex) { fail(ex); return 0; }
uint64_t slie_stage_gated_down(slie_engine* e,const char* path,const char* expected,const char* parent,
                               const float* minimum,const float* paired_maximum,uint32_t rank) try {
    if (!e || !path || !expected || !parent || !minimum || !rank || rank>32)
        throw std::invalid_argument("invalid gate or adapter identity");
    std::span<const float> upper;
    if (paired_maximum) upper={paired_maximum,rank};
    return e->stage(path,expected,parent,true,{minimum,rank},upper);
} catch (const std::exception& ex) { fail(ex); return 0; }
int slie_retire(slie_engine* e,uint64_t version) {
    if (!e || !version) return 0;
    std::lock_guard guard(e->mutex);
    if (!e->versions.contains(version) || e->versions.at(version)->retired) return 0;
    e->versions.at(version)->retired=true;
    e->collect(version);
    return 1;
}
uint64_t slie_submit_version(slie_engine* e,uint64_t version,const char* text,size_t length,
                             uint32_t count,double temp,uint64_t seed,int special) try {
    if (!e || !text) throw std::invalid_argument("missing engine or prompt");
    std::lock_guard guard(e->mutex);
    return e->submit({text,length},count,temp,seed,special!=0,version);
} catch (const std::exception& ex) { fail(ex); return 0; }
int slie_tick(slie_engine* e,slie_event* out,size_t size) {
    return slie_tick_cached(e,out,size,nullptr);
}
int slie_tick_cached(slie_engine* e,slie_event* out,size_t size,uint32_t* cached) {
    return slie_tick_timed(e,out,size,cached,nullptr);
}
int slie_tick_timed(slie_engine* e,slie_event* out,size_t size,uint32_t* cached,slie_timing* timing) try {
    if (!e || !out || size<e->event_capacity()) throw std::invalid_argument("invalid engine or event buffer");
    std::lock_guard guard(e->mutex);
    return e->tick(out,cached,timing);
} catch (const std::exception& ex) { fail(ex); return -1; }
static int tick_watched(bool logprobs,slie_engine* e,slie_event* out,size_t size,uint32_t* cached,slie_timing* timing,
                     const uint32_t* ids,size_t count,float* scores,size_t floats) try {
    if (!e || !out || size<e->event_capacity() || !ids || !scores || !count || count>32 || size>floats/count)
        throw std::invalid_argument("invalid score watch buffers");
    if(logprobs && e->base->use_metal) throw std::invalid_argument("Metal log probabilities unavailable");
    std::lock_guard guard(e->mutex);
    for (size_t i=0;i<count;++i)
        if (ids[i]>=e->model.config().vocab || std::find(ids,ids+i,ids[i])!=ids+i)
            throw std::invalid_argument("invalid or duplicate watch token");
#ifdef SLIE_METAL
    for (const auto& r:e->active) if (r.selected && r.work)
        throw std::invalid_argument("retry partial Metal tick without score collection");
#endif
    return e->tick(out,cached,timing,{{ids,count},scores,logprobs});
} catch (const std::exception& ex) { fail(ex); return -1; }
int slie_tick_scores(slie_engine* e,slie_event* out,size_t size,uint32_t* cached,slie_timing* timing,
                     const uint32_t* ids,size_t count,float* scores,size_t floats) {
    return tick_watched(false,e,out,size,cached,timing,ids,count,scores,floats);
}
int slie_tick_logprobs(slie_engine* e,slie_event* out,size_t size,uint32_t* cached,slie_timing* timing,
                     const uint32_t* ids,size_t count,float* scores,size_t floats) {
    return tick_watched(true,e,out,size,cached,timing,ids,count,scores,floats);
}
enum class RetryMode { LastToken, LegacyMetal, FinalPage };
static int retry_prompt(slie_engine* e,uint64_t id,uint64_t version,RetryMode mode) try {
    if (!e || !version) return 0;
    std::lock_guard guard(e->mutex);
    auto it=e->by_id.find(id);
    auto v=e->versions.find(version);
    if (it==e->by_id.end() || v==e->versions.end() || v->second->retired) return 0;
    auto& r=*it->second;
    if (!r.generated || r.retried || r.version==version ||
        (mode==RetryMode::LegacyMetal && r.version) ||
        r.temperature!=0 || r.prompt.size()<2) return 0;
    const auto total=e->prompt_size(r);
    size_t keep=total-1;
#ifdef SLIE_METAL
    if (mode==RetryMode::FinalPage) {
        if (!r.gpu) return 0;
        // Repeat the private part of the last prompt page, including a full
        // page when the last token lies exactly at the end of a page.
        keep=std::max(e->cached_positions(r),keep-keep%MetalKVPool::page_tokens);
    }
#endif
    const size_t work=total-keep;
    if (e->pending_limit && (work>e->pending_limit ||
        e->pending_prefill()>e->pending_limit-work)) return 0;
#ifdef SLIE_METAL
    if (r.gpu) {
        if (!v->second->gpu || r.work) return 0;
        r.gpu->rewind_for_retry(uint32_t(keep),v->second->gpu);
    } else
#endif
    {
        if (mode!=RetryMode::LastToken || !v->second->pool ||
            !r.sequence.rewind_for_retry(uint32_t(keep),*v->second->pool)) return 0;
    }
    // A final-page retry can leave zero private positions retained.
    r.retried=true;
    r.retry_tokens=uint32_t(r.prompt.size()-work);
    r.generated=r.next=0;
    const auto previous=r.version;
    r.version=version;
    r.queued=r.admitted=Clock::now();
    ++v->second->pins;
    if (previous) {
        --e->versions.at(previous)->pins;
        e->collect(previous);
    }
    --e->decoders;
    return 1;
} catch (const std::exception& ex) { fail(ex); return 0; }

int slie_retry_prompt(slie_engine* e,uint64_t id,uint64_t version) {
    return retry_prompt(e,id,version,RetryMode::LastToken);
}
int slie_retry_metal_page(slie_engine* e,uint64_t id,uint64_t version) {
    return retry_prompt(e,id,version,RetryMode::FinalPage);
}
int slie_retry_metal(slie_engine* e,uint64_t id,uint64_t version) {
    return retry_prompt(e,id,version,RetryMode::LegacyMetal);
}

int slie_cancel(slie_engine* e,uint64_t id) {
    if (!e) return 0;
    std::lock_guard guard(e->mutex);
    return e->remove_request(id,slie_engine::Removal::cancelled);
}
int slie_get_prompt_progress(const slie_engine* e,slie_prompt_progress* out,size_t capacity) try {
    if (!e || !out || capacity<e->event_capacity())
        throw std::invalid_argument("invalid prompt progress buffer");
    std::lock_guard guard(e->mutex);
    if (capacity<e->active.size()) throw std::invalid_argument("short prompt progress buffer");
    int count=0;
    for (const auto& r:e->active)
        if (!r.generated) out[count++]={r.id,e->prompt_progress(r)};
    return count;
} catch (const std::exception& ex) { fail(ex); return -1; }

slie_stats slie_get_stats(const slie_engine* e) {
    return slie_get_stats_prefill(e,nullptr);
}

slie_stats slie_get_stats_prefill(const slie_engine* e,uint64_t* pending) {
    return slie_get_stats_detailed(e,pending,nullptr);
}
slie_stats slie_get_stats_detailed(const slie_engine* e,uint64_t* pending,slie_cancellations* cancellations) {
    if (!e) {
        if (pending) *pending=0;
        if (cancellations) *cancellations={};
        return {};
    }
    std::lock_guard guard(e->mutex);
    if (pending) *pending=e->pending_prefill();
    if (cancellations) *cancellations=e->cancellations;
    auto s=e->stats;
    auto cache=e->pool.stats();
    s.active=e->active.size();
    s.queued=e->waiting.size();
#ifdef SLIE_METAL
    if (e->metal) {
        auto info=e->metal->stats();
        s.resident=info.used_tokens;
        s.hits=info.hits;
        return s;
    }
#endif
#ifdef SLIE_DISCRETE_ENGINE
    if (e->device_pool) {
        auto info=e->device_pool->stats();
        s.resident=info.resident;
        s.hits=info.hits;
        return s;
    }
#endif
    s.resident=cache.resident_tokens;
    s.hits=cache.hits;
    return s;
}
}
