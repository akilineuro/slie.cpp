#include "slie/discrete.hpp"
#include "slie/sequence.hpp"
#include <algorithm>
#include <cmath>
#include <future>
#include <iostream>
#include <stdexcept>

#if !defined(SLIE_CUDA) && !defined(SLIE_HIP)
void fail_host_download(std::size_t);
std::size_t host_forward_groups();
#endif
using namespace slie;
using Ids=std::vector<std::uint32_t>;
void require(bool ok) {
    if (!ok) throw std::runtime_error("shared cache invariant failed");
}
void reject(auto f) {
    try { f(); } catch (const std::logic_error&) { return; }
    throw std::runtime_error("invalid operation accepted");
}
void compare(const std::vector<float>& a,const std::vector<float>& b) {
    require(a.size()==b.size() && !a.empty());
    for (size_t i=0;i<a.size();++i) require(std::abs(a[i]-b[i])<.01f);
    require(std::max_element(a.begin(),a.end())-a.begin()==std::max_element(b.begin(),b.end())-b.begin());
}

int main(int argc,char** argv) try {
    require(argc==2 || argc==3);
    Qwen2 model(argv[1]);
    auto adapter=argc==3 ? OutputAdapter::load(model,argv[2]) : nullptr;
    auto head=adapter ? std::make_shared<DiscreteAdapter>(*adapter) : nullptr;
    auto bytes=2ULL*model.config().layers*model.config().kv_width()*sizeof(float);
    Ids prefix(16,1);
    reject([&]{DiscreteKVPool pool(model,16,16*bytes,prefix);});
    reject([&]{DiscreteKVPool pool(model,32,31*bytes,prefix);});
    reject([&]{DiscreteKVPool pool(model,32,32*bytes,Ids(15,1));});
    reject([&]{DiscreteKVPool pool(model,32,32*bytes,Ids(16,model.config().vocab));});
    DiscreteKVPool pool(model,96,95*bytes,prefix);
    auto stats=pool.stats();
    require(stats.capacity==80 && stats.resident==16 && !stats.hits && stats.bytes_per_token==bytes);
    KVPool cpu(model,128,Precision::Float,UINT64_MAX,KVFormat::FP32,adapter);
    auto reference=[&](Ids ids,bool adapted) {
        if (adapted) {
            Sequence seq(cpu);
            return seq.prefill(ids);
        }
        Sequence seq(model);
        return seq.prefill(ids);
    };
    Ids a=prefix,b=prefix,c=prefix;
    a.push_back(2);
    b.push_back(3);
    c[5]=2;
    c.push_back(2);
    {
        DiscreteSequence first(pool,32),second(pool,32,head),miss(pool,32),blocked(pool,32);
        auto result=std::async(std::launch::async,[&]{return first.prefill(a);});
        compare(second.prefill(b),reference(b,true));
        compare(result.get(),reference(a,false));
        require(pool.stats().resident==48 && pool.stats().hits==32);
        // A one-token mismatch gets entirely private pages.
        compare(miss.prefill(c),reference(c,false));
        require(pool.stats().resident==80 && pool.stats().hits==32);
        reject([&]{blocked.prefill(a);});
        require(!blocked.size() && pool.stats().hits==32 && pool.stats().resident==80);
        miss.reset();
        require(pool.stats().resident==48);
        // Exact-prefix prompts still need logits, so cannot skip the whole input.
        compare(blocked.prefill(prefix),reference(prefix,false));
        require(pool.stats().hits==32 && pool.stats().resident==64);
        blocked.reset();
        compare(blocked.prefill(c),reference(c,false));
        b.push_back(4);
        compare(second.step(4),reference(b,true));
        a.push_back(5);
        compare(first.step(5),reference(a,false));
        require(pool.stats().resident==80);
    }
    require(pool.stats().resident==16 && pool.stats().hits==32);
    // Force non-contiguous physical storage and retry a failed append.
    DiscreteSequence x(pool,32),y(pool,32),z(pool,32);
    Ids half(16,3);
    require(x.prefill(half,false).empty());
    y.prefill(Ids(16,4),false);
    z.prefill(c,false);
    reject([&]{x.step(5);});
    require(x.size()==16 && pool.stats().resident==80);
    DiscreteDecode full[]={{x,5},{y,4}};
    reject([&]{DiscreteSequence::decode(full);});
    require(x.size()==16 && y.size()==16 && pool.stats().resident==80);
    z.reset();
    half.push_back(5);
    compare(x.step(5),reference(half,false));
    require(pool.stats().hits==32);
    y.reset();
    x.reset();
    require(pool.stats().resident==16);
    DiscreteSequence adapted(pool,32,head);
    Ids small(3,2);
    x.prefill(a,false);
    adapted.prefill(small,false);
    DiscreteDecode duplicate[]={{x,3},{x,4}};
    DiscreteDecode invalid[]={{x,3},{adapted,model.config().vocab}};
    reject([&]{DiscreteSequence::decode(duplicate);});
    reject([&]{DiscreteSequence::decode(invalid);});
    require(x.size()==a.size() && adapted.size()==small.size());
    DiscreteDecode batch[]={{x,3},{adapted,4}};
    auto logits=DiscreteSequence::decode(batch);
    a.push_back(3);
    small.push_back(4);
    compare(logits.at(0),reference(a,false));
    compare(logits.at(1),reference(small,true));
    require(x.size()==a.size() && adapted.size()==small.size() && pool.stats().hits==48);
    x.reset();
    adapted.reset();
    // Three private rows after the prefix, a 17-token miss spanning two
    // groups, then an unrelated prompt in the same final group.
    Ids tail={6,5,4};
    DiscretePrompt packed[]={{x,a},{adapted,c},{z,tail,false}};
    DiscretePrompt over[]={{x,a},{adapted,c},{z,tail},{y,tail}};
    reject([&]{DiscreteSequence::prefill_batch(over);});
    DiscretePrompt invalid_prompt[]={{x,a},{adapted,{}}};
    reject([&]{DiscreteSequence::prefill_batch(invalid_prompt);});
    require(!x.size() && !adapted.size() && !z.size() && pool.stats().resident==16);
#if !defined(SLIE_CUDA) && !defined(SLIE_HIP)
    fail_host_download(2);
    bool failed=false;
    try { DiscreteSequence::prefill_batch(packed); }
    catch (const std::runtime_error& ex) { failed=std::string(ex.what())=="injected download failure"; }
    require(failed && !x.size() && !adapted.size() && !z.size());
    require(pool.stats().resident==16 && pool.stats().hits==48);
#endif
    auto outputs=DiscreteSequence::prefill_batch(packed);
    require(outputs.size()==3 && outputs[2].empty() && z.size()==tail.size());
    compare(outputs[0],reference(a,false));
    compare(outputs[1],reference(c,true));
    require(pool.stats().resident==80 && pool.stats().hits==64);
    tail.push_back(2);
    compare(z.step(2),reference(tail,false));
    if (model.config().vocab==17) {
        // Exercise the full scheduler width on the small fixtures.
        DiscreteKVPool wide(model,65*16,UINT64_MAX,prefix);
        std::vector<std::unique_ptr<DiscreteSequence>> sessions;
        std::vector<DiscretePrompt> prompts;
        std::vector<Ids> inputs(64,prefix);
        size_t uncached=0;
        for (size_t i=0;i<64;++i) {
            sessions.push_back(std::make_unique<DiscreteSequence>(wide,32,i%2 ? head : nullptr));
            for (size_t j=0;j<=i%16;++j) inputs[i].push_back(std::uint32_t((i+j)%17));
            uncached+=inputs[i].size()-prefix.size();
            prompts.push_back({*sessions.back(),inputs[i]});
        }
        DiscretePrompt mixed[]={{*sessions.front(),inputs[0]},{x,tail}};
        reject([&]{DiscreteSequence::prefill_batch(mixed);});
        prompts.push_back(prompts.front());
        reject([&]{DiscreteSequence::prefill_batch(prompts);});
        prompts.pop_back();
        require(wide.stats().resident==16 && wide.stats().hits==0);
#if !defined(SLIE_CUDA) && !defined(SLIE_HIP)
        auto before=host_forward_groups();
#endif
        auto values=DiscreteSequence::prefill_batch(prompts);
#if !defined(SLIE_CUDA) && !defined(SLIE_HIP)
        require(host_forward_groups()-before==(uncached+15)/16);
#endif
        require(uncached==544 && wide.stats().resident==1040 && wide.stats().hits==1024);
        for (size_t i=0;i<64;++i) {
            require(sessions[i]->size()==inputs[i].size());
            compare(values.at(i),reference(inputs[i],i%2!=0));
        }
        sessions.clear();
        require(wide.stats().resident==16);
    }
    std::cout<<DiscreteSequence::backend()<<" shared prefix, private pages, concurrency and retry passed\n";
} catch (const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
