#include "slie/sequence.hpp"
#include <algorithm>
#include <future>
#include <iostream>
#include <numeric>
#include <stdexcept>

using namespace slie;
static void check(bool ok) {
    if (!ok) throw std::runtime_error("cache invariant violated");
}

int main(int argc,char** argv) {
    if (argc!=2) return 2;
    Qwen2 model(argv[1]);
    constexpr unsigned clients=24, common=64, page=KVPool::page_tokens;
    std::vector<std::uint32_t> prefix(common);
    std::iota(prefix.begin(),prefix.end(),42);
    // Trainer reuse must preserve prefill grouping, including the final
    // partial block. An invalid rewind cannot discard or expose any rows.
    for (Precision precision:{Precision::Q8,Precision::Float}) {
        KVPool local(model,256,precision);
        Sequence branch(local),fresh(local);
        auto original=prefix;
        original.insert(original.end(),prefix.begin(),prefix.end());
        original.push_back(27);
        branch.prefill(original,false);
        for (uint32_t bad:{63u,65u,144u}) {
            try { branch.rewind_pages(bad); return 1; } catch (const std::invalid_argument&) {}
            check(branch.size()==129);
        }
        branch.rewind_pages(128);
        check(local.stats().resident_tokens==128);
        branch.rewind_pages(64);
        auto changed=prefix;
        changed.insert(changed.end(),{71,72,73});
        check(branch.prefill(std::span(changed).subspan(64))==fresh.prefill(changed));
        branch.rewind_pages(0);
        fresh.reset();
        check(!local.stats().resident_tokens && !local.stats().cached_tokens);
    }
    KVPool large(model,200000000);
    check(large.stats().capacity_tokens==200000000 && large.stats().resident_tokens==0);
    check(large.stats().bytes_per_token==24576);
    try { Sequence bad(large,1,1000000); return 1; } catch (const std::invalid_argument&) {}

    const auto page_bytes=page*large.stats().bytes_per_token;
    try { KVPool tiny(model,1000000,Precision::Float,page_bytes-1); return 1; }
    catch (const std::invalid_argument&) {}
    KVPool bounded(model,200000000,Precision::Q8,2*page_bytes-1);
    check(bounded.stats().capacity_tokens==page);
    Sequence initial(bounded),second(bounded);
    initial.step(10,false);
    try { second.step(20,false); return 1; } catch (const std::length_error&) {}
    check(initial.size()==1 && !second.size());
    initial.reset();
    second.step(20,false);
    check(bounded.stats().resident_tokens==page);
    KVPool pool(model,common+clients*page,Precision::Q8);
    Sequence warm(pool,1);
    warm.prefill(prefix,false);
    warm.reset();
    check(pool.stats().resident_tokens==common && pool.stats().cached_tokens==common);
    std::vector<std::unique_ptr<Sequence>> sessions;
    std::vector<std::future<void>> jobs;
    for (unsigned i=0;i<clients;++i) {
        auto* session=sessions.emplace_back(std::make_unique<Sequence>(pool,1)).get();
        jobs.push_back(std::async(std::launch::async,[session,&prefix]{
            session->prefill(prefix,false);
            check(session->size()==prefix.size());
        }));
    }
    for (auto& job : jobs) job.get();
    check(pool.stats().hits==clients*common && pool.stats().resident_tokens==common);
    std::vector<BatchItem> batch;
    for (unsigned i=0;i<clients;++i) batch.push_back({*sessions[i],1000+i});
    const auto output=Sequence::batch(batch);
    check(pool.stats().resident_tokens==common+clients*page);
    // A further unrelated page cannot displace active sessions.
    Sequence outsider(pool,2);
    try { outsider.step(12); return 1; } catch (const std::length_error&) {}
    check(!outsider.size() && !pool.stats().evictions);
    for (unsigned i=0;i<clients;++i) {
        Sequence independent(model,0,Precision::Q8);
        independent.prefill(prefix,false);
        check(output[i]==independent.step(1000+i));
        check(sessions[i]->size()==common+1);
    }
    auto stats=pool.stats();
    std::cout<<clients<<" clients, "<<stats.hits<<" prefix token hits, "<<stats.resident_tokens
             <<" physical token slots vs "<<clients*(common+page)<<" without reuse\n";
    pool.clear_prefixes();
    check(!pool.stats().cached_tokens && pool.stats().resident_tokens==stats.resident_tokens);
    for (auto& seq : sessions) seq->reset();
    check(!pool.stats().resident_tokens);
    // Different namespaces and private requests must recompute identical tokens.
    Sequence tenant(pool,2), private_session(pool);
    warm.prefill(prefix,false);
    tenant.prefill(prefix,false);
    private_session.prefill(prefix,false);
    check(pool.stats().hits==stats.hits && pool.stats().resident_tokens==3*common);
    check(pool.stats().cached_tokens==2*common);
    // A full exact match with logits recomputes the last page only.
    Sequence same(pool,1);
    auto logits=same.prefill(prefix);
    check(pool.stats().hits==stats.hits+common-page);
    Sequence baseline(model,0,Precision::Q8);
    check(logits==baseline.prefill(prefix));
    // An altered first page cannot match later pages with identical tokens.
    auto altered=prefix;
    altered.front()++;
    Sequence changed(pool,1);
    changed.prefill(altered,false);
    check(pool.stats().hits==stats.hits+common-page);

    KVPool tiny(model,common,Precision::Q8);
    Sequence first(tiny,9), next(tiny,9);
    first.prefill(prefix,false);
    first.reset();
    auto small=std::span(altered).first(page);
    next.prefill(small,false);
    check(tiny.stats().evictions==1 && tiny.stats().resident_tokens==common);
    Sequence conflict(tiny,9);
    try { conflict.prefill(prefix,false); return 1; } catch (const std::length_error&) {}
    check(!conflict.size() && next.size()==page);
    next.reset();
    conflict.prefill(prefix,false);
    check(conflict.size()==common && tiny.stats().evictions==2);
    std::cout<<"Scope isolation, partial hits, page pressure and rollback verified\n";
}
