#include "slie/metal.hpp"
#include <algorithm>
#include <future>
#include <iostream>
#include <stdexcept>

using namespace slie;
using IDs=std::vector<uint32_t>;

static void check(bool valid,const char* reason) {
    if (!valid) throw std::runtime_error(reason);
}

template<class E,class F> void rejects(F fn) {
    try { fn(); } catch (const E&) { return; }
    throw std::runtime_error("expected failure");
}

int main(int argc,char** argv) try {
    if (argc!=2 && argc!=3) return 2;
    auto format=argc==3 ? kv_format(argv[2]) : KVFormat::FP32;
    if (!MetalModel::available()) return 77;
    Qwen2 model(argv[1]);
    MetalModel gpu(model);
    const auto& c=model.config();
    constexpr auto page=MetalKVPool::page_tokens;
    const auto block_bytes=format==KVFormat::FP8E4M3FN ? 32 : format==KVFormat::Int4 ? 24 : format==KVFormat::Int8 ? 36 :
                           format==KVFormat::BF16 ? 64 : 128;
    auto cost=2ULL*c.layers*(c.kv_width()/32)*block_bytes;
    // Compare all logits at the same split, separating copy correctness
    // from numerical changes due to different Metal projection shapes.
    for (auto storage:{KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4,KVFormat::FP8E4M3FN}) {
        MetalKVPool arena(gpu,384,UINT64_MAX,{},storage);
        for (unsigned n:{1u,31u,63u}) {
            MetalSequence src(arena,64),dst(arena,128),direct(arena,128);
            rejects<std::invalid_argument>([&]{dst.copy_short_prefix(src);});
            IDs ids(n,19);
            src.prefill(ids,false);
            direct.prefill(ids,false);
            dst.copy_short_prefix(src);
            rejects<std::invalid_argument>([&]{dst.copy_short_prefix(src);});
            src.reset();
            src.prefill(IDs(64,97),false);
            IDs tail(67-n,73);
            check(dst.prefill(tail)==direct.prefill(tail),"copied prefix changed logits");
            check(dst.step(43)==direct.step(43),"copied prefix changed decode");
            check(arena.stats().used_tokens==320,"copy page accounting");
        }
        check(arena.stats().used_tokens==0 && arena.stats().hits==95,"copy leak");
        MetalKVPool shared(gpu,512,UINT64_MAX,IDs(128,20),storage);
        for (unsigned n:{1u,31u,63u}) {
            MetalSequence src(shared,192),dst(shared,256),direct(shared,256);
            src.attach_public_prefix(false);
            rejects<std::invalid_argument>([&]{dst.copy_short_prefix(src);});
            direct.attach_public_prefix(false);
            IDs fragment(n,19);
            src.prefill(fragment,false);
            direct.prefill(fragment,false);
            dst.copy_short_prefix(src);
            check(dst.size()==128+n,"incomplete shared copy");
            src.reset();
            src.prefill(IDs(64,97),false);
            IDs tail(67-n,73);
            check(dst.prefill(tail)==direct.prefill(tail),"shared copy changed logits");
            check(dst.step(43)==direct.step(43),"shared copy changed decode");
            check(shared.stats().used_tokens==448,"shared copy page accounting");
        }
        check(shared.stats().used_tokens==128 && shared.stats().hits==3*128+95,"shared copy leak");
    }
    // The same public page can initialize many sessions. A bad final row
    // must leave all earlier destinations and allocation counters unchanged.
    for (auto storage:{KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4,KVFormat::FP8E4M3FN}) {
        MetalKVPool arena(gpu,512,UINT64_MAX,IDs(64,19),storage);
        MetalSequence src(arena,128),other(arena,128),first(arena,192),second(arena,192),
                      third(arena,192),tiny(arena,65),foreign(gpu,128,storage);
        src.attach_public_prefix(false);
        other.attach_public_prefix(false);
        src.prefill(IDs(31,23),false);
        other.prefill(IDs(1,44),false);
        MetalPrefixCopy rows[]={{&first,&src},{&second,&src},{&third,&other}};
        rejects<std::invalid_argument>([]{MetalSequence::copy_short_prefixes({});});
        for (MetalPrefixCopy bad: {MetalPrefixCopy{&first,&other}, {nullptr,&src}, {&third,nullptr},
                                   {&tiny,&other},{&foreign,&src},{&third,&foreign},{&third,&first}}) {
            MetalPrefixCopy invalid[]={rows[0],rows[1],bad};
            rejects<std::invalid_argument>([&]{MetalSequence::copy_short_prefixes(invalid);});
            check(!first.size() && !second.size() && !third.size() && !arena.stats().hits &&
                  arena.stats().used_tokens==192,"partial prefix publication");
        }
        {
            MetalSequence hold(arena,192);
            hold.prefill(IDs(192,22),false);
            rejects<std::length_error>([&]{MetalSequence::copy_short_prefixes(rows);});
            check(!first.size() && !second.size() && !third.size() &&
                  !arena.stats().hits && arena.stats().used_tokens==384,"prefix allocation leak");
        }
        MetalSequence::copy_short_prefixes(rows);
        check(arena.stats().hits==255 && arena.stats().used_tokens==384,"batch prefix accounting");
        check(first.size()==95 && second.size()==95 && third.size()==65,"batch prefix lengths");
        // Diverge at the same write location and check each branch against a fresh copy.
        first.step(47);
        second.step(48);
        MetalSequence ref(arena,192);
        for (auto* seq:{&first,&second,&third}) {
            ref.copy_short_prefix(seq==&third ? other : src);
            if (seq!=&third) ref.step(seq==&first ? 47 : 48);
            check(seq->step(55)==ref.step(55),"shared destination corrupted logits");
            ref.reset();
        }
    }
    IDs prefix;
    for (uint32_t i=0;i<128;++i) prefix.push_back(20+i);
    rejects<std::invalid_argument>([&]{MetalKVPool pool(gpu,1000,page*cost-1,{},format);});
    rejects<std::invalid_argument>([&]{MetalKVPool pool(gpu,128,UINT64_MAX,prefix,format);});
    rejects<std::invalid_argument>([&]{MetalKVPool pool(gpu,256,UINT64_MAX,std::span(prefix).first(63));});
    rejects<std::out_of_range>([&]{MetalKVPool pool(gpu,256,UINT64_MAX,IDs(page,c.vocab));});
    rejects<std::invalid_argument>([&]{MetalKVPool pool(gpu,UINT64_MAX,UINT64_MAX);});
    MetalKVPool pool(gpu,200000000,320*cost+63*cost,prefix,format);
    auto expect=[&](uint64_t used,uint64_t hits) {
        auto s=pool.stats();
        check(s.capacity_tokens==320 && s.used_tokens==used && s.hits==hits &&
              s.public_tokens==128 && s.bytes_per_token==cost,"invalid page counts");
    };
    expect(128,0);
    // Cross several private pages in one dispatch. Compare every logit with
    // the original 64-row dispatches, including a nonzero position and tail.
    for (unsigned offset:{0u,13u}) {
        MetalSequence fused(gpu,640,format), split(gpu,640,format);
        if (offset) {
            fused.prefill(IDs(offset,33),false);
            split.prefill(IDs(offset,33),false);
        }
        IDs prompt;
        for (unsigned i=0;i<533;++i) prompt.push_back(37+i*13);
        auto rest=std::span(prompt);
        while (rest.size()>page) {
            split.prefill(rest.first(page),false);
            rest=rest.subspan(page);
        }
        check(fused.prefill(prompt)==split.prefill(rest),"multi-page prefill changed logits");
        check(fused.step(29)==split.step(29),"multi-page cache changed next logits");
    }
    MetalSequence ref(gpu,512,format);
#ifdef SLIE_METAL_DECODE_PAGE
    for (size_t width:{1u,2u,3u}) {
        MetalKVPool arena(gpu,1024,UINT64_MAX,prefix,format);
        MetalSequence a(arena,256),b(arena,256),d(arena,256),unfinished(arena,256);
        MetalSequence* streams[]={&a,&b,&d};
        IDs tokens={11,17,23},page_ids=prefix;
        page_ids.insert(page_ids.end(),64,77);
        std::vector<MetalPrompt> rows;
        std::vector<IDs> originals;
        for (size_t i=0;i<width;++i) {
            originals.emplace_back(23+i*64,31+uint32_t(i));
            streams[i]->prefill(originals.back(),false);
            rows.push_back({*streams[i],std::span(tokens).subspan(i,1)});
        }
        rows.push_back({unfinished,page_ids});
        std::vector<float> scores(width*3);
        auto invalid=rows;
        invalid.back().tokens=std::span(page_ids).first(page_ids.size()-1);
        rejects<std::invalid_argument>([&]{MetalSequence::greedy_batch(invalid,width);});
        check(!unfinished.size() && arena.stats().hits==0,"invalid page advanced KV");
        auto winners=MetalSequence::greedy_batch(rows,width,tokens,scores);
        for (size_t i=0;i<width;++i) {
            ref.reset();
            ref.prefill(originals[i],false);
            auto logits=ref.step(tokens[i]);
            check(winners[i]==std::max_element(logits.begin(),logits.end())-logits.begin(),
                  "decode-page winner changed");
            for (size_t j=0;j<3;++j)
                check(logits[tokens[j]]==scores[3*i+j],"decode-page watched score changed");
            check(ref.step(76)==streams[i]->step(76),"decode-page KV changed");
        }
        ref.reset();
        ref.prefill(page_ids,false);
        check(ref.step(71)==unfinished.step(71),"intermediate page KV changed");
        check(arena.stats().hits==128,"decode-page cache hits");
    }
    std::cout<<"Joined decode rows, scores and page continuation passed"<<std::endl;
#endif
    auto reference=[&](const IDs& ids) { ref.reset(); return ref.prefill(ids); };
    {
        MetalSequence a(pool,512), b(pool,512), d(pool,512);
        auto ids=prefix;
        ids.push_back(34);
        check(a.prefill(ids)==reference(ids),"first prefix");
        ids.back()=411;
        check(b.prefill(ids)==reference(ids),"divergent continuation");
        expect(256,256);
        // A two-page request cannot consume even one of its pages on failure.
        rejects<std::length_error>([&]{d.prefill(IDs(65,2));});
        check(!d.size(),"failed allocation advanced position");
        expect(256,256);
        d.step(97);
        expect(320,256);
        {
            // Clone while every private source page is occupied.
            auto replica=pool.replica();
            check(replica.stats().used_tokens==128 && replica.stats().hits==0,"private state transferred");
            MetalSequence child(replica,512);
            auto copy_ids=prefix;
            copy_ids.insert(copy_ids.end(),130,47);
            check(child.prefill(copy_ids)==reference(copy_ids),"replica prefix logits");
            check(child.step(22)==ref.step(22),"replica decode logits");
            check(replica.stats().used_tokens==320 && replica.stats().hits==128,"replica accounting");
            expect(320,256);
        }
        rejects<std::length_error>([&]{a.prefill(IDs(64,100));});
        check(a.size()==129,"failed append advanced position");
        rejects<std::out_of_range>([&]{a.step(c.vocab);});
        d.reset();
        expect(256,256);
        // A must skip B's still-live physical page. Split after 63 new tokens.
        auto tail=IDs(64,123);
        ref.reset();
        ids.back()=34;
        ref.prefill(ids);
        ref.prefill(std::span(tail).first(63),false);
        check(a.prefill(tail)==ref.step(tail.back()),"fragmented page boundary");
        check(a.step(222)==ref.step(222),"retry after release");
        expect(320,256);
        ids.back()=411;
        ref.reset();
        ref.prefill(ids);
        check(b.step(422)==ref.step(422),"neighbor overwritten");
        a.reset();
        b.reset();
        expect(128,256);
        ids[78]++;
        check(b.prefill(ids)==reference(ids),"mismatched prefix");
        expect(320,256);
        b.reset();
        check(b.prefill(prefix)==reference(prefix),"prefix-only prompt");
        expect(256,256);
    }
    expect(128,256);
    // Exact projection parity across all kernel groups, with cold, public and
    // previously appended histories. Check the next step to expose stale KV.
    {
        MetalKVPool prompts(gpu,1024,UINT64_MAX,prefix,format);
        std::vector<std::vector<unsigned>> sizes{{1,1,1,1,4},{1,2,3,1,2,4,19},{3,2,8,15,4},{1,2,3,1,2},{4,5,8,9,19,19},{20,44},{31,33},{64,64,32,64,32},{64,64,32,63,32}};
        for (const auto& lengths:sizes) {
            std::vector<IDs> ids(lengths.size());
            std::vector<std::unique_ptr<MetalSequence>> sessions;
            std::vector<MetalPrompt> rows;
            const auto before=prompts.stats().hits;
            for (size_t i=0;i<lengths.size();++i) {
                sessions.push_back(std::make_unique<MetalSequence>(prompts,256));
                if (!i) ids[i]=prefix;
                if (i==2) sessions[i]->prefill(IDs(31,52),false);
                for (unsigned j=0;j<lengths[i];++j) ids[i].push_back(uint32_t(128+i+j));
                rows.push_back({*sessions[i],ids[i]});
            }
            auto scores=MetalSequence::prefill_batch(rows);
            check(prompts.stats().hits==before+128,"wrong batch hit count");
            for (auto& session:sessions) session->reset();
            if (sessions.size()>2) sessions[2]->prefill(IDs(31,52),false);
            IDs watch{760,6306,609};
            std::vector<float> observed(rows.size()*watch.size());
            auto winners=MetalSequence::greedy_batch(rows,rows.size(),watch,observed);
            for (size_t i=0;i<rows.size();++i)
                for (size_t j=0;j<watch.size();++j)
                    check(observed[i*watch.size()+j]==scores[i][watch[j]],"watched score mismatch");
            check(prompts.stats().hits==before+256,"wrong greedy prefix count");
            check(winners.size()==scores.size(),"wrong greedy group size");
            for (size_t i=0;i<scores.size();++i)
                check(winners[i]==std::max_element(scores[i].begin(),scores[i].end())-scores[i].begin(),
                      "direct greedy result differs from logits");
            for (size_t i=0;i<lengths.size();++i) {
                ref.reset();
                if (i==2) ref.prefill(IDs(31,52),false);
                auto expected=ref.prefill(ids[i]);
                if (scores[i]!=expected) {
                    std::cerr<<"prompt length="<<lengths[i]<<" row="<<i<<std::endl;
                    throw std::runtime_error("grouped prompt changed logits");
                }
                check(sessions[i]->step(111)==ref.step(111),"prompt cache changed next step");
            }
        }
        check(prompts.stats().used_tokens==128,"prompt pages survived destruction");
        MetalKVPool tight(gpu,192,UINT64_MAX,prefix,format);
        MetalSequence a(tight,256),b(tight,256);
        IDs hit=prefix, cold(5,11);
        hit.insert(hit.end(),4,21);
        auto submit=[&](const IDs& x,const IDs& y) {
            return MetalSequence::prefill_batch(std::vector<MetalPrompt>{{a,x},{b,y}});
        };
        rejects<std::length_error>([&]{MetalSequence::greedy_batch({});});
        rejects<std::length_error>([&]{
            MetalSequence::greedy_batch(std::vector<MetalPrompt>{{a,hit},{b,cold}});
        });
        check(!a.size() && !b.size() && tight.stats().hits==0 &&
              tight.stats().used_tokens==128,"failed greedy batch leaked state");
        rejects<std::length_error>([&]{submit(hit,cold);});
        rejects<std::length_error>([&]{submit(IDs(32,4),IDs(33,5));});
        rejects<std::length_error>([&]{submit(hit,{});});
        rejects<std::invalid_argument>([&]{submit(hit,IDs(3,5));});
        rejects<std::out_of_range>([&]{submit(hit,IDs(4,c.vocab));});
        check(!a.size() && !b.size() && tight.stats().hits==0 &&
              tight.stats().used_tokens==128,"failed prefix batch leaked state");
        check(a.prefill(hit)==reference(hit),"failed batch corrupted prefix");
        std::cout<<"Grouped prompt logits, continuation and rollback passed"<<std::endl;
    }
#ifdef SLIE_METAL_MIXED_FINAL
    {
        // The fifth row needs the final private page. Force exhaustion,
        // verify that no decode history advanced, then retry after release.
        MetalKVPool arena(gpu,448,UINT64_MAX,prefix,format);
        MetalSequence a(arena,256),b(arena,256),d(arena,256),e(arena,256);
        MetalSequence prompt(arena,256),blocker(arena,256);
        IDs one{123},two{12,13},tail=prefix;
        tail.insert(tail.end(),26,102);
        std::vector<MetalPrompt> rows{{a,one},{b,one},{d,one},{e,one},{prompt,tail}};
        rejects<std::invalid_argument>([&]{MetalSequence::greedy_batch(rows);});
        for (uint32_t i=0;i<4;++i) rows[i].session.step(50+i);
        rejects<std::invalid_argument>([&]{MetalSequence::prefill_batch(rows);});
        rejects<std::invalid_argument>([&]{
            MetalSequence::greedy_batch(std::vector<MetalPrompt>{{a,one},{b,one},{d,one},{prompt,tail}});
        });
        auto wide=rows;
        wide[2].tokens=two;
        rejects<std::invalid_argument>([&]{MetalSequence::greedy_batch(wide);});
        blocker.step(99);
        rejects<std::length_error>([&]{MetalSequence::greedy_batch(rows);});
        for (size_t i=0;i<4;++i) check(rows[i].session.size()==1,"decode advanced on exhaustion");
        check(!prompt.size() && !arena.stats().hits && arena.stats().used_tokens==448,"mixed rollback failed");
        blocker.reset();
        IDs watch{0,13,760,6306};
        std::vector<float> observed(rows.size()*watch.size());
        auto winners=MetalSequence::greedy_batch(rows,rows.size(),watch,observed);
        check(arena.stats().hits==128 && arena.stats().used_tokens==448,"mixed accounting");
        for (size_t i=0;i<rows.size();++i) {
            ref.reset();
            if (i<4) ref.step(uint32_t(50+i));
            auto expected=ref.prefill(rows[i].tokens);
            check(winners[i]==std::max_element(expected.begin(),expected.end())-expected.begin(),
                  "mixed decoder winner");
            for (size_t j=0;j<watch.size();++j)
                check(observed[i*watch.size()+j]==expected[watch[j]],"mixed decoder score");
            check(rows[i].session.step(102)==ref.step(102),"mixed decoder continuation");
        }
    }
#endif
    // Only the first two rows produce scores. Check later logits for every
    // session, including the unfinished rows, against independent KV history.
    {
        MetalKVPool arena(gpu,640,UINT64_MAX,prefix,format);
        MetalSequence a(arena,256),b(arena,256),c1(arena,256),d(arena,256);
        IDs x=prefix,y(44,93),z(64,101),w=prefix;
        x.insert(x.end(),20,95);
        w.insert(w.end(),64,107);
        std::vector<MetalPrompt> rows{{a,x},{b,y},{c1,z},{d,w}};
        rejects<std::length_error>([&]{MetalSequence::greedy_batch(rows,0);});
        rejects<std::length_error>([&]{MetalSequence::greedy_batch(rows,5);});
        rejects<std::invalid_argument>([&]{MetalSequence::greedy_batch(rows,1);});
        rejects<std::invalid_argument>([&]{
            MetalSequence::greedy_batch(std::vector<MetalPrompt>{{a,std::span(y).first(19)},{b,z}},1);
        });
        check(arena.stats().used_tokens==128 && arena.stats().hits==0,"invalid output split touched KV");
        float observed[4]{};
        rejects<std::invalid_argument>([&]{MetalSequence::greedy_batch(rows,2,IDs{1},observed);});
        rejects<std::out_of_range>([&]{MetalSequence::greedy_batch(rows,2,IDs{1,UINT32_MAX},observed);});
        check(arena.stats().used_tokens==128 && arena.stats().hits==0,"invalid score request touched KV");
        auto winners=MetalSequence::greedy_batch(rows,2,IDs{7,3},observed);
        check(winners.size()==2 && arena.stats().hits==256 && arena.stats().used_tokens==384,
              "wrong partial score count or KV accounting");
        for (size_t i=0;i<rows.size();++i) {
            ref.reset();
            auto scores=ref.prefill(rows[i].tokens,i<2);
            if (i<2) check(winners[i]==std::max_element(scores.begin(),scores.end())-scores.begin(),
                           "mixed winner mismatch");
            if (i<2) check(observed[2*i]==scores[7] && observed[2*i+1]==scores[3],
                           "mixed scores do not match");
            check(rows[i].session.step(117)==ref.step(117),"mixed continuation mismatch");
        }
        MetalKVPool tight(gpu,192,UINT64_MAX,prefix,format);
        MetalSequence u(tight,256),v(tight,256);
        rejects<std::length_error>([&]{
            MetalSequence::greedy_batch(std::vector<MetalPrompt>{{u,x},{v,z}},1);
        });
        check(!u.size() && !v.size() && tight.stats().used_tokens==128 && !tight.stats().hits,
              "partial score reservation failed to roll back");
    }
    // The first batch has exactly 64 positions and can fuse QKV. Adding
    // an independent row forces the original projections without changing
    // either tested history. Compare the next decode too, to check KV writes.
    if (format==KVFormat::FP32) {
        MetalKVPool arena(gpu,512,UINT64_MAX,{},format);
        MetalSequence a(arena,128),b(arena,128),x(arena,128),y(arena,128),extra(arena,64);
        IDs seed(21,27),left(32,91),right(32,213),pad(20,32);
        a.prefill(seed,false);
        x.prefill(seed,false);
        auto fused=MetalSequence::prefill_batch(std::vector<MetalPrompt>{{a,left},{b,right}});
        auto split=MetalSequence::prefill_batch(std::vector<MetalPrompt>{{x,left},{y,right},{extra,pad}});
        check(fused[0]==split[0] && fused[1]==split[1],"QKV projection changed logits");
        check(a.step(50)==x.step(50) && b.step(51)==y.step(51),"QKV projection changed history");
    }
    // Fused private writes must use physical page mappings, even when
    // another sequence owns a page between two of ours.
    for (bool hit:{false,true}) {
        MetalKVPool arena(gpu,512,UINT64_MAX,prefix,format);
        MetalSequence a(arena,512), blocker(arena,128), hole(arena,64);
        hole.step(10);
        blocker.step(20);
        hole.reset();
        IDs ids=hit ? prefix : IDs{};
        for (unsigned i=0;i<256;++i) ids.push_back(400+i);
        std::vector<MetalPrompt> rows{{a,ids}};
        rejects<std::length_error>([&]{MetalSequence::prefill_batch(rows);});
        check(!a.size() && arena.stats().hits==0,"invalid final group changed cache");
        auto result=MetalSequence::prefill_batch(rows,false);
        check(result.size()==1 && result.front().empty() && a.size()==ids.size() &&
              arena.stats().hits==(hit ? 128u : 0u),"fused intermediate accounting");
        auto tail=IDs(23,129);
        ids.insert(ids.end(),tail.begin(),tail.end());
        ref.reset();
        auto rest=std::span(ids);
        while (rest.size()>64) {
            ref.prefill(rest.first(64),false);
            rest=rest.subspan(64);
        }
        check(a.prefill(tail)==ref.prefill(rest),"fused private pages changed logits");
        check(a.step(97)==ref.step(97),"fused private pages changed decode");
        ref.reset();
        ref.step(20);
        check(blocker.step(21)==ref.step(21),"fused prefill corrupted adjacent session");
    }
    // Four full intermediate pages, followed by disjoint second pages. No
    // projection is needed until the second dispatch. Reject a fifth page atomically.
    {
        MetalKVPool wide(gpu,640,UINT64_MAX,prefix,format);
        std::vector<IDs> first(5),second(4);
        std::vector<MetalPrompt> rows,final_rows;
        std::vector<std::unique_ptr<MetalSequence>> sessions;
        for (unsigned i=0;i<5;++i) {
            sessions.push_back(std::make_unique<MetalSequence>(wide,257));
            if (i%2==0) first[i]=prefix;
            first[i].insert(first[i].end(),64,100+i);
            rows.push_back({*sessions[i],first[i]});
            if (i<4) {
                second[i]=IDs(48+i,200+i);
                final_rows.push_back({*sessions[i],second[i]});
            }
        }
        rejects<std::length_error>([&]{MetalSequence::prefill_batch(rows,false);});
        check(wide.stats().used_tokens==128 && wide.stats().hits==0,"overfull batch reserved pages");
        rows.pop_back();
        auto empty=MetalSequence::prefill_batch(rows,false);
        check(empty.size()==4 && wide.stats().hits==256 && wide.stats().used_tokens==384,"intermediate batch accounting");
        auto scores=MetalSequence::prefill_batch(final_rows);
        for (unsigned i=0;i<4;++i) {
            check(empty[i].empty(),"unwanted intermediate logits");
            auto tokens=first[i];
            tokens.insert(tokens.end(),second[i].begin(),second[i].end());
            check(scores[i]==reference(tokens),"wide prefill mismatch");
            check(sessions[i]->step(61)==ref.step(61),"wide continuation mismatch");
        }
        check(wide.stats().used_tokens==640,"wrong second-page occupancy");
    }
    // Roll back allocations from earlier rows when the last row has no space.
    {
        MetalKVPool small(gpu,128,UINT64_MAX,{},format);
        MetalSequence a(small,66),b(small,66),other(pool,66);
        a.prefill(IDs(64,45),false);
        std::vector<MetalDecode> rows{{a,222},{b,17}};
        rejects<std::length_error>([&]{MetalSequence::decode(rows);});
        check(a.size()==64 && !b.size() && small.stats().used_tokens==64,"decode rollback");
        rejects<std::invalid_argument>([&]{MetalSequence::decode(std::vector<MetalDecode>{{a,1},{a,2}});});
        rejects<std::invalid_argument>([&]{MetalSequence::decode(std::vector<MetalDecode>{{a,1},{other,2}});});
        rejects<std::invalid_argument>([&]{MetalSequence::decode(std::vector<MetalDecode>{{ref,1}});});
        rejects<std::length_error>([&]{MetalSequence::decode({});});
        rejects<std::out_of_range>([&]{MetalSequence::decode(std::vector<MetalDecode>{{b,c.vocab}});});
        check(!b.size() && small.stats().used_tokens==64,"invalid rows consumed slots");
        ref.reset();
        ref.prefill(IDs(64,45),false);
        check(MetalSequence::decode(std::span(rows).first(1))[0]==ref.step(222),"retry changed logits");
        a.step(11);
        rejects<std::length_error>([&]{MetalSequence::decode(rows);});
    }
    // Mixed lengths include empty sessions and both sides of page boundaries.
    {
        MetalKVPool arena(gpu,64*256,UINT64_MAX,{},format);
        std::vector<std::unique_ptr<MetalSequence>> live,independent;
        std::vector<MetalDecode> rows;
        for (uint32_t i=0;i<64;++i) {
            uint32_t length=i==0 ? 513 : i==1 ? 63 : i==2 ? 64 : i==3 ? 128 : i%9;
            live.push_back(std::make_unique<MetalSequence>(arena,length+8));
            independent.push_back(std::make_unique<MetalSequence>(gpu,length+8,format));
            if (length) {
                IDs prompt(length,42+i);
                live.back()->prefill(prompt,false);
                independent.back()->prefill(prompt,false);
            }
            rows.push_back({*live.back(),257+i});
        }
        auto too_many=rows;
        too_many.push_back(rows.front());
        rejects<std::length_error>([&]{MetalSequence::decode(too_many);});
        for (unsigned n:{2,3,4,9,20,24,33,64}) {
            auto scores=MetalSequence::decode(std::span(rows).first(n));
            for (unsigned i=0;i<n;++i) {
                auto expected=independent[i]->step(rows[i].token++);
                if (scores[i]!=expected) {
                    auto at=std::mismatch(scores[i].begin(),scores[i].end(),expected.begin());
                    std::cerr<<"n="<<n<<" i="<<i<<" first mismatch "<<*at.first<<" vs "<<*at.second<<'\n';
                    throw std::runtime_error("batch composition changed decode");
                }
                check(live[i]->size()==independent[i]->size(),"decode position mismatch");
            }
        }
        std::cout<<"Mixed-length decode matched private logits for 159 rows"<<std::endl;
    }
    // Concurrent session queues, noncontiguous private pages, reference logits.
    constexpr size_t clients=24;
    MetalKVPool many(gpu,(2+clients*2)*page,UINT64_MAX,prefix,format);
    std::vector<std::unique_ptr<MetalSequence>> sessions;
    std::vector<std::future<std::vector<float>>> tasks;
    for (size_t i=0;i<clients;++i) sessions.push_back(std::make_unique<MetalSequence>(many,256));
    auto run=[&](MetalSequence& s,size_t i) {
        auto ids=prefix;
        ids.push_back(uint32_t(i+1));
        s.prefill(ids);
        s.prefill(IDs(63,uint32_t(i+49)));
        return s.step(uint32_t(i+17));
    };
    for (size_t i=0;i<clients;++i)
        tasks.push_back(std::async(std::launch::async,[&,i]{return run(*sessions[i],i);}));
    for (size_t i=0;i<clients;++i) {
        auto actual=tasks[i].get();
        ref.reset();
        check(actual==run(ref,i),"concurrent logits changed");
    }
    auto full=many.stats();
    check(full.used_tokens==full.capacity_tokens && full.hits==clients*128,"concurrent occupancy");
    sessions.clear();
    check(many.stats().used_tokens==128,"leaked private pages");
    std::cout<<gpu.device_name()<<" clients="<<clients<<" reused="<<full.hits
             <<" used="<<full.used_tokens<<" drained="<<many.stats().used_tokens<<"\n";
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
