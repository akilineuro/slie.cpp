#include "slie/final_down.hpp"
#ifdef SLIE_METAL
#include "slie/metal.hpp"
#endif
#include <algorithm>
#include <array>
#include <charconv>
#include <cmath>
#include <chrono>
#include <ctime>
#include <iomanip>
#include <iostream>
#include <map>
#include <sstream>
#include <stdexcept>

using namespace std;
using namespace slie;

static uint32_t number(string_view text) {
    uint32_t n=0;
    auto [end,ec]=from_chars(text.data(),text.data()+text.size(),n);
    if (ec!=errc{} || end!=text.data()+text.size()) throw invalid_argument("expected unsigned integer");
    return n;
}

// Absolute stamps let a local observer align complete request intervals with
// trainer work. No prompt data or extra output fields in ordinary runs.
static int64_t phase_ns() {
#ifdef CLOCK_MONOTONIC
    timespec now{};
    if (clock_gettime(CLOCK_MONOTONIC,&now)!=0) throw runtime_error("monotonic clock failed");
    return int64_t(now.tv_sec)*1000000000 + now.tv_nsec;
#else
    return chrono::duration_cast<chrono::nanoseconds>(chrono::steady_clock::now().time_since_epoch()).count();
#endif
}

int main(int argc,char** argv) try {
    bool timing=false;
#ifdef SLIE_METAL
    bool pace=false,separate=false;
    size_t warmed=0,saved=0;
#endif
    vector<pair<string_view,int64_t>> stamps;
    auto mark=[&](string_view phase) {
        if (timing) stamps.emplace_back(phase,phase_ns());
    };
    if (argc<3) throw invalid_argument("usage: slie-fit-down MODEL OUTPUT [--target-init] [--phase-times] [--pace-metal] [--separate-metal-prefix] [--metal-int4-replay | --metal-replay] [--metal-targets FORMAT] [--extended-replay] [--reuse-replay] [--parent FILE] [--seed N] [--also-seed N ...] [--no-loss-stop] [--share-prefix [--batch-suffixes]] [--pair-windows | --fixed-norm | --center-triples | --match-triples plain|assignment|margin] < ROWS");
    const char* parent_path=nullptr;
    optional<uint32_t> seed;
    vector<uint32_t> additional;
    string target_format;
    bool reuse=false,extended=false,metal_replay=false,tagged=false,center=false,share=false,pack=false,no_loss_stop=false;
    bool paired=false,target_init=false;
    vector<size_t> starts;
    auto matched=TripleFit::None;
    for (int i=3;i<argc;++i) {
        string_view opt=argv[i];
        if (opt=="--phase-times" && !timing) {timing=true; mark("setup"); continue;}
#ifdef SLIE_METAL
        if (opt=="--separate-metal-prefix" && !separate) {separate=true; continue;}
        if (opt=="--pace-metal" && !pace) {pace=true; continue;}
        if (opt=="--metal-targets" && target_format.empty() && i+1<argc) {
            target_format=argv[++i];
            kv_format(target_format);
            continue;
        }
        if (opt=="--metal-int4-replay" || opt=="--metal-replay") {
            if (metal_replay) throw invalid_argument("duplicate Metal replay option");
            metal_replay=true;
            tagged=opt=="--metal-replay";
            continue;
        }
#else
        if (opt=="--metal-int4-replay" || opt=="--metal-replay") throw invalid_argument("Metal replay requires a Metal build");
#endif
        if (opt=="--reuse-replay" && !reuse) {reuse=true; continue;}
        if (opt=="--extended-replay" && !extended) {extended=true; continue;}
        if (opt=="--no-loss-stop" && !no_loss_stop) {no_loss_stop=true; continue;}
        if (opt=="--batch-suffixes" && !pack) {pack=true; continue;}
        if (opt=="--share-prefix" && !share) {share=true; continue;}
        if (opt=="--target-init" && !target_init) {target_init=true; continue;}
        if (opt=="--pair-windows" && !paired) {paired=true; continue;}
        if (opt=="--center-triples" && !center) {center=true; continue;}
        if (opt=="--fixed-norm" && matched==TripleFit::None) {
            matched=TripleFit::FixedNorm;
            continue;
        }
        if (i+1>=argc) throw invalid_argument("missing option value");
        if (opt=="--parent" && !parent_path) parent_path=argv[i+1];
        else if (opt=="--seed" && !seed) seed=number(argv[i+1]);
        else if (opt=="--also-seed") {
            if (additional.size()>=7) throw invalid_argument("at most eight fits per capture");
            additional.push_back(number(argv[i+1]));
        }
        else if (opt=="--match-triples" && matched==TripleFit::None) {
            string_view name=argv[i+1];
            if (name=="plain") matched=TripleFit::Plain;
            else if (name=="assignment") matched=TripleFit::Assignment;
            else if (name=="margin") matched=TripleFit::Margin;
            else throw invalid_argument("unknown triple comparison");
        } else throw invalid_argument("unknown or duplicate option");
        ++i;
    }
#ifdef SLIE_METAL
    if (separate && (!share || !metal_replay || target_format.empty()))
        throw invalid_argument("--separate-metal-prefix needs shared Metal targets and replay");
    if (pace && !metal_replay && target_format.empty())
        throw invalid_argument("--pace-metal requires Metal targets or replay");
#endif
    const size_t target_limit=paired ? final_down_pair_limit : Sequence::prefill_block;
    if (paired && (center || matched!=TripleFit::None))
        throw invalid_argument("paired windows require a separate objective");
    if (no_loss_stop && matched!=TripleFit::None)
        throw invalid_argument("matched mode already ignores the loss threshold");
    if (pack && !share) throw invalid_argument("suffix batching requires --share-prefix");
    if (matched!=TripleFit::None && (center || parent_path)) throw invalid_argument("matched fit requires frozen base");
    if (reuse && !(share && tagged)) throw invalid_argument("replay reuse requires --share-prefix and --metal-replay");
    if (extended && !share) throw invalid_argument("extended replay requires --share-prefix");
    const size_t replay_limit=extended ? final_down_extended_limit : final_down_replay_limit;
    const size_t byte_limit=extended ? 2U<<20 : 1U<<20;
    const uint32_t primary=seed.value_or(42);
    vector<pair<uint32_t,filesystem::path>> jobs{{primary,argv[2]}};
    for (auto other:additional) {
        if (ranges::any_of(jobs,[&](const auto& job){return job.first==other;}))
            throw invalid_argument("duplicate training seed");
        jobs.emplace_back(other,string(argv[2])+".seed-"+to_string(other));
    }
    for (const auto& job:jobs)
        if (filesystem::exists(filesystem::symlink_status(job.second)))
            throw invalid_argument("output already exists");
    Qwen2 model(argv[1]);
    auto parent=parent_path ? FinalDownAdapter::load(model,parent_path) : nullptr;
    vector<Sequence::FinalDownRow> examples,replay;
    vector<uint32_t> targets;
    const string mode=matched==TripleFit::FixedNorm ? "fixed" :
                      matched==TripleFit::Plain ? "plain" : matched==TripleFit::Margin ? "margin" : "assignment";
    string recipe; // Seed-independent suffix shared by all fits in this capture.
    if (no_loss_stop) recipe+="no-loss-stop-v1\n";
    if (target_init) recipe+="target-init-v1\n";
    if (paired) recipe+="paired-windows-v1\n";
    if (center) recipe+="center-triples-v1\n";
    if (matched!=TripleFit::None)
        recipe+="matched-"+mode+"-v1\n";
    if (share) recipe+="shared-prefix-v1\n";
    if (pack) recipe+="batch-suffixes-v1\n";
    if (tagged) recipe+="metal-tagged-replay-v1\n";
    else if (metal_replay) recipe+="metal-int4-replay-v1\n";
    if (extended) recipe+="extended-replay-v1\n";
    if (reuse) recipe+="reuse-replay-v1\n";
    if (!target_format.empty()) recipe+="metal-targets-v1/"+target_format+"\n";
    struct Row { vector<uint32_t> ids; size_t first; bool train; size_t format,prompt; };
    constexpr array<string_view,4> names{"int4","int8","bf16","fp32"};
    array<size_t,4> metal_counts{};
    vector<Row> rows;
    size_t positions=0,protected_rows=0;
    string payload;
    char chunk[4096];
    while (cin.read(chunk,sizeof(chunk)) || cin.gcount()) {
        payload.append(chunk,size_t(cin.gcount()));
        if (payload.size()>byte_limit) throw invalid_argument(extended ? "training input exceeds 2 MiB" : "training input exceeds 1 MiB");
    }
    if (cin.bad()) throw runtime_error("training input failure");
    istringstream input(payload);
    for (string line;getline(input,line);) {
        if (line.size()>65536)
            throw invalid_argument("training input too large");
        istringstream row(line);
        string kind,arg,token;
        if (!(row>>kind>>arg)) throw invalid_argument("incomplete training row");
        size_t format=0,prompt=0;
        if (tagged && kind.starts_with("keep")) {
            if (!kind.starts_with("keep-")) throw invalid_argument("tagged replay requires keep-FORMAT");
            const bool split=kind.starts_with("keep-at-");
            if (split && (!(prompt=number(arg)) || !(row>>arg)))
                throw invalid_argument("expected keep-at-FORMAT PROMPT FIRST followed by IDs");
            const auto it=find(names.begin(),names.end(),string_view(kind).substr(split ? 8 : 5));
            if (it==names.end()) throw invalid_argument("unknown replay format");
            format=size_t(it-names.begin());
            kind="keep";
        }
        if (!target_format.empty() && kind!="keep") {
            if (kind!="span-at" || !(prompt=number(arg)) || !(row>>arg))
                throw invalid_argument("Metal targets require span-at PROMPT FIRST followed by IDs");
            kind="span";
        }
        if (kind!="fit" && kind!="keep" && kind!="span")
            throw invalid_argument("expected fit TARGET, span FIRST or keep FIRST followed by IDs");
        if ((center || (matched!=TripleFit::None && matched!=TripleFit::FixedNorm)) && kind=="span") throw invalid_argument("use one fit row per triple member");
        auto value=number(arg);
        bool train=kind!="keep";
        if (paired && train) starts.push_back(targets.size());
        vector<uint32_t> ids;
        while (row>>token) {
            auto id=number(token);
            ++positions;
            if (id>=model.config().vocab || (!share && positions>32768))
                throw invalid_argument("invalid token or position budget exceeded");
            ids.push_back(id);
        }
        // A span contains the prefix and all target IDs. Each target except
        // the last becomes the next causal input in this same sequence.
        size_t first=kind=="fit" ? ids.size() : value;
        if (prompt>first || !first || first>ids.size() || (kind=="span" && first==ids.size()) ||
            (kind=="fit" && value>=model.config().vocab)) throw invalid_argument("invalid training row");
        if (kind=="span") {
            if (ids.size()-first>target_limit-targets.size()) throw invalid_argument("too many selected rows");
            targets.insert(targets.end(),ids.begin()+value,ids.end());
            ids.pop_back();
        }
        if (ids.size()>model.config().context) throw invalid_argument("training prefix exceeds context");
        const auto count=ids.size()-first+1;
        if (kind=="fit") targets.push_back(value);
        if (!train) {protected_rows+=count; metal_counts[format]+=count;}
        if (targets.size()>target_limit || protected_rows>replay_limit)
            throw invalid_argument("too many selected rows");
        rows.push_back({std::move(ids),first,train,format,prompt});
        recipe+=line+"\n";
    }
    if (!input.eof() || targets.empty()) throw invalid_argument("incomplete training input");
    if (paired) {
        if (starts.size()%2) throw invalid_argument("incomplete window pair");
        for (size_t i=0;i<starts.size();i+=2) {
            const auto end=i+2<starts.size() ? starts[i+2] : targets.size();
            if (end-starts[i]>Sequence::prefill_block) throw invalid_argument("oversized window pair");
            if (targets[starts[i]]==targets[starts[i+1]]) throw invalid_argument("identical paired labels");
        }
    }
    if (metal_replay && (!protected_rows || protected_rows>replay_limit/2))
        throw invalid_argument("Metal replay needs 1.."+to_string(replay_limit/2)+" protected positions");
    // Only reuse a prefix preceding every requested activation. Keep one
    // additional physical page for the private tail copied by fork().
    size_t common=0;
    if (share) {
        common=rows.front().first-1;
        for (const auto& row:rows) {
            common=min(common,(row.prompt ? row.prompt : row.first)-1);
            auto start=rows.front().ids.begin();
            common=size_t(mismatch(start,start+ptrdiff_t(common),row.ids.begin()).first-start);
        }
        if (!common || rows.size()<2) throw invalid_argument("no reusable training prefix");
        // Charge the common input once. Each suffix and every span label
        // remains charged. The serialized input still has a hard 1 MiB cap.
        if (positions-common*(rows.size()-1)>32768)
            throw invalid_argument("shared training position budget exceeded");
    }
    // In a packed call, allow one copied tail and one round-up page per
    // branch plus one block of new suffix positions. Pages are lazy.
    constexpr size_t max_forks=8;
    const size_t extra=pack ? 2*max_forks*KVPool::page_tokens+Sequence::prefill_block
                            : 2*KVPool::page_tokens-1;
    mark("cpu_capture");
    KVPool pool(model,uint64_t(model.config().context)+extra);
    Sequence prefix(pool);
    if (common) prefix.prefill(span(rows.front().ids).first(common),false);
    size_t processed=common,calls=0,peak=0;
    vector<unique_ptr<Sequence>> streams;
    vector<BatchItem> items;
    vector<bool> training;
    auto flush=[&] {
        if (items.empty()) return;
        auto captured=Sequence::capture_final_down(items);
        if (captured.size()!=training.size()) throw runtime_error("wrong suffix capture count");
        for (size_t i=0;i<captured.size();++i)
            (training[i] ? examples : replay).push_back(std::move(captured[i]));
        processed+=items.size();
        peak=max(peak,streams.size());
        ++calls;
        items.clear();
        training.clear();
    };
    // CPU features depend on the causal input and selected window, independently
    // of the Metal format. Keep the original logical order for projection.
    map<pair<size_t,vector<uint32_t>>,size_t> seen;
    vector<size_t> order;
    size_t unique_rows=0;
    for (const auto& row:rows) {
        if (row.train && row.prompt) continue; // Captured on Metal below.
        if (reuse && !row.train) {
            auto [it,inserted]=seen.try_emplace(
                make_pair(row.first,vector<uint32_t>(row.ids.begin()+ptrdiff_t(common),row.ids.end())),unique_rows);
            const size_t count=row.ids.size()-row.first+1;
            for (size_t j=0;j<count;++j) order.push_back(it->second+j);
            if (!inserted) continue;
            unique_rows+=count;
        }
        // Keep each short suffix intact. Oversized suffixes advance their
        // own sequence through multiple blocks before the next fork.
        if (!pack || streams.size()==max_forks ||
                items.size()+row.ids.size()-common>Sequence::prefill_block) {
            flush();
            streams.clear();
        }
        auto& stream=*streams.emplace_back(prefix.fork());
        for (size_t i=common;i<row.ids.size();++i) {
            if (items.size()==Sequence::prefill_block) flush();
            const bool select=i+1>=row.first;
            items.push_back({stream,row.ids[i],select});
            if (select) training.push_back(row.train);
        }
    }
    flush();
    streams.clear();
    if (reuse) {
        if (replay.size()!=unique_rows || order.size()!=protected_rows)
            throw runtime_error("incomplete CPU replay index");
        auto captures=std::move(replay);
        replay.clear();
        replay.reserve(order.size());
        for (size_t i:order) replay.push_back(captures.at(i));
    }
    if ((target_format.empty() && examples.size()!=targets.size()) || replay.size()!=protected_rows)
        throw runtime_error("incomplete training capture");
#ifdef SLIE_METAL
    if (metal_replay || !target_format.empty()) {
        // A last-down adapter cannot affect its input. Teacher-force the
        // protected continuations in one short-lived private pool per format.
        constexpr size_t page=MetalKVPool::page_tokens;
        const size_t shared=common/page*page;
        mark("metal_setup");
        MetalModel gpu(model);
        const auto dispatch=pace ? MetalKVPool::Dispatch::Background : MetalKVPool::Dispatch::Immediate;
        constexpr array formats{KVFormat::Int4,KVFormat::Int8,KVFormat::BF16,KVFormat::FP32};
        array<size_t,4> lengths{},offsets{};
        size_t target_length=0;
        for (const auto& row:rows) {
            auto& length=row.train ? target_length : lengths[row.format];
            length=max(length,row.ids.size());
        }
        // Capture the matching format first but retain the original order
        // of the optimizer constraints, including duplicate replay rows.
        if (metal_replay) {
            size_t offset=replay.size();
            for (size_t f=0;f<formats.size();++f) {
                offsets[f]=offset;
                offset+=metal_counts[f];
            }
            replay.resize(offset);
        }
        auto make_pool=[&](size_t longest,KVFormat format) {
            MetalKVPool arena(gpu,(longest+page-1)/page*page,1ULL<<30,
                              span(rows.front().ids).first(shared),format,dispatch);
            warmed+=arena.stats().public_tokens;
            return arena;
        };
        auto drained=[&](const MetalKVPool& arena) {
            auto stats=arena.stats();
            if (stats.public_tokens!=shared || stats.used_tokens!=shared)
                throw runtime_error("unexpected Metal capture page lifetime");
        };
        auto capture_replay=[&](MetalKVPool& arena,size_t f) {
            size_t index=offsets[f];
            const size_t longest=lengths[f];
            for (const auto& row:rows) if (!row.train && row.format==f) {
                MetalSequence seq(arena,uint32_t(longest));
                if (shared) seq.attach_public_prefix(false);
                size_t pos=shared;
                while (pos<row.ids.size()) {
                    const size_t goal=max(row.prompt ? row.prompt : row.first,pos+1);
                    const size_t length=min(goal-pos,page-pos%page);
                    MetalPrompt item{seq,span(row.ids).subspan(pos,length)};
                    pos+=length;
                    if (pos<row.first) MetalSequence::prefill_batch({&item,1},false);
                    else {
                        auto& feature=replay.at(index++).activation;
                        feature.resize(model.config().intermediate);
                        MetalSequence::capture_down_batch({&item,1},feature);
                    }
                }
            }
            if (index-offsets[f]!=metal_counts[f]) throw runtime_error("incomplete Metal replay");
            drained(arena);
        };
        size_t reused=formats.size();
        if (!target_format.empty()) {
            mark("metal_targets");
            const auto format=kv_format(target_format);
            if (metal_replay && shared && !separate)
                for (size_t f=0;f<formats.size();++f)
                    if (metal_counts[f] && formats[f]==format) reused=f;
            const size_t longest=target_length;
            const auto capacity=reused<formats.size() ? max(longest,lengths[reused]) : longest;
            auto arena=make_pool(capacity,format);
            for (const auto& row:rows) if (row.train) {
                MetalSequence seq(arena,uint32_t(longest));
                if (shared) seq.attach_public_prefix(false);
                size_t pos=shared;
                while (pos<row.ids.size()) {
                    // Preserve the original prompt/decode split for quantized KV.
                    const auto n=pos<row.prompt ? min(row.prompt-pos,page-pos%page) : 1;
                    MetalPrompt item{seq,span(row.ids).subspan(pos,n)};
                    pos+=n;
                    if (pos<row.first) MetalSequence::prefill_batch({&item,1},false);
                    else {
                        auto one=MetalSequence::capture_final_down({&item,1});
                        examples.push_back(std::move(one.at(0)));
                    }
                }
            }
            if (examples.size()!=targets.size()) throw runtime_error("incomplete Metal targets");
            drained(arena);
            if (reused<formats.size()) {
                mark("metal_replay");
                capture_replay(arena,reused);
                saved=shared;
            }
        }
        if (metal_replay) {
            if (!saved) mark("metal_replay");
            for (size_t f=0;f<formats.size();++f) {
                if (!metal_counts[f] || f==reused) continue;
                auto arena=make_pool(lengths[f],formats[f]);
                capture_replay(arena,f);
            }
            if (replay.size()!=2*protected_rows) throw runtime_error("incomplete Metal replay");
        }
    }
#endif
    // Activations do not depend on the new seed. Fit siblings sequentially
    // against the same frozen parent and release each optimizer before the next.
    const size_t shared_stamps=stamps.size();
    for (const auto& [job_seed,path]:jobs) {
        const string prefix=job_seed==primary ? "" : "seed_"+to_string(job_seed)+"_";
        stamps.resize(shared_stamps);
        mark("optimization");
        auto fitted=extend_final_down(model,parent ? &parent->down() : nullptr,examples,targets,
                                      replay,no_loss_stop ? 0.0 : log(2.0),job_seed,center,matched,extended,starts,target_init);
        mark("save_verify");
        const auto full_recipe="final-down-v1/log2/seed"+to_string(job_seed)+"\n"+recipe;
        auto source=sha256({reinterpret_cast<const uint8_t*>(full_recipe.data()),full_recipe.size()});
        auto previous=parent ? parent->id() : Digest{};
        auto id=FinalDownAdapter::save(model,path,fitted.adapter,source,previous);
        auto restored=FinalDownAdapter::load(model,path);
        if (restored->id()!=id || restored->recipe()!=source || restored->parent()!=previous ||
            restored->down().weights().a!=fitted.adapter.weights().a ||
            restored->down().weights().b!=fitted.adapter.weights().b)
            throw runtime_error("final FFN round trip failed");

        ostringstream report;
        report<<setprecision(16)<<"adapter_id\t"<<hex_digest(id)<<"\nparent_id\t"<<hex_digest(previous)
            <<"\nrecipe_id\t"<<hex_digest(source)<<"\nrank\t"<<fitted.adapter.rank()
            <<"\ntargets\t"<<targets.size()<<"\nsteps\t"<<fitted.steps<<"\ninitial_nll\t"<<fitted.initial_loss
            <<"\ntraining_nll\t"<<fitted.loss<<"\nprotected_rows\t"<<replay.size()
            <<"\nmax_drift\t"<<fitted.max_replay_change<<'\n';
        if (paired) report<<"window_pairs\t"<<starts.size()/2<<"\ninitial_objective\t"<<fitted.initial_objective
                        <<"\nobjective\t"<<fitted.objective<<'\n';
        if (center) report<<"centered_triples\t"<<targets.size()/3<<"\nobjective\t"<<fitted.objective<<'\n';
        if (matched!=TripleFit::None)
            report<<"matched_mode\t"<<mode
                <<"\nupdate_norm\t"<<fitted.update_norm<<"\ninitial_objective\t"<<fitted.initial_objective
                <<"\nobjective\t"<<fitted.objective<<'\n';
        mark("end");
        istringstream fields(report.str());
        for (string field;getline(fields,field);) cout<<prefix<<field<<'\n';
        if (timing) for (size_t i=shared_stamps;i<stamps.size();++i)
            cout<<prefix<<"phase_"<<stamps[i].first<<"_ns\t"<<stamps[i].second<<'\n';
    }
    stamps.resize(shared_stamps);
    if (metal_replay) for (size_t i=0;i<names.size();++i)
        if (metal_counts[i]) cout<<"metal_"<<names[i]<<"_rows\t"<<metal_counts[i]<<'\n';
    if (!target_format.empty()) cout<<"target_kv\t"<<target_format<<'\n';
    if (share) cout<<"shared_prefix\t"<<common<<"\nprocessed_tokens\t"<<processed<<'\n';
    if (reuse) cout<<"reused_cpu_rows\t"<<protected_rows-unique_rows<<'\n';
    if (pack) cout<<"suffix_batches\t"<<calls<<"\npeak_forks\t"<<peak<<'\n';
    if (target_init) cout<<"target_init\t1\n";
#ifdef SLIE_METAL
    if (timing && metal_replay && !target_format.empty())
        cout<<"prefix_tokens_warmed\t"<<warmed<<"\nprefix_tokens_saved\t"<<saved<<'\n';
#endif
    for (auto [phase,stamp]:stamps) cout<<"phase_"<<phase<<"_ns\t"<<stamp<<'\n';
} catch (const exception& ex) {
    cerr<<"slie-fit-down: "<<ex.what()<<'\n';
    return 1;
}
