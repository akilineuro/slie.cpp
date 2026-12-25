#include "slie/engine.h"
#include <array>
#include <cmath>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>

static void check(bool ok) {
    if (!ok) throw std::runtime_error(std::string("scheduler invariant failed, last error ")+slie_error());
}
int main(int argc,char** argv) {
    if (argc!=2) return 2;
    using Handle=std::unique_ptr<slie_engine,decltype(&slie_close)>;
    Handle engine(slie_open(argv[1],32,32*24576,2,1,1,nullptr,0),slie_close);
    auto* e=engine.get();
    check(e);
    slie_model_layout layout{};
    slie_tensor_layout tensor{};
    check(!slie_get_model_layout(nullptr,&layout) && !slie_get_model_layout(e,nullptr));
    check(slie_get_model_layout(e,&layout) && layout.tensor_count && layout.vocab && layout.hidden);
    check(!slie_get_tensor_layout(e,layout.tensor_count,&tensor));
    check(!slie_get_tensor_layout(e,0,nullptr) && !slie_get_tensor_layout(nullptr,0,&tensor));
    uint64_t bytes=0;
    bool found=false;
    for (uint64_t i=0;i<layout.tensor_count;++i) {
        check(slie_get_tensor_layout(e,i,&tensor) && tensor.rank && tensor.bytes);
        bytes+=tensor.bytes;
        if (std::string(tensor.name)==layout.output_tensor) {
            check(tensor.rank>=2 && tensor.shape[0]==layout.hidden && tensor.shape[1]==layout.vocab);
            found=true;
        }
    }
    check(found && bytes==layout.tensor_bytes);
    uint64_t commands=0,ns=0,missing=0;
    check(slie_metal_profile(e,1,&commands,&ns,&missing)==-1);
    check(slie_metal_profile(nullptr,1,&commands,&ns,&missing)==-1);
    uint64_t pending=99;
    slie_cancellations counts{1,2,3,4,5};
    check(!slie_get_stats_detailed(nullptr,&pending,&counts).queued && !pending);
    check(!counts.cancelled_queued && !counts.cancelled_prefill && !counts.cancelled_decode &&
          !counts.cancelled_prompt_tokens && !counts.cancelled_generated_tokens);
    check(!slie_get_stats_detailed(e,nullptr,nullptr).queued);
    check(slie_get_stats_prefill(nullptr,&pending).queued==0 && !pending);
    check(!slie_get_stats_prefill(e,nullptr).queued);
    check(slie_set_metal_tiled_prompts(nullptr,1)==-1);
    check(slie_set_metal_tiled_prompts(e,1)==-1);
    check(slie_set_metal_tiled_prompts(e,2)==-1);
    check(slie_set_metal_backfill(nullptr,1)==-1);
    check(slie_set_metal_backfill(e,1)==-1);
    check(slie_set_metal_prefill_pages(nullptr,2)==-1);
    check(slie_set_metal_prefill_pages(e,2)==-1);
    check(slie_set_prefer_short_prompts(nullptr,1)==-1);
    check(slie_set_prefer_short_prompts(e,2)==-1 && slie_set_prefer_short_prompts(e,-1)==-1);
    check(slie_set_prefer_short_prompts(e,1)==0 && slie_set_prefer_short_prompts(e,0)==0);
    check(slie_set_mixed_target(nullptr,32)==-1);
    check(slie_set_mixed_target(e,1)==-1 && slie_set_mixed_target(e,65)==-1);
    check(slie_set_mixed_target(e,2)==0 && slie_set_mixed_target(e,64)==0);
    check(slie_set_mixed_target(e,0)==0);
    check(slie_set_decode_prefill_budget(nullptr,1)==-1);
    check(slie_set_decode_prefill_budget(e,65)==-1);
    check(slie_set_decode_prefill_budget(e,1)==0 && slie_set_decode_prefill_budget(e,0)==0);
    check(slie_set_prefill_budget(nullptr,1)==-1);
    check(slie_set_prefill_budget(e,65)==-1);
    check(slie_set_prefill_budget(e,1)==0 && slie_set_prefill_budget(e,0)==0);
    auto submit=[&](std::string text,uint32_t count) {
        return slie_submit(e,text.data(),text.size(),count,0,42,0);
    };
    check(!submit("",2) && !submit("hi",0) && !submit("hi",34));
    for (double temp : {-1.0, std::nan(""), std::numeric_limits<double>::infinity()})
        check(!slie_submit(e,"hi",2,1,temp,42,0) && !slie_get_stats(e).queued);
    auto a=submit("hello",5), b=submit("hi",4), c=submit("world",2);
    check(a && b && c && !submit("extra",1));
    check(slie_set_prefer_short_prompts(e,1)==-1);
    check(slie_set_mixed_target(e,32)==-1);
    check(slie_set_decode_prefill_budget(e,16)==-1);
    check(slie_set_prefill_budget(e,16)==-1);
    slie_event events[2];
    uint32_t cached[2]={7,9};
    check(slie_tick_cached(e,events,1,cached)==-1 && cached[0]==7 && cached[1]==9);
    check(slie_tick(e,events,1)==-1 && slie_get_stats(e).queued==3);
    slie_timing timing[2]={{1,2},{3,4}};
    check(slie_tick_timed(e,events,1,nullptr,timing)==-1 && timing[1].active_ns==4);
    uint32_t ids[]={0,1,1,UINT32_MAX};
    float observed[]={NAN,NAN,NAN,NAN,42};
    auto probe=[&](const uint32_t* tokens,size_t count,size_t floats) {
        return slie_tick_scores(e,events,2,nullptr,timing,tokens,count,observed,floats);
    };
    check(probe(ids,2,3)==-1 && probe(ids,0,4)==-1 && probe(nullptr,2,4)==-1);
    check(probe(ids,33,66)==-1 && probe(ids+1,2,4)==-1 && probe(ids+3,1,4)==-1);
    check(slie_get_stats(e).queued==3 && std::isnan(observed[0]) && timing[1].active_ns==4);
    check(probe(ids,2,4)==2 && events[0].id==a && events[1].id==b);
    check(slie_get_stats_prefill(e,&pending).queued==1 && pending==1);
    for (int i=0;i<4;++i) check(std::isfinite(observed[i]));
    check(observed[4]==42);
    auto first=timing[1];
    check(first.active_ns>0);
    check(slie_get_stats(e).resident==32 && slie_get_stats(e).reserved==32);
    check(slie_cancel(e,a) && !slie_cancel(e,a));
    check(slie_tick_timed(e,events,2,cached,timing)==2 && events[0].id==b && events[0].generated==2 &&
          events[1].id==c && events[1].generated==1);
    check(!slie_get_stats_prefill(e,&pending).queued && !pending);
    check(timing[0].queue_ns==first.queue_ns && timing[0].active_ns>first.active_ns);
    check(timing[1].queue_ns>=first.active_ns && timing[1].active_ns>0);
    cached[1]=9;
    check(slie_tick(e,events,2)==2 && events[1].finish==2);
    check(slie_tick_cached(e,events,2,cached)==1 && cached[0]==0 && cached[1]==9 && events[0].id==b && events[0].finish==2);
    check(!slie_get_stats(e).resident && !slie_get_stats(e).reserved);
    auto big=submit("hello",20), small=submit("ok",2);
    check(big && small && slie_tick(e,events,2)==1 && slie_get_stats(e).queued==1);
    check(slie_cancel(e,small) && slie_cancel(e,big) && slie_tick(e,events,2)==0);
    check(slie_set_max_bypasses(nullptr,1)==-1);
    check(slie_set_max_bypasses(e,1)==0);
    auto stream=submit("hi",8), blocked=submit("hi",17), fit=submit("hi",1);
    check(stream && blocked && fit && slie_set_max_bypasses(e,0)==-1);
    check(slie_tick(e,events,2)==2 && events[0].id==stream && events[1].id==fit);
    auto tail=submit("hi",1);
    check(tail && slie_tick(e,events,2)==1 && events[0].id==stream);
    check(slie_get_stats_prefill(e,&pending).queued==2 && pending==2);
    check(slie_cancel(e,stream) && slie_tick(e,events,2)==1 && events[0].id==blocked);
    check(slie_cancel(e,blocked) && slie_tick(e,events,2)==1 && events[0].id==tail);
    check(!slie_get_stats(e).reserved && slie_set_max_bypasses(e,0)==0);
    slie_prompt_progress progress[2]{};
    check(slie_get_prompt_progress(nullptr,progress,2)==-1);
    check(slie_get_prompt_progress(e,nullptr,2)==-1);
    check(slie_get_prompt_progress(e,progress,1)==-1);
    check(slie_get_prompt_progress(e,progress,2)==0);
    check(slie_set_prefill_budget(e,1)==0);
    auto prompt=submit("one two three four",2);
    check(prompt && slie_get_prompt_progress(e,progress,2)==0);
    check(slie_tick(e,events,2)==0 && slie_get_prompt_progress(e,progress,2)==1);
    check(progress[0].id==prompt && progress[0].processed==1);
    check(slie_tick(e,events,2)==0 && slie_get_prompt_progress(e,progress,2)==1);
    check(progress[0].id==prompt && progress[0].processed==2);
    check(slie_cancel(e,prompt) && slie_get_prompt_progress(e,progress,2)==0);
    auto decoding=submit("hello",3);
    check(decoding && slie_tick(e,events,2)==1 && slie_get_prompt_progress(e,progress,2)==0);
    check(slie_cancel(e,decoding));
    check(!slie_get_stats_detailed(e,&pending,&counts).active && !pending);
    check(counts.cancelled_queued==1 && counts.cancelled_prefill==1 && counts.cancelled_decode==5);
    check(counts.cancelled_prompt_tokens==7 && counts.cancelled_generated_tokens==6);
    Handle wide(slie_open(argv[1],65*16,65*16*24576,65,0,1,nullptr,0),slie_close);
    check(wide && slie_set_prefill_budget(wide.get(),1)==0);
    for (int i=0;i<65;++i) check(slie_submit(wide.get(),"hello world",11,2,0,42,0));
    slie_event rows[64]{};
    slie_prompt_progress jobs[65]{};
    check(slie_tick(wide.get(),rows,63)==-1 && slie_get_stats(wide.get()).queued==65);
    check(slie_tick(wide.get(),rows,64)==0 && slie_get_stats(wide.get()).active==65);
    check(slie_get_prompt_progress(wide.get(),jobs,64)==-1 && !jobs[0].id);
    check(slie_get_prompt_progress(wide.get(),jobs,65)==65);
    check(!slie_open_metal(argv[1],8192,1U<<28,1U<<31,0,nullptr,0));
    std::cout<<"Admission, replacement, cancellation and reclamation passed\n";
}
