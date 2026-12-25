#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include "slie/engine.h"
#include <future>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

using EngineHandle=std::unique_ptr<slie_engine,decltype(&slie_close)>;
static void check(bool ok,const char* message) {
    if (!ok) throw std::runtime_error(std::string(message)+" "+slie_error());
}

static std::vector<uint32_t> single(slie_engine* worker,const std::string& prompt,double temp) {
    @autoreleasepool {
        auto id=slie_submit(worker,prompt.data(),prompt.size(),6,temp,42,0);
        check(id!=0,"submit");
        std::vector<uint32_t> result;
        for (unsigned step=0;step<12;++step) {
            slie_event events[2]{};
            uint32_t cached[2]{};
            int n=slie_tick_cached(worker,events,2,cached);
            auto& event=events[0];
            check(n>=0,"tick");
            if (!n) continue;
            check(n==1 && event.id==id && cached[0]==64,"event or prefix mismatch");
            result.push_back(event.token);
            if (event.finish) return result;
        }
        throw std::runtime_error("stalled");
    }
}

static std::vector<uint32_t> run(slie_engine* worker,const std::string& prompt) {
    return single(worker,prompt,0);
}

static void pair_check(slie_engine* worker,const std::string& x,const std::string& y,double temp) {
    auto first=run(worker,x),second=single(worker,y,temp);
    auto a=slie_submit(worker,x.data(),x.size(),6,0,42,0);
    auto b=slie_submit(worker,y.data(),y.size(),6,temp,42,0);
    check(a && b && a!=b,"pair submit");
    std::vector<uint32_t> left,right;
    for (unsigned step=0;step<12;++step) {
        slie_event events[2]{};
        uint32_t cached[2]{};
        int n=slie_tick_cached(worker,events,2,cached);
        check(n>=0,"pair tick");
        for (int i=0;i<n;++i) {
            check((events[i].id==a || events[i].id==b) && cached[i]==64,"pair metadata");
            (events[i].id==a ? left : right).push_back(events[i].token);
        }
        if (!slie_get_stats(worker).active && !slie_get_stats(worker).queued) break;
    }
    check(left==first && right==second,"greedy or mixed sampling changed");
}

int main(int argc,char** argv) try {
    if (argc!=2) return 2;
    @autoreleasepool {
        auto device=MTLCreateSystemDefaultDevice();
        if (!device) return 77;
        std::string prefix;
        for (int i=0;i<64;++i) prefix+=" hello";
        auto open=[&] {
            return EngineHandle(slie_open_metal_kv(argv[1],2112,32ULL<<20,1,1,
                          prefix.data(),prefix.size(),"bf16"),slie_close);
        };
        auto initial=device.currentAllocatedSize;
        auto a=open();
        check(bool(a),"open");
        auto first=device.currentAllocatedSize;
        EngineHandle b(slie_replica(a.get()),slie_close);
        check(b && slie_shares_model(a.get(),b.get()),"replica");
        auto second=device.currentAllocatedSize;
        auto fresh=open();
        check(fresh && !slie_shares_model(b.get(),fresh.get()),"independent open");
        auto third=device.currentAllocatedSize;
        std::cout<<"Metal allocated bytes before "<<initial<<" first "<<first
                 <<" shared "<<second<<" independent "<<third<<"\n";
        check(first>initial && second>first && third>second,"allocation measurement");
        check(second-first < (third-second)/2,"unexpected replica weight allocation");
        const auto x=prefix+"\ndef add(a,b):\n    return";
        const auto y=prefix+"\ndef subtract(a,b):\n    return";
        auto ref_x=run(fresh.get(),x),ref_y=run(fresh.get(),y);
        fresh.reset();
        auto one=std::async(std::launch::async,run,a.get(),x);
        auto two=std::async(std::launch::async,run,b.get(),y);
        check(one.get()==ref_x && two.get()==ref_y,"concurrent output mismatch");
        check(slie_get_stats(a.get()).hits==64 && slie_get_stats(b.get()).hits==64,"shared counters");
        a.reset();
        check(run(b.get(),x)==ref_x,"source closed");
        EngineHandle c(slie_replica(b.get()),slie_close);
        check(c && slie_get_stats(c.get()).hits==0,"new replica inherited hits");
        b.reset();
        check(run(c.get(),y)==ref_y,"second generation lifetime");
        c.reset();
        EngineHandle pair(slie_open_metal_kv(argv[1],2112,32ULL<<20,2,1,
                          prefix.data(),prefix.size(),"bf16"),slie_close);
        check(bool(pair),"pair open");
        uint64_t commands=0,ns=0,missing=0;
        check(slie_metal_profile(pair.get(),2,&commands,&ns,&missing)==-1,"invalid profiling flag");
        check(slie_metal_profile(pair.get(),1,nullptr,&ns,&missing)==-1,"null profiling output");
        check(!slie_metal_profile(pair.get(),1,&commands,&ns,&missing) &&
              !commands && !ns && !missing,"fresh profiling counters");
        pair_check(pair.get(),x,y,0);
        check(!slie_metal_profile(pair.get(),0,&commands,&ns,&missing) && commands &&
              missing<=commands && (commands==missing || ns),"profile collection");
        uint64_t counters[6]{};
        check(slie_metal_command_times(pair.get(),1,nullptr)==-1,"null command counters");
        check(slie_metal_command_times(pair.get(),2,counters)==-1,"invalid timing flag");
        check(!slie_metal_command_times(pair.get(),0,counters) && counters[0]==commands &&
              counters[1]==ns && counters[2]==missing && counters[5]>=missing &&
              counters[5]<=commands,"command timing consistency");
        uint64_t detail[8]{};
        check(slie_metal_command_detail(pair.get(),0,nullptr)==-1,"null command detail");
        check(!slie_metal_command_detail(pair.get(),0,detail) &&
              detail[0]==commands && detail[1]==ns && detail[2]==missing &&
              detail[3]==counters[3] && detail[4]==counters[4] && detail[5]==counters[5] &&
              detail[2]+detail[6]+detail[7]==detail[5],"timing exclusion reasons");
        const auto completed=commands;
        pair_check(pair.get(),x,y,0.7);
        check(!slie_metal_profile(pair.get(),0,&commands,&ns,&missing) &&
              commands==completed,"disabled profiler still counting");
        pair.reset();
        std::cout<<"after close "<<device.currentAllocatedSize<<"\n";
    }
} catch (const std::exception& error) {
    std::cerr<<error.what()<<"\n";
    return 1;
}
