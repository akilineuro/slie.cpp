#include "slie/engine.h"
#include "slie/adapter.hpp"
#include "slie/sequence.hpp"
#include <filesystem>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <unistd.h>

namespace fs=std::filesystem;
using namespace slie;
static void check(bool ok) {
    if (!ok) throw std::runtime_error(std::string("version invariant, last error ")+slie_error());
}

int main(int argc,char** argv) {
    if (argc!=2 && argc!=3) return 2;
    const bool metal=argc==3;
    const uint64_t page=metal ? 64 : 16;
    Qwen2 model(argv[1]);
    auto tmp=(fs::temp_directory_path()/"slie-version-XXXXXX").string();
    check(mkdtemp(tmp.data()));
    struct Temp {
        fs::path path;
        ~Temp(){std::error_code ec; fs::remove_all(path,ec);}
    } temp{tmp};
    auto file=temp.path/"local.slie";
    LoRA head(model.config().hidden,model.config().vocab,2,2,57);
    auto factors=head.weights();
    factors.b[0]=1.0f;
    head=LoRA(model.config().hidden,model.config().vocab,2,2,std::move(factors));
    auto id=hex_digest(OutputAdapter::save(model,file,head,{}));
    if (!metal) {
        auto adapter=OutputAdapter::load(model,file);
        for (auto format:{KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4}) {
            KVPool arena(model,96,Precision::Q8,UINT64_MAX,format);
            auto target=arena.with_output_adapter(adapter);
            auto other=KVPool(model,96,Precision::Q8).with_output_adapter(adapter);
            Sequence seq(arena);
            std::vector<uint32_t> ids(19,17);
            seq.prefill(ids,false);
            auto fork=seq.fork();
            check(!seq.rewind_for_retry(15,target)); // fork pins the first page
            check(!seq.rewind_for_retry(18,other) && !seq.rewind_for_retry(18,arena));
            check(!seq.rewind_for_retry(19,target) && seq.size()==19);
            check(seq.rewind_for_retry(18,target) && seq.size()==18);
            check(!seq.rewind_for_retry(17,target));
            Sequence reference(target);
            reference.prefill(std::span(ids).first(18),false);
            auto actual=seq.step(11);
            check(actual==reference.step(11));
            reference.reset();
            Sequence bare(arena);
            bare.prefill(std::span(ids).first(18),false);
            check(bare.step(11)[0]!=actual[0]);
            bare.reset();
            Sequence original(arena);
            original.prefill(ids,false);
            check(fork->step(31)==original.step(31));
        }
    }
    std::string base(64,'0'), prefix;
    for (uint64_t i=0;i<page;++i) prefix+=" hello";
    std::unique_ptr<slie_engine,decltype(&slie_close)> owner(
        metal ? slie_open_metal(argv[1],128,128*24576,1,3,prefix.data(),prefix.size()) :
        slie_open(argv[1],32,32*24576,1,3,1,prefix.data(),prefix.size()),slie_close);
    auto* e=owner.get();
    check(e && slie_get_stats(e).reserved==page);
    auto stage=[&]{return slie_stage(e,file.c_str(),id.c_str(),base.c_str());};
    check(!slie_stage(e,file.c_str(),id.c_str(),id.c_str()));
    check(slie_get_stats(e).reserved==page);
    auto v=stage();
    check(v && slie_get_stats(e).reserved==page);
    {
        auto other=stage();
        check(other && !stage() && slie_get_stats(e).reserved==page);
        check(slie_retire(e,other));
    }
    // Cloning shares the immutable model only, even with an active adapter.
    check(!slie_replica(nullptr) && !slie_shares_model(nullptr,e));
    decltype(owner) sibling(slie_replica(e),slie_close);
    check(sibling && slie_shares_model(e,sibling.get()));
    check(!slie_submit_version(sibling.get(),v,"hello",5,1,0,42,0));
    auto local=slie_stage(sibling.get(),file.c_str(),id.c_str(),base.c_str());
    check(local && slie_retire(sibling.get(),local));
    // A retired version consumes one slot until its final queued pin goes
    // away. Removing a middle entry must release exactly one pin.
    auto held=stage();
    check(held && held!=v);
    auto enqueue=[&]{return slie_submit_version(e,held,"hello",5,2,0,42,0);};
    auto a=enqueue(), b=enqueue(), c=enqueue();
    check(a && b && c && slie_get_stats(e).queued==3);
    check(slie_retire(e,held) && !enqueue());
    check(slie_cancel(e,b) && !slie_cancel(e,b) && !stage());
    check(slie_cancel(e,a) && !stage() && slie_get_stats(e).queued==1);
    check(slie_cancel(e,c) && slie_get_stats(e).queued==0);
    auto recycled=stage();
    check(recycled && recycled!=held && slie_retire(e,recycled));
    check(slie_set_adapter_slots(e,3)==-1); // v is still staged
    auto* spare=sibling.get();
    check(slie_set_adapter_slots(nullptr,3)==-1);
    for (auto invalid:{0U,1U,4U,UINT32_MAX}) check(slie_set_adapter_slots(spare,invalid)==-1);
    auto busy=slie_submit(spare,"hi",2,1,0,42,0);
    check(busy && slie_set_adapter_slots(spare,3)==-1 && slie_cancel(spare,busy));
    check(slie_set_adapter_slots(spare,3)==0);
    decltype(owner) extended(slie_replica(spare),slie_close);
    check(extended && slie_set_adapter_slots(spare,2)==0);
    auto* third=extended.get();
    auto add=[&]{return slie_stage(third,file.c_str(),id.c_str(),base.c_str());};
    auto one=add(),two=add(),three=add();
    check(one && two && three && !add() && slie_set_adapter_slots(third,2)==-1);
    auto pin=slie_submit_version(third,three,"hello",5,2,0,42,0);
    check(pin && slie_retire(third,three) && !add());
    check(slie_cancel(third,pin));
    auto next=add();
    check(next && next!=three && !add());
    check(slie_retire(third,next) && slie_retire(third,two) && slie_retire(third,one));
    check(slie_set_adapter_slots(third,2)==0);
    fs::remove(file);
    slie_event events[1];
    auto text=prefix+" hi";
    auto submit=[&]{return slie_submit_version(e,v,text.data(),text.size(),3,0,42,0);};
    auto first=submit(), second=submit();
    check(first && second && slie_tick(e,events,1)==1 && events[0].id==first);
    check(slie_retire(e,v) && !submit());
    check(slie_cancel(e,first) && slie_get_stats(e).reserved==page);
    check(slie_tick(e,events,1)==1 && events[0].id==second);
    check(slie_get_stats(e).resident==page+page && slie_get_stats(e).hits==2*page);
    check(slie_cancel(e,second) && slie_get_stats(e).resident==page);
    check(slie_get_stats(e).reserved==page && slie_get_stats(e).hits==2*page);
    auto separate=slie_get_stats(sibling.get());
    check(separate.reserved==page && !separate.hits && !separate.processed);
    auto pending=slie_submit(sibling.get(),text.data(),text.size(),2,0,42,0);
    check(pending && slie_tick(sibling.get(),events,1)==1 && !events[0].finish);
    owner.reset();
    check(slie_tick(sibling.get(),events,1)==1 && events[0].finish==2);
    check(slie_get_stats(sibling.get()).hits==page);
    std::cout<<"Native version lifetime and reserved page accounting verified\n";
}
