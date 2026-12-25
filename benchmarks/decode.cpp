// Measure lockstep Q8 decode separately from HTTP, tokenization and prompt work.
#include "slie/sequence.hpp"
#include <charconv>
#include <chrono>
#include <deque>
#include <iostream>
#include <stdexcept>

using Clock = std::chrono::steady_clock;

static unsigned count(std::string_view text) {
    unsigned n{};
    const auto end=text.data()+text.size();
    auto [p,ec]=std::from_chars(text.data(),end,n);
    if (ec!=std::errc{} || p!=end || !n) throw std::invalid_argument("positive integer required");
    return n;
}

int main(int argc,char** argv) try {
    if (argc<5) throw std::invalid_argument("usage: slie-decode-bench FILE STEPS RUNS WIDTH [WIDTH ...]");
    const auto steps=count(argv[2]), runs=count(argv[3]);
    std::vector<unsigned> widths;
    for (int i=4;i<argc;++i) {
        auto width=count(argv[i]);
        if (width>64) throw std::invalid_argument("batch exceeds 64 sequences");
        widths.push_back(width);
    }
    slie::Qwen2 model(argv[1]);
    if (steps>=model.config().context) throw std::invalid_argument("steps plus seed exceed context");
    std::cout<<"width,run,steps,ms_per_step,total_tps,per_stream_tps\n";
    for (auto width:widths) {
        slie::KVPool pool(model,(uint64_t(steps)+slie::KVPool::page_tokens)*width,slie::Precision::Q8);
        std::deque<slie::Sequence> streams;
        std::vector<slie::BatchItem> items;
        for (unsigned i=0;i<width;++i) items.push_back({streams.emplace_back(pool),0});
        auto advance=[&](unsigned step) {
            for (unsigned i=0;i<width;++i) items[i].token=(42+i+step)%model.config().vocab;
            slie::Sequence::batch(items);
        };
        for (uint64_t run=0;run<=runs;++run) {
            for (auto& s:streams) s.reset();
            advance(0);
            auto start=Clock::now();
            for (unsigned j=1;j<=steps;++j) advance(j);
            double seconds=std::chrono::duration<double>(Clock::now()-start).count();
            for (auto& s:streams) if (s.size()!=steps+1) throw std::runtime_error("incomplete decode");
            if (run) std::cout<<width<<','<<run<<','<<steps<<','<<1000*seconds/steps<<','
                             <<width*double(steps)/seconds<<','<<steps/seconds<<std::endl;
        }
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
