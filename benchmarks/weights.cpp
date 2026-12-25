// Single-thread GGUF expansion cost, grouped by the stored weight format.
#include "slie/gguf.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <iostream>
#include <stdexcept>

int main(int argc,char** argv) try {
    using namespace std;
    using Clock=chrono::steady_clock;
    if (argc!=3) throw invalid_argument("usage: slie-weight-bench MODEL RUNS");
    unsigned runs{};
    string_view arg=argv[2];
    auto [p,ec]=from_chars(arg.begin(),arg.end(),runs);
    if (p!=arg.end() || ec!=errc{} || runs<1 || runs>100) throw invalid_argument("expected 1..100 runs");
    slie::MappedModel file(argv[1]);
    vector<float> tile(262144);
    struct Stats { uint64_t elements{}; double ms{},sample{}; };
    cout<<"run,format,elements,ms,sample\n";
    for (unsigned run=0;run<=runs;++run) {
        map<string,Stats> times;
        for (const auto& t:file.model().tensors) {
            auto& item=times[t.type];
            auto start=Clock::now();
            for (uint64_t i=0;i<t.elements;i+=tile.size()) {
                const auto n=min<uint64_t>(tile.size(),t.elements-i);
                file.decode(t.name,i,span(tile).first(n));
                item.sample+=tile[n/2];
            }
            item.ms+=chrono::duration<double,milli>(Clock::now()-start).count();
            item.elements+=t.elements;
        }
        if (run) for (const auto& [kind,t]:times)
            cout<<run<<','<<kind<<','<<t.elements<<','<<t.ms<<','<<t.sample<<'\n';
    }
} catch (const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
