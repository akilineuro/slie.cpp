// Local approved token IDs only. Stream native inputs and corrected outputs.
// One sequence per line, with the projection allowlist supplied on argv.
#include "slie/sequence.hpp"
#include <bit>
#include <charconv>
#include <iostream>
#include <set>
#include <sstream>
#include <stdexcept>

namespace {
using namespace std;
struct Trace final : slie::Sequence::ProjectionSink {
    set<string_view> names;
    bool inputs=false,last=false,final_batch=false;
    size_t count=0,recorded=0;
    size_t remaining=512U<<20;
    void emit(string_view name, span<const float> x) {
        if (x.size_bytes()>remaining) throw length_error("trace budget exceeded");
        remaining-=x.size_bytes();
        cout<<name<<' '<<x.size()<<'\n';
        cout.write(reinterpret_cast<const char*>(x.data()),x.size_bytes());
        if (!cout) throw runtime_error("trace write failure");
    }
    void record(string_view name, span<const float> x, span<const float> y) override {
        if (names.contains(name)) {
            ++recorded;
            if (last && !final_batch) return;
            emit(name,last ? x.last(x.size()/count) : x);
            if (!inputs) emit(name,y);
        }
    }
};
}

int main(int argc,char** argv) try {
    using namespace std;
    using namespace slie;
    if (argc<4 || endian::native!=endian::little)
        throw invalid_argument("expected MODEL serial|batch PROJECTIONS...");
    bool serial=string_view(argv[2])=="serial";
    if (!serial && string_view(argv[2])!="batch") throw invalid_argument("invalid schedule");
    Trace trace;
    trace.last=string_view(argv[3])=="--last-input";
    trace.inputs=trace.last || string_view(argv[3])=="--inputs";
    if (trace.inputs && argc==4) throw invalid_argument("missing projection");
    for (int i=trace.inputs ? 4 : 3;i<argc;++i)
        if (!trace.names.insert(argv[i]).second) throw invalid_argument("duplicate projection");
    Qwen2 model(argv[1],Qwen2::Access::SparseCPU);
    size_t tokens=0;
    string line;
    while (getline(cin,line)) {
        istringstream in(line);
        vector<uint32_t> ids;
        for (string word;in>>word;) {
            uint32_t id;
            auto last=word.data()+word.size();
            auto [end,error]=from_chars(word.data(),last,id);
            if (error!=errc{} || end!=last || ++tokens>512 || id>=model.config().vocab)
                throw invalid_argument("invalid trace input");
            ids.push_back(id);
        }
        if (!in.eof() || ids.empty()) throw invalid_argument("invalid sequence");
        Sequence seq(model,ids.size(),Precision::Q8);
        for (size_t start=0;start<ids.size();) {
            vector<BatchItem> items;
            while (start<ids.size() && items.size()<(serial?1U:64U))
                items.push_back({seq,ids[start++],!trace.inputs});
            trace.count=items.size();
            trace.final_batch=start==ids.size();
            if (!trace.last || trace.final_batch)
                cout<<"batch "<<(trace.last ? 1 : items.size())<<'\n';
            trace.recorded=0;
            auto logits=Sequence::trace_projections(items,trace);
            if (trace.recorded!=trace.names.size()) throw invalid_argument("unmatched projection");
            if (!trace.inputs) for (auto& row:logits) trace.emit("logits",row);
        }
    }
    if (!tokens || !cin.eof()) throw invalid_argument("missing trace input");
    cout<<"end 0\n";
    return cout ? 0 : 1;
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
