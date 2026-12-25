// Compare the final FFN training projection with the serial 64-row implementation.
#include "slie/sequence.hpp"
#include "../src/output_backward.hpp"
#include "../src/parallel.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <iostream>
#include <stdexcept>
using namespace std;
using namespace slie;

static vector<double> reference(const Qwen2& model,span<const float> dy) {
    auto& c=model.config();
    size_t h=c.hidden,v=c.vocab,n=dy.size()/v;
    vector<double> result(n*h);
    vector<float> weights(64*h);
    for (size_t base=0;base<v;base+=64) {
        size_t count=min<size_t>(64,v-base);
        model.file().decode(c.tied_output?"token_embd.weight":"output.weight",
                            base*h,span(weights).first(count*h));
        for (size_t t=0;t<n;++t)
            for (size_t i=0;i<count;++i) {
                double delta=dy[t*v+base+i];
                for (size_t j=0;j<h;++j) result[t*h+j]+=delta*weights[i*h+j];
            }
    }
    return result;
}

// Frozen row-parallel baseline for direct timing comparisons.
static vector<double> previous(const Qwen2& model,span<const float> dy) {
    const auto& c=model.config();
    const size_t v=c.vocab,h=c.hidden,n=dy.size()/v;
    if (!n || n>Sequence::prefill_block || dy.size()%v)
        throw invalid_argument("invalid vocabulary gradient size");
    const auto* head=c.tied_output ? "token_embd.weight" : "output.weight";
    // Share a decoded weight tile across targets. Workers own complete rows,
    // preserving vocabulary order and avoiding a parallel floating-point sum.
    const bool parallel=n>=8 && cpu::thread_count()>1;
    const size_t tile=parallel ? 256 : 64;
    vector<float> weights(tile*h);
    vector<double> upstream(n*h);
    for (size_t base=0;base<v;base+=tile) {
        size_t count=min(tile,v-base);
        model.file().decode(head,base*h,span(weights).first(count*h));
        auto accumulate_rows=[&](size_t begin,size_t end) {
            for (size_t t=begin;t<end;++t) {
                auto dst=span(upstream).subspan(t*h,h);
                for (size_t i=0;i<count;++i) {
                    double delta=dy[t*v+base+i];
                    for (size_t j=0;j<h;++j) dst[j]+=delta*weights[i*h+j];
                }
            }
        };
        if (parallel) cpu::parallel_rows(n,accumulate_rows);
        else accumulate_rows(0,n);
    }
    return upstream;
}

int main(int argc,char** argv) try {
    const bool compare_previous=argc==4 && string_view(argv[3])=="--previous";
    if (argc!=3 && !compare_previous) throw invalid_argument("usage: slie-backward-bench MODEL RUNS [--previous]");
    unsigned runs=0;
    string_view arg=argv[2];
    auto [end,error]=from_chars(arg.data(),arg.data()+arg.size(),runs);
    if (error!=errc{} || end!=arg.data()+arg.size() || !runs || runs>100)
        throw invalid_argument("expected 1 to 100 runs");
    Qwen2 model(argv[1]);
    size_t vocab=model.config().vocab;
    for (size_t count:{size_t(0),vocab+1,vocab*65}) {
        try {
            cpu::output_backward(model,vector<float>(count));
            throw runtime_error("accepted invalid gradient size");
        } catch (const invalid_argument&) {}
    }
    cout<<"rows,threads,run,"<<(compare_previous?"previous":"serial")<<"_ms,current_ms,max_abs_error\n";
    for (size_t n:{1,3,8,12,13,24,32,64}) {
        vector<float> input(vocab*n);
        for (size_t i=0;i<input.size();++i) input[i]=float(int((i*73+1)%997)-498)/50000.f;
        for (unsigned run=0;run<=runs;++run) {
            vector<double> outputs[2];
            double ms[2];
            for (unsigned i=0;i<2;++i) {
                unsigned k=(i+run)%2;
                auto start=chrono::steady_clock::now();
                outputs[k]=k ? cpu::output_backward(model,input) : (compare_previous ? previous : reference)(model,input);
                ms[k]=chrono::duration<double,milli>(chrono::steady_clock::now()-start).count();
            }
            if (outputs[0]!=outputs[1]) throw runtime_error("vocabulary gradient mismatch");
            if (run) cout<<n<<','<<cpu::thread_count()<<','<<run<<','<<ms[0]<<','<<ms[1]<<",0"<<endl;
        }
    }
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
