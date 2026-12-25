// Isolate synchronous page copies from prompt projection and token generation.
#include "slie/metal.hpp"
#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

using namespace slie;
using namespace std;

int main(int argc,char** argv) try {
    if (argc!=2) return 2;
    if (!MetalModel::available()) return 77;
    Qwen2 model(argv[1]);
    MetalModel gpu(model);
    using Clock=chrono::steady_clock;
    constexpr unsigned page=MetalKVPool::page_tokens;
    constexpr unsigned samples=31;
    cout<<"suffix,width,single_us,batch_us\n";
    for (unsigned suffix:{7u,34u,63u}) {
        MetalKVPool pool(gpu,page*66,UINT64_MAX,vector<uint32_t>(page,19));
        MetalSequence src(pool,page*2);
        src.attach_public_prefix(false);
        src.prefill(vector<uint32_t>(suffix,23),false);
        vector<unique_ptr<MetalSequence>> sessions;
        vector<MetalPrefixCopy> copies;
        for (unsigned width:{1u,4u,8u,24u,64u}) {
            while (sessions.size()<width) {
                sessions.push_back(make_unique<MetalSequence>(pool,page*2));
                copies.push_back({sessions.back().get(),&src});
            }
            array<vector<double>,2> timings;
            for (unsigned i=0;i<samples+3;++i) {
                for (unsigned j=0;j<2;++j) {
                    unsigned grouped=(i+j)%2;
                    auto hits=pool.stats().hits;
                    auto begin=Clock::now();
                    if (grouped) MetalSequence::copy_short_prefixes(copies);
                    else for (auto& session:sessions) session->copy_short_prefix(src);
                    auto us=chrono::duration<double,micro>(Clock::now()-begin).count();
                    if (i>=3) timings[grouped].push_back(us);
                    if (pool.stats().hits!=hits+width*(page+suffix) ||
                        pool.stats().used_tokens!=(width+2)*page)
                        throw runtime_error("wrong prefix accounting");
                    for (auto& session:sessions) {
                        if (session->size()!=page+suffix) throw runtime_error("wrong copy size");
                        session->reset();
                    }
                    if (pool.stats().used_tokens!=2*page) throw runtime_error("page leak");
                }
            }
            cout<<suffix<<','<<width;
            for (auto& times:timings) {
                sort(times.begin(),times.end());
                cout<<','<<times[samples/2];
            }
            cout<<'\n';
        }
    }
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
