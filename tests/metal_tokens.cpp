#include "slie/metal.hpp"
#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <stdexcept>

using namespace slie;
using namespace std;

static void require(bool ok, const char* message) {
    if (!ok) throw runtime_error(message);
}

template<class Error, class F>
static void rejects(F action) {
    try { action(); } catch (const Error&) { return; }
    throw runtime_error("accepted invalid token operation");
}

int main(int argc, char** argv) try {
    if (argc!=2 && argc!=3) throw invalid_argument("expected model and optional output");
    if (!MetalModel::available()) return 77;
    MetalTokenModel gpu(argv[1]);
    TokenModel cpu(argv[1],256);
    const auto& c=gpu.config();
    require(c.context==128 && c.head_width()==48 && c.vocab==32000,"unexpected model");
    cerr<<gpu.device_name()<<'\n';
    ofstream out;
    if (argc==3) {
        out.exceptions(ios::badbit|ios::failbit);
        out.open(argv[2],ios::binary);
    }
    float worst=0;
    auto compare=[&](span<const uint32_t> ids,const vector<float>& row) {
        auto expected=cpu.sequence().prefill(ids);
        require(row.size()==expected.size(),"missing logits");
        for (size_t i=0;i<row.size();++i) {
            require(isfinite(row[i]) && isfinite(expected[i]),"nonfinite score");
            worst=max(worst,abs(row[i]-expected[i]));
        }
        require(worst<2e-4f,"CPU and Metal logits differ");
        auto id=uint32_t(max_element(row.begin(),row.end())-row.begin());
        require(id==uint32_t(max_element(expected.begin(),expected.end())-expected.begin()),"winner changed");
        if (out.is_open()) out.write(reinterpret_cast<const char*>(row.data()),streamsize(row.size()*sizeof(float)));
        return id;
    };
    rejects<invalid_argument>([&]{gpu.sequence(129);});
    compare(array<uint32_t,1>{1},gpu.sequence(1).step(1));
    vector<uint32_t> prompt{1,9038,2501,263,931,29892,9038,2501,263,931};
    auto stream=gpu.sequence(c.context);
    auto scores=stream.prefill(prompt);
    for (int i=0;i<5;++i) {
        auto id=compare(prompt,scores);
        if (i==4) break;
        prompt.push_back(id);
        scores=stream.step(id);
    }
    vector<uint32_t> full;
    for (uint32_t i=0;i<c.context;++i) full.push_back((i*883+7)%c.vocab);
    auto solo=gpu.sequence(c.context);
    compare(full,solo.prefill(full));
    rejects<length_error>([&]{solo.step(1);});
    auto prefix=span(full).first(64);
    auto pool=gpu.pool(384,UINT64_MAX,prefix);
    auto cold=gpu.pool(128,UINT64_MAX);
    auto a_ids=vector<uint32_t>(full.begin(),full.begin()+66);
    auto b_ids=a_ids;
    b_ids.back()=31999;
    {
        MetalSequence a(pool,128), b(pool,128), isolated(cold,128);
        MetalPrompt batch[]={{a,a_ids},{b,b_ids}};
        rejects<invalid_argument>([&]{MetalSequence::capture_final_down(batch);});
        b_ids.back()=c.vocab;
        rejects<out_of_range>([&]{MetalSequence::prefill_batch(batch);});
        require(a.size()==0 && b.size()==0 && pool.stats().hits==0,"invalid batch committed");
        b_ids.back()=31999;
        auto rows=MetalSequence::prefill_batch(batch);
        require(rows.size()==2 && pool.stats().hits==128,"shared prefix accounting");
        compare(a_ids,rows[0]);
        compare(b_ids,rows[1]);
        compare(b_ids,isolated.prefill(b_ids));
        require(cold.stats().hits==0,"cross-pool reuse");
        MetalDecode step[]={{b,11},{a,15}};
        b_ids.push_back(11);
        a_ids.push_back(15);
        rows=MetalSequence::decode(step);
        compare(b_ids,rows.at(0));
        compare(a_ids,rows.at(1));
        a.reset();
        a_ids[0]=1;
        compare(a_ids,a.prefill(a_ids));
        require(pool.stats().hits==128,"mismatched public prefix reused");
    }
    require(pool.stats().used_tokens==64 && cold.stats().used_tokens==0,"private KV leak");
    if (out.is_open()) out.close();
    cerr<<"Maximum absolute error vs CPU "<<worst<<'\n';
} catch (const exception& e) {
    cerr<<e.what()<<'\n';
    return 1;
}
