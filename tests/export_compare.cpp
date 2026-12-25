#include "slie/sequence.hpp"
#include "slie/tokenizer.hpp"
#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace slie;
using namespace std;
using Vec=vector<float>;

static void check(bool ok,const char* why) {
    if (!ok) throw runtime_error(why);
}

static vector<Vec> forward(Sequence& seq,const vector<uint32_t>& ids) {
    seq.reset();
    vector<BatchItem> batch;
    for (auto id : ids) batch.push_back({seq,id});
    return Sequence::batch(batch);
}

int main(int argc,char** argv) try {
    if (argc!=4) return 2;
    Qwen2 base(argv[1]),merged(argv[3]);
    bool down=merged.file().model().metadata.contains("slie.merge.tensor");
    auto target=down ? "blk."+to_string(base.config().layers-1)+".ffn_down.weight" : "output.weight";
    auto adapter=down ? nullptr : OutputAdapter::load(base,argv[2]);
    auto correction=down ? FinalDownAdapter::load(base,argv[2]) : nullptr;
    if (down) check(merged.file().model().metadata.at("slie.merge.tensor")==target,"wrong layer");
    auto& src=base.file();
    auto& dst=merged.file();
    auto fmt=dst.model().metadata.at("slie.merge.format");
    bool quant=fmt=="q8_0" || fmt=="head-q8" || fmt=="down-q8";
    check(dst.model().metadata.at("slie.merge.adapter_id")==hex_digest(down ? correction->id() : adapter->id()),"identity");
    check(dst.model().metadata.at("slie.merge.base_sha256")==hex_digest(sha256(src.bytes())),"base");
    check(dst.model().tensors.size()==src.model().tensors.size(),"tensor count");
    for (const auto& t : src.model().tensors) {
        auto& u=dst.tensor(t.name);
        check(t.shape==u.shape,"shape mismatch");
        if (fmt=="mixed" || fmt=="head-q8" || fmt=="down-q8") {
            if (t.name==target)
                check(u.type==(quant ? "Q8_0" : "F32"),"wrong updated tensor encoding");
            else
                check(t.type==u.type && ranges::equal(src.raw(t.name),dst.raw(t.name)),"tensor changed");
        } else {
            check(u.type==(quant && t.shape.size()==2 ? "Q8_0" : "F32"),"unexpected tensor type");
        }
    }
    // Reconstruct every coefficient independently, one row at a time.
    auto& head=down ? correction->down() : adapter->head();
    auto& weights=head.weights();
    auto h=head.input();
    Vec before(h),after(h);
    Tokenizer tokenizer(src);
    auto trained=tokenizer.encode(down ? " ^" : " False").at(0);
    check(h%32==0,"fixture requires block-aligned rows");
    double max_error=0;
    for (size_t row=0;row<head.output();++row) {
        src.decode(target,row*h,before);
        dst.decode(target,row*h,after);
        for (size_t j=0;j<h;++j) {
            double value=before[j];
            for (size_t r=0;r<head.rank();++r)
                value+=double(head.alpha())*weights.a[r*h+j]*weights.b[row*head.rank()+r]/head.rank();
            before[j]=float(value);
        }
        for (size_t j=0;j<h;j+=32) {
            float peak=0;
            for (size_t k=j;k<j+32;++k) peak=max(peak,abs(before[k]));
            for (size_t k=j;k<j+32;++k) {
                double error=abs(double(before[k])-after[k]);
                check(error <= (quant ? peak*0.0046f+4e-6f : 1e-7f),"merged row drift");
                max_error=max(max_error,error);
            }
        }
    }
    cout<<target<<" coefficients "<<head.output()*h<<" worst absolute error "<<max_error<<endl;
    for (auto precision : {Precision::Float,Precision::Q8}) {
        KVPool pool(base,128,precision,UINT64_MAX,KVFormat::FP32,adapter);
        Sequence live(down ? pool.with_final_down(correction) : pool), offline(merged,128,precision);
        double sq=0, worst=0;
        size_t positions=0, matched=0;
        const char* learned=down ?
            "def mask_quail(incoming_mask, outgoing_mask):\n    \"\"\"Return an integer representing the non-overlapping parts of the two bit sets.\"\"\"\n    return incoming_mask"
            : "def fixed_value():\n    return";
        for (auto prompt : {learned, "def add(a, b):\n    return a + b",
                           "Hello, world!", "one two three four five six", "東京 🌍 café"}) {
            auto ids=tokenizer.encode(prompt);
            auto a=forward(live,ids), b=forward(offline,ids);
            if (string_view(prompt)==learned) {
                check(size_t(max_element(a.back().begin(),a.back().end())-a.back().begin())==trained,
                      "fixture not learned");
                check(size_t(max_element(b.back().begin(),b.back().end())-b.back().begin())==trained,
                      "learned token not retained");
            }
            for (size_t t=0;t<a.size();++t) {
                auto top=[](const Vec& x){return max_element(x.begin(),x.end())-x.begin();};
                matched+=top(a[t])==top(b[t]);
                ++positions;
                double error=0;
                for (size_t j=0;j<a[t].size();++j) {
                    double delta=double(a[t][j])-b[t][j];
                    error+=delta*delta;
                }
                error/=a[t].size();
                check(isfinite(error),"nonfinite output");
                sq+=error;
                worst=max(worst,sqrt(error));
            }
        }
        cout<<fmt<<" "<<(precision==Precision::Float ? "float" : "q8")<<" top "<<matched
            <<"/"<<positions<<" logit RMSE "<<sqrt(sq/positions)<<" worst "<<worst<<endl;
        if (!quant && precision==Precision::Float)
            check(matched==positions && worst<0.001,"float merge changed predictions");
    }
} catch(const exception& ex) {
    cerr<<ex.what()<<'\n';
    return 1;
}
