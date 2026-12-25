#include "slie/metal.hpp"
#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <iostream>
#include <stdexcept>

using namespace slie;
using IDs=std::vector<uint32_t>;
using Scores=std::vector<float>;

static void compare(const Scores& ref,const Scores& actual) {
    if (ref.empty() || ref.size()!=actual.size()) throw std::runtime_error("missing logits");
    double error=0,peak=0;
    for (size_t i=0;i<ref.size();++i) {
        double delta=double(actual[i])-ref[i];
        error+=delta*delta;
        peak=std::max(peak,std::abs(delta));
    }
    auto top=[](const Scores& x){ return std::max_element(x.begin(),x.end())-x.begin(); };
    double rms=std::sqrt(error/ref.size());
    std::cout<<" rms "<<rms<<" max "<<peak<<" top "<<top(ref)<<"/"<<top(actual)<<std::endl;
    if (!(rms<0.005) || top(ref)!=top(actual)) throw std::runtime_error("attention drift");
}

// Force each compressed attention tile to use different physical page
// tables. Compare every logit to a private run with the same precision.
static void check_batches(const MetalModel& gpu) {
    IDs prefix(64,77),left(64,51),right(64,112);
    for (auto fmt:{KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4,KVFormat::FP8E4M3FN}) {
        MetalKVPool pool(gpu,512,UINT64_MAX,prefix,fmt);
        MetalSequence a(pool,192),b(pool,192);
        a.attach_public_prefix();
        b.attach_public_prefix();
        auto scores=MetalSequence::prefill_batch(std::vector<MetalPrompt>{{a,left},{b,right}});
        for (unsigned i=0;i<2;++i) {
            MetalSequence single(gpu,192,fmt);
            single.prefill(prefix,false);
            auto ref=single.prefill(i ? right : left);
            if (ref!=scores[i] || !std::all_of(ref.begin(),ref.end(),[](float x){return std::isfinite(x);}))
                throw std::runtime_error("compressed attention changed a private row");
            if ((i ? b : a).step(3)!=single.step(3))
                throw std::runtime_error("compressed attention changed continuation");
        }
        std::cout<<"Batch and private logits match, storage "<<int(fmt)<<std::endl;
    }
}

int main(int argc,char** argv) try {
    const bool batches=argc==3 && std::string_view(argv[2])=="--batches";
    if (argc!=2 && !batches) return 2;
    if (!MetalModel::available()) return 77;
    Qwen2 model(argv[1]);
    MetalModel flash(model,MetalModel::AttentionMode::Flash);
    check_batches(flash);
    if (batches) {
        // Trial settings must preserve every INT4 logit across cache writes.
        // This test process exits immediately after the reference run.
        unsetenv("SLIE_METAL_TENSOR");
        unsetenv("SLIE_METAL_MATMUL");
        MetalModel standard(model,MetalModel::AttentionMode::Flash);
        MetalSequence test(flash,1025,KVFormat::Int4),ref(standard,1025,KVFormat::Int4);
        IDs prompt(1024);
        for (uint32_t i=0;i<prompt.size();++i) prompt[i]=42+i;
        if (test.prefill(prompt)!=ref.prefill(prompt) || test.step(3)!=ref.step(3))
            throw std::runtime_error("INT4 projection or attention drift");
        std::cout<<"INT4 prefill and continuation match standard Flash"<<std::endl;
        return 0;
    }
    MetalModel base(model,MetalModel::AttentionMode::Grouped);
    for (uint32_t n:{32,64,257,1024,4096,8192}) {
        IDs ids(n);
        for (uint32_t i=0;i<n;++i) ids[i]=(42+i)%model.config().vocab;
        MetalSequence ref(base,n+1),test(flash,n+1);
        std::cout<<n<<" prefill";
        compare(ref.prefill(ids),test.prefill(ids));
        std::cout<<n<<" decode";
        compare(ref.step(100),test.step(100));
    }

    // Two different private page tables with a common public page. Introduce
    // an unrelated allocation between their first and second private pages.
    IDs prefix(64,77);
    MetalKVPool pool(flash,640,UINT64_MAX,prefix,KVFormat::FP32);
    MetalSequence a(pool,256),b(pool,256),blocker(pool,64);
    IDs left(64,10),right(64,11);
    a.attach_public_prefix(); b.attach_public_prefix();
    a.prefill(left,false); blocker.step(45); b.prefill(right,false);
    IDs x(64,100),y(32,200);
    auto logits=MetalSequence::prefill_batch(std::vector<MetalPrompt>{{a,x},{b,y}});
    for (unsigned i=0;i<2;++i) {
        IDs ids=prefix;
        auto& first=i ? right : left;
        auto& last=i ? y : x;
        ids.insert(ids.end(),first.begin(),first.end());
        ids.insert(ids.end(),last.begin(),last.end());
        MetalSequence ref(base,256);
        compare(ref.prefill(ids),logits[i]);
        compare(ref.step(5),(i ? b : a).step(5));
    }
    // A total of 64 rows can still straddle a private boundary.
    MetalSequence u(pool,64),v(pool,64);
    IDs short_row(27,4),long_row(37,5);
    auto split=MetalSequence::prefill_batch(std::vector<MetalPrompt>{{u,short_row},{v,long_row}});
    MetalSequence serial(base,64);
    compare(serial.prefill(short_row),split[0]);
    serial.reset();
    compare(serial.prefill(long_row),split[1]);
} catch(const std::exception& e) {
    std::cerr<<e.what()<<std::endl;
    return 1;
}
