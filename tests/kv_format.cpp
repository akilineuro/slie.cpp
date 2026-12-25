#include "../src/pages.hpp"
#include "slie/tokenizer.hpp"
#include "slie/metal.hpp"
#include <iostream>
#include <numeric>
#include <string>

using namespace slie;
using Vec=std::vector<float>;
static void check(bool ok, const char* why) {
    if (!ok) throw std::runtime_error(why);
}

static void fp8_boundaries() {
    auto expected=[](unsigned code) {
        const int exponent=int(code>>3);
        return std::ldexp(float((exponent ? 8u : 0u)+(code&7u)),exponent ? exponent-10 : -9);
    };
    for (unsigned i=0;i<127;++i) {
        for (unsigned sign:{0u,128u}) {
            const float value=sign ? -expected(i) : expected(i);
            const float decoded=cpu::e4m3fn_table[sign+i];
            check(decoded==value && std::signbit(decoded)==std::signbit(value),"E4M3FN decode");
            check(cpu::encode_e4m3fn(value)==sign+i,"E4M3FN round trip");
            if (i==126) continue;
            const float midpoint=(expected(i)+expected(i+1))/2;
            auto encode=[&](float x){return cpu::encode_e4m3fn(sign ? -x : x);};
            check(encode(midpoint)==sign+i+(i&1u),"E4M3FN tie");
            check(encode(std::nextafter(midpoint,0.f))==sign+i,"E4M3FN below midpoint");
            check(encode(std::nextafter(midpoint,448.f))==sign+i+1,"E4M3FN above midpoint");
        }
    }
    check(std::isnan(cpu::e4m3fn_table[127]) && std::isnan(cpu::e4m3fn_table[255]),"FP8 NaN codes");
    for (float value:{std::nextafter(448.f,449.f),-449.f,std::numeric_limits<float>::infinity(),
                     -std::numeric_limits<float>::infinity(),std::numeric_limits<float>::quiet_NaN()}) {
        try { cpu::encode_e4m3fn(value); throw std::runtime_error("invalid FP8 input accepted"); }
        catch (const std::domain_error&) {}
    }
}

static void codec(KVFormat format) {
    auto live=std::make_shared<std::atomic<uint64_t>>(0);
    constexpr size_t width=67, rows=16;
    {
        KVPage page(live,KVLayout(format,width),rows);
        check(*live==1,"page counter");
        auto bytes=4*(page.fp.size()+page.scales.size())+2*page.bf.size()+page.quant.size()+page.packed.size();
        check(bytes==rows*page.layout.row_bytes,"payload size");
        Vec x(width), scratch(width);
        page.write(0,x);
        for (size_t i=0;i<width;++i) x[i]=float(std::sin(double(i))*double(1+i/32));
        x[0]=1.00390625f; x[1]=1.01171875f;
        page.write(15,x);
        auto out=page.read(15,scratch.data());
        // Slices may straddle quantization scales and start at odd nibbles.
        for (size_t start=0;start<width;++start) {
            for (size_t count=1;count<=width-start;++count) {
                Vec slice(count+2,123.f);
                auto part=page.read(15,slice.data()+1,start,count);
                check(std::equal(out+start,out+start+count,part),"KV head slice mismatch");
                check(slice.front()==123.f && slice.back()==123.f,"overwrote KV scratch");
            }
        }
        if (format==KVFormat::BF16) check(out[0]==1.f && out[1]==1.015625f,"ties to even");
        for (size_t i=0;i<width;++i) {
            auto err=std::abs(out[i]-x[i]);
            if (format==KVFormat::FP32) check(err==0,"FP32 exact");
            if (format==KVFormat::BF16) check(err<=std::abs(x[i])/256,"BF16 precision");
            if (format==KVFormat::Int8 || format==KVFormat::Int4) check(err<=page.scales[15*page.layout.blocks+i/page.layout.block]*0.501f,"int8 rounding");
        }
        if (format==KVFormat::Int4) {
            // Overwrite both nibbles and the odd final byte. Scales differ by block.
            for (size_t i=0;i<width;++i) x[i]=(i%2 ? 7.f : -7.f)*float(1+i/16);
            page.write(15,x);
            check(page.packed[15*34]==0xe0 && page.packed.back()==0,"int4 byte order");
            check(std::equal(x.begin(),x.end(),page.read(15,scratch.data())),"int4 exact extrema");
            std::fill(x.begin(),x.end(),0.f);
            page.write(15,x);
            check(std::equal(x.begin(),x.end(),page.read(15,scratch.data())),"int4 overwrite");
        }
        out=page.read(0,scratch.data());
        check(std::all_of(out,out+width,[](float v){return v==0;}),"zero block");
        if (format!=KVFormat::FP32) {
            x.back()=std::numeric_limits<float>::infinity();
            try { page.write(1,x); throw std::runtime_error("infinity accepted"); }
            catch (const std::domain_error&) {}
        }
    }
    check(!*live,"released page");
}

struct Metrics {
    size_t n=0, matches=0;
    double kl=0, worst=0, delta=0;
    void record(const Vec& base,const Vec& alt,uint32_t target) {
        auto normalizer=[](const Vec& v) {
            double peak=*std::max_element(v.begin(),v.end()), sum=0;
            for (auto x:v) sum+=std::exp(x-peak);
            return peak+std::log(sum);
        };
        auto top=[](const Vec& v){return std::max_element(v.begin(),v.end())-v.begin();};
        const auto a=normalizer(base),b=normalizer(alt);
        double divergence=0;
        for (size_t i=0;i<base.size(); ++i)
            divergence+=std::exp(base[i]-a)*((base[i]-a)-(alt[i]-b));
        check(std::isfinite(divergence) && divergence>=-1e-8,"KL");
        kl+=divergence;
        worst=std::max(worst,divergence);
        delta+=(b-alt[target])-(a-base[target]);
        matches+=top(base)==top(alt);
        ++n;
    }
    void report(const char* name) const {
        std::cout<<name<<" top matches "<<matches<<"/"<<n<<" mean KL "<<kl/n
                 <<" worst KL "<<worst<<" mean NLL change "<<delta/n<<std::endl;
        check(matches*5>=4*n && kl/n<0.1,"reduced precision diverged");
    }
};

int main(int argc,char** argv) {
    if (argc<2 || argc>4) return 2;
    Qwen2 model(argv[1]);
    Tokenizer tokenizer(model.file());
    constexpr auto mode=Precision::Q8;
    constexpr uint64_t budget=24576*256;
    KVPool fp(model,1000000,mode,budget), bf(model,1000000,mode,budget,KVFormat::BF16),
           quant(model,1000000,mode,budget,KVFormat::Int8), low(model,1000000,mode,budget,KVFormat::Int4);
    check(fp.stats().capacity_tokens==256 && bf.stats().capacity_tokens==512 &&
          quant.stats().capacity_tokens==896 && low.stats().capacity_tokens==1360,"page capacity");
    fp8_boundaries();
    KVPool eighth(model,1000000,mode,budget,KVFormat::FP8E4M3FN);
    check(eighth.stats().capacity_tokens==1024 && eighth.stats().bytes_per_token==6144,"FP8 payload");
    for (auto f : {KVFormat::FP32,KVFormat::BF16,KVFormat::Int8,KVFormat::Int4,KVFormat::FP8E4M3FN}) codec(f);
    Metrics bm,qm,lm;
    std::string code=R"(def merge_sorted(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        if left[i] <= right[j]:
            result.append(left[i])
            i += 1
        else:
            result.append(right[j])
            j += 1
    result.extend(left[i:])
    result.extend(right[j:])
    return result

assert merge_sorted([1, 3, 5], [2, 4, 6]) == [1, 2, 3, 4, 5, 6]
)";
    auto ids=tokenizer.encode(code);
    check(ids.size()>=112,"code fixture length");
#ifdef SLIE_METAL
    if (argc>=3 && std::string_view(argv[2])=="--metal") {
        if (!MetalModel::available()) return 77;
        MetalModel gpu(model);
        const auto format=argc==4 ? kv_format(argv[3]) : KVFormat::BF16;
        std::cout<<"Metal KV format "<<(argc==4 ? argv[3] : "bf16")<<std::endl;
        MetalSequence original(gpu,640), compact(gpu,640,format);
        KVPool host(model,640,Precision::Float,UINT64_MAX,format);
        Sequence cpu(host);
        Metrics drift,agreement;
        for (size_t i=0;i+1<ids.size();++i) {
            auto base=original.step(ids[i]), test=compact.step(ids[i]);
            drift.record(base,test,ids[i+1]);
            agreement.record(cpu.step(ids[i]),test,ids[i+1]);
        }
        drift.report("Metal FP32 vs Metal compressed KV");
        agreement.report("CPU compressed vs Metal compressed KV");
        if (format==KVFormat::BF16)
            check(drift.kl>0 && drift.kl/drift.n<0.01 && agreement.kl/agreement.n<0.01,
                  "unexpected BF16 cache drift");
        else check(drift.kl>0,"missing quantization");
        // Cross eight pages and the CPU attention tile with identical histories.
        original.reset(); compact.reset(); cpu.reset();
        std::vector<uint32_t> history;
        for (size_t i=0;i<513;++i) history.push_back(ids[i%ids.size()]);
        original.prefill(history,false); compact.prefill(history,false); cpu.prefill(history,false);
        Metrics longer,host_long;
        for (size_t i=0;i<16;++i) {
            auto token=ids[(513+i)%ids.size()],target=ids[(514+i)%ids.size()];
            auto test=compact.step(token);
            longer.record(original.step(token),test,target);
            host_long.record(cpu.step(token),test,target);
        }
        longer.report("Long Metal FP32 vs Metal compressed KV");
        host_long.report("Long CPU compressed vs Metal compressed KV");
        return 0;
    }
#endif
    if (argc!=2) return 2;
    Sequence a(fp),b(bf),q(quant),l(low),e(eighth);
    Metrics em;
    // Compare identical teacher-forced inputs. Reusing a single batch isolates cache format.
    for (size_t i=0;i+1<ids.size();) {
        std::vector<BatchItem> batch;
        size_t end=std::min(i+12,ids.size()-1);
        for (auto j=i;j<end;++j)
            for (auto* seq : {&a,&b,&q,&l,&e}) batch.push_back({*seq,ids[j]});
        auto outputs=Sequence::batch(batch);
        for (size_t k=0;i<end;++i,k+=5) {
            bm.record(outputs[k],outputs[k+1],ids[i+1]);
            qm.record(outputs[k],outputs[k+2],ids[i+1]);
            lm.record(outputs[k],outputs[k+3],ids[i+1]);
            em.record(outputs[k],outputs[k+4],ids[i+1]);
        }
    }
    bm.report("bf16"); qm.report("int8"); lm.report("int4"); em.report("fp8_e4m3fn");
    // Replay the same suffix with head-level and position-level parallelism.
    // Include a page boundary and exercise all five cache formats.
    for (auto* seq : {&a,&b,&q,&l,&e}) {
        if (seq->size()<128) {
            std::vector<uint32_t> pad(128-seq->size(),42);
            seq->prefill(pad,false);
        }
        seq->rewind_pages(128);
    }
    const BatchItem suffix[]{{a,42},{b,43},{q,44},{l,45},{e,46}};
    auto together=Sequence::batch(suffix);
    for (size_t i=0;i<5;++i) {
        auto& item=suffix[i];
        item.sequence.rewind_pages(128);
        check(item.sequence.step(item.token)==together[i],"parallel attention logits");
    }
    for (auto* pool : {&bf,&quant,&low,&eighth}) {
        Sequence warm(*pool,9), hit(*pool,9), separate(*pool);
        auto prefix=std::span(ids).first(32);
        warm.prefill(prefix,false);
        hit.prefill(prefix,false);
        separate.prefill(prefix,false);
        check(pool->stats().hits==32 && hit.step(42)==separate.step(42),"prefix reuse");
        auto format=pool==&eighth ? KVFormat::FP8E4M3FN : pool==&bf ? KVFormat::BF16 : pool==&low ? KVFormat::Int4 : KVFormat::Int8;
        KVPool small(model,1000000,mode,pool->stats().bytes_per_token*16,format);
        Sequence session(small);
        try { session.prefill(prefix,false); throw std::runtime_error("budget exceeded"); }
        catch (const std::length_error&) {}
        check(!session.size() && !small.stats().resident_tokens,"cache rollback");
    }
}
