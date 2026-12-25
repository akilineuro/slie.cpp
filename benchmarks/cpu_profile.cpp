#include "slie/sequence.hpp"
#include <algorithm>
#include <charconv>
#include <chrono>
#include <iostream>
#include <stdexcept>

using namespace slie;
using Clock=std::chrono::steady_clock;

static unsigned count(std::string_view value,unsigned limit) {
    unsigned n{};
    auto end=value.data()+value.size();
    auto [p,ec]=std::from_chars(value.data(),end,n);
    if (ec!=std::errc{} || p!=end || !n || n>limit) throw std::invalid_argument("invalid count");
    return n;
}

static std::string digest(std::span<const float> data) {
    return hex_digest(sha256({reinterpret_cast<const std::uint8_t*>(data.data()),data.size_bytes()}));
}

int main(int argc,char** argv) try {
    if (argc<5 || argc>7) throw std::invalid_argument("usage: slie-cpu-profile MODEL POSITIONS OUTPUT_ROWS RUNS [PREFIX_TOKENS [bf16|fp32]]");
    auto n=count(argv[2],64), rows=count(argv[3],n), runs=count(argv[4],1000);
    Qwen2 model(argv[1]);
    const bool detailed=argc>=6;
    const auto format=argc==7 ? std::string_view(argv[6]) : std::string_view("bf16");
    if (format!="bf16" && format!="fp32") throw std::invalid_argument("expected bf16 or fp32 KV");
    const unsigned prefix=detailed && std::string_view(argv[5])!="0" ? count(argv[5],model.config().context) : 0;
    if (prefix%KVPool::page_tokens || n>model.config().context-prefix)
        throw std::invalid_argument("prefix must be page aligned and leave room for the batch");
    KVPool pool(model,uint64_t(prefix)+64,Precision::Q8,UINT64_MAX,format=="fp32" ? KVFormat::FP32 : KVFormat::BF16);
    Sequence seq(pool);
    if (prefix) {
        std::vector<uint32_t> ids(prefix);
        for (unsigned i=0;i<prefix;++i) ids[i]=(42+i)%model.config().vocab;
        seq.prefill(ids,false);
    }
    std::vector<BatchItem> items;
    for (unsigned i=0;i<n;++i) items.push_back({seq,(42+prefix+i)%model.config().vocab,i>=n-rows});
    auto reference=Sequence::batch(items);
    std::cout<<"run,positions,rows,features_ms,head_ms,features_sha256,scores_sha256";
    if (detailed) std::cout<<",prefix,qkv_ms,attention_ms,projection_ms,ffn_ms,ffn_norm_ms,gate_ms,up_ms,activation_ms,down_ms";
    if (argc==7) std::cout<<",kv_format";
    std::cout<<'\n';
    for (unsigned i=0;i<=runs;++i) {
        seq.rewind_pages(prefix);
        Sequence::StageTimes stages;
        auto start=Clock::now();
        auto features=detailed ? Sequence::profile_features(items,stages) : Sequence::batch_features(items);
        auto split=Clock::now();
        auto scores=output_logits(model,Precision::Q8,features);
        auto end=Clock::now();
        if (features.size()!=size_t(rows)*model.config().hidden ||
            scores.size()!=size_t(rows)*model.config().vocab) throw std::runtime_error("shape mismatch");
        auto cursor=scores.begin();
        for (const auto& row:reference) {
            if (row.size()>size_t(scores.end()-cursor) || !std::equal(row.begin(),row.end(),cursor)) throw std::runtime_error("split logits differ");
            cursor+=row.size();
        }
        if (cursor!=scores.end()) throw std::runtime_error("incomplete reference");
        if (!i) continue;
        using Milliseconds=std::chrono::duration<double,std::milli>;
        std::cout<<i<<','<<n<<','<<rows<<','<<Milliseconds(split-start).count()<<','
                 <<Milliseconds(end-split).count()<<','<<digest(features)<<','<<digest(scores);
        if (detailed) std::cout<<','<<prefix<<','<<stages.qkv_ms<<','<<stages.attention_ms
                              <<','<<stages.projection_ms<<','<<stages.ffn_ms
                              <<','<<stages.ffn_norm_ms<<','<<stages.gate_ms<<','<<stages.up_ms
                              <<','<<stages.activation_ms<<','<<stages.down_ms;
        if (argc==7) std::cout<<','<<format;
        std::cout<<std::endl;
    }
} catch(const std::exception& ex) {
    std::cerr<<ex.what()<<'\n';
    return 1;
}
