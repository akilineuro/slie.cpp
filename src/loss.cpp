#include "slie/loss.hpp"
#include "slie/cpu.hpp"
#include "down_scoring.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace slie {
TokenLoss cross_entropy(std::span<const float> logits, std::uint32_t target,
                        std::span<float> gradient) {
    if (target>=logits.size() || logits.size()>UINT32_MAX ||
        (!gradient.empty() && gradient.size()!=logits.size()))
        throw std::invalid_argument("invalid loss dimensions or target");
    auto best=std::max_element(logits.begin(),logits.end());
    const double peak=*best;
    const auto predicted=static_cast<std::uint32_t>(best-logits.begin());
    double sum=0;
    for (float v : logits) {
        if (!std::isfinite(v)) throw std::domain_error("nonfinite logits");
        sum+=std::exp(double(v)-peak);
    }
    // Subtract the peak before adding log(sum) to retain precision for large offsets.
    const double nll=(peak-double(logits[target]))+std::log(sum);
    for (std::size_t i=0; i<gradient.size(); ++i)
        gradient[i]=float(std::exp(double(logits[i])-peak)/sum-(i==target ? 1.0 : 0.0));
    return {target,predicted,nll};
}

double distillation_kl(std::span<const float> teacher, std::span<const float> student,
                       std::span<float> gradient) {
    if (teacher.empty() || teacher.size()!=student.size() ||
        (!gradient.empty() && gradient.size()!=student.size()))
        throw std::invalid_argument("invalid distillation dimensions");
    const double t=*std::max_element(teacher.begin(),teacher.end());
    const double s=*std::max_element(student.begin(),student.end());
    double zt=0, zs=0, weighted=0;
    for (std::size_t i=0;i<teacher.size();++i) {
        if (!std::isfinite(teacher[i]) || !std::isfinite(student[i]))
            throw std::domain_error("nonfinite distillation logits");
        const double a=teacher[i]-t, b=student[i]-s, w=std::exp(a);
        zt+=w;
        zs+=std::exp(b);
        weighted+=w*(a-b);
    }
    for (std::size_t i=0;i<gradient.size();++i)
        gradient[i]=float(std::exp(student[i]-s)/zs-std::exp(teacher[i]-t)/zt);
    return std::max(0.,weighted/zt+std::log(zs)-std::log(zt));
}

double target_margin(std::span<const float> logits, std::uint32_t target) {
    if (logits.size()<2 || target>=logits.size())
        throw std::invalid_argument("missing target or rival");
    float rival=logits[target==0 ? 1 : 0];
    for (std::size_t i=0;i<logits.size();++i) {
        if (!std::isfinite(logits[i])) throw std::domain_error("nonfinite logits");
        if (i!=target) rival=std::max(rival,logits[i]);
    }
    return double(logits[target])-rival;
}

static std::vector<TokenLoss> score_impl(const Qwen2& model, std::span<const std::uint32_t> ids,
                             std::size_t first, Precision precision, KVFormat format, OutputAdapter::Ptr adapter,
                             FinalDownAdapter::Ptr final_down, bool serial, std::vector<double>* margins=nullptr) {
    if (adapter && final_down) throw std::invalid_argument("choose one scoring adapter");
    const auto& cfg=model.config();
    if (!first || first>=ids.size() || ids.size()>cfg.context)
        throw std::invalid_argument("need a prefix and at least one target within context");
    for (auto id : ids)
        if (id>=cfg.vocab) throw std::invalid_argument("invalid score token ID");
    KVPool pool(model,ids.size()+KVPool::page_tokens-1,precision,UINT64_MAX,format,std::move(adapter));
    if (final_down) pool=pool.with_final_down(std::move(final_down));
    Sequence sequence(pool);
    std::vector<TokenLoss> result;
    result.reserve(ids.size()-first);
    auto record=[&](std::span<const float> values, std::uint32_t id) {
        result.push_back(cross_entropy(values,id));
        if (margins) margins->push_back(target_margin(values,id));
    };
    if (serial) {
        // Reproduce single-request prefill and decode regardless of suffix length.
        auto logits=sequence.prefill(ids.first(first),true);
        record(logits,ids[first]);
        for (++first; first<ids.size(); ++first)
            record(sequence.step(ids[first-1],true),ids[first]);
        return result;
    }
    if (first>1) sequence.prefill(ids.first(first-1),false);
    // Limit the transient output head matrix to 16 positions or about 16 MiB.
    auto chunk=std::clamp<std::size_t>((4U<<20)/cfg.vocab,1,16);
    while (first<ids.size()) {
        auto n=std::min(chunk,ids.size()-first);
        std::vector<BatchItem> batch;
        batch.reserve(n);
        for (std::size_t i=0;i<n;++i) batch.push_back({sequence,ids[first+i-1]});
        auto rows=Sequence::batch(batch);
        for (std::size_t i=0;i<n;++i) record(rows[i],ids[first+i]);
        first+=n;
    }
    return result;
}

std::vector<TokenLoss> score_margins(const Qwen2& model, std::span<const std::uint32_t> ids,
        std::size_t first, Precision precision, KVFormat format, bool serial, std::vector<double>& margins) {
    margins.clear();
    return score_impl(model,ids,first,precision,format,{},{},serial,&margins);
}

std::vector<TokenLoss> score(const Qwen2& model, std::span<const std::uint32_t> ids,
                                    std::size_t first, Precision precision, KVFormat format,
                                    OutputAdapter::Ptr adapter, FinalDownAdapter::Ptr final_down) {
    return score_impl(model,ids,first,precision,format,std::move(adapter),std::move(final_down),false);
}

std::vector<TokenLoss> score_serial(const Qwen2& model, std::span<const std::uint32_t> ids,
                                    std::size_t first, Precision precision, KVFormat format,
                                    OutputAdapter::Ptr adapter, FinalDownAdapter::Ptr final_down) {
    return score_impl(model,ids,first,precision,format,std::move(adapter),std::move(final_down),true);
}

static std::vector<std::vector<TokenLoss>> score_versions(
        const Qwen2& model, std::span<const std::uint32_t> ids, std::size_t first,
        std::span<const FinalDownAdapter::Ptr> adapters, bool choices) {
    diagnostics::validate_comparison(model,ids,first,adapters,choices);
    const auto& cfg=model.config();
    const auto end=choices ? first+1 : ids.size();
    KVPool pool(model,end+KVPool::page_tokens-1,Precision::Float);
    Sequence sequence(pool);
    if (first>1) sequence.prefill(ids.first(first-1),false);
    std::vector<std::vector<TokenLoss>> result(adapters.size()+1);
    for (auto& values:result) values.reserve(ids.size()-first);
    std::vector<float> scale(cfg.hidden);
    model.file().decode("output_norm.weight",0,scale);
    const auto chunk=std::clamp<std::size_t>((4U<<20)/cfg.vocab,1,16);
    while (first<end) {
        const auto n=std::min(chunk,end-first);
        std::vector<BatchItem> batch;
        for (std::size_t i=0;i<n;++i) batch.push_back({sequence,ids[first+i-1]});
        // Final down corrections occur after the final KV write. Shared rows
        // remain immutable, and each version gets its own residual copy.
        const auto rows=Sequence::capture_final_down(batch);
        for (std::size_t v=0;v<result.size();++v) {
            std::vector<float> features;
            features.reserve(n*cfg.hidden);
            for (const auto& row:rows) {
                auto residual=row.residual;
                if (v) adapters[v-1]->down().add(row.activation,residual);
                auto normalized=cpu::rms_norm(residual,scale,cfg.rms_epsilon);
                features.insert(features.end(),normalized.begin(),normalized.end());
            }
            const auto logits=output_logits(model,Precision::Float,features);
            if (choices) {
                diagnostics::append_choices(logits,ids.subspan(first),result[v]);
            } else {
                for (std::size_t i=0;i<n;++i)
                    result[v].push_back(cross_entropy(std::span(logits).subspan(i*cfg.vocab,cfg.vocab),ids[first+i]));
            }
        }
        first+=n;
    }
    return result;
}

std::vector<TokenLoss> score_choices(const Qwen2& model, std::span<const std::uint32_t> ids,
                                     std::size_t first) {
    auto scores=score_versions(model,ids,first,{},true);
    return std::move(scores.front());
}

std::vector<std::vector<TokenLoss>> compare_final_down(
        const Qwen2& model, std::span<const std::uint32_t> ids, std::size_t first,
        std::span<const FinalDownAdapter::Ptr> adapters, bool choices) {
    if (adapters.empty()) throw std::invalid_argument("expected at least one final FFN adapter");
    return score_versions(model,ids,first,adapters,choices);
}
}
