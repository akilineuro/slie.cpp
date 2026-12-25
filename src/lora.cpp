#include "slie/lora.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <random>
#include <stdexcept>

namespace slie {
namespace {
void validate(size_t input,size_t output,size_t rank,float alpha) {
    if (!rank || rank>std::min(input,output) ||
        std::max(input,output)>std::vector<float>().max_size()/rank ||
        !std::isfinite(alpha) || alpha<=0)
        throw std::invalid_argument("invalid LoRA dimensions or alpha");
}

LoRA::Factors init(size_t input,size_t output,size_t rank,float alpha,uint64_t seed) {
    validate(input,output,rank,alpha);
    LoRA::Factors result{std::vector<float>(rank*input),std::vector<float>(rank*output)};
    std::mt19937_64 rng(seed);
    const double bound=1/std::sqrt(double(input));
    // Exactly 53 random bits per draw. B starts at zero, preserving base logits.
    for (auto& a : result.a) a=float(bound*(2*double(rng()>>11)*0x1p-53-1));
    return result;
}

float checked(double value) {
    if (!(std::abs(value)<=std::numeric_limits<float>::max()))
        throw std::domain_error("nonfinite or overflowing LoRA value");
    return float(value);
}
}

LoRA::LoRA(size_t input,size_t output,size_t rank,float alpha,uint64_t seed)
    : LoRA(input,output,rank,alpha,init(input,output,rank,alpha,seed)) {}

LoRA::LoRA(size_t input,size_t output,size_t rank,float alpha,Factors factors,Mode mode,std::optional<Gate> gate)
    : input_(input),output_(output),rank_(rank),alpha_(alpha),weights_(std::move(factors)),mode_(mode),
      gate_(gate),component_(rank) {
    validate(input,output,rank,alpha);
    check(weights_);
    if (gate_ && (!signed_margin() || gate_->token>=output_ || !std::isfinite(gate_->minimum) ||
                  gate_->minimum<=0))
        throw std::invalid_argument("invalid signed activation gate");
    if (rectified()) {
        if (alpha!=float(rank)) throw std::invalid_argument("positive margin requires unit scale");
        std::vector<bool> seen(rank);
        size_t negative=0;
        for (size_t o=0;o<output;++o) {
            bool occupied=false;
            for (size_t r=0;r<rank;++r) {
                float value=weights_.b[o*rank+r];
                if (value==0.f) continue;
                if (signed_margin() && value==-1) ++negative;
                else if (value!=1) throw std::invalid_argument(signed_margin() ? "invalid signed margin output" : "invalid positive margin output");
                if (seen[r] || occupied)
                    throw std::invalid_argument("positive margin requires distinct unit outputs");
                if (gate_ && gate_->token==o && value==1) component_=r;
                seen[r]=occupied=true;
            }
        }
        if (signed_margin() && negative!=1) throw std::invalid_argument("signed margin needs one negative output");
        if (std::find(seen.begin(),seen.end(),false)!=seen.end())
            throw std::invalid_argument("positive margin missing output");
    }
    if (gate_ && component_==rank_)
        throw std::invalid_argument("gate requires a positive output");
    for (const auto* part : {&weights_.a,&weights_.b})
        for (float v : *part) checked(v);
}

void LoRA::check(const Factors& buffers) const {
    if (buffers.a.size()!=input_*rank_ || buffers.b.size()!=output_*rank_)
        throw std::invalid_argument("incorrect LoRA factor shapes");
}

LoRA::Factors LoRA::zero_grad() const {
    return {std::vector<float>(weights_.a.size()),std::vector<float>(weights_.b.size())};
}

std::vector<double> LoRA::raw_projection(std::span<const float> x) const {
    if (x.size()!=input_) throw std::invalid_argument("incorrect LoRA input size");
    std::vector<double> z(rank_);
    for (size_t r=0;r<rank_;++r)
        for (size_t i=0;i<input_;++i)
            z[r]+=double(weights_.a[r*input_+i])*x[i];
    return z;
}

std::vector<double> LoRA::project(std::span<const float> x) const {
    auto z=raw_projection(x);
    if (rectified()) for (double& value:z) if (value<0) value=0;
    if (gate_ && z[component_]<gate_->minimum) z[component_]=0;
    return z;
}

std::vector<double> LoRA::contributions(std::span<const float> x,size_t output) const {
    if (output>=output_) throw std::out_of_range("LoRA output index");
    auto terms=project(x);
    const auto scale=double(alpha_)/double(rank_);
    for (size_t r=0;r<rank_;++r) {
        terms[r]=scale*(weights_.b[output*rank_+r]*terms[r]);
        if (!std::isfinite(terms[r])) throw std::domain_error("nonfinite LoRA contribution");
    }
    return terms;
}

void LoRA::add(std::span<const float> x,std::span<float> y) const {
    if (y.size()!=output_) throw std::invalid_argument("incorrect LoRA output size");
    auto z=project(x);
    const auto scale=double(alpha_)/double(rank_);
    for (size_t o=0;o<output_;++o) {
        double value=0;
        for (size_t r=0;r<rank_;++r) value+=weights_.b[o*rank_+r]*z[r];
        y[o]=checked(y[o]+scale*value);
    }
}

void LoRA::backward(std::span<const float> x,std::span<const float> dy,Factors& grad,
                    std::span<float> dx) const {
    if (rectified()) throw std::logic_error("rectified margin factors are frozen");
    check(grad);
    if (dy.size()!=output_ || (!dx.empty() && dx.size()!=input_))
        throw std::invalid_argument("incorrect LoRA derivative size");
    auto z=project(x);
    std::vector<double> dz(rank_);
    const auto scale=double(alpha_)/double(rank_);
    for (size_t o=0;o<output_;++o) {
        double d=scale*dy[o];
        for (size_t r=0;r<rank_;++r) {
            auto index=o*rank_+r;
            grad.b[index]=checked(grad.b[index]+d*z[r]);
            dz[r]+=d*weights_.b[index];
        }
    }
    for (size_t i=0;i<input_;++i) {
        double d=0;
        for (size_t r=0;r<rank_;++r) {
            auto index=r*input_+i;
            grad.a[index]=checked(grad.a[index]+dz[r]*x[i]);
            d+=dz[r]*weights_.a[index];
        }
        if (!dx.empty()) dx[i]=checked(d);
    }
}

LoRA LoRA::updated(const Factors& grad,double learning_rate,double max_norm) const {
    if (rectified()) throw std::logic_error("rectified margin factors are frozen");
    check(grad);
    if (!std::isfinite(learning_rate) || !std::isfinite(max_norm) ||
        learning_rate<=0 || max_norm<=0)
        throw std::invalid_argument("invalid learning rate or clipping norm");
    double squared=0;
    for (const auto* part : {&grad.a,&grad.b})
        for (float v : *part) squared+=double(v)*v;
    if (!std::isfinite(squared)) throw std::domain_error("nonfinite LoRA gradient");
    double norm=std::sqrt(squared);
    double step=learning_rate*(norm>max_norm ? max_norm/norm : 1.0);
    auto candidate=*this;
    auto apply=[&](auto& weights,const auto& values) {
        for (size_t i=0;i<weights.size();++i) weights[i]=checked(weights[i]-step*values[i]);
    };
    apply(candidate.weights_.a,grad.a);
    apply(candidate.weights_.b,grad.b);
    return candidate;
}
}
