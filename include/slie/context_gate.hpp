#pragma once
#include "slie/adapter.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace slie {
// One instance per trusted scope. The selected output head must remain
// pinned for the entire sequence. Input features come from the frozen body.
class ContextGate {
    using Row = std::vector<double>;
    OutputAdapter::Ptr parent_,child_;
    std::vector<Row> centers_;
    std::vector<double> limits_;
    Row normalized(std::span<const float> x) const {
        if (x.size()!=parent_->head().input()) throw std::invalid_argument("wrong feature width");
        double norm=0;
        for (double v:x) norm+=v*v;
        norm=std::sqrt(norm);
        if (!std::isfinite(norm) || norm<1e-12) throw std::invalid_argument("invalid feature norm");
        Row result(x.begin(),x.end());
        for (auto& value:result) value/=norm;
        return result;
    }
    static double squared(const Row& a,const Row& b) {
        double sum=0;
        for (std::size_t i=0;i<a.size();++i) {
            double d=a[i]-b[i];
            sum+=d*d;
        }
        return sum;
    }
public:
    ContextGate(OutputAdapter::Ptr parent,OutputAdapter::Ptr child,
                std::span<const std::vector<float>> positives,
                std::span<const std::vector<float>> negatives,double fraction=0.5)
        : parent_(std::move(parent)),child_(std::move(child)) {
        if (!parent_ || !child_ || &parent_->model()!=&child_->model() || child_->parent()!=parent_->id())
            throw std::invalid_argument("expected direct parent and matching model");
        if (positives.empty() || positives.size()>64 || negatives.empty() || negatives.size()>256 ||
            parent_->head().input()>8192 || !(fraction>0 && fraction<=1))
            throw std::invalid_argument("invalid gate calibration");
        for (const auto& row:positives) centers_.push_back(normalized(row));
        limits_.assign(centers_.size(),std::numeric_limits<double>::infinity());
        for (const auto& row:negatives) {
            const auto x=normalized(row);
            for (std::size_t i=0;i<centers_.size();++i)
                limits_[i]=std::min(limits_[i],squared(centers_[i],x));
        }
        for (auto& d:limits_) {
            d*=fraction*fraction;
            if (d<1e-16) throw std::invalid_argument("overlapping calibration features");
        }
    }
    OutputAdapter::Ptr select(std::span<const float> feature) const {
        auto x=normalized(feature);
        for (std::size_t i=0;i<centers_.size();++i)
            if (squared(centers_[i],x)<limits_[i]) return child_;
        return parent_;
    }
};
}
