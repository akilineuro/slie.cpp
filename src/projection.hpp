#pragma once
#include <cmath>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace slie {
// Orthogonal complement of the frozen output features selected for protection.
class FeatureConstraint {
    using Row = std::vector<double>;
    std::size_t width_;
    std::vector<Row> basis_;
    static double squared(const Row& v) {
        return std::inner_product(v.begin(),v.end(),v.begin(),0.);
    }
    Row residual(std::span<const float> input) const {
        if (input.size()!=width_) throw std::invalid_argument("wrong constraint width");
        Row v(input.begin(),input.end());
        // Reorthogonalize to handle highly correlated replay prompts.
        for (int pass=0;pass<2;++pass) {
            for (const auto& q : basis_) {
                double dot=std::inner_product(q.begin(),q.end(),v.begin(),0.);
                for (std::size_t i=0;i<width_;++i) v[i]-=dot*q[i];
            }
        }
        if (!std::isfinite(squared(v))) throw std::domain_error("invalid feature constraint");
        return v;
    }
public:
    explicit FeatureConstraint(std::size_t width) : width_(width) {
        if (!width) throw std::invalid_argument("empty feature dimension");
    }
    std::size_t rank() const { return basis_.size(); }
    void protect(std::span<const float> input) {
        Row v=residual(input);
        double norm=std::sqrt(squared(v));
        if (norm<=1e-12*std::sqrt(squared(Row(input.begin(),input.end())))) return;
        if (rank()+1>=width_) throw std::invalid_argument("no unconstrained dimensions");
        for (double& x : v) x/=norm;
        basis_.push_back(std::move(v));
    }
    void project(std::span<float> rows) const {
        if (rows.size()%width_) throw std::invalid_argument("incomplete projection row");
        while (!rows.empty()) {
            auto v=residual(rows.first(width_));
            for (std::size_t i=0;i<width_;++i) rows[i]=float(v[i]);
            rows=rows.subspan(width_);
        }
    }
};
}
