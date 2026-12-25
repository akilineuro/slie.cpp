#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace slie {
// Minimize ||w||²/2 subject to x_i.w >= gap_i. Unit-length rows make
// the exact one-coordinate dual step equal to the remaining violation.
class MarginFit {
    using Row=std::vector<double>;
    std::vector<Row> rows_;
    std::vector<double> gaps_;
    static double dot(const Row& a,const Row& b) {
        return std::inner_product(a.begin(),a.end(),b.begin(),0.);
    }
    // Present the target-specific constraints followed by the same immutable
    // replay suffix to each worker. Keep the original iteration order.
    template<class T> struct Joined {
        std::span<const T> local,replay;
        size_t size() const {return local.size()+replay.size();}
        const T& operator[](size_t i) const {
            return i<local.size() ? local[i] : replay[i-local.size()];
        }
    };

    // Very similar features can leave coordinate descent stalled. Use its
    // positive multipliers to seed a bounded active-set solve. For the active
    // rows X = L Q (orthonormal rows of Q), solve L c = gaps and L^T y = c.
    // A feasible w = X^T y with y >= 0 and complementary slackness is optimal.
    static Row refine(const Row& dual,unsigned& passes,Joined<Row> rows,Joined<double> gaps) {
        std::vector<size_t> active;
        for (size_t i=0;i<dual.size();++i) if (dual[i]>0) active.push_back(i);
        while (passes<128 && !active.empty()) {
            if (active.size()>128) throw std::runtime_error("margin refinement exceeds 128 active rows");
            ++passes;
            size_t n=active.size();
            std::vector<Row> q,lower(n,Row(n));
            Row coeff(n);
            for (size_t i=0;i<n;++i) {
                Row v=rows[active[i]];
                for (int repeat=0;repeat<2;++repeat) {
                    for (size_t j=0;j<i;++j) {
                        double projection=dot(v,q[j]);
                        lower[i][j]+=projection;
                        for (size_t k=0;k<v.size();++k) v[k]-=projection*q[j][k];
                    }
                }
                double length=std::sqrt(dot(v,v));
                if (!(length>1e-9)) throw std::runtime_error("dependent margin constraints");
                lower[i][i]=length;
                for (double& x:v) x/=length;
                q.push_back(std::move(v));
                double rhs=gaps[active[i]];
                for (size_t j=0;j<i;++j) rhs-=lower[i][j]*coeff[j];
                coeff[i]=rhs/length;
            }
            for (size_t i=n;i-->0;) {
                for (size_t j=i+1;j<n;++j) coeff[i]-=lower[j][i]*coeff[j];
                coeff[i]/=lower[i][i];
                if (!std::isfinite(coeff[i])) return {};
            }
            auto smallest=std::min_element(coeff.begin(),coeff.end());
            if (*smallest<0) {
                active.erase(active.begin()+(smallest-coeff.begin()));
                continue;
            }
            Row w(rows[0].size());
            for (size_t i=0;i<n;++i)
                for (size_t j=0;j<w.size();++j) w[j]+=coeff[i]*rows[active[i]][j];
            size_t next=rows.size();
            double worst=0;
            for (size_t i=0;i<rows.size();++i) {
                double gap=gaps[i]-dot(w,rows[i]);
                if (!std::isfinite(gap)) return {};
                if (std::find(active.begin(),active.end(),i)!=active.end()) {
                    if (std::abs(gap)>1e-7*std::abs(gaps[i])) return {};
                } else if (gap>1e-7*std::abs(gaps[i]) && gap>worst) {
                    next=i;
                    worst=gap;
                }
            }
            if (next==rows.size()) return w;
            active.push_back(next);
        }
        return {};
    }
public:
    void add(std::span<const float> feature,double gap) {
        if (feature.empty() || (!rows_.empty() && feature.size()!=rows_.front().size())
            || !(gap>0) || !std::isfinite(gap)) throw std::invalid_argument("invalid margin constraint");
        Row row(feature.begin(),feature.end());
        auto norm=std::sqrt(dot(row,row));
        if (!(norm>1e-10) || !std::isfinite(norm) || !std::isfinite(gap/norm))
            throw std::invalid_argument("degenerate margin feature");
        for (double& x:row) x/=norm;
        rows_.push_back(std::move(row));
        gaps_.push_back(gap/norm);
    }

    // Upper bound x.delta <= slack for a previously inactive rectifier.
    // A signed RHS allows motion up to its existing activation threshold.
    void limit(std::span<const float> feature,double slack) {
        add(feature,slack);
        for (double& x:rows_.back()) x=-x;
        gaps_.back()=-gaps_.back();
    }

    std::vector<float> solve(unsigned& sweeps,bool* refined=nullptr,unsigned* qr_passes=nullptr,
                             const MarginFit* replay=nullptr) const {
        if (qr_passes) *qr_passes=0;
        if (refined) *refined=false;
        if (rows_.empty()) throw std::invalid_argument("no margin constraints");
        if (replay && !replay->rows_.empty() && replay->rows_.front().size()!=rows_.front().size())
            throw std::invalid_argument("margin replay width mismatch");
        Joined<Row> rows{rows_,replay ? std::span<const Row>(replay->rows_) : std::span<const Row>{}};
        Joined<double> gaps{gaps_,replay ? std::span<const double>(replay->gaps_) : std::span<const double>{}};
        Row w(rows[0].size()),dual(rows.size());
        for (sweeps=1;sweeps<=1024;++sweeps) {
            for (size_t i=0;i<rows.size();++i) {
                auto update=dual[i]+gaps[i]-dot(w,rows[i]);
                if (!std::isfinite(update)) throw std::runtime_error("nonfinite margin update");
                auto next=std::max(0.,update);
                // Most replay rows are already inactive. Do not rewrite the
                // whole projection when the coordinate step is exactly zero.
                if (next==dual[i]) continue;
                for (size_t j=0;j<w.size();++j) w[j]+=(next-dual[i])*rows[i][j];
                dual[i]=next;
            }
            bool done=true;
            for (size_t i=0;i<rows.size();++i) {
                auto residual=gaps[i]-dot(w,rows[i]);
                if (!std::isfinite(residual)) throw std::domain_error("nonfinite margin residual");
                if ((dual[i]>0 ? std::abs(residual) : residual)>1e-7*std::abs(gaps[i])) {
                    done=false;
                    break;
                }
            }
            if (done) return {w.begin(),w.end()};
        }
        --sweeps;
        unsigned passes=0;
        auto candidate=refine(dual,passes,rows,gaps);
        if (qr_passes) *qr_passes=passes;
        if (candidate.empty()) throw std::runtime_error("margin constraints did not converge");
        if (refined) *refined=true;
        return {candidate.begin(),candidate.end()};
    }
};
}
