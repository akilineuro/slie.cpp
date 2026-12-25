#pragma once
#include <algorithm>
#include <cmath>
#include <numeric>
#include <span>
#include <stdexcept>
#include <vector>

namespace slie::training {
// For a candidate output row, d(logit)/d(weight_j) is the normalized
// activation x_j. Compare it across missed decisions and protected contexts.
// No vocabulary IDs, tensor dimensions or example indices are preselected.
class WeightSelection {
    struct Moments {
        std::vector<double> mean, square;
        double mass = 0;
        explicit Moments(size_t n):mean(n),square(n) {}
        void add(std::span<const float> x, double weight) {
            if (x.size()!=mean.size() || !std::isfinite(weight) || weight<=0)
                throw std::invalid_argument("invalid debugger observation");
            mass+=weight;
            for (size_t j=0;j<x.size();++j) {
                mean[j]+=weight*x[j];
                square[j]+=weight*x[j]*x[j];
            }
        }
    };
    Moments repairs_, guards_;
    size_t observations_=0;
public:
    explicit WeightSelection(size_t width):repairs_(width),guards_(width) {}
    void repair(std::span<const float> x,double gap) {
        repairs_.add(x,gap);
        ++observations_;
    }
    void protect(std::span<const float> x) {
        guards_.add(x,1.);
        ++observations_;
    }
    std::vector<size_t> select() const {
        if (repairs_.mass==0 || guards_.mass==0) throw std::invalid_argument("missing debugger evidence");
        std::vector<double> scores(repairs_.mean.size());
        double sum=0,squared=0;
        for (size_t j=0;j<scores.size();++j) {
            const double contrast=repairs_.mean[j]/repairs_.mass-guards_.mean[j]/guards_.mass;
            const double energy=repairs_.square[j]/repairs_.mass+guards_.square[j]/guards_.mass;
            if (!std::isfinite(contrast) || !std::isfinite(energy))
                throw std::invalid_argument("non-finite debugger evidence");
            scores[j]=energy>0 ? contrast*contrast/energy : 0;
            sum+=scores[j];
            squared+=scores[j]*scores[j];
        }
        if (!(squared>0)) throw std::runtime_error("no discriminating features");
        // Participation ratio estimates the effective number of useful coordinates.
        // Keep room for independent constraints, never silently fit a dense update.
        const auto keep=std::max(observations_+1,size_t(std::ceil(sum*sum/squared)));
        if (keep>=scores.size()) throw std::runtime_error("insufficient room for a selective edit");
        std::vector<size_t> ids(scores.size());
        std::iota(ids.begin(),ids.end(),size_t(0));
        std::partial_sort(ids.begin(),ids.begin()+std::ptrdiff_t(keep),ids.end(),[&](size_t a,size_t b) {
            return scores[a]!=scores[b] ? scores[a]>scores[b] : a<b;
        });
        ids.resize(keep);
        std::sort(ids.begin(),ids.end());
        return ids;
    }
};
}
