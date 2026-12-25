// Explicit offline fitting on local, operator-approved token sequences.
#include "slie/loss.hpp"
#include "projection.hpp"
#include "margin.hpp"
#include "weight_selection.hpp"
#include "training_capture.hpp"
#ifdef SLIE_METAL
#include "metal_capture.hpp"
#endif
#include "parallel.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <iomanip>
#include <set>
#include <optional>
#include <sstream>
#include <stdexcept>

namespace {
using namespace slie;
using namespace std;

uint32_t number(string_view text) {
    uint32_t value{};
    auto end=text.data()+text.size();
    auto [ptr,ec]=from_chars(text.data(),end,value);
    if (ec!=errc{} || ptr!=end) throw invalid_argument("expected unsigned integer");
    return value;
}

using namespace slie::training;

Data read_examples(const Qwen2Config& cfg,uint32_t epochs,uint32_t protect,uint32_t seed,uint32_t distill,bool redirect,bool margin,bool positive,bool dual,bool guard,bool multi,optional<uint32_t> suppress,bool recompute,bool metal,bool unit_gap) {
    constexpr size_t budget=128U<<20;
    const auto max_values=budget/(dual ? 2 : 1)/sizeof(float);
    if (uint64_t(cfg.hidden)+cfg.vocab>budget/(4*4*5))
        throw length_error("adapter working set exceeds trainer limit");
    string text;
    char chunk[4096];
    while (cin.read(chunk,sizeof(chunk)) || cin.gcount()) {
        text.append(chunk,size_t(cin.gcount()));
        if (text.size()>1U<<20) throw length_error("training input exceeds 1 MiB");
    }
    if (cin.bad()) throw runtime_error("training input failure");
    istringstream stream(text);
    string line;
    Data result;
    set<vector<uint32_t>> seen;
    size_t positions=0;
    while (getline(stream,line)) {
        istringstream parts(line);
        string token;
        if (!(parts>>token)) throw invalid_argument("missing target position");
        Example ex{number(token),{}};
        while (parts>>token) {
            auto id=number(token);
            if (id>=cfg.vocab) throw invalid_argument("invalid training token");
            ex.ids.push_back(id);
        }
        if (!ex.first || ex.first>=ex.ids.size() || ex.ids.size()>cfg.context)
            throw invalid_argument("training needs a prefix and targets within context");
        positions+=ex.ids.size()-ex.first;
        if (positions>max_values/cfg.hidden) throw length_error("training features exceed 128 MiB");
        if (!seen.insert(ex.ids).second) throw invalid_argument("duplicate training sequence");
        result.examples.push_back(std::move(ex));
    }
    if (!positions) throw invalid_argument("empty training input");
    auto recipe="slie-fit-v1/q8/fp32/r4/a4/seed"+to_string(seed)+"/lr0.05/clip1/epochs"+to_string(epochs)+"\n"+text;
    if (max(protect,distill)>=result.examples.size()) throw invalid_argument("need an unprotected example");
    size_t scored=positions;
    if (multi) for (const auto& ex:span(result.examples).last(protect)) scored-=ex.ids.size()-ex.first;
    // Reserve one projection batch plus scratch for a copied row, optional
    // output bias and the packed input. Never retain a full vocabulary table.
    if (recompute && (positions*cfg.hidden>max_values/2 ||
        18ULL*cfg.vocab+16ULL*cfg.hidden>max_values/2))
        throw length_error("recomputed training features exceed 128 MiB");
    if (!recompute && scored>(max_values-positions*cfg.hidden)/cfg.vocab)
        throw length_error("training features exceed 128 MiB");
    if (metal && (3ULL*positions*cfg.hidden+scored*uint64_t(cfg.vocab)+
                  18ULL*cfg.vocab+16ULL*cfg.hidden)>budget/sizeof(float))
        throw length_error("Metal training capture exceeds 128 MiB");
    if (margin) recipe="margin-v1/q8/fp32/r1/a1/gap0.25/sweeps1024\n"+text;
    if (multi) recipe=string("sequence-margin-v1/gap")+(unit_gap ? "1" : "0.25")+"/guard1/sweeps1024\n"+text;
    if (suppress) recipe="suppress-first-v1/"+to_string(*suppress)+"/"+recipe;
    else if (positive) recipe="positive-v1/"+recipe;
    if (dual) recipe="dual-q8-float-v1/"+recipe;
    if (protect) recipe="project-v1/"+to_string(protect)+"/"+recipe;
    if (guard) recipe="guard-replay-v1/gap1/"+recipe;
    if (distill) recipe="distill-v1/kl0.02/top1/"+to_string(distill)+"/"+recipe;
    if (redirect) recipe="redirect-v1/"+recipe;
    result.recipe=sha256({reinterpret_cast<const uint8_t*>(recipe.data()),recipe.size()});
    return result;
}

// Preserve the original projection batch boundaries and activation precision.
// The callback sees the same FP32 scores in both storage modes.
template<class F>
void visit_logits(span<const Position> rows,F visit) {
    for (size_t i=0;i<rows.size();) {
        const auto& row=rows[i];
        if (!row.projection) {
            visit(i,span<const float>(row.logits));
            ++i;
            continue;
        }
        const auto n=row.batch_size;
        if (!n || n>16 || n>rows.size()-i) throw logic_error("broken projection batch");
        vector<float> features;
        features.reserve(n*row.feature.size());
        for (const auto& part:rows.subspan(i,n))
            features.insert(features.end(),part.feature.begin(),part.feature.end());
        auto scores=output_logits(*row.projection,row.precision,features);
        const size_t v=row.projection->config().vocab;
        for (size_t j=0;j<n;++j) visit(i+j,span<const float>(scores).subspan(j*v,v));
        i+=n;
    }
}

double loss(span<const Position> rows,const LoRA& head,LoRA::Factors* grad=nullptr) {
    double sum=0;
    vector<float> dy;
    if (grad) dy.resize(head.output());
    visit_logits(rows,[&](size_t i,span<const float> base) {
        const auto& row=rows[i];
        vector<float> scores(base.begin(),base.end());
        head.add(row.feature,scores);
        sum+=cross_entropy(scores,row.target,dy).nll;
        if (grad) {
            for (auto& x : dy) x/=float(rows.size());
            head.backward(row.feature,dy,*grad);
        }
    });
    return sum/double(rows.size());
}

// The adapter modifies only the requested vocabulary row. Reject mixed
// repairs and check the actual FP32 factors against every original feature.
struct MarginStats {
    unsigned qr_passes=0;
    bool refined=false;
    size_t count=0,suppressed=0,limited=0,max_fixed_rank=0;
    double minimum=numeric_limits<double>::infinity();
};

LoRA margin_head(span<const Position> rows,const FeatureConstraint& constraint,unsigned& sweeps,bool positive,
                 span<const Position> guards,MarginStats& stats) {
    auto target=rows.front().target;
    MarginFit fit;
    for (const auto& row:rows) {
        auto best=max_element(row.logits.begin(),row.logits.end());
        if (row.target!=target || size_t(best-row.logits.begin())==target)
            throw invalid_argument("margin fit needs failures for one common target token");
        auto feature=row.feature;
        constraint.project(feature);
        fit.add(feature,double(*best)-row.logits[target]+0.25);
    }
    // The rectifier is inactive when A.x <= 0. Keep competing replay
    // targets one logit inside that region, even after rounding the factors.
    for (const auto& row:guards) if (row.target!=target) {
        auto feature=row.feature;
        constraint.project(feature);
        for (auto& x:feature) x=-x;
        fit.add(feature,1.);
        ++stats.count;
    }
    if (!guards.empty() && !stats.count) throw invalid_argument("guard replay needs a competing target");
    auto a=fit.solve(sweeps,&stats.refined,&stats.qr_passes);
    constraint.project(a);
    for (const auto& row:guards) if (row.target!=target) {
        double gap=0;
        for (size_t i=0;i<a.size();++i) gap-=double(a[i])*row.feature[i];
        if (!(gap>=0.99999)) throw runtime_error("insufficient replay margin after projection");
        stats.minimum=min(stats.minimum,gap);
    }
    vector<float> b(rows.front().logits.size());
    b[target]=1;
    LoRA head(rows.front().feature.size(),rows.front().logits.size(),1,1,
              LoRA::Factors{std::move(a),std::move(b)},positive ? LoRA::Mode::PositiveMargin : LoRA::Mode::Linear);
    for (const auto& row:rows) {
        auto scores=row.logits;
        head.add(row.feature,scores);
        if (scores[target]-*max_element(row.logits.begin(),row.logits.end())<0.24999)
            throw runtime_error("insufficient repair margin after projection");
    }
    return head;
}

// Move one existing positive projection in the orthogonal complement of
// replay features. The parent can have nonzero effects on those features.
LoRA refit_token(span<const Position> rows,const LoRA& parent,
                 const FeatureConstraint& constraint,unsigned& sweeps,MarginStats& stats) {
    const size_t target=rows.front().target, rank=parent.rank();
    auto weights=span(parent.weights().b).subspan(target*rank,rank);
    auto found=find(weights.begin(),weights.end(),1.f);
    if (!parent.rectified() || found==weights.end())
        throw invalid_argument("refit requires an existing positive output");
    const auto component=size_t(found-weights.begin());
    const bool gated=parent.gate() && component==parent.gated_component();
    // Crossing the decision boundary alone can leave a hard gate inactive.
    const double floor=gated ? double(parent.gate()->minimum)+0.25 : 0.;
    auto competitor=[&](const Position& row,span<const float> base) {
        vector<float> scores(base.begin(),base.end());
        parent.add(row.feature,scores);
        scores[target]=-numeric_limits<float>::infinity();
        return *max_element(scores.begin(),scores.end());
    };
    MarginFit fit;
    visit_logits(rows,[&](size_t i,span<const float> base) {
        const auto& row=rows[i];
        if (row.target!=target) throw invalid_argument("refit requires one target token");
        const double needed=max(floor,double(competitor(row,base))-base[target]+0.25);
        const double gap=needed-parent.raw_projection(row.feature)[component];
        if (needed<=0 || gap<=0) return;
        auto feature=row.feature;
        constraint.project(feature);
        fit.add(feature,gap);
    });
    auto delta=fit.solve(sweeps,&stats.refined,&stats.qr_passes);
    constraint.project(delta);
    auto factors=parent.weights();
    for (size_t i=0;i<delta.size();++i) factors.a[component*parent.input()+i]+=delta[i];
    auto mode=parent.signed_margin() ? LoRA::Mode::SignedMargin : LoRA::Mode::PositiveMargin;
    LoRA updated(parent.input(),parent.output(),rank,parent.alpha(),std::move(factors),mode,parent.gate());
    visit_logits(rows,[&](size_t i,span<const float> base) {
        const auto& row=rows[i];
        vector<float> scores(base.begin(),base.end());
        updated.add(row.feature,scores);
        if (gated && !(updated.raw_projection(row.feature)[component]>=floor-1e-5))
            throw runtime_error("refit lost activation margin after rounding");
        if (!(double(scores[target])-competitor(row,base)>=0.24999))
            throw runtime_error("refit lost repair margin after rounding");
    });
    return updated;
}

// Append zero projections without changing the parent's output. The new
// components are ordered by token ID so record order cannot change ownership.
LoRA grow_head(span<const Position> rows,const LoRA& parent) {
    const size_t old=parent.rank(),v=parent.output(),h=parent.input();
    if (!parent.positive_margin()) throw invalid_argument("growth requires a positive parent");
    set<uint32_t> added;
    bool existing=false;
    for (const auto& row:rows) {
        auto weights=span(parent.weights().b).subspan(row.target*old,old);
        if (ranges::find(weights,1.f)==weights.end()) added.insert(row.target);
        else existing=true;
    }
    const size_t rank=old+added.size();
    if (!existing || added.empty() || rank>min({h,v,size_t(32)}))
        throw invalid_argument("growth needs existing and new targets within rank 32");
    LoRA::Factors factors{parent.weights().a,vector<float>(v*rank)};
    factors.a.resize(h*rank);
    for (size_t j=0;j<v;++j)
        copy_n(parent.weights().b.data()+j*old,old,factors.b.data()+j*rank);
    size_t component=old;
    for (auto token:added) factors.b[token*rank+component++]=1;
    return LoRA(h,v,rank,float(rank),std::move(factors),LoRA::Mode::PositiveMargin);
}

// Refit existing positive projections together. Each delta is orthogonal
// to replay and to the other requested outputs' repair positions.
LoRA refit_tokens(span<const Position> rows,const LoRA& parent,
                  const FeatureConstraint& replay,unsigned& sweeps,MarginStats& stats,
                  span<const Position> rectified,size_t original_rank) {
    const size_t rank=parent.rank(), width=parent.input();
    set<uint32_t> targets;
    for (const auto& row:rows) {
        if (!row.first) throw invalid_argument("joint refit expects one target per repair");
        targets.insert(row.target);
    }
    if (!parent.positive_margin() || targets.size()<2 || targets.size()>rank)
        throw invalid_argument("joint refit needs multiple existing positive outputs");
    vector<double> gaps(rows.size());
    visit_logits(rows,[&](size_t i,span<const float> base) {
        const auto& row=rows[i];
        const auto weights=span(parent.weights().b).subspan(row.target*rank,rank);
        auto found=find(weights.begin(),weights.end(),1.f);
        if (found==weights.end()) throw invalid_argument("unknown joint refit target");
        vector<float> scores(base.begin(),base.end());
        parent.add(row.feature,scores);
        scores[row.target]=-numeric_limits<float>::infinity();
        double need=double(*max_element(scores.begin(),scores.end()))-base[row.target]+0.25;
        if (need>0) gaps[i]=need-parent.raw_projection(row.feature)[size_t(found-weights.begin())];
    });
    auto factors=parent.weights();
    for (auto target:targets) {
        const auto weights=span(parent.weights().b).subspan(target*rank,rank);
        auto component=size_t(find(weights.begin(),weights.end(),1.f)-weights.begin());
        const bool added=component>=original_rank;
        auto constraint=replay;
        // Preserve active outputs exactly. Inactive outputs only need to
        // remain inactive. Leave a rounding buffer at the ReLU threshold.
        vector<double> slack;
        if (!added) for (const auto& row:rectified) {
            double z=parent.raw_projection(row.feature)[component];
            if (z>=-1e-3) constraint.protect(row.feature);
            slack.push_back(z>=-1e-3 ? 0 : -z-1e-4);
        }
        stats.max_fixed_rank=max(stats.max_fixed_rank,constraint.rank());
        if (!added) for (const auto& row:rows)
            if (row.target!=target) constraint.protect(row.feature);
        MarginFit fit;
        bool needs_update=false;
        for (size_t i=0;i<rows.size();++i) {
            if (rows[i].target!=target || gaps[i]<=0) continue;
            needs_update=true;
            auto feature=rows[i].feature;
            constraint.project(feature);
            fit.add(feature,gaps[i]);
        }
        if (!needs_update) throw invalid_argument("no margin constraints");
        // A newly allocated component starts exactly at zero. Train it to
        // stay inactive on replay and competing repair prefixes.
        auto guard_new=[&](auto visit) {
            for (const auto& row:rectified) visit(row);
            for (const auto& row:rows) if (row.target!=target) visit(row);
        };
        if (added) guard_new([&](const Position& row) {
            auto x=row.feature;
            for (float& value:x) value=-value;
            fit.add(x,1.);
        });
        for (size_t i=0;i<slack.size();++i) {
            if (slack[i]==0) continue;
            auto feature=rectified[i].feature;
            constraint.project(feature);
            if (inner_product(feature.begin(),feature.end(),feature.begin(),0.)>1e-20) {
                fit.limit(feature,slack[i]);
                ++stats.limited;
            }
        }
        unsigned passes=0,steps=0;
        bool refined=false;
        auto delta=fit.solve(steps,&refined,&passes);
        stats.qr_passes=max(stats.qr_passes,passes);
        stats.refined|=refined;
        sweeps+=steps;
        constraint.project(delta);
        if (added) guard_new([&](const Position& row) {
            double gap=0;
            for (size_t j=0;j<width;++j) gap-=double(delta[j])*row.feature[j];
            if (!(gap>=0.99999)) throw runtime_error("new component guard lost after rounding");
            stats.minimum=min(stats.minimum,gap);
            ++stats.count;
        });
        for (size_t j=0;j<width;++j) factors.a[component*width+j]+=delta[j];
    }
    LoRA updated(width,parent.output(),rank,parent.alpha(),std::move(factors),LoRA::Mode::PositiveMargin);
    visit_logits(rows,[&](size_t i,span<const float> base) {
        const auto& row=rows[i];
        vector<float> scores(base.begin(),base.end()),before=scores;
        updated.add(row.feature,scores);
        parent.add(row.feature,before);
        for (auto t:targets)
            if (t!=row.target && !(abs(scores[t]-before[t])<=1e-5f))
                throw runtime_error("joint refit moved another repair score");
        double winner=scores[row.target];
        scores[row.target]=-numeric_limits<float>::infinity();
        if (!(winner-*max_element(scores.begin(),scores.end())>=0.24999))
            throw runtime_error("joint refit lost repair margin after rounding");
    });
    return updated;
}

// One rectified projection per remaining missed target, plus an optional
// negative projection. All projections are inactive on replay features.
LoRA sequence_head(span<const Position> rows,span<const Position> fixed,
                   unsigned& steps,MarginStats& stats,optional<uint32_t> suppress,const LoRA* parent,double repair_gap,bool select_weights) {
    const size_t h=rows.front().feature.size(),v=rows.front().projection ? rows.front().projection->config().vocab : rows.front().logits.size();
    set<uint32_t> targets;
    vector<double> gaps,drops;
    if (suppress && *suppress>=v) throw invalid_argument("invalid suppressed token");
    visit_logits(rows,[&](size_t i,span<const float> base) {
        const auto& row=rows[i];
        vector<float> previous;
        if (parent) {
            previous.assign(base.begin(),base.end());
            parent->add(row.feature,previous);
            base=previous;
        }
        auto best=max_element(base.begin(),base.end());
        bool missed=size_t(best-base.begin())!=row.target;
        double drop=0;
        if (suppress && row.target==*suppress)
            throw invalid_argument("suppressed token is also a repair target");
        if (suppress && row.first && missed && size_t(best-base.begin())==*suppress) {
            drop=double(*best)-base[row.target]+0.25;
            ++stats.suppressed;
            // Only boost the desired token if a different competitor still beats it.
            auto runner=base.begin()+(*suppress==0 ? 1 : 0);
            for (auto it=base.begin();it!=base.end();++it)
                if (it!=best && *it>*runner) runner=it;
            best=runner;
            missed=size_t(best-base.begin())!=row.target;
        }
        drops.push_back(drop);
        if (missed) targets.insert(row.target);
        gaps.push_back(missed ? double(*best)-base[row.target]+repair_gap : 0);
    });
    if (suppress) {
        if (!stats.suppressed) throw invalid_argument("no matching first-token errors");
        targets.insert(*suppress);
    }
    const size_t original=parent ? parent->rank() : 0;
    const size_t rank=original+targets.size();
    if (targets.empty() || rank>min(h,v) || rank>32)
        throw invalid_argument("sequence margin needs missed targets and total rank at most 32");
    LoRA::Factors factors{vector<float>(),vector<float>(rank*v)};
    factors.a.reserve(h*rank);
    if (parent) {
        // Keep each old projection and its output exactly, with the new row stride.
        const auto& old=parent->weights();
        factors.a.insert(factors.a.end(),old.a.begin(),old.a.end());
        for (size_t j=0;j<v;++j) {
            auto weights=span(old.b).subspan(j*original,original);
            if (targets.contains(uint32_t(j)) && ranges::any_of(weights,[](float x){return x!=0;}))
                throw invalid_argument("target already owned by parent, use --refit-token");
            copy(weights.begin(),weights.end(),factors.b.begin()+ptrdiff_t(j*rank));
        }
    }
    auto guard_row=[](MarginFit& fit,const Position& row) {
        auto negative=row.feature;
        for (float& x:negative) x=-x;
        fit.add(negative,1.);
    };
    MarginFit replay;
    if (!select_weights) for (const auto& row:fixed) guard_row(replay,row);
    struct Solution {
        vector<float> a;
        unsigned sweeps=0,passes=0;
        bool refined=false;
    };
    const vector<uint32_t> ordered(targets.begin(),targets.end());
    vector<Solution> solved(ordered.size());
    // Bound extra parallel workspace independently of the shared replay.
    // Include target rows, dual variables, and up to 128 active QR rows.
    const size_t scratch=sizeof(double)*((h+8)*(rows.size()+132)+fixed.size()*2+132*132);
    const size_t lanes=min(ordered.size(),1+(64U<<20)/scratch);
    cpu::parallel_rows(lanes,[&](size_t first,size_t last) {
        for (size_t k=first*ordered.size()/lanes;k<last*ordered.size()/lanes;++k) {
            const uint32_t target=ordered[k];
            MarginFit fit;
            if (select_weights) {
                WeightSelection debugger(h);
                for (const auto& row:fixed) debugger.protect(row.feature);
                for (size_t i=0;i<rows.size();++i) {
                    if (rows[i].target==target && gaps[i]>0) debugger.repair(rows[i].feature,gaps[i]);
                    else debugger.protect(rows[i].feature);
                }
                const auto selected=debugger.select();
                vector<float> restricted(selected.size());
                auto add=[&](const Position& row,double gap) {
                    for (size_t j=0;j<selected.size();++j)
                        restricted[j]=(gap>0 ? 1.f : -1.f)*row.feature[selected[j]];
                    fit.add(restricted,gap>0 ? gap : 1.);
                };
                for (const auto& row:fixed) add(row,0);
                for (size_t i=0;i<rows.size();++i)
                    add(rows[i],rows[i].target==target ? gaps[i] : 0);
                auto& out=solved[k];
                auto learned=fit.solve(out.sweeps,&out.refined,&out.passes);
                out.a.assign(h,0.f);
                for (size_t j=0;j<selected.size();++j) out.a[selected[j]]=learned[j];
                continue;
            }
            for (size_t i=0;i<rows.size();++i) {
                if (suppress && target==*suppress) {
                    if (drops[i]>0) fit.add(rows[i].feature,drops[i]);
                    else guard_row(fit,rows[i]);
                } else if (rows[i].target!=target) guard_row(fit,rows[i]);
                else if (gaps[i]>0) fit.add(rows[i].feature,gaps[i]);
            }
            auto& out=solved[k];
            out.a=fit.solve(out.sweeps,&out.refined,&out.passes,&replay);
        }
    });
    // Fold in token order so IDs, floating-point results and diagnostics do
    // not depend on the order in which workers completed.
    for (size_t k=0;k<ordered.size();++k) {
        const auto target=ordered[k];
        const auto& result=solved[k];
        const auto& a=result.a;
        stats.qr_passes=max(stats.qr_passes,result.passes);
        steps+=result.sweeps;
        stats.refined|=result.refined;
        for (const auto& row:fixed) {
            double gap=0;
            for (size_t j=0;j<h;++j) gap-=double(a[j])*row.feature[j];
            if (!(gap>=0.99999)) throw runtime_error("sequence replay margin lost");
            stats.minimum=min(stats.minimum,gap);
        }
        factors.a.insert(factors.a.end(),a.begin(),a.end());
        factors.b[size_t(target)*rank+original+k]=(suppress && target==*suppress) ? -1.f : 1.f;
    }
    stats.count=fixed.size();
    LoRA head(h,v,rank,float(rank),std::move(factors),suppress ? LoRA::Mode::SignedMargin : LoRA::Mode::PositiveMargin);
    visit_logits(rows,[&](size_t i,span<const float> base) {
        const auto& row=rows[i];
        vector<float> logits(base.begin(),base.end());
        head.add(row.feature,logits);
        vector<float> previous;
        if (parent) {
            previous.assign(base.begin(),base.end());
            parent->add(row.feature,previous);
            base=previous;
        }
        if (size_t(max_element(logits.begin(),logits.end())-logits.begin())!=row.target ||
            (gaps[i]>0 && double(logits[row.target])-base[row.target]<gaps[i]-1e-5))
            throw runtime_error("sequence repair failed after rounding");
        for (size_t j=0;j<v;++j) {
            if (suppress && *suppress==j && drops[i]>0) {
                if (double(base[j])-logits[j]<drops[i]-1e-5)
                    throw runtime_error("insufficient suppression after rounding");
            } else if (j!=row.target && logits[j]!=base[j])
                throw runtime_error("competing training logit changed");
        }
    });
    return head;
}

// Protect the parent's full output at each replay position, including FP32
// rounding and near ties. A projected gradient alone is insufficient.
float parent_drift(span<const Position> rows,const LoRA& head,const LoRA& parent) {
    float worst=0;
    vector<float> before,after;
    for (const auto& row : rows) {
        before=row.logits;
        after=row.logits;
        parent.add(row.feature,before);
        head.add(row.feature,after);
        if (max_element(before.begin(),before.end())-before.begin()!=
            max_element(after.begin(),after.end())-after.begin())
            return numeric_limits<float>::infinity();
        for (size_t i=0;i<before.size();++i) {
            const float change=abs(after[i]-before[i]);
            if (!isfinite(change)) throw runtime_error("nonfinite parent drift");
            worst=max(worst,change);
        }
    }
    return worst;
}

// No additional retained vocabulary matrix. Reconstruct parent logits one row at a time.
constexpr double max_replay_kl=0.02;
struct Conflict {
    const Position* row=nullptr;
    size_t preferred=0, competitor=0;
};

// Evaluate a bounded wave of teacher/student rows concurrently. Reduce KL,
// choose the first conflict and accumulate gradients in original row order.
struct ReplayLane {
    vector<float> teacher,student,dy;
    size_t preferred=0,competitor=0;
    double kl=0;
};

double replay_kl(span<const Position> rows,const LoRA& head,const OutputAdapter::Ptr& parent,
                 span<ReplayLane> lanes,LoRA::Factors* grad=nullptr,Conflict* conflict=nullptr) {
    if (rows.empty()) return 0;
    double total=0;
    auto top=[](const vector<float>& x){ return size_t(max_element(x.begin(),x.end())-x.begin()); };
    for (size_t first=0;first<rows.size();first+=lanes.size()) {
        const auto count=min(lanes.size(),rows.size()-first);
        auto evaluate=[&](size_t begin,size_t end) {
            for (size_t i=begin;i<end;++i) {
                auto& lane=lanes[i];
                const auto& row=rows[first+i];
                lane.teacher=row.logits;
                lane.student=row.logits;
                if (parent) parent->head().add(row.feature,lane.teacher);
                head.add(row.feature,lane.student);
                lane.preferred=top(lane.teacher);
                lane.competitor=top(lane.student);
                if (lane.preferred==lane.competitor) {
                    if (grad) lane.dy.resize(head.output());
                    lane.kl=distillation_kl(lane.teacher,lane.student,
                                            grad ? span<float>(lane.dy) : span<float>{});
                }
            }
        };
        if (count==1) evaluate(0,1);
        else cpu::parallel_rows(count,evaluate);
        for (size_t i=0;i<count;++i) {
            auto& lane=lanes[i];
            const auto& row=rows[first+i];
            if (lane.preferred!=lane.competitor) {
                if (conflict) *conflict={&row,lane.preferred,lane.competitor};
                return numeric_limits<double>::infinity();
            }
            total+=lane.kl;
            if (grad) {
                for (auto& x : lane.dy) x/=float(rows.size());
                head.backward(row.feature,lane.dy,*grad);
            }
        }
    }
    return total/double(rows.size());
}

enum class Frozen { none, a, b };

enum class RowPolicy { all, targets, missed };

// Build this mask once from repair captures only. A later training step
// cannot widen it, even when replay gradients introduce new competitors.
vector<uint8_t> output_mask(span<const Position> rows,const LoRA& parent,RowPolicy policy) {
    vector<uint8_t> allowed(parent.output());
    for (const auto& row : rows) {
        if (policy==RowPolicy::missed) {
            auto scores=row.logits;
            parent.add(row.feature,scores);
            if (size_t(max_element(scores.begin(),scores.end())-scores.begin())==row.target) continue;
        }
        allowed[row.target]=1;
    }
    if (ranges::find(allowed,1)==allowed.end())
        throw invalid_argument("no missed repair tokens for output update");
    return allowed;
}

void check_mask(const LoRA& parent,const LoRA& child,span<const uint8_t> allowed) {
    const size_t rank=parent.rank();
    const auto& p=parent.weights();
    const auto& q=child.weights();
    if (memcmp(p.a.data(),q.a.data(),p.a.size()*sizeof(float)))
        throw runtime_error("frozen input factor changed");
    for (size_t i=0;i<allowed.size();++i)
        if (!allowed[i] && memcmp(p.b.data()+i*rank,q.b.data()+i*rank,rank*sizeof(float)))
            throw runtime_error("unselected output changed");
}

void mask_gradient(LoRA::Factors& g,Frozen frozen,span<const uint8_t> allowed) {
    if (!allowed.empty()) {
        if (frozen!=Frozen::a || g.b.size()%allowed.size())
            throw logic_error("invalid output mask");
        const auto rank=g.b.size()/allowed.size();
        for (size_t i=0;i<allowed.size();++i)
            if (!allowed[i]) fill_n(g.b.data()+rank*i,rank,0.f);
    }
    if (frozen==Frozen::a) fill(g.a.begin(),g.a.end(),0.f);
    if (frozen==Frozen::b) fill(g.b.begin(),g.b.end(),0.f);
}

// Remove the component that would raise a competing logit relative to the
// teacher's choice, or increase KL. Always retest the actual nonlinear update.
bool redirect_gradient(const LoRA& head,LoRA::Factors& grad,const Conflict& conflict,
                       span<const Position> replay,const OutputAdapter::Ptr& parent,span<ReplayLane> lanes,
                       Frozen frozen,span<const uint8_t> allowed) {
    auto normal=head.zero_grad();
    if (conflict.row) {
        vector<float> dy(head.output());
        dy[conflict.preferred]=-1;
        dy[conflict.competitor]=1;
        head.backward(conflict.row->feature,dy,normal);
    } else {
        replay_kl(replay,head,parent,lanes,&normal);
    }
    // Compute the correction in the trainable subspace too. Masking only
    // the initial gradient would let a redirect update the frozen factor.
    mask_gradient(normal,frozen,allowed);
    double dot=0,norm=0;
    auto accumulate=[&](const auto& g,const auto& n) {
        for (size_t i=0;i<n.size();++i) {
            dot+=double(g[i])*n[i];
            norm+=double(n[i])*n[i];
        }
    };
    accumulate(grad.a,normal.a);
    accumulate(grad.b,normal.b);
    if (dot>=0 || norm==0) return false;
    auto remove=[&](auto& g,const auto& n) {
        for (size_t i=0;i<n.size();++i) g[i]=float(g[i]-dot/norm*n[i]);
    };
    remove(grad.a,normal.a);
    remove(grad.b,normal.b);
    return true;
}
}

int main(int argc,char** argv) try {
    if (argc<3) throw invalid_argument("usage: slie-fit MODEL OUTPUT [--extend-sequence --parent FILE --protect-last N [--dual-precision] [--recompute-logits] | --grow-refit [--pack-replay | --pack-prefixes] --parent FILE --protect-last N [--dual-precision] | --refit-tokens [--rectified-replay] [--pack-replay | --pack-prefixes] --parent FILE --protect-last N [--dual-precision] | --refit-token --parent FILE --protect-last N [--dual-precision] [--recompute-logits] | --sequence-margin --protect-last N [--debug-select] [--unit-gap] [--dual-precision] [--suppress-first TOKEN] [--recompute-logits] [--metal-bf16-capture] | --margin-fit | --positive-margin [--dual-precision] [--guard-replay] | --epochs N] [--parent FILE | --seed N] [--protect-last N [--project-step] | --distill-last N [--redirect] [--parallel-replay] [--freeze-a [--target-rows | --missed-rows] | --freeze-b]] < TOKENS");
    uint32_t epochs=20,protect=0,distill=0,seed=42;
    optional<uint32_t> suppress;
    bool unit_gap=false,metal=false,prefixes=false,pack=false,grow=false,rectified=false,joint=false,extend=false,refit=false,recompute=false,multi=false,seeded=false,redirect=false,margin=false,positive=false,dual=false,guard=false,explicit_epochs=false;
    bool parallel_replay=false,project_step=false,select_weights=false;
    Frozen frozen=Frozen::none;
    RowPolicy policy=RowPolicy::all;
    const char* parent_path=nullptr;
    for (int i=3;i<argc;++i) {
        string_view option=argv[i];
        if (option=="--epochs" && i+1<argc) {
            explicit_epochs=true;
            epochs=number(argv[++i]);
        } else if (option=="--margin-fit" && !margin) margin=true;
        else if (option=="--suppress-first" && !suppress && i+1<argc) suppress=number(argv[++i]);
        else if (option=="--recompute-logits" && !recompute) recompute=true;
        else if (option=="--extend-sequence" && !margin) extend=multi=positive=margin=true;
        else if (option=="--metal-bf16-capture" && !metal) metal=true;
        else if (option=="--unit-gap" && !unit_gap) unit_gap=true;
        else if (option=="--debug-select" && !select_weights) select_weights=true;
        else if (option=="--sequence-margin" && !margin) multi=positive=margin=true;
        else if (option=="--pack-replay" && !pack) pack=true;
        else if (option=="--pack-prefixes" && !pack) prefixes=pack=true;
        else if (option=="--grow-refit" && !margin && !rectified) grow=rectified=joint=refit=positive=margin=true;
        else if (option=="--rectified-replay" && !rectified) rectified=true;
        else if (option=="--refit-tokens" && !margin) joint=refit=positive=margin=true;
        else if (option=="--refit-token" && !margin) refit=positive=margin=true;
        else if (option=="--positive-margin" && !margin) positive=margin=true;
        else if (option=="--dual-precision" && !dual) dual=true;
        else if (option=="--guard-replay" && !guard) guard=true;
        else if (option=="--seed" && i+1<argc && !seeded) {
            seed=number(argv[++i]);
            seeded=true;
        }
        else if (option=="--parent" && i+1<argc) parent_path=argv[++i];
        else if (option=="--protect-last" && i+1<argc && !protect) {
            protect=number(argv[++i]);
            if (!protect) throw invalid_argument("expected positive protection count");
        } else if (option=="--distill-last" && i+1<argc && !distill) {
            distill=number(argv[++i]);
            if (!distill) throw invalid_argument("expected positive distillation count");
        } else if (option=="--redirect" && !redirect) redirect=true;
        else if (option=="--freeze-a" && frozen==Frozen::none) frozen=Frozen::a;
        else if (option=="--freeze-b" && frozen==Frozen::none) frozen=Frozen::b;
        else if (option=="--target-rows" && policy==RowPolicy::all) policy=RowPolicy::targets;
        else if (option=="--missed-rows" && policy==RowPolicy::all) policy=RowPolicy::missed;
        else if (option=="--project-step" && !project_step) project_step=true;
        else if (option=="--parallel-replay" && !parallel_replay) parallel_replay=true;
        else throw invalid_argument("invalid fit option");
    }
    if (!epochs || epochs>100) throw invalid_argument("epochs must be 1 to 100");
    if (seeded && parent_path) throw invalid_argument("seed requires a fresh adapter");
    if (policy!=RowPolicy::all && frozen!=Frozen::a)
        throw invalid_argument("output selection requires --freeze-a");
    if (frozen!=Frozen::none && (!parent_path || !distill))
        throw invalid_argument("factor freezing requires --parent and --distill-last");
    if (parallel_replay && !distill) throw invalid_argument("parallel replay requires distillation");
    if (redirect && !distill) throw invalid_argument("redirect requires distillation");
    if (protect && distill) throw invalid_argument("choose one replay method");
    if (pack && !joint) throw invalid_argument("packing requires joint refit");
    if (rectified && !joint) throw invalid_argument("rectified replay requires --refit-tokens");
    if (refit && (!protect || !parent_path || guard))
        throw invalid_argument("refit requires --parent and --protect-last without --guard-replay");
    if (extend && (!parent_path || suppress))
        throw invalid_argument("sequence extension requires a parent and no suppression");
    if (project_step && (!protect || !parent_path || margin))
        throw invalid_argument("projected step requires linear --parent and --protect-last");
    if (protect && parent_path && !refit && !extend && !project_step) throw invalid_argument("protection requires a fresh adapter");
    if (recompute && !multi && (!refit || joint)) throw invalid_argument("recomputation requires sequence margin or single-token refit");
    if (unit_gap && (!multi || extend || suppress))
        throw invalid_argument("unit gap requires fresh sequence margin without suppression");
    if (suppress && !multi) throw invalid_argument("suppression requires sequence margin");
    if (multi && (!protect || guard)) throw invalid_argument("sequence margin requires --protect-last and guards replay automatically");
    if (guard && (!positive || !protect))
        throw invalid_argument("guard replay requires --positive-margin and --protect-last");
    if (dual && !positive) throw invalid_argument("dual precision requires --positive-margin");
    if (margin && ((parent_path && !refit && !extend) || explicit_epochs || seeded || distill))
        throw invalid_argument("margin fit only supports optional --protect-last");
    if (metal && (!multi || extend || !dual || !recompute))
        throw invalid_argument("Metal capture requires --sequence-margin --dual-precision --recompute-logits");
#ifndef SLIE_METAL
    if (metal) throw invalid_argument("Metal support is disabled");
#endif
    if (select_weights && (!multi || extend || !dual || !recompute || suppress || metal || unit_gap))
        throw invalid_argument("debug selection requires fresh dual CPU sequence fitting");
    Qwen2 model(argv[1]);
    const auto& cfg=model.config();
    auto data=read_examples(cfg,epochs,protect,seed,distill,redirect,margin,positive,dual,guard,multi,suppress,recompute || joint,metal,unit_gap);
    if (select_weights) {
        auto key="debug-contrast-v1/"+hex_digest(data.recipe);
        data.recipe=sha256({reinterpret_cast<const uint8_t*>(key.data()),key.size()});
    }
    auto parent=parent_path ? OutputAdapter::load(model,parent_path) : nullptr;
    if (refit) {
        if (!parent->head().rectified()) throw invalid_argument("refit requires a rectified parent");
        const auto& gate=parent->head().gate();
        const bool gated=gate && gate->token==data.examples.front().ids[data.examples.front().first];
        auto recipe=(grow ? "grow-refit-v1/" : rectified ? "refit-rectified-v1/" : joint ? "refit-tokens-v1/" : gated ? "refit-gated-token-v1/" : "refit-token-v1/")+hex_digest(parent->id())+"/"+hex_digest(data.recipe);
        data.recipe=sha256({reinterpret_cast<const uint8_t*>(recipe.data()),recipe.size()});
    }
    if (extend) {
        if (!parent->head().positive_margin() || parent->head().rank()>=32)
            throw invalid_argument("extension requires a positive parent below rank 32");
        auto recipe="extend-sequence-v1/"+hex_digest(parent->id())+"/"+hex_digest(data.recipe);
        data.recipe=sha256({reinterpret_cast<const uint8_t*>(recipe.data()),recipe.size()});
    }
    if (parent && !refit && !extend && (parent->head().rectified() || parent->head().rank()!=4 || parent->head().alpha()!=4))
        throw invalid_argument("expected rank 4 and alpha 4 parent");
    if (frozen!=Frozen::none) {
        auto recipe=(frozen==Frozen::a ? "freeze-a-v1/" : "freeze-b-v1/")+
                    hex_digest(parent->id())+"/"+hex_digest(data.recipe);
        data.recipe=sha256({reinterpret_cast<const uint8_t*>(recipe.data()),recipe.size()});
    }
    if (project_step) {
        auto recipe="project-step-v1/freeze-b/1e-5/top1/"+hex_digest(parent->id())+"/"+hex_digest(data.recipe);
        data.recipe=sha256({reinterpret_cast<const uint8_t*>(recipe.data()),recipe.size()});
    }
    if (pack) {
        auto recipe=(prefixes ? "pack-prefixes-v1/" : "pack-replay-v1/")+hex_digest(data.recipe);
        data.recipe=sha256({reinterpret_cast<const uint8_t*>(recipe.data()),recipe.size()});
    }
    CaptureStats counts;
    auto capture_rows=[&](Precision mode) {
        if (prefixes) return capture_prefixes(model,data,mode,counts);
        return capture(model,data,mode,multi ? protect : 0,recompute || joint,pack ? protect : 0,counts);
    };
    auto captured=capture_rows(Precision::Q8);
    size_t anchors=0;
    for (auto& ex : span(data.examples).last(max(protect,distill))) anchors+=ex.ids.size()-ex.first;
    if (dual) {
        // Both captures use the same labels and split. Keep all protected
        // positions at the end and count one constraint per activation mode.
        auto other=capture_rows(Precision::Float);
        if (other.size()!=captured.size()) throw runtime_error("inconsistent dual captures");
        const auto split=captured.size()-anchors;
        captured.reserve(2*captured.size());
        for (auto& row:other) captured.push_back(std::move(row));
        std::rotate(captured.begin()+ptrdiff_t(split),captured.begin()+ptrdiff_t(other.size()),
                    captured.end()-ptrdiff_t(anchors));
        anchors*=2;
    }
#ifdef SLIE_METAL
    if (metal) {
        auto native=capture_metal(model,data,protect);
        if (native.size()*2!=captured.size()) throw runtime_error("inconsistent Metal capture");
        // [cpu targets, cpu guards, metal targets, metal guards] -> targets then guards.
        const auto split=captured.size()-anchors;
        const auto end=captured.size();
        captured.reserve(end+native.size());
        for (auto& row:native) captured.push_back(std::move(row));
        std::rotate(captured.begin()+ptrdiff_t(split),captured.begin()+ptrdiff_t(end),
                    captured.end()-ptrdiff_t(anchors/2));
        anchors+=anchors/2;
        auto recipe="metal-bf16-capture-v1/"+hex_digest(data.recipe);
        data.recipe=sha256({reinterpret_cast<const uint8_t*>(recipe.data()),recipe.size()});
    }
#endif
    auto rows=span(captured).first(captured.size()-anchors);
    vector<uint8_t> allowed;
    if (policy!=RowPolicy::all) {
        allowed=output_mask(rows,parent->head(),policy);
        auto recipe=(policy==RowPolicy::targets ? "target-rows-v1/" : "missed-rows-v1/")+hex_digest(data.recipe);
        data.recipe=sha256({reinterpret_cast<const uint8_t*>(recipe.data()),recipe.size()});
    }
    auto fixed=span(captured).last(protect ? anchors : 0);
    auto replay=span(captured).last(distill ? anchors : 0);
    // At most 16 MiB of vocabulary buffers, or one lane for wider vocabularies.
    const size_t lane_cap=max<size_t>(1,(16U<<20)/sizeof(float)/3/cfg.vocab);
    vector<ReplayLane> lanes(parallel_replay ? min({cpu::thread_count(),lane_cap,replay.size()}) : 1);
    FeatureConstraint constraint(cfg.hidden);
    for (const auto& row : fixed)
        if (!multi && !rectified && (!guard || row.target==rows.front().target)) constraint.protect(row.feature);
    auto project=[&](LoRA layer) {
        if (!protect || project_step) return layer;
        auto factors=layer.weights();
        constraint.project(factors.a);
        return LoRA(cfg.hidden,cfg.vocab,4,4,std::move(factors));
    };
    auto head=parent ? parent->head() : LoRA(cfg.hidden,cfg.vocab,4,4,seed);
    if (protect && !refit && !extend) head=project(std::move(head));
    const double initial=loss(rows,head);
    double current=initial, current_kl=0;
    float peak_step_drift=0;
    uint32_t steps=0,margin_steps=0,kl_steps=0;
    MarginStats guarded;
    if (margin) {
        if (grow) head=grow_head(rows,head);
        if (joint) head=refit_tokens(rows,head,constraint,steps,guarded,
                                     rectified ? fixed : fixed.first(0),parent->head().rank());
        else if (refit) head=refit_token(rows,head,constraint,steps,guarded);
        else head=multi ? sequence_head(rows,fixed,steps,guarded,suppress,extend ? &parent->head() : nullptr,unit_gap ? 1.0 : 0.25,select_weights) : margin_head(rows,constraint,steps,positive,guard ? fixed : fixed.first(0),guarded);
        current=loss(rows,head);
        if (!(current<initial)) throw runtime_error("margin fit did not improve loss");
    }
    for (;!margin && steps<epochs;++steps) {
        auto grad=head.zero_grad();
        loss(rows,head,&grad);
        if (distill && replay_kl(replay,head,parent,lanes,&grad)>max_replay_kl)
            throw runtime_error("accepted head violates replay constraints");
        if (protect) constraint.project(grad.a);
        // For a cumulative edit leave B and the existing A intact. Only
        // apply the component of delta A orthogonal to replay features.
        mask_gradient(grad,project_step ? Frozen::b : frozen,allowed);
        bool accepted=false;
        unsigned redirects=0;
        for (double step=0.05;step>=0.05/2048;step*=0.5) {
            auto next=project(head.updated(grad,step,1));
            Conflict conflict;
            double next_kl=replay_kl(replay,next,parent,lanes,nullptr,&conflict);
            while (redirect && next_kl>max_replay_kl && redirects<4 &&
                   redirect_gradient(head,grad,conflict,replay,parent,lanes,frozen,allowed)) {
                ++redirects;
                if (conflict.row) ++margin_steps;
                else ++kl_steps;
                next=head.updated(grad,step,1);
                conflict={};
                next_kl=replay_kl(replay,next,parent,lanes,nullptr,&conflict);
            }
            if (next_kl>max_replay_kl) continue;
            double next_loss=loss(rows,next);
            if (next_loss<current && next_loss+next_kl<current+current_kl) {
                if (project_step) {
                    const auto change=parent_drift(fixed,next,parent->head());
                    if (change>1e-5f) continue;
                    peak_step_drift=max(peak_step_drift,change);
                }
                if ((frozen==Frozen::a && next.weights().a!=parent->head().weights().a) ||
                    (frozen==Frozen::b && next.weights().b!=parent->head().weights().b))
                    throw runtime_error("frozen factor changed");
                if (!allowed.empty()) check_mask(parent->head(),next,allowed);
                current_kl=next_kl;
                head=std::move(next);
                current=next_loss;
                accepted=true;
                break;
            }
        }
        if (!accepted) break;
    }
    if (!steps) throw runtime_error("no training improvement, no candidate saved");
    float drift=0;
    if (project_step) {
        if (head.weights().b!=parent->head().weights().b)
            throw runtime_error("projected step changed output factor");
        drift=parent_drift(fixed,head,parent->head());
    } else if (refit) {
        visit_logits(fixed,[&](size_t i,span<const float> base) {
            vector<float> scores(base.begin(),base.end()),before=scores;
            head.add(fixed[i].feature,scores);
            parent->head().add(fixed[i].feature,before);
            for (size_t j=0;j<scores.size();++j) {
                float diff=abs(scores[j]-before[j]);
                if (!isfinite(diff)) throw runtime_error("nonfinite replay drift");
                drift=max(drift,diff);
            }
        });
    } else for (const auto& row : fixed) {
        // For a frozen rectified head, zero preactivation after rectification
        // gives a zero additive delta independent of the base vocabulary logits.
        if (extend) {
            // Unit output rows are disjoint. Identical old activations and zero
            // new activations preserve the complete parent delta at this prefix.
            auto before=parent->head().project(row.feature);
            auto after=head.project(row.feature);
            if (!equal(before.begin(),before.end(),after.begin()) ||
                any_of(after.begin()+ptrdiff_t(before.size()),after.end(),[](double z){return z!=0;}))
                throw runtime_error("extension changed a protected parent output");
            continue;
        }
        if (multi) {
            vector<float> delta(cfg.vocab);
            head.add(row.feature,delta);
            for (float value:delta) drift=max(drift,abs(value));
            continue;
        }
        auto scores=row.logits;
        head.add(row.feature,scores);
        for (size_t i=0;i<scores.size();++i)
            drift=max(drift,abs(scores[i]-row.logits[i]));
    }
    if (drift>1e-5f) throw runtime_error("protected logits changed, no candidate saved");
    if (guarded.refined) {
        auto recipe=(guarded.qr_passes>32 ? "active-qr-v2/" : "active-qr-v1/")+hex_digest(data.recipe);
        data.recipe=sha256({reinterpret_cast<const uint8_t*>(recipe.data()),recipe.size()});
    }
    auto id=OutputAdapter::save(model,argv[2],head,data.recipe,parent ? parent->id() : Digest{});
    auto restored=OutputAdapter::load(model,argv[2]);
    if (restored->id()!=id || loss(rows,restored->head())!=current ||
        replay_kl(replay,restored->head(),parent,lanes)!=current_kl)
        throw runtime_error("adapter round-trip failed");
    if (project_step) cout<<setprecision(16)<<"peak_step_drift\t"<<peak_step_drift
                         <<"\nprotected_top1_changes\t0\n";
    if (frozen!=Frozen::none) cout<<"frozen_factor\t"<<(frozen==Frozen::a ? "a" : "b")<<'\n';
    if (!allowed.empty()) {
        check_mask(parent->head(),restored->head(),allowed);
        cout<<"row_policy\t"<<(policy==RowPolicy::targets ? "targets" : "missed")
            <<"\nselected_rows\t"<<count(allowed.begin(),allowed.end(),1)<<'\n';
    }
    if (parallel_replay) cout<<"replay_lanes\t"<<lanes.size()<<'\n';
    if (redirect) cout<<"margin_projections\t"<<margin_steps<<"\nkl_projections\t"<<kl_steps<<'\n';
    if (distill) cout<<setprecision(16)<<"distilled_targets\t"<<anchors
                     <<"\nmean_replay_kl\t"<<current_kl<<"\nreplay_top1_changes\t0\n";
    if (guarded.qr_passes>32) cout<<"max_qr_passes\t"<<guarded.qr_passes<<'\n';
    if (guarded.refined) cout<<"active_qr\t1\n";
    if (guard || multi || grow) cout<<setprecision(16)<<"guarded_targets\t"<<guarded.count
                   <<"\nmin_guard_margin\t"<<guarded.minimum<<'\n';
    if (pack) cout<<(prefixes ? "packed_prefixes\t" : "packed_replays\t")<<counts.packed<<"\ncapture_positions\t"<<counts.positions<<'\n';
    if (joint) cout<<"refit_rank\t"<<head.rank()<<'\n';
    else if (refit) cout<<"refit_token\t"<<rows.front().target<<'\n';
    if (unit_gap) cout<<"unit_gap\t1\n";
    if (metal) cout<<"metal_bf16_capture\t1\n";
    if (dual) cout<<"dual_precision\t1\n";
    if (suppress) cout<<"suppressed_token\t"<<*suppress<<"\nsuppressed_positions\t"<<guarded.suppressed<<'\n';
    else if (positive) cout<<"positive_margin\t1\n";
    if (extend || grow) cout<<"parent_rank\t"<<parent->head().rank()<<"\nadded_rank\t"<<head.rank()-parent->head().rank()<<'\n';
    if (select_weights) {
        const auto& a=head.weights().a;
        cout<<"selected_weights\t"<<count_if(a.begin(),a.end(),[](float x){return x!=0;})<<'\n';
    }
    if (multi) cout<<"sequence_rank\t"<<head.rank()<<'\n';
    else if (margin && !joint) cout<<"margin_target\t"<<rows.front().target<<"\nmargin_sweeps\t"<<steps<<'\n';
    if (seeded) cout<<"seed\t"<<seed<<'\n';
    if (rectified) cout<<"rectified_limits\t"<<guarded.limited<<'\n';
    if (protect) cout<<"protected_targets\t"<<anchors<<"\nprotected_rank\t"<<(rectified ? guarded.max_fixed_rank : constraint.rank())
                     <<"\nmax_protected_logit_drift\t"<<drift<<'\n';
    cout<<setprecision(16)<<"adapter_id\t"<<hex_digest(id)<<"\nparent_id\t"<<hex_digest(restored->parent())
        <<"\nrecipe_id\t"<<hex_digest(data.recipe)<<"\nexamples\t"<<data.examples.size()
        <<"\ntargets\t"<<rows.size()<<"\nsteps\t"<<steps<<"\ninitial_nll\t"<<initial
        <<"\ntraining_nll\t"<<current<<'\n';
} catch(const std::exception& error) {
    std::cerr<<"slie-fit: "<<error.what()<<'\n';
    return 1;
}
