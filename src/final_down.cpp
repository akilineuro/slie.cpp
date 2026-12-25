#include "slie/final_down.hpp"
#include "slie/cpu.hpp"
#include "output_backward.hpp"
#include "parallel.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>

namespace slie {
using namespace std;

vector<double> cpu::output_backward(const Qwen2& model,span<const float> dy) {
    const auto& c=model.config();
    const size_t v=c.vocab,h=c.hidden,n=dy.size()/v;
    if (!n || n>Sequence::prefill_block || dy.size()%v)
        throw invalid_argument("invalid vocabulary gradient size");
    const auto* head=c.tied_output ? "token_embd.weight" : "output.weight";
    // For Q8, partition whole quantization blocks across workers. Each
    // worker decodes only its columns, in vocabulary order, without a
    // synchronization point per weight tile. Private sums avoid cache-line
    // contention at the boundaries of adjacent column ranges.
    constexpr size_t block=32;
    if (h%block==0 && h>=2*block && thread_count()>1 && model.file().tensor(head).type=="Q8_0") {
        vector<double> result(n*h);
        parallel_rows(h/block,[&](size_t first,size_t last) {
            const size_t offset=first*block,width=(last-first)*block;
            constexpr size_t batch=8;
            vector<float> weights(batch*width);
            vector<double> sums(n*width);
            for (size_t base=0;base<v;base+=batch) {
                const size_t count=min(batch,v-base);
                for (size_t i=0;i<count;++i)
                    model.file().decode(head,(base+i)*h+offset,span(weights).subspan(i*width,width));
                for (size_t t=0;t<n;++t) {
                    auto dst=span(sums).subspan(t*width,width);
                    for (size_t i=0;i<count;++i) {
                        const double delta=dy[t*v+base+i];
                        for (size_t j=0;j<width;++j) dst[j]+=delta*weights[i*width+j];
                    }
                }
            }
            for (size_t t=0;t<n;++t)
                copy_n(sums.data()+t*width,width,result.data()+t*h+offset);
        });
        return result;
    }
    // Share a decoded weight tile across targets. Workers own complete rows,
    // preserving vocabulary order and avoiding a parallel floating-point sum.
    const bool parallel=n>=8 && thread_count()>1;
    const size_t tile=parallel ? 256 : 64;
    vector<float> weights(tile*h);
    vector<double> upstream(n*h);
    for (size_t base=0;base<v;base+=tile) {
        size_t count=min(tile,v-base);
        model.file().decode(head,base*h,span(weights).first(count*h));
        auto accumulate_rows=[&](size_t begin,size_t end) {
            for (size_t t=begin;t<end;++t) {
                auto dst=span(upstream).subspan(t*h,h);
                for (size_t i=0;i<count;++i) {
                    double delta=dy[t*v+base+i];
                    for (size_t j=0;j<h;++j) dst[j]+=delta*weights[i*h+j];
                }
            }
        };
        if (parallel) parallel_rows(n,accumulate_rows);
        else accumulate_rows(0,n);
    }
    return upstream;
}

static double objective(const Qwen2& model,span<const Sequence::FinalDownRow> rows,
                       span<const uint32_t> targets,const LoRA& adapter,LoRA::Factors* gradient,bool center,
                       TripleFit matched=TripleFit::None,double* nll=nullptr,span<const size_t> pairs={}) {
    const auto& c=model.config();
    const size_t n=rows.size(),h=c.hidden,v=c.vocab;
    if (!n || n>(pairs.empty() ? Sequence::prefill_block : final_down_pair_limit) || targets.size()!=n ||
        adapter.input()!=c.intermediate || adapter.output()!=h || adapter.rectified())
        throw invalid_argument("invalid final FFN training batch");
    for (size_t t=0;t<n;++t)
        if (rows[t].activation.size()!=c.intermediate || rows[t].residual.size()!=h || targets[t]>=v)
            throw invalid_argument("invalid final FFN training row");

    if (!pairs.empty()) {
        if (pairs.front()!=0 || pairs.size()%2 || center || matched!=TripleFit::None)
            throw invalid_argument("incompatible paired windows");
        for (size_t i=0;i<pairs.size();++i) {
            if (pairs[i]>=n || (i && pairs[i-1]>=pairs[i]))
                throw invalid_argument("invalid window starts");
            if (i%2 && targets[pairs[i-1]]==targets[pairs[i]])
                throw invalid_argument("identical paired labels");
        }
    }
    if (n>Sequence::prefill_block) {
        // Each sub-objective is a token mean. Scale by token count, including
        // the auxiliary pair terms, and publish only after every block succeeds.
        auto boundary=[&](size_t i) { return i==pairs.size() ? n : pairs[i]; };
        for (size_t i=0;i<pairs.size();i+=2)
            if (boundary(i+2)-pairs[i]>Sequence::prefill_block)
                throw invalid_argument("oversized window pair");
        double total=0,ordinary=0;
        LoRA::Factors sum,part;
        if (gradient) sum=adapter.zero_grad();
        for (size_t i=0;i<pairs.size();) {
            const size_t start=pairs[i];
            vector<size_t> local;
            while (i<pairs.size() && boundary(i+2)-start<=Sequence::prefill_block) {
                local.push_back(pairs[i]-start);
                local.push_back(pairs[i+1]-start);
                i+=2;
            }
            const size_t count=boundary(i)-start;
            const double weight=double(count)/double(n);
            double raw=0;
            total+=weight*objective(model,rows.subspan(start,count),targets.subspan(start,count),
                                    adapter,gradient ? &part : nullptr,false,TripleFit::None,&raw,local);
            ordinary+=weight*raw;
            if (gradient) {
                for (size_t j=0;j<sum.a.size();++j) sum.a[j]+=float(weight*part.a[j]);
                for (size_t j=0;j<sum.b.size();++j) sum.b[j]+=float(weight*part.b[j]);
            }
        }
        if (gradient) *gradient=std::move(sum);
        if (nll) *nll=ordinary;
        return total;
    }
    if (center || (matched!=TripleFit::None && matched!=TripleFit::FixedNorm)) {
        if (n%3) throw invalid_argument("incomplete target triple");
        for (size_t t=0;t<n;t+=3)
            if (targets[t]==targets[t+1] || targets[t]==targets[t+2] || targets[t+1]==targets[t+2])
                throw invalid_argument("expected distinct targets per triple");
    }
    vector<float> scale(h),features,adjusted;
    model.file().decode("output_norm.weight",0,scale);
    features.reserve(n*h);
    for (const auto& row:rows) {
        auto x=row.residual;
        adapter.add(row.activation,x);
        auto normalized=cpu::rms_norm(x,scale,c.rms_epsilon);
        features.insert(features.end(),normalized.begin(),normalized.end());
        if (gradient) adjusted.insert(adjusted.end(),x.begin(),x.end());
    }
    auto logits=output_logits(model,Precision::Float,features);
    vector<float> dy(gradient ? logits.size() : 0);
    double loss=0;
    for (size_t t=0;t<n;++t)
        loss+=cross_entropy(span(logits).subspan(t*v,v),targets[t],
                            gradient ? span(dy).subspan(t*v,v) : span<float>{}).nll;
    if (nll) *nll=loss/double(n);
    // Both gaps use the same orientation. Reward instruction contrast
    // independently of the shared preference, with a bounded bias gradient.
    for (size_t i=0;i<pairs.size();i+=2) {
        const size_t a=pairs[i]*v,b=pairs[i+1]*v;
        const auto x=targets[pairs[i]],y=targets[pairs[i+1]];
        const double left=double(logits[a+x])-logits[a+y];
        const double right=double(logits[b+x])-logits[b+y];
        const double mean=(left+right)/2.,deficit=2.-(left-right)/2.;
        const double scale=hypot(1.,mean),e=exp(-abs(deficit));
        loss+=2.*(max(0.,deficit)+log1p(e))+.5*(scale-1.);
        if (gradient) {
            const double contrast=(deficit>=0 ? 1. : e)/(1.+e);
            const double bias=.25*mean/scale;
            const float ga=float(bias-contrast),gb=float(bias+contrast);
            dy[a+x]+=ga; dy[a+y]-=ga;
            dy[b+x]+=gb; dy[b+y]-=gb;
        }
    }
    if (matched==TripleFit::Margin) {
        // Penalize each decision independently. At ties, split the subgradient
        // evenly so the order of the other two instructions has no effect.
        constexpr double weight=4./3.;
        for (size_t t=0;t<n;++t) {
            const auto a=targets[t-t%3+(t+1)%3],b=targets[t-t%3+(t+2)%3];
            const auto offset=t*v;
            const double left=logits[offset+a],right=logits[offset+b];
            const double gap=1.+max(left,right)-logits[offset+targets[t]];
            const double e=exp(-abs(gap));
            loss+=weight*(max(0.,gap)+log1p(e));
            if (gradient) {
                const float g=float(weight*(gap>=0 ? 1. : e)/(1.+e));
                dy[offset+targets[t]]-=g;
                if (left>=right) dy[offset+a]+=left==right ? g/2 : g;
                if (right>=left) dy[offset+b]+=left==right ? g/2 : g;
            }
        }
    }
    if (matched==TripleFit::Assignment) {
        // Each permutation uses every candidate once, so a token-wide
        // preference cancels. The identity permutation pairs each row with
        // its own target. Subtract its score before the stable log-sum-exp.
        constexpr double weight=4.;
        constexpr size_t orders[6][3]={{0,1,2},{0,2,1},{1,0,2},{1,2,0},{2,0,1},{2,1,0}};
        for (size_t t=0;t<n;t+=3) {
            array<double,6> scores{};
            for (size_t k=0;k<6;++k)
                for (size_t i=0;i<3;++i) {
                    auto row=span(logits).subspan((t+i)*v,v);
                    scores[k]+=double(row[targets[t+orders[k][i]]])-row[targets[t+i]];
                }
            double peak=*max_element(scores.begin(),scores.end()),sum=0;
            for (auto& score:scores) sum+=(score=exp(score-peak));
            loss+=weight*(peak+log(sum));
            if (gradient) for (size_t i=0;i<3;++i) {
                double g[3]{};
                for (size_t k=0;k<6;++k) g[orders[k][i]]+=scores[k]/sum;
                g[i]-=1;
                for (size_t j=0;j<3;++j)
                    dy[(t+i)*v+targets[t+j]]+=float(weight*g[j]);
            }
        }
    }
    const auto* head=c.tied_output ? "token_embd.weight" : "output.weight";
    if (center) {
        // The mean change of each selected logit equals its output weight
        // dotted with the mean change of the normalized features. Bias cancels.
        vector<float> weight(h);
        vector<double> change(h);
        for (size_t t=0;t<n;t+=3) {
            fill(change.begin(),change.end(),0.);
            for (size_t i=t;i<t+3;++i) {
                auto original=cpu::rms_norm(rows[i].residual,scale,c.rms_epsilon);
                for (size_t j=0;j<h;++j)
                    change[j]+=(double(features[i*h+j])-original[j])/3.;
            }
            double shift[3]{},mean=0;
            for (size_t k=0;k<3;++k) {
                model.file().decode(head,size_t(targets[t+k])*h,weight);
                for (size_t j=0;j<h;++j) shift[k]+=change[j]*weight[j];
                mean+=shift[k]/3.;
            }
            // The outer loss divides by n = 3 * group count. Each row
            // gets the same derivative, and centered shifts sum to zero.
            for (size_t k=0;k<3;++k) {
                double d=shift[k]-mean;
                loss+=1.5*d*d;
                if (gradient)
                    for (size_t i=t;i<t+3;++i) dy[i*v+targets[t+k]]+=float(d);
            }
        }
        if (!isfinite(loss)) throw domain_error("nonfinite triple objective");
    }
    if (!gradient) return loss/double(n);

    auto upstream=cpu::output_backward(model,dy);
    auto grad=adapter.zero_grad();
    vector<float> dx(h);
    for (size_t t=0;t<n;++t) {
        auto x=span(adjusted).subspan(t*h,h);
        auto g=span(upstream).subspan(t*h,h);
        double squares=0,dot=0;
        for (size_t j=0;j<h;++j) {
            squares+=double(x[j])*x[j];
            g[j]*=scale[j];
            dot+=g[j]*x[j];
        }
        // Backpropagate through the final RMS normalization before LoRA.
        const double inv=1/sqrt(squares/double(h)+c.rms_epsilon);
        const double corr=dot*inv*inv/double(h);
        for (size_t j=0;j<h;++j) dx[j]=float((g[j]-x[j]*corr)*inv/double(n));
        adapter.backward(rows[t].activation,dx,grad);
    }
    *gradient=std::move(grad);
    return loss/double(n);
}

double final_down_loss(const Qwen2& model,span<const Sequence::FinalDownRow> rows,
                       span<const uint32_t> targets,const LoRA& adapter,LoRA::Factors* gradient) {
    return objective(model,rows,targets,adapter,gradient,false);
}

double paired_window_loss(const Qwen2& model,span<const Sequence::FinalDownRow> rows,
                          span<const uint32_t> targets,const LoRA& adapter,
                          span<const size_t> starts,LoRA::Factors* gradient) {
    if (starts.empty()) throw invalid_argument("expected paired window starts");
    return objective(model,rows,targets,adapter,gradient,false,TripleFit::None,nullptr,starts);
}

double centered_triple_loss(const Qwen2& model,span<const Sequence::FinalDownRow> rows,
                            span<const uint32_t> targets,const LoRA& adapter,LoRA::Factors* gradient) {
    return objective(model,rows,targets,adapter,gradient,true);
}

double assignment_triple_loss(const Qwen2& model,span<const Sequence::FinalDownRow> rows,
                              span<const uint32_t> targets,const LoRA& adapter,LoRA::Factors* gradient) {
    return objective(model,rows,targets,adapter,gradient,false,TripleFit::Assignment);
}

double margin_triple_loss(const Qwen2& model,span<const Sequence::FinalDownRow> rows,
                              span<const uint32_t> targets,const LoRA& adapter,LoRA::Factors* gradient) {
    return objective(model,rows,targets,adapter,gradient,false,TripleFit::Margin);
}

namespace {
using Row = Sequence::FinalDownRow;

// Two passes keep the new component nearly orthogonal even on similar prefixes.
class ReplayBasis {
    vector<vector<double>> basis;
    void project(vector<double>& v) const {
        for (int pass=0;pass<2;++pass) for (const auto& q:basis) {
            double dot=0;
            for (size_t i=0;i<v.size();++i) dot+=v[i]*q[i];
            for (size_t i=0;i<v.size();++i) v[i]-=dot*q[i];
        }
    }
public:
    ReplayBasis(span<const Row> rows,size_t width) {
        for (const auto& row:rows) {
            if (row.activation.size()!=width) throw invalid_argument("wrong replay activation width");
            vector<double> v(row.activation.begin(),row.activation.end());
            project(v);
            double norm=0;
            for (double x:v) norm+=x*x;
            if (!isfinite(norm)) throw invalid_argument("nonfinite replay activation");
            if (norm<=1e-16) continue; // Duplicate or zero rows are checked again after fitting.
            for (double& x:v) x/=sqrt(norm);
            basis.push_back(std::move(v));
        }
    }

    // Rotate the seeded input factors into the target activation span left
    // after replay projection. Preserve each constrained row's initial norm.
    // B is still zero, so this cannot change the starting logits.
    LoRA initialize_targets(const LoRA& delta,span<const Row> targets) const {
        vector<vector<double>> directions;
        for (const auto& row:targets) {
            vector<double> v(row.activation.begin(),row.activation.end());
            project(v);
            for (int pass=0;pass<2;++pass) for (const auto& q:directions) {
                double dot=0;
                for (size_t j=0;j<v.size();++j) dot+=v[j]*q[j];
                for (size_t j=0;j<v.size();++j) v[j]-=dot*q[j];
            }
            double square=0;
            for (double x:v) square+=x*x;
            if (!isfinite(square)) throw invalid_argument("nonfinite target activation");
            if (square<=1e-16) continue;
            for (auto& x:v) x/=sqrt(square);
            directions.push_back(std::move(v));
        }
        if (directions.empty()) throw invalid_argument("no target directions outside replay");
        auto factors=delta.weights();
        for (size_t i=0;i<delta.rank();++i) {
            auto row=span(factors.a).subspan(i*delta.input(),delta.input());
            vector<double> v(row.size());
            for (const auto& q:directions) {
                double dot=0;
                for (size_t j=0;j<v.size();++j) dot+=row[j]*q[j];
                for (size_t j=0;j<v.size();++j) v[j]+=dot*q[j];
            }
            project(v);
            double before=0,after=0;
            for (size_t j=0;j<v.size();++j) {
                before+=double(row[j])*row[j];
                after+=v[j]*v[j];
            }
            if (!(after>1e-20)) throw invalid_argument("degenerate target projection");
            const double ratio=sqrt(before/after);
            for (size_t j=0;j<v.size();++j) row[j]=float(v[j]*ratio);
        }
        return LoRA(delta.input(),delta.output(),delta.rank(),delta.alpha(),std::move(factors));
    }

    LoRA constrain(LoRA delta) const {
        if (basis.empty()) return delta;
        auto f=delta.weights();
        for (size_t i=0;i<delta.rank();++i) {
            auto row=span(f.a).subspan(i*delta.input(),delta.input());
            vector<double> v(row.begin(),row.end());
            project(v);
            copy(v.begin(),v.end(),row.begin());
        }
        return LoRA(delta.input(),delta.output(),delta.rank(),delta.alpha(),std::move(f));
    }
};

// ||BA||_F squared = trace((B^T B)(A A^T)). Only called on unit-scale deltas.
double matrix_norm(const LoRA& delta) {
    auto& f=delta.weights();
    double square=0;
    for (size_t r=0;r<delta.rank();++r) for (size_t s=0;s<delta.rank();++s) {
        double a=0,b=0;
        for (size_t j=0;j<delta.input();++j)
            a+=double(f.a[r*delta.input()+j])*f.a[s*delta.input()+j];
        for (size_t i=0;i<delta.output();++i)
            b+=double(f.b[i*delta.rank()+r])*f.b[i*delta.rank()+s];
        square+=a*b;
    }
    if (!(square>0 && isfinite(square))) throw runtime_error("invalid update norm");
    return sqrt(square);
}

LoRA combine(const LoRA& parent,const LoRA& delta) {
    const auto rank=parent.rank()+delta.rank();
    LoRA::Factors f;
    f.a=parent.weights().a;
    f.a.insert(f.a.end(),delta.weights().a.begin(),delta.weights().a.end());
    f.b.reserve(rank*parent.output());
    for (size_t i=0;i<parent.output();++i)
        for (auto* l:{&parent,&delta}) {
            auto row=span(l->weights().b).subspan(i*l->rank(),l->rank());
            f.b.insert(f.b.end(),row.begin(),row.end());
        }
    return LoRA(parent.input(),parent.output(),rank,float(rank),std::move(f));
}
}

FinalDownFit extend_final_down(const Qwen2& model,const LoRA* parent,span<const Row> rows,
                              span<const uint32_t> targets,span<const Row> replay,
                              double stop_loss,uint64_t seed,bool center_triples,TripleFit matched,bool extended_replay,span<const size_t> pair_starts,bool target_init) {
    if (matched!=TripleFit::None && (parent || center_triples ||
            (matched!=TripleFit::Plain && matched!=TripleFit::Assignment && matched!=TripleFit::Margin
             && matched!=TripleFit::FixedNorm)))
        throw invalid_argument("invalid matched training configuration");
    if (center_triples && parent) throw invalid_argument("triple training requires frozen base");
    const auto& c=model.config();
    constexpr size_t increment=4, max_rank=32;
    if (rows.empty() || rows.size()>(pair_starts.empty() ? Sequence::prefill_block : final_down_pair_limit) || rows.size()!=targets.size()
            || replay.size()>(extended_replay ? final_down_extended_limit : final_down_replay_limit) || !isfinite(stop_loss) || stop_loss<0
            || (parent && (parent->rectified() || parent->input()!=c.intermediate
                || parent->output()!=c.hidden || parent->rank()>max_rank-increment
                || parent->alpha()!=float(parent->rank()))))
        throw invalid_argument("invalid final FFN update");
    for (size_t i=0;i<rows.size();++i)
        if (rows[i].activation.size()!=c.intermediate || rows[i].residual.size()!=c.hidden
                || targets[i]>=c.vocab) throw invalid_argument("invalid final FFN example");
    ReplayBasis basis(replay,c.intermediate);
    vector<Row> shifted(rows.begin(),rows.end());
    if (parent) for (auto& row:shifted) parent->add(row.activation,row.residual);
    auto delta=basis.constrain(LoRA(c.intermediate,c.hidden,increment,increment,seed));
    if (target_init) delta=basis.initialize_targets(delta,rows);
    auto grad=delta.zero_grad();
    double initial=0;
    double current=objective(model,shifted,targets,delta,&grad,center_triples,matched,&initial,pair_starts);
    const double starting=current;
    unsigned steps=0;
    for (;steps<24 && (matched!=TripleFit::None || current>stop_loss);++steps) {
        auto trial=basis.constrain(delta.updated(grad,0.2,1));
        double next=objective(model,shifted,targets,trial,&grad,center_triples,matched,nullptr,pair_starts);
        if (!(next<current)) break;
        delta=std::move(trial);
        current=next;
    }
    double norm=0;
    if (matched!=TripleFit::None) {
        auto factors=delta.weights();
        const double ratio=triple_update_norm/matrix_norm(delta);
        for (auto& value:factors.b) value=float(value*ratio);
        delta=LoRA(delta.input(),delta.output(),delta.rank(),delta.alpha(),std::move(factors));
        norm=matrix_norm(delta);
        if (abs(norm-triple_update_norm)>1e-7) throw runtime_error("unmatched update size");
    }
    auto result=parent ? combine(*parent,delta) : std::move(delta);
    // Re-evaluate the actual combined factors because addition rounds differently.
    double loss=0;
    double final_objective=objective(model,rows,targets,result,nullptr,center_triples,matched,&loss,pair_starts);
    if ((matched!=TripleFit::None || !pair_starts.empty()) && !(final_objective<starting))
        throw runtime_error("normalized objective did not improve");
    if (!steps || !(loss<initial)) throw runtime_error("no improving final FFN update");
    double drift=0;
    for (const auto& row:replay) {
        vector<float> before(c.hidden),after(c.hidden);
        if (parent) parent->add(row.activation,before);
        result.add(row.activation,after);
        for (size_t i=0;i<c.hidden;++i)
            drift=max(drift,abs(double(after[i])-before[i]));
    }
    if (!(drift<1e-4)) throw runtime_error("final FFN replay drift");
    return {std::move(result),initial,loss,drift,steps,final_objective,starting,norm};
}
}
