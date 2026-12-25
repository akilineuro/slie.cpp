#include "slie/sequence.hpp"
#include <cmath>
#include <algorithm>
#include <stdexcept>
#include <limits>

using namespace slie;
using Vec = std::vector<float>;
void close(const Vec& a, const Vec& b) {
    if (a.size() != b.size()) throw std::runtime_error("wrong extent");
    for (size_t i = 0; i < a.size(); ++i)
        if (!(std::abs(a[i]-b[i]) < 1e-5f)) throw std::runtime_error("wrong component");
}
void rejects(auto f) {
    try { f(); } catch (const std::logic_error&) { return; }
    throw std::runtime_error("missing rejection");
}

int main() {
    Vec x{1,2,3,4,5,6,7,8}, y = x;
    cpu::rope(y,4,0,100);
    close(x,y);
    cpu::rope(y,4,1,100);
    auto c = std::cos(1.f), s = std::sin(1.f);
    auto d = std::cos(.1f), t = std::sin(.1f);
    close(y,{c-3*s,2*d-4*t,s+3*c,2*t+4*d,5*c-7*s,6*d-8*t,5*s+7*c,6*t+8*d});
    rejects([&]{cpu::rope(x,3,1,100);});
    Vec scores{10000,10000,-10000};
    cpu::softmax(scores);
    close(scores,{.5f,.5f,0});
    rejects([]{ cpu::softmax({}); });
    Vec q{1,0,-1,0,0,1,0,-1}, k{0,0,0,0,1,0,0,1}, v{2,4,8,10,6,8,12,14};
    float p = 1.f/(1.f+std::exp(-1.f/std::sqrt(2.f)));
    close(cpu::attention(q,k,v,2,2),{2+4*p,4+4*p,6-4*p,8-4*p,8+4*p,10+4*p,12-4*p,14-4*p});
    close(cpu::attention(q,std::span(k).first(4),std::span(v).first(4),2,2),{2,4,2,4,8,10,8,10});
    rejects([&]{ cpu::attention(q,k,v,2,3); });
    rejects([&]{ cpu::attention(q,k,{},2,2); });
    // Each grouped head must give exactly the same result as a single
    // query head using its own copy of the causal key and value rows.
    for (size_t group : {1,4,5,6,7,8,9}) {
        for (size_t n : {15,16,127,128,129,511,512,513,1025}) {
            const size_t width=group==7 ? 64 : 11;
            const size_t stride=2*width;
            Vec queries(group*stride),keys(n*stride),values(n*stride);
            for (size_t i=0;i<queries.size();++i) queries[i]=float(std::cos(.13*i));
            for (size_t i=0;i<keys.size();++i) {
                keys[i]=float(std::sin(.37*i)*3);
                values[i]=float(std::cos(.23*i));
            }
            auto result=cpu::attention(queries,keys,values,width,2);
            for (size_t g=0;g<2;++g) {
                Vec ks(n*width),vs(n*width);
                for (size_t i=0;i<n;++i) {
                    std::copy_n(&keys[i*stride+g*width],width,&ks[i*width]);
                    std::copy_n(&values[i*stride+g*width],width,&vs[i*width]);
                }
                for (size_t h=0;h<group;++h) {
                    const auto offset=(g*group+h)*width;
                    auto ref=cpu::attention(std::span(queries).subspan(offset,width),ks,vs,width,1);
                    if (!std::equal(ref.begin(),ref.end(),result.data()+offset))
                        throw std::runtime_error("grouped attention changed a head");
                }
            }
        }
    }
    // An invalid score in the final shard must reach the caller. Other
    // tasks finish before temporary storage is destroyed or reused.
    {
        Vec query(14*11,1.f),keys(129*22,1.f),values(129*22,2.f);
        query.back()=std::numeric_limits<float>::infinity();
        rejects([&]{cpu::attention(query,keys,values,11,2);});
        query.back()=1.f;
        close(cpu::attention(query,keys,values,11,2),Vec(query.size(),2.f));
    }
    // Independent dense attention reference. Head maxima move in opposite directions.
    for (size_t n : {511,512,513,1024,1025,32768}) {
        Vec keys(n*4), values(n*4), expected(q.size());
        for (size_t i=0; i<keys.size(); ++i) {
            keys[i]=float(std::sin(i*0.1)*4 + double(i)/n);
            values[i]=float(std::cos(i*0.3));
        }
        keys[0]=-10000;
        keys[4*n-4]=10000;
        for (size_t h=0; h<4; ++h) {
            std::vector<double> scores(n);
            size_t start=h/2*2;
            for (size_t t=0; t<n; ++t) {
                auto i=t*4+start;
                scores[t]=(q[h*2]*keys[i]+q[h*2+1]*keys[i+1])/std::sqrt(2.);
            }
            double peak=*std::max_element(scores.begin(),scores.end());
            double denom=0, a=0, b=0;
            for (size_t t=0; t<n; ++t) {
                double weight=std::exp(scores[t]-peak);
                denom+=weight;
                a+=weight*values[t*4+start];
                b+=weight*values[t*4+start+1];
            }
            expected[h*2]=float(a/denom);
            expected[h*2+1]=float(b/denom);
        }
        close(cpu::attention(q,keys,values,2,2),expected);
    }
}
