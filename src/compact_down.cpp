// Offline truncation of the appended part of a final FFN adapter chain.
#include "slie/adapter.hpp"
#include <algorithm>
#include <charconv>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string_view>

using namespace slie;
namespace {
using Row=std::vector<double>;
double dot(const Row& a,const Row& b) {
    return std::inner_product(a.begin(),a.end(),b.begin(),0.0);
}
void rotate(Row& a,Row& b,double c,double s) {
    for (std::size_t i=0;i<a.size();++i) {
        const double x=a[i],y=b[i];
        a[i]=c*x-s*y;
        b[i]=s*x+c*y;
    }
}

void extension(const FinalDownAdapter& parent,const FinalDownAdapter& child) {
    const auto& p=parent.down();
    const auto& q=child.down();
    if (child.parent()!=parent.id() || q.rank()<=p.rank())
        throw std::invalid_argument("expected a chain of rank extensions");
    if (std::memcmp(p.weights().a.data(),q.weights().a.data(),p.weights().a.size()*sizeof(float)))
        throw std::invalid_argument("inherited A changed");
    for (std::size_t i=0;i<p.output();++i)
        if (std::memcmp(p.weights().b.data()+i*p.rank(),q.weights().b.data()+i*q.rank(),p.rank()*sizeof(float)))
            throw std::invalid_argument("inherited B changed");
}

struct Component { Row a,b; double energy=0; };

LoRA compact(const LoRA& base,const LoRA& source,std::size_t rank) {
    const auto k=base.rank(),x=base.input(),y=base.output();
    if (rank<=k || rank>=source.rank()) throw std::invalid_argument("rank must lie between parent and source");
    std::vector<Component> parts;
    // Reorthogonalized QR of A^T. Move the triangular factor into B.
    for (std::size_t j=k;j<source.rank();++j) {
        const auto row=std::span(source.weights().a).subspan(j*x,x);
        Row a(row.begin(),row.end()),b(y);
        for (std::size_t i=0;i<y;++i) b[i]=source.weights().b[i*source.rank()+j];
        const double initial=std::sqrt(dot(a,a));
        for (int pass=0;pass<2;++pass)
            for (auto& p:parts) {
                const double d=dot(a,p.a);
                for (std::size_t i=0;i<x;++i) a[i]-=d*p.a[i];
                for (std::size_t i=0;i<y;++i) p.b[i]+=d*b[i];
            }
        const double len=std::sqrt(dot(a,a));
        if (len<=initial*1e-14) continue;
        for (double& v:a) v/=len;
        for (double& v:b) v*=len;
        parts.push_back({std::move(a),std::move(b)});
    }
    // One-sided Jacobi SVD. Rotate both factors together to preserve BA.
    bool done=false;
    for (unsigned sweep=0;sweep<80 && !done;++sweep) {
        done=true;
        for (std::size_t i=0;i<parts.size();++i)
            for (std::size_t j=i+1;j<parts.size();++j) {
                auto& p=parts[i]; auto& q=parts[j];
                const double u=dot(p.b,p.b),v=dot(q.b,q.b),w=dot(p.b,q.b);
                if (std::abs(w)<=1e-13*std::sqrt(u)*std::sqrt(v)) continue;
                const double z=(v-u)/(2*w);
                const double t=std::copysign(1.0,z)/(std::abs(z)+std::hypot(1.0,z));
                const double c=1/std::hypot(1.0,t),s=t*c;
                rotate(p.b,q.b,c,s);
                rotate(p.a,q.a,c,s);
                done=false;
            }
    }
    if (!done) throw std::runtime_error("SVD failed to converge");
    for (auto& p:parts) p.energy=dot(p.b,p.b);
    std::stable_sort(parts.begin(),parts.end(),[](const Component& a,const Component& b) {
        return a.energy>b.energy;
    });
    LoRA::Factors f;
    f.a=base.weights().a;
    f.a.resize(rank*x);
    f.b.resize(rank*y);
    for (std::size_t i=0;i<y;++i)
        std::copy_n(base.weights().b.data()+i*k,k,f.b.data()+i*rank);
    // Split each retained singular value evenly across the FP32 factors.
    auto narrow=[](double v) {
        if (!std::isfinite(v) || std::abs(v)>std::numeric_limits<float>::max())
            throw std::overflow_error("compressed factor overflow");
        return static_cast<float>(v);
    };
    for (std::size_t j=0;j<std::min(parts.size(),rank-k);++j) {
        const auto& p=parts[j];
        if (p.energy==0) continue;
        const double scale=std::sqrt(std::sqrt(p.energy));
        for (std::size_t i=0;i<x;++i) f.a[(k+j)*x+i]=narrow(p.a[i]*scale);
        for (std::size_t i=0;i<y;++i) f.b[i*rank+k+j]=narrow(p.b[i]/scale);
    }
    return LoRA(x,y,rank,static_cast<float>(rank),std::move(f));
}
}

int main(int argc,char** argv) try {
    if (argc<6 || argc>36)
        throw std::invalid_argument("usage: slie-compact-down MODEL OUTPUT RANK PARENT CHILD [CHILD ...]");
    const std::string_view text(argv[3]);
    unsigned rank=0;
    const auto [end,error]=std::from_chars(text.data(),text.data()+text.size(),rank);
    if (error!=std::errc{} || end!=text.data()+text.size() || !rank || rank>=32)
        throw std::invalid_argument("invalid compact rank");
    Qwen2 model(argv[1]);
    const auto parent=FinalDownAdapter::load(model,argv[4]);
    auto tip=parent;
    for (int i=5;i<argc;++i) {
        auto next=FinalDownAdapter::load(model,argv[i]);
        extension(*tip,*next);
        tip=std::move(next);
    }
    auto result=compact(parent->down(),tip->down(),rank);
    const auto label="compact-down-v1/"+hex_digest(parent->id())+"/"+hex_digest(tip->id())+
                     "/"+std::to_string(rank)+"\n";
    const auto recipe=sha256({reinterpret_cast<const std::uint8_t*>(label.data()),label.size()});
    const auto id=FinalDownAdapter::save(model,argv[2],result,recipe,parent->id());
    const auto saved=FinalDownAdapter::load(model,argv[2]);
    if (saved->id()!=id || saved->parent()!=parent->id() || saved->recipe()!=recipe ||
        saved->down().weights().a!=result.weights().a || saved->down().weights().b!=result.weights().b)
        throw std::runtime_error("compressed adapter readback mismatch");
    std::cout<<"adapter_id\t"<<hex_digest(id)<<"\nrank\t"<<rank<<'\n';
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
