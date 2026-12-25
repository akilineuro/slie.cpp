// Isolate target solves and normalized replay storage from model capture.
#include "../src/margin.hpp"
#include "../src/parallel.hpp"
#include <chrono>
#include <charconv>
#include <string_view>
#include <iostream>
#include <random>
#include <tuple>

namespace {
using namespace slie;
constexpr size_t width=896,outputs=8,guards=512;
using Row=std::vector<float>;
using Result=std::tuple<Row,unsigned,unsigned,bool>;

auto measure(const std::vector<Row>& replay,bool shared) {
    auto start=std::chrono::steady_clock::now();
    MarginFit fixed;
    if (shared) for (const auto& x:replay) fixed.add(x,0.2);
    std::vector<Result> out(outputs);
    auto solve=[&](size_t begin,size_t end) {
        for (size_t i=begin;i<end;++i) {
            MarginFit fit;
            Row x(width);
            x[0]=1;
            fit.add(x,1);
            x[i+1]=.001f;
            fit.add(x,1+double(x[i+1])*x[i+1]/2);
            if (!shared) for (const auto& guard:replay) fit.add(guard,0.2);
            auto& [weights,sweeps,passes,refined]=out[i];
            weights=fit.solve(sweeps,&refined,&passes,shared ? &fixed : nullptr);
            if (!refined || sweeps!=1024 || passes!=1 || weights[0]!=1 ||
                std::abs(weights[i+1]-.0005f)>1e-8f)
                throw std::runtime_error("wrong margin solution");
        }
    };
    if (shared) cpu::parallel_rows(outputs,solve);
    else solve(0,outputs);
    auto elapsed=std::chrono::duration<double>(std::chrono::steady_clock::now()-start);
    std::cout<<(shared ? "shared" : "independent")<<" "<<elapsed.count()<<" s\n"<<std::flush;
    return out;
}
}

int main(int argc,char** argv) {
    std::mt19937 rng(452);
    std::vector<Row> replay(guards,Row(width));
    for (auto& row:replay) {
        row[0]=1;
        for (size_t j=outputs+1;j<width;++j) row[j]=float(int(rng()%100)-50)/100.f;
    }
    std::cout<<"threads "<<cpu::thread_count()<<", normalized replay bytes "
             <<guards*width*sizeof(double)<<'\n';
    if (argc!=1) {
        if (argc!=3 || std::string_view(argv[1])!="--load-seconds") return 2;
        const std::string_view arg=argv[2];
        unsigned seconds=0;
        auto [end,ec]=std::from_chars(arg.data(),arg.data()+arg.size(),seconds);
        if (ec!=std::errc{} || end!=arg.data()+arg.size() || !seconds || seconds>600) return 2;
        const auto until=std::chrono::steady_clock::now()+std::chrono::seconds(seconds);
        std::cout<<"ready"<<std::endl;
        const auto reference=measure(replay,true);
        while (std::chrono::steady_clock::now()<until)
            if (measure(replay,true)!=reference) throw std::runtime_error("solver outputs differ");
        return 0;
    }
    const auto expected=measure(replay,false);
    for (bool shared:{true,true,false})
        if (expected!=measure(replay,shared)) throw std::runtime_error("solver outputs differ");
}
