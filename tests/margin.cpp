#include "../src/margin.hpp"
#include "../src/weight_selection.hpp"
#include <array>
#include <limits>

using slie::MarginFit;
using Pair=std::array<float,2>;
void require(bool value) {
    if (!value) throw std::runtime_error("incorrect margin solution");
}
void reject(auto f) {
    try { f(); } catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("invalid constraint accepted");
}
int main() {
    // Coordinate selection follows the measurements even after a permutation.
    for (size_t offset : {0U,3U}) {
        slie::training::WeightSelection debug(8);
        std::array<float,8> repair{},guard{};
        repair.fill(1);
        guard.fill(1);
        for (size_t i=offset;i<offset+3;++i) guard[i]=-1;
        reject([&]{debug.select();});
        reject([&]{debug.repair(repair,0);});
        reject([&]{debug.protect(Pair{1,2});});
        debug.repair(repair,1);
        debug.protect(guard);
        require(debug.select()==std::vector<size_t>{offset,offset+1,offset+2});
    }
    slie::training::WeightSelection flat(2);
    flat.repair(Pair{1,1},2);
    flat.protect(Pair{1,1});
    bool refused=false;
    try {flat.select();} catch (const std::runtime_error&) {refused=true;}
    require(refused);
    unsigned sweeps=0;
    MarginFit fit;
    reject([&]{fit.solve(sweeps);});
    reject([&]{fit.add(Pair{},1);});
    reject([&]{fit.add(Pair{1,2},0);});
    reject([&]{fit.add(Pair{1,2},std::numeric_limits<double>::infinity());});
    reject([&]{fit.add(Pair{1,std::numeric_limits<float>::quiet_NaN()},1);});
    fit.add(Pair{1,0},2);
    reject([&]{fit.add(std::array<float,1>{1},1);});
    fit.add(Pair{1,1},3);
    fit.add(Pair{2,0},1); // Inactive constraint.
    auto w=fit.solve(sweeps);
    require(sweeps>1 && std::abs(w[0]-2)<1e-5 && std::abs(w[1]-1)<1e-5);
    require(fit.solve(sweeps)==w);
    // Close normals converge slowly under coordinate updates. The exact
    // intersection is (1,epsilon/2) with both multipliers positive.
    constexpr float epsilon=.001f;
    bool refined=false;
    MarginFit correlated;
    correlated.add(Pair{1,0},1);
    correlated.add(Pair{1,epsilon},1+double(epsilon)*epsilon/2);
    auto joint=correlated.solve(sweeps,&refined);
    require(sweeps==1024 && refined && joint[0]==1 && std::abs(joint[1]-epsilon/2)<1e-8f);
    require(correlated.solve(sweeps)==joint);
    MarginFit local,guards,wrong_width;
    local.add(Pair{1,0},1);
    guards.add(Pair{1,epsilon},1+double(epsilon)*epsilon/2);
    wrong_width.add(std::array<float,1>{1},1);
    reject([&]{local.solve(sweeps,nullptr,nullptr,&wrong_width);});
    require(local.solve(sweeps,&refined,nullptr,&guards)==joint && refined && sweeps==1024);
    require(local.solve(sweeps)==std::vector<float>({1,0}));
    MarginFit bounded;
    bounded.add(Pair{1,1},4);
    bounded.limit(Pair{2,0},2);
    bounded.limit(Pair{0,1},5);
    auto limited=bounded.solve(sweeps);
    require(std::abs(limited[0]-1)<1e-5 && std::abs(limited[1]-3)<1e-5);
    reject([&]{bounded.limit(Pair{1,1},-1);});
    MarginFit narrow;
    narrow.add(Pair{1,0},1);
    narrow.limit(Pair{1,epsilon},1-double(epsilon)*epsilon/2);
    auto corner=narrow.solve(sweeps,&refined);
    require(refined && corner[0]==1 && std::abs(corner[1]+epsilon/2)<1e-8f);
    MarginFit suffix;
    suffix.add(Pair{0,1},2);
    require(local.solve(sweeps,&refined,nullptr,&suffix)==std::vector<float>({1,2}) && !refined);
    // Make the second inequality strict enough to render the first inactive.
    MarginFit redundant;
    redundant.add(Pair{1,0},1);
    redundant.add(Pair{1,epsilon},1+2*double(epsilon)*epsilon);
    auto single=redundant.solve(sweeps,&refined);
    require(refined && single[0]>1 && std::abs(single[1]-epsilon*single[0])<1e-8f);
    // Each independent pair has the previous analytic solution. The warm
    // start includes 36 redundant constraints, removed one per QR pass.
    MarginFit many;
    for (size_t i=0;i<36;++i) {
        std::array<float,72> row{};
        row[2*i]=1;
        many.add(row,1);
        row[2*i+1]=epsilon;
        many.add(row,1+2*double(epsilon)*epsilon);
    }
    unsigned passes=0;
    auto extended=many.solve(sweeps,&refined,&passes);
    require(refined && passes==37 && extended.size()==72);
    for (size_t j=0;j<extended.size();++j) require(std::abs(extended[j]-single[j%2])<1e-7f);
    fit.solve(sweeps,&refined,&passes);
    require(!refined && passes==0);
    MarginFit scaled;
    scaled.add(Pair{0,2},6);
    scaled.add(Pair{0,1},3);
    require(scaled.solve(sweeps)==std::vector<float>({0,3}));
    scaled.add(Pair{0,-1},1);
    try { scaled.solve(sweeps); } catch (const std::runtime_error&) {return 0;}
    return 1;
}
