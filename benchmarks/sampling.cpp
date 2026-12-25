// Isolate greedy selection from projection, tokenization and scheduling.
#include "slie/sampling.hpp"
#include <algorithm>
#include <chrono>
#include <iostream>
#include <random>
#include <vector>

int main() {
    constexpr std::size_t vocab=151936, rows=16, rounds=64;
    std::mt19937 rng(42);
    std::uniform_real_distribution<float> draw(-16.f,16.f);
    std::vector<std::vector<float>> scores(rows,std::vector<float>(vocab));
    std::vector<std::uint32_t> expected;
    for (auto& row:scores) {
        for (auto& value:row) value=draw(rng);
        expected.push_back(static_cast<std::uint32_t>(std::max_element(row.begin(),row.end())-row.begin()));
    }
    slie::Sampler sampler;
    using Clock=std::chrono::steady_clock;
    std::cout<<"trial,vocab,rows,selections,us_per_selection\n";
    for (int trial=0;trial<=7;++trial) {
        auto start=Clock::now();
        for (std::size_t i=0;i<rounds;++i)
            for (std::size_t j=0;j<rows;++j)
                if (sampler.sample(scores[j])!=expected[j]) return 1;
        auto us=std::chrono::duration<double,std::micro>(Clock::now()-start).count();
        if (trial) std::cout<<trial<<','<<vocab<<','<<rows<<','<<rows*rounds<<','<<us/(rows*rounds)<<'\n';
    }
}
