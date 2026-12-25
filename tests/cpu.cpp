#include "../src/parse_float.hpp"
#include "slie/sampling.hpp"
#include "slie/cpu.hpp"
#include "../src/swiglu.hpp"
#include "../src/parallel.hpp"
#include <vector>
#include <cmath>
#include <bit>
#include <algorithm>
#include <limits>
#include <stdexcept>

using namespace slie::cpu;
using Vec = std::vector<float>;

static void rejects(auto action) {
    try { action(); }
    catch (const std::invalid_argument&) { return; }
    throw std::runtime_error("expected invalid argument");
}

static void check_swiglu() {
    std::mt19937 rng(88);
    std::uniform_real_distribution<float> draw(-12.f,12.f);
    Vec gate(1);
    rejects([&]{ swiglu(gate, {}); });
    // Non-aligned spans with guard values, partial vectors and uneven worker ranges.
    for (unsigned n : {0u,1u,255u,256u,257u,4864u,32767u,32768u,32771u,48u*4864u}) {
        Vec storage(n+2,42.f), up(n), expected(n);
        auto values=std::span(storage).subspan(1,n);
        for (std::size_t i=0;i<n;++i) {
            values[i]=draw(rng);
            up[i]=draw(rng);
        }
        if (n>=256) {
            const float edge[]={0.f,-0.f,710.f,-710.f,1e20f,-1e20f,-104.f,88.f,
                                std::numeric_limits<float>::denorm_min()};
            std::copy(std::begin(edge),std::end(edge),values.begin());
        }
        for (std::size_t i=0;i<n;++i) {
            double z=values[i];
            expected[i]=float(z/(1.0+std::exp(-z))*up[i]);
        }
        swiglu(values,up);
        if (storage.front()!=42.f || storage.back()!=42.f)
            throw std::runtime_error("SwiGLU touched guard");
        for (std::size_t i=0;i<n;++i)
            if (std::bit_cast<std::uint32_t>(values[i])!=std::bit_cast<std::uint32_t>(expected[i]))
                throw std::runtime_error("SwiGLU differs from scalar");
    }
}

static void check_parallel_rows() {
    const auto n = thread_count() * 3;
    std::vector<int> visits(n);
    const auto failing = thread_count() > 1 ? 3u : 0u;
    rejects([&] {
        parallel_rows(n, [&](std::size_t first, std::size_t last) {
            if (first == failing) throw std::invalid_argument("worker failure");
            for (auto i = first; i < last; ++i) ++visits[i];
        });
    });
    // All surviving jobs must finish before the caller catches the exception.
    for (std::size_t i = 0; i < n; ++i)
        if (visits[i] != int(i < failing || i >= failing + 3))
            throw std::runtime_error("unfinished worker after exception");
    parallel_rows(n, [&](std::size_t first, std::size_t last) {
        for (auto i = first; i < last; ++i) visits[i] = 1;
    });
    if (std::count(visits.begin(), visits.end(), 1) != static_cast<std::ptrdiff_t>(n))
        throw std::runtime_error("pool reuse failed");
}

int main() {
    check_parallel_rows();
    using slie::detail::parse_float;
    if (parse_float("-1.25e+2") != -125.f || parse_float(".5") != .5f ||
        parse_float("0e5") != 0.f || !std::signbit(parse_float("-0")))
        throw std::runtime_error("incorrect decimal parsing");
    for (auto token : {"", " 1", "+1", "2 ", "1x", "1.2.3", "0x1", "1e", "NaN",
                       "-inf", "1e+100", "1e-100", "1,25"})
        rejects([&] { parse_float(token); });
    check_swiglu();
    slie::Sampler greedy, a(0.8,71), b(0.8,71);
    const Vec scores{1,4,4,-7};
    if (greedy.sample(scores)!=1) return 1;
    for (int i=0; i<100; ++i) if (a.sample(scores)!=b.sample(scores)) return 1;
    rejects([]{ slie::Sampler invalid(-1); });
    rejects([&]{ greedy.sample({}); });
    std::mt19937 rng(71);
    std::uniform_int_distribution<int> draw(-12,12);
    for (std::size_t n=1; n<=512; ++n) {
        Vec random(n);
        for (auto& v:random) v=static_cast<float>(draw(rng));
        auto expected=std::max_element(random.begin(),random.end())-random.begin();
        if (greedy.sample(random)!=expected) return 1;
    }
    // Mix negative values, subnormals and large exponents in unaligned views.
    Vec storage(151940);
    for (int trial=0;trial<24;++trial) {
        for (auto& v:storage) {
            auto bits=static_cast<std::uint32_t>(rng());
            v=std::bit_cast<float>(bits);
            if (!std::isfinite(v)) v=0;
        }
        auto view=std::span<const float>(storage).subspan(1,151936+trial%4);
        auto expected=std::max_element(view.begin(),view.end())-view.begin();
        if (greedy.sample(view)!=expected) return 1;
    }
    Vec vocab(151936, std::numeric_limits<float>::lowest());
    if (greedy.sample(vocab)!=0) return 1;
    vocab.back()=0.0f;
    if (greedy.sample(vocab)!=151935) return 1;
    vocab[151930]=-0.0f;
    if (greedy.sample(vocab)!=151930) return 1;
    vocab[151934]=std::numeric_limits<float>::denorm_min();
    if (greedy.sample(vocab)!=151934) return 1;
    for (float invalid:{std::numeric_limits<float>::infinity(),-std::numeric_limits<float>::infinity(),
                        std::numeric_limits<float>::quiet_NaN()}) {
        for (std::size_t i=0;i<11;++i) {
            Vec bad(11,-3);
            bad[i]=invalid;
            rejects([&]{ greedy.sample(bad); });
            rejects([&]{ a.sample(bad); });
        }
    }
    const Vec matrix{1,2,3,4,5,6}, x{2,0,-1}, bias{1,-2};
    if (matvec(matrix,x) != Vec{-1,2} || matvec(matrix,x,bias) != Vec{0,0})
        return 1;
    const Vec input{3,-4}, scale{2,0.5f};
    // Mean square 12.5, plus 3.5 gives an exact denominator of 4.
    if (rms_norm(input,scale,3.5f) != Vec{1.5f,-0.5f}) return 1;
    if (rms_norm(Vec{0,0},scale,1e-6f) != Vec{0,0}) return 1;
    if (rms_norm(Vec{1e30f},Vec{1},1e-6f)[0] != 1) return 1;
    rejects([&]{ matvec(matrix, {}); });
    rejects([&]{ matvec(Vec{1,2}, x); });
    rejects([&]{ matvec(matrix, x, x); });
    rejects([&]{ rms_norm(input, x, 1); });
    rejects([&]{ rms_norm({}, {}, 1); });
    rejects([&]{ rms_norm(input, scale, 0); });
    rejects([&]{ rms_norm(input, scale, std::numeric_limits<float>::quiet_NaN()); });
}
