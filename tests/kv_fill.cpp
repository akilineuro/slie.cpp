// Exercise the serving allocator directly. No forward pass or generated client data.
#include "../src/pages.hpp"
#include <charconv>
#include <iostream>
#include <cstring>
#ifdef __APPLE__
#include <mach/mach.h>
#elif defined(__linux__)
#include <fstream>
#include <unistd.h>
#endif

namespace slie {
struct KVPoolProbe {
    static auto allocate(KVPool& pool) { return pool.impl_->allocate(); }
};
}

using namespace slie;
static uint64_t rss() {
#ifdef __APPLE__
    mach_task_basic_info_data_t info{};
    mach_msg_type_number_t n=MACH_TASK_BASIC_INFO_COUNT;
    if (task_info(mach_task_self(), MACH_TASK_BASIC_INFO,
                  reinterpret_cast<task_info_t>(&info), &n)==KERN_SUCCESS)
        return info.resident_size;
#elif defined(__linux__)
    uint64_t size, pages;
    if (std::ifstream("/proc/self/statm")>>size>>pages)
        return pages*uint64_t(sysconf(_SC_PAGESIZE));
#endif
    return 0;
}

static void check(bool valid, const char* reason) {
    if (!valid) throw std::runtime_error(reason);
}

int main(int argc, char** argv) try {
    if (argc!=3 && argc!=4) throw std::invalid_argument("usage: check_kv_fill MODEL SLOTS [int4|fp8_e4m3fn]");
    const auto format=argc==4 ? kv_format(argv[3]) : KVFormat::Int4;
    check(format==KVFormat::Int4 || format==KVFormat::FP8E4M3FN,"unsupported fill format");
    const auto cost=format==KVFormat::Int4 ? 4608u : 6144u;
    uint64_t slots=0;
    constexpr auto page=KVPool::page_tokens;
    const auto end=argv[2]+std::strlen(argv[2]);
    auto parsed=std::from_chars(argv[2],end,slots);
    check(parsed.ec==std::errc{} && parsed.ptr==end && slots && slots<=1000000 &&
          slots%page==0,"slots must be a multiple of 16 through 1000000");
    Qwen2 model(argv[1]);
    auto width=model.config().kv_width();
    auto rows=2ULL*model.config().layers*page;
    check(width==128 && rows==768,"expected pinned Qwen cache geometry");
    KVPool pool(model,slots,Precision::Q8,slots*cost,format);
    auto report=[&](const char* phase,uint64_t expected) {
        auto s=pool.stats();
        check(s.resident_tokens==expected && s.capacity_tokens==slots &&
              s.bytes_per_token==cost,"unexpected pool accounting");
        std::cout<<phase<<" slots="<<expected<<" payload="<<expected*s.bytes_per_token
                 <<" rss="<<rss()<<std::endl;
    };
    report("empty",0);
    // Nonzero, exactly representable block extrema with distinct row signatures.
    using Row=std::array<float,128>;
    std::vector<Row> samples(4096);
    uint32_t state=17;
    for (auto& sample:samples) {
        for (size_t i=0; i<width; ++i) {
            state=1664525u*state+1013904223u;
            sample[i]=i%16==0 ? 7.f : float(int((state>>16)%15)-7);
        }
    }
    auto pattern=[&](uint64_t i)->const Row& {
        return samples[(i*2654435761ULL>>20)%samples.size()];
    };
    std::vector<std::shared_ptr<KVPage>> pages;
    for (uint64_t p=0;p<slots/page;++p) {
        auto& ptr=pages.emplace_back(KVPoolProbe::allocate(pool));
        for (size_t r=0;r<rows;++r) ptr->write(r,pattern(p*rows+r));
        if ((p+1)%15625==0) report("fill",(p+1)*page);
    }
    report("full",slots);
    try {
        KVPoolProbe::allocate(pool);
        throw std::runtime_error("allocated beyond capacity");
    } catch (const std::length_error&) {}
    Row scratch{};
    for (size_t p=0;p<pages.size();++p)
        for (size_t r=0;r<rows;++r) {
            pages[p]->read(r,scratch.data());
            check(scratch==pattern(p*rows+r),"row changed");
        }
    std::cout<<"verified rows="<<pages.size()*rows<<std::endl;
    pages.pop_back();
    report("release one",slots-page);
    auto fresh=KVPoolProbe::allocate(pool);
    fresh->read(0,scratch.data());
    check(scratch==Row{},"stale page");
    fresh.reset();
    pages.clear();
    report("drained",0);
} catch (const std::exception& error) {
    std::cerr<<error.what()<<'\n';
    return 1;
}
