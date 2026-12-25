// Optional differential test against the pinned llama.cpp b13578 library.
#include "slie/qwen2.hpp"
#include <array>
#include <stdexcept>
#include <algorithm>
#include <cstring>
#include <dlfcn.h>
#include <iostream>
#include <set>

int main(int argc, char** argv) {
    if (argc != 3) return 2;
    slie::Qwen2 model(argv[1]);
    const auto& file = model.file();
    const auto& cfg = model.config();
    if (cfg.vocab != 151936 || cfg.hidden != 896 || cfg.layers != 24 ||
        cfg.head_width() != 64 || cfg.kv_width() != 128 || cfg.tied_output) return 1;
    std::array<std::uint32_t, 2> bad{42, cfg.vocab};
    std::vector<float> untouched(2 * cfg.hidden, 99.f);
    try { model.embed(bad, untouched); return 1; } catch (const std::out_of_range&) {}
    if (!std::all_of(untouched.begin(), untouched.end(), [](float x){ return x == 99.f; })) return 1;
    try { model.embed({}, untouched); return 1; } catch (const std::invalid_argument&) {}
    auto lib = dlopen(argv[2], RTLD_NOW | RTLD_LOCAL);
    if (!lib) {
        std::cerr << dlerror() << '\n';
        return 1;
    }
    using Decode = void (*)(const void*, float*, std::int64_t);
    constexpr std::uint64_t chunk = 65536;
    std::vector<float> expected(chunk), actual(chunk);
    std::uint64_t total = 0;
    std::set<std::string> sliced;
    for (const auto& t : file.model().tensors) {
        auto bytes = file.raw(t.name);
        Decode fn = nullptr;
        if (t.type != "F32") {
            auto symbol = "dequantize_row_q" + t.type.substr(1);
            fn = reinterpret_cast<Decode>(dlsym(lib, symbol.c_str()));
            if (!fn) {
                std::cerr << dlerror() << '\n';
                return 1;
            }
        }
        auto width = t.shape.front();
        auto batch = chunk / width * width;
        if (!batch) return 2;
        for (std::uint64_t i = 0; i < t.elements; i += batch) {
            auto n = std::min(batch, t.elements-i);
            auto source = bytes.data() + (i/width) * (t.bytes/(t.elements/width));
            if (fn) fn(source, expected.data(), n);
            else std::memcpy(expected.data(), source, n*sizeof(float));
            // Exercise every start offset in one block with partial, exact,
            // and multi-block lengths. Check both output guards each time.
            if (fn && sliced.insert(t.type).second) {
                const std::size_t block=(t.type=="Q5_0" || t.type=="Q8_0") ? 32 : 256;
                if (n<4*block) return 2;
                for (std::size_t start=0;start<block;++start) {
                    for (auto count : std::array<std::size_t,8>{0,1,block-start,block-1,block,block+1,2*block,2*block+3}) {
                        auto dest=std::span(actual).subspan(1,count);
                        actual[0]=123.5f;
                        actual[count+1]=-123.5f;
                        file.decode(t.name,start,dest);
                        if (actual[0]!=123.5f || actual[count+1]!=-123.5f ||
                            std::memcmp(dest.data(),expected.data()+start,dest.size_bytes()))
                            throw std::runtime_error("invalid partial decode: "+t.type);
                    }
                }
                file.decode(t.name,t.elements,{});
                try { file.decode(t.name,t.elements,std::span(actual).first(1)); return 1; }
                catch (const std::out_of_range&) {}
            }
            // Split inside the first block to exercise unaligned slices.
            auto out = std::span(actual).first(n);
            auto split = std::min<std::uint64_t>(n, 17);
            file.decode(t.name, i, out.first(split));
            file.decode(t.name, i+split, out.subspan(split));
            if (std::memcmp(actual.data(), expected.data(), n*sizeof(float))) {
                std::cerr << "Mismatch in " << t.name << " in chunk starting at " << i << '\n';
                return 1;
            }
            if (t.name == "token_embd.weight") {
                // Compare a reversed batch with independently decoded consecutive rows.
                std::vector<std::uint32_t> ids;
                for (auto end = i+n; end > i; end -= width)
                    ids.push_back(static_cast<std::uint32_t>(end/width - 1));
                std::fill(out.begin(), out.end(), 99.f);
                model.embed(ids, out);
                for (std::size_t j = 0; j < ids.size(); ++j) {
                    auto ref = expected.data() + n - (j+1)*width;
                    if (std::memcmp(out.data()+j*width, ref, width*sizeof(float))) {
                        std::cerr << "Embedding mismatch for token " << ids[j] << '\n';
                        return 1;
                    }
                }
            }
            total += n;
        }
    }
    std::cout << "Matched " << cfg.vocab << " embedding rows of width " << cfg.hidden << '\n';
    dlclose(lib);
    std::cout << "Matched " << total << " float32 values across "
              << file.model().tensors.size() << " tensors\n";
    return total == 630167424 ? 0 : 1;
}
