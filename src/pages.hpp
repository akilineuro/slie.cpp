#pragma once
#include "slie/sequence.hpp"
#include "kv_fp8.hpp"
#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <cmath>
#include <limits>
#include <mutex>
#include <stdexcept>

namespace slie {
// Each signed block has its own FP32 scale. Blocks never span rows.
struct KVLayout {
    const std::size_t block;
    KVFormat format;
    std::size_t width, blocks, row_bytes;
    KVLayout(KVFormat f, std::size_t w)
        : block(f==KVFormat::Int4 ? 16 : 32), format(f), width(w), blocks((w+block-1)/block), row_bytes(0) {
        switch (f) {
            case KVFormat::FP8E4M3FN: row_bytes=w; break;
            case KVFormat::FP32: row_bytes=w*sizeof(float); break;
            case KVFormat::BF16: row_bytes=w*sizeof(std::uint16_t); break;
            case KVFormat::Int8: row_bytes=w+blocks*sizeof(float); break;
            case KVFormat::Int4: row_bytes=(w+1)/2+blocks*sizeof(float); break;
            default: throw std::invalid_argument("invalid KV format");
        }
    }
};

struct KVPage {
    std::shared_ptr<std::atomic<std::uint64_t>> live;
    const KVLayout layout;
    std::vector<float> fp, scales;
    std::vector<std::uint16_t> bf;
    std::vector<std::int8_t> quant;
    // FP8 uses one byte per element. INT4 uses the low nibble first, signed codes [-7, 7] biased by 7. Each row starts on a byte.
    std::vector<std::uint8_t> packed;
    KVPage(std::shared_ptr<std::atomic<std::uint64_t>> counter, KVLayout shape, std::size_t rows)
        : live(std::move(counter)), layout(shape) {
        auto size=rows*layout.width;
        switch (layout.format) {
            case KVFormat::FP8E4M3FN: packed.resize(size); break;
            case KVFormat::FP32: fp.resize(size); break;
            case KVFormat::BF16: bf.resize(size); break;
            case KVFormat::Int4: packed.resize(rows*((layout.width+1)/2)); scales.resize(rows*layout.blocks); break;
            case KVFormat::Int8: quant.resize(size); scales.resize(rows*layout.blocks); break;
        }
        ++*live;
    }
    ~KVPage() { --*live; }
    KVPage(const KVPage&)=delete;
    static std::size_t index(std::size_t layer, bool value, std::size_t token) {
        return (2*layer+value)*KVPool::page_tokens+token%KVPool::page_tokens;
    }
    void write(std::size_t row, std::span<const float> x) {
        const auto start=row*layout.width;
        if (layout.format==KVFormat::FP32) {
            std::copy(x.begin(),x.end(),fp.data()+start);
        } else if (layout.format==KVFormat::FP8E4M3FN) {
            for (std::size_t i=0;i<x.size();++i) packed[start+i]=cpu::encode_e4m3fn(x[i]);
        } else if (layout.format==KVFormat::BF16) {
            for (std::size_t i=0; i<x.size(); ++i) {
                auto bits=std::bit_cast<std::uint32_t>(x[i]);
                // Round to nearest with ties to even.
                auto rounded=(bits+0x7fffu+((bits>>16)&1u))>>16;
                if (!std::isfinite(x[i]) || (rounded&0x7f80u)==0x7f80u)
                    throw std::domain_error("KV value outside BF16 range");
                bf[start+i]=static_cast<std::uint16_t>(rounded);
            }
        } else {
            for (std::size_t b=0; b<layout.blocks; ++b) {
                auto begin=b*layout.block, end=std::min(begin+layout.block,x.size());
                float peak=0;
                for (auto i=begin; i<end; ++i) {
                    if (!std::isfinite(x[i])) throw std::domain_error("nonfinite KV value");
                    peak=std::max(peak,std::abs(x[i]));
                }
                const bool narrow=layout.format==KVFormat::Int4;
                const float bound=narrow ? 7.f : 127.f;
                float scale=peak/bound;
                scales[row*layout.blocks+b]=scale;
                for (auto i=begin; i<end; ++i) {
                    int code=scale==0 ? 0 : static_cast<int>(
                        std::clamp(std::round(x[i]/scale),-bound,bound));
                    if (narrow) {
                        auto& byte=packed[row*((layout.width+1)/2)+i/2];
                        byte=static_cast<std::uint8_t>(i%2 ? byte | ((code+7)<<4) : code+7);
                    } else quant[start+i]=static_cast<std::int8_t>(code);
                }
            }
        }
    }
    const float* read(std::size_t row, float* scratch) const {
        return read(row,scratch,0,layout.width);
    }
    // A head may begin or end inside a quantization block. Preserve the
    // original row's block scales and nibble parity when reading a slice.
    const float* read(std::size_t row, float* scratch, std::size_t offset, std::size_t count) const {
        const auto start=row*layout.width;
        if (layout.format==KVFormat::FP32) return fp.data()+start+offset;
        if (layout.format==KVFormat::FP8E4M3FN) {
            for (std::size_t i=0;i<count;++i) scratch[i]=cpu::e4m3fn_table[packed[start+offset+i]];
        } else if (layout.format==KVFormat::BF16) {
            for (std::size_t i=0; i<count; ++i)
                scratch[i]=std::bit_cast<float>(std::uint32_t(bf[start+offset+i])<<16);
        } else {
            const auto stop=offset+count;
            for (auto begin=offset, b=offset/layout.block;begin<stop;++b) {
                auto end=std::min((b+1)*layout.block,stop);
                float scale=scales[row*layout.blocks+b];
                if (layout.format==KVFormat::Int4) {
                    const auto* data=packed.data()+row*((layout.width+1)/2);
                    for (auto i=begin; i<end; ++i) {
                        int code=(data[i/2]>>(4*(i%2)))&15;
                        scratch[i-offset]=float(code-7)*scale;
                    }
                } else {
                    for (auto i=begin; i<end; ++i) scratch[i-offset]=float(quant[start+i])*scale;
                }
                begin=end;
            }
        }
        return scratch;
    }
};

struct KVPool::Impl {
    using Page = std::shared_ptr<KVPage>;
    struct Key {
        std::uint64_t scope, parent;
        std::array<std::uint32_t, page_tokens> ids;
        auto operator<=>(const Key&) const = default;
    };
    struct Entry {
        std::uint64_t id, accessed;
        Page page, parent; // keeping the parent pinned prevents orphaned descendants
    };
    const Qwen2& model;
    const Precision precision;
    const KVLayout layout;
    const std::uint64_t rows, capacity;
    std::shared_ptr<std::atomic<std::uint64_t>> live = std::make_shared<std::atomic<std::uint64_t>>(0);
    // The engine pins borrowed public pages for the entire worker lifetime.
    // Their storage belongs to a different pool's counter.
    std::uint64_t borrowed=0;
    std::uint64_t resident() const { return live->load()+borrowed; }
    std::mutex mutex;
    std::uint64_t clock=0, hits=0, evictions=0;
    std::map<Key,Entry> index;

    Impl(const Qwen2& m, Precision mode, std::uint64_t tokens, std::uint64_t bytes, KVFormat f)
        : model(m), precision(mode), layout(f,m.config().kv_width()), rows(2ULL*m.config().layers),
          capacity(std::min(tokens/page_tokens,bytes/layout.row_bytes/rows/page_tokens)) {
        if (!capacity || rows>std::vector<float>().max_size()/layout.width/page_tokens)
            throw std::invalid_argument("invalid KV page capacity");
    }

    Page allocate() {
        std::lock_guard guard(mutex);
        if (resident()>=capacity) {
            auto victim=index.end();
            for (auto it=index.begin(); it!=index.end(); ++it) {
                if (it->second.page.use_count()!=1) continue;
                if (victim==index.end() || it->second.accessed<victim->second.accessed) victim=it;
            }
            if (victim==index.end()) throw std::length_error("KV pool exhausted: all pages pinned");
            index.erase(victim);
            ++evictions;
        }
        return std::make_shared<KVPage>(live,layout,rows*page_tokens);
    }

    // Only complete, successful initial prefill pages may enter the prefix index.
    // A page is never changed after publication. A divergent suffix starts a new page.
    void prefix(std::uint64_t scope, std::span<const std::uint32_t> tokens,
                std::vector<Page>& pages, bool publish) {
        if (!scope) return;
        std::lock_guard guard(mutex);
        Key key{scope,0,{}};
        Page parent;
        for (std::size_t i=0; i<tokens.size()/page_tokens; ++i) {
            std::copy_n(tokens.data()+i*page_tokens,page_tokens,key.ids.data());
            auto it=index.find(key);
            if (it==index.end()) {
                if (!publish) break;
                it=index.emplace(key,Entry{++clock,clock,pages.at(i),parent}).first;
            }
            auto& entry=it->second;
            entry.accessed=++clock;
            key.parent=entry.id;
            parent=entry.page;
            if (!publish) {
                pages.push_back(entry.page);
                hits+=page_tokens;
            }
        }
    }
};
}
