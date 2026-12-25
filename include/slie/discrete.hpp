#pragma once
#include "slie/adapter.hpp"
#include <stdexcept>
#include <string_view>

namespace slie {
enum class DiscreteKVFormat { FP32, FP16, BF16 };
inline DiscreteKVFormat discrete_kv_format(std::string_view name) {
    if(name=="fp32") return DiscreteKVFormat::FP32;
    if(name=="fp16") return DiscreteKVFormat::FP16;
    if(name=="bf16") return DiscreteKVFormat::BF16;
    throw std::invalid_argument("expected fp32, fp16 or bf16 device KV");
}
class DiscreteSequence;
struct DiscretePrompt {
    DiscreteSequence& sequence;
    std::span<const std::uint32_t> tokens;
    bool logits=true;
    // Optional local debugger buffer, final prompt token only. Embedding
    // followed by one residual per block. Never attached to HTTP requests.
    std::span<float> residuals={};
};
struct DiscreteDecode {
    DiscreteSequence& sequence;
    std::uint32_t token;
};
class DiscreteAdapter {
    friend class DiscreteSequence;
    struct State;
    std::unique_ptr<State> state_;
public:
    using Ptr=std::shared_ptr<const DiscreteAdapter>;
    explicit DiscreteAdapter(const OutputAdapter&);
    ~DiscreteAdapter();
};

struct DiscreteCacheStats {
    std::uint64_t capacity, resident, hits, bytes_per_token;
};

// One model upload, workspace and paged KV arena. The Qwen2 model must outlive
// the pool and its sequences. Only operator-supplied whole pages may be shared.
class DiscreteKVPool {
    friend class DiscreteSequence;
    struct State;
    std::shared_ptr<State> state_;
public:
    static constexpr std::uint32_t page_tokens=16;
    DiscreteKVPool(const Qwen2&, std::uint64_t slots, std::uint64_t bytes,
                   std::span<const std::uint32_t> public_ids={},
                   DiscreteKVFormat format=DiscreteKVFormat::FP32);
    DiscreteKVPool(Qwen2&&,std::uint64_t,std::uint64_t,std::span<const std::uint32_t> = {},
                   DiscreteKVFormat = DiscreteKVFormat::FP32)=delete;
    // Share the read-only upload while allocating a new arena and workspace.
    DiscreteKVPool replica() const;
    std::size_t prefill_width() const noexcept;
    DiscreteCacheStats stats() const;
};

class DiscreteSequence {
    struct State;
    std::unique_ptr<State> state_;
public:
    // Advance all distinct sessions in the pool together, or none on failure.
    static std::vector<std::vector<float>> prefill_batch(std::span<const DiscretePrompt>);
    static std::vector<std::vector<float>> decode(std::span<const DiscreteDecode>);
    static const char* backend() noexcept;
    DiscreteSequence(const Qwen2&, std::uint32_t capacity, OutputAdapter::Ptr adapter={},
                     DiscreteKVFormat format=DiscreteKVFormat::FP32);
    DiscreteSequence(Qwen2&&,std::uint32_t,OutputAdapter::Ptr={},
                     DiscreteKVFormat=DiscreteKVFormat::FP32)=delete;
    DiscreteSequence(const DiscreteKVPool&,std::uint32_t limit,DiscreteAdapter::Ptr adapter={});
    ~DiscreteSequence();
    std::uint32_t size() const noexcept;
    // Bind pinned pages to an empty session after the engine verifies the IDs.
    void attach_public_prefix();
    void reset() noexcept;
    std::vector<float> prefill(std::span<const std::uint32_t> ids,bool logits=true);
    std::vector<float> step(std::uint32_t token);
};
}
