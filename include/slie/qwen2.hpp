#pragma once
#include "slie/gguf.hpp"

namespace slie {
enum class DenseFamily { Qwen2, Llama, Gemma3 };
enum class RotaryLayout { SplitHalf, Interleaved };

struct Qwen2Config {
    std::uint32_t layers, context, hidden, intermediate, heads, kv_heads, vocab;
    float rms_epsilon, rope_base;
    bool tied_output;
    DenseFamily family = DenseFamily::Qwen2;
    std::uint32_t key_width=0, window=0, global_period=0;
    float global_scale=1, local_base=10000;
    bool sandwich() const { return family==DenseFamily::Gemma3; }
    bool local(std::uint32_t layer) const { return global_period && (layer+1)%global_period; }
    std::uint32_t history(std::uint32_t layer,std::uint32_t length) const {
        return local(layer) && length>window ? window : length;
    }
    float frequency(std::uint32_t layer) const { return local(layer) ? local_base : rope_base; }
    float position_scale(std::uint32_t layer) const { return local(layer) ? 1 : global_scale; }
    RotaryLayout rotary() const noexcept {
        return family==DenseFamily::Llama ? RotaryLayout::Interleaved : RotaryLayout::SplitHalf;
    }
    bool qkv_bias() const noexcept { return family==DenseFamily::Qwen2; }
    std::uint32_t head_width() const { return key_width ? key_width : hidden / heads; }
    std::uint32_t query_width() const { return head_width()*heads; }
    std::uint32_t kv_width() const { return head_width() * kv_heads; }
};

// Shared dense layout for graph analysis and CPU token inference only.
Qwen2Config validate_dense_analysis(const Model& model);

// Dense Qwen2 with separate query, key and value projections.
Qwen2Config validate_qwen2(const Model& model);

struct AttentionInputs {
    std::vector<float> normalized, query, key, value;
};

#ifdef SLIE_OFFLINE_SPARSE
class SparseProbe;
#endif
class Qwen2 {
    friend struct ScorePreview;
    friend class TokenModel;
    friend class MetalTokenModel;
    friend class TextGenerator;
    friend struct Backbone;
    struct TokenOnly {};
    Qwen2(const std::filesystem::path&, TokenOnly);
    MappedModel file_;
    Qwen2Config config_;
#ifdef SLIE_OFFLINE_SPARSE
    std::shared_ptr<const SparseProbe> probe_;
#endif
public:
    explicit Qwen2(const std::filesystem::path& path);
#ifdef SLIE_OFFLINE_SPARSE
    enum class Access { Standard, SparseCPU };
    Qwen2(const std::filesystem::path&, Access);
    const SparseProbe* probe() const noexcept { return probe_.get(); }
#endif
    const Qwen2Config& config() const noexcept { return config_; }
    const MappedModel& file() const noexcept { return file_; }
    // Supply the incoming residual stream for this layer. Q and K precede RoPE.
    AttentionInputs project_qkv(std::uint32_t layer, std::span<const float> hidden) const;
    // One consecutive row of hidden floats per token, preserving input order.
    void embed(std::span<const std::uint32_t> ids, std::span<float> output) const;
};
}
