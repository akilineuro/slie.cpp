#pragma once
#include "slie/adapter.hpp"

namespace slie {
namespace cpu {
void rope(std::span<float> heads, std::uint32_t width, std::uint32_t position, float base,
          RotaryLayout layout = RotaryLayout::SplitHalf,float position_scale=1);
void softmax(std::span<float> scores);
// Keys and values contain only the causal prefix, including the current token.
std::vector<float> attention(std::span<const float> query, std::span<const float> keys,
                             std::span<const float> values, std::uint32_t width,
                             std::uint32_t kv_heads);
}

enum class Precision { Float, Q8 };
// Project 1..64 output-normalized hidden rows through the frozen vocabulary head.
std::vector<float> output_logits(const Qwen2&, Precision, std::span<const float> features);
enum class KVFormat { FP32, BF16, Int8, Int4, FP8E4M3FN };
KVFormat kv_format(std::string_view name);

struct CacheStats {
    std::uint64_t capacity_tokens, resident_tokens, cached_tokens, hits, evictions, bytes_per_token;
};

struct KVPage;
// A pool belongs to one immutable backbone and activation precision.
// Capacity is in physical token slots across all sequences.
class KVPool {
    struct Impl;
    std::shared_ptr<Impl> impl_;
    OutputAdapter::Ptr adapter_;
    FinalDownAdapter::Ptr down_;
    KVPool(std::shared_ptr<Impl> impl, OutputAdapter::Ptr adapter);
    friend class Sequence;
    friend struct PublicPrefix;
    friend struct KVPoolProbe;
public:
    static constexpr std::uint32_t page_tokens = 16;
    KVPool(const Qwen2& model, std::uint64_t tokens, Precision precision = Precision::Float,
           std::uint64_t payload_bytes = UINT64_MAX, KVFormat format = KVFormat::FP32,
           OutputAdapter::Ptr adapter = {});
    KVPool(Qwen2&&, std::uint64_t, Precision = Precision::Float, std::uint64_t = UINT64_MAX,
           KVFormat = KVFormat::FP32, OutputAdapter::Ptr = {}) = delete;
    // Output-only heads share the same KV arena, namespace and accounting.
    KVPool with_output_adapter(OutputAdapter::Ptr adapter) const;
    // A final FFN correction also leaves all attention keys and values unchanged.
    KVPool with_final_down(FinalDownAdapter::Ptr adapter) const;
    CacheStats stats() const;
    void clear_prefixes();
};

class Sequence;
struct BatchItem {
    Sequence& sequence;
    std::uint32_t token;
    bool logits = true;
};

// The caller owns the immutable model. Each sequence pins pages in its pool.
class Sequence {
    friend struct PublicPrefix;
    const Qwen2& model_;
    KVPool pool_;
    std::uint64_t scope_;
    std::vector<std::shared_ptr<KVPage>> pages_;
    std::uint32_t position_ = 0;
    std::uint32_t limit_;
    Precision precision_;
    void truncate(std::uint32_t length) noexcept;
public:
    explicit Sequence(const Qwen2& model, std::uint32_t limit = 0, Precision precision = Precision::Float);
    Sequence(Qwen2&&, std::uint32_t = 0, Precision = Precision::Float) = delete;
    // Zero disables prefix caching. Only the trusted host assigns shared scopes.
    explicit Sequence(const KVPool& pool, std::uint64_t scope = 0, std::uint32_t limit = 0);
    Sequence(const Sequence&) = delete;
    Sequence& operator=(const Sequence&) = delete;
    std::uint32_t size() const noexcept { return position_; }
    std::uint32_t limit() const noexcept { return limit_; }
    void reset() noexcept { truncate(0); }
    // Same model, adapter, scope and limit. Share sealed pages and copy a
    // writable partial page. No concurrent mutation during the fork.
    std::unique_ptr<Sequence> fork() const;
    static constexpr std::uint32_t prefill_block = 64;
    // Drop a suffix at a whole-page boundary, never extending a sequence.
    void rewind_pages(std::uint32_t keep);
    // Switch a bare or final-only sequence to another final-only adapter in the same arena.
    // A partial tail must be private. On failure no state changes.
    bool rewind_for_retry(std::uint32_t keep, const KVPool& target) noexcept;
    // Atomic microbatch. Repeated sequence entries are consumed in order.
    // Optional features contain normalized inputs to the output head, in logits-request order.
    static std::vector<std::vector<float>> batch(std::span<const BatchItem> items,
                                                  std::vector<float>* features = nullptr);
    // Same state transition and row selection, without computing vocabulary logits.
    static std::vector<float> batch_features(std::span<const BatchItem> items);
    // Offline CPU experiment. The last FFN follows the final KV write, so
    // its additive down-projection correction only affects requested rows.
    struct FinalDownRow {
        std::vector<float> activation, residual;
    };
    static std::vector<FinalDownRow> capture_final_down(std::span<const BatchItem> items);
    static std::vector<std::vector<float>> batch_final_down(std::span<const BatchItem> items,
                                                            const LoRA& adapter);
    // Optional wall-clock measurements summed across layers, excluding logits.
    struct StageTimes {
        double qkv_ms{}, attention_ms{}, projection_ms{}, ffn_ms{};
        double ffn_norm_ms{}, gate_ms{}, up_ms{}, activation_ms{}, down_ms{};
    };
    static std::vector<float> profile_features(std::span<const BatchItem> items, StageTimes& times);
    // Offline only. Depth 0 is the embedding, depth n follows block n-1.
    // Each depth contains the same requested rows as batch_features, in order.
    // Offline, all rows in batch order before down projection input quantization.
    static std::vector<float> trace_down_input(std::span<const BatchItem> items, std::uint32_t layer);
    struct LayerTrace {
        std::vector<float> residuals, normalized;
    };
    static LayerTrace trace_layers(std::span<const BatchItem> items,
                                   std::span<const std::uint32_t> depths);
    std::vector<float> prefill(std::span<const std::uint32_t> ids, bool logits = true);
    // Append a token. Skip the output head during prefill when logits aren't needed.
    std::vector<float> step(std::uint32_t token, bool logits = true);
#ifdef SLIE_OFFLINE_SPARSE
    struct ProjectionSink {
        virtual void record(std::string_view, std::span<const float>, std::span<const float>) = 0;
    protected:
        ~ProjectionSink() = default;
    };
    static std::vector<std::vector<float>> trace_projections(
        std::span<const BatchItem> items, ProjectionSink& sink);
#endif
private:
    static std::vector<std::vector<float>> batch_impl(std::span<const BatchItem> items,
                                                      std::vector<float>* features, bool score,
                                                      std::span<const std::uint32_t> depths = {},
                                                      std::vector<float>* residuals = nullptr,
                                                      StageTimes* times = nullptr,
                                                      std::vector<FinalDownRow>* down_rows = nullptr,
                                                      const LoRA* down_adapter = nullptr,
                                                      std::vector<float>* down_input = nullptr,
                                                      std::uint32_t layer = 0
#ifdef SLIE_OFFLINE_SPARSE
                                                      , ProjectionSink* sink = nullptr
#endif
                                                      );
};

// Dense GGUF inference on host-supplied IDs only. Keep this owner alive for
// every sequence and fork. No tokenizer, adapter, or device backend is exposed.
class TokenModel final {
    Qwen2 model_;
    KVPool pool_;
public:
    TokenModel(const std::filesystem::path& path, std::uint64_t slots,
               std::uint64_t payload_bytes = UINT64_MAX)
        : model_(path, Qwen2::TokenOnly{}),
          pool_(model_, slots, Precision::Float, payload_bytes) {}
    TokenModel(const TokenModel&) = delete;
    TokenModel& operator=(const TokenModel&) = delete;
    const Qwen2Config& config() const noexcept { return model_.config(); }
    CacheStats stats() const { return pool_.stats(); }
    void clear_prefixes() { pool_.clear_prefixes(); }
    Sequence sequence(std::uint64_t scope = 0, std::uint32_t limit = 0) const & {
        return Sequence(pool_, scope, limit);
    }
    Sequence sequence(std::uint64_t = 0, std::uint32_t = 0) const && = delete;
};
}
