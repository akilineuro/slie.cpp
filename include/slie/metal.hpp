#pragma once
#include <array>
#include "slie/sequence.hpp"

namespace slie {
// Immutable GPU weights and pipelines can be shared across sequences.
class MetalModel {
    struct Impl;
    std::shared_ptr<Impl> impl_;
    friend class MetalSequence;
    friend class MetalKVPool;
    friend class MetalAdapter;
public:
    // SLIE_METAL_COMPUTE selects fp32 (default), fp16 or bf16 matrix
    // operands at model load. The accumulator stays FP32.
    // Automatic honors SLIE_METAL_FLASH=1 at construction. Grouped and
    // Flash explicitly choose a policy, with fallbacks for unsupported tiles.
    enum class AttentionMode { Automatic, SingleHead, Grouped, Flash };
    explicit MetalModel(const Qwen2& model, AttentionMode mode=AttentionMode::Automatic);
    std::string device_name() const;
    static bool available();
};

// Immutable GPU factors for the output or final FFN down projection. They cannot affect KV.
class MetalAdapter {
    struct Impl;
    const std::shared_ptr<Impl> impl_;
    friend class MetalSequence;
public:
    using Ptr=std::shared_ptr<const MetalAdapter>;
    MetalAdapter(const MetalModel& model,const OutputAdapter& adapter);
    MetalAdapter(const MetalModel& model,const FinalDownAdapter& adapter);
    // Per-component lower bounds on A*x / RMS(base residual), evaluated
    // independently at each token. No routing state is shared across rows.
    // With upper bounds supplied, pair the two halves of the rank.
    // Both scores must lie in their respective closed intervals.
    struct ActivationGate { std::vector<float> minimum, paired_maximum; };
    MetalAdapter(const MetalModel& model,const FinalDownAdapter& source,
                 const ActivationGate& gate);
    // Ephemeral offline intervention. The source and the resident adapter stay immutable.
    MetalAdapter(const MetalModel& model,const FinalDownAdapter& source,
                 std::span<const float> component_scales);
};

struct MetalCacheStats {
    std::uint64_t capacity_tokens, used_tokens, public_tokens, hits, bytes_per_token;
};

// One eagerly allocated FP32, BF16, INT8 or INT4 arena. Only host-supplied complete pages can be reused.
class MetalKVPool {
    struct Impl;
    std::shared_ptr<Impl> impl_;
    friend class MetalSequence;
public:
    static constexpr std::uint32_t page_tokens=64;
    MetalKVPool(const MetalModel& model, std::uint64_t tokens, std::uint64_t payload_bytes,
                std::span<const std::uint32_t> public_prefix={}, KVFormat format=KVFormat::FP32);
    // A background pool pauses between dispatches, including prefix warmup.
    enum class Dispatch { Immediate, Background };
    MetalKVPool(const MetalModel& model, std::uint64_t tokens, std::uint64_t payload_bytes,
                std::span<const std::uint32_t> public_prefix, KVFormat format, Dispatch dispatch);
    // Maximum rows in a public prefix dispatch, in multiples of 64.
    MetalKVPool(const MetalModel& model, std::uint64_t tokens, std::uint64_t payload_bytes,
                std::span<const std::uint32_t> public_prefix, KVFormat format,
                std::uint32_t warmup_positions);
    // With a trusted local file, restore matching public pages or create it once.
    MetalKVPool(const MetalModel& model, std::uint64_t tokens, std::uint64_t payload_bytes,
                std::span<const std::uint32_t> public_prefix, KVFormat format,
                const std::filesystem::path& snapshot,bool& restored);
    // New arena and queue, sharing the model. Copy only immutable public pages.
    MetalKVPool replica() const;
    MetalCacheStats stats() const;
    // Opt in while idle. SIMD matrix reductions may change scores.
    void set_tiled_prompts(bool enabled);
    // Return pool-lifetime totals. Disabled by default, isolated per replica.
    struct CommandTimes {
        std::array<std::uint64_t,6> dispatches{};
        std::uint64_t submit_ns=0, wake_ns=0, invalid=0, overlap=0, outside=0;
    };
    void profile(bool enabled, std::uint64_t& commands, std::uint64_t& nanoseconds,
                 std::uint64_t& missing, CommandTimes* times=nullptr);
    // Keep the original CommandTimes layout for existing callers.
    void profile_with_gate(bool enabled, std::uint64_t& commands, std::uint64_t& nanoseconds,
                           std::uint64_t& missing, CommandTimes* times, std::uint64_t* wide_gate);
private:
    void initialize(std::span<const std::uint32_t> prefix,std::uint32_t positions,
                    const char* path,bool* restored);
};

class MetalSequence;
struct MetalPrompt {
    MetalSequence& session;
    std::span<const std::uint32_t> tokens;
    static constexpr unsigned group(std::size_t uncached) {
        return uncached<4 ? 0 : uncached<20 ? 1 : 2;
    }
};
struct MetalPrefixCopy {
    MetalSequence* destination;
    const MetalSequence* source;
};
struct MetalDecode {
    MetalSequence& session;
    std::uint32_t token;
};

// Independent calls own their activations. Batches borrow pool scratch under a dispatch lock.
class MetalSequence {
    friend class MetalKVPool;
    struct State;
    std::unique_ptr<State> state_;
public:
    explicit MetalSequence(const MetalModel& model, std::uint32_t context, KVFormat format=KVFormat::FP32,
                           MetalAdapter::Ptr adapter={});
    explicit MetalSequence(const MetalKVPool& pool, std::uint32_t context, MetalAdapter::Ptr adapter={});
    ~MetalSequence();
    static constexpr std::size_t prompt_positions=256;
    // One aligned, intermediate request can use a larger scratch window.
    static constexpr std::size_t lone_prompt_positions=512;
    // At most 64 sessions, one kernel group. With logits, group 0
    // totaling at least four positions may precede group 1. Only aligned whole pages
    // without logits or with greedy selection may span pages, up to prompt_positions total.
    // One aligned prompt without logits may use lone_prompt_positions.
    // With logits disabled, return one empty vector per request.
    static std::vector<std::vector<float>> prefill_batch(std::span<const MetalPrompt> batch,
                                                         bool logits=true);
    // Return logits and copy the normalized output features from the same
    // dispatch. One hidden-width row per request, in request order.
    static std::vector<std::vector<float>> capture_batch(std::span<const MetalPrompt> batch,
                                                         std::span<float> features);
    // Offline replay only. Gather each prompt's last SwiGLU row before
    // the final down projection, without computing vocabulary scores.
    static void capture_down_batch(std::span<const MetalPrompt> batch, std::span<float> activations);
    // Unadapted final FFN input and post-add residual for each prompt end.
    // The host applies a parent adapter once when constructing the objective.
    static std::vector<Sequence::FinalDownRow> capture_final_down(std::span<const MetalPrompt> batch);
    // Select directly from shared Metal scores before releasing the workspace.
    // SLIE_METAL_MIXED_FINAL also allows four or more single-token decoders
    // followed by group 2 prompts when all rows require a winner.
    static std::vector<std::uint32_t> greedy_batch(std::span<const MetalPrompt> batch);
    // Only the leading finished prompts need scores. Remaining rows must
    // append complete aligned pages. All rows use tiled projections unless
    // SLIE_METAL_DECODE_PAGE enables 1-3 decoders followed by one full page.
    static std::vector<std::uint32_t> greedy_batch(std::span<const MetalPrompt> batch,
                                                   std::size_t finished);
    // Gather selected logits before returning the shared workspace. Row-major.
    static std::vector<std::uint32_t> greedy_batch(std::span<const MetalPrompt> batch,
                                                   std::size_t finished,
                                                   std::span<const std::uint32_t> watch,
                                                   std::span<float> scores);
    // Atomic decode of one token per distinct session in the same pool.
    static std::vector<std::vector<float>> decode(std::span<const MetalDecode> batch);
    // Bind pinned pages to an empty session after the engine verifies the IDs.
    // Zero selects all pinned pages. A shorter range must end on a page boundary.
    void attach_public_prefix(bool record_hit=true, std::uint32_t tokens=0);
    // Share immutable whole pages and copy only the final partial page.
    void copy_short_prefix(const MetalSequence& source);
    // 1..64 distinct fresh destinations in one pool. Sources may repeat.
    // Publish page ownership and hit counts only after all copies succeed.
    static void copy_short_prefixes(std::span<const MetalPrefixCopy> copies);
    // Output and final-down adapters leave every attention KV row unchanged.
    void rewind_for_retry(std::uint32_t keep, MetalAdapter::Ptr adapter);
    void reset();
    std::uint32_t size() const;
    std::vector<float> prefill(std::span<const std::uint32_t> tokens, bool logits=true);
    // Offline only. Capture the last prompt row at [mix, post-attention,
    // post-FFN] per block, or add one hidden-width delta at one such site.
    struct Probe {
        std::span<float> capture;
        std::span<const float> delta{};
        std::size_t site=0;
    };
    std::vector<float> probe(std::span<const std::uint32_t> tokens, Probe request);
    // Offline single-token logit lens. Embedding, then attention and FFN
    // residuals per block (before adapters), followed by actual final scores.
    struct ChoiceScores { float left,right; };
    std::vector<ChoiceScores> trace_choices(std::uint32_t token, std::uint32_t left, std::uint32_t right);
    std::vector<float> step(std::uint32_t token) { return prefill({&token,1}); }
private:
    std::vector<float> prefill_impl(std::span<const std::uint32_t> tokens, bool logits,
                                    std::span<ChoiceScores> trace={}, std::uint32_t left=0, std::uint32_t right=0, Probe* probe=nullptr);
    static std::vector<std::vector<float>> run_batch(std::span<const MetalPrompt> batch,
                                                     bool logits, std::span<std::uint32_t> winners,
                                                     std::span<const std::uint32_t> watch={},
                                                     std::span<float> scores={},
                                                     std::span<float> features={}, bool down_rows=false);
};

// Immutable token-ID path. Keep text, adapters and checkpoint export separate.
class MetalTokenModel final {
    Qwen2Config config_;
    MetalModel model_;
    explicit MetalTokenModel(const Qwen2& source)
        : config_(source.config()), model_(source) {}
public:
    explicit MetalTokenModel(const std::filesystem::path& path)
        : MetalTokenModel(Qwen2(path, Qwen2::TokenOnly{})) {}
    const Qwen2Config& config() const noexcept { return config_; }
    std::string device_name() const { return model_.device_name(); }
    MetalSequence sequence(std::uint32_t context) const {
        return MetalSequence(model_, context);
    }
    MetalKVPool pool(std::uint64_t slots, std::uint64_t payload_bytes,
                     std::span<const std::uint32_t> public_prefix={}) const {
        return MetalKVPool(model_, slots, payload_bytes, public_prefix);
    }
};
}
