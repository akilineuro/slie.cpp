#pragma once
#include "slie/loss.hpp"

namespace slie {
// Mean next-token loss over selected rows of the same frozen CPU model.
// When provided, gradient is replaced only after a complete successful pass.
double final_down_loss(const Qwen2& model, std::span<const Sequence::FinalDownRow> rows,
                       std::span<const std::uint32_t> targets, const LoRA& adapter,
                       LoRA::Factors* gradient = nullptr);

// Pair the first supervised positions of consecutive contrasting windows.
// Other tokens retain their ordinary cross-entropy terms. Each pair must
// fit one vocabulary projection block. Larger batches split between pairs.
inline constexpr std::size_t final_down_pair_limit=4*Sequence::prefill_block;
double paired_window_loss(const Qwen2& model, std::span<const Sequence::FinalDownRow> rows,
                          std::span<const std::uint32_t> targets, const LoRA& adapter,
                          std::span<const std::size_t> starts, LoRA::Factors* gradient = nullptr);

// Consecutive triples are variations of the same task with three distinct
// targets. Penalize common centered logit changes relative to the frozen model.
double centered_triple_loss(const Qwen2& model, std::span<const Sequence::FinalDownRow> rows,
                            std::span<const std::uint32_t> targets, const LoRA& adapter,
                            LoRA::Factors* gradient = nullptr);

// Matched offline comparisons start from the base and normalize the final
// effective matrix BA to the same Frobenius norm in both conditions.
// FixedNorm uses ordinary token loss with no grouping requirement.
enum class TripleFit { None, Plain, Assignment, Margin, FixedNorm };
inline constexpr double triple_update_norm=0.1;
double assignment_triple_loss(const Qwen2& model, std::span<const Sequence::FinalDownRow> rows,
                              std::span<const std::uint32_t> targets, const LoRA& adapter,
                              LoRA::Factors* gradient = nullptr);

double margin_triple_loss(const Qwen2& model, std::span<const Sequence::FinalDownRow> rows,
                              std::span<const std::uint32_t> targets, const LoRA& adapter,
                              LoRA::Factors* gradient = nullptr);

inline constexpr std::size_t final_down_replay_limit=128;
inline constexpr std::size_t final_down_extended_limit=1024;

struct FinalDownFit {
    LoRA adapter;
    double initial_loss, loss, max_replay_change;
    unsigned steps;
    double objective, initial_objective, update_norm;
};

// Append four unit-scale directions, leaving the optional parent immutable.
// Replay rows preserve the parent's residual correction, including nonzero ones.
// All rows must be captured on the same frozen CPU model without an adapter.
FinalDownFit extend_final_down(const Qwen2& model, const LoRA* parent,
                              std::span<const Sequence::FinalDownRow> rows,
                              std::span<const std::uint32_t> targets,
                              std::span<const Sequence::FinalDownRow> replay,
                              double stop_loss, std::uint64_t seed = 42,
                              bool center_triples = false, TripleFit matched = TripleFit::None,
                              bool extended_replay = false, std::span<const std::size_t> pair_starts = {},
                              bool target_init = false);
}
