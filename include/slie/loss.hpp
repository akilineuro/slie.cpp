#pragma once
#include "slie/sequence.hpp"

namespace slie {
struct TokenLoss {
    std::uint32_t target, predicted;
    double nll; // negative log probability, in nats
};

// Target logit minus the highest logit at a different token ID.
double target_margin(std::span<const float> logits, std::uint32_t target);
std::vector<TokenLoss> score_margins(const Qwen2&, std::span<const std::uint32_t>,
    std::size_t first, Precision, KVFormat, bool serial, std::vector<double>& margins);

// Optional gradient receives d(nll)/d(logits), with no batch averaging.
TokenLoss cross_entropy(std::span<const float> logits, std::uint32_t target,
                        std::span<float> gradient = {});
// KL(softmax(teacher) || softmax(student)), in nats. Gradient is for student logits.
double distillation_kl(std::span<const float> teacher, std::span<const float> student,
                       std::span<float> gradient = {});
// Score ids[first:] given each true preceding prefix. No BOS or EOS is implied.
std::vector<TokenLoss> score(const Qwen2& model, std::span<const std::uint32_t> ids,
                             std::size_t first = 1, Precision precision = Precision::Float,
                             KVFormat format = KVFormat::FP32, OutputAdapter::Ptr adapter = {},
                             FinalDownAdapter::Ptr final_down = {});
// Single-request prompt prefill followed by one teacher-forced token per step.
std::vector<TokenLoss> score_serial(const Qwen2& model, std::span<const std::uint32_t> ids,
                                    std::size_t first, Precision precision, KVFormat format,
                                    OutputAdapter::Ptr adapter, FinalDownAdapter::Ptr final_down);
// Frozen-only next-token choices. Same ordering and limits as compare_final_down.
std::vector<TokenLoss> score_choices(const Qwen2& model, std::span<const std::uint32_t> ids,
                                     std::size_t first);
// Offline FP32 scores on the same supplied prefixes. Index zero is the frozen
// model, followed by the final-block adapters in caller order.
// With choices=true, all IDs from first onward are competing next tokens
// evaluated at exactly the same prefix, in caller order.
std::vector<std::vector<TokenLoss>> compare_final_down(
    const Qwen2& model, std::span<const std::uint32_t> ids, std::size_t first,
    std::span<const FinalDownAdapter::Ptr> adapters, bool choices = false);
}
