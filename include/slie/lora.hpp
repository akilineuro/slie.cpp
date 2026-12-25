#pragma once
#include <cstdint>
#include <span>
#include <optional>
#include <vector>

namespace slie {
// Add (alpha / rank) B A x to a frozen linear map. Both factors use row-major order.
class LoRA {
public:
    // Each frozen rectified projection edits one distinct output.
    // SignedMargin lowers exactly one output and raises any others.
    enum class Mode { Linear, PositiveMargin, SignedMargin };
    // A hard activation threshold for one positive signed-margin output.
    struct Gate { std::uint32_t token; float minimum; };
    struct Factors {
        std::vector<float> a,b;
    };
    LoRA(std::size_t input, std::size_t output, std::size_t rank, float alpha, std::uint64_t seed);
    LoRA(std::size_t input, std::size_t output, std::size_t rank, float alpha, Factors factors,
         Mode mode=Mode::Linear, std::optional<Gate> gate={});
    const std::optional<Gate>& gate() const noexcept { return gate_; }
    std::size_t gated_component() const noexcept { return component_; }
    bool positive_margin() const noexcept { return mode_==Mode::PositiveMargin; }
    bool signed_margin() const noexcept { return mode_==Mode::SignedMargin; }
    bool rectified() const noexcept { return positive_margin() || signed_margin(); }
    std::size_t input() const noexcept { return input_; }
    std::size_t output() const noexcept { return output_; }
    std::size_t rank() const noexcept { return rank_; }
    float alpha() const noexcept { return alpha_; }
    const Factors& weights() const noexcept { return weights_; }
    Factors zero_grad() const;
    // x and y must have disjoint storage. y starts with the frozen model's output.
    void add(std::span<const float> x, std::span<float> y) const;
    // Rank coordinates before and after optional rectification and thresholding.
    std::vector<double> raw_projection(std::span<const float> x) const;
    std::vector<double> project(std::span<const float> x) const;
    // Signed contribution of each rank component to one output, before FP32 rounding.
    std::vector<double> contributions(std::span<const float> x, std::size_t output) const;
    // Accumulate factor gradients. Optional dx receives the adapter branch's input gradient.
    void backward(std::span<const float> x, std::span<const float> dy, Factors& grad,
                  std::span<float> dx = {}) const;
    // Return a separate candidate and preserve this version on both success and failure.
    LoRA updated(const Factors& grad, double learning_rate, double max_norm) const;
private:
    std::size_t input_,output_,rank_;
    float alpha_;
    Factors weights_;
    Mode mode_;
    std::optional<Gate> gate_;
    std::size_t component_; // rank when disabled
    void check(const Factors& buffers) const;
};
}
