#pragma once
#include "slie/qwen2.hpp"
#include <span>
#include <vector>

namespace slie::cpu {
// Internal final-block training primitive. Each row contains dL/dlogits
// for all vocabulary entries in token order.
std::vector<double> output_backward(const Qwen2& model, std::span<const float> dy);
}
