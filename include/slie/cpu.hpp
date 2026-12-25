#pragma once
#include "slie/gguf.hpp"

namespace slie::cpu {
using Values = std::span<const float>;

// One result per contiguous row. GGUF dimensions are [input, output].
std::vector<float> matvec(Values matrix, Values input, Values bias = {});
std::vector<float> matvec(const MappedModel& file, std::string_view weight,
                          Values input, Values bias = {});
// Token-major input and output. Decode each weight tile once per batch.
std::vector<float> matmul(const MappedModel& file, std::string_view weight,
                          Values input, Values bias = {});
// Opt-in Q8 activations. Other weight formats retain their original path.
std::vector<float> q8_matmul(const MappedModel& file, std::string_view weight,
                             Values input, Values bias = {});
std::vector<float> rms_norm(Values input, Values scale, float epsilon);
}
