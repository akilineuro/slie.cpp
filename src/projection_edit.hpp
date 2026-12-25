#pragma once
#include "slie/qwen2.hpp"

namespace slie {
// Decode exactly as the mixed GGUF exporter does, including zero-delta conversion.
void materialize_projection(const Qwen2&, std::string_view, std::span<const float>,
                            std::vector<float>&);
}
