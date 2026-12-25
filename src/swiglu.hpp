#pragma once
#include <span>

namespace slie::cpu {
// Disjoint projections of equal length. Overwrite gate with SiLU(gate) * up.
void swiglu(std::span<float> gate, std::span<const float> up);
}
