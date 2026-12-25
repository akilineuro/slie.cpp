#pragma once
#include "slie/cpu.hpp"

namespace slie::cpu {
bool i8mm_enabled();

namespace q8 {
struct Small {
    float scale;
    std::int8_t q[32];
};

// Store eight activation vectors together at each block boundary.
struct Small8 {
    float scale[8];
    std::int8_t q[8][32];
};
static_assert(sizeof(Small8)==8*sizeof(Small));

template<class Block, class Wide>
struct Blocks {
    std::vector<Block> packed;
    std::vector<Wide> wide;
    std::size_t tiled=0;
};
}

// Borrow one immutable normalized activation matrix for the duration of
// a projection group. Only Q5_0 and Q8_0 use the same Q8_0 input layout.
class ProjectionInput {
    const MappedModel& file;
    Values input;
    std::size_t width;
    bool quantized;
    q8::Blocks<q8::Small,q8::Small8> blocks;
    bool ready=false;
public:
    ProjectionInput(const MappedModel& model, Values values, std::size_t columns, bool use_q8)
        : file(model), input(values), width(columns), quantized(use_q8) {}
    std::vector<float> apply(std::string_view weight, Values bias={});
};
}
