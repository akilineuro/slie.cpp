#pragma once
#include "slie/sequence.hpp"

namespace slie {
// Only during engine construction, before admitting requests. The warm
// sequence owns exactly the complete pages of the configured public text.
struct PublicPrefix {
    static bool snapshot(Sequence& warm,std::span<const std::uint32_t> ids,const char* path);
    static std::uint32_t shared(const Sequence& a,const Sequence& b);
    static void replicate(Sequence& warm,std::span<const std::uint32_t> ids,const Sequence& source);
};
}
