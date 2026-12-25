#pragma once
#include "slie/adapter.hpp"

namespace slie::offline {
// Bind each output to an already validated source. No loadable handle is
// returned. The caller must recheck the model before reporting grid success.
Digest write_variant(const FinalDownAdapter& source,const std::filesystem::path& path,
                     const LoRA& factors,Digest recipe);
}
