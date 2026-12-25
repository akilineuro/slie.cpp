#pragma once
#include "slie/lora.hpp"
#include "slie/qwen2.hpp"
#include <array>

namespace slie {
using Digest = std::array<std::uint8_t,32>;
Digest sha256(std::span<const std::uint8_t> bytes);
std::string hex_digest(const Digest& digest);

// A loaded output-head adapter is immutable and may only be used with this model instance.
class OutputAdapter {
    const Qwen2* model_;
    LoRA head_;
    Digest id_, recipe_, parent_, checkpoint_;
    OutputAdapter(const Qwen2& model, LoRA head, Digest id, Digest recipe, Digest parent, Digest checkpoint);
public:
    using Ptr=std::shared_ptr<const OutputAdapter>;
    static Ptr load(const Qwen2& model,const std::filesystem::path& path);
    static Ptr load(Qwen2&&,const std::filesystem::path&) = delete;
    static Digest save(const Qwen2& model,const std::filesystem::path& path,
                       const LoRA& head,Digest recipe,Digest parent={});
    const Qwen2& model() const noexcept { return *model_; }
    const LoRA& head() const noexcept { return head_; }
    Digest checkpoint() const noexcept { return checkpoint_; }
    Digest id() const noexcept { return id_; }
    Digest recipe() const noexcept { return recipe_; }
    Digest parent() const noexcept { return parent_; }
};

// Last-block corrections have a separate type and wire tag from vocabulary heads.
class FinalDownAdapter {
    const Qwen2* model_;
    LoRA down_;
    Digest id_, recipe_, parent_, checkpoint_;
    FinalDownAdapter(const Qwen2& model, LoRA down, Digest id, Digest recipe, Digest parent, Digest checkpoint);
public:
    using Ptr=std::shared_ptr<const FinalDownAdapter>;
    static Ptr load(const Qwen2& model,const std::filesystem::path& path);
    static Ptr load(Qwen2&&,const std::filesystem::path&) = delete;
    static Digest save(const Qwen2& model,const std::filesystem::path& path,
                       const LoRA& down,Digest recipe,Digest parent={});
    const Qwen2& model() const noexcept { return *model_; }
    const LoRA& down() const noexcept { return down_; }
    Digest checkpoint() const noexcept { return checkpoint_; }
    Digest id() const noexcept { return id_; }
    Digest recipe() const noexcept { return recipe_; }
    Digest parent() const noexcept { return parent_; }
};
}
