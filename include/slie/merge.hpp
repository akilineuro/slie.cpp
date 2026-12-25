#pragma once
#include "slie/adapter.hpp"
#include <iosfwd>

namespace slie {
enum class ExportFormat { Mixed, F32, Q8_0, HeadQ8, DownQ8 };
// Create a new file only. Mixed keeps the input encodings except for the merged FP32 head.
Digest merge_gguf(const Qwen2& model, const OutputAdapter& adapter,
                  const std::filesystem::path& destination, ExportFormat format);
// Mixed changes only the final down tensor. Keep tied embeddings tied.
Digest merge_gguf(const Qwen2& model, const FinalDownAdapter& adapter,
                  const std::filesystem::path& destination, ExportFormat format);

// Offline expansion with optional packed slices in GGUF directory order. The caller supplies the independently planned payload growth.
Digest expand_ffn(const MappedModel&, const std::string& parent_sha256, std::uint32_t extra,
                  std::uint64_t expected_bytes, const std::filesystem::path&,
                  std::istream* slices=nullptr);

// Offline, non-quantized GGUF. Flat indices use GGML row order.
struct ProjectionEdit { std::string name; std::uint64_t index; float delta; };
Digest export_f32_projections(const MappedModel&, const std::string& parent_sha256,
                              std::span<const ProjectionEdit>, const std::filesystem::path&);

// Offline dense deltas in GGML row order. Untouched tensors stay byte-identical.
Digest merge_internal_deltas(const Qwen2&, const std::map<std::string,std::vector<float>>&,
                             const std::filesystem::path&);
Digest merge_attention_deltas(const Qwen2&, const std::map<std::string,std::vector<float>>&,
                              const std::filesystem::path&);
// Offline rank-one updates for blocks 15 and 16. Per block, input then output.
Digest merge_attention_pair(const Qwen2&, std::span<const float>, const std::filesystem::path&);
}
