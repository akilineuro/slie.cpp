#pragma once
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <span>
#include <string_view>
#include <string>
#include <vector>
#include <variant>

namespace slie {
struct Tensor {
    std::string name, type;
    std::uint32_t kind{}; // on-disk GGML type code
    std::vector<std::uint64_t> shape; // GGML order: fastest axis first
    // GGML writers may pad slower axes with ones. Keep the recorded shape for inspection.
    bool fits_rank(std::size_t rank) const noexcept {
        if (shape.size()<rank) return false;
        for (auto i=rank; i<shape.size(); ++i) if (shape[i]!=1) return false;
        return true;
    }
    std::uint64_t offset{}, bytes{}, elements{}; // absolute file offset
};

struct ArrayInfo {
    std::uint32_t element_type;
    std::uint64_t count, offset, bytes;
};
using MetadataValue = std::variant<std::monostate, std::uint32_t, float, ArrayInfo>;

struct MetadataRange {
    std::string key;
    std::uint64_t start, bytes; // encoded key, type and value in source order
};

struct Model {
    std::vector<MetadataRange> entries;
    std::map<std::string, MetadataValue> fields; // exact numeric and array fields for validation
    std::uint32_t version{}, alignment{32};
    std::uint64_t file_bytes{}, data_offset{}, elements{}, tensor_bytes{};
    std::map<std::string, std::string> metadata; // display values or array summaries
    std::vector<Tensor> tensors;
};

std::uint64_t ggml_block_elements(std::uint32_t kind);
Model inspect(const std::filesystem::path& path);

// Keep the mapping open across queries. Views expire with the owning model.
class MappedModel {
    friend struct ScorePreview;
    void preview_projection(const std::string&, std::vector<float>);
    struct Mapping;
    std::shared_ptr<Mapping> mapping_;
    Model model_;
#ifdef SLIE_OFFLINE_SPARSE
    friend class Qwen2;
    MappedModel(const std::filesystem::path&, bool packed);
    std::span<const std::uint8_t> packed_probe() const;
#endif
public:
    explicit MappedModel(const std::filesystem::path& path);
    ~MappedModel();
    MappedModel(const MappedModel&) = delete;
    MappedModel& operator=(const MappedModel&) = delete;
    // Retain the mapped file while an asynchronous consumer reads bytes().
    std::shared_ptr<const std::uint8_t> pin() const;
    const Model& model() const noexcept { return model_; }
    std::span<const std::uint8_t> bytes() const;
    // Hint after a streaming read of immutable checkpoint pages.
    void release_pages(std::span<const std::uint8_t>) const;
    const Tensor& tensor(std::string_view name) const;
    std::span<const std::uint8_t> raw(std::string_view name) const;
    std::span<const std::uint8_t> array_bytes(const std::string& key) const;
    void decode(std::string_view name, std::uint64_t start, std::span<float> out) const;
};
}
