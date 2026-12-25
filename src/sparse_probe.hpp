#pragma once
#include "slie/gguf.hpp"
#include <iosfwd>

// Offline CPU diagnostics only. Each immutable probe belongs to one Qwen2
// instance, so independently loaded changes cannot share sequence state.
namespace slie {
class SparseProbe {
    struct Entry { size_t index; float delta; };
    struct Matrix {
        size_t width, rows;
        std::vector<Entry> entries;
        // Rank-major input and output vectors. No dense delta is constructed.
        std::vector<float> factors;
    };
    std::map<std::string,Matrix,std::less<>> matrices_;
    void read(const MappedModel&, std::istream&);
public:
    SparseProbe(const MappedModel&, std::span<const std::uint8_t>);
    explicit SparseProbe(const MappedModel&, const std::filesystem::path&);
    void add(std::string_view, std::span<const float>, std::span<float>) const;
};
}
