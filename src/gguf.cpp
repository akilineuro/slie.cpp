#include "slie/gguf.hpp"
#ifdef SLIE_OFFLINE_SPARSE
#include "slie/adapter.hpp"
#endif
#include <algorithm>
#include <bit>
#include <cstring>
#include <cerrno>
#include <system_error>
#include <fcntl.h>
#include <sys/stat.h>
#include <sys/mman.h>
#include <unistd.h>
#include <limits>
#include <set>
#include <stdexcept>

namespace slie {
namespace {
using namespace std;
using U = uint64_t;

void require(bool ok, const string& reason) {
    if (!ok) throw runtime_error(reason);
}

U multiply(U a, U b) {
    require(!b || a <= numeric_limits<U>::max() / b, "size overflow");
    return a * b;
}

struct Layout { const char* name; U block, bytes; };
Layout layout(uint32_t type) {
    // Bytes per block include quantization scales and minima.
    switch (type) {
        case 0: return {"F32",1,4};
        case 1: return {"F16",1,2};
        case 2: return {"Q4_0",32,18};
        case 3: return {"Q4_1",32,20};
        case 6: return {"Q5_0",32,22};
        case 7: return {"Q5_1",32,24};
        case 8: return {"Q8_0",32,34};
        case 9: return {"Q8_1",32,36};
        case 10: return {"Q2_K",256,84};
        case 11: return {"Q3_K",256,110};
        case 12: return {"Q4_K",256,144};
        case 13: return {"Q5_K",256,176};
        case 14: return {"Q6_K",256,210};
        case 15: return {"Q8_K",256,292};
        case 24: return {"I8",1,1};
        case 25: return {"I16",1,2};
        case 26: return {"I32",1,4};
        case 27: return {"I64",1,8};
        case 28: return {"F64",1,8};
        case 30: return {"BF16",1,2};
        default: throw runtime_error("unsupported GGML type " + to_string(type));
    }
}

class Reader {
    span<const uint8_t> input;
    const size_t length;
public:
    explicit Reader(span<const uint8_t> data) : input(data), length(data.size()) {}
    void read(char* dst, U n) {
        require(n <= input.size(), "truncated GGUF");
        if (dst && n) memcpy(dst, input.data(), n);
        input = input.subspan(n);
    }
    template<class T> T get() {
        static_assert(endian::native == endian::little);
        T value;
        read(reinterpret_cast<char*>(&value), sizeof(T));
        return value;
    }
    U left() const { return input.size(); }
    string label(U limit) {
        U n = get<U>();
        require(n && n <= limit, "invalid key or tensor name length");
        string s(n, ' ');
        read(s.data(), n);
        for (char c : s) require(c >= ' ' && c <= '~', "non-ASCII or control in name");
        return s;
    }
    string value(uint32_t type, unsigned depth = 0, bool show = true, MetadataValue* field = nullptr) {
        switch (type) {
            case 0: return to_string(get<uint8_t>());
            case 1: return to_string(get<int8_t>());
            case 2: return to_string(get<uint16_t>());
            case 3: return to_string(get<int16_t>());
            case 4: {
                auto v = get<uint32_t>();
                if (field) *field = v;
                return to_string(v);
            }
            case 5: return to_string(get<int32_t>());
            case 6: {
                auto v = get<float>();
                if (field) *field = v;
                return to_string(v);
            }
            case 7: {
                auto b = get<uint8_t>();
                require(b <= 1, "invalid boolean");
                return b ? "true" : "false";
            }
            case 8: {
                U n = get<U>();
                if (!show || n > 256) {
                    read(nullptr, n);
                    return show ? "string[" + to_string(n) + "]" : "";
                }
                string s(n, ' ');
                read(s.data(), n);
                for (char& c : s) if (c < ' ' || c > '~') c = '?';
                return s;
            }
            case 9: {
                require(depth < 8, "array nesting limit");
                auto sub = get<uint32_t>();
                U n = get<U>();
                const auto start = length - left();
                constexpr U widths[] = {1,1,2,2,4,4,4,1,0,0,8,8,8};
                require(sub < size(widths), "invalid array type");
                if (widths[sub]) read(nullptr, multiply(n, widths[sub]));
                else for (U i = 0; i < n; ++i) value(sub, depth + 1, false);
                if (field) *field = ArrayInfo{sub, n, start, length - left() - start};
                return "array[" + to_string(n) + "]";
            }
            case 10: return to_string(get<U>());
            case 11: return to_string(get<int64_t>());
            case 12: return to_string(get<double>());
            default: throw runtime_error("invalid metadata type");
        }
    }
};
}

static Model parse(span<const uint8_t> data) {
    Model model;
    model.file_bytes = data.size();
    Reader r(data);
    require(r.get<uint32_t>() == 0x46554747, "invalid GGUF magic");
    model.version = r.get<uint32_t>();
    require(model.version == 2 || model.version == 3, "expected little-endian GGUF v2/v3");
    U count = r.get<U>(), keys = r.get<U>();
    require(count <= 1000000 && keys <= 65536, "directory exceeds inspection limits");
    for (U i = 0; i < keys; ++i) {
        const auto start=model.file_bytes-r.left();
        auto key = r.label(1024);
        auto type = r.get<uint32_t>();
        auto value = r.value(type, 0, true, &model.fields[key]);
        if (key == "general.alignment") {
            require(type == 4, "invalid alignment type");
            model.alignment = static_cast<uint32_t>(stoul(value));
            require(has_single_bit(model.alignment) && model.alignment >= 8, "invalid alignment");
        }
        require(model.metadata.emplace(key, value).second, "duplicate metadata key");
        model.entries.push_back({key,start,model.file_bytes-r.left()-start});
    }

    set<string> names;
    for (U i = 0; i < count; ++i) {
        Tensor t;
        t.name = r.label(64);
        require(names.insert(t.name).second, "duplicate tensor name");
        auto rank = r.get<uint32_t>();
        require(rank && rank <= 4, "invalid tensor rank");
        t.elements = 1;
        while (rank--) {
            U dim = r.get<U>();
            require(dim > 0, "empty dimension");
            t.shape.push_back(dim);
            t.elements = multiply(t.elements, dim);
        }
        t.kind=r.get<uint32_t>();
        auto format = layout(t.kind);
        t.type = format.name;
        require(t.shape.front() % format.block == 0, "invalid block width: " + t.name);
        t.bytes = multiply(t.elements / format.block, format.bytes);
        t.offset = r.get<U>();
        require(t.offset % model.alignment == 0, "unaligned tensor: " + t.name);
        model.tensors.push_back(std::move(t));
    }

    U end = model.file_bytes - r.left();
    U pad = count ? (model.alignment - end % model.alignment) % model.alignment : 0;
    require(pad <= r.left(), "missing alignment padding");
    model.data_offset = end + pad;
    vector<pair<U,U>> spans;
    for (auto& t : model.tensors) {
        require(t.offset <= model.file_bytes - model.data_offset, "offset outside file");
        t.offset += model.data_offset;
        require(t.bytes <= model.file_bytes - t.offset, "truncated tensor: " + t.name);
        spans.emplace_back(t.offset, t.offset + t.bytes);
        require(t.elements <= numeric_limits<U>::max() - model.elements, "element count overflow");
        model.elements += t.elements;
    }
    sort(spans.begin(), spans.end());
    U previous = model.data_offset;
    for (auto [start, finish] : spans) {
        require(start >= previous, "overlapping tensors");
        model.tensor_bytes += finish - start;
        previous = finish;
    }
    return model;
}

uint64_t ggml_block_elements(uint32_t kind) { return layout(kind).block; }

struct MappedModel::Mapping {
    map<string,vector<float>,less<>> previews;
    void* address;
    size_t length;
#ifdef SLIE_OFFLINE_SPARSE
    size_t base_length = 0;
#endif

    explicit Mapping(const filesystem::path& path) {
        struct File {
            int fd;
            ~File() { if (fd >= 0) close(fd); }
        } file{open(path.c_str(), O_RDONLY | O_CLOEXEC)};
        if (file.fd < 0) throw system_error(errno, generic_category(), "open GGUF");
        struct stat info{};
        if (fstat(file.fd, &info)) throw system_error(errno, generic_category(), "stat GGUF");
        require(S_ISREG(info.st_mode) && info.st_size > 0, "expected a nonempty regular file");
        length = static_cast<size_t>(info.st_size);
        require(static_cast<off_t>(length) == info.st_size, "file too large for address space");
        address = mmap(nullptr, length, PROT_READ, MAP_PRIVATE, file.fd, 0);
        if (address == MAP_FAILED) throw system_error(errno, generic_category(), "map GGUF");
    }
    ~Mapping() { munmap(address, length); }
    span<const uint8_t> all() const { return {static_cast<const uint8_t*>(address), length}; }
    span<const uint8_t> data() const {
#ifdef SLIE_OFFLINE_SPARSE
        if (base_length) return all().subspan(64, base_length);
#endif
        return all();
    }
};

MappedModel::MappedModel(const filesystem::path& path)
    : mapping_(make_shared<Mapping>(path)), model_(parse(mapping_->data())) {}
#ifdef SLIE_OFFLINE_SPARSE
MappedModel::MappedModel(const filesystem::path& path, bool packed)
    : mapping_(make_shared<Mapping>(path)) {
    if (packed) {
        const auto data=mapping_->all();
        require(data.size()>64 && memcmp(data.data(),"SLIEPK01",8)==0,
                "invalid sparse checkpoint header");
        uint64_t size=0;
        for (unsigned i=0;i<8;++i) size |= uint64_t(data[8+i]) << (8*i);
        require(size && size<data.size()-64 && data.size()-64-size<=64*1024*1024 &&
                all_of(data.begin()+48,data.begin()+64,[](auto b){return b==0;}),
                "invalid sparse checkpoint bounds");
        mapping_->base_length=size;
        const auto id=sha256(packed_probe());
        require(equal(id.begin(),id.end(),data.begin()+16),"sparse checkpoint digest mismatch");
    }
    model_=parse(mapping_->data());
}

span<const uint8_t> MappedModel::packed_probe() const {
    return mapping_->all().subspan(64+mapping_->base_length);
}
#endif
MappedModel::~MappedModel() = default;
shared_ptr<const uint8_t> MappedModel::pin() const { return {mapping_, bytes().data()}; }
span<const uint8_t> MappedModel::bytes() const { return mapping_->data(); }

void MappedModel::release_pages(span<const uint8_t> part) const {
#if defined(__linux__)
    if (part.size() < (1U<<20)) return;
    const auto file = bytes();
    const auto start = reinterpret_cast<uintptr_t>(part.data());
    const auto offset = start - reinterpret_cast<uintptr_t>(file.data());
    if (offset > file.size() || part.size() > file.size()-offset) return;
    static const long page = sysconf(_SC_PAGESIZE);
    if (page <= 0) return;
    auto first = start + (page - start%page)%page;
    auto end = start + part.size();
    end -= end%page;
    if (first < end) madvise(reinterpret_cast<void*>(first), end-first, MADV_DONTNEED);
#else
    (void)part;
#endif
}

const Tensor& MappedModel::tensor(string_view name) const {
    for (const auto& t : model_.tensors) if (t.name == name) return t;
    throw runtime_error("tensor not found: " + string(name));
}

void MappedModel::preview_projection(const string& name, vector<float> values) {
    for (auto& t:model_.tensors) if (t.name==name) {
        if (values.size()!=t.elements || !mapping_->previews.emplace(name,std::move(values)).second)
            throw invalid_argument("invalid projection preview");
        t.type="F32";
        t.kind=0;
        t.bytes=t.elements*sizeof(float);
        return;
    }
    throw invalid_argument("unknown preview tensor");
}

span<const uint8_t> MappedModel::raw(string_view name) const {
    if (!mapping_->previews.empty()) {
        auto it=mapping_->previews.find(name);
        if (it!=mapping_->previews.end())
            return {reinterpret_cast<const uint8_t*>(it->second.data()),it->second.size()*sizeof(float)};
    }
    const auto& t = tensor(name);
    return mapping_->data().subspan(t.offset, t.bytes);
}

span<const uint8_t> MappedModel::array_bytes(const string& key) const {
    const auto& info = get<ArrayInfo>(model_.fields.at(key));
    return mapping_->data().subspan(info.offset, info.bytes);
}

Model inspect(const filesystem::path& path) {
    return MappedModel(path).model();
}
}
