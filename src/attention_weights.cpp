#include "parse_float.hpp"
#include <type_traits>
// Local training bridge. Dump decoded tensors or apply validated attention deltas.
#include "slie/merge.hpp"
#include <algorithm>
#include <cmath>
#include <charconv>
#include <fstream>
#include <vector>
#include <iostream>
#include <iomanip>
#include <limits>
#include <stdexcept>

namespace {
// Track only files in a newly created dump. A failed decode must leave no
// partial tensors for the next analysis or training attempt.
struct Dump {
    std::filesystem::path directory;
    std::vector<std::filesystem::path> files;
    bool complete = false;

    explicit Dump(const std::filesystem::path& dir) : directory(dir) {
        if (!std::filesystem::create_directory(directory))
            throw std::invalid_argument("dump path exists");
    }

    std::ofstream open(const std::string& name) {
        files.push_back(directory / name);
        std::ofstream out(files.back(), std::ios::binary);
        if (!out) throw std::runtime_error("cannot create dump file");
        return out;
    }

    ~Dump() {
        if (complete) return;
        std::error_code ignored;
        for (const auto& path : files) std::filesystem::remove(path, ignored);
        std::filesystem::remove(directory, ignored);
    }
};
}

namespace {
template<class T> T number(std::istream& input) {
    std::string token;
    if (!(input>>std::setw(64)>>token) || token.size()==64)
        throw std::invalid_argument("missing or oversized edit value");
    if constexpr (std::is_same_v<T, float>) {
        return slie::detail::parse_float(token);
    } else {
        T value{};
        const auto end=token.data()+token.size();
        const auto result=std::from_chars(token.data(),end,value);
        if (result.ec!=std::errc{} || result.ptr!=end)
            throw std::invalid_argument("invalid numeric edit value");
        return value;
    }
}
}

int main(int argc,char** argv) try {
    using namespace slie;
    namespace fs=std::filesystem;
    if (argc==5 && std::string_view(argv[4])=="--offline-f32") {
        std::ifstream plan(argv[2]);
        std::string version,parent;
        if (!(plan>>std::setw(16)>>version>>std::setw(65)>>parent) ||
            version!="SLIE_F32_V1" || parent.size()!=64)
            throw std::invalid_argument("invalid F32 edit manifest");
        const auto count=number<std::size_t>(plan);
        if (!count || count>(1u<<20)) throw std::invalid_argument("invalid edit count");
        std::vector<ProjectionEdit> edits;
        for (std::size_t i=0;i<count;++i) {
            std::string name;
            if (!(plan>>std::setw(128)>>name) || name.size()==128)
                throw std::invalid_argument("invalid projection name");
            const auto index=number<std::uint64_t>(plan);
            edits.push_back({name,index,number<float>(plan)});
        }
        if (!(plan>>std::ws).eof() || plan.bad()) throw std::invalid_argument("trailing edits");
        MappedModel file(argv[1]);
        std::cout<<hex_digest(export_f32_projections(file,parent,edits,argv[3]))<<'\n';
        return 0;
    }
    if (argc!=3 && argc!=4 && !(argc==5 && std::string_view(argv[4])=="--internal")) throw std::invalid_argument("MODEL DIRECTORY [--analysis | NEW_GGUF [--internal]] or MODEL PLAN NEW_GGUF --offline-f32");
    const bool analysis = argc == 4 && std::string_view(argv[3]) == "--analysis";
    fs::path dir=argv[2];
    if (argc==3 || analysis) {
        MappedModel file(argv[1]);
        auto config = analysis ? validate_dense_analysis(file.model()) : validate_qwen2(file.model());
        // A GGUF layout may be readable even when its arithmetic is unsupported.
        for (const auto& tensor : file.model().tensors) {
            float probe;
            file.decode(tensor.name, 0, std::span(&probe, 1));
        }
        Dump dump(dir);
        if (analysis) {
            auto meta = dump.open("config");
            meta << std::setprecision(std::numeric_limits<float>::max_digits10)
                 << "architecture " << file.model().metadata.at("general.architecture") << '\n'
                 << "context_length " << config.context << '\n'
                 << "block_count " << config.layers << '\n'
                 << "embedding_length " << config.hidden << '\n'
                 << "feed_forward_length " << config.intermediate << '\n'
                 << "attention.head_count " << config.heads << '\n'
                 << "attention.head_count_kv " << config.kv_heads << '\n'
                 << "attention.layer_norm_rms_epsilon " << config.rms_epsilon << '\n'
                 << "rope.freq_base " << config.rope_base << '\n';
            if (!meta.flush()) throw std::runtime_error("analysis metadata write failed");
        }
        std::vector<float> block(1<<20);
        for (const auto& t:file.model().tensors) {
            if (t.name.find_first_not_of("abcdefghijklmnopqrstuvwxyz_0123456789.")!=std::string::npos)
                throw std::invalid_argument("unsupported name");
            auto out = dump.open(t.name + ".bin");
            for (size_t i=0;i<t.elements;i+=block.size()) {
                auto x=std::span(block).first(std::min<size_t>(block.size(),t.elements-i));
                file.decode(t.name,i,x);
                if (!std::all_of(x.begin(), x.end(), [](float f) { return std::isfinite(f); }))
                    throw std::runtime_error("non-finite decoded tensor: " + t.name);
                if (!out.write(reinterpret_cast<const char*>(x.data()),x.size_bytes()))
                    throw std::runtime_error("write failed");
            }
            out.close();
            if (!out) throw std::runtime_error("tensor write failed");
        }
        dump.complete = true;
        for (const auto& t : file.model().tensors) {
            std::cout<<t.name<<' '<<t.shape[0]<<' '<<t.elements/t.shape[0]<<'\n';
        }
    } else {
        Qwen2 model(argv[1]);
        std::map<std::string,std::vector<float>> edits;
        for (auto& f:fs::directory_iterator(dir)) {
            if (f.path().extension()!=".bin") continue;
            auto name=f.path().stem().string();
            auto n=model.file().tensor(name).elements;
            if (n>32000000 || f.file_size()!=n*sizeof(float)) throw std::invalid_argument("invalid delta size");
            auto& data=edits[name];
            data.resize(n);
            std::ifstream in(f.path(),std::ios::binary);
            if (!in.read(reinterpret_cast<char*>(data.data()),n*sizeof(float)))
                throw std::runtime_error("short read");
        }
        auto merge=argc==5 ? merge_internal_deltas : merge_attention_deltas;
        std::cout<<hex_digest(merge(model,edits,argv[3]))<<'\n';
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
