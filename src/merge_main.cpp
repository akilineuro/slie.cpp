#include "slie/merge.hpp"
#include <charconv>
#include <iostream>
#include <stdexcept>

int main(int argc,char** argv) try {
    using namespace slie;
    if (argc>=2 && std::string_view(argv[1])=="--grow-ffn") {
        const bool slices=argc==8 && std::string_view(argv[7])=="--slices";
        if (argc!=7 && !slices) throw std::invalid_argument("usage: slie-merge --grow-ffn MODEL OUTPUT SHA256 EXTRA_WIDTH EXTRA_BYTES [--slices]");
        auto parse=[](std::string_view text,auto& value) {
            auto end=text.data()+text.size();
            auto [ptr,error]=std::from_chars(text.data(),end,value);
            if (ptr!=end || error!=std::errc{}) throw std::invalid_argument("invalid expansion quantity");
        };
        std::uint32_t extra{};
        std::uint64_t bytes{};
        parse(argv[5],extra);
        parse(argv[6],bytes);
        auto digest=expand_ffn(MappedModel(argv[2]),argv[4],extra,bytes,argv[3],slices ? &std::cin : nullptr);
        std::cout<<hex_digest(digest)<<'\n';
        return 0;
    }
    bool down=argc>=5 && std::string_view(argv[4])=="--final-down";
    int option=down ? 5 : 4;
    if (argc!=option && argc!=option+2)
        throw std::invalid_argument("usage: slie-merge MODEL ADAPTER OUTPUT [--final-down] [--format mixed|f32|q8_0|head-q8|down-q8]");
    auto format=ExportFormat::Mixed;
    if (argc==option+2) {
        if (std::string_view(argv[option])!="--format") throw std::invalid_argument("unknown merge option");
        std::string_view name=argv[option+1];
        if (name=="f32") format=ExportFormat::F32;
        else if (name=="q8_0") format=ExportFormat::Q8_0;
        else if (name=="head-q8") format=ExportFormat::HeadQ8;
        else if (name=="down-q8") format=ExportFormat::DownQ8;
        else if (name!="mixed") throw std::invalid_argument("unknown export format");
    }
    Qwen2 model(argv[1]);
    auto run=[&](const auto& adapter) {
        auto digest=merge_gguf(model,*adapter,argv[3],format);
        std::cout<<"adapter_id\t"<<hex_digest(adapter->id())<<"\ngguf_sha256\t"<<hex_digest(digest)<<'\n';
    };
    if (down) run(FinalDownAdapter::load(model,argv[2]));
    else run(OutputAdapter::load(model,argv[2]));
} catch (const std::exception& ex) {
    std::cerr<<"slie-merge: "<<ex.what()<<'\n';
    return 1;
}
