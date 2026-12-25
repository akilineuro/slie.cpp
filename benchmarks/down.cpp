// Time one token through every down projection, grouped by weight format.
#include "slie/adapter.hpp"
#include "slie/cpu.hpp"
#include <charconv>
#include <chrono>
#include <iostream>
#include <map>
#include <stdexcept>

int main(int argc,char** argv) try {
    if (argc!=3) throw std::invalid_argument("usage: slie-down-bench MODEL RUNS");
    const std::string_view arg=argv[2];
    unsigned runs{};
    auto limit=arg.data()+arg.size();
    auto [end,error]=std::from_chars(arg.data(),limit,runs);
    if (error!=std::errc{} || end!=limit || !runs || runs>1000)
        throw std::invalid_argument("expected 1 to 1000 runs");
    slie::Qwen2 model(argv[1]);
    const auto& config=model.config();
    std::vector<float> input(config.intermediate);
    for (std::size_t i=0;i<input.size();++i)
        input[i]=float(int((i*173+31)%509)-254)/128.f;
    struct Stage {
        unsigned matrices=0;
        double ms=0;
        std::vector<float> values;
        std::string reference;
    };
    std::map<std::string,Stage> stages;
    using Clock=std::chrono::steady_clock;
    std::cout<<"run,format,matrices,ms,sha256\n";
    for (unsigned run=0;run<=runs;++run) {
        for (unsigned i=0;i<config.layers;++i) {
            auto name="blk."+std::to_string(i)+".ffn_down.weight";
            auto& stage=stages[model.file().tensor(name).type];
            auto start=Clock::now();
            auto result=slie::cpu::q8_matmul(model.file(),name,input);
            stage.ms+=std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            if (result.size()!=config.hidden) throw std::runtime_error("unexpected projection size");
            ++stage.matrices;
            stage.values.insert(stage.values.end(),result.begin(),result.end());
        }
        for (auto& [format,stage]:stages) {
            auto digest=slie::hex_digest(slie::sha256({
                reinterpret_cast<const std::uint8_t*>(stage.values.data()),stage.values.size()*sizeof(float)}));
            if (!run) stage.reference=digest;
            else {
                if (stage.reference!=digest) throw std::runtime_error("projection output changed");
                std::cout<<run<<','<<format<<','<<stage.matrices<<','<<stage.ms<<','<<digest<<'\n';
            }
            stage.values.clear();
            stage.ms=0;
            stage.matrices=0;
        }
    }
} catch (const std::exception& e) {
    std::cerr<<e.what()<<'\n';
    return 1;
}
